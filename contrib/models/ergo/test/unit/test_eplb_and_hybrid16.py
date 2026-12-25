# SPDX-License-Identifier: Apache-2.0
"""Unit tests for DeepSeek-V3 EPLB redundant hot-expert replication and MXFP4 hybrid16 decode."""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pytest
import torch

import ergo_neuron.expert_placement as ep
import ergo_neuron.moe as moe_mod
from ergo_neuron.config import ErgoConfig
from ergo_neuron.moe import ErgoMoE

_TOOLS = pathlib.Path(__file__).resolve().parents[2] / "tools"
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))
import calibrate_expert_perm as cal  # noqa: E402


class _MockGroup:
    def __init__(self, rank: int, world: int):
        self.rank_in_group = rank
        self.world_size = world
        self.rank_in_group_tensor = torch.tensor(rank, dtype=torch.int32)
        self.device_group = None


def test_eplb_redundant_placement_cuts_single_hot_expert_straggler():
    """A single super-hot expert that 1-to-1 permutation cannot split is split across distinct ranks."""
    E, ranks = 32, 8
    freq = torch.ones(E, dtype=torch.float32) * 10.0
    freq[0] = 400.0  # 1 super-hot expert -> dominates any single rank under 1-to-1 permutation!
    freq[1] = 200.0

    perm_1to1 = ep.compute_balanced_expert_permutation(freq, num_ranks=ranks)
    eplb_p = ep.compute_eplb_redundant_placement(freq, num_ranks=ranks, extra_slots_per_rank=1)
    assert len(eplb_p) == E + ranks  # 40 physical slots (El_phys = 5)
    assert set(eplb_p) == set(range(E))

    # Expert 0 must receive multiple replicas on DISTINCT ranks
    e0_slots = [i for i, e in enumerate(eplb_p) if e == 0]
    assert len(e0_slots) >= 4
    el_phys = len(eplb_p) // ranks
    e0_ranks = {s // el_phys for s in e0_slots}
    assert len(e0_ranks) == len(e0_slots), "replicas of hot expert 0 must sit on distinct ranks"

    # Token-level straggler load must drop dramatically vs 1-to-1 permutation!
    g = torch.Generator().manual_seed(5)
    # 16 steps x 128 tokens x top-2 where every token routes to expert 0 + a random expert
    rand_e = torch.randint(1, E, (16, 128, 1), generator=g)
    routed = torch.cat([torch.zeros((16, 128, 1), dtype=torch.long), rand_e], dim=-1)
    strag_1to1 = ep.estimate_straggler_max_tokens(routed, E, ranks, perm_1to1)
    strag_eplb = ep.estimate_straggler_max_tokens(routed, E, ranks, eplb_p)
    assert strag_eplb < strag_1to1 * 0.5, f"expected >2x straggler drop, got {strag_1to1} -> {strag_eplb}"


class _FakeSlice:
    def __init__(self, tensor: torch.Tensor):
        self._t = tensor

    def __getitem__(self, item):
        return self._t[item]


@pytest.mark.parametrize("experts_mxfp4", [False, True])
def test_eplb_multirank_exact_parity_fp8_and_mxfp4(monkeypatch, tmp_path, experts_mxfp4):
    """Multi-rank EP=4 sum with EPLB El=4->5 redundant experts matches baseline bit-for-bit."""
    monkeypatch.setattr(moe_mod, "_EXPERTS_MXFP4", experts_mxfp4)
    monkeypatch.setattr(moe_mod, "_REFERENCE", True)  # deterministic exact math check

    world, E, H, I, Is = 4, 16, 64, 128, 64
    cfg = ErgoConfig(
        hidden_size=H,
        num_hidden_layers=2,
        num_dense_blocks=1,
        moe_intermediate_size=I,
        shared_intermediate_size=Is,
        num_experts=E,
        num_experts_per_tok=4,
        torch_dtype=torch.bfloat16,
    )

    rng = np.random.default_rng(19 if experts_mxfp4 else 13)
    gate_w = torch.from_numpy((rng.standard_normal((H, E)) * 0.1).astype(np.float32)).bfloat16()
    router_b = torch.zeros(E, dtype=torch.float32)
    router_b[0] = 0.8  # hot expert 0
    exp_norm = torch.from_numpy((1.0 + 0.1 * rng.standard_normal((E, H))).astype(np.float32))
    # Synthetic MXFP4 checkpoint blocks/scales: blocks [E, out, in//2], scales [E, out, in//32]
    up_blocks = torch.from_numpy(rng.integers(0, 256, size=(E, I, H // 2), dtype=np.uint8))
    up_scales = torch.from_numpy(rng.integers(122, 128, size=(E, I, H // 32), dtype=np.uint8))
    dn_blocks = torch.from_numpy(rng.integers(0, 256, size=(E, H, I // 2), dtype=np.uint8))
    dn_scales = torch.from_numpy(rng.integers(122, 128, size=(E, H, I // 32), dtype=np.uint8))

    # Build EPLB plan (+1 extra slot/rank -> El_phys=5, P=20)
    freq = torch.ones(E)
    freq[0] = 20.0
    freq[1] = 10.0
    eplb_placement = ep.compute_eplb_redundant_placement(freq, num_ranks=world, extra_slots_per_rank=1)
    plan_path = tmp_path / "eplb.json"
    plan_path.write_text(json.dumps({"layers": {"1": eplb_placement}, "has_redundant": True}))

    x = (torch.randn(17, H, generator=torch.Generator().manual_seed(7)) * 0.5).bfloat16()

    def _run_world(perm_env: str | None) -> torch.Tensor:
        if perm_env is None:
            monkeypatch.delenv("VLLM_NEURON_ERGO_EXPERT_PERM_PATH", raising=False)
        else:
            monkeypatch.setenv("VLLM_NEURON_ERGO_EXPERT_PERM_PATH", perm_env)
        total = torch.zeros(x.shape[0], H, dtype=torch.float32)
        for rank in range(world):
            grp = _MockGroup(rank, world)
            monkeypatch.setattr(moe_mod, "get_tp_group", lambda _g=grp: _g)
            m = ErgoMoE(cfg, layer_idx=1)
            if perm_env is not None:
                assert m.has_redundant_experts is True
                assert m.num_local == 5
                assert m.num_physical_experts == 20
            else:
                assert m.has_redundant_experts is False
                assert m.num_local == 4

            m.router_weight.data.copy_(gate_w)
            m.router_bias.data.copy_(router_b)
            m.expert_norm.data.copy_(m.expert_norm.weight_loader.transform([_FakeSlice(exp_norm)], rank))
            if experts_mxfp4:
                m.up_codes.data.copy_(m.up_codes.weight_loader.transform([_FakeSlice(up_blocks)], rank))
                m.up_sc.data.copy_(m.up_sc.weight_loader.transform([_FakeSlice(up_blocks), _FakeSlice(up_scales)], rank))
                m.dn_codes.data.copy_(m.dn_codes.weight_loader.transform([_FakeSlice(dn_blocks)], rank))
                m.dn_sc.data.copy_(m.dn_sc.weight_loader.transform([_FakeSlice(dn_blocks), _FakeSlice(dn_scales)], rank))
            else:
                m.up_weight.data.copy_(m.up_weight.weight_loader.transform([_FakeSlice(up_blocks), _FakeSlice(up_scales)], rank))
                m.up_scale.data.copy_(m.up_scale.weight_loader.transform([_FakeSlice(up_scales)], rank))
                m.down_weight.data.copy_(m.down_weight.weight_loader.transform([_FakeSlice(dn_blocks), _FakeSlice(dn_scales)], rank))
                m.down_scale.data.copy_(m.down_scale.weight_loader.transform([_FakeSlice(dn_scales)], rank))
            m.materialize_cte_scales()
            total = total + m.forward_routed(x)
        return total

    ref = _run_world(None)
    eplb_out = _run_world(str(plan_path))
    assert ref.abs().max() > 0.1
    torch.testing.assert_close(eplb_out, ref, atol=1e-5, rtol=1e-5)

    # Verify fullgraph=True tracing of EPLB forward_routed on rank 0
    monkeypatch.setenv("VLLM_NEURON_ERGO_EXPERT_PERM_PATH", str(plan_path))
    grp0 = _MockGroup(0, world)
    monkeypatch.setattr(moe_mod, "get_tp_group", lambda: grp0)
    m0 = ErgoMoE(cfg, layer_idx=1)
    m0.router_weight.data.copy_(gate_w)
    m0.router_bias.data.copy_(router_b)
    m0.expert_norm.data.copy_(m0.expert_norm.weight_loader.transform([_FakeSlice(exp_norm)], 0))
    if experts_mxfp4:
        m0.up_codes.data.copy_(m0.up_codes.weight_loader.transform([_FakeSlice(up_blocks)], 0))
        m0.up_sc.data.copy_(m0.up_sc.weight_loader.transform([_FakeSlice(up_blocks), _FakeSlice(up_scales)], 0))
        m0.dn_codes.data.copy_(m0.dn_codes.weight_loader.transform([_FakeSlice(dn_blocks)], 0))
        m0.dn_sc.data.copy_(m0.dn_sc.weight_loader.transform([_FakeSlice(dn_blocks), _FakeSlice(dn_scales)], 0))
    else:
        m0.up_weight.data.copy_(m0.up_weight.weight_loader.transform([_FakeSlice(up_blocks), _FakeSlice(up_scales)], 0))
        m0.up_scale.data.copy_(m0.up_scale.weight_loader.transform([_FakeSlice(up_scales)], 0))
        m0.down_weight.data.copy_(m0.down_weight.weight_loader.transform([_FakeSlice(dn_blocks), _FakeSlice(dn_scales)], 0))
        m0.down_scale.data.copy_(m0.down_scale.weight_loader.transform([_FakeSlice(dn_scales)], 0))
    m0.materialize_cte_scales()
    eager0 = m0.forward_routed(x)
    traced0 = torch.compile(lambda inp: m0.forward_routed(inp), backend="eager", fullgraph=True)(x)
    torch.testing.assert_close(traced0, eager0, atol=1e-5, rtol=1e-5)


def test_calibrate_cli_selective_eplb_and_inductor_cache_isolation(monkeypatch, tmp_path):
    """Selective --replicate-top-layers replicates only skewed layers and isolates compile-cache key."""
    from vllm_neuron.vllm.inductor_cache import _model_graph_switches

    # Layer 1: very skewed; Layer 2: flat uniform
    stats = {
        1: torch.tensor([100.0] + [1.0] * 31),
        2: torch.ones(32),
    }
    stats_path = tmp_path / "stats.pt"
    torch.save(stats, stats_path)
    out_eplb = tmp_path / "eplb_top1.json"
    out_1to1 = tmp_path / "perm_1to1.json"

    rc1 = cal.main([
        "--from-stats", str(stats_path), "--out", str(out_eplb),
        "--num-ranks", "8", "--extra-slots-per-rank", "1", "--replicate-top-layers", "1",
    ])
    rc2 = cal.main([
        "--from-stats", str(stats_path), "--out", str(out_1to1), "--num-ranks", "8",
    ])
    assert rc1 == 0 and rc2 == 0
    d_eplb = json.loads(out_eplb.read_text())
    assert d_eplb["has_redundant"] is True
    assert len(d_eplb["layers"]["1"]) == 40  # replicated: 8 * 5
    assert len(d_eplb["layers"]["2"]) == 32  # balanced: kept 1-to-1

    # 1-to-1 perm does NOT alter compile-cache graph switches; EPLB redundant layout DOES!
    monkeypatch.setenv("VLLM_NEURON_ERGO_EXPERT_PERM_PATH", str(out_1to1))
    sw_1to1 = _model_graph_switches()
    assert "eplb_redundant_layout" not in sw_1to1

    monkeypatch.setenv("VLLM_NEURON_ERGO_EXPERT_PERM_PATH", str(out_eplb))
    sw_eplb = _model_graph_switches()
    assert sw_eplb["eplb_redundant_layout"] == ep.permutation_file_fingerprint(out_eplb)


def test_mxfp4_hybrid16_disjoint_dispatch_and_parity(monkeypatch):
    """VLLM_NEURON_ERGO_MXFP4_ROWS_IMPL=hybrid16 routes <=16 tokens to rows_kernel(16) and >16 to e5m2(32)."""
    import libtorch_neuronx_lite.nki.nki_hop as nki_hop

    monkeypatch.setattr(moe_mod, "_EXPERTS_MXFP4", True)
    monkeypatch.setattr(moe_mod, "_MXFP4_POST_SCALE", True)
    monkeypatch.setenv("VLLM_NEURON_ERGO_MXFP4_ROWS_IMPL", "hybrid16")
    grp = _MockGroup(0, 1)
    monkeypatch.setattr(moe_mod, "get_tp_group", lambda: grp)

    cfg = ErgoConfig(
        hidden_size=256, num_hidden_layers=2, num_dense_blocks=1,
        moe_intermediate_size=256, shared_intermediate_size=256,
        num_experts=4, num_experts_per_tok=2, torch_dtype=torch.bfloat16,
    )
    m = ErgoMoE(cfg, layer_idx=1)
    m._mx_e5m2_eligible = True
    m.up_row_s = torch.full((4, 2, 128), 114, dtype=torch.uint8)
    m.dn_row_s = torch.full((4, 2, 256), 114, dtype=torch.uint8)

    T = 128
    x = torch.randn(T, 256, dtype=torch.bfloat16)
    comb = torch.zeros(T, 4, dtype=torch.float32)
    comb[:6, 0] = 1.0    # expert 0: 6 tokens (<= 16 -> light rows_kernel(16))
    comb[:16, 1] = 1.0   # expert 1: 16 tokens (<= 16 -> light rows_kernel(16))
    comb[:25, 2] = 1.0   # expert 2: 25 tokens (> 16 -> heavy e5m2_rows(32))
    # expert 3: 0 tokens

    seen = []

    def fake_wrap(kobj):
        name = getattr(getattr(kobj, "func", kobj), "__name__", str(kobj))

        class _G:
            def __getitem__(self, _lnc):
                def _call(**kw):
                    seen.append((name, int(kw["chunk_tok"].shape[1]), int(kw["num_chunks"].item())))
                    out = torch.zeros(T, 256, dtype=torch.float32)
                    nc = int(kw["num_chunks"].item())
                    for c in range(nc):
                        e = int(kw["chunk_exp"][c, 0].item())
                        for j in range(kw["chunk_tok"].shape[1]):
                            t = int(kw["chunk_tok"][c, j].item())
                            if t >= 0:
                                out[t] += kw["chunk_aff"][c, j].item() * (e + 1.0)
                    return out
                return _call
        return _G()

    monkeypatch.setattr(nki_hop, "wrap_nki", fake_wrap)
    out = m._routed_tkg_mx(x, comb)

    assert seen == [
        ("ergo_moe_tkg_mx_rows_kernel", 16, 2),
        ("ergo_moe_tkg_mx_e5m2_rows_kernel", 32, 1),
    ]
    # Exact sum verification across disjoint experts
    expected = torch.zeros(T, 256, dtype=torch.float32)
    for e in range(4):
        expected += comb[:, e : e + 1] * (e + 1.0)
    torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-5)


def test_eplb_init_under_meta_device_materializes_cleanly(monkeypatch, tmp_path):
    """Regression: vLLM constructs ErgoMoE inside ``with torch.device('meta'):``;
    ``materialize_cte_scales()`` must restore real EPLB lookup tables without NotImplementedError."""
    monkeypatch.setattr(moe_mod, "_EXPERTS_MXFP4", True)
    world, E, H, I = 4, 16, 64, 128
    cfg = ErgoConfig(
        hidden_size=H, num_hidden_layers=2, num_dense_blocks=1,
        moe_intermediate_size=I, shared_intermediate_size=64,
        num_experts=E, num_experts_per_tok=4, torch_dtype=torch.bfloat16,
    )
    freq = torch.ones(E)
    freq[0] = 20.0
    plan = ep.compute_eplb_redundant_placement(freq, num_ranks=world, extra_slots_per_rank=1)
    p = tmp_path / "meta_eplb.json"
    p.write_text(json.dumps({"layers": {"1": plan}, "has_redundant": True}))
    monkeypatch.setenv("VLLM_NEURON_ERGO_EXPERT_PERM_PATH", str(p))
    monkeypatch.setattr(moe_mod, "get_tp_group", lambda: _MockGroup(0, world))

    with torch.device("meta"):
        m = ErgoMoE(cfg, layer_idx=1)
    assert m.has_redundant_experts and m._eplb_slots_cpu.device.type == "cpu"
    m.to_empty(device="cpu")
    m.up_sc.data.fill_(125)
    m.dn_sc.data.fill_(125)
    m.materialize_cte_scales()
    assert m._eplb_slots.device.type == "cpu" and m._eplb_counts.device.type == "cpu"
    assert int(m._eplb_counts[0].item()) >= 2
