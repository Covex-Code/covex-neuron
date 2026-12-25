# SPDX-License-Identifier: Apache-2.0
"""All-On Unified Stage 1/2 Integration Test.

Turns ON every unified C1-C32 lossless 63L native MXFP4 switch simultaneously
(matching ``kit/day-next/profiles/stage1_unified.env``) and verifies real
``ErgoAttention`` (SWA + Global DCP FP8) + real ``ErgoMoE`` (MXFP4 ``hybrid16`` +
EPLB ``E=5`` redundant experts) parity, zero ``_write_block_kv`` pre-writes,
``torch.compile(fullgraph=True)`` trace safety, and inductor cache-key isolation.
"""

from __future__ import annotations

import json
import os

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")

import numpy as np
import torch

import ergo_neuron.attention as A
import ergo_neuron.config as C
import ergo_neuron.expert_placement as ep
import ergo_neuron.moe as moe_mod
from ergo_neuron.config import ErgoConfig
from ergo_neuron.moe import ErgoMoE
from test_dspark_verify_block_rows import (
    _flat_ref,
    _make_rows_case,
    _run_block_rows_case,
    per_thread_groups,  # noqa: F401
)
from test_eplb_and_hybrid16 import _FakeSlice, _MockGroup
from test_prefill_seg_pack import _scenario_seg
from vllm_neuron.vllm.inductor_cache import _model_graph_switches


def _enable_all_on_unified_env(monkeypatch, eplb_path: str) -> None:
    """Apply the complete Stage 1/2 unified profile env switches simultaneously."""
    monkeypatch.setenv("VLLM_NEURON_ERGO_EXPERTS_MXFP4", "1")
    monkeypatch.setenv("VLLM_NEURON_ERGO_MXFP4_POST_SCALE", "1")
    monkeypatch.setenv("VLLM_NEURON_ERGO_MXFP4_CTE_OPT", "1")
    monkeypatch.setenv("VLLM_NEURON_ERGO_MXFP4_MID_T", "1")
    monkeypatch.setenv("VLLM_NEURON_ERGO_PREFILL_QKV_PE_TRANSPOSE", "1")
    monkeypatch.setenv("VLLM_NEURON_ERGO_FUSED_NORM_GATE", "1")
    monkeypatch.setenv("VLLM_NEURON_ERGO_FUSED_ROUTER", "1")
    monkeypatch.setenv("VLLM_NEURON_ERGO_FUSED_SHARED_EXPERT", "1")
    monkeypatch.setenv("VLLM_NEURON_ERGO_HIERARCHICAL_AR", "1")
    monkeypatch.setenv("VLLM_NEURON_ERGO_MXFP4_ROWS_IMPL", "hybrid16")
    monkeypatch.setenv("VLLM_NEURON_ERGO_MXFP4_E5M2_VECTOR_FRAC", "0.8125")
    monkeypatch.setenv("VLLM_NEURON_ERGO_MXFP4_CTE_GP_FRAC", "0.1875")
    monkeypatch.setenv("VLLM_NEURON_ERGO_EXPERT_PERM_PATH", eplb_path)
    monkeypatch.delenv(C.PREFILL_GLOBAL_FLAT_ENV, raising=False)
    monkeypatch.setenv(C.PREFILL_SEG_PACK_ENV, "1")
    monkeypatch.setenv("VLLM_NEURON_PREFILL_PACK", "2")
    monkeypatch.setenv(C.DECODE_FLAT_ENV, "1")
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_BLOCK_ROWS", "1")
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_BLOCK_SWA", "1")
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_FLAT_BLOCK_ROWS", "1")


def _make_eplb_moe_fixture(tmp_path, world: int = 4, E: int = 16, H: int = 64, I: int = 128):
    cfg = ErgoConfig(
        hidden_size=H,
        num_hidden_layers=2,
        num_dense_blocks=1,
        moe_intermediate_size=I,
        shared_intermediate_size=64,
        num_experts=E,
        num_experts_per_tok=4,
        torch_dtype=torch.bfloat16,
    )
    rng = np.random.default_rng(101)
    gate_w = torch.from_numpy((rng.standard_normal((H, E)) * 0.1).astype(np.float32)).bfloat16()
    router_b = torch.zeros(E, dtype=torch.float32)
    router_b[0] = 0.85
    exp_norm = torch.from_numpy((1.0 + 0.1 * rng.standard_normal((E, H))).astype(np.float32))
    up_blocks = torch.from_numpy(rng.integers(0, 256, size=(E, I, H // 2), dtype=np.uint8))
    up_scales = torch.from_numpy(rng.integers(122, 128, size=(E, I, H // 32), dtype=np.uint8))
    dn_blocks = torch.from_numpy(rng.integers(0, 256, size=(E, H, I // 2), dtype=np.uint8))
    dn_scales = torch.from_numpy(rng.integers(122, 128, size=(E, H, I // 32), dtype=np.uint8))

    freq = torch.ones(E)
    freq[0] = 24.0
    freq[1] = 12.0
    eplb_placement = ep.compute_eplb_redundant_placement(freq, num_ranks=world, extra_slots_per_rank=1)
    plan_path = tmp_path / "expert_eplb.json"
    plan_path.write_text(json.dumps({"layers": {"1": eplb_placement}, "has_redundant": True}))
    return cfg, plan_path, (gate_w, router_b, exp_norm, up_blocks, up_scales, dn_blocks, dn_scales)


def _run_mxfp4_moe_all_ranks(monkeypatch, cfg, weights, x: torch.Tensor, world: int, eplb_path: str | None) -> torch.Tensor:
    gate_w, router_b, exp_norm, up_blocks, up_scales, dn_blocks, dn_scales = weights
    if eplb_path is None:
        monkeypatch.delenv("VLLM_NEURON_ERGO_EXPERT_PERM_PATH", raising=False)
    else:
        monkeypatch.setenv("VLLM_NEURON_ERGO_EXPERT_PERM_PATH", eplb_path)
    total = torch.zeros(x.shape[0], cfg.hidden_size, dtype=torch.float32)
    for rank in range(world):
        grp = _MockGroup(rank, world)
        monkeypatch.setattr(moe_mod, "get_tp_group", lambda _g=grp: _g)
        m = ErgoMoE(cfg, layer_idx=1)
        m.router_weight.data.copy_(gate_w)
        m.router_bias.data.copy_(router_b)
        m.expert_norm.data.copy_(m.expert_norm.weight_loader.transform([_FakeSlice(exp_norm)], rank))
        m.up_codes.data.copy_(m.up_codes.weight_loader.transform([_FakeSlice(up_blocks)], rank))
        m.up_sc.data.copy_(m.up_sc.weight_loader.transform([_FakeSlice(up_blocks), _FakeSlice(up_scales)], rank))
        m.dn_codes.data.copy_(m.dn_codes.weight_loader.transform([_FakeSlice(dn_blocks)], rank))
        m.dn_sc.data.copy_(m.dn_sc.weight_loader.transform([_FakeSlice(dn_blocks), _FakeSlice(dn_scales)], rank))
        m.materialize_cte_scales()
        total = total + m.forward_routed(x)
    return total


def test_all_on_prefill_seg_pack_fp8_and_mxfp4_eplb_fullgraph_parity(monkeypatch, tmp_path):
    """All-On segmented packed FP8 prefill + MXFP4 EPLB E=5 MoE matches unpacked un-replicated baseline."""
    cfg, plan_path, weights = _make_eplb_moe_fixture(tmp_path, world=4, E=16, H=64, I=128)
    _enable_all_on_unified_env(monkeypatch, str(plan_path))
    monkeypatch.setattr(moe_mod, "_EXPERTS_MXFP4", True)
    monkeypatch.setattr(moe_mod, "_REFERENCE", True)

    # 1. Real SWA + Global DCP FP8 packed segmented prefill vs unpacked alone baseline
    reqs = [(0, 40), (64, 50)]
    packed, _ = _scenario_seg(2, reqs, "packed", fp8_packed=True)
    alone, _ = _scenario_seg(2, reqs, "alone", fp8_packed=True)
    for rank in range(2):
        (lp, hp, cp), (la, ha, ca) = packed[rank], alone[rank]
        torch.testing.assert_close(lp, la, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(hp.float(), ha.float(), atol=2e-2, rtol=2e-2)
        for a, b in zip(cp, ca):
            torch.testing.assert_close(a[1:].float(), b[1:].float(), atol=2e-2, rtol=2e-2)

    # 2. Feed prefill hidden states (projected to H=64) through real MXFP4 EPLB E=5 MoE vs E=4 baseline
    x_in = packed[0][1][:24, : cfg.hidden_size].contiguous().bfloat16()
    y_eplb = _run_mxfp4_moe_all_ranks(monkeypatch, cfg, weights, x_in, world=4, eplb_path=str(plan_path))
    y_base = _run_mxfp4_moe_all_ranks(monkeypatch, cfg, weights, x_in, world=4, eplb_path=None)
    assert y_base.abs().max() > 0.1
    torch.testing.assert_close(y_eplb, y_base, atol=1e-5, rtol=1e-5)

    # 3. Verify fullgraph=True tracing of EPLB E=5 MXFP4 under all unified switches active
    _enable_all_on_unified_env(monkeypatch, str(plan_path))
    gate_w, router_b, exp_norm, up_blocks, up_scales, dn_blocks, dn_scales = weights
    grp0 = _MockGroup(0, 4)
    monkeypatch.setattr(moe_mod, "get_tp_group", lambda: grp0)
    m0 = ErgoMoE(cfg, layer_idx=1)
    assert m0.has_redundant_experts and m0.num_local == 5
    m0.router_weight.data.copy_(gate_w)
    m0.router_bias.data.copy_(router_b)
    m0.expert_norm.data.copy_(m0.expert_norm.weight_loader.transform([_FakeSlice(exp_norm)], 0))
    m0.up_codes.data.copy_(m0.up_codes.weight_loader.transform([_FakeSlice(up_blocks)], 0))
    m0.up_sc.data.copy_(m0.up_sc.weight_loader.transform([_FakeSlice(up_blocks), _FakeSlice(up_scales)], 0))
    m0.dn_codes.data.copy_(m0.dn_codes.weight_loader.transform([_FakeSlice(dn_blocks)], 0))
    m0.dn_sc.data.copy_(m0.dn_sc.weight_loader.transform([_FakeSlice(dn_blocks), _FakeSlice(dn_scales)], 0))
    m0.materialize_cte_scales()
    traced = torch.compile(lambda t: m0.forward_routed(t), backend="eager", fullgraph=True)
    out_traced = traced(x_in)
    assert torch.isfinite(out_traced).all()
    torch.testing.assert_close(out_traced, m0.forward_routed(x_in), atol=1e-5, rtol=1e-5)


def test_all_on_verify_block_swa_and_flat_global_with_mxfp4_hybrid16_eplb(per_thread_groups, monkeypatch, tmp_path):
    """All-On SWA block_rows + Global flat block_rows (0 _write_block_kv) + MXFP4 hybrid16 EPLB E=5."""
    cfg, plan_path, weights = _make_eplb_moe_fixture(tmp_path, world=4, E=16, H=64, I=128)
    _enable_all_on_unified_env(monkeypatch, str(plan_path))
    monkeypatch.setattr(moe_mod, "_EXPERTS_MXFP4", True)
    monkeypatch.setattr(moe_mod, "_REFERENCE", True)

    write_calls = []
    real_write = A.ErgoAttention._write_block_kv

    def _spy_write(self, *args, **kwargs):
        write_calls.append(1)
        return real_write(self, *args, **kwargs)

    monkeypatch.setattr(A.ErgoAttention, "_write_block_kv", _spy_write)

    # 1. Global DCP flat block_rows verify (4 reqs x 4 tokens = 16 rows, DCP=4)
    g_case = _make_rows_case([30, 61, 100, 12], [4, 4, 4, 4], padded_reqs=4, graph_rows=16, k=3, world=4)
    g_res = _run_block_rows_case(g_case, enable_block_rows=True)
    assert write_calls == [], "Global VERIFY_FLAT_BLOCK_ROWS=1 must skip _write_block_kv"
    for ref_rows, got_out, ref_m, cand_m, live_rows in g_res:
        torch.testing.assert_close(got_out[:live_rows].float(), _flat_ref(ref_rows).float(), atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(cand_m.k_cache[1:].float(), ref_m.k_cache[1:].float(), atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(cand_m.v_cache[1:].float(), ref_m.v_cache[1:].float(), atol=2e-2, rtol=2e-2)

    # 2. SWA grouped block_rows verify (4 reqs x 4 tokens = 16 rows, window=48)
    s_case = _make_rows_case([30, 61, 10, 48], [4, 4, 4, 4], padded_reqs=4, graph_rows=16, k=3, world=1, window=48)
    s_res = _run_block_rows_case(s_case, enable_block_rows=True)
    assert write_calls == [], "SWA VERIFY_BLOCK_SWA=1 must skip _write_block_kv"
    for ref_rows, got_out, ref_m, cand_m, live_rows in s_res:
        torch.testing.assert_close(got_out[:live_rows].float(), _flat_ref(ref_rows).float(), atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(cand_m.k_cache[1:].float(), ref_m.k_cache[1:].float(), atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(cand_m.v_cache[1:].float(), ref_m.v_cache[1:].float(), atol=2e-2, rtol=2e-2)

    # 3. Feed verified hidden states into real MXFP4 hybrid16 + EPLB E=5 MoE
    x_ver = g_res[0][1][: g_res[0][4], : cfg.hidden_size].contiguous().bfloat16()
    y_all_on = _run_mxfp4_moe_all_ranks(monkeypatch, cfg, weights, x_ver, world=4, eplb_path=str(plan_path))
    y_ref = _run_mxfp4_moe_all_ranks(monkeypatch, cfg, weights, x_ver, world=4, eplb_path=None)
    torch.testing.assert_close(y_all_on, y_ref, atol=1e-5, rtol=1e-5)


def test_all_on_unified_switches_isolate_inductor_cache_key(monkeypatch, tmp_path):
    """Toggling any unified Stage 1/2 optimization switch must produce a distinct inductor cache key."""
    _, plan_path, _ = _make_eplb_moe_fixture(tmp_path)
    _enable_all_on_unified_env(monkeypatch, str(plan_path))

    base = _model_graph_switches()
    assert base.get("eplb_redundant_layout") and len(base["eplb_redundant_layout"]) >= 8

    toggles = [
        ("VLLM_NEURON_ERGO_PREFILL_SEG_PACK", "0"),
        ("VLLM_NEURON_ERGO_VERIFY_BLOCK_SWA", "0"),
        ("VLLM_NEURON_ERGO_VERIFY_FLAT_BLOCK_ROWS", "0"),
        ("VLLM_NEURON_ERGO_MXFP4_MID_T", "0"),
        ("VLLM_NEURON_ERGO_PREFILL_QKV_PE_TRANSPOSE", "0"),
        ("VLLM_NEURON_ERGO_FUSED_NORM_GATE", "0"),
        ("VLLM_NEURON_ERGO_FUSED_ROUTER", "0"),
        ("VLLM_NEURON_ERGO_FUSED_SHARED_EXPERT", "0"),
        ("VLLM_NEURON_ERGO_HIERARCHICAL_AR", "0"),
        ("VLLM_NEURON_ERGO_MXFP4_ROWS_IMPL", "e5m2_v3"),
        ("VLLM_NEURON_ERGO_MXFP4_E5M2_VECTOR_FRAC", "1.0"),
        ("VLLM_NEURON_ERGO_MXFP4_CTE_GP_FRAC", "0.0"),
        ("VLLM_NEURON_ERGO_EXPERT_PERM_PATH", ""),
    ]
    for env_k, alt_v in toggles:
        with monkeypatch.context() as mp:
            if alt_v == "":
                mp.delenv(env_k, raising=False)
            else:
                mp.setenv(env_k, alt_v)
            alt = _model_graph_switches()
            assert alt != base, f"Toggling {env_k}={alt_v!r} failed to change inductor cache key!"


def test_all_on_mxfp4_mid_t_eplb_e5_dispatch_buckets(monkeypatch, tmp_path):
    """MXFP4_MID_T=1 + EPLB E=5 routes T=8->tkg, T=16..256->mid_t, T=512->cte."""
    cfg, plan_path, _ = _make_eplb_moe_fixture(tmp_path, world=4, E=16, H=64, I=128)
    _enable_all_on_unified_env(monkeypatch, str(plan_path))
    monkeypatch.setattr(moe_mod, "_EXPERTS_MXFP4", True)
    monkeypatch.setattr(moe_mod, "_MXFP4_POST_SCALE", True)
    monkeypatch.setattr(moe_mod, "_MXFP4_MID_T", True)
    monkeypatch.setattr(moe_mod, "_REFERENCE", False)
    grp0 = _MockGroup(0, 4)
    monkeypatch.setattr(moe_mod, "get_tp_group", lambda: grp0)

    m = ErgoMoE(cfg, layer_idx=1)
    assert m.has_redundant_experts and m.num_local == 5
    assert m.mxfp4_mid_t is True

    calls: list[tuple[str, int, int]] = []
    monkeypatch.setattr(
        m,
        "_routed_tkg_mx",
        lambda x, comb: (calls.append(("tkg", x.shape[0], comb.shape[1])), torch.zeros_like(x, dtype=torch.float32))[1],
    )
    monkeypatch.setattr(
        m,
        "_routed_mx_mid_t",
        lambda x, comb: (calls.append(("mid_t", x.shape[0], comb.shape[1])), torch.zeros_like(x, dtype=torch.float32))[1],
    )
    monkeypatch.setattr(
        m,
        "_routed_blocksparse_mx",
        lambda x, comb: (calls.append(("cte", x.shape[0], comb.shape[1])), torch.zeros_like(x, dtype=torch.float32))[1],
    )

    for T, expected in [(4, "tkg"), (8, "tkg"), (16, "mid_t"), (32, "mid_t"), (64, "mid_t"), (128, "mid_t"), (256, "mid_t"), (512, "cte")]:
        calls.clear()
        x = torch.zeros(T, cfg.hidden_size, dtype=torch.bfloat16)
        m.forward_routed(x)
        assert calls == [(expected, T, 5)], f"T={T}: expected {(expected, T, 5)}, got {calls}"


def test_mxfp4_pm_fused_tm4_rows_impl_dispatches_t128_and_t256(monkeypatch, tmp_path):
    """VLLM_NEURON_ERGO_MXFP4_ROWS_IMPL=pm_fused_tm4 dispatches both T=128 (K=3) and T=256 (K=7)
    to _routed_tkg_mx_pm_fused(chunk_t=4) while keeping T=512 on prefill CTE."""
    cfg, _, _ = _make_eplb_moe_fixture(tmp_path, world=4, E=16, H=64, I=128)
    monkeypatch.delenv("VLLM_NEURON_ERGO_EXPERT_PERM_PATH", raising=False)
    monkeypatch.setenv("VLLM_NEURON_ERGO_MXFP4_ROWS_IMPL", "pm_fused_tm4")
    monkeypatch.setattr(moe_mod, "_EXPERTS_MXFP4", True)
    monkeypatch.setattr(moe_mod, "_MXFP4_POST_SCALE", True)
    monkeypatch.setattr(moe_mod, "_MXFP4_MID_T", False)
    monkeypatch.setattr(moe_mod, "_MXFP4_VERIFY_CHUNK_T", 0)
    monkeypatch.setattr(moe_mod, "_REFERENCE", False)
    grp0 = _MockGroup(0, 4)
    monkeypatch.setattr(moe_mod, "get_tp_group", lambda: grp0)

    m = ErgoMoE(cfg, layer_idx=1)
    seen: list[tuple[str, int, int]] = []
    monkeypatch.setattr(
        m,
        "_routed_tkg_mx_pm_fused",
        lambda x, comb, chunk_t, max_chunks=None: (
            seen.append(("pm_fused", x.shape[0], chunk_t)),
            torch.zeros_like(x, dtype=torch.float32),
        )[1],
    )
    monkeypatch.setattr(
        m,
        "_routed_blocksparse_mx",
        lambda x, comb: (seen.append(("cte", x.shape[0], 0)), torch.zeros_like(x, dtype=torch.float32))[1],
    )
    for T, expected in [(128, ("pm_fused", 128, 4)), (256, ("pm_fused", 256, 4)), (512, ("cte", 512, 0))]:
        seen.clear()
        m.forward_routed(torch.zeros(T, cfg.hidden_size, dtype=torch.bfloat16))
        assert seen == [expected], f"T={T}: expected {[expected]}, got {seen}"
