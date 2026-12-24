# SPDX-License-Identifier: Apache-2.0
"""Integration tests verifying PR #53 Batch 1+2 flags stack cleanly with MXFP4 E5M2 v3.

Covers simultaneous activation of:
- VLLM_NEURON_ERGO_EXPERTS_MXFP4=1 + VLLM_NEURON_ERGO_MXFP4_POST_SCALE=1 (E5M2 v3 + low-T T=8..32)
- VLLM_NEURON_ERGO_FUSED_ROUTER=1 (K1)
- VLLM_NEURON_ERGO_FUSED_POST_FFN=1 (K1b)
- VLLM_NEURON_ERGO_FUSED_SHARED_EXPERT=1 (K1c)
- VLLM_NEURON_ERGO_HIERARCHICAL_AR=1 (2-level stride-1 x stride-4 FP32 AR)
- VLLM_NEURON_ERGO_TKG_DGE=hw2 (dual-queue HW DGE propagated into MXFP4 kernels)
- VLLM_NEURON_ERGO_EXPERT_PERM_PATH (permuted expert loading + precomputed up_row_s/dn_row_s)
"""
from __future__ import annotations

import json
import sys
import types

import pytest
import torch

import ergo_neuron.comm as comm_mod
import ergo_neuron.model as model_mod
import ergo_neuron.moe as moe_mod
from ergo_neuron.config import ErgoConfig
from ergo_neuron.kernels.moe_tkg_mx import pack_experts
from ergo_neuron.mx4_exact import compute_e5m2_row_exponents


class _StubTPGroup:
    def __init__(self, world_size: int = 1, rank: int = 0):
        self.world_size = world_size
        self.rank_in_group = rank
        self.rank = rank
        self.ranks = list(range(world_size))

    def all_reduce(self, x):
        return x

    def all_gather(self, x, dim=0):
        return x

    def reduce_scatter(self, x, dim=0):
        return x


_ACTIVE_SEEN: list | None = None


@torch._dynamo.allow_in_graph
def _stub_kernel_call(name: str, grid, *args, **kwargs):
    if _ACTIVE_SEEN is not None:
        _ACTIVE_SEEN.append((name, grid, {k: v for k, v in kwargs.items() if not isinstance(v, torch.Tensor)}))
    if name == "ergo_prologue_router_kernel":
        x = args[0]
        T, H = x.shape
        E = args[6].shape[1]
        return x.clone(), x.clone(), torch.zeros(T, E, dtype=torch.float32, device=x.device)
    if name == "ergo_post_ffn_epilogue_kernel":
        routed = args[0]
        return routed.to(torch.bfloat16), routed.to(torch.bfloat16)
    if name == "ergo_shared_expert_kernel":
        x = kwargs["x"]
        return torch.zeros(x.shape, dtype=torch.bfloat16, device=x.device)
    if name == "ergo_moe_tkg_mx_pm_kernel":
        x = kwargs["x"]
        El = kwargs["up_codes"].shape[0]
        return torch.zeros((2, El, x.shape[0], x.shape[1]), dtype=torch.float32, device=x.device)
    if name in ("ergo_moe_tkg_mx_e5m2_rows_kernel", "ergo_moe_tkg_mx_rows_kernel", "ergo_moe_tkg_mx_pm_fused_kernel"):
        x = kwargs["x"]
        return torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    raise AssertionError(f"Unexpected NKI kernel in stack test: {name}")


class _StubGrid:
    def __init__(self, fn):
        self._fn = fn

    def __getitem__(self, grid):
        fn = self._fn
        name = getattr(fn, "__name__", getattr(getattr(fn, "func", None), "__name__", str(fn)))

        def _call(*args, **kwargs):
            return _stub_kernel_call(name, grid, *args, **kwargs)

        return _call


def _wrap_nki_stub(fn):
    return _StubGrid(fn)


class _IdentityAttn(torch.nn.Module):
    def forward(self, x, *a, **kw):
        return x


def test_mxfp4_e5m2_v3_stacks_with_batch12_under_torch_compile_fullgraph(monkeypatch):
    """Fullgraph torch.compile of ErgoDecoderLayer (layer 1 MoE) with ALL Batch 1+2 + MXFP4 flags ON."""
    H, I, Is, E = 2048, 1024, 512, 4
    cfg = ErgoConfig(
        hidden_size=H,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=64,
        num_experts=E,
        num_experts_per_tok=2,
        moe_intermediate_size=I,
        shared_intermediate_size=Is,
        vocab_size=512,
        rms_norm_eps=1e-6,
        torch_dtype=torch.bfloat16,
    )
    import ergo_neuron.attention as attn_mod
    import vllm.distributed.parallel_state as ps

    tp = _StubTPGroup(world_size=1, rank=0)
    monkeypatch.setattr(moe_mod, "get_tp_group", lambda: tp)
    monkeypatch.setattr(model_mod, "get_tp_group", lambda: tp)
    monkeypatch.setattr(attn_mod, "get_tp_group", lambda: tp)
    monkeypatch.setattr(ps, "get_tp_group", lambda: tp)
    monkeypatch.setattr(ps, "get_dcp_group", lambda: tp)
    monkeypatch.setattr(moe_mod, "_EXPERTS_MXFP4", True)
    monkeypatch.setattr(moe_mod, "_MXFP4_POST_SCALE", True)
    monkeypatch.setattr(moe_mod, "_REFERENCE", False)
    monkeypatch.setattr(model_mod, "_FUSED_NORM_GATE", False)

    monkeypatch.setenv("VLLM_NEURON_ERGO_FUSED_ROUTER", "1")
    monkeypatch.setenv("VLLM_NEURON_ERGO_FUSED_POST_FFN", "1")
    monkeypatch.setenv("VLLM_NEURON_ERGO_FUSED_SHARED_EXPERT", "1")
    monkeypatch.setenv("VLLM_NEURON_ERGO_HIERARCHICAL_AR", "1")
    monkeypatch.setenv("VLLM_NEURON_ERGO_TKG_DGE", "hw2")
    monkeypatch.setenv("VLLM_NEURON_ERGO_MXFP4_ROWS_IMPL", "auto")

    global _ACTIVE_SEEN
    seen: list = []
    _ACTIVE_SEEN = seen
    fake_hop = types.ModuleType("libtorch_neuronx_lite.nki.nki_hop")
    fake_hop.wrap_nki = _wrap_nki_stub
    monkeypatch.setitem(sys.modules, "libtorch_neuronx_lite", types.ModuleType("libtorch_neuronx_lite"))
    monkeypatch.setitem(sys.modules, "libtorch_neuronx_lite.nki", types.ModuleType("libtorch_neuronx_lite.nki"))
    monkeypatch.setitem(sys.modules, "libtorch_neuronx_lite.nki.nki_hop", fake_hop)

    import vllm_neuron.utils.hardware_config as hw_cfg
    import vllm_neuron.utils.neuron_utils as nu

    monkeypatch.setattr(nu, "can_run_kernel", lambda _x: True)
    monkeypatch.setattr(hw_cfg, "get_logical_nc_config", lambda: 2)

    layer = model_mod.ErgoDecoderLayer(cfg, layer_idx=1)
    # Stub self_attn so the test focuses on Layer + K1 + MXFP4 E5M2 v3 + K1c + K1b fullgraph tracing
    monkeypatch.setattr(layer, "self_attn", _IdentityAttn())

    rng = torch.Generator().manual_seed(123)
    cu = torch.randint(0, 16, (E, I, H), dtype=torch.uint8, generator=rng)
    su = torch.randint(120, 134, (E, I, H // 32), dtype=torch.uint8, generator=rng)
    cd = torch.randint(0, 16, (E, H, I), dtype=torch.uint8, generator=rng)
    sd = torch.randint(120, 134, (E, H, I // 32), dtype=torch.uint8, generator=rng)
    up_c, up_s, dn_c, dn_s = pack_experts(cu, su, cd, sd)
    with torch.no_grad():
        layer.mlp.up_codes.copy_(up_c)
        layer.mlp.up_sc.copy_(up_s)
        layer.mlp.dn_codes.copy_(dn_c)
        layer.mlp.dn_sc.copy_(dn_s)
    layer.mlp.materialize_cte_scales()
    assert layer.mlp._mx_e5m2_eligible is True
    assert layer.mlp.up_row_s is not None and layer.mlp.dn_row_s is not None

    next_w = torch.ones(H, dtype=torch.bfloat16)

    for T in (1, 8, 32, 64, 128, 256):
        seen.clear()
        torch._dynamo.reset()
        x = torch.randn(T, H, dtype=torch.bfloat16)
        compiled = torch.compile(
            lambda x_in: layer(
                x_in, None, None, None, True, None,
                next_input_norm_weight=next_w if T <= 128 else None,
            ),
            backend="eager",
            fullgraph=True,
        )
        out = compiled(x)
        if T <= 128:
            assert isinstance(out, tuple) and len(out) == 2
            assert out[0].shape == (T, H) and out[1].shape == (T, H)
        else:
            assert isinstance(out, torch.Tensor) and out.shape == (T, H)

        names = [s[0] for s in seen]
        if T <= 128:
            assert "ergo_prologue_router_kernel" in names, (T, names)
            assert "ergo_shared_expert_kernel" in names, (T, names)
            assert "ergo_post_ffn_epilogue_kernel" in names, (T, names)
        if T == 1:
            assert "ergo_moe_tkg_mx_pm_kernel" in names
            pm_kw = [kw for n, _, kw in seen if n == "ergo_moe_tkg_mx_pm_kernel"][0]
            assert pm_kw["dge"] == "hw2"
        elif T <= 64:
            assert "ergo_moe_tkg_mx_pm_fused_kernel" in names, (T, names)
            pmf_kw = [kw for n, _, kw in seen if n == "ergo_moe_tkg_mx_pm_fused_kernel"][0]
            assert pmf_kw["dge"] == "hw2"
        else:
            assert "ergo_moe_tkg_mx_e5m2_rows_kernel" in names, (T, names)
            e5_kw = [kw for n, _, kw in seen if n == "ergo_moe_tkg_mx_e5m2_rows_kernel"][0]
            assert e5_kw["dge"] == "hw2"
            assert e5_kw["scale_engine"] == "vector"


def test_mxfp4_precomputed_row_s_invariant_under_expert_permutation(monkeypatch, tmp_path):
    """EXPERT_PERM_PATH permutes expert loading; materialize_cte_scales computes matching permuted up_row_s/dn_row_s."""
    H, I, E = 256, 128, 4
    perm = [2, 0, 3, 1]
    perm_file = tmp_path / "perm.json"
    perm_file.write_text(json.dumps({"num_experts": E, "layers": {"1": perm}}))
    monkeypatch.setenv("VLLM_NEURON_ERGO_EXPERT_PERM_PATH", str(perm_file))
    monkeypatch.setattr(moe_mod, "_EXPERTS_MXFP4", True)
    monkeypatch.setattr(moe_mod, "get_tp_group", lambda: _StubTPGroup(world_size=1, rank=0))

    cfg = ErgoConfig(
        hidden_size=H, num_experts=E, moe_intermediate_size=I,
        shared_intermediate_size=I, num_experts_per_tok=2,
    )
    m = moe_mod.ErgoMoE(cfg, layer_idx=1)
    assert m.expert_perm == perm

    rng = torch.Generator().manual_seed(55)
    cu = torch.randint(0, 16, (E, I, H), dtype=torch.uint8, generator=rng)
    su = torch.randint(120, 134, (E, I, H // 32), dtype=torch.uint8, generator=rng)
    cd = torch.randint(0, 16, (E, H, I), dtype=torch.uint8, generator=rng)
    sd = torch.randint(120, 134, (E, H, I // 32), dtype=torch.uint8, generator=rng)
    up_c, up_s, dn_c, dn_s = pack_experts(cu, su, cd, sd)

    # Simulate permuted load into m (rank 0 holds perm[0..3])
    idx = torch.tensor(perm, dtype=torch.long)
    with torch.no_grad():
        m.up_codes.copy_(up_c[idx])
        m.up_sc.copy_(up_s[idx])
        m.dn_codes.copy_(dn_c[idx])
        m.dn_sc.copy_(dn_s[idx])
    m.materialize_cte_scales()

    want_up_rs = compute_e5m2_row_exponents(up_s)[idx]
    want_dn_rs = compute_e5m2_row_exponents(dn_s.view(E, 2, -1, H))[idx]
    assert torch.equal(m.up_row_s, want_up_rs)
    assert torch.equal(m.dn_row_s, want_dn_rs)
    comm_mod.clear_hierarchical_ar_cache()
