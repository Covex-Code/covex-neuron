# SPDX-License-Identifier: Apache-2.0
"""NKI simulator parity tests for fused Ergo RMSNorm + ResidualGate kernels (kernels/norm_gate.py)."""

import os

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

import numpy as np
import pytest
import torch

nki = pytest.importorskip("nki")

from contrib.models.ergo.src.kernels.norm_gate import (  # noqa: E402
    ergo_moe_post_norm_gate_kernel,
    ergo_moe_post_norm_gate_pre_norm_kernel,
    ergo_post_norm_gate_kernel,
    ergo_post_norm_gate_pre_norm_kernel,
    ergo_rmsnorm_kernel,
)
from contrib.models.ergo.src.model import rms_norm_fp32  # noqa: E402

EPS = 1e-6


@pytest.mark.parametrize("T", [1, 4, 12, 16, 32, 64, 130])
@pytest.mark.parametrize("in_bf16,out_bf16", [(False, False), (False, True), (True, False)])
def test_ergo_rmsnorm_kernel_parity(T, in_bf16, out_bf16):
    H = 512
    g = torch.Generator().manual_seed(T * 17 + int(in_bf16) * 3 + int(out_bf16))
    x = torch.randn((T, H), generator=g, dtype=torch.bfloat16 if in_bf16 else torch.float32) * 2.0
    w = torch.randn((1, H), generator=g, dtype=torch.float32) * 0.5 + 1.0

    ref = rms_norm_fp32(x, w.squeeze(0), EPS)
    if out_bf16:
        ref = ref.to(torch.bfloat16)

    got = nki.simulate(ergo_rmsnorm_kernel)(x=x, weight=w, eps=EPS, out_bf16=out_bf16)
    got_t = torch.as_tensor(got)
    assert got_t.shape == ref.shape and got_t.dtype == ref.dtype
    atol = 2e-2 if out_bf16 else 1e-5
    torch.testing.assert_close(got_t, ref, rtol=1e-3 if out_bf16 else 1e-5, atol=atol)


@pytest.mark.parametrize("T", [1, 12, 32, 64, 130])
@pytest.mark.parametrize("branch_bf16", [False, True])
def test_ergo_post_norm_gate_kernel_parity(T, branch_bf16):
    H = 512
    g = torch.Generator().manual_seed(T * 31 + int(branch_bf16))
    branch = torch.randn((T, H), generator=g, dtype=torch.bfloat16 if branch_bf16 else torch.float32) * 1.5
    residual = torch.randn((T, H), generator=g, dtype=torch.float32) * 1.5
    post_w = torch.randn((1, H), generator=g, dtype=torch.float32) * 0.3 + 1.0
    gate_a = torch.sigmoid(torch.randn((1, H), generator=g, dtype=torch.float32))
    gate_b = torch.sigmoid(torch.randn((1, H), generator=g, dtype=torch.float32))

    ref = gate_a * rms_norm_fp32(branch, post_w.squeeze(0), EPS) + gate_b * residual
    got = nki.simulate(ergo_post_norm_gate_kernel)(
        branch=branch, residual=residual, post_w=post_w, gate_a=gate_a, gate_b=gate_b, eps=EPS
    )
    got_t = torch.as_tensor(got)
    assert got_t.shape == ref.shape and got_t.dtype == torch.float32
    torch.testing.assert_close(got_t, ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("T", [1, 12, 32, 64, 130])
def test_ergo_post_norm_gate_pre_norm_kernel_parity(T):
    H = 512
    g = torch.Generator().manual_seed(T * 47)
    branch = torch.randn((T, H), generator=g, dtype=torch.float32) * 1.5
    residual = torch.randn((T, H), generator=g, dtype=torch.float32) * 1.5
    post_w = torch.randn((1, H), generator=g, dtype=torch.float32) * 0.3 + 1.0
    gate_a = torch.sigmoid(torch.randn((1, H), generator=g, dtype=torch.float32))
    gate_b = torch.sigmoid(torch.randn((1, H), generator=g, dtype=torch.float32))
    pre_w = torch.randn((1, H), generator=g, dtype=torch.float32) * 0.3 + 1.0

    ref_hidden = gate_a * rms_norm_fp32(branch, post_w.squeeze(0), EPS) + gate_b * residual
    ref_normed = rms_norm_fp32(ref_hidden, pre_w.squeeze(0), EPS).to(torch.bfloat16)

    got_hidden, got_normed = nki.simulate(ergo_post_norm_gate_pre_norm_kernel)(
        branch=branch,
        residual=residual,
        post_w=post_w,
        gate_a=gate_a,
        gate_b=gate_b,
        pre_w=pre_w,
        eps=EPS,
    )
    torch.testing.assert_close(torch.as_tensor(got_hidden), ref_hidden, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(torch.as_tensor(got_normed), ref_normed, rtol=1e-2, atol=2e-2)


@pytest.mark.parametrize("T", [1, 12, 32, 64, 128, 130])
@pytest.mark.parametrize("next_out_bf16", [True, False])
def test_ergo_moe_epilogue_norm_gate_kernels_parity(T, next_out_bf16):
    H = 512
    g = torch.Generator().manual_seed(T * 59 + int(next_out_bf16))
    routed = torch.randn((T, H), generator=g, dtype=torch.float32) * 1.5
    shared = torch.randn((T, H), generator=g, dtype=torch.float32) * 1.5
    residual = torch.randn((T, H), generator=g, dtype=torch.float32) * 1.5
    shared_w = torch.randn((1, H), generator=g, dtype=torch.float32) * 0.3 + 1.0
    post_w = torch.randn((1, H), generator=g, dtype=torch.float32) * 0.3 + 1.0
    gate_a = torch.sigmoid(torch.randn((1, H), generator=g, dtype=torch.float32))
    gate_b = torch.sigmoid(torch.randn((1, H), generator=g, dtype=torch.float32))
    next_pre_w = torch.randn((1, H), generator=g, dtype=torch.float32) * 0.3 + 1.0

    ref_branch = routed + rms_norm_fp32(shared, shared_w.squeeze(0), EPS)
    ref_hidden = gate_a * rms_norm_fp32(ref_branch, post_w.squeeze(0), EPS) + gate_b * residual
    ref_next = rms_norm_fp32(ref_hidden, next_pre_w.squeeze(0), EPS)
    if next_out_bf16:
        ref_next = ref_next.to(torch.bfloat16)

    if next_out_bf16:
        got_only = nki.simulate(ergo_moe_post_norm_gate_kernel)(
            routed=routed,
            shared=shared,
            residual=residual,
            shared_w=shared_w,
            post_w=post_w,
            gate_a=gate_a,
            gate_b=gate_b,
            eps=EPS,
        )
        torch.testing.assert_close(torch.as_tensor(got_only), ref_hidden, rtol=1e-5, atol=1e-5)

    got_h, got_n = nki.simulate(ergo_moe_post_norm_gate_pre_norm_kernel)(
        routed=routed,
        shared=shared,
        residual=residual,
        shared_w=shared_w,
        post_w=post_w,
        gate_a=gate_a,
        gate_b=gate_b,
        next_pre_w=next_pre_w,
        eps=EPS,
        next_out_bf16=next_out_bf16,
    )
    torch.testing.assert_close(torch.as_tensor(got_h), ref_hidden, rtol=1e-5, atol=1e-5)
    got_n_t = torch.as_tensor(got_n)
    assert got_n_t.dtype == ref_next.dtype
    if next_out_bf16:
        torch.testing.assert_close(got_n_t, ref_next, rtol=1e-2, atol=2e-2)
    else:
        torch.testing.assert_close(got_n_t, ref_next, rtol=1e-5, atol=1e-5)


@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("ERGO_RUN_BIRSIM") != "1", reason="opt-in: set ERGO_RUN_BIRSIM=1")
@pytest.mark.parametrize("T", [16, 32, 64, 128])
def test_moe_epilogue_birsim_production_shape(T):
    from nki.framework.compiled import StandaloneKernel

    H = 8192
    rng = np.random.default_rng(900 + T)
    routed = rng.standard_normal((T, H)).astype(np.float32) * 1.5
    shared = rng.standard_normal((T, H)).astype(np.float32) * 1.5
    residual = rng.standard_normal((T, H)).astype(np.float32) * 1.5
    shared_w = (rng.standard_normal((1, H)).astype(np.float32) * 0.3 + 1.0)
    post_w = (rng.standard_normal((1, H)).astype(np.float32) * 0.3 + 1.0)
    gate_a = (1.0 / (1.0 + np.exp(-rng.standard_normal((1, H))))).astype(np.float32)
    gate_b = (1.0 / (1.0 + np.exp(-rng.standard_normal((1, H))))).astype(np.float32)
    next_pre_w = (rng.standard_normal((1, H)).astype(np.float32) * 0.3 + 1.0)

    got_h, got_n = StandaloneKernel(
        func=ergo_moe_post_norm_gate_pre_norm_kernel.func,
        target="trn2",
        _enable_simulation=True,
        lnc=2,
    )(
        routed=routed,
        shared=shared,
        residual=residual,
        shared_w=shared_w,
        post_w=post_w,
        gate_a=gate_a,
        gate_b=gate_b,
        next_pre_w=next_pre_w,
        eps=EPS,
        next_out_bf16=True,
    )
    ref_b = torch.from_numpy(routed) + rms_norm_fp32(
        torch.from_numpy(shared), torch.from_numpy(shared_w).squeeze(0), EPS
    )
    ref_h = torch.from_numpy(gate_a) * rms_norm_fp32(
        ref_b, torch.from_numpy(post_w).squeeze(0), EPS
    ) + torch.from_numpy(gate_b) * torch.from_numpy(residual)
    ref_n = rms_norm_fp32(ref_h, torch.from_numpy(next_pre_w).squeeze(0), EPS).to(torch.bfloat16)
    torch.testing.assert_close(torch.from_numpy(np.asarray(got_h, np.float32).copy()), ref_h, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(
        torch.from_numpy(np.asarray(got_n, np.float32).copy()).to(torch.bfloat16), ref_n, rtol=1e-2, atol=2e-2
    )


@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("ERGO_RUN_BIRSIM") != "1", reason="opt-in: set ERGO_RUN_BIRSIM=1")
@pytest.mark.parametrize("T", [16, 64, 2048])
def test_norm_gate_birsim_production_shape(T):
    from nki.framework.compiled import StandaloneKernel

    H = 8192
    rng = np.random.default_rng(700 + T)
    branch = rng.standard_normal((T, H)).astype(np.float32) * 1.5
    residual = rng.standard_normal((T, H)).astype(np.float32) * 1.5
    post_w = (rng.standard_normal((1, H)).astype(np.float32) * 0.3 + 1.0)
    gate_a = (1.0 / (1.0 + np.exp(-rng.standard_normal((1, H))))).astype(np.float32)
    gate_b = (1.0 / (1.0 + np.exp(-rng.standard_normal((1, H))))).astype(np.float32)
    pre_w = (rng.standard_normal((1, H)).astype(np.float32) * 0.3 + 1.0)

    got_h, got_n = StandaloneKernel(
        func=ergo_post_norm_gate_pre_norm_kernel.func, target="trn2", _enable_simulation=True, lnc=2
    )(branch=branch, residual=residual, post_w=post_w, gate_a=gate_a, gate_b=gate_b, pre_w=pre_w, eps=EPS)
    ref_h = torch.from_numpy(gate_a) * rms_norm_fp32(
        torch.from_numpy(branch), torch.from_numpy(post_w).squeeze(0), EPS
    ) + torch.from_numpy(gate_b) * torch.from_numpy(residual)
    ref_n = rms_norm_fp32(ref_h, torch.from_numpy(pre_w).squeeze(0), EPS).to(torch.bfloat16)
    torch.testing.assert_close(torch.from_numpy(np.asarray(got_h, np.float32).copy()), ref_h, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(
        torch.from_numpy(np.asarray(got_n, np.float32).copy()).to(torch.bfloat16), ref_n, rtol=1e-2, atol=2e-2
    )
    if T == 64:
        got_rms = StandaloneKernel(
            func=ergo_rmsnorm_kernel.func, target="trn2", _enable_simulation=True, lnc=2
        )(x=branch, weight=pre_w, eps=EPS, out_bf16=True)
        ref_rms = rms_norm_fp32(torch.from_numpy(branch), torch.from_numpy(pre_w).squeeze(0), EPS).to(torch.bfloat16)
        torch.testing.assert_close(
            torch.from_numpy(np.asarray(got_rms, np.float32).copy()).to(torch.bfloat16),
            ref_rms,
            rtol=1e-2,
            atol=2e-2,
        )
        got_pg = StandaloneKernel(
            func=ergo_post_norm_gate_kernel.func, target="trn2", _enable_simulation=True, lnc=2
        )(branch=branch, residual=residual, post_w=post_w, gate_a=gate_a, gate_b=gate_b, eps=EPS)
        torch.testing.assert_close(
            torch.from_numpy(np.asarray(got_pg, np.float32).copy()), ref_h, rtol=1e-4, atol=1e-4
        )


@pytest.mark.parametrize("last_attn_only", [False, True])
def test_ergo_model_fused_chain_parity_with_aux(monkeypatch, last_attn_only):
    """End-to-end multi-layer ErgoModel parity (dense L0 + MoE L1/L2 + final norm + DSpark aux).

    Verifies that VLLM_NEURON_ERGO_FUSED_NORM_GATE=1 chains cross-layer input_layernorm,
    fuses MoE shared_norm + routed_add + post_ffn_norm + residual_gate + next pre_norm
    (and final model.norm), and preserves both final FP32 hidden_states and BF16 aux states.
    """
    import types

    import libtorch_neuronx_lite.nki.nki_hop as hop
    import vllm.distributed.parallel_state as vllm_ps
    from contrib.models.ergo.src import attention as ergo_attention
    from contrib.models.ergo.src import model as ergo_model
    from contrib.models.ergo.src import moe as ergo_moe
    from contrib.models.ergo.src.config import ErgoConfig, ErgoHFConfig

    dummy_group = types.SimpleNamespace(world_size=1, rank_in_group=0, device_group=None)
    monkeypatch.setattr(ergo_model, "get_tp_group", lambda: dummy_group)
    monkeypatch.setattr(ergo_attention, "get_tp_group", lambda: dummy_group)
    monkeypatch.setattr(ergo_moe, "get_tp_group", lambda: dummy_group)
    monkeypatch.setattr(vllm_ps, "get_dcp_group", lambda: dummy_group)
    monkeypatch.setattr(ergo_moe, "_REFERENCE", True)

    H, T = 256, 12
    cfg = ErgoConfig.from_configs(
        ErgoHFConfig(
            hidden_size=H,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,
            first_dense_intermediate_size=128,
            moe_intermediate_size=64,
            shared_intermediate_size=128,
            num_experts=4,
            num_experts_per_tok=2,
            vocab_size=64,
        )
    )
    model = ergo_model.ErgoModel(cfg)
    model.aux_hidden_state_layers = [1, 2]
    model.layers[-1].attn_only = last_attn_only

    g = torch.Generator().manual_seed(1234)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dtype in (torch.float8_e5m2, torch.float8_e4m3fn):
                p.copy_((torch.randn(p.shape, generator=g) * 0.25).to(p.dtype))
            elif "norm" in name or "scale" in name:
                p.copy_((torch.randn(p.shape, generator=g) * 0.1 + 1.0).to(p.dtype))
            elif "branch" in name or "residual" in name:
                p.copy_(torch.sigmoid(torch.randn(p.shape, generator=g)).to(p.dtype))
            else:
                p.copy_((torch.randn(p.shape, generator=g) * 0.1).to(p.dtype))

    # Lightweight deterministic stand-ins for attention & embedding (we test the full norm/gate/FFN chain).
    emb_table = torch.randn((64, H), generator=g, dtype=torch.float32) * 0.5
    monkeypatch.setattr(model.embed_tokens, "forward", lambda ids, **kw: emb_table[ids])
    for idx, layer in enumerate(model.layers):
        w_attn = torch.randn((H, H), generator=g, dtype=torch.bfloat16) * 0.05
        layer.self_attn.forward = (
            lambda x, positions, pe, md, is_decode, w=w_attn: (x @ w).float()
        )

    input_ids = torch.arange(T, dtype=torch.int64)
    positions = torch.arange(T, dtype=torch.int64)

    # 1. Reference (unfused)
    monkeypatch.setattr(ergo_model, "_FUSED_NORM_GATE", False)
    with torch.no_grad():
        ref_hidden, ref_aux = model(input_ids, positions, None, rank=0, is_decode=True)

    # 2. Fused NKI chain via nki.simulate
    calls: list[str] = []

    class _SimWrap:
        def __init__(self, kernel):
            self._kernel = kernel

        def __getitem__(self, _grid):
            def _invoke(*args, **kwargs):
                calls.append(self._kernel.func.__name__)
                res = nki.simulate(self._kernel)(*args, **kwargs)
                if isinstance(res, tuple):
                    return tuple(torch.as_tensor(r) for r in res)
                return torch.as_tensor(res)

            return _invoke

    monkeypatch.setattr(hop, "wrap_nki", lambda kernel: _SimWrap(kernel))
    import vllm_neuron.utils.neuron_utils as neuron_utils

    monkeypatch.setattr(neuron_utils, "can_run_kernel", lambda _x: True)
    monkeypatch.setattr(ergo_model, "_FUSED_NORM_GATE", True)
    with torch.no_grad():
        got_hidden, got_aux = model(input_ids, positions, None, rank=0, is_decode=True)

    assert got_hidden.dtype == torch.float32 and ref_hidden.dtype == torch.float32
    assert got_aux is not None and ref_aux is not None and got_aux.dtype == torch.bfloat16
    torch.testing.assert_close(got_hidden, ref_hidden, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(got_aux, ref_aux, rtol=1e-2, atol=2e-2)

    expected_calls = [
        "ergo_rmsnorm_kernel",
        "ergo_post_norm_gate_pre_norm_kernel",
        "ergo_post_norm_gate_pre_norm_kernel",
        "ergo_post_norm_gate_pre_norm_kernel",
        "ergo_moe_post_norm_gate_pre_norm_kernel",
        "ergo_post_norm_gate_pre_norm_kernel",
    ]
    if not last_attn_only:
        expected_calls.append("ergo_moe_post_norm_gate_pre_norm_kernel")
    assert calls == expected_calls


