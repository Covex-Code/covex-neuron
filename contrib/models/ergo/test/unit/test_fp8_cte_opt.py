# SPDX-License-Identifier: Apache-2.0
"""Unit, wiring, and real LNC=2 NKI simulator parity tests for Optimization 4:
Adaptive Weight-Stationary Multi-Block (B=128/256/512) + In-Kernel Compaction
FP8 Prefill MoE Kernel (``kernels/moe_cte_fp8_opt.py``, ``VLLM_NEURON_ERGO_FP8_CTE_OPT``).
"""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest
import torch

from ergo_neuron import moe as M
from ergo_neuron.config import ErgoConfig
from ergo_neuron.kernels.moe_cte_fp8_opt import (
    SBUF_BUDGET,
    ergo_moe_cte_fp8_opt_kernel,
    fp8_cte_opt_sbuf_bytes,
)


def _make_fp8_weights(rng: np.random.Generator, E: int, H: int, I: int, fmt: str):
    """Create random FP8 (e5m2 or e4m3) routed expert weights matching ErgoMoE layout."""
    ml_dtypes = pytest.importorskip("ml_dtypes")
    np_dt = ml_dtypes.float8_e5m2 if fmt == "e5m2" else ml_dtypes.float8_e4m3fn
    torch_dt = torch.float8_e5m2 if fmt == "e5m2" else torch.float8_e4m3fn

    # Keep values well inside FP8 normal range to avoid overflow/saturation noise
    up_raw = rng.uniform(-1.5, 1.5, size=(E, H, I)).astype(np.float32)
    dn_raw = rng.uniform(-1.5, 1.5, size=(E, I, H)).astype(np.float32)
    up_np = up_raw.astype(np_dt)
    dn_np = dn_raw.astype(np_dt)
    # Power-of-two per-output-channel scales (exact Ergo FP8 convention)
    up_sc = np.exp2(rng.integers(-3, 2, size=(E, I))).astype(np.float32)
    dn_sc = np.exp2(rng.integers(-3, 2, size=(E, H))).astype(np.float32)
    norm = rng.uniform(0.5, 1.5, size=(E, H)).astype(np.float32)
    return up_np, up_sc, dn_np, dn_sc, norm, torch_dt


def _ref_fp64(x_bf16, comb, up_np, up_sc, dn_np, dn_sc, norm, eps=1e-6):
    xf = x_bf16.to(torch.float64).numpy()
    out = np.zeros_like(xf, dtype=np.float64)
    E = up_np.shape[0]
    for e in range(E):
        wu = up_np[e].astype(np.float64) * up_sc[e][None, :].astype(np.float64)
        wd = dn_np[e].astype(np.float64) * dn_sc[e][None, :].astype(np.float64)
        h_pre = np.maximum(xf @ wu, 0.0)
        h_sq = (h_pre * h_pre).astype(np.float32)
        h_bf16 = torch.from_numpy(h_sq).to(torch.bfloat16).to(torch.float64).numpy()
        y = h_bf16 @ wd
        r = 1.0 / np.sqrt(np.mean(y * y, axis=-1, keepdims=True) + eps)
        out += (y * r * norm[e][None, :].astype(np.float64)) * comb[:, e : e + 1].astype(np.float64)
    return out.astype(np.float32)


def _sim_run(x_t, comb, up_np, up_sc, dn_np, dn_sc, norm, **kw):
    nki = pytest.importorskip("nki")
    ml_dtypes = pytest.importorskip("ml_dtypes")
    x_np = x_t.view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
    return nki.simulate(ergo_moe_cte_fp8_opt_kernel)[2](
        x_np, comb, up_np, up_sc, dn_np, dn_sc, norm, **kw
    )


def test_default_flag_is_off(monkeypatch):
    monkeypatch.delenv("VLLM_NEURON_ERGO_FP8_CTE_OPT", raising=False)
    assert M.fp8_cte_opt() is False


def test_sbuf_budget_production_shapes():
    for kw in [
        dict(T=2048, H=8192, I=4096, E=4, hc_b128=2048, hc_b256=2048, hc_b512=1024, nbuf=2, up_g=4, dn_g=4, max_block_tiles=4),
        dict(T=2048, H=8192, I=4096, E=4, hc_b128=2048, hc_b256=1024, hc_b512=1024, nbuf=2, up_g=4, dn_g=4, max_block_tiles=4),
        dict(T=1024, H=8192, I=4096, E=4),
        dict(T=512, H=8192, I=4096, E=4),
        dict(T=256, H=8192, I=4096, E=4),
        dict(T=192, H=8192, I=4096, E=4),
    ]:
        sb = fp8_cte_opt_sbuf_bytes(**kw)
        assert sb <= SBUF_BUDGET, f"{kw} -> {sb / 1024:.1f} KiB > {SBUF_BUDGET / 1024:.1f} KiB"


def test_wiring_dispatch_fp8_cte_opt_vs_baseline(monkeypatch):
    class _FakeGroup:
        world_size = 1
        rank_in_group = 0

    cfg = ErgoConfig(
        hidden_size=1024,
        moe_intermediate_size=1024,
        shared_intermediate_size=1024,
        num_experts=4,
        num_experts_per_tok=2,
        num_hidden_layers=1,
    )
    monkeypatch.setattr(M, "get_tp_group", lambda: _FakeGroup())
    monkeypatch.setattr(M, "_EXPERTS_MXFP4", False)

    calls = []

    class _Recorder:
        def __init__(self, fn):
            self.fn = fn

        def __getitem__(self, grid):
            return self

        def __call__(self, *a, **kw):
            calls.append((self.fn.__name__, sorted(kw.keys())))
            x = kw.get("hidden_states", a[0] if a else None)
            return torch.zeros_like(x, dtype=torch.float32)

    import libtorch_neuronx_lite.nki.nki_hop as nh

    monkeypatch.setattr(nh, "wrap_nki", lambda fn: _Recorder(fn))

    x = torch.zeros(256, 1024, dtype=torch.bfloat16)
    comb = torch.zeros(256, 4, dtype=torch.float32)

    # Flag ON -> bypasses build_blockwise_mapping and calls ergo_moe_cte_fp8_opt_kernel (always fp32 out)
    monkeypatch.setenv("VLLM_NEURON_ERGO_FP8_CTE_OPT", "1")
    monkeypatch.setattr(M, "_PREFILL_FP32_ACC", False)
    mod_on = M.ErgoMoE(cfg)
    out_on = mod_on._routed_blocksparse(x, comb)
    assert out_on.shape == (256, 1024) and out_on.dtype == torch.float32
    assert len(calls) == 1 and calls[0][0] == "ergo_moe_cte_fp8_opt_kernel"
    assert "comb" in calls[0][1] and "token_position_to_id" not in calls[0][1]

    # Flag ON with SA-3 fp32_acc=True -> returns fp32 directly
    calls.clear()
    monkeypatch.setattr(M, "_PREFILL_FP32_ACC", True)
    out_fp32 = mod_on._routed_blocksparse(x, comb)
    assert out_fp32.shape == (256, 1024) and out_fp32.dtype == torch.float32
    assert len(calls) == 1 and calls[0][0] == "ergo_moe_cte_fp8_opt_kernel"

    # Flag OFF -> calls build_blockwise_mapping + baseline ergo_moe_cte_kernel
    calls.clear()
    monkeypatch.setenv("VLLM_NEURON_ERGO_FP8_CTE_OPT", "0")
    monkeypatch.setenv("VLLM_NEURON_ERGO_MOE_PREFILL_BLOCK", "256")
    nf = types.ModuleType("vllm_neuron.functional")
    nf.build_blockwise_mapping = lambda **kw: (
        torch.zeros(256 * 4, 1),
        torch.full((256,), -1, dtype=torch.int32),
        torch.zeros(1, dtype=torch.int32),
        torch.zeros(1, dtype=torch.int32),
    )
    monkeypatch.setitem(sys.modules, "vllm_neuron.functional", nf)
    monkeypatch.setattr(sys.modules["vllm_neuron"], "functional", nf, raising=False)
    mod_off = M.ErgoMoE(cfg)
    out_base = mod_off._routed_blocksparse(x, comb)
    assert out_base.shape == (256, 1024)
    assert len(calls) == 1 and calls[0][0] == "ergo_moe_cte_kernel"


@pytest.mark.parametrize("fmt", ["e5m2", "e4m3"])
def test_sim_adaptive_all_block_sizes_both_fp8_formats(fmt):
    """Real LNC=2 NKI simulation hitting B=128, B=256, B=512 (with pad), B=512+128, and empty."""
    rng = np.random.default_rng(303 if fmt == "e5m2" else 404)
    T, H, I, E = 640, 1024, 1024, 5
    up_np, up_sc, dn_np, dn_sc, norm, _ = _make_fp8_weights(rng, E, H, I, fmt)
    x_t = torch.from_numpy(rng.standard_normal((T, H)).astype(np.float32)).to(torch.bfloat16)

    # Counts:
    #   e=0: 0   (empty)
    #   e=1: 64  (B=128 partial tile)
    #   e=2: 129 (B=256)
    #   e=3: 384 (B=512 with 4th tile -1)
    #   e=4: 640 (B=512 + B=128)
    comb = np.zeros((T, E), dtype=np.float32)
    comb[rng.choice(T, 64, replace=False), 1] = rng.uniform(0.1, 0.9, size=64)
    comb[rng.choice(T, 129, replace=False), 2] = rng.uniform(0.1, 0.9, size=129)
    comb[rng.choice(T, 384, replace=False), 3] = rng.uniform(0.1, 0.9, size=384)
    comb[:, 4] = rng.uniform(0.1, 0.9, size=T)

    ref = _ref_fp64(x_t, comb, up_np, up_sc, dn_np, dn_sc, norm, eps=1e-6)
    got = _sim_run(
        x_t, comb, up_np, up_sc, dn_np, dn_sc, norm,
        eps=1e-6, hc_b128=1024, hc_b256=1024, hc_b512=1024,
        nbuf=2, up_g=4, dn_g=4, dge="hw2", max_block_tiles=4,
    )
    rel = np.linalg.norm(got - ref) / (np.linalg.norm(ref) + 1e-12)
    assert rel < 1e-3, f"fmt={fmt} rel_err={rel}"


def test_sim_empty_and_non_mult_128_and_many_experts():
    rng = np.random.default_rng(505)
    H, I = 1024, 1024
    # 1) All-zero routing -> exact zeros
    up_np, up_sc, dn_np, dn_sc, norm, _ = _make_fp8_weights(rng, 4, H, I, "e5m2")
    x_t = torch.from_numpy(rng.standard_normal((256, H)).astype(np.float32)).to(torch.bfloat16)
    got_empty = _sim_run(
        x_t, np.zeros((256, 4), dtype=np.float32), up_np, up_sc, dn_np, dn_sc, norm,
        eps=1e-6, hc_b128=1024, hc_b256=1024, hc_b512=1024,
    )
    assert np.max(np.abs(got_empty)) == 0.0

    # 2) Non-multiple-of-128 T=197
    comb_v = np.zeros((197, 4), dtype=np.float32)
    comb_v[rng.choice(197, 1, replace=False), 0] = 0.65
    comb_v[rng.choice(197, 150, replace=False), 2] = rng.uniform(0.1, 0.9, size=150)
    ref_v = _ref_fp64(x_t[:197], comb_v, up_np, up_sc, dn_np, dn_sc, norm, eps=1e-6)
    got_v = _sim_run(
        x_t[:197], comb_v, up_np, up_sc, dn_np, dn_sc, norm,
        eps=1e-6, hc_b128=1024, hc_b256=1024, hc_b512=1024,
    )
    rel_v = np.linalg.norm(got_v - ref_v) / (np.linalg.norm(ref_v) + 1e-12)
    assert rel_v < 1e-3, f"T=197 rel_err={rel_v}"

    # 3) E = 10 (> 8 GpSimd lanes -> multi-group nonzero_with_count loop)
    up10, usc10, dn10, dsc10, norm10, _ = _make_fp8_weights(rng, 10, H, I, "e5m2")
    comb10 = np.zeros((160, 10), dtype=np.float32)
    comb10[rng.choice(160, 20, replace=False), 0] = 0.5
    comb10[rng.choice(160, 140, replace=False), 9] = 0.8
    ref10 = _ref_fp64(x_t[:160], comb10, up10, usc10, dn10, dsc10, norm10, eps=1e-6)
    got10 = _sim_run(
        x_t[:160], comb10, up10, usc10, dn10, dsc10, norm10,
        eps=1e-6, hc_b128=1024, hc_b256=1024, hc_b512=1024,
    )
    rel10 = np.linalg.norm(got10 - ref10) / (np.linalg.norm(ref10) + 1e-12)
    assert rel10 < 1e-3, f"E=10 rel_err={rel10}"
