# SPDX-License-Identifier: Apache-2.0
"""Unit, NKI-simulator, and opt-in Trn2 LNC=2 BIRSim tests for Opt #6:
K3 static Dense-4 mid-T decode/verify MoE kernel (``ergo_moe_mid_t_kernel``) and
analytical straggler crossover (``VLLM_NEURON_ERGO_DENSE4_MIN_T``,
``VLLM_NEURON_ERGO_DENSE4_AUTO_CROSSOVER``)."""

from __future__ import annotations

import os
import shutil
import subprocess

import numpy as np
import pytest
import torch

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

ml_dtypes = pytest.importorskip("ml_dtypes")
nki = pytest.importorskip("nki")
nisa = pytest.importorskip("nki.isa")

from ergo_neuron.config import ErgoConfig  # noqa: E402
from ergo_neuron.kernels.moe_tkg import ergo_moe_mid_t_kernel  # noqa: E402
from ergo_neuron.moe import (  # noqa: E402
    ErgoMoE,
    compute_expected_max_busy_experts,
    dense4_auto_crossover,
    dense4_min_t,
    resolve_dense4_min_t,
)
from ergo_neuron.mxfp4 import mxfp4_dequant_reference, mxfp4_to_fp8_rows  # noqa: E402

BF16 = ml_dtypes.bfloat16
_NP_FP8 = {
    torch.float8_e5m2: ml_dtypes.float8_e5m2,
    torch.float8_e4m3fn: ml_dtypes.float8_e4m3,
}


def _to_np(t: torch.Tensor):
    if t.dtype in _NP_FP8:
        return t.contiguous().view(torch.uint8).numpy().view(_NP_FP8[t.dtype])
    if t.dtype == torch.bfloat16:
        return t.contiguous().view(torch.int16).numpy().view(BF16)
    return t.contiguous().numpy()


def _make_experts(E: int, H: int, I: int, seed: int, fmt: str = "e5m2", lo: int = 116, hi: int = 125):
    rng = np.random.default_rng(seed)
    ub = torch.from_numpy(rng.integers(0, 256, (E, I, H // 2), dtype=np.uint8))
    us = torch.from_numpy(rng.integers(lo, hi + 1, (E, I, H // 32), dtype=np.uint8))
    db = torch.from_numpy(rng.integers(0, 256, (E, H, I // 2), dtype=np.uint8))
    ds = torch.from_numpy(rng.integers(lo, hi + 1, (E, H, I // 32), dtype=np.uint8))
    up, up_s, dn, dn_s = [], [], [], []
    for e in range(E):
        w, r, n = mxfp4_to_fp8_rows(ub[e], us[e], fmt)
        assert n == 0
        up.append(w.t().contiguous())
        up_s.append(r)
        w, r, n = mxfp4_to_fp8_rows(db[e], ds[e], fmt)
        assert n == 0
        dn.append(w.t().contiguous())
        dn_s.append(r)
    return (
        dict(up=torch.stack(up), up_s=torch.stack(up_s), dn=torch.stack(dn), dn_s=torch.stack(dn_s)),
        dict(ub=ub, us=us, db=db, ds=ds),
    )


def _reference_dense4(x: torch.Tensor, comb: torch.Tensor, orig: dict, norm_w: torch.Tensor, eps: float):
    T, H = x.shape
    E = comb.shape[1]
    ref = torch.zeros(T, H, dtype=torch.float32)
    for e in range(E):
        wu = mxfp4_dequant_reference(orig["ub"][e], orig["us"][e])
        h = torch.relu(x.float() @ wu.t()).square()
        wd = mxfp4_dequant_reference(orig["db"][e], orig["ds"][e])
        y = h @ wd.t()
        y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps) * norm_w[e]
        ref = ref + y * comb[:, e : e + 1]
    return ref


def _rel_err(got: torch.Tensor, ref: torch.Tensor) -> float:
    denom = float(ref.abs().max())
    return float((got - ref).abs().max()) if denom == 0.0 else float((got - ref).abs().max()) / denom


class _MatmulLog:
    def __init__(self):
        self.calls: list[tuple[str, str, bool, str]] = []

    def __enter__(self):
        self._orig = nisa.nc_matmul
        log = self

        def spy(*args, **kw):
            stat = kw.get("stationary", args[1] if len(args) > 1 else None)
            mov = kw.get("moving", args[2] if len(args) > 2 else None)
            s_dt = str(getattr(stat, "dtype", "?"))
            m_dt = str(getattr(mov, "dtype", "?"))
            perf = str(kw.get("perf_mode", "none"))
            log.calls.append((s_dt, m_dt, ("float8" in s_dt and "float8" in m_dt), perf))
            return log._orig(*args, **kw)

        nisa.nc_matmul = spy
        return self

    def __exit__(self, *exc):
        nisa.nc_matmul = self._orig

    def fp8_x_fp8(self):
        return [c for c in self.calls if c[2] or "double" in c[3].lower()]


# ---------------------------------------------------------------------------
# 1. Switch parsing & analytical straggler crossover
# ---------------------------------------------------------------------------


def test_dense4_default_off(monkeypatch):
    monkeypatch.delenv("VLLM_NEURON_ERGO_DENSE4_MIN_T", raising=False)
    monkeypatch.delenv("VLLM_NEURON_ERGO_DENSE4_AUTO_CROSSOVER", raising=False)
    assert dense4_min_t() == 0
    assert dense4_auto_crossover() is False
    assert resolve_dense4_min_t(256, 8, 64) == 0


def test_dense4_explicit_and_auto_crossover(monkeypatch):
    monkeypatch.delenv("VLLM_NEURON_ERGO_DENSE4_MIN_T", raising=False)
    monkeypatch.setenv("VLLM_NEURON_ERGO_DENSE4_AUTO_CROSSOVER", "1")
    # At Ergo TP=64 (E=256, top_k=8, El=4), E[max busy] crosses 3.5 around T=16
    t_cross = resolve_dense4_min_t(256, 8, 64)
    assert 12 <= t_cross <= 20
    assert compute_expected_max_busy_experts(t_cross, 256, 8, 64) >= 3.5
    assert compute_expected_max_busy_experts(t_cross - 1, 256, 8, 64) < 3.5

    # Explicit DENSE4_MIN_T takes precedence when non-zero
    monkeypatch.setenv("VLLM_NEURON_ERGO_DENSE4_MIN_T", "32")
    assert resolve_dense4_min_t(256, 8, 64) == 32


@pytest.mark.parametrize("bad", ["-1", "129", "abc", "true"])
def test_dense4_min_t_invalid_raises(monkeypatch, bad):
    monkeypatch.setenv("VLLM_NEURON_ERGO_DENSE4_MIN_T", bad)
    with pytest.raises(ValueError, match="VLLM_NEURON_ERGO_DENSE4_MIN_T"):
        dense4_min_t()


# ---------------------------------------------------------------------------
# 2. ErgoMoE.forward_routed dispatch wiring
# ---------------------------------------------------------------------------


class _FakeTP:
    world_size = 64
    rank_in_group = 0
    rank_in_group_tensor = None


def test_forward_routed_dense4_dispatch_and_fallbacks(monkeypatch):
    import ergo_neuron.moe as moe_mod

    monkeypatch.setattr(moe_mod, "get_tp_group", lambda: _FakeTP())
    monkeypatch.setattr(moe_mod, "_REFERENCE", False)
    monkeypatch.setattr(moe_mod, "_EXPERTS_MXFP4", False)
    monkeypatch.setattr(moe_mod, "_COMPACT", False)
    monkeypatch.setattr(moe_mod, "_ROWS_KERNEL", False)

    cfg = ErgoConfig(
        hidden_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        num_experts=256,
        num_experts_per_tok=8,
        moe_intermediate_size=256,
        shared_intermediate_size=256,
        vocab_size=512,
        max_position_embeddings=512,
    )
    moe = ErgoMoE(cfg)
    seen: list[str] = []
    monkeypatch.setattr(moe, "_routed_tkg", lambda x, c: (seen.append("tkg"), torch.zeros_like(x, dtype=torch.float32))[1])
    monkeypatch.setattr(
        moe, "_routed_tkg_chunks", lambda x, c: (seen.append("tkg_chunks"), torch.zeros_like(x, dtype=torch.float32))[1]
    )
    monkeypatch.setattr(
        moe, "_routed_dense4", lambda x, c: (seen.append("dense4"), torch.zeros_like(x, dtype=torch.float32))[1]
    )
    monkeypatch.setattr(
        moe, "_routed_blocksparse", lambda x, c: (seen.append("blocksparse"), torch.zeros_like(x, dtype=torch.float32))[1]
    )

    def run_t(T: int) -> str:
        seen.clear()
        moe.forward_routed(torch.zeros(T, 256, dtype=torch.bfloat16))
        return seen[-1]

    # Default off: upstream/branch moe_path dispatch unchanged (never dense4)
    monkeypatch.delenv("VLLM_NEURON_ERGO_DENSE4_MIN_T", raising=False)
    monkeypatch.delenv("VLLM_NEURON_ERGO_DENSE4_AUTO_CROSSOVER", raising=False)
    assert run_t(1) == "tkg"
    assert run_t(16) == "tkg"
    assert run_t(64) == moe_mod.moe_path(64, False)
    assert run_t(128) == moe_mod.moe_path(128, False)
    assert run_t(256) == "blocksparse"

    # Explicit DENSE4_MIN_T=16: T < 16 stays tkg, 16..128 uses dense4, >=129 stays blocksparse
    monkeypatch.setenv("VLLM_NEURON_ERGO_DENSE4_MIN_T", "16")
    assert run_t(8) == "tkg"
    assert run_t(16) == "dense4"
    assert run_t(32) == "dense4"
    assert run_t(64) == "dense4"
    assert run_t(128) == "dense4"
    assert run_t(256) == "blocksparse"

    # Auto crossover: triggers at analytical T_cross (16 for E=256, K=8, TP=64)
    monkeypatch.delenv("VLLM_NEURON_ERGO_DENSE4_MIN_T", raising=False)
    monkeypatch.setenv("VLLM_NEURON_ERGO_DENSE4_AUTO_CROSSOVER", "1")
    t_cross = resolve_dense4_min_t(256, 8, 64)
    assert run_t(t_cross - 1) == "tkg"
    assert run_t(t_cross) == "dense4"
    assert run_t(64) == "dense4"

    # Batch 1 flags must NOT implicitly enable dense4
    monkeypatch.delenv("VLLM_NEURON_ERGO_DENSE4_AUTO_CROSSOVER", raising=False)
    monkeypatch.setenv("VLLM_NEURON_ERGO_TKG_DGE", "hw2")
    monkeypatch.setenv("VLLM_NEURON_ERGO_FUSED_POST_FFN", "1")
    monkeypatch.setenv("VLLM_NEURON_ERGO_FUSED_ROUTER", "1")
    assert run_t(32) == "tkg"
    assert run_t(64) == moe_mod.moe_path(64, False)


# ---------------------------------------------------------------------------
# 3. NKI simulator numerical parity (e5m2 & e4m3, T=1..128, LNC=1 & 2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T", [1, 16, 32, 48, 64, 96, 128])
@pytest.mark.parametrize("fmt", ["e5m2", "e4m3"])
def test_dense4_nki_simulate_parity(T, fmt):
    # Minimal legal shape for moe_tkg: H % 2048 == 0, I / lnc % 512 == 0
    H, I, E = 2048, 1024, 4
    eps = 1e-6
    stored, orig = _make_experts(E, H, I, seed=31 + T, fmt=fmt)
    rng = np.random.default_rng(1000 + T)
    x = torch.from_numpy(rng.standard_normal((T, H)).astype(np.float32)).to(torch.bfloat16)
    norm_w = torch.from_numpy((1.0 + 0.1 * rng.standard_normal((E, H))).astype(np.float32))
    comb = torch.from_numpy((rng.random((T, E)) * (rng.random((T, E)) > 0.35)).astype(np.float32))
    # Force last row (when T > 1) to be unrouted padding (all-zero comb -> exact zero output)
    if T > 1:
        comb[-1] = 0.0
    else:
        comb[0, 0] = 0.75

    log = _MatmulLog()
    with log:
        out = nki.simulate(ergo_moe_mid_t_kernel)[2](
            x=_to_np(x),
            up_weight=_to_np(stored["up"]),
            up_scale=stored["up_s"].numpy(),
            down_weight=_to_np(stored["dn"]),
            down_scale=stored["dn_s"].numpy(),
            expert_norm=norm_w.numpy(),
            comb=comb.numpy(),
            eps=eps,
            dge="hw2",
            nbuf=2,
        )

    assert out.dtype == np.float32
    got = torch.from_numpy(np.asarray(out, np.float32).copy())
    assert got.shape == (T, H) and not torch.isnan(got).any()
    if T > 1:
        assert float(got[-1].abs().max()) == 0.0
    ref = _reference_dense4(x, comb, orig, norm_w, eps)
    err = _rel_err(got, ref)
    assert err < 0.025, f"K3 dense4 sim T={T} fmt={fmt} max rel err={err:.5f}"
    assert log.calls and not log.fp8_x_fp8(), log.fp8_x_fp8()


# ---------------------------------------------------------------------------
# 4. Opt-in real neuronx-cc Trn2 LNC=2 BIRSim at full Ergo production shape
# ---------------------------------------------------------------------------


def _backend_missing_libs():
    try:
        import neuronxcc
    except ImportError:
        return "neuronxcc is not installed"
    walrus = os.path.join(os.path.dirname(neuronxcc.__file__), "starfish", "bin", "walrus_driver")
    if not os.path.exists(walrus) or shutil.which("ldd") is None:
        return None
    out = subprocess.run(["ldd", walrus], capture_output=True, text=True).stdout
    missing = [line.split()[0] for line in out.splitlines() if "not found" in line]
    return f"walrus_driver needs {', '.join(missing)}" if missing else None


@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("ERGO_RUN_BIRSIM") != "1", reason="opt-in: set ERGO_RUN_BIRSIM=1")
@pytest.mark.parametrize("T,dge", [(16, "hw2"), (32, "hw2"), (64, "auto"), (128, "hw2")])
def test_dense4_birsim_production_shape(T, dge):
    missing = _backend_missing_libs()
    if missing:
        pytest.skip(missing)
    from nki.framework.compiled import StandaloneKernel

    H, I, E = 8192, 4096, 4
    eps = 1e-6
    stored, orig = _make_experts(E, H, I, seed=53 + T, fmt="e5m2")
    rng = np.random.default_rng(200 + T)
    x = torch.from_numpy(rng.standard_normal((T, H)).astype(np.float32)).to(torch.bfloat16)
    norm_w = torch.from_numpy((1.0 + 0.1 * rng.standard_normal((E, H))).astype(np.float32))
    comb = torch.from_numpy((rng.random((T, E)) * (rng.random((T, E)) > 0.3)).astype(np.float32))
    comb[-1] = 0.0

    log = _MatmulLog()
    with log:
        out = StandaloneKernel(
            func=ergo_moe_mid_t_kernel.func,
            target="trn2",
            _enable_simulation=True,
            lnc=2,
        )(
            x=_to_np(x),
            up_weight=_to_np(stored["up"]),
            up_scale=stored["up_s"].numpy(),
            down_weight=_to_np(stored["dn"]),
            down_scale=stored["dn_s"].numpy(),
            expert_norm=norm_w.numpy(),
            comb=comb.numpy(),
            eps=eps,
            dge=dge,
            nbuf=6,
        )

    got = torch.from_numpy(np.asarray(out, np.float32).copy())
    assert got.shape == (T, H) and not torch.isnan(got).any()
    assert float(got[-1].abs().max()) == 0.0
    ref = _reference_dense4(x, comb, orig, norm_w, eps)
    err = _rel_err(got, ref)
    assert err < 0.025, f"BIRSim K3 dense4 T={T} dge={dge} max rel err={err:.5f}"
    assert log.calls and not log.fp8_x_fp8(), log.fp8_x_fp8()
