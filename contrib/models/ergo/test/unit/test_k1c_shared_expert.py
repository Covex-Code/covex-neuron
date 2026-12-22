# SPDX-License-Identifier: Apache-2.0
"""Unit, NKI-simulator, and opt-in Trn2 LNC=2 BIRSim tests for Opt #8:
K1c fused LNC=2 shared-expert kernel (``VLLM_NEURON_ERGO_FUSED_SHARED_EXPERT``)."""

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

from ergo_neuron.config import ErgoConfig  # noqa: E402
from ergo_neuron.kernels.shared_expert import (  # noqa: E402
    ergo_shared_expert_kernel,
    shared_expert_reference,
)
from ergo_neuron.moe import ErgoMoE, fused_shared_expert  # noqa: E402

BF16 = ml_dtypes.bfloat16


def _to_np_bf16(t: torch.Tensor):
    return t.contiguous().view(torch.int16).numpy().view(BF16)


def _from_np_bf16(arr) -> torch.Tensor:
    raw = np.asarray(arr, dtype=BF16).view(np.int16).copy()
    return torch.from_numpy(raw).view(torch.bfloat16)


def _rel_err(got: torch.Tensor, ref: torch.Tensor) -> float:
    g, r = got.float(), ref.float()
    denom = float(r.abs().max())
    return float((g - r).abs().max()) if denom == 0.0 else float((g - r).abs().max()) / denom


# ---------------------------------------------------------------------------
# 1. Default-off & ErgoMoE.forward_shared dispatch wiring
# ---------------------------------------------------------------------------


class _FakeTP:
    world_size = 1
    rank_in_group = 0
    rank_in_group_tensor = None


def _make_moe(monkeypatch, *, H: int = 512, n_shared: int = 128):
    import ergo_neuron.moe as moe_mod

    monkeypatch.setattr(moe_mod, "get_tp_group", lambda: _FakeTP())
    monkeypatch.setattr(moe_mod, "_REFERENCE", False)
    monkeypatch.setattr(moe_mod, "_EXPERTS_MXFP4", False)
    cfg = ErgoConfig(
        hidden_size=H,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=H // 4,
        num_experts=2,
        num_experts_per_tok=1,
        moe_intermediate_size=256,
        shared_intermediate_size=n_shared,
        vocab_size=256,
        max_position_embeddings=256,
    )
    m = ErgoMoE(cfg)
    with torch.no_grad():
        m.shared_up.normal_(std=0.05)
        m.shared_down.normal_(std=0.05)
    return m


def test_default_off_and_opt_in_dispatch(monkeypatch):
    import libtorch_neuronx_lite.nki.nki_hop as nki_hop
    import vllm_neuron.utils.neuron_utils as nu

    moe = _make_moe(monkeypatch, H=512, n_shared=128)
    monkeypatch.setattr(nu, "can_run_kernel", lambda t: True)

    calls: list[tuple[int, int]] = []

    def fake_wrap(kernel):
        assert kernel is ergo_shared_expert_kernel

        class _L:
            def __getitem__(self, grid):
                def _run(**kw):
                    calls.append((grid, kw["x"].shape[0]))
                    return shared_expert_reference(kw["x"], kw["shared_up"], kw["shared_down"])

                return _run

        return _L()

    monkeypatch.setattr(nki_hop, "wrap_nki", fake_wrap)

    x16 = torch.randn(16, 512, dtype=torch.bfloat16)
    x256 = torch.randn(256, 512, dtype=torch.bfloat16)

    # Default off
    monkeypatch.delenv("VLLM_NEURON_ERGO_FUSED_SHARED_EXPERT", raising=False)
    assert fused_shared_expert() is False
    y_off = moe.forward_shared(x16)
    assert calls == []
    assert torch.allclose(y_off.float(), shared_expert_reference(x16, moe.shared_up, moe.shared_down).float())

    # Enabled for T=16 -> uses NKI kernel; T=256 -> falls back to torch
    monkeypatch.setenv("VLLM_NEURON_ERGO_FUSED_SHARED_EXPERT", "1")
    assert fused_shared_expert() is True
    y_on = moe.forward_shared(x16)
    assert calls == [(2, 16)]
    assert torch.allclose(y_on.float(), y_off.float())

    moe.forward_shared(x256)
    assert len(calls) == 1  # T=256 > 128 fell back

    # Non-multiple-of-128 n_shared falls back cleanly
    moe_64 = _make_moe(monkeypatch, H=512, n_shared=64)
    moe_64.forward_shared(x16)
    assert len(calls) == 1

    # Other flags must NOT implicitly enable K1c
    monkeypatch.delenv("VLLM_NEURON_ERGO_FUSED_SHARED_EXPERT", raising=False)
    monkeypatch.setenv("VLLM_NEURON_ERGO_FUSED_ROUTER", "1")
    monkeypatch.setenv("VLLM_NEURON_ERGO_FUSED_POST_FFN", "1")
    monkeypatch.setenv("VLLM_NEURON_ERGO_DENSE4_MIN_T", "16")
    moe.forward_shared(x16)
    assert len(calls) == 1


# ---------------------------------------------------------------------------
# 2. NKI simulator numerical parity (T=1..128, n=128/256, LNC=1/2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T", [1, 2, 7, 16, 32, 64, 128])
@pytest.mark.parametrize("n,lnc", [(128, 2), (256, 2), (128, 1)])
def test_k1c_nki_simulate_parity(T, n, lnc):
    H = 1024
    rng = np.random.default_rng(1000 + T * 13 + n + lnc)
    x = torch.from_numpy((rng.standard_normal((T, H)) * 0.5).astype(np.float32)).to(torch.bfloat16)
    w_up = torch.from_numpy((rng.standard_normal((H, n)) * 0.05).astype(np.float32)).to(torch.bfloat16)
    w_dn = torch.from_numpy((rng.standard_normal((n, H)) * 0.05).astype(np.float32)).to(torch.bfloat16)

    out = nki.simulate(ergo_shared_expert_kernel)[lnc](
        x=_to_np_bf16(x),
        shared_up=_to_np_bf16(w_up),
        shared_down=_to_np_bf16(w_dn),
    )
    assert out.dtype == BF16
    got = _from_np_bf16(out)
    ref = shared_expert_reference(x, w_up, w_dn)
    assert got.shape == (T, H) and not torch.isnan(got.float()).any()
    err = _rel_err(got, ref)
    assert err < 0.02, f"K1c sim T={T} n={n} lnc={lnc} max rel err={err:.5f}"


# ---------------------------------------------------------------------------
# 3. Opt-in real neuronx-cc Trn2 LNC=2 BIRSim at full Ergo production shape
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
@pytest.mark.parametrize("T", [1, 16, 32, 64, 128])
def test_k1c_birsim_production_shape(T):
    missing = _backend_missing_libs()
    if missing:
        pytest.skip(missing)
    from nki.framework.compiled import StandaloneKernel

    H, n = 8192, 128  # Ergo production: shared_intermediate_size=8192 / TP=64 = 128
    rng = np.random.default_rng(700 + T)
    x = torch.from_numpy((rng.standard_normal((T, H)) * 0.5).astype(np.float32)).to(torch.bfloat16)
    w_up = torch.from_numpy((rng.standard_normal((H, n)) * 0.03).astype(np.float32)).to(torch.bfloat16)
    w_dn = torch.from_numpy((rng.standard_normal((n, H)) * 0.03).astype(np.float32)).to(torch.bfloat16)

    out = StandaloneKernel(
        func=ergo_shared_expert_kernel.func,
        target="trn2",
        _enable_simulation=True,
        lnc=2,
    )(
        x=_to_np_bf16(x),
        shared_up=_to_np_bf16(w_up),
        shared_down=_to_np_bf16(w_dn),
    )
    got = _from_np_bf16(out)
    ref = shared_expert_reference(x, w_up, w_dn)
    assert got.shape == (T, H) and not torch.isnan(got.float()).any()
    err = _rel_err(got, ref)
    assert err < 0.02, f"BIRSim K1c T={T} H={H} n={n} max rel err={err:.5f}"
