# SPDX-License-Identifier: Apache-2.0
"""Unit, wiring, and NKI simulator tests for Post-Matmul Block Scaling MXFP4 decode
kernels (``kernels/moe_tkg_mx_opt.py``, ``VLLM_NEURON_ERGO_MXFP4_POST_SCALE``).

Works both inside a full vLLM/Neuron environment and standalone with
``pytest --noconftest``.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import types
from dataclasses import dataclass

import numpy as np
import pytest
import torch

from ergo_neuron import mx4
from ergo_neuron.mxfp4 import mxfp4_to_fp8_rows


def _ensure_stubs():
    def _missing(name: str) -> bool:
        try:
            return name not in sys.modules and importlib.util.find_spec(name) is None
        except (ModuleNotFoundError, ValueError):
            return name not in sys.modules

    def _pkg(name: str) -> types.ModuleType:
        parts = name.split(".")
        for i in range(1, len(parts) + 1):
            sub = ".".join(parts[:i])
            if sub not in sys.modules:
                mod = types.ModuleType(sub)
                mod.__path__ = []
                sys.modules[sub] = mod
                if i > 1:
                    setattr(sys.modules[".".join(parts[: i - 1])], parts[i - 1], mod)
        return sys.modules[name]

    if _missing("vllm"):
        ps = _pkg("vllm.distributed.parallel_state")
        ps.get_tp_group = lambda: None
        ps.get_dcp_group = lambda: None

    if _missing("vllm_neuron"):
        wl = _pkg("vllm_neuron.utils.weight_loader")

        @dataclass
        class _SafetensorsWeightLoader:
            transform: object = None
            spec: object = None

            def load(self, slices, rank):
                return (self.transform(slices, rank) if self.transform else slices[0][:]).contiguous()

        wl.SafetensorsWeightLoader = _SafetensorsWeightLoader
        wl.set_weight_loader = lambda p, loader: setattr(p, "_weight_loader", loader)
        wl.get_weight_loader = lambda p: getattr(p, "_weight_loader", _SafetensorsWeightLoader())
        wl.sharding_weight_loader = lambda **kw: _SafetensorsWeightLoader()
        nps = _pkg("vllm_neuron.parallel.neuron_parallel_state")
        nps.shard_select = lambda t, dim, group: t.chunk(group.world_size, dim=dim)[group.rank_in_group]
        _pkg("vllm_neuron.model.neuron_config").NeuronConfig = object
    if _missing("transformers"):
        _pkg("transformers").PretrainedConfig = type("PretrainedConfig", (), {})


_ensure_stubs()

from ergo_neuron import moe as ergo_moe  # noqa: E402
from ergo_neuron.config import ErgoConfig  # noqa: E402

nki = pytest.importorskip("nki")
ml_dtypes = pytest.importorskip("ml_dtypes")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

from ergo_neuron.kernels.moe_tkg_mx import pack_experts  # noqa: E402
from ergo_neuron.kernels.moe_tkg_mx_opt import (  # noqa: E402
    SBUF_BUDGET as TKG_OPT_SBUF_BUDGET,
    build_decode_chunks_torch,
    ergo_moe_tkg_mx_pm_fused_kernel,
    ergo_moe_tkg_mx_pm_kernel,
    pm_sbuf_bytes,
)


class _FakeGroup:
    def __init__(self, world_size: int = 1, rank: int = 0):
        self.world_size = world_size
        self.rank_in_group = rank


def _bf16(t: torch.Tensor) -> np.ndarray:
    return t.float().numpy().astype(ml_dtypes.bfloat16)


def _to_blocks(codes: torch.Tensor) -> torch.Tensor:
    return (codes[..., 0::2] | (codes[..., 1::2] << 4)).to(torch.uint8)


def _random_mxfp4(n: int, k: int, seed: int = 0, outliers: bool = True):
    g = torch.Generator().manual_seed(seed)
    codes = torch.randint(0, 16, (n, k), generator=g, dtype=torch.uint8)
    nb = k // mx4.MX_BLOCK
    sc = (120 + torch.randint(-3, 3, (n, nb), generator=g)).to(torch.uint8)
    blk = codes.view(n, nb, mx4.MX_BLOCK)
    blk[torch.rand(n, nb, generator=g) < 0.01] = 0
    if outliers:
        far = torch.rand(n, nb, generator=g) < 0.02
        drop = torch.randint(14, 31, (n, nb), generator=g)
        sc = torch.where(far, (sc.int() - drop).clamp(min=mx4.SCALE_MIN), sc.int()).to(torch.uint8)
    return codes, sc


def _mx_experts(E: int, H: int, I: int, seed: int = 0, outliers: bool = True):
    up = [_random_mxfp4(I, H, seed + 2 * e, outliers=False) for e in range(E)]
    dn = [_random_mxfp4(H, I, seed + 2 * e + 1, outliers=outliers) for e in range(E)]
    cu, su = (torch.stack(t) for t in zip(*up))
    cd, sd = (torch.stack(t) for t in zip(*dn))
    return cu, su.clamp(118, 121), cd, sd


def _exact_tokens(T: int, H: int, seed: int = 9) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return (torch.randint(-2, 3, (T, H), generator=g).float() / 16).bfloat16()


def _tkg_ref(x, e, cu, su, cd, sd):
    wu = mx4.dequant_kn(cu[e], su[e]).double()
    wd = mx4.dequant_kn(cd[e], sd[e]).double()
    Ih = wu.shape[1] // 2
    out = []
    for s in range(2):
        c = slice(s * Ih, (s + 1) * Ih)
        h = torch.relu((x.double() @ wu[:, c]).float()).square().bfloat16().double()
        out.append(h @ wd[c])
    return torch.stack(out).numpy()


def _full_moe_ref(x, comb, cu, su, cd, sd, norm, eps=1e-6):
    T, H = x.shape
    out = torch.zeros(T, H, dtype=torch.float64)
    for e in range(cu.shape[0]):
        if not (comb[:, e] != 0).any():
            continue
        wu = mx4.dequant_kn(cu[e], su[e]).double()
        wd = mx4.dequant_kn(cd[e], sd[e]).double()
        h = torch.relu((x.double() @ wu).float()).square().bfloat16().double()
        y = h @ wd
        y = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + eps)
        out = out + y * norm[e].double() * comb[:, e : e + 1].double()
    return out.numpy()


# --------------------------------------------------------------------------- SBUF & chunk packing


def test_tkg_pm_sbuf_budgets():
    for T in (1, 2, 4, 8):
        for fused in (False, True):
            assert pm_sbuf_bytes(T, 8192, 2048, 4, nbuf=4, nconv=2, fused=fused) <= TKG_OPT_SBUF_BUDGET


def test_build_decode_chunks_dropless_and_empty():
    # Empty routing -> 0 active chunks
    ce, ct, ca, nc = build_decode_chunks_torch(torch.zeros(32, 4), chunk_t=4)
    assert int(nc) == 0 and ce.shape == (32, 1) and ct.shape == (32, 4) and ca.shape == (32, 4)

    # Pathological: all 32 tokens route to expert 2 -> 8 full chunks, 0 tokens dropped
    comb = torch.zeros(32, 4, dtype=torch.float32)
    comb[:, 2] = torch.linspace(0.1, 1.0, 32)
    ce, ct, ca, nc = build_decode_chunks_torch(comb, chunk_t=4)
    assert int(nc) == 8
    seen = set()
    for i in range(int(nc)):
        assert int(ce[i, 0]) == 2
        for j in range(4):
            t = int(ct[i, j])
            assert t >= 0 and t not in seen
            seen.add(t)
            assert abs(float(ca[i, j]) - float(comb[t, 2])) < 1e-6
    assert len(seen) == 32

    # Odd T not divisible by chunk_t
    comb_odd = torch.zeros(5, 4, dtype=torch.float32)
    comb_odd[0, 1], comb_odd[3, 1], comb_odd[4, 1] = 0.2, 0.3, 0.5
    ce, ct, ca, nc = build_decode_chunks_torch(comb_odd, chunk_t=2)
    assert int(nc) == 2
    valid_toks = sorted(int(ct[i, j]) for i in range(2) for j in range(2) if int(ct[i, j]) >= 0)
    assert valid_toks == [0, 3, 4]


# --------------------------------------------------------------------------- moe.py dispatch wiring


def test_moe_tkg_post_scale_dispatch_and_default_off(monkeypatch):
    H, I, E = 2048, 2048, 4
    cfg = ErgoConfig(
        hidden_size=H,
        num_experts=E,
        moe_intermediate_size=I,
        shared_intermediate_size=I,
        num_experts_per_tok=2,
        rms_norm_eps=1e-6,
    )
    monkeypatch.setattr(ergo_moe, "get_tp_group", lambda: _FakeGroup(1, 0))
    monkeypatch.setattr(ergo_moe, "_EXPERTS_MXFP4", True)
    monkeypatch.setattr(ergo_moe, "_MXFP4_POST_SCALE", False)
    layer = ergo_moe.ErgoMoE(cfg)
    assert layer.mxfp4_post_scale is False

    cu, su, cd, sd = _mx_experts(E, H, I, seed=77)
    up_c, up_s, dn_c, dn_s = pack_experts(cu, su, cd, sd)
    with torch.no_grad():
        layer.up_codes.copy_(up_c)
        layer.up_sc.copy_(up_s)
        layer.dn_codes.copy_(dn_c)
        layer.dn_sc.copy_(dn_s)
        layer.expert_norm.copy_(0.5 + torch.rand(E, H, generator=torch.Generator().manual_seed(78)))

    called: list[tuple[str, dict]] = []

    def _fake_wrap_nki(fn):
        fname = getattr(fn, "__name__", getattr(getattr(fn, "func", None), "__name__", str(fn)))

        class _Runner:
            def __getitem__(self, _grid):
                def _call(**kw):
                    called.append((fname, kw))
                    np_kw = {}
                    for k, v in kw.items():
                        if isinstance(v, torch.Tensor):
                            t = v.detach()
                            np_kw[k] = _bf16(t) if t.dtype == torch.bfloat16 else t.numpy()
                        else:
                            np_kw[k] = v
                    return torch.from_numpy(np.asarray(nki.simulate(fn)(**np_kw)))

                return _call

        return _Runner()

    fake_hop = types.ModuleType("libtorch_neuronx_lite.nki.nki_hop")
    fake_hop.wrap_nki = _fake_wrap_nki
    monkeypatch.setitem(sys.modules, "libtorch_neuronx_lite", types.ModuleType("libtorch_neuronx_lite"))
    monkeypatch.setitem(sys.modules, "libtorch_neuronx_lite.nki", types.ModuleType("libtorch_neuronx_lite.nki"))
    monkeypatch.setitem(sys.modules, "libtorch_neuronx_lite.nki.nki_hop", fake_hop)

    # Default off -> stock ergo_moe_tkg_mx_kernel
    norm_d = layer.expert_norm.detach()
    x1 = _exact_tokens(1, H, seed=81)
    comb1 = torch.tensor([[0.0, 0.6, 0.0, 0.4]], dtype=torch.float32)
    y_off = layer._routed_tkg_mx(x1, comb1).detach()
    assert called[-1][0] == "ergo_moe_tkg_mx_kernel"
    ref1 = _full_moe_ref(x1, comb1, cu, su, cd, sd, norm_d)
    assert float(np.abs(y_off.numpy() - ref1).max() / np.abs(ref1).max()) < 1e-5

    # Flag on, T=1 -> drop-in ergo_moe_tkg_mx_pm_kernel
    layer.mxfp4_post_scale = True
    y_on1 = layer._routed_tkg_mx(x1, comb1).detach()
    assert called[-1][0] == "ergo_moe_tkg_mx_pm_kernel"
    assert float(np.abs(y_on1.numpy() - ref1).max() / np.abs(ref1).max()) < 1e-5

    # Flag on, T=8/16/32 with impl="1d" -> fused Tm=2 / Tm=4 (1D block-diagonal fallback)
    monkeypatch.setenv("VLLM_NEURON_ERGO_MXFP4_ROWS_IMPL", "1d")
    x8 = _exact_tokens(8, H, seed=82)
    comb8 = torch.zeros(8, E, dtype=torch.float32)
    comb8[0, 0], comb8[3, 0], comb8[5, 2], comb8[7, 3] = 0.5, 0.5, 0.7, 0.3
    y_on8 = layer._routed_tkg_mx(x8, comb8).detach()
    assert called[-1][0] == "ergo_moe_tkg_mx_pm_fused_kernel"
    assert called[-1][1]["chunk_tok"].shape[1] == 2
    ref8 = _full_moe_ref(x8, comb8, cu, su, cd, sd, norm_d)
    assert float(np.abs(y_on8.numpy() - ref8).max() / np.abs(ref8).max()) < 1e-5

    x16 = _exact_tokens(16, H, seed=84)
    comb16 = torch.zeros(16, E, dtype=torch.float32)
    for t in (0, 3, 7, 11, 15):
        comb16[t, 0] = 0.5
    comb16[2, 2], comb16[11, 2] = 0.5, 0.5
    y_on16 = layer._routed_tkg_mx(x16, comb16).detach()
    assert called[-1][0] == "ergo_moe_tkg_mx_pm_fused_kernel"
    assert called[-1][1]["chunk_tok"].shape[1] == 4
    ref16 = _full_moe_ref(x16, comb16, cu, su, cd, sd, norm_d)
    assert float(np.abs(y_on16.numpy() - ref16).max() / np.abs(ref16).max()) < 1e-5

    x32 = _exact_tokens(32, H, seed=83)
    comb32 = torch.zeros(32, E, dtype=torch.float32)
    for t in (1, 9, 17, 25, 31):
        comb32[t, 1] = 0.4
    comb32[4, 3], comb32[17, 3] = 0.6, 0.6
    y_on32 = layer._routed_tkg_mx(x32, comb32).detach()
    assert called[-1][0] == "ergo_moe_tkg_mx_pm_fused_kernel"
    assert called[-1][1]["chunk_tok"].shape[1] == 4
    ref32 = _full_moe_ref(x32, comb32, cu, su, cd, sd, norm_d)
    assert float(np.abs(y_on32.numpy() - ref32).max() / np.abs(ref32).max()) < 1e-5

    # Flag on, impl="auto" (default): T<=64 uses pm_fused_1d (fastest at real routing),
    # T>64 (e.g. T=128) uses exact E5M2 dense; impl="e5m2" forces E5M2 even at T=8..64.
    monkeypatch.setenv("VLLM_NEURON_ERGO_MXFP4_ROWS_IMPL", "auto")
    x64 = _exact_tokens(64, H, seed=85)
    comb64 = torch.zeros(64, E, dtype=torch.float32)
    comb64[0, 0], comb64[33, 0], comb64[50, 2] = 0.5, 0.5, 1.0
    y_on64 = layer._routed_tkg_mx(x64, comb64).detach()
    assert called[-1][0] == "ergo_moe_tkg_mx_pm_fused_kernel"
    ref64 = _full_moe_ref(x64, comb64, cu, su, cd, sd, norm_d)
    assert float(np.abs(y_on64.numpy() - ref64).max() / np.abs(ref64).max()) < 1e-4

    x128 = _exact_tokens(128, H, seed=86)
    comb128 = torch.zeros(128, E, dtype=torch.float32)
    comb128[0, 0], comb128[33, 0], comb128[100, 2] = 0.5, 0.5, 1.0
    if float((layer.up_sc.to(torch.int32).amax(dim=-2) - layer.up_sc.to(torch.int32).amin(dim=-2)).max()) <= 26 and float((layer.dn_sc.to(torch.int32).amax(dim=-2) - layer.dn_sc.to(torch.int32).amin(dim=-2)).max()) <= 26:
        y_on128 = layer._routed_tkg_mx(x128, comb128).detach()
        assert called[-1][0] == "ergo_moe_tkg_mx_e5m2_rows_kernel"
        ref128 = _full_moe_ref(x128, comb128, cu, su, cd, sd, norm_d)
        assert float(np.abs(y_on128.numpy() - ref128).max() / np.abs(ref128).max()) < 1e-4

        # Explicit impl="e5m2" forces E5M2 dense for T=8, 16, 32, 64 as well
        monkeypatch.setenv("VLLM_NEURON_ERGO_MXFP4_ROWS_IMPL", "e5m2")
        for xt, ct, rt, bt in ((x8, comb8, ref8, 8), (x16, comb16, ref16, 16), (x32, comb32, ref32, 32)):
            y_e5 = layer._routed_tkg_mx(xt, ct).detach()
            assert called[-1][0] == "ergo_moe_tkg_mx_e5m2_rows_kernel"
            assert called[-1][1]["chunk_tok"].shape[1] == bt
            assert float(np.abs(y_e5.numpy() - rt).max() / np.abs(rt).max()) < 1e-4
        monkeypatch.setenv("VLLM_NEURON_ERGO_MXFP4_ROWS_IMPL", "auto")

    # Wide arbitrary spread Delta_e = 30 > 26 -> automatic exact 1D block-diagonal fallback (0 zeroed blocks)
    with torch.no_grad():
        layer.dn_sc[0, 0, 0] = 140
        layer.dn_sc[0, 1, 0] = 110
    layer._routed_tkg_mx(x128, comb128)
    assert called[-1][0] == "ergo_moe_tkg_mx_rows_kernel"


# --------------------------------------------------------------------------- Kernel exactness


@pytest.mark.parametrize(
    "T,H,I,scalar_scale",
    [
        (1, 2048, 2048, True),
        (2, 2048, 2048, True),
        (4, 2048, 2048, True),
        (8, 2048, 2048, True),
        (1, 8192, 4096, True),
    ],
)
def test_tkg_pm_matches_reference(T, H, I, scalar_scale):
    E = 2
    cu, su, cd, sd = _mx_experts(E, H, I, seed=10 + T)
    args = [a.numpy() for a in pack_experts(cu, su, cd, sd)]
    x = _exact_tokens(T, H, seed=99 + T)
    ids = np.array([1, 0], dtype=np.int32).reshape(1, E, 1)
    cnt = np.array([[1]], dtype=np.int32)
    out = np.asarray(
        nki.simulate(ergo_moe_tkg_mx_pm_kernel)(_bf16(x), ids, cnt, *args, scalar_scale=scalar_scale)
    )
    ref = _tkg_ref(x, 1, cu, su, cd, sd)
    err = float(np.abs(out[:, 1] - ref).max() / np.abs(ref).max())
    assert err < 1e-5, err


def test_tkg_pm_keeps_far_blocks_bit_exact():
    T, H, I, E = 4, 2048, 2048, 2
    Ih = I // 2
    cu, su, cd, sd = _mx_experts(E, H, I, seed=55, outliers=False)
    cu.zero_()
    ks, i_s = [5, 700, 1300, 2047], [3, 200, 517, 1023]
    x = torch.zeros(T, H)
    for t in range(T):
        x[t, ks[t]] = 1.0
        for s in range(2):
            i = s * Ih + i_s[t]
            cu[1, i, ks[t]] = 3
            su[1, i, :] = 120
            su[1, i, ks[t] // 32] = 100 + t
            sd[1, :, i // 32] -= 25
    assert mxfp4_to_fp8_rows(_to_blocks(cu[1]), su[1], fmt="e4m3")[2] == 8
    assert mxfp4_to_fp8_rows(_to_blocks(cd[1]), sd[1], fmt="e4m3")[2] == 8 * H
    args = [a.numpy() for a in pack_experts(cu, su, cd, sd)]
    ids = np.array([1, 0], dtype=np.int32).reshape(1, E, 1)
    cnt = np.array([[1]], dtype=np.int32)
    out = np.asarray(nki.simulate(ergo_moe_tkg_mx_pm_kernel)(_bf16(x.bfloat16()), ids, cnt, *args))
    wd = mx4.dequant_kn(cd[1], sd[1]).double()
    for t in range(T):
        hv = (1.5 * 2.0 ** (t - 27)) ** 2
        for s in range(2):
            want = (hv * wd[s * Ih + i_s[t]]).float().numpy()
            assert np.array_equal(out[s, 1, t], want), (t, s)


@pytest.mark.parametrize(
    "T,Tm,H,I",
    [
        (1, 1, 2048, 2048),
        (32, 2, 8192, 4096),
        (32, 4, 8192, 4096),
        (64, 4, 2048, 2048),
        (64, 8, 2048, 2048),
    ],
)
def test_tkg_pm_fused_matches_reference(T, Tm, H, I):
    E = 4
    cu, su, cd, sd = _mx_experts(E, H, I, seed=200 + T + Tm)
    args = [a.numpy() for a in pack_experts(cu, su, cd, sd)]
    g = torch.Generator().manual_seed(300 + T)
    x = _exact_tokens(T, H, seed=310 + T)
    norm = (0.5 + torch.rand(E, H, generator=g)).float()
    comb = torch.zeros(T, E, dtype=torch.float32)
    if T == 1:
        comb[0, 1], comb[0, 3] = 0.625, 0.375
    else:
        for t in [t0 for t0 in (0, 3, 5, 11, 19, 31, 33, 41, 47, 52, 58, 63) if t0 < T]:
            comb[t, 0] = 0.4
        for t in [t0 for t0 in (3, 14, 35, 44, 60) if t0 < T]:
            comb[t, 1] = 0.35
        for t in [t0 for t0 in (0, 7, 14, 29, 41, 55) if t0 < T]:
            comb[t, 3] = 0.25
    ce, ct, ca, nc = build_decode_chunks_torch(comb, chunk_t=Tm)
    out = np.asarray(
        nki.simulate(ergo_moe_tkg_mx_pm_fused_kernel)(
            _bf16(x), ce.numpy(), ct.numpy(), ca.numpy(), nc.numpy(), *args, norm.numpy(), eps=1e-6
        )
    )
    ref = _full_moe_ref(x, comb, cu, su, cd, sd, norm, eps=1e-6)
    err = float(np.abs(out - ref).max() / np.abs(ref).max())
    assert err < 1e-5, err
    unrouted = (comb.sum(dim=1) == 0).numpy()
    if unrouted.any():
        assert np.array_equal(out[unrouted], np.zeros_like(out[unrouted]))


def test_tkg_pm_fused_zero_chunks():
    T, Tm, H, I, E = 32, 4, 2048, 2048, 4
    cu, su, cd, sd = _mx_experts(E, H, I, seed=401)
    args = [a.numpy() for a in pack_experts(cu, su, cd, sd)]
    x = _exact_tokens(T, H, seed=402)
    norm = torch.ones(E, H)
    ce, ct, ca, nc = build_decode_chunks_torch(torch.zeros(T, E), chunk_t=Tm)
    out = np.asarray(
        nki.simulate(ergo_moe_tkg_mx_pm_fused_kernel)(
            _bf16(x), ce.numpy(), ct.numpy(), ca.numpy(), nc.numpy(), *args, norm.numpy()
        )
    )
    assert np.array_equal(out, np.zeros((T, H), dtype=np.float32))


# --------------------------------------------------------------------------- Exact bounds & expert-outer rows kernels


def test_mx4_exact_bounds_and_min_scale_bands():
    from ergo_neuron.mx4_exact import exact_span_bound, min_scale_bands, row_exact_e5m2_eligible

    assert (exact_span_bound("legacy_e4m3", False), exact_span_bound("legacy_e4m3", True)) == (10, 13)
    assert (exact_span_bound("e4m3fn", False), exact_span_bound("e4m3fn", True)) == (11, 14)
    assert (exact_span_bound("e5m2", False), exact_span_bound("e5m2", True)) == (26, 28)

    # Pathological 4-block exponent vector {0, 20, 40, 60} (shifted by +60 to stay inside valid UE8M0)
    exps = [60, 80, 100, 120]
    b_e4 = min_scale_bands(exps, fmt="legacy_e4m3", allow_subnormals=False)
    b_e5 = min_scale_bands(exps, fmt="e5m2", allow_subnormals=False)
    assert len(b_e4) == 4  # fixed 2-band fallback would fail; interval-stabbing finds exact 4 bands
    assert len(b_e5) == 2  # E5M2 spans 26 -> {60, 80} and {100, 120} fit in 2 bands!
    assert sorted(i for _, idxs in b_e4 for i in idxs) == [0, 1, 2, 3]
    assert sorted(i for _, idxs in b_e5 for i in idxs) == [0, 1, 2, 3]

    # Row eligibility check: Delta_e = 18 (Ergo max) and 26 eligible; Delta_e = 27 ineligible normal-only
    sc_ok = torch.tensor([[135, 135], [135 - 18, 135 - 26]], dtype=torch.uint8)
    assert row_exact_e5m2_eligible(sc_ok, allow_subnormals=False) is True
    sc_wide = torch.tensor([[135, 135], [135 - 27, 135]], dtype=torch.uint8)
    assert row_exact_e5m2_eligible(sc_wide, allow_subnormals=False) is False
    assert row_exact_e5m2_eligible(sc_wide, allow_subnormals=True) is True


def test_tkg_mx_rows_and_e5m2_dense_match_reference_with_skew():
    from ergo_neuron.kernels.moe_tkg_mx_opt import (
        ergo_moe_tkg_mx_e5m2_rows_kernel,
        ergo_moe_tkg_mx_rows_kernel,
        rows_sbuf_bytes,
    )

    assert rows_sbuf_bytes(32, 8192, 2048) <= TKG_OPT_SBUF_BUDGET

    T, H, I, E = 64, 2048, 1024, 4
    cu, su, cd, sd = _mx_experts(E, H, I, seed=501, outliers=False)
    # Include Delta_e = 18 (Ergo max) and Delta_e = 26 (E5M2 normal-only bound)
    sd[0, :64, 0] = 135
    sd[0, :64, 1] = 135 - 26
    su[0, :64, 0] = 135
    su[0, :64, 1] = 135 - 18
    args = [a.numpy() for a in pack_experts(cu, su, cd, sd)]
    x = _exact_tokens(T, H, seed=502)
    norm = (0.5 + torch.rand(E, H, generator=torch.Generator().manual_seed(503))).float()
    comb = torch.zeros(T, E, dtype=torch.float32)
    # Cross-chunk skew: 36 tokens on expert 0 (> BLOCK_T=32), 16 on expert 1, 7 on expert 2, 1 on expert 3
    for t in range(36):
        comb[t, 0] = 0.45
    for t in range(0, 64, 4):
        comb[t, 1] = 0.30
    for t in range(3, 56, 8):
        comb[t, 2] = 0.25
    comb[63, 3] = 0.50

    ce, ct, ca, nc = build_decode_chunks_torch(comb, chunk_t=32)
    out_1d = np.asarray(
        nki.simulate(ergo_moe_tkg_mx_rows_kernel)(
            _bf16(x), ce.numpy(), ct.numpy(), ca.numpy(), nc.numpy(), *args, norm.numpy(), eps=1e-6
        )
    )
    out_e5 = np.asarray(
        nki.simulate(ergo_moe_tkg_mx_e5m2_rows_kernel)(
            _bf16(x), ce.numpy(), ct.numpy(), ca.numpy(), nc.numpy(), *args, norm.numpy(), eps=1e-6
        )
    )
    from ergo_neuron.mx4_exact import compute_e5m2_row_exponents

    up_row_s = compute_e5m2_row_exponents(torch.from_numpy(args[1]))
    dn_row_s = compute_e5m2_row_exponents(torch.from_numpy(args[3]).view(E, 2, -1, H))
    out_e5_pre = np.asarray(
        nki.simulate(ergo_moe_tkg_mx_e5m2_rows_kernel)(
            _bf16(x), ce.numpy(), ct.numpy(), ca.numpy(), nc.numpy(), *args, norm.numpy(),
            up_row_s=up_row_s.numpy(), dn_row_s=dn_row_s.numpy(), eps=1e-6,
        )
    )
    assert np.array_equal(out_e5, out_e5_pre), "precomputed row_s path must be bit-identical to on-chip max"

    ref = _full_moe_ref(x, comb, cu, su, cd, sd, norm, eps=1e-6)
    err_1d = float(np.abs(out_1d - ref).max() / np.abs(ref).max())
    err_e5 = float(np.abs(out_e5 - ref).max() / np.abs(ref).max())
    err_pair = float(np.abs(out_e5 - out_1d).max() / np.abs(out_1d).max())
    assert err_1d < 1e-4, err_1d
    assert err_e5 < 1e-4, err_e5
    assert err_pair < 1e-5, err_pair
    unrouted = (comb.sum(dim=1) == 0).numpy()
    if unrouted.any():
        assert np.array_equal(out_1d[unrouted], np.zeros_like(out_1d[unrouted]))
        assert np.array_equal(out_e5[unrouted], np.zeros_like(out_e5[unrouted]))


def test_codeword_exact_bounds_and_signed_zero_preservation():
    """Verify codeword-aware exact representability intervals, optimal interval stabbing,
    and bit-exactness across all 16 signed E2M1 codes including +/-0.0 and +/-0.5."""
    from ergo_neuron.mx4_exact import codeword_exact_interval, codeword_min_scale_bands

    # Full code set {0.5..6.0} reproduces exact unified span 26 (normals-only) and 28 (subnormals).
    lo_n, hi_n = codeword_exact_interval(120, {1, 2, 3, 4, 5, 6, 7}, fmt="e5m2", allow_subnormals=False)
    assert (lo_n, hi_n) == (107, 133) and (hi_n - lo_n) == 26
    lo_s, hi_s = codeword_exact_interval(120, {1, 2, 3, 4, 5, 6, 7}, fmt="e5m2", allow_subnormals=True)
    assert (lo_s, hi_s) == (107, 135) and (hi_s - lo_s) == 28

    # Restricted code set {1.0, 1.5, 2.0, 3.0} (codes 2..5) widens normal-only feasible span from 26 -> 28!
    lo_r, hi_r = codeword_exact_interval(120, {2, 3, 4, 5}, fmt="e5m2", allow_subnormals=False)
    assert (lo_r, hi_r) == (106, 134) and (hi_r - lo_r) == 28

    # All-zero block (only +0 / -0 = codes 0, 8) requires no band constraint.
    assert codeword_exact_interval(200, {0, 8}, fmt="e5m2") is None

    # Pathological multi-band exponents {20, 48, 80} with restricted codes {2..5}: 20 and 48 fit in 1 band (span 28)!
    bands_r = codeword_min_scale_bands([20, 48, 80], [{2, 3, 4, 5}, {2, 3, 4, 5}, {1, 7}], fmt="e5m2")
    assert len(bands_r) == 2 and bands_r[0][1] == [0, 1] and bands_r[1][1] == [2]

    # All-zero blocks (+0 and -0 codes) stay exact zero in e5m2_v3 even at Delta_e = 26!
    E, H, I, T = 2, 2048, 2048, 32
    cu = torch.zeros((E, I, H), dtype=torch.uint8)
    cu[0, :, ::2] = 0   # +0.0
    cu[0, :, 1::2] = 8  # -0.0
    cu[1] = torch.arange(16, dtype=torch.uint8).repeat(I * H // 16).view(I, H)
    su = torch.full((E, I, H // 32), 120, dtype=torch.uint8)
    su[1, :, 0] = 100
    su[1, :, 1] = 126  # exact normal-only span 26 across all 16 codes!
    cd = cu.transpose(1, 2).contiguous()
    sd = torch.full((E, H, I // 32), 120, dtype=torch.uint8)
    sd[1, :, 0] = 100
    sd[1, :, 1] = 126
    up_c, up_s, dn_c, dn_s = pack_experts(cu, su, cd, sd)
    from ergo_neuron.kernels.moe_tkg_mx_opt import ergo_moe_tkg_mx_e5m2_rows_kernel
    from ergo_neuron.mx4_exact import compute_e5m2_row_exponents

    up_row_s = compute_e5m2_row_exponents(up_s)
    dn_row_s = compute_e5m2_row_exponents(dn_s.view(E, 2, -1, H))
    x = (torch.randn(T, H) * 0.1).bfloat16()
    norm = torch.ones((E, H), dtype=torch.float32)
    comb = torch.zeros((T, E), dtype=torch.float32)
    comb[:16, 0] = 1.0  # all +/-0 expert
    comb[16:, 1] = 1.0  # all 16 codes at Delta_e = 26
    ce, ct, ca, nc = build_decode_chunks_torch(comb, chunk_t=32)
    out = np.asarray(
        nki.simulate(ergo_moe_tkg_mx_e5m2_rows_kernel)(
            _bf16(x), ce.numpy(), ct.numpy(), ca.numpy(), nc.numpy(),
            up_c.numpy(), up_s.numpy(), dn_c.numpy(), dn_s.numpy(), norm.numpy(),
            up_row_s=up_row_s.numpy(), dn_row_s=dn_row_s.numpy(), eps=1e-6,
        )
    )
    assert np.array_equal(out[:16], np.zeros((16, H), dtype=np.float32)), "+/-0 expert must yield exact zero"
    ref = _full_moe_ref(x, comb, cu, su, cd, sd, norm, eps=1e-6)
    err = float(np.abs(out[16:] - ref[16:]).max() / np.abs(ref[16:]).max())
    assert err < 1e-4, err


def test_tkg_mx_e5m2_rows_and_cte_compile_zero_spill_trn2():
    """Compile full-Ergo (H=8192, I=4096, E=4, LNC=2) MXFP4 kernels with NKI fast SBUF
    allocation strictly enforced (nki_alloc_fallback=False) so any SBUF OOM / HBM spill
    fails locally in seconds instead of silently spilling on Trn2."""
    import tempfile
    import ml_dtypes
    import nki.compiler.driver as drv
    import nki.compiler.frontend as fe
    from ergo_neuron.kernels.moe_cte_mx import ergo_moe_cte_mx_kernel
    from ergo_neuron.kernels.moe_tkg_mx_opt import (
        e5m2_rows_sbuf_bytes,
        ergo_moe_tkg_mx_e5m2_rows_kernel,
        ergo_moe_tkg_mx_rows_kernel,
    )

    H, I, E = 8192, 4096, 4
    Ih, Iq = I // 2, I // 4
    assert e5m2_rows_sbuf_bytes(32, H, Ih, nbuf=4, nconv=2, precomputed_row_s=True) <= TKG_OPT_SBUF_BUDGET + 8 * 1024

    dec_in = dict(
        x=np.zeros((128, H), dtype=ml_dtypes.bfloat16),
        chunk_exp=np.zeros((16, 1), dtype=np.int32),
        chunk_tok=np.zeros((16, 32), dtype=np.int32),
        chunk_aff=np.zeros((16, 32), dtype=np.float32),
        num_chunks=np.array([[4]], dtype=np.int32),
        up_codes=np.zeros((E, 2, H, Iq), dtype=np.uint8),
        up_sc=np.zeros((E, 2, H // 32, Ih), dtype=np.uint8),
        dn_codes=np.zeros((E, I, H // 2), dtype=np.uint8),
        dn_sc=np.zeros((E, I // 32, H), dtype=np.uint8),
        expert_norm=np.zeros((E, H), dtype=np.float32),
    )
    dec_in_pre = dict(
        dec_in,
        up_row_s=np.zeros((E, 2, Ih), dtype=np.uint8),
        dn_row_s=np.zeros((E, 2, H), dtype=np.uint8),
    )
    cte_in_128 = dict(
        hidden_states=np.zeros((2048, H), dtype=ml_dtypes.bfloat16),
        expert_affinities_masked=np.zeros((2048 * E, 1), dtype=np.float32),
        up_codes=dec_in["up_codes"],
        up_sc=dec_in["up_sc"],
        dn_codes=dec_in["dn_codes"],
        dn_sc=dec_in["dn_sc"],
        expert_norm=dec_in["expert_norm"],
        token_position_to_id=np.zeros((32 * 128,), dtype=np.int32),
        block_to_expert=np.zeros((32,), dtype=np.int32),
        conditions=np.ones((32,), dtype=np.int32),
        block_size=128,
    )
    cte_in_256 = dict(
        cte_in_128,
        token_position_to_id=np.zeros((16 * 256,), dtype=np.int32),
        block_to_expert=np.zeros((16,), dtype=np.int32),
        conditions=np.ones((16,), dtype=np.int32),
        block_size=256,
    )
    frontend = fe.resolve_frontend_cls()()
    for name, fn, kwargs in [
        ("e5m2_v3_vec", ergo_moe_tkg_mx_e5m2_rows_kernel.func, {**dec_in_pre, "nbuf": 4, "nconv": 2, "scale_engine": "vector"}),
        ("e5m2_v3_onchip", ergo_moe_tkg_mx_e5m2_rows_kernel.func, {**dec_in, "nbuf": 4, "nconv": 2, "scale_engine": "vector"}),
        ("rows_1d", ergo_moe_tkg_mx_rows_kernel.func, {**dec_in, "nbuf": 3, "nconv": 2, "scalar_scale": True}),
        ("cte_mx_128", ergo_moe_cte_mx_kernel.func, cte_in_128),
        ("cte_mx_256", ergo_moe_cte_mx_kernel.func, cte_in_256),
    ]:
        with tempfile.TemporaryDirectory(prefix=f"test_nki_{name}_") as wd:
            opts = drv.CompileOptions(target="trn2", lnc=2, artifacts_dir=wd, nki_alloc_fallback=False)
            bir = drv.compile_to_bir(fn, frontend=frontend, inputs=kwargs, compile_opts=opts, enable_cache=False)
            assert bir is not None, f"{name} failed BIR compile with nki_alloc_fallback=False"


def test_moe_mx_forward_torch_compile_fullgraph(monkeypatch):
    """Trace ErgoMoE.forward_routed under real torch.compile(fullgraph=True) on non-meta
    tensors across T in (1, 8, 32, 64, 128, 256) so data-dependent symbolic guards (like
    GuardOnDataDependentSymNode in materialize/forward) are caught locally."""
    import types
    from ergo_neuron.config import ErgoConfig
    from ergo_neuron import moe as moe_mod

    monkeypatch.setattr(moe_mod, "_EXPERTS_MXFP4", True)
    monkeypatch.setattr(moe_mod, "_MXFP4_POST_SCALE", True)
    monkeypatch.setattr(moe_mod, "_REFERENCE", False)
    monkeypatch.setattr(moe_mod, "get_tp_group", lambda: types.SimpleNamespace(world_size=1, rank_in_group=0))

    # Stub wrap_nki so torch.compile traces every Python control-flow & tensor op in forward_routed!
    seen_kernels: list[tuple[int, str]] = []

    class _Grid:
        def __init__(self, fn):
            self._fn = fn

        def __getitem__(self, _g):
            fn = self._fn
            name = fn.__name__

            def _call(*args, **kwargs):
                x = kwargs.get("x", args[0] if args else None)
                seen_kernels.append((int(x.shape[0]), name))
                if name == "ergo_moe_tkg_mx_pm_kernel":
                    E_l = kwargs["up_codes"].shape[0]
                    return torch.zeros((2, E_l, x.shape[0], x.shape[1]), dtype=torch.float32, device=x.device)
                return torch.zeros((x.shape[0], x.shape[1]), dtype=torch.float32, device=x.device)

            return _call

    def _fake_wrap_nki(fn):
        return _Grid(fn)

    fake_hop = types.ModuleType("libtorch_neuronx_lite.nki.nki_hop")
    fake_hop.wrap_nki = _fake_wrap_nki
    monkeypatch.setitem(sys.modules, "libtorch_neuronx_lite", types.ModuleType("libtorch_neuronx_lite"))
    monkeypatch.setitem(sys.modules, "libtorch_neuronx_lite.nki", types.ModuleType("libtorch_neuronx_lite.nki"))
    monkeypatch.setitem(sys.modules, "libtorch_neuronx_lite.nki.nki_hop", fake_hop)

    H, I, E = 2048, 1024, 4
    cfg = ErgoConfig(
        hidden_size=H,
        num_experts=E,
        moe_intermediate_size=I,
        shared_intermediate_size=I,
        num_experts_per_tok=2,
        rms_norm_eps=1e-6,
    )
    m = moe_mod.ErgoMoE(cfg)
    cu, su, cd, sd = _mx_experts(E, H, I, seed=777, outliers=False)
    up_c, up_s, dn_c, dn_s = pack_experts(cu, su, cd, sd)
    m.up_codes.data.copy_(up_c)
    m.up_sc.data.copy_(up_s)
    m.dn_codes.data.copy_(dn_c)
    m.dn_sc.data.copy_(dn_s)
    m.materialize_cte_scales()
    assert m._mx_e5m2_eligible is True

    for impl, expected_hi in [("auto", "ergo_moe_tkg_mx_e5m2_rows_kernel"), ("1d", "ergo_moe_tkg_mx_rows_kernel")]:
        monkeypatch.setenv("VLLM_NEURON_ERGO_MXFP4_ROWS_IMPL", impl)
        compiled = torch.compile(lambda x_in: m.forward_routed(x_in), backend="eager", fullgraph=True)
        for T in (1, 8, 32, 64, 128, 256):
            torch._dynamo.reset()
            x_in = torch.randn(T, H, dtype=torch.bfloat16)
            out = compiled(x_in)
            assert out.shape == (T, H) and out.dtype == torch.float32
        # Also verify eager dispatch kernel selection: T=64 -> pm_fused_1d, T=128/256 -> expected_hi
        seen_kernels.clear()
        for T in (64, 128, 256):
            m.forward_routed(torch.randn(T, H, dtype=torch.bfloat16))
        by_t = dict(seen_kernels)
        assert by_t[64] == "ergo_moe_tkg_mx_pm_fused_kernel" and by_t[128] == expected_hi and by_t[256] == expected_hi, (impl, by_t)


def test_mx4_exact_no_cross_dtype_device_cast():
    """Anti-regression for libtorchneuron.so PrivateUse1 eager cross-dtype .to() failure:
    row_exact_e5m2_eligible and compute_e5m2_row_exponents must copy uint8 -> CPU before
    casting to int32 and never call .to(int32) directly on a non-CPU device tensor."""
    from ergo_neuron.mx4_exact import compute_e5m2_row_exponents, row_exact_e5m2_eligible
    import types

    class _StrictNeuronU8:
        """Simulates a neuron:0 uint8 tensor that forbids cross-dtype .to() on device."""

        def __init__(self, cpu_t: torch.Tensor):
            self._cpu = cpu_t
            self.shape = cpu_t.shape
            self.dtype = cpu_t.dtype
            self.device = types.SimpleNamespace(type="privateuseone")

        def numel(self) -> int:
            return self._cpu.numel()

        def detach(self):
            return self

        def cpu(self) -> torch.Tensor:
            return self._cpu

        def to(self, *args, **kwargs):
            for a in args:
                if isinstance(a, torch.dtype) and a != self.dtype:
                    raise RuntimeError("Expected self.dtype() == dst.dtype() to be true, but got false.")
            if "dtype" in kwargs and kwargs["dtype"] != self.dtype:
                raise RuntimeError("Expected self.dtype() == dst.dtype() to be true, but got false.")
            return self._cpu

    raw = torch.randint(118, 134, (4, 2, 8, 16), dtype=torch.uint8)
    fake_dev = _StrictNeuronU8(raw)
    assert row_exact_e5m2_eligible(fake_dev, allow_subnormals=False) is True
    # compute_e5m2_row_exponents returns out_cpu.to(dev) when dev.type != "cpu"; test CPU + meta paths
    # and verify source code explicitly copies non-CPU tensors to CPU before .to(torch.int32).
    import inspect

    for fn in (row_exact_e5m2_eligible, compute_e5m2_row_exponents):
        src = inspect.getsource(fn)
        assert ".detach().cpu()" in src, f"{fn.__name__} must copy non-CPU tensors via .detach().cpu() before casting"
    out_meta = compute_e5m2_row_exponents(torch.empty((4, 2, 8, 16), dtype=torch.uint8, device="meta"))
    assert out_meta.device.type == "meta" and out_meta.shape == (4, 2, 16) and out_meta.dtype == torch.uint8
