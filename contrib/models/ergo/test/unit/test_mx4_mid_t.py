# SPDX-License-Identifier: Apache-2.0
"""Unit, wiring, and NKI simulator tests for Weight-Stationary Adaptive Mid-T MXFP4
MoE kernel (``kernels/moe_tkg_mx_mid_t.py``, ``VLLM_NEURON_ERGO_MXFP4_MID_T``).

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

    if _missing("vllm_neuron") or _missing("vllm"):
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
from ergo_neuron.kernels.moe_tkg_mx_mid_t import (  # noqa: E402
    SBUF_BUDGET,
    ergo_moe_tkg_mx_mid_t_kernel,
    mid_t_sbuf_bytes,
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


def _rel_err(got: np.ndarray, ref: np.ndarray) -> float:
    denom = float(np.abs(ref).max())
    if denom == 0.0:
        return float(np.abs(got).max())
    return float(np.abs(got - ref).max() / denom)


# --------------------------------------------------------------------------- SBUF budgets


def test_mid_t_sbuf_budgets_full_ergo():
    for T in (16, 24, 32, 48, 64, 96, 128, 192, 256):
        sbuf = mid_t_sbuf_bytes(T, H=8192, Ih=2048, E=4, nbuf=4, nconv=2, up_g=4, dn_g=4, hc=2048)
        assert sbuf <= SBUF_BUDGET, f"T={T}: {sbuf / 1024:.1f} KiB > {SBUF_BUDGET / 1024:.1f} KiB"


# --------------------------------------------------------------------------- Exactness across tiers


@pytest.mark.parametrize(
    "T,counts,H,I",
    [
        # T=16: light only (all Tier 1) and skewed (Tier 1 + Tier 2)
        (16, (2, 2, 1, 1), 2048, 2048),
        (16, (10, 4, 2, 0), 2048, 2048),
        # T=32: mixed Tier 1 + Tier 2, and extreme single-expert
        (32, (15, 6, 3, 1), 2048, 2048),
        (32, (32, 0, 0, 0), 2048, 2048),
        # T=64: all 3 tiers active (B_heavy=64)
        (64, (42, 16, 4, 2), 2048, 2048),
        # T=128: all 3 tiers active (B_heavy=128)
        (128, (70, 28, 4, 1), 2048, 2048),
        # T=192: max_b=2 with expert spanning both B=128 blocks + 1-block + B32 + pm1d
        (192, (3, 15, 40, 150), 2048, 2048),
        # T=256: full 256 tokens routed to one expert + mixed tiers
        (256, (256, 32, 4, 0), 2048, 2048),
        # Full Ergo production width H=8192, I=4096 at T=32, T=64, T=128
        (32, (11, 5, 2, 1), 8192, 4096),
        (64, (36, 12, 4, 2), 8192, 4096),
        (128, (68, 20, 4, 1), 8192, 4096),
    ],
)
def test_mid_t_matches_reference_all_tiers(T, counts, H, I):
    E = len(counts)
    cu, su, cd, sd = _mx_experts(E, H, I, seed=100 + T + sum(counts))
    args = [a.numpy() for a in pack_experts(cu, su, cd, sd)]
    x = _exact_tokens(T, H, seed=200 + T)
    g = torch.Generator().manual_seed(300 + T + sum(counts))
    norm = (0.5 + torch.rand(E, H, generator=g)).float()

    # Construct overlapping routing so multiple tiers write into the SAME tokens
    comb = torch.zeros(T, E, dtype=torch.float32)
    for e, n_e in enumerate(counts):
        if n_e == 0:
            continue
        perm = torch.randperm(T, generator=g)[:n_e]
        comb[perm, e] = 0.1 + 0.8 * torch.rand(n_e, generator=g)

    out = np.asarray(
        nki.simulate(ergo_moe_tkg_mx_mid_t_kernel)(
            _bf16(x), comb.numpy(), *args, norm.numpy(), eps=1e-6
        )
    )
    ref = _full_moe_ref(x, comb, cu, su, cd, sd, norm, eps=1e-6)
    err = _rel_err(out, ref)
    assert err < 2e-5, f"T={T} counts={counts} H={H} I={I}: rel_err={err}"

    unrouted = (comb.sum(dim=1) == 0).numpy()
    if unrouted.any():
        assert np.array_equal(out[unrouted], np.zeros_like(out[unrouted]))


def test_mid_t_empty_routing_exact_zero():
    T, H, I, E = 64, 2048, 2048, 4
    cu, su, cd, sd = _mx_experts(E, H, I, seed=411)
    args = [a.numpy() for a in pack_experts(cu, su, cd, sd)]
    x = _exact_tokens(T, H, seed=412)
    norm = torch.ones(E, H)
    out = np.asarray(
        nki.simulate(ergo_moe_tkg_mx_mid_t_kernel)(
            _bf16(x), np.zeros((T, E), dtype=np.float32), *args, norm.numpy()
        )
    )
    assert np.array_equal(out, np.zeros((T, H), dtype=np.float32))


# --------------------------------------------------------------------------- SA-2 & SA-3 guarantees


def test_mid_t_sa2_keeps_far_blocks_all_tiers():
    """Blocks 20-25 binades below row max (zeroed by e4m3) stay exact in pm1d, B32, and B64."""
    T, H, I, E = 64, 2048, 2048, 4
    Ih = I // 2
    cu, su, cd, sd = _mx_experts(E, H, I, seed=505, outliers=False)
    cu.zero_()
    x = torch.zeros(T, H)
    # Expert 0 (Tier 1: 2 toks), Expert 1 (Tier 2: 8 toks), Expert 2 (Tier 3 B64: 36 toks)
    comb = torch.zeros(T, E, dtype=torch.float32)
    comb[[0, 1], 0] = 0.5
    comb[2:10, 1] = 0.6
    comb[10:46, 2] = 0.7
    for e in (0, 1, 2):
        k_pos = 7 + e * 512
        i_pos = 13 + e * 100
        for s_i in range(2):
            cu[e, s_i * Ih + i_pos, k_pos] = 3
            su[e, s_i * Ih + i_pos, :] = 120
            su[e, s_i * Ih + i_pos, k_pos // 32] = 100
            sd[e, :, (s_i * Ih + i_pos) // 32] -= 25
        # Verify e4m3 would zero those blocks
        assert mxfp4_to_fp8_rows(_to_blocks(cu[e]), su[e], fmt="e4m3")[2] > 0
        assert mxfp4_to_fp8_rows(_to_blocks(cd[e]), sd[e], fmt="e4m3")[2] > 0
    for t in range(46):
        e = 0 if t < 2 else (1 if t < 10 else 2)
        x[t, 7 + e * 512] = 1.0
    norm = torch.ones(E, H, dtype=torch.float32)
    args = [a.numpy() for a in pack_experts(cu, su, cd, sd)]
    out = np.asarray(
        nki.simulate(ergo_moe_tkg_mx_mid_t_kernel)(
            _bf16(x.bfloat16()), comb.numpy(), *args, norm.numpy(), eps=1e-12
        )
    )
    ref = _full_moe_ref(x.bfloat16(), comb, cu, su, cd, sd, norm, eps=1e-12)
    err = _rel_err(out[:46], ref[:46])
    assert err < 1e-5, err
    assert float((np.abs(out[:46]) > 0).mean()) > 0.95


def test_mid_t_sa3_fp32_accumulation_across_tiers():
    """A 2^-12 expert contribution summed onto a 1.0 expert across tiers is kept in FP32."""
    T, H, I, E = 64, 2048, 2048, 4
    cu, su, cd, sd = _mx_experts(E, H, I, seed=606)
    args = [a.numpy() for a in pack_experts(cu, su, cd, sd)]
    x = _exact_tokens(T, H, seed=607)
    norm = torch.ones(E, H, dtype=torch.float32)

    # Token 0 receives weight 1.0 from expert 2 (Tier 3 B64: 35 toks) and 2^-12 from expert 0 (Tier 1: 2 toks)
    comb_big = torch.zeros(T, E, dtype=torch.float32)
    comb_big[:35, 2] = 1.0
    comb_both = comb_big.clone()
    comb_both[0, 0] = 2.0**-12
    comb_both[1, 0] = 2.0**-12

    out_big = np.asarray(
        nki.simulate(ergo_moe_tkg_mx_mid_t_kernel)(_bf16(x), comb_big.numpy(), *args, norm.numpy(), eps=1e-6)
    )
    out_both = np.asarray(
        nki.simulate(ergo_moe_tkg_mx_mid_t_kernel)(_bf16(x), comb_both.numpy(), *args, norm.numpy(), eps=1e-6)
    )
    ref_big = _full_moe_ref(x, comb_big, cu, su, cd, sd, norm, eps=1e-6)
    ref_both = _full_moe_ref(x, comb_both, cu, su, cd, sd, norm, eps=1e-6)

    got_delta = out_both[0] - out_big[0]
    ref_delta = ref_both[0] - ref_big[0]
    delta_err = _rel_err(got_delta, ref_delta)
    assert delta_err < 1e-3, f"FP32 2^-12 contribution lost: delta_err={delta_err}"


# --------------------------------------------------------------------------- moe.py wiring


def test_moe_mid_t_dispatch_and_default_off(monkeypatch):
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
    monkeypatch.setattr(ergo_moe, "_MXFP4_POST_SCALE", True)
    monkeypatch.setattr(ergo_moe, "_MXFP4_MID_T", False)
    layer = ergo_moe.ErgoMoE(cfg)
    assert layer.mxfp4_mid_t is False

    cu, su, cd, sd = _mx_experts(E, H, I, seed=707)
    up_c, up_s, dn_c, dn_s = pack_experts(cu, su, cd, sd)
    with torch.no_grad():
        layer.up_codes.copy_(up_c)
        layer.up_sc.copy_(up_s)
        layer.dn_codes.copy_(dn_c)
        layer.dn_sc.copy_(dn_s)
        layer.expert_norm.copy_(0.5 + torch.rand(E, H, generator=torch.Generator().manual_seed(708)))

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

    # Set TKG_DGE=hw2 to verify dge wiring on both POST_SCALE and MID_T
    monkeypatch.setenv("VLLM_NEURON_ERGO_TKG_DGE", "hw2")

    # Default off: T=64 runs 2x32-token _routed_tkg_mx_chunks, never mid_t
    x64 = _exact_tokens(64, H, seed=710)
    comb64 = torch.zeros(64, E, dtype=torch.float32)
    comb64[:40, 0] = 0.5
    comb64[10:26, 1] = 0.4
    comb64[[0, 5, 63], 2] = 0.3
    # Route through forward_routed using pre-built routing that produces comb64 via direct helper check:
    y_off = layer._routed_tkg_mx_chunks(x64, comb64).detach()
    assert called[-1][0] == "ergo_moe_tkg_mx_pm_fused_kernel"
    assert called[-1][1]["dge"] == "hw2"

    # Enable mid_t: T=8 stays on pm_fused; T=16, T=64, T=128 use ergo_moe_tkg_mx_mid_t_kernel
    layer.mxfp4_mid_t = True
    # Also ensure FP8-only _COMPACT=1 doesn't misroute MXFP4 to reference!
    monkeypatch.setattr(ergo_moe, "_COMPACT", True)

    called.clear()
    # Build routing tensors (top_k=2) to exercise ErgoMoE.forward_routed end-to-end
    def _make_routing(T_cur: int):
        g = torch.Generator().manual_seed(800 + T_cur)
        w = torch.full((T_cur, 2), 0.5, dtype=torch.float32)
        ids = torch.stack(
            [torch.randint(0, 2, (T_cur,), generator=g), torch.randint(2, 4, (T_cur,), generator=g)], dim=1
        )
        return torch.cat([w, ids.float()], dim=1)

    x8 = _exact_tokens(8, H, seed=808)
    layer.forward_routed(x8, routing=_make_routing(8))
    assert called[-1][0] == "ergo_moe_tkg_mx_pm_fused_kernel"
    assert called[-1][1]["dge"] == "hw2"

    for T_cur in (16, 64):
        xt = _exact_tokens(T_cur, H, seed=810 + T_cur)
        rt = _make_routing(T_cur)
        got = layer.forward_routed(xt, routing=rt).detach()
        assert called[-1][0] == "ergo_moe_tkg_mx_mid_t_kernel"
        assert called[-1][1]["dge"] == "hw2"
        comb_ref = ergo_moe.dense_routing(rt[:, :2], rt[:, 2:].to(torch.int64), E)
        ref = _full_moe_ref(xt, comb_ref, cu, su, cd, sd, layer.expert_norm.detach(), eps=layer.eps)
        assert _rel_err(got.numpy(), ref) < 2e-5
