# SPDX-License-Identifier: Apache-2.0
"""Unit, wiring, and NKI simulator tests for the adaptive weight-stationary MXFP4
prefill kernel (``kernels/moe_cte_mx_opt.py``, ``VLLM_NEURON_ERGO_MXFP4_CTE_OPT``).

Works both inside a full vLLM/Neuron environment and standalone with
``pytest --noconftest``.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from dataclasses import dataclass

import numpy as np
import pytest
import torch

from ergo_neuron import mx4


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

    if _missing("vllm.distributed.parallel_state"):
        ps = _pkg("vllm.distributed.parallel_state")
        ps.get_tp_group = lambda: None
        ps.get_dcp_group = lambda: None

    if _missing("vllm_neuron.utils.weight_loader"):
        wl = _pkg("vllm_neuron.utils.weight_loader")

        @dataclass
        class _SafetensorsWeightLoader:
            transform: object = None
            spec: object = None

            def load(self, slices, rank):
                return (self.transform(slices, rank) if self.transform else slices[0][:]).contiguous()

        wl.SafetensorsWeightLoader = _SafetensorsWeightLoader
        wl.set_weight_loader = lambda p, l: setattr(p, "weight_loader", l)
        wl.sharding_weight_loader = lambda **kw: _SafetensorsWeightLoader()

    if _missing("vllm_neuron.model.neuron_config"):
        _pkg("vllm_neuron.model.neuron_config").NeuronConfig = object

    if _missing("transformers"):
        _pkg("transformers").PretrainedConfig = type("PretrainedConfig", (), {})

    if _missing("libtorch_neuronx_lite.nki.nki_hop"):
        nh = _pkg("libtorch_neuronx_lite.nki.nki_hop")
        nh.wrap_nki = lambda fn: fn


_ensure_stubs()

from ergo_neuron import moe as M  # noqa: E402
from ergo_neuron.config import ErgoConfig  # noqa: E402
from ergo_neuron.kernels.moe_cte_mx_opt import (  # noqa: E402
    SBUF_BUDGET,
    cte_opt_sbuf_bytes,
    ergo_moe_cte_mx_opt_kernel,
)


def _make_mx_weights(rng: np.random.Generator, E: int, H: int, I: int, sc_lo=124, sc_hi=130):
    up_blk = torch.from_numpy(rng.integers(0, 256, size=(E, I, H // 2), dtype=np.uint8))
    up_sc = torch.from_numpy(rng.integers(sc_lo, sc_hi, size=(E, I, H // 32), dtype=np.uint8))
    dn_blk = torch.from_numpy(rng.integers(0, 256, size=(E, H, I // 2), dtype=np.uint8))
    dn_sc = torch.from_numpy(rng.integers(sc_lo, sc_hi, size=(E, H, I // 32), dtype=np.uint8))
    up_c = torch.stack([mx4.pack_expert_codes(up_blk[e], n_shards=2) for e in range(E)])
    up_s = torch.stack([mx4.pack_expert_scales(up_blk[e], up_sc[e], n_shards=2) for e in range(E)])
    dn_c = torch.stack([mx4.pack_expert_codes(dn_blk[e], n_shards=1) for e in range(E)])
    dn_s = torch.stack([mx4.pack_expert_scales(dn_blk[e], dn_sc[e], n_shards=1) for e in range(E)])
    norm = torch.from_numpy(rng.uniform(0.5, 1.5, size=(E, H)).astype(np.float32))
    return up_c, up_s, dn_c, dn_s, norm


def _ref_fp64(x_bf16, comb, up_c, up_s, dn_c, dn_s, norm, eps=1e-6):
    xf = x_bf16.to(torch.float64)
    out = torch.zeros(x_bf16.shape, dtype=torch.float64)
    for e in range(up_c.shape[0]):
        wu = mx4.dequant_packed_kn(up_c[e], up_s[e]).to(torch.float64)
        wd = mx4.dequant_packed_kn(dn_c[e], dn_s[e]).to(torch.float64)
        h = torch.relu(xf @ wu).square().to(torch.bfloat16).to(torch.float64)
        y = h @ wd
        r = torch.rsqrt((y * y).mean(dim=-1, keepdim=True) + eps)
        out = out + (y * r * norm[e].to(torch.float64)) * comb[:, e : e + 1].to(torch.float64)
    return out.to(torch.float32)


def test_sbuf_budget_production_shapes():
    for kw in [
        dict(T=2048, H=8192, I=4096, E=4, hc_b128=2048, hc_b256=1024, hc_b512=1024, nbuf=2, nconv=2, up_g=4, dn_g=4, max_block_tiles=4),
        dict(T=2048, H=8192, I=4096, E=4, hc_b128=2048, hc_b256=2048, hc_b512=1024, nbuf=2, nconv=2, up_g=4, dn_g=4, max_block_tiles=4),
        dict(T=2048, H=8192, I=4096, E=4, hc_b128=2048, hc_b256=1024, hc_b512=1024, nbuf=4, nconv=2, up_g=2, dn_g=2, max_block_tiles=4),
        dict(T=256, H=8192, I=4096, E=4),
        dict(T=192, H=8192, I=4096, E=4),
    ]:
        sb = cte_opt_sbuf_bytes(**kw)
        assert sb <= SBUF_BUDGET, f"{kw} -> {sb / 1024:.1f} KiB > {SBUF_BUDGET / 1024:.1f} KiB"


def test_default_flag_is_off():
    assert M._MXFP4_CTE_OPT is False


def test_wiring_dispatch_opt_vs_base(monkeypatch):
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
    monkeypatch.setattr(M, "_EXPERTS_MXFP4", True)

    calls = []

    class _Recorder:
        def __init__(self, fn):
            self.fn = fn

        def __getitem__(self, grid):
            return self

        def __call__(self, **kw):
            calls.append((self.fn.__name__, sorted(kw.keys())))
            return torch.zeros_like(kw["hidden_states"], dtype=torch.float32)

    nh = sys.modules["libtorch_neuronx_lite.nki.nki_hop"]
    monkeypatch.setattr(nh, "wrap_nki", lambda fn: _Recorder(fn))

    # Flag ON -> bypasses build_blockwise_mapping and calls ergo_moe_cte_mx_opt_kernel with comb.
    monkeypatch.setattr(M, "_MXFP4_CTE_OPT", True)
    mod_on = M.ErgoMoE(cfg)
    x = torch.zeros(256, 1024, dtype=torch.bfloat16)
    comb = torch.zeros(256, 4, dtype=torch.float32)
    out = mod_on._routed_blocksparse_mx(x, comb)
    assert out.shape == (256, 1024) and out.dtype == torch.float32
    assert len(calls) == 1 and calls[0][0] == "ergo_moe_cte_mx_opt_kernel"
    assert "comb" in calls[0][1] and "token_position_to_id" not in calls[0][1]

    # Flag OFF -> calls build_blockwise_mapping + baseline ergo_moe_cte_mx_kernel.
    calls.clear()
    monkeypatch.setattr(M, "_MXFP4_CTE_OPT", False)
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
    out2 = mod_off._routed_blocksparse_mx(x, comb)
    assert out2.shape == (256, 1024) and out2.dtype == torch.float32
    assert len(calls) == 1 and calls[0][0] == "ergo_moe_cte_mx_kernel"
    assert "token_position_to_id" in calls[0][1]


def _sim_run(x_t, comb, up_c, up_s, dn_c, dn_s, norm, **kw):
    nki = pytest.importorskip("nki")
    ml_dtypes = pytest.importorskip("ml_dtypes")
    x_np = x_t.view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
    return nki.simulate(ergo_moe_cte_mx_opt_kernel)[2](
        x_np, comb, up_c.numpy(), up_s.numpy(), dn_c.numpy(), dn_s.numpy(), norm.numpy(), **kw
    )


@pytest.mark.parametrize("gp_frac", [0.0, 0.25, 0.5])
def test_sim_adaptive_all_block_sizes_and_gp_split(gp_frac):
    rng = np.random.default_rng(101)
    T, H, I, E = 640, 1024, 1024, 4
    up_c, up_s, dn_c, dn_s, norm = _make_mx_weights(rng, E, H, I)
    x_t = torch.from_numpy(rng.standard_normal((T, H)).astype(np.float32)).to(torch.bfloat16)

    # Counts [0, 129 (B=256), 384 (B=512 w/ 4th tile -1), 640 (B=512 + B=128)]
    comb = np.zeros((T, E), dtype=np.float32)
    comb[rng.choice(T, 129, replace=False), 1] = rng.uniform(0.1, 0.9, size=129)
    comb[rng.choice(T, 384, replace=False), 2] = rng.uniform(0.1, 0.9, size=384)
    comb[:, 3] = rng.uniform(0.1, 0.9, size=T)

    ref = _ref_fp64(x_t, torch.from_numpy(comb), up_c, up_s, dn_c, dn_s, norm).numpy()
    got = _sim_run(
        x_t, comb, up_c, up_s, dn_c, dn_s, norm,
        eps=1e-6, gp_frac=gp_frac, hc_b128=1024, hc_b256=1024, hc_b512=1024,
        nbuf=2, nconv=2, up_g=4, dn_g=4, scalar_scale=True, max_block_tiles=4,
    )
    rel = np.linalg.norm(got - ref) / (np.linalg.norm(ref) + 1e-12)
    assert rel < 5e-4, f"gp_frac={gp_frac} rel_err={rel}"


def test_sim_empty_and_non_mult_128_and_many_experts():
    rng = np.random.default_rng(202)
    H, I = 1024, 1024
    # 1) empty
    up_c, up_s, dn_c, dn_s, norm = _make_mx_weights(rng, 4, H, I)
    x_t = torch.from_numpy(rng.standard_normal((256, H)).astype(np.float32)).to(torch.bfloat16)
    got_e = _sim_run(
        x_t, np.zeros((256, 4), dtype=np.float32), up_c, up_s, dn_c, dn_s, norm,
        hc_b128=1024, hc_b256=1024, hc_b512=1024,
    )
    assert np.max(np.abs(got_e)) == 0.0

    # 2) non-multiple-of-128 T=192 (DSpark C24 verify shape)
    comb_v = np.zeros((192, 4), dtype=np.float32)
    comb_v[rng.choice(192, 1, replace=False), 0] = 0.6
    comb_v[rng.choice(192, 150, replace=False), 2] = rng.uniform(0.1, 0.9, size=150)
    ref_v = _ref_fp64(x_t[:192], torch.from_numpy(comb_v), up_c, up_s, dn_c, dn_s, norm).numpy()
    got_v = _sim_run(
        x_t[:192], comb_v, up_c, up_s, dn_c, dn_s, norm,
        gp_frac=0.25, hc_b128=1024, hc_b256=1024, hc_b512=1024,
    )
    rel_v = np.linalg.norm(got_v - ref_v) / (np.linalg.norm(ref_v) + 1e-12)
    assert rel_v < 5e-4, f"T=192 rel_err={rel_v}"

    # 3) E = 10 (> 8 GpSimd lanes -> tests multi-group nonzero_with_count loop)
    up_c10, up_s10, dn_c10, dn_s10, norm10 = _make_mx_weights(rng, 10, H, I)
    comb10 = np.zeros((160, 10), dtype=np.float32)
    comb10[rng.choice(160, 20, replace=False), 0] = 0.5
    comb10[rng.choice(160, 140, replace=False), 9] = 0.8
    ref10 = _ref_fp64(x_t[:160], torch.from_numpy(comb10), up_c10, up_s10, dn_c10, dn_s10, norm10).numpy()
    got10 = _sim_run(
        x_t[:160], comb10, up_c10, up_s10, dn_c10, dn_s10, norm10,
        hc_b128=1024, hc_b256=1024, hc_b512=1024,
    )
    rel10 = np.linalg.norm(got10 - ref10) / (np.linalg.norm(ref10) + 1e-12)
    assert rel10 < 5e-4, f"E=10 rel_err={rel10}"


def test_sim_sa2_far_scales_and_sa3_fp32_sum():
    rng = np.random.default_rng(303)
    T, H, I, E = 256, 1024, 1024, 4
    x_t = torch.from_numpy(rng.standard_normal((T, H)).astype(np.float32)).to(torch.bfloat16)

    # SA-2 far-scale test: one block per output row at scale 147, rest 20 binades lower (127),
    # with only small-scale blocks nonzero -> 0 blocks zeroed.
    up_blk = torch.from_numpy(rng.integers(1, 16, size=(E, I, H // 2), dtype=np.uint8) * 17)
    up_sc = torch.full((E, I, H // 32), 107, dtype=torch.uint8)
    up_sc[:, :, 0] = 127
    dn_blk = torch.from_numpy(rng.integers(1, 16, size=(E, H, I // 2), dtype=np.uint8) * 17)
    dn_sc = torch.full((E, H, I // 32), 107, dtype=torch.uint8)
    dn_sc[:, :, 0] = 127
    # Zero out the high-scale block 0 so the entire output comes from the 20-binade-lower blocks!
    up_blk[:, :, :16] = 0
    dn_blk[:, :, :16] = 0
    up_c = torch.stack([mx4.pack_expert_codes(up_blk[e], n_shards=2) for e in range(E)])
    up_s = torch.stack([mx4.pack_expert_scales(up_blk[e], up_sc[e], n_shards=2) for e in range(E)])
    dn_c = torch.stack([mx4.pack_expert_codes(dn_blk[e], n_shards=1) for e in range(E)])
    dn_s = torch.stack([mx4.pack_expert_scales(dn_blk[e], dn_sc[e], n_shards=1) for e in range(E)])
    norm = torch.ones(E, H, dtype=torch.float32)

    comb_far = np.zeros((T, E), dtype=np.float32)
    comb_far[:, 0] = 1.0
    ref_far = _ref_fp64(x_t, torch.from_numpy(comb_far), up_c, up_s, dn_c, dn_s, norm).numpy()
    got_far = _sim_run(
        x_t, comb_far, up_c, up_s, dn_c, dn_s, norm,
        gp_frac=0.25, hc_b128=1024, hc_b256=1024, hc_b512=1024,
    )
    nz_frac = float(np.mean(np.abs(got_far) > 0))
    rel_far = np.linalg.norm(got_far - ref_far) / (np.linalg.norm(ref_far) + 1e-12)
    assert nz_frac > 0.99 and rel_far < 5e-4, f"far nz={nz_frac} rel={rel_far}"

    # SA-3 FP32 cross-expert sum test: expert 0 has weight 1.0, expert 1 has weight 2**-12
    # (below BF16 ULP of 2**-7 -> BF16 sum drops it, FP32 sum keeps it).
    up_c2, up_s2, dn_c2, dn_s2, norm2 = _make_mx_weights(rng, E, H, I)
    comb_0 = np.zeros((T, E), dtype=np.float32)
    comb_0[:, 0] = 1.0
    comb_both = comb_0.copy()
    comb_both[:, 1] = 2.0**-12
    comb_1 = np.zeros((T, E), dtype=np.float32)
    comb_1[:, 1] = 2.0**-12

    y0 = _sim_run(x_t, comb_0, up_c2, up_s2, dn_c2, dn_s2, norm2, hc_b128=1024, hc_b256=1024, hc_b512=1024)
    y1 = _sim_run(x_t, comb_1, up_c2, up_s2, dn_c2, dn_s2, norm2, hc_b128=1024, hc_b256=1024, hc_b512=1024)
    yb = _sim_run(x_t, comb_both, up_c2, up_s2, dn_c2, dn_s2, norm2, hc_b128=1024, hc_b256=1024, hc_b512=1024)
    diff = yb - y0
    rel_sa3 = np.linalg.norm(diff - y1) / (np.linalg.norm(y1) + 1e-12)
    assert rel_sa3 < 1e-3, f"SA-3 FP32 sum lost small expert: rel={rel_sa3}"
