# SPDX-License-Identifier: Apache-2.0
"""Unit, NKI simulator, and Trn2 zero-spill compile tests for:
- ``VLLM_NEURON_ERGO_MXFP4_ROWS_IMPL=hybrid`` (per-expert dynamic split: <= 8 routed tokens
  -> 1D post-scale ``Tm=8``, > 8 routed tokens -> exact E5M2 dense ``block_t=32``),
- ``VLLM_NEURON_ERGO_MXFP4_E5M2_VECTOR_FRAC`` (VectorE / GpSimd split on E5M2 scale),
- ``VLLM_NEURON_ERGO_MXFP4_CTE_GP_FRAC`` (VectorE / GpSimd split on CTE prefill scale).
"""

from __future__ import annotations

import os
import tempfile

import numpy as np
import pytest
import torch

from ergo_neuron import moe as ergo_moe
from ergo_neuron import mx4
from ergo_neuron.mx4_exact import compute_e5m2_row_exponents

nki = pytest.importorskip("nki")
ml_dtypes = pytest.importorskip("ml_dtypes")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

from ergo_neuron.kernels.moe_cte_mx_opt import ergo_moe_cte_mx_opt_kernel  # noqa: E402
from ergo_neuron.kernels.moe_tkg_mx import pack_experts  # noqa: E402
from ergo_neuron.kernels.moe_tkg_mx_opt import (  # noqa: E402
    SBUF_BUDGET,
    build_decode_chunks_torch,
    ergo_moe_tkg_mx_e5m2_rows_kernel,
    ergo_moe_tkg_mx_pm_fused_kernel,
    pm_sbuf_bytes,
)


def _bf16(t: torch.Tensor) -> np.ndarray:
    return t.float().numpy().astype(ml_dtypes.bfloat16)


def _make_problem(T: int, H: int = 2048, I: int = 2048, E: int = 4, seed: int = 7):
    g = torch.Generator().manual_seed(seed)
    cu = torch.randint(0, 16, (E, I, H), generator=g, dtype=torch.uint8)
    su = (120 + torch.randint(-3, 4, (E, I, H // mx4.MX_BLOCK), generator=g)).to(torch.uint8)
    cd = torch.randint(0, 16, (E, H, I), generator=g, dtype=torch.uint8)
    sd = (120 + torch.randint(-3, 4, (E, H, I // mx4.MX_BLOCK), generator=g)).to(torch.uint8)
    up_c, up_s, dn_c, dn_s = pack_experts(cu, su, cd, sd)
    x = (torch.randn(T, H, generator=g) * 0.1).to(torch.bfloat16)
    norm = torch.ones(E, H, dtype=torch.float32) + 0.05 * torch.randn(E, H, generator=g)
    up_row_s = compute_e5m2_row_exponents(up_s)
    dn_row_s = compute_e5m2_row_exponents(dn_s.view(E, 2, -1, H))
    return x, cu, su, cd, sd, up_c, up_s, dn_c, dn_s, norm, up_row_s, dn_row_s


def _ref_moe(x, comb, cu, su, cd, sd, norm, eps: float = 1e-6):
    T, H = x.shape
    out = torch.zeros(T, H, dtype=torch.float64)
    for e in range(cu.shape[0]):
        if not (comb[:, e] != 0).any():
            continue
        wu = mx4.dequant_kn(cu[e], su[e]).double()
        wd = mx4.dequant_kn(cd[e], sd[e]).double()
        h = torch.relu((x.double() @ wu).float()).square().bfloat16().double()
        y = h @ wd
        y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps)
        out = out + y * norm[e].double() * comb[:, e : e + 1].double()
    return out.float()


def test_env_frac_parsers(monkeypatch):
    monkeypatch.delenv("VLLM_NEURON_ERGO_MXFP4_E5M2_VECTOR_FRAC", raising=False)
    monkeypatch.delenv("VLLM_NEURON_ERGO_MXFP4_CTE_GP_FRAC", raising=False)
    assert ergo_moe.mxfp4_e5m2_vector_frac() == 1.0
    assert ergo_moe.mxfp4_cte_gp_frac() == 0.0

    monkeypatch.setenv("VLLM_NEURON_ERGO_MXFP4_E5M2_VECTOR_FRAC", "0.8125")
    monkeypatch.setenv("VLLM_NEURON_ERGO_MXFP4_CTE_GP_FRAC", "0.1875")
    assert ergo_moe.mxfp4_e5m2_vector_frac() == pytest.approx(0.8125)
    assert ergo_moe.mxfp4_cte_gp_frac() == pytest.approx(0.1875)

    for bad in ("0", "-0.1", "1.5", "abc"):
        monkeypatch.setenv("VLLM_NEURON_ERGO_MXFP4_E5M2_VECTOR_FRAC", bad)
        with pytest.raises(ValueError):
            ergo_moe.mxfp4_e5m2_vector_frac()
    for bad in ("-0.1", "1.0", "1.2", "xyz"):
        monkeypatch.setenv("VLLM_NEURON_ERGO_MXFP4_CTE_GP_FRAC", bad)
        with pytest.raises(ValueError):
            ergo_moe.mxfp4_cte_gp_frac()


def test_tm8_sbuf_fits_ergo_dimensions():
    assert pm_sbuf_bytes(8, 8192, 2048, 4, fused=True) <= SBUF_BUDGET


@pytest.mark.parametrize("pattern", ["mixed", "all_light", "all_heavy"])
def test_hybrid_disjoint_expert_split_matches_reference(pattern):
    """Disjoint per-expert split (<=8 -> pm_fused Tm=8, >8 -> e5m2_v3 split 0.8125) matches reference."""
    T, H, I, E = 24, 2048, 2048, 4
    x, cu, su, cd, sd, up_c, up_s, dn_c, dn_s, norm, up_rs, dn_rs = _make_problem(
        T=T, H=H, I=I, E=E, seed=11
    )

    comb = torch.zeros(T, E, dtype=torch.float32)
    if pattern == "mixed":
        comb[[0, 5, 11], 0] = 0.4
        comb[0:8, 1] = 0.6
        comb[4:16, 2] = 0.5
    elif pattern == "all_light":
        comb[0:4, 0] = 0.5
        comb[8:16, 1] = 0.5
    else:
        comb[0:12, 0] = 0.5
        comb[10:22, 2] = 0.5

    ref = _ref_moe(x, comb, cu, su, cd, sd, norm)

    exp_cnt = (comb != 0).sum(dim=0)
    light_mask = (exp_cnt <= 8).unsqueeze(0)
    comb_light = torch.where(light_mask, comb, torch.zeros_like(comb))
    comb_heavy = torch.where(light_mask, torch.zeros_like(comb), comb)

    ce_l, ct_l, ca_l, nc_l = build_decode_chunks_torch(comb_light, chunk_t=8, max_chunks=E)
    out_l = nki.simulate(ergo_moe_tkg_mx_pm_fused_kernel)(
        _bf16(x), ce_l.numpy(), ct_l.numpy(), ca_l.numpy(), nc_l.numpy(),
        up_c.numpy(), up_s.numpy(), dn_c.numpy(), dn_s.numpy(), norm.numpy(),
        eps=1e-6, dge="auto", nbuf=4, nconv=2, scalar_scale=True, tile_mode="1d",
    )
    ce_h, ct_h, ca_h, nc_h = build_decode_chunks_torch(comb_heavy, chunk_t=16)
    out_h = nki.simulate(ergo_moe_tkg_mx_e5m2_rows_kernel)(
        _bf16(x), ce_h.numpy(), ct_h.numpy(), ca_h.numpy(), nc_h.numpy(),
        up_c.numpy(), up_s.numpy(), dn_c.numpy(), dn_s.numpy(), norm.numpy(),
        up_row_s=up_rs.numpy(), dn_row_s=dn_rs.numpy(),
        eps=1e-6, dge="auto", nbuf=4, nconv=2, scale_engine="split", vector_frac=0.8125,
    )
    got = torch.from_numpy(np.asarray(out_l, np.float32) + np.asarray(out_h, np.float32))
    assert torch.isfinite(got).all()
    rel = float((got - ref).abs().max() / ref.abs().max().clamp(min=1e-6))
    assert rel < 5e-3, f"pattern={pattern} rel_err={rel}"


def test_cte_opt_gp_frac_01875_matches_reference():
    T, H, I, E = 128, 2048, 2048, 2
    x, cu, su, cd, sd, up_c, up_s, dn_c, dn_s, norm, _, _ = _make_problem(
        T=T, H=H, I=I, E=E, seed=21
    )
    comb = torch.zeros(T, E, dtype=torch.float32)
    comb[0:64, 0] = 0.5
    comb[32:128, 1] = 0.5
    ref = _ref_moe(x, comb, cu, su, cd, sd, norm)
    got = nki.simulate(ergo_moe_cte_mx_opt_kernel)(
        _bf16(x), comb.numpy(), up_c.numpy(), up_s.numpy(), dn_c.numpy(), dn_s.numpy(),
        norm.numpy(), eps=1e-6, gp_frac=0.1875,
    )
    got_t = torch.from_numpy(np.asarray(got, np.float32))
    assert torch.isfinite(got_t).all()
    rel = float((got_t - ref).abs().max() / ref.abs().max().clamp(min=1e-6))
    assert rel < 5e-3, f"cte_opt gp_frac=0.1875 rel_err={rel}"


def test_full_ergo_zero_spill_trn2_compile_tm8_vfrac08125_gp01875():
    """Compile full-Ergo (H=8192, I=4096, E=4, LNC=2) pm_fused(Tm=8), e5m2_v3(vector_frac=0.8125),
    and cte_opt(gp_frac=0.1875) with strict zero-spill SBUF allocation on Trn2."""
    import nki.compiler.driver as drv
    import nki.compiler.frontend as fe

    H, I, E = 8192, 4096, 4
    Ih, Iq = I // 2, I // 4

    pm_in = dict(
        x=np.zeros((256, H), dtype=ml_dtypes.bfloat16),
        chunk_exp=np.zeros((E, 1), dtype=np.int32),
        chunk_tok=np.zeros((E, 8), dtype=np.int32),
        chunk_aff=np.zeros((E, 8), dtype=np.float32),
        num_chunks=np.array([[2]], dtype=np.int32),
        up_codes=np.zeros((E, 2, H, Iq), dtype=np.uint8),
        up_sc=np.zeros((E, 2, H // 32, Ih), dtype=np.uint8),
        dn_codes=np.zeros((E, I, H // 2), dtype=np.uint8),
        dn_sc=np.zeros((E, I // 32, H), dtype=np.uint8),
        expert_norm=np.ones((E, H), dtype=np.float32),
    )
    e5_in = dict(
        x=np.zeros((256, H), dtype=ml_dtypes.bfloat16),
        chunk_exp=np.zeros((32, 1), dtype=np.int32),
        chunk_tok=np.zeros((32, 32), dtype=np.int32),
        chunk_aff=np.zeros((32, 32), dtype=np.float32),
        num_chunks=np.array([[2]], dtype=np.int32),
        up_codes=np.zeros((E, 2, H, Iq), dtype=np.uint8),
        up_sc=np.zeros((E, 2, H // 32, Ih), dtype=np.uint8),
        dn_codes=np.zeros((E, I, H // 2), dtype=np.uint8),
        dn_sc=np.zeros((E, I // 32, H), dtype=np.uint8),
        expert_norm=np.ones((E, H), dtype=np.float32),
        up_row_s=np.full((E, 2, Ih), 120, dtype=np.uint8),
        dn_row_s=np.full((E, 2, H), 120, dtype=np.uint8),
    )
    cte_in = dict(
        hidden_states=np.zeros((2048, H), dtype=ml_dtypes.bfloat16),
        comb=np.zeros((2048, E), dtype=np.float32),
        up_codes=np.zeros((E, 2, H, Iq), dtype=np.uint8),
        up_sc=np.zeros((E, 2, H // 32, Ih), dtype=np.uint8),
        dn_codes=np.zeros((E, I, H // 2), dtype=np.uint8),
        dn_sc=np.zeros((E, I // 32, H), dtype=np.uint8),
        expert_norm=np.ones((E, H), dtype=np.float32),
    )

    frontend = fe.resolve_frontend_cls()()
    for label, fn, kw in [
        ("pm_fused_tm8", ergo_moe_tkg_mx_pm_fused_kernel.func, {**pm_in, "eps": 1e-6, "dge": "auto", "nbuf": 4, "nconv": 2, "scalar_scale": True, "tile_mode": "1d"}),
        ("e5m2_v3_vfrac08125", ergo_moe_tkg_mx_e5m2_rows_kernel.func, {**e5_in, "eps": 1e-6, "dge": "auto", "nbuf": 4, "nconv": 2, "scale_engine": "split", "vector_frac": 0.8125}),
        ("cte_opt_gp01875", ergo_moe_cte_mx_opt_kernel.func, {**cte_in, "eps": 1e-6, "gp_frac": 0.1875}),
    ]:
        with tempfile.TemporaryDirectory(prefix=f"test_nki_{label}_") as wd:
            copts = drv.CompileOptions(target="trn2", lnc=2, artifacts_dir=wd, nki_alloc_fallback=False)
            bir = drv.compile_to_bir(fn, frontend=frontend, inputs=kw, compile_opts=copts, enable_cache=False)
            assert bir is not None, f"{label} failed zero-spill Trn2 BIR compile"


def test_full_ergo_zero_spill_trn2_compile_eplb_e5_hybrid16():
    """Compile full-Ergo EPLB redundant layout (H=8192, I=4096, E=5, LNC=2) rows_kernel(16) and
    e5m2_v3(32, vector_frac=0.8125) with strict zero-spill SBUF allocation on Trn2."""
    import nki.compiler.driver as drv
    import nki.compiler.frontend as fe
    from ergo_neuron.kernels.moe_tkg_mx_opt import ergo_moe_tkg_mx_rows_kernel

    H, I, E = 8192, 4096, 5
    Ih, Iq = I // 2, I // 4
    rows16_in = dict(
        x=np.zeros((256, H), dtype=ml_dtypes.bfloat16),
        chunk_exp=np.zeros((16, 1), dtype=np.int32),
        chunk_tok=np.zeros((16, 16), dtype=np.int32),
        chunk_aff=np.zeros((16, 16), dtype=np.float32),
        num_chunks=np.array([[2]], dtype=np.int32),
        up_codes=np.zeros((E, 2, H, Iq), dtype=np.uint8),
        up_sc=np.zeros((E, 2, H // 32, Ih), dtype=np.uint8),
        dn_codes=np.zeros((E, I, H // 2), dtype=np.uint8),
        dn_sc=np.zeros((E, I // 32, H), dtype=np.uint8),
        expert_norm=np.ones((E, H), dtype=np.float32),
        eps=1e-6,
        dge="auto",
        nbuf=3,
        nconv=2,
        scalar_scale=True,
    )
    e5_in = dict(
        x=np.zeros((256, H), dtype=ml_dtypes.bfloat16),
        chunk_exp=np.zeros((32, 1), dtype=np.int32),
        chunk_tok=np.zeros((32, 32), dtype=np.int32),
        chunk_aff=np.zeros((32, 32), dtype=np.float32),
        num_chunks=np.array([[2]], dtype=np.int32),
        up_codes=np.zeros((E, 2, H, Iq), dtype=np.uint8),
        up_sc=np.zeros((E, 2, H // 32, Ih), dtype=np.uint8),
        dn_codes=np.zeros((E, I, H // 2), dtype=np.uint8),
        dn_sc=np.zeros((E, I // 32, H), dtype=np.uint8),
        expert_norm=np.ones((E, H), dtype=np.float32),
        up_row_s=np.full((E, 2, Ih), 120, dtype=np.uint8),
        dn_row_s=np.full((E, 2, H), 120, dtype=np.uint8),
        eps=1e-6,
        dge="auto",
        nbuf=4,
        nconv=2,
        scale_engine="split",
        vector_frac=0.8125,
    )
    from ergo_neuron.kernels.moe_tkg_mx_mid_t import ergo_moe_tkg_mx_mid_t_kernel

    cte4096_in = dict(
        hidden_states=np.zeros((4096, H), dtype=ml_dtypes.bfloat16),
        comb=np.zeros((4096, E), dtype=np.float32),
        up_codes=np.zeros((E, 2, H, Iq), dtype=np.uint8),
        up_sc=np.zeros((E, 2, H // 32, Ih), dtype=np.uint8),
        dn_codes=np.zeros((E, I, H // 2), dtype=np.uint8),
        dn_sc=np.zeros((E, I // 32, H), dtype=np.uint8),
        expert_norm=np.ones((E, H), dtype=np.float32),
        eps=1e-6,
        gp_frac=0.0,
    )
    mid128_in = dict(
        x=np.zeros((128, H), dtype=ml_dtypes.bfloat16),
        comb=np.zeros((128, E), dtype=np.float32),
        up_codes=cte4096_in["up_codes"],
        up_sc=cte4096_in["up_sc"],
        dn_codes=cte4096_in["dn_codes"],
        dn_sc=cte4096_in["dn_sc"],
        expert_norm=cte4096_in["expert_norm"],
        eps=1e-6,
        dge="auto",
        nbuf=4,
        nconv=2,
        scalar_scale=True,
    )
    mid256_in = {**mid128_in, "x": np.zeros((256, H), dtype=ml_dtypes.bfloat16), "comb": np.zeros((256, E), dtype=np.float32)}
    frontend = fe.resolve_frontend_cls()()
    for label, fn, kw in [
        ("rows16_eplb_e5", ergo_moe_tkg_mx_rows_kernel.func, rows16_in),
        ("e5m2_v3_eplb_e5", ergo_moe_tkg_mx_e5m2_rows_kernel.func, e5_in),
        ("cte_opt_T4096_eplb_e5", ergo_moe_cte_mx_opt_kernel.func, cte4096_in),
        ("mid_t_T128_eplb_e5", ergo_moe_tkg_mx_mid_t_kernel.func, mid128_in),
        ("mid_t_T256_eplb_e5", ergo_moe_tkg_mx_mid_t_kernel.func, mid256_in),
    ]:
        with tempfile.TemporaryDirectory(prefix=f"test_nki_{label}_") as wd:
            copts = drv.CompileOptions(target="trn2", lnc=2, artifacts_dir=wd, nki_alloc_fallback=False)
            bir = drv.compile_to_bir(fn, frontend=frontend, inputs=kw, compile_opts=copts, enable_cache=False)
            assert bir is not None, f"{label} failed zero-spill Trn2 BIR compile"
