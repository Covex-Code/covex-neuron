# SPDX-License-Identifier: Apache-2.0
"""Native MXFP4 experts: host layout (CPU) and the BF16 conversion in SBUF (NKI simulator).

The simulator tests convert whole weight matrices with the kernel helpers and compare
every BF16 weight bit for bit with ``code * 2**(s - 127)``, including blocks far below
their row's largest scale (the ones per-row FP8 sets to zero), then run the decode
kernel's column-tiled matmul on the converted tiles."""

import os

import numpy as np
import pytest
import torch
from ergo_neuron import mx4
from ergo_neuron.mxfp4 import mxfp4_dequant_reference, mxfp4_to_fp8_rows


def random_mxfp4(n, k, seed=0, outliers=True, extremes=True):
    """Codes ``[n, k]`` (0..15) and E8M0 scales ``[n, k / 32]`` like the checkpoint's: scales
    near 120, all 16 codes, some all-zero blocks and (``outliers``) blocks 14 to 30 binades
    below their row's largest, plus (``extremes``) the extreme exponents the kernel accepts."""
    g = torch.Generator().manual_seed(seed)
    codes = torch.randint(0, 16, (n, k), generator=g, dtype=torch.uint8)
    nb = k // mx4.MX_BLOCK
    scales = (120 + torch.randint(-3, 3, (n, nb), generator=g)).to(torch.uint8)
    blk = codes.view(n, nb, mx4.MX_BLOCK)
    zero = torch.rand(n, nb, generator=g) < 0.01
    blk[zero] = 0
    if outliers:
        far = torch.rand(n, nb, generator=g) < 0.02
        drop = torch.randint(14, 31, (n, nb), generator=g)
        scales = torch.where(far, (scales.int() - drop).clamp(min=mx4.SCALE_MIN), scales.int()).to(torch.uint8)
        if extremes:  # the smallest and largest exponents, and all-zero blocks with ones the kernel can't use
            scales[0, 0], scales[1, 0] = mx4.SCALE_MIN, mx4.SCALE_MAX
            blk[2, 0], blk[3, 0] = 0, 8  # +0 and -0 codes
            scales[2, 0], scales[3, 0] = 249, 254
    return codes, scales


# ---------------------------------------------------------------------------- CPU


def test_place_decodes_to_e4m3_times_2_pow_minus_6():
    """Every (lo, hi) code pair decodes, with the kernel's word formulas, to e4m3 code * 2**-6."""
    lo, hi = torch.meshgrid(torch.arange(16), torch.arange(16), indexing="ij")
    b = mx4.place(lo.flatten(), hi.flatten()).to(torch.int32)
    lo8 = ((b << 2) & 0x9C).to(torch.uint8).view(torch.float8_e4m3fn).float()
    hi8 = ((b & 0x98) | ((b >> 4) & 0x04)).to(torch.uint8).view(torch.float8_e4m3fn).float()
    v = torch.tensor(mx4.FP4_VALUES)
    assert torch.equal(lo8, v[lo.flatten()] / 64) and torch.equal(hi8, v[hi.flatten()] / 64)
    assert len(set(b.tolist())) == 256  # a bijection: every byte is one code pair


def test_reference_matches_mxfp4_py():
    codes, scales = random_mxfp4(64, 256)
    blocks = (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.uint8)  # checkpoint packing
    assert torch.equal(mx4.codes_from_checkpoint(blocks), codes)
    ref = mxfp4_dequant_reference(blocks, scales).float()
    assert torch.equal(mx4.dequant_kn(codes, scales), ref.transpose(0, 1))


def test_far_blocks_are_what_per_row_fp8_drops():
    """The outlier blocks are the ones e4m3 mxfp4.py zeroes; the MXFP4 path keeps them."""
    codes, scales = random_mxfp4(64, 256)
    blocks = (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.uint8)
    _, _, n_clamped = mxfp4_to_fp8_rows(blocks, scales, fmt="e4m3")
    assert n_clamped > 0
    w = mx4.dequant_kn(codes, scales)
    assert torch.equal(w.bfloat16().float(), w)  # every value is exact in BF16


@pytest.mark.parametrize("k", [2048, 4096, 8192])
def test_tile_rows_is_a_permutation_with_one_block_per_partition(k):
    rows = mx4.tile_rows(k)
    assert sorted(rows.tolist()) == list(range(k))
    _, _, J, NS = mx4.tiling(k)
    blocks = (rows // mx4.MX_BLOCK).view(NS, J, mx4.P)
    # all tiles of a super-tile see the same block on a partition, so they share one scale row
    assert torch.equal(blocks, blocks[:, :1].expand_as(blocks))


def test_safe_scales_clears_zero_blocks_and_refuses_bad_exponents():
    codes, scales = random_mxfp4(8, 64, outliers=False)
    codes.view(8, 2, 32)[3, 1] = 8  # an all-zero block (-0 codes) ...
    scales[3, 1] = 249  # ... with an exponent whose BF16 scale is inf
    out = mx4.safe_scales(scales, codes)
    assert out[3, 1] == 127
    out[3, 1] = 249
    assert torch.equal(out, scales)  # nothing else changes
    scales[3, 1] = 255  # NaN in the MX spec, even for an all-zero block
    with pytest.raises(AssertionError, match="NaN"):
        mx4.safe_scales(scales, codes)
    scales[3, 1] = 120
    scales[5, 0] = 1  # a nonzero block below SCALE_MIN
    with pytest.raises(AssertionError, match="outside"):
        mx4.safe_scales(scales, codes)


# ---------------------------------------------------------------------------- NKI simulator

nki = pytest.importorskip("nki")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")  # two programs = the two physical cores

import nki.isa as nisa  # noqa: E402
import nki.language as nl  # noqa: E402

from ergo_neuron.kernels import mx4_convert as cv  # noqa: E402
from ergo_neuron.kernels.moe_tkg import _transpose_tiles  # noqa: E402

CT, CT_N = 32, 512


@nki.jit
def mx4_matmul_kernel(x, codes, scales_t, engine: str = "vector", grp: int = 4):
    """``y = x @ W`` for one MXFP4 weight ``W [K, F]``, the way the decode kernel's up projection runs.

    x: bf16 ``[T, K]``; codes: uint8 ``[K, F / 2]`` (``mx4.pack_codes``, one shard per program);
    scales_t: uint8 ``[K / 32, F]``. Program s takes columns ``[s F/2, (s + 1) F/2)``.
    Returns ``[K + T, F]`` fp32: rows ``0..K-1`` the converted weights (natural row order),
    rows ``K..K+T-1`` the product.
    """
    T, K = x.shape
    F = scales_t.shape[1]
    s = nl.program_id(axis=0)
    Fh = F // nl.num_programs(axes=0)
    Gs, R, J, NS = mx4.tiling(K)
    NQ = Fh // CT_N
    assert NQ * CT <= 128 and J % grp == 0
    eng = {"vector": nisa.engine.vector, "gpsimd": nisa.engine.gpsimd}[engine]
    bf = nl.bfloat16
    out = nl.ndarray((K + T, F), dtype=nl.float32, buffer=nl.shared_hbm)

    # tokens in tile order: x_perm[t, (b J + j) 128 + r Gs + q] = x[t, 32 (Gs b + q) + J r + j]
    x_sb = nl.ndarray((T, K), dtype=bf, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_sb, src=x)
    x_perm = nl.ndarray((T, K), dtype=bf, buffer=nl.sbuf)
    for b in range(NS):
        for r in range(R):
            nisa.tensor_copy(dst=x_perm.ap(pattern=[[K, T], [128, J], [1, Gs]], offset=b * J * 128 + r * Gs),
                             src=x_sb.ap(pattern=[[K, T], [1, J], [32, Gs]], offset=32 * Gs * b + J * r))
    ident = nl.shared_identity_matrix(T, dtype=bf)
    xT = nl.ndarray((128, NS * J, T), dtype=bf, buffer=nl.sbuf)
    _transpose_tiles(xT, x_perm, ident, NS * J, T)

    ps = nl.ndarray((128, CT_N), dtype=nl.float32, buffer=nl.psum)
    sc_u8 = nl.ndarray((128, Fh), dtype=nl.uint8, buffer=nl.sbuf)
    sc = nl.ndarray((128, Fh), dtype=bf, buffer=nl.sbuf)
    wf = nl.ndarray((128, Fh), dtype=nl.float32, buffer=nl.sbuf)
    for b in range(NS):
        for r in range(R):
            nisa.dma_copy(dst=sc_u8[r * Gs:(r + 1) * Gs, 0:Fh],
                          src=scales_t.ap(pattern=[[F, Gs], [1, Fh]], offset=Gs * b * F + s * Fh))
        cv.build_scale(sc, sc_u8, 128, Fh)
        for g in range(J // grp):
            cb = nl.ndarray((128, grp, Fh // 2), dtype=nl.uint8, buffer=nl.sbuf)
            for r in range(R):
                nisa.dma_copy(
                    dst=cb[r * Gs:(r + 1) * Gs, 0:grp, 0:Fh // 2],
                    src=codes.ap(pattern=[[32 * F // 2, Gs], [F // 2, grp], [1, Fh // 2]],
                                 offset=(32 * Gs * b + J * r + g * grp) * (F // 2) + s * (Fh // 2)))
            f8 = nl.ndarray((128, grp, Fh), dtype=nl.float8_e4m3, buffer=nl.sbuf)
            cv.decode(f8, cb, Fh, rows=grp)
            wb = nl.ndarray((128, grp, Fh), dtype=bf, buffer=nl.sbuf)
            cv.apply_scale(wb, f8, sc, Fh, rows=grp, engine=eng)
            for jj in range(grp):
                j = g * grp + jj
                nisa.tensor_copy(dst=wf, src=wb[0:128, jj, 0:Fh])
                for r in range(R):
                    nisa.dma_copy(dst=out.ap(pattern=[[32 * F, Gs], [1, Fh]],
                                             offset=(32 * Gs * b + J * r + j) * F + s * Fh),
                                  src=wf[r * Gs:(r + 1) * Gs, 0:Fh])
                for q in range(NQ):
                    nisa.nc_matmul(dst=ps[q * CT:q * CT + T, 0:CT_N], stationary=xT[0:128, b * J + j, 0:T],
                                   moving=wb[0:128, jj, q * CT_N:(q + 1) * CT_N],
                                   tile_position=(0, q * CT), tile_size=(128, CT))
    y = nl.ndarray((T, Fh), dtype=nl.float32, buffer=nl.sbuf)
    for q in range(NQ):
        nisa.tensor_copy(dst=y[0:T, q * CT_N:(q + 1) * CT_N], src=ps[q * CT:q * CT + T, 0:CT_N])
    nisa.dma_copy(dst=out.ap(pattern=[[F, T], [1, Fh]], offset=K * F + s * Fh), src=y)
    return out


def run_mx4(T, K, F, engine="vector", seed=0):
    codes, scales = random_mxfp4(F, K, seed=seed)
    packed = mx4.pack_codes(codes.transpose(0, 1).contiguous(), n_shards=2)
    g = torch.Generator().manual_seed(seed + 1)
    x = (torch.randn(T, K, generator=g) * 0.05).bfloat16()
    import ml_dtypes

    xs = x.float().numpy().astype(ml_dtypes.bfloat16)
    sc = mx4.scales_t(mx4.safe_scales(scales, codes)).numpy()
    res = np.asarray(nki.simulate(mx4_matmul_kernel)(xs, packed.numpy(), sc, engine=engine))
    w_ref = mx4.dequant_kn(codes, scales)
    return res[:K], res[K:], w_ref, x.float() @ w_ref


@pytest.mark.parametrize("T,K,F", [(4, 4096, 2048), (8, 2048, 2048), (1, 8192, 4096)])
def test_kernel_weights_exact_and_matmul(T, K, F):
    w, y, w_ref, y_ref = run_mx4(T, K, F)
    assert np.array_equal(w, w_ref.numpy()), f"{int((w != w_ref.numpy()).sum())} weights differ"
    err = float(np.abs(y - y_ref.numpy()).max() / np.abs(y_ref.numpy()).max())
    assert err < 1e-5, err


def test_kernel_scale_on_gpsimd():
    w, y, w_ref, y_ref = run_mx4(2, 4096, 2048, engine="gpsimd", seed=3)
    assert np.array_equal(w, w_ref.numpy())
    assert float(np.abs(y - y_ref.numpy()).max() / np.abs(y_ref.numpy()).max()) < 1e-5


# ---------------------------------------------------------------------------- decode kernel

import ml_dtypes  # noqa: E402

from ergo_neuron.kernels.moe_tkg import ergo_moe_tkg_ctl_kernel  # noqa: E402
from ergo_neuron.kernels.moe_tkg_mx import (  # noqa: E402
    SBUF_BUDGET,
    ergo_moe_tkg_mx_kernel,
    pack_experts,
    sbuf_bytes,
)


def mx_experts(E, H, I, seed=0, outliers=True):
    """Checkpoint-oriented experts: up codes ``[E, I, H]`` + scales ``[E, I, H / 32]``, down
    codes ``[E, H, I]`` + scales ``[E, H, I / 32]`` (with blocks far below their row's others
    when ``outliers``)."""
    up = [random_mxfp4(I, H, seed=seed + 2 * e, outliers=False) for e in range(E)]
    dn = [random_mxfp4(H, I, seed=seed + 2 * e + 1, outliers=outliers, extremes=False) for e in range(E)]
    cu, su = (torch.stack(t) for t in zip(*up))
    cd, sd = (torch.stack(t) for t in zip(*dn))
    su = su.clamp(118, 121)  # keeps the up sums exact (``tokens``); down keeps its far blocks
    return cu, su, cd, sd


def to_blocks(codes):
    """Codes ``[..., n, k]`` -> checkpoint ``blocks`` ``[..., n, k / 2]`` (even input in the low nibble)."""
    return (codes[..., 0::2] | (codes[..., 1::2] << 4)).to(torch.uint8)


def bf16(t):
    return t.float().numpy().astype(ml_dtypes.bfloat16)


def tkg_ids(E, busy):
    order = list(busy) + [e for e in range(E) if e not in busy]
    return np.array(order, dtype=np.int32).reshape(1, E, 1), np.array([[len(busy)]], dtype=np.int32)


def run_tkg_mx(x, busy, cu, su, cd, sd, **kw):
    ids, cnt = tkg_ids(cu.shape[0], busy)
    args = [a.numpy() for a in pack_experts(cu, su, cd, sd)]
    return np.asarray(nki.simulate(ergo_moe_tkg_mx_kernel)(bf16(x), ids, cnt, *args, **kw))


def tkg_reference(x, e, cu, su, cd, sd):
    """``[2, T, H]`` float64: per core s, ``relu(x Wu_s)^2`` (fp32 square, rounded to BF16, as the
    kernel) ``@ Wd_s``. With ``tokens`` and ``mx_experts`` the up sums are exact in fp32, so the
    kernel's h must equal this h bit for bit, whatever the order of its sums."""
    wu = mx4.dequant_kn(cu[e], su[e]).double()  # [H, I]
    wd = mx4.dequant_kn(cd[e], sd[e]).double()  # [I, H]
    Ih = wu.shape[1] // 2
    out = []
    for s in range(2):
        c = slice(s * Ih, (s + 1) * Ih)
        h = torch.relu((x.double() @ wu[:, c]).float()).square().bfloat16().double()
        out.append(h @ wd[c])
    return torch.stack(out).numpy()


def tokens(T, H, seed=9):
    """Values in {0, +-1, +-2} * 2**-4: every product with an up weight (scale exponent 118..121)
    is a multiple of 2**-14 and a sum of 8192 stays below 2**7, so fp32 sums are exact."""
    g = torch.Generator().manual_seed(seed)
    return (torch.randint(-2, 3, (T, H), generator=g).float() / 16).bfloat16()


TKG = [  # T, H, I, E, busy experts
    (1, 2048, 2048, 2, [1]),
    (4, 2048, 2048, 4, [3, 1]),
    (32, 2048, 2048, 2, [0, 1]),
    (8, 8192, 4096, 2, [1]),  # Ergo's sizes
]


@pytest.mark.parametrize("T,H,I,E,busy", TKG)
def test_tkg_mx_matches_reference(T, H, I, E, busy):
    cu, su, cd, sd = mx_experts(E, H, I)
    x = tokens(T, H)
    out = run_tkg_mx(x, busy, cu, su, cd, sd)
    assert out.shape == (2, E, T, H)
    for e in busy:  # idle experts are not written
        ref = tkg_reference(x, e, cu, su, cd, sd)
        err = float(np.abs(out[:, e] - ref).max() / np.abs(ref).max())
        assert err < 1e-5, (e, err)


def test_tkg_mx_keeps_blocks_fp8_rows_would_zero():
    """One-hot tokens and one weight per token in Wu make h one-hot, so ``y[t] = h_t Wd[i_t, :]``
    exactly; in Wd those rows sit in blocks 25 binades below the rest of their output row."""
    T, H, I, E = 4, 2048, 2048, 2
    Ih = I // 2
    cu, su, cd, sd = mx_experts(E, H, I, outliers=False)
    cu.zero_()
    ks, i_s = [5, 700, 1300, 2047], [3, 200, 517, 1023]
    x = torch.zeros(T, H)
    for t in range(T):
        x[t, ks[t]] = 1.0
        for s in range(2):
            i = s * Ih + i_s[t]
            cu[1, i, ks[t]] = 3  # +1.5
            su[1, i, :] = 120
            su[1, i, ks[t] // 32] = 100 + t  # Wu = 1.5 * 2**(t - 27), 20 binades below its row
            sd[1, :, i // 32] -= 25
    assert mxfp4_to_fp8_rows(to_blocks(cu[1]), su[1], fmt="e4m3")[2] == 8  # FP8 e4m3 rows would zero the Wu weights
    assert mxfp4_to_fp8_rows(to_blocks(cd[1]), sd[1], fmt="e4m3")[2] == 8 * H  # ... and these 8 blocks per Wd row
    out = run_tkg_mx(x.bfloat16(), [1], cu, su, cd, sd)
    wd = mx4.dequant_kn(cd[1], sd[1]).double()  # [I, H]
    for t in range(T):
        hv = (1.5 * 2.0 ** (t - 27)) ** 2
        for s in range(2):
            want = (hv * wd[s * Ih + i_s[t]]).float().numpy()
            assert np.abs(want).max() > 0
            assert np.array_equal(out[s, 1, t], want), (t, s)


def test_tkg_mx_matches_fp8_kernel_when_no_block_is_zeroed():
    """Where per-row FP8 is exact, the MXFP4 kernel gives what the FP8 kernel gives (up to the
    order of the fp32 sums): same expert math, core split and output layout."""
    T, H, I, E, busy = 4, 2048, 2048, 2, [0, 1]
    cu, su, cd, sd = mx_experts(E, H, I, outliers=False)
    wu8, us, nu = mxfp4_to_fp8_rows(to_blocks(cu), su, fmt="e4m3")  # [E, I, H], [E, I]
    wd8, ds, nd = mxfp4_to_fp8_rows(to_blocks(cd), sd, fmt="e4m3")  # [E, H, I], [E, H]
    assert nu == nd == 0
    x = tokens(T, H)
    ids, cnt = tkg_ids(E, busy)
    b8 = lambda w: w.transpose(1, 2).contiguous().view(torch.uint8).numpy()
    fp8 = np.asarray(nki.simulate(ergo_moe_tkg_ctl_kernel)(bf16(x), ids, cnt, b8(wu8), us.numpy(), b8(wd8)))
    out = run_tkg_mx(x, busy, cu, su, cd, sd)
    for e in busy:
        ref = fp8[:, e] * ds[e].numpy()[None, None, :]  # the caller's down scale
        err = float(np.abs(out[:, e] - ref).max() / np.abs(ref).max())
        assert err < 1e-5, (e, err)


@pytest.mark.parametrize("kw", [{"scale_engine": "gpsimd"}, {"scale_engine": "split", "vector_frac": 0.3},
                                {"dge": "hw2", "nbuf": 2, "nconv": 1}])
def test_tkg_mx_options_give_the_same_output(kw):
    T, H, I, E, busy = 4, 2048, 2048, 2, [1]
    cu, su, cd, sd = mx_experts(E, H, I)
    x = tokens(T, H)
    ref = run_tkg_mx(x, busy, cu, su, cd, sd)
    out = run_tkg_mx(x, busy, cu, su, cd, sd, **kw)
    assert np.array_equal(out[:, 1], ref[:, 1])


def test_tkg_mx_no_busy_expert_runs():
    cu, su, cd, sd = mx_experts(2, 2048, 2048)
    assert run_tkg_mx(tokens(2, 2048), [], cu, su, cd, sd).shape == (2, 2, 2, 2048)


def test_tkg_mx_sbuf_budget():
    assert sbuf_bytes(32, 8192, 2048, 4, nbuf=4, nconv=2) <= SBUF_BUDGET  # Ergo, T = 32, defaults
    assert sbuf_bytes(32, 8192, 2048, 4, nbuf=4, nconv=3) > SBUF_BUDGET
