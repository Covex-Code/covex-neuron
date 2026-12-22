# SPDX-License-Identifier: Apache-2.0
"""Optimized Ergo MoE decode (TKG) kernels with native MXFP4 experts.

Implements **Post-Matmul Block Scaling with 1D Column PE Tiling** (``ergo_moe_tkg_mx_pm_kernel``
and ``ergo_moe_tkg_mx_pm_fused_kernel``) while keeping the exact same HBM MXFP4 weight/scale
layout (``up_codes``, ``up_sc``, ``dn_codes``, ``dn_sc``), zero zeroed blocks, BF16 activations
(W4A16), and exact FP32 accumulation (SemiAnalysis SA-2 / SA-3 / SA-4 compliant):

- **1D block-diagonal matmul** (``tile_size=(128, 32)``, ``tile_position=(0, q * 32)``):
  Instead of dequantizing every weight to BF16 in SBUF (``apply_scale`` on all 33.5M
  weights/core/expert, which saturates VectorE at 95% for ~218 us), activations are packed
  into a block-diagonal ``x_slot [128, NB, 32]`` where each 32-row MXFP4 block occupies
  disjoint columns ``(m*4 + r)*T .. (m*4 + r + 1)*T``. A single full-height 1D ``nc_matmul``
  contracts BF16 ``x_slot`` directly against decoded ``float8_e4m3`` FP4 codes
  (``code * 2**-6``), keeping the exact same matmul count (``4,352`` across 4 busy experts)
  and TensorE footprint (~120 us/exp) as ``moe_tkg_mx.py`` while cutting VectorE
  ``apply_scale`` work by 8x-32x (``T_m = 1..4``).
- **Preloaded scales**: all ``up_sc`` (4 DMAs, 4 KiB/part) and ``dn_sc`` (8 DMAs, 4 KiB/part)
  are loaded once per expert into SBUF and converted once to BF16 ``2**(s - 121)`` (with
  optional ScalarE ``tensor_scalar`` offload), avoiding per-group indirect DMA / GPSIMD
  overhead.
- **No BF16 weight tiles (``wb``), no 3D strided weight DMAs, no ``transpose_perm``**:
  contiguous 2D natural-row DMAs directly from ``up_codes`` / ``dn_codes``.
- **Fused variant** (``ergo_moe_tkg_mx_pm_fused_kernel`` + ``build_decode_chunks_torch``):
  packs only routed tokens per expert into ``T_m in {1, 2, 4, 8}`` micro-chunks and fuses
  cross-core ``sendrecv``, per-expert FP32 RMSNorm, routing weight, and FP32 output
  accumulation directly into ``output [T, H]``.
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

from .. import mx4
from . import mx4_convert as cv
from .moe_tkg import CT, CT_N, P, _transpose_tiles

BLK = mx4.MX_BLOCK  # 32 rows per MXFP4 block
N_ROW_TILES = P // BLK  # 4 MXFP4 blocks per 128-row K-tile
QB = P // CT  # 4 column-tiles of 32 partitions per PSUM bank
SBUF_BUDGET = 184 * 1024


def _broadcast_row0(src, dst):
    """Broadcast partition 0 of 2D SBUF ``src`` to every partition of ``dst``."""
    npar, width = dst.shape
    mask = [0] * 32
    for q in range((npar + 31) // 32):
        cur = min(32, npar - q * 32)
        nisa.nc_stream_shuffle(
            src=src[0:1, 0:width],
            dst=dst[q * 32 : q * 32 + cur, 0:width],
            shuffle_mask=mask,
        )


def _build_scale(dst, src, nparts: int, n: int, scalar_scale: bool = False):
    """Convert uint8 E8M0 ``src [nparts, n]`` to BF16 ``2**(s - 121)`` in ``dst``.

    When ``scalar_scale=True``, runs ``(s * 128.0) + 768.0`` (bit-identical to
    ``(s + 6.0) * 128.0``) on the Scalar Engine to offload VectorE.
    """
    if scalar_scale:
        d16 = dst.ap(pattern=[[cv._per_part(dst), nparts], [1, n]], offset=0, dtype=nl.uint16)
        nisa.tensor_scalar(
            dst=d16,
            data=src[0:nparts, 0:n],
            op0=nl.multiply,
            operand0=128.0,
            op1=nl.add,
            operand1=768.0,
            engine=nisa.engine.scalar,
        )
    else:
        cv.build_scale(dst, src, nparts, n)


def _reduce_quadrants_fp32(acc, tmp, n_rows: int, T: int):
    """Exact FP32 tree reduction of ``n_rows`` rows (multiple of ``T``, ``<= 32``) inside
    every 32-partition quadrant down to rows ``0..T-1`` of each quadrant."""
    step = n_rows // 2
    while step >= T:
        mask = [i + step if i < step else 0 for i in range(32)]
        nisa.nc_stream_shuffle(src=acc, dst=tmp, shuffle_mask=mask)
        nisa.tensor_tensor(dst=acc, data1=acc, data2=tmp, op=nl.add)
        step //= 2


def _build_x_slot(x_slot, xT, n_tiles: int, T: int, tiles_per_grp: int):
    """Pack ``xT [P, n_tiles, T]`` into block-diagonal ``x_slot [P, n_tiles, CT]``.

    Tile ``g`` (with ``m = g % tiles_per_grp``) places each 32-row MXFP4 block ``r``
    (``r*32:(r+1)*32``) at columns ``(m*4 + r)*T .. (m*4 + r + 1)*T``, with 0 elsewhere.
    Uses strided rank-3 ``tensor_copy`` (4 calls at ``T=1`` or ``T=8``, 8 at ``T=4``,
    16 at ``T=2`` — down from 256 per-tile copies).
    """
    nisa.memset(x_slot, value=0.0)
    n_grp = n_tiles // tiles_per_grp
    if T == 1:
        for r in range(N_ROW_TILES):
            nisa.tensor_copy(
                dst=x_slot[r * BLK : (r + 1) * BLK, 0:n_tiles, 0:CT].ap(
                    pattern=[[n_tiles * CT, BLK], [tiles_per_grp * CT, n_grp], [CT + N_ROW_TILES, tiles_per_grp]],
                    offset=r,
                ),
                src=xT[r * BLK : (r + 1) * BLK, 0:n_tiles, 0:1].ap(
                    pattern=[[n_tiles, BLK], [tiles_per_grp, n_grp], [1, tiles_per_grp]],
                    offset=0,
                ),
            )
    else:
        for r in range(N_ROW_TILES):
            for m in range(tiles_per_grp):
                nisa.tensor_copy(
                    dst=x_slot[r * BLK : (r + 1) * BLK, 0:n_tiles, 0:CT].ap(
                        pattern=[[n_tiles * CT, BLK], [tiles_per_grp * CT, n_grp], [1, T]],
                        offset=m * (CT + N_ROW_TILES * T) + r * T,
                    ),
                    src=xT[r * BLK : (r + 1) * BLK, 0:n_tiles, 0:T].ap(
                        pattern=[[n_tiles * T, BLK], [tiles_per_grp * T, n_grp], [1, T]],
                        offset=m * T,
                    ),
                )


def _preload_up_scales(
    sc_u8_all,
    sc_bf_all,
    up_sc,
    cur,
    s,
    N_BLK_U: int,
    Ih: int,
    NQ: int,
    blk_sg_u: int,
    n_sg_u: int,
    mode,
    scalar_scale: bool = False,
):
    """Load all ``up_sc`` for expert ``cur`` on core ``s`` in ``NQ`` contiguous DMAs
    and convert once to BF16 ``2**(s - 121)``."""
    SC_W = sc_u8_all.shape[1]
    P_UP = NQ * CT
    for q in range(NQ):
        nisa.dma_copy(
            dst=sc_u8_all[q * CT : q * CT + blk_sg_u, 0:SC_W].ap(
                pattern=[[SC_W, blk_sg_u], [CT_N, n_sg_u], [1, CT_N]],
                offset=0,
            ),
            src=up_sc.ap(
                pattern=[[Ih, blk_sg_u], [blk_sg_u * Ih, n_sg_u], [1, CT_N]],
                offset=s * N_BLK_U * Ih + q * CT_N,
                scalar_offset=cur,
                indirect_dim=0,
            ),
            dge_mode=mode,
        )
    _build_scale(sc_bf_all, sc_u8_all, P_UP, n_sg_u * CT_N, scalar_scale=scalar_scale)


def _preload_dn_scales(
    sc_u8_all,
    sc_bf_all,
    dn_sc,
    cur,
    s,
    N_BLK_D: int,
    H: int,
    N_BG: int,
    blk_sg_d: int,
    n_sg_d: int,
    mode,
    scalar_scale: bool = False,
):
    """Load all ``dn_sc`` for expert ``cur`` on core ``s`` in ``n_sg_d * QB`` contiguous
    DMAs and convert once to BF16 ``2**(s - 121)``."""
    SC_W = sc_u8_all.shape[1]
    for sg in range(n_sg_d):
        for q in range(QB):
            nisa.dma_copy(
                dst=sc_u8_all[q * CT : q * CT + blk_sg_d, 0:SC_W].ap(
                    pattern=[[SC_W, blk_sg_d], [CT_N, N_BG], [1, CT_N]],
                    offset=sg * N_BG * CT_N,
                ),
                src=dn_sc.ap(
                    pattern=[[H, blk_sg_d], [QB * CT_N, N_BG], [1, CT_N]],
                    offset=(s * N_BLK_D + sg * blk_sg_d) * H + q * CT_N,
                    scalar_offset=cur,
                    indirect_dim=0,
                ),
                dge_mode=mode,
            )
    _build_scale(sc_bf_all, sc_u8_all, P, n_sg_d * N_BG * CT_N, scalar_scale=scalar_scale)


def _expand_scale_slice(sc_bf_all, sc_exp, n_p: int, col_s: int, sub: int, n_blk_grp: int, T: int):
    """Return a ``[n_p, CT_N]`` BF16 scale view matching the PSUM rows of group ``grp``.

    For ``T == 1`` with full 32-block groups, returns a direct zero-copy slice of
    ``sc_bf_all``; for ``T > 1``, expands each block scale ``T`` times via
    ``nc_stream_shuffle`` into ``sc_exp``.
    """
    if T == 1 and sub == 0:
        return sc_bf_all[0:n_p, col_s : col_s + CT_N]
    mask = [sub * n_blk_grp + (i // T) if i < n_blk_grp * T else 0 for i in range(CT)]
    nisa.nc_stream_shuffle(
        src=sc_bf_all[0:n_p, col_s : col_s + CT_N],
        dst=sc_exp[0:n_p, 0:CT_N],
        shuffle_mask=mask,
    )
    return sc_exp[0:n_p, 0:CT_N]


def pm_sbuf_bytes(
    T: int,
    H: int,
    Ih: int,
    E: int,
    nbuf: int = 4,
    nconv: int = 2,
    up_g: int = 4,
    fused: bool = False,
) -> int:
    """Conservative SBUF bytes/partition allocated by ``ergo_moe_tkg_mx_pm*_kernel``."""
    NB_U, NB_D = H // P, Ih // P
    HQ = H // CT_N
    N_BG = HQ // QB
    N_BLK_U, N_BLK_D = H // BLK, Ih // BLK
    n_sg_u = max(1, N_BLK_U // min(CT, N_BLK_U))
    n_sg_d = max(1, N_BLK_D // min(CT, N_BLK_D))
    sc_w = max(n_sg_u * CT_N, n_sg_d * N_BG * CT_N)
    W = max(up_g * Ih, H)
    out_bytes = (5 * (H // 2) * 4 + 64) if fused else (4 * H + 4 * E)
    return (
        2 * H                              # x_sb / x_chunk
        + 2 * NB_U * T + 2 * NB_U * CT     # xT, x_slot
        + nbuf * (W // 2) + nconv * W      # cb (uint8) + f8 (fp8); NO wb (bf16)!
        + 3 * sc_w + 2 * CT_N              # sc_u8_all, sc_bf_all, sc_exp
        + 4 * CT_N * 2                     # acc_up, tmp_up
        + 4 * (N_BG + 1) * CT_N            # acc_dn, tmp_dn
        + 6 * Ih + 2 * NB_D * T + 2 * NB_D * CT  # hpre, h, hT, h_slot
        + out_bytes + 256                  # y/epilogue, ids/idx, cnt, cur, ident
    )


@nki.jit
def ergo_moe_tkg_mx_pm_kernel(
    x,
    ids,
    count,
    up_codes,
    up_sc,
    dn_codes,
    dn_sc,
    dge: str = "auto",
    nbuf: int = 4,
    nconv: int = 2,
    up_g: int = 4,
    scalar_scale: bool = True,
    tile_mode: str = "1d",
):
    """Post-Matmul Block Scaling MXFP4 decode kernel (drop-in for ``ergo_moe_tkg_mx_kernel``).

    Supports ``T in {1, 2, 4, 8}`` directly (exact same inputs and ``[2, E, T, H]`` fp32
    output as ``ergo_moe_tkg_mx_kernel``). Uses 1D column PE tiling ``tile_size=(128, 32)``
    on block-diagonal ``x_slot`` against decoded ``float8_e4m3`` codes, then multiplies the
    packed FP32 partial dot products by preloaded BF16 scales ``2**(s - 121)`` on VectorE.
    """
    T, H = x.shape
    E, n_sh, _, Iq = up_codes.shape
    Ih = 2 * Iq
    Hh = H // 2
    s = nl.program_id(axis=0)
    NQ = Ih // CT_N
    HQ = H // CT_N
    NB_U = H // P
    NB_D = Ih // P
    N_BG = HQ // QB
    P_UP = NQ * CT
    N_BLK_U = H // BLK
    N_BLK_D = Ih // BLK
    assert T in (1, 2, 4, 8) and n_sh == 2 and nl.num_programs(axes=0) == 2
    assert NQ <= QB and HQ % QB == 0 and NB_U % up_g == 0
    assert tile_mode in ("1d", "2d")
    assert pm_sbuf_bytes(T, H, Ih, E, nbuf, nconv, up_g, fused=False) <= SBUF_BUDGET

    mu = min(CT // (N_ROW_TILES * T), NB_U)
    md = min(CT // (N_ROW_TILES * T), NB_D)
    assert mu >= 1 and md >= 1 and NB_U % mu == 0 and NB_D % md == 0
    n_blk_grp_u = mu * N_ROW_TILES
    n_blk_grp_d = md * N_ROW_TILES
    up_rows = n_blk_grp_u * T
    dn_rows = n_blk_grp_d * T

    blk_sg_u = min(CT, N_BLK_U)
    n_sg_u = N_BLK_U // blk_sg_u
    grps_per_sg_u = blk_sg_u // n_blk_grp_u
    blk_sg_d = min(CT, N_BLK_D)
    n_sg_d = N_BLK_D // blk_sg_d
    grps_per_sg_d = blk_sg_d // n_blk_grp_d
    assert N_BLK_U % blk_sg_u == 0 and blk_sg_u % n_blk_grp_u == 0
    assert N_BLK_D % blk_sg_d == 0 and blk_sg_d % n_blk_grp_d == 0
    SC_W = max(n_sg_u * CT_N, n_sg_d * N_BG * CT_N)

    bf = nl.bfloat16
    W = max(up_g * Ih, H)
    out = nl.ndarray((n_sh, E, T, H), dtype=nl.float32, buffer=nl.shared_hbm)
    mode = {"auto": nisa.dge_mode.unknown, "hw": nisa.dge_mode.hwdge, "hw2": nisa.dge_mode.hwdge}[dge]
    engines = [nisa.engine.sync, nisa.engine.scalar] if dge == "hw2" else [nisa.engine.unknown] * 2

    x_sb = nl.ndarray((T, H), dtype=bf, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_sb, src=x)
    ident = nl.shared_identity_matrix(T, dtype=bf)
    xT = nl.ndarray((P, NB_U, T), dtype=bf, buffer=nl.sbuf)
    _transpose_tiles(xT, x_sb, ident, NB_U, T)
    x_slot = nl.ndarray((P, NB_U, CT), dtype=bf, buffer=nl.sbuf)
    _build_x_slot(x_slot, xT, NB_U, T, mu)

    ids_sb = nl.ndarray((1, E, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ids_sb, src=ids)
    cnt_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cnt_sb, src=count)
    cnt = nisa.register_alloc()
    nisa.register_load(cnt, cnt_sb[0:1, 0:1])
    cur = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)

    cb = [nl.ndarray((P, W // 2), dtype=nl.uint8, buffer=nl.sbuf) for _ in range(nbuf)]
    f8 = [nl.ndarray((P, W), dtype=nl.float8_e4m3, buffer=nl.sbuf) for _ in range(nconv)]

    sc_u8_all = nl.ndarray((P, SC_W), dtype=nl.uint8, buffer=nl.sbuf)
    nisa.memset(sc_u8_all, value=127)
    sc_bf_all = nl.ndarray((P, SC_W), dtype=bf, buffer=nl.sbuf)
    sc_exp = nl.ndarray((P, CT_N), dtype=bf, buffer=nl.sbuf)

    acc_up = nl.ndarray((P_UP, CT_N), dtype=nl.float32, buffer=nl.sbuf)
    tmp_up = nl.ndarray((P_UP, CT_N), dtype=nl.float32, buffer=nl.sbuf)
    acc_dn = [nl.ndarray((P, CT_N), dtype=nl.float32, buffer=nl.sbuf) for _ in range(N_BG)]
    tmp_dn = nl.ndarray((P, CT_N), dtype=nl.float32, buffer=nl.sbuf)

    hpre = nl.ndarray((T, Ih), dtype=nl.float32, buffer=nl.sbuf)
    h = nl.ndarray((T, Ih), dtype=bf, buffer=nl.sbuf)
    hT = nl.ndarray((P, NB_D, T), dtype=bf, buffer=nl.sbuf)
    h_slot = nl.ndarray((P, NB_D, CT), dtype=bf, buffer=nl.sbuf)
    y = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.sbuf)

    def body(i):
        nisa.tensor_copy(dst=cur, src=ids_sb.select(1, i))
        dma_n = 0
        conv_k = 0

        # ---- Up projection: preload all up_sc once, then 1D block-diagonal matmuls
        _preload_up_scales(
            sc_u8_all, sc_bf_all, up_sc, cur, s, N_BLK_U, Ih, NQ, blk_sg_u, n_sg_u, mode, scalar_scale=scalar_scale
        )
        n_grp_u = NB_U // mu
        for grp in range(n_grp_u):
            ps_u = nl.ndarray((P_UP, CT_N), dtype=nl.float32, buffer=nl.psum)
            for m in range(mu):
                g = grp * mu + m
                jj = g % up_g
                if jj == 0:
                    c = cb[dma_n % nbuf]
                    conv_k = dma_n % nconv
                    dma_n += 1
                    nisa.dma_copy(
                        dst=c.ap(pattern=[[W // 2, P], [Iq, up_g], [1, Iq]], offset=0),
                        src=up_codes.ap(
                            pattern=[[Iq, P], [P * Iq, up_g], [1, Iq]],
                            offset=(s * H + g * P) * Iq,
                            scalar_offset=cur,
                            indirect_dim=0,
                        ),
                        dge_mode=mode,
                        engine=engines[dma_n % 2],
                    )
                    cv.decode(f8[conv_k], c, Ih, rows=up_g)
                if tile_mode == "1d":
                    for q in range(NQ):
                        c0 = jj * Ih + q * CT_N
                        nisa.nc_matmul(
                            dst=ps_u[q * CT : (q + 1) * CT, 0:CT_N],
                            stationary=x_slot[0:P, g, 0:CT],
                            moving=f8[conv_k][0:P, c0 : c0 + CT_N],
                            tile_position=(0, q * CT),
                            tile_size=(P, CT),
                        )
                else:
                    for r in range(N_ROW_TILES):
                        for q in range(NQ):
                            c0 = jj * Ih + q * CT_N
                            nisa.nc_matmul(
                                dst=ps_u[q * CT : (q + 1) * CT, 0:CT_N],
                                stationary=x_slot[r * BLK : (r + 1) * BLK, g, 0:CT],
                                moving=f8[conv_k][r * BLK : (r + 1) * BLK, c0 : c0 + CT_N],
                                tile_position=(r * BLK, q * CT),
                                tile_size=(BLK, CT),
                            )

            sg = grp // grps_per_sg_u
            sub = grp % grps_per_sg_u
            sc_use = _expand_scale_slice(sc_bf_all, sc_exp, P_UP, sg * CT_N, sub, n_blk_grp_u, T)
            nisa.tensor_tensor(dst=tmp_up, data1=ps_u, data2=sc_use, op=nl.multiply)
            if grp == 0:
                nisa.tensor_copy(dst=acc_up, src=tmp_up)
            else:
                nisa.tensor_tensor(dst=acc_up, data1=acc_up, data2=tmp_up, op=nl.add)

        _reduce_quadrants_fp32(acc_up, tmp_up, up_rows, T)
        for q in range(NQ):
            nisa.tensor_copy(
                dst=hpre[0:T, q * CT_N : (q + 1) * CT_N],
                src=acc_up[q * CT : q * CT + T, 0:CT_N],
            )
        nisa.activation(dst=hpre, op=nl.relu, data=hpre)
        nisa.activation(dst=h, op=nl.square, data=hpre)
        _transpose_tiles(hT, h, ident, NB_D, T)
        _build_x_slot(h_slot, hT, NB_D, T, md)

        # ---- Down projection: preload all dn_sc once, then q-outer 1D matmuls (4x stationary reuse)
        _preload_dn_scales(
            sc_u8_all, sc_bf_all, dn_sc, cur, s, N_BLK_D, H, N_BG, blk_sg_d, n_sg_d, mode, scalar_scale=scalar_scale
        )
        n_grp_d = NB_D // md
        for grp in range(n_grp_d):
            ps_d0 = [nl.ndarray((P, CT_N), dtype=nl.float32, buffer=nl.psum) for _ in range(N_BG)]
            for m in range(md):
                g = grp * md + m
                c = cb[dma_n % nbuf]
                k = dma_n % nconv
                dma_n += 1
                nisa.dma_copy(
                    dst=c[0:P, 0:Hh],
                    src=dn_codes.ap(
                        pattern=[[Hh, P], [1, Hh]],
                        offset=(s * Ih + g * P) * Hh,
                        scalar_offset=cur,
                        indirect_dim=0,
                    ),
                    dge_mode=mode,
                    engine=engines[dma_n % 2],
                )
                cv.decode(f8[k], c, H, rows=1)
                if tile_mode == "1d":
                    for q in range(QB):
                        for bg in range(N_BG):
                            kk = bg * QB + q
                            nisa.nc_matmul(
                                dst=ps_d0[bg][q * CT : (q + 1) * CT, 0:CT_N],
                                stationary=h_slot[0:P, g, 0:CT],
                                moving=f8[k][0:P, kk * CT_N : (kk + 1) * CT_N],
                                tile_position=(0, q * CT),
                                tile_size=(P, CT),
                            )
                else:
                    for r in range(N_ROW_TILES):
                        for q in range(QB):
                            for bg in range(N_BG):
                                kk = bg * QB + q
                                nisa.nc_matmul(
                                    dst=ps_d0[bg][q * CT : (q + 1) * CT, 0:CT_N],
                                    stationary=h_slot[r * BLK : (r + 1) * BLK, g, 0:CT],
                                    moving=f8[k][r * BLK : (r + 1) * BLK, kk * CT_N : (kk + 1) * CT_N],
                                    tile_position=(r * BLK, q * CT),
                                    tile_size=(BLK, CT),
                                )

            sg = grp // grps_per_sg_d
            sub = grp % grps_per_sg_d
            for bg in range(N_BG):
                col_s = (sg * N_BG + bg) * CT_N
                sc_use = _expand_scale_slice(sc_bf_all, sc_exp, P, col_s, sub, n_blk_grp_d, T)
                nisa.tensor_tensor(dst=tmp_dn, data1=ps_d0[bg], data2=sc_use, op=nl.multiply)
                if grp == 0:
                    nisa.tensor_copy(dst=acc_dn[bg], src=tmp_dn)
                else:
                    nisa.tensor_tensor(dst=acc_dn[bg], data1=acc_dn[bg], data2=tmp_dn, op=nl.add)

        for bg in range(N_BG):
            _reduce_quadrants_fp32(acc_dn[bg], tmp_dn, dn_rows, T)
            for q in range(QB):
                kk = bg * QB + q
                nisa.tensor_copy(
                    dst=y[0:T, kk * CT_N : (kk + 1) * CT_N],
                    src=acc_dn[bg][q * CT : q * CT + T, 0:CT_N],
                )

        nisa.dma_copy(
            dst=out.ap(pattern=[[H, T], [1, H]], offset=s * E * T * H, scalar_offset=cur, indirect_dim=1),
            src=y,
        )

    nl.fori_loop(0, cnt, body)
    return out


# ---------------------------------------------------------------------------
# Token-selective micro-chunked + fused cross-core RMSNorm & FP32 accumulate
# ---------------------------------------------------------------------------


def build_decode_chunks_torch(comb, chunk_t: int, max_chunks: int | None = None):
    """Pack routed tokens of each local expert into fixed-width ``chunk_t`` micro-chunks.

    Args:
        comb: fp32 ``[T, El]`` routing weights (0 where token does not route to expert).
        chunk_t: micro-chunk width ``T_m`` in ``{1, 2, 4, 8}``.
        max_chunks: static upper bound on chunks (default ``El * ceil(T / chunk_t)``).

    Returns:
        ``(chunk_exp [M, 1] int32, chunk_tok [M, T_m] int32, chunk_aff [M, T_m] fp32,
           num_chunks [1, 1] int32)`` with ``-1`` in padding token slots and ``0.0`` in
        padding affinity slots.
    """
    import torch

    T, El = comb.shape
    per_exp_max = (T + chunk_t - 1) // chunk_t
    if max_chunks is None:
        max_chunks = El * per_exp_max
    device = comb.device

    active = comb != 0  # [T, El]
    pad_len = per_exp_max * chunk_t
    t_idx = torch.arange(T, dtype=torch.int32, device=device).unsqueeze(1).expand(T, El)
    key = (~active).to(torch.int32) * T + t_idx
    order = torch.argsort(key, dim=0)  # [T, El], routed tokens packed to front per expert
    sorted_aff = torch.gather(comb, 0, order)
    sorted_act = sorted_aff != 0
    sorted_tok = torch.where(sorted_act, order.to(torch.int32), torch.full_like(t_idx, -1))
    sorted_aff = torch.where(sorted_act, sorted_aff, torch.zeros_like(comb))
    if pad_len > T:
        sorted_tok = torch.cat(
            [sorted_tok, torch.full((pad_len - T, El), -1, dtype=torch.int32, device=device)], dim=0
        )
        sorted_aff = torch.cat(
            [sorted_aff, torch.zeros(pad_len - T, El, dtype=comb.dtype, device=device)], dim=0
        )
    all_tok = sorted_tok.t().contiguous().view(El * per_exp_max, chunk_t)
    all_aff = sorted_aff.t().contiguous().view(El * per_exp_max, chunk_t)
    all_e = torch.arange(El, dtype=torch.int32, device=device).repeat_interleave(per_exp_max)
    all_valid = (all_tok >= 0).any(dim=1)
    total_slots = El * per_exp_max
    c_idx = torch.arange(total_slots, dtype=torch.int32, device=device)
    c_order = torch.argsort((~all_valid).to(torch.int32) * total_slots + c_idx)[:max_chunks]
    chunk_exp = all_e.index_select(0, c_order).view(max_chunks, 1)
    chunk_tok = all_tok.index_select(0, c_order)
    chunk_aff = all_aff.index_select(0, c_order)
    num_chunks = all_valid.sum().to(torch.int32).clamp(max=max_chunks).view(1, 1)
    return chunk_exp, chunk_tok, chunk_aff, num_chunks


@nki.jit
def ergo_moe_tkg_mx_pm_fused_kernel(
    x,
    chunk_exp,
    chunk_tok,
    chunk_aff,
    num_chunks,
    up_codes,
    up_sc,
    dn_codes,
    dn_sc,
    expert_norm,
    eps: float = 1e-6,
    dge: str = "auto",
    nbuf: int = 4,
    nconv: int = 2,
    up_g: int = 4,
    scalar_scale: bool = True,
    tile_mode: str = "1d",
):
    """Token-selective 1D Post-Matmul Block Scaling decode kernel with fused cross-core
    reduction, per-expert FP32 RMSNorm, routing weight, and FP32 output accumulation.

    Args:
        x: bf16 ``[T, H]`` (any ``T``, e.g., ``1..32``).
        chunk_exp: int32 ``[M, 1]`` local expert id for each micro-chunk (active first).
        chunk_tok: int32 ``[M, T_m]`` token indices (``-1`` for padding), ``T_m in {1,2,4,8}``.
        chunk_aff: fp32 ``[M, T_m]`` routing affinities (``0.0`` for padding).
        num_chunks: int32 ``[1, 1]`` number of active micro-chunks.
        up_codes, up_sc, dn_codes, dn_sc: shared MXFP4 tensors (``mx4.py``).
        expert_norm: fp32 ``[E, H]`` per-expert RMSNorm weights.
        eps: RMSNorm epsilon.

    Returns:
        fp32 ``[T, H]``: sum over local experts of ``w * g_e * y / rms(y)``.
    """
    T, H = x.shape
    _, Tm = chunk_tok.shape
    E, n_sh, _, Iq = up_codes.shape
    Ih = 2 * Iq
    Hh = H // 2
    s = nl.program_id(axis=0)
    NQ = Ih // CT_N
    HQ = H // CT_N
    NB_U = H // P
    NB_D = Ih // P
    N_BG = HQ // QB
    P_UP = NQ * CT
    N_BLK_U = H // BLK
    N_BLK_D = Ih // BLK
    assert Tm in (1, 2, 4, 8) and n_sh == 2 and nl.num_programs(axes=0) == 2
    assert NQ <= QB and HQ % QB == 0 and NB_U % up_g == 0
    assert tile_mode in ("1d", "2d")
    assert pm_sbuf_bytes(Tm, H, Ih, E, nbuf, nconv, up_g, fused=True) <= SBUF_BUDGET

    mu = min(CT // (N_ROW_TILES * Tm), NB_U)
    md = min(CT // (N_ROW_TILES * Tm), NB_D)
    assert mu >= 1 and md >= 1 and NB_U % mu == 0 and NB_D % md == 0
    n_blk_grp_u = mu * N_ROW_TILES
    n_blk_grp_d = md * N_ROW_TILES
    up_rows = n_blk_grp_u * Tm
    dn_rows = n_blk_grp_d * Tm

    blk_sg_u = min(CT, N_BLK_U)
    n_sg_u = N_BLK_U // blk_sg_u
    grps_per_sg_u = blk_sg_u // n_blk_grp_u
    blk_sg_d = min(CT, N_BLK_D)
    n_sg_d = N_BLK_D // blk_sg_d
    grps_per_sg_d = blk_sg_d // n_blk_grp_d
    assert N_BLK_U % blk_sg_u == 0 and blk_sg_u % n_blk_grp_u == 0
    assert N_BLK_D % blk_sg_d == 0 and blk_sg_d % n_blk_grp_d == 0
    SC_W = max(n_sg_u * CT_N, n_sg_d * N_BG * CT_N)

    bf = nl.bfloat16
    W = max(up_g * Ih, H)
    out = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.shared_hbm)
    mode = {"auto": nisa.dge_mode.unknown, "hw": nisa.dge_mode.hwdge, "hw2": nisa.dge_mode.hwdge}[dge]
    engines = [nisa.engine.sync, nisa.engine.scalar] if dge == "hw2" else [nisa.engine.unknown] * 2

    cnt_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cnt_sb, src=num_chunks)
    cnt = nisa.register_alloc()
    nisa.register_load(cnt, cnt_sb[0:1, 0:1])
    c_idx = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.memset(c_idx, value=0)
    cur = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)

    tok_idx = nl.ndarray((Tm, 1), dtype=nl.int32, buffer=nl.sbuf)
    aff_sb = nl.ndarray((Tm, 1), dtype=nl.float32, buffer=nl.sbuf)
    x_chunk = nl.ndarray((Tm, H), dtype=bf, buffer=nl.sbuf)
    ident = nl.shared_identity_matrix(Tm, dtype=bf)
    xT = nl.ndarray((P, NB_U, Tm), dtype=bf, buffer=nl.sbuf)
    x_slot = nl.ndarray((P, NB_U, CT), dtype=bf, buffer=nl.sbuf)

    cb = [nl.ndarray((P, W // 2), dtype=nl.uint8, buffer=nl.sbuf) for _ in range(nbuf)]
    f8 = [nl.ndarray((P, W), dtype=nl.float8_e4m3, buffer=nl.sbuf) for _ in range(nconv)]

    sc_u8_all = nl.ndarray((P, SC_W), dtype=nl.uint8, buffer=nl.sbuf)
    nisa.memset(sc_u8_all, value=127)
    sc_bf_all = nl.ndarray((P, SC_W), dtype=bf, buffer=nl.sbuf)
    sc_exp = nl.ndarray((P, CT_N), dtype=bf, buffer=nl.sbuf)

    acc_up = nl.ndarray((P_UP, CT_N), dtype=nl.float32, buffer=nl.sbuf)
    tmp_up = nl.ndarray((P_UP, CT_N), dtype=nl.float32, buffer=nl.sbuf)
    acc_dn = [nl.ndarray((P, CT_N), dtype=nl.float32, buffer=nl.sbuf) for _ in range(N_BG)]
    tmp_dn = nl.ndarray((P, CT_N), dtype=nl.float32, buffer=nl.sbuf)

    hpre = nl.ndarray((Tm, Ih), dtype=nl.float32, buffer=nl.sbuf)
    h = nl.ndarray((Tm, Ih), dtype=bf, buffer=nl.sbuf)
    hT = nl.ndarray((P, NB_D, Tm), dtype=bf, buffer=nl.sbuf)
    h_slot = nl.ndarray((P, NB_D, CT), dtype=bf, buffer=nl.sbuf)

    # Core s owns half s of H (Hh = H/2 columns) in the fused epilogue.
    y_own = nl.ndarray((Tm, Hh), dtype=nl.float32, buffer=nl.sbuf)
    y_oth = nl.ndarray((Tm, Hh), dtype=nl.float32, buffer=nl.sbuf)
    y_recv = nl.ndarray((Tm, Hh), dtype=nl.float32, buffer=nl.sbuf)
    g_row = nl.ndarray((1, Hh), dtype=nl.float32, buffer=nl.sbuf)
    g_tile = nl.ndarray((Tm, Hh), dtype=nl.float32, buffer=nl.sbuf)
    ss_own = nl.ndarray((Tm, 1), dtype=nl.float32, buffer=nl.sbuf)
    ss_recv = nl.ndarray((Tm, 1), dtype=nl.float32, buffer=nl.sbuf)
    r_inv = nl.ndarray((Tm, 1), dtype=nl.float32, buffer=nl.sbuf)
    eps_sb = nl.ndarray((Tm, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(eps_sb, value=float(eps))

    # Zero-initialize output using y_own in Tm-row stripes (zero extra SBUF).
    nisa.memset(y_own, value=0.0)
    for r0 in range(0, T, Tm):
        nr = min(Tm, T - r0)
        nisa.dma_copy(dst=out[r0 : r0 + nr, s * Hh : (s + 1) * Hh], src=y_own[0:nr, 0:Hh])
    nisa.core_barrier(out, (0, 1))

    def body(_i):
        nisa.dma_copy(
            dst=cur.ap(pattern=[[1, 1], [1, 1]]),
            src=chunk_exp.ap(pattern=[[1, 1], [1, 1]], scalar_offset=c_idx, indirect_dim=0),
            oob_mode=nisa.oob_mode.error,
        )
        nisa.dma_copy(
            dst=tok_idx[0:Tm, 0:1],
            src=chunk_tok.ap(pattern=[[1, Tm], [1, 1]], scalar_offset=c_idx, indirect_dim=0),
            oob_mode=nisa.oob_mode.error,
        )
        nisa.dma_copy(
            dst=aff_sb[0:Tm, 0:1],
            src=chunk_aff.ap(pattern=[[1, Tm], [1, 1]], scalar_offset=c_idx, indirect_dim=0),
            oob_mode=nisa.oob_mode.error,
        )
        nisa.memset(x_chunk, value=0.0)
        nisa.dma_copy(
            dst=x_chunk[0:Tm, 0:H],
            src=x.ap(pattern=[[H, Tm], [1, H]], vector_offset=tok_idx, indirect_dim=0),
            oob_mode=nisa.oob_mode.skip,
        )
        _transpose_tiles(xT, x_chunk, ident, NB_U, Tm)
        _build_x_slot(x_slot, xT, NB_U, Tm, mu)

        dma_n = 0
        conv_k = 0
        # ---- Up projection
        _preload_up_scales(
            sc_u8_all, sc_bf_all, up_sc, cur, s, N_BLK_U, Ih, NQ, blk_sg_u, n_sg_u, mode, scalar_scale=scalar_scale
        )
        n_grp_u = NB_U // mu
        for grp in range(n_grp_u):
            ps_u = nl.ndarray((P_UP, CT_N), dtype=nl.float32, buffer=nl.psum)
            for m in range(mu):
                g = grp * mu + m
                jj = g % up_g
                if jj == 0:
                    c = cb[dma_n % nbuf]
                    conv_k = dma_n % nconv
                    dma_n += 1
                    nisa.dma_copy(
                        dst=c.ap(pattern=[[W // 2, P], [Iq, up_g], [1, Iq]], offset=0),
                        src=up_codes.ap(
                            pattern=[[Iq, P], [P * Iq, up_g], [1, Iq]],
                            offset=(s * H + g * P) * Iq,
                            scalar_offset=cur,
                            indirect_dim=0,
                        ),
                        dge_mode=mode,
                        engine=engines[dma_n % 2],
                    )
                    cv.decode(f8[conv_k], c, Ih, rows=up_g)
                if tile_mode == "1d":
                    for q in range(NQ):
                        c0 = jj * Ih + q * CT_N
                        nisa.nc_matmul(
                            dst=ps_u[q * CT : (q + 1) * CT, 0:CT_N],
                            stationary=x_slot[0:P, g, 0:CT],
                            moving=f8[conv_k][0:P, c0 : c0 + CT_N],
                            tile_position=(0, q * CT),
                            tile_size=(P, CT),
                        )
                else:
                    for r in range(N_ROW_TILES):
                        for q in range(NQ):
                            c0 = jj * Ih + q * CT_N
                            nisa.nc_matmul(
                                dst=ps_u[q * CT : (q + 1) * CT, 0:CT_N],
                                stationary=x_slot[r * BLK : (r + 1) * BLK, g, 0:CT],
                                moving=f8[conv_k][r * BLK : (r + 1) * BLK, c0 : c0 + CT_N],
                                tile_position=(r * BLK, q * CT),
                                tile_size=(BLK, CT),
                            )

            sg = grp // grps_per_sg_u
            sub = grp % grps_per_sg_u
            sc_use = _expand_scale_slice(sc_bf_all, sc_exp, P_UP, sg * CT_N, sub, n_blk_grp_u, Tm)
            nisa.tensor_tensor(dst=tmp_up, data1=ps_u, data2=sc_use, op=nl.multiply)
            if grp == 0:
                nisa.tensor_copy(dst=acc_up, src=tmp_up)
            else:
                nisa.tensor_tensor(dst=acc_up, data1=acc_up, data2=tmp_up, op=nl.add)

        _reduce_quadrants_fp32(acc_up, tmp_up, up_rows, Tm)
        for q in range(NQ):
            nisa.tensor_copy(
                dst=hpre[0:Tm, q * CT_N : (q + 1) * CT_N],
                src=acc_up[q * CT : q * CT + Tm, 0:CT_N],
            )
        nisa.activation(dst=hpre, op=nl.relu, data=hpre)
        nisa.activation(dst=h, op=nl.square, data=hpre)
        _transpose_tiles(hT, h, ident, NB_D, Tm)
        _build_x_slot(h_slot, hT, NB_D, Tm, md)

        # ---- Down projection
        _preload_dn_scales(
            sc_u8_all, sc_bf_all, dn_sc, cur, s, N_BLK_D, H, N_BG, blk_sg_d, n_sg_d, mode, scalar_scale=scalar_scale
        )
        n_grp_d = NB_D // md
        for grp in range(n_grp_d):
            ps_d0 = [nl.ndarray((P, CT_N), dtype=nl.float32, buffer=nl.psum) for _ in range(N_BG)]
            for m in range(md):
                g = grp * md + m
                c = cb[dma_n % nbuf]
                k = dma_n % nconv
                dma_n += 1
                nisa.dma_copy(
                    dst=c[0:P, 0:Hh],
                    src=dn_codes.ap(
                        pattern=[[Hh, P], [1, Hh]],
                        offset=(s * Ih + g * P) * Hh,
                        scalar_offset=cur,
                        indirect_dim=0,
                    ),
                    dge_mode=mode,
                    engine=engines[dma_n % 2],
                )
                cv.decode(f8[k], c, H, rows=1)
                if tile_mode == "1d":
                    for q in range(QB):
                        for bg in range(N_BG):
                            kk = bg * QB + q
                            nisa.nc_matmul(
                                dst=ps_d0[bg][q * CT : (q + 1) * CT, 0:CT_N],
                                stationary=h_slot[0:P, g, 0:CT],
                                moving=f8[k][0:P, kk * CT_N : (kk + 1) * CT_N],
                                tile_position=(0, q * CT),
                                tile_size=(P, CT),
                            )
                else:
                    for r in range(N_ROW_TILES):
                        for q in range(QB):
                            for bg in range(N_BG):
                                kk = bg * QB + q
                                nisa.nc_matmul(
                                    dst=ps_d0[bg][q * CT : (q + 1) * CT, 0:CT_N],
                                    stationary=h_slot[r * BLK : (r + 1) * BLK, g, 0:CT],
                                    moving=f8[k][r * BLK : (r + 1) * BLK, kk * CT_N : (kk + 1) * CT_N],
                                    tile_position=(r * BLK, q * CT),
                                    tile_size=(BLK, CT),
                                )

            sg = grp // grps_per_sg_d
            sub = grp % grps_per_sg_d
            for bg in range(N_BG):
                col_s = (sg * N_BG + bg) * CT_N
                sc_use = _expand_scale_slice(sc_bf_all, sc_exp, P, col_s, sub, n_blk_grp_d, Tm)
                nisa.tensor_tensor(dst=tmp_dn, data1=ps_d0[bg], data2=sc_use, op=nl.multiply)
                if grp == 0:
                    nisa.tensor_copy(dst=acc_dn[bg], src=tmp_dn)
                else:
                    nisa.tensor_tensor(dst=acc_dn[bg], data1=acc_dn[bg], data2=tmp_dn, op=nl.add)

        # ---- Reduce quadrants into own half [s*Hh : (s+1)*Hh] vs other half [(1-s)*Hh : ...]
        half_q = HQ // 2
        for bg in range(N_BG):
            _reduce_quadrants_fp32(acc_dn[bg], tmp_dn, dn_rows, Tm)
            for q in range(QB):
                kk = bg * QB + q
                c_local = (kk % half_q) * CT_N
                if (kk < half_q and s == 0) or (kk >= half_q and s == 1):
                    nisa.tensor_copy(
                        dst=y_own[0:Tm, c_local : c_local + CT_N],
                        src=acc_dn[bg][q * CT : q * CT + Tm, 0:CT_N],
                    )
                else:
                    nisa.tensor_copy(
                        dst=y_oth[0:Tm, c_local : c_local + CT_N],
                        src=acc_dn[bg][q * CT : q * CT + Tm, 0:CT_N],
                    )

        # ---- Fused cross-core reduce-scatter + FP32 RMSNorm + weighted FP32 accumulate
        nisa.sendrecv(src=y_oth, dst=y_recv, send_to_rank=1 - s, recv_from_rank=1 - s, pipe_id=0)
        nisa.tensor_tensor(dst=y_own, data1=y_own, data2=y_recv, op=nl.add)
        nisa.activation_reduce(dst=y_recv, op=nl.square, data=y_own, reduce_op=nl.add, reduce_res=ss_own)
        nisa.sendrecv(src=ss_own, dst=ss_recv, send_to_rank=1 - s, recv_from_rank=1 - s, pipe_id=1)
        nisa.tensor_tensor(dst=ss_own, data1=ss_own, data2=ss_recv, op=nl.add)
        nisa.activation(dst=r_inv, op=nl.rsqrt, data=ss_own, scale=1.0 / H, bias=eps_sb)
        nisa.tensor_tensor(dst=r_inv, data1=r_inv, data2=aff_sb, op=nl.multiply)

        nisa.dma_copy(
            dst=g_row[0:1, 0:Hh],
            src=expert_norm.ap(
                pattern=[[H, 1], [1, Hh]],
                offset=s * Hh,
                scalar_offset=cur,
                indirect_dim=0,
            ),
            oob_mode=nisa.oob_mode.error,
        )
        _broadcast_row0(g_row, g_tile)
        nisa.memset(y_recv, value=0.0)
        nisa.dma_copy(
            dst=y_recv[0:Tm, 0:Hh],
            src=out.ap(
                pattern=[[H, Tm], [1, Hh]],
                offset=s * Hh,
                vector_offset=tok_idx,
                indirect_dim=0,
            ),
            oob_mode=nisa.oob_mode.skip,
        )
        nisa.scalar_tensor_tensor(
            dst=y_own,
            data=y_own,
            op0=nl.multiply,
            operand0=r_inv,
            op1=nl.multiply,
            operand1=g_tile,
        )
        nisa.tensor_tensor(dst=y_own, data1=y_own, data2=y_recv, op=nl.add)
        nisa.dma_copy(
            dst=out.ap(
                pattern=[[H, Tm], [1, Hh]],
                offset=s * Hh,
                vector_offset=tok_idx,
                indirect_dim=0,
            ),
            src=y_own[0:Tm, 0:Hh],
            oob_mode=nisa.oob_mode.skip,
        )
        nisa.core_barrier(out, (0, 1))
        nisa.tensor_scalar(dst=c_idx, data=c_idx, op0=nl.add, operand0=1)
        nisa.core_barrier(c_idx, (0, 1))

    nl.fori_loop(0, cnt, body)
    return out



def rows_sbuf_bytes(
    block_t: int,
    H: int,
    Ih: int,
    nbuf: int = 3,
    nconv: int = 2,
    up_g: int = 4,
) -> int:
    """Conservative SBUF bytes/partition estimate (zero-overlap sum) for ``ergo_moe_tkg_mx_rows_kernel``."""
    Tm = 8
    nsub = block_t // Tm
    Hh = H // 2
    NB_U = H // P
    NB_D = Ih // P
    HQ = H // CT_N
    N_BG = HQ // QB
    N_BLK_U = H // BLK
    N_BLK_D = Ih // BLK
    n_sg_u = N_BLK_U // min(CT, N_BLK_U)
    n_sg_d = N_BLK_D // min(CT, N_BLK_D)
    SC_W = max(n_sg_u * CT_N, n_sg_d * N_BG * CT_N)
    W = max(up_g * Ih, H)

    total = 0
    total += H * 2  # x_chunk [block_t, H] bf16
    total += nsub * NB_U * Tm * 2  # xT_sub
    total += CT * 2  # x_slot_g
    total += nbuf * (W // 2)  # cb uint8
    total += nconv * W  # f8 fp8
    total += SC_W * 1 + SC_W * 2 + CT_N * 2  # sc_u8_all, sc_bf_all, sc_exp
    total += (nsub + 1) * CT_N * 4  # acc_up[nsub] + tmp_up
    total += Ih * 4 + Ih * 2 + nsub * NB_D * Tm * 2  # hpre, h, hT_sub
    total += (nsub * N_BG + 1) * CT_N * 4  # acc_dn[nsub][N_BG] + tmp_dn
    total += 3 * Hh * 4 + (Hh // 2) * 4  # y_own, y_oth, y_recv [Tm, Hh] + g_tile [Tm, Hh/2]
    return total


@nki.jit
def ergo_moe_tkg_mx_rows_kernel(
    x,
    chunk_exp,
    chunk_tok,
    chunk_aff,
    num_chunks,
    up_codes,
    up_sc,
    dn_codes,
    dn_sc,
    expert_norm,
    eps: float = 1e-6,
    dge: str = "auto",
    nbuf: int = 3,
    nconv: int = 2,
    up_g: int = 4,
    scalar_scale: bool = True,
):
    """Expert-outer single-pass 1D Post-Matmul Block Scaling MXFP4 decode/verify kernel.

    Processes ``BLOCK_T = 32`` routed tokens per expert chunk (4 inner ``Tm = 8`` sub-chunks)
    while loading and decoding each busy expert's 4-bit ``up_codes`` and ``dn_codes`` **only
    once** per 32-token chunk (eliminating the 4x-8x weight reload penalty of ``Tm = 4/8``
    token-chunked kernels under skewed DSpark verify routing at ``T = 33..256``).

    Keeps the exact ``pack_experts()`` HBM weight layout, 0 zeroed MXFP4 blocks, BF16
    activations (W4A16), exact FP32 accumulation, and fused cross-core RMSNorm + weighted
    FP32 scatter-add into ``out [T, H]``.
    """
    T, H = x.shape
    _, block_t = chunk_tok.shape
    Tm = 8
    assert block_t in (16, 32) and block_t % Tm == 0
    nsub = block_t // Tm

    _E, n_sh, _, Iq = up_codes.shape
    Ih = 2 * Iq
    Hh = H // 2
    Hh_half = Hh // 2
    s = nl.program_id(axis=0)
    NQ = Ih // CT_N
    HQ = H // CT_N
    NB_U = H // P
    NB_D = Ih // P
    N_BG = HQ // QB
    P_UP = NQ * CT
    N_BLK_U = H // BLK
    N_BLK_D = Ih // BLK
    assert n_sh == 2 and nl.num_programs(axes=0) == 2
    assert NQ <= QB and HQ % QB == 0 and NB_U % up_g == 0 and Hh % 2 == 0
    assert rows_sbuf_bytes(block_t, H, Ih, nbuf, nconv, up_g) <= SBUF_BUDGET

    # At Tm = 8, each 128-row K-tile (4 MX blocks x 8 tokens = 32 rows) fills one CT=32 quadrant.
    n_blk_grp_u = N_ROW_TILES
    n_blk_grp_d = N_ROW_TILES
    up_rows = n_blk_grp_u * Tm  # 32
    dn_rows = n_blk_grp_d * Tm  # 32

    blk_sg_u = min(CT, N_BLK_U)
    n_sg_u = N_BLK_U // blk_sg_u
    grps_per_sg_u = blk_sg_u // n_blk_grp_u
    blk_sg_d = min(CT, N_BLK_D)
    n_sg_d = N_BLK_D // blk_sg_d
    grps_per_sg_d = blk_sg_d // n_blk_grp_d
    assert N_BLK_U % blk_sg_u == 0 and blk_sg_u % n_blk_grp_u == 0
    assert N_BLK_D % blk_sg_d == 0 and blk_sg_d % n_blk_grp_d == 0
    SC_W = max(n_sg_u * CT_N, n_sg_d * N_BG * CT_N)

    bf = nl.bfloat16
    W = max(up_g * Ih, H)
    out = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.shared_hbm)
    mode = {"auto": nisa.dge_mode.unknown, "hw": nisa.dge_mode.hwdge, "hw2": nisa.dge_mode.hwdge}[dge]
    engines = [nisa.engine.sync, nisa.engine.scalar] if dge == "hw2" else [nisa.engine.unknown] * 2

    cnt_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cnt_sb, src=num_chunks)
    cnt = nisa.register_alloc()
    nisa.register_load(cnt, cnt_sb[0:1, 0:1])
    c_idx = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.memset(c_idx, value=0)
    cur = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)

    tok_sub = [nl.ndarray((Tm, 1), dtype=nl.int32, buffer=nl.sbuf) for _ in range(nsub)]
    aff_sub = [nl.ndarray((Tm, 1), dtype=nl.float32, buffer=nl.sbuf) for _ in range(nsub)]
    x_sub = nl.ndarray((Tm, H), dtype=bf, buffer=nl.sbuf)
    ident = nl.shared_identity_matrix(Tm, dtype=bf)
    xT_sub = [nl.ndarray((P, NB_U, Tm), dtype=bf, buffer=nl.sbuf) for _ in range(nsub)]
    slot_g = nl.ndarray((P, CT), dtype=bf, buffer=nl.sbuf)

    cb = [nl.ndarray((P, W // 2), dtype=nl.uint8, buffer=nl.sbuf) for _ in range(nbuf)]
    f8 = [nl.ndarray((P, W), dtype=nl.float8_e4m3, buffer=nl.sbuf) for _ in range(nconv)]

    sc_u8_all = nl.ndarray((P, SC_W), dtype=nl.uint8, buffer=nl.sbuf)
    nisa.memset(sc_u8_all, value=127)
    sc_bf_all = nl.ndarray((P, SC_W), dtype=bf, buffer=nl.sbuf)
    sc_exp = nl.ndarray((P, CT_N), dtype=bf, buffer=nl.sbuf)

    acc_up = [nl.ndarray((P_UP, CT_N), dtype=nl.float32, buffer=nl.sbuf) for _ in range(nsub)]
    tmp_up = nl.ndarray((P_UP, CT_N), dtype=nl.float32, buffer=nl.sbuf)
    acc_dn = [[nl.ndarray((P, CT_N), dtype=nl.float32, buffer=nl.sbuf) for _ in range(N_BG)] for _ in range(nsub)]
    tmp_dn = nl.ndarray((P, CT_N), dtype=nl.float32, buffer=nl.sbuf)

    hpre_sub = nl.ndarray((Tm, Ih), dtype=nl.float32, buffer=nl.sbuf)
    h_sub = nl.ndarray((Tm, Ih), dtype=bf, buffer=nl.sbuf)
    hT_sub = [nl.ndarray((P, NB_D, Tm), dtype=bf, buffer=nl.sbuf) for _ in range(nsub)]

    # Streaming Tm=8 epilogue buffers (core s owns H columns [s*Hh : (s+1)*Hh]).
    y_own = nl.ndarray((Tm, Hh), dtype=nl.float32, buffer=nl.sbuf)
    y_oth = nl.ndarray((Tm, Hh), dtype=nl.float32, buffer=nl.sbuf)
    y_recv = nl.ndarray((Tm, Hh), dtype=nl.float32, buffer=nl.sbuf)
    g_row = nl.ndarray((1, Hh), dtype=nl.float32, buffer=nl.sbuf)
    g_tile = nl.ndarray((Tm, Hh_half), dtype=nl.float32, buffer=nl.sbuf)
    ss_own = nl.ndarray((Tm, 1), dtype=nl.float32, buffer=nl.sbuf)
    ss_recv = nl.ndarray((Tm, 1), dtype=nl.float32, buffer=nl.sbuf)
    r_inv = nl.ndarray((Tm, 1), dtype=nl.float32, buffer=nl.sbuf)
    eps_sb = nl.ndarray((Tm, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(eps_sb, value=float(eps))

    # Zero-initialize output in Tm-row stripes (disjoint halves of H per core).
    nisa.memset(y_own, value=0.0)
    for r0 in range(0, T, Tm):
        nr = min(Tm, T - r0)
        nisa.dma_copy(dst=out[r0 : r0 + nr, s * Hh : (s + 1) * Hh], src=y_own[0:nr, 0:Hh])
    nisa.core_barrier(out, (0, 1))

    def body(_i):
        nisa.dma_copy(
            dst=cur.ap(pattern=[[1, 1], [1, 1]]),
            src=chunk_exp.ap(pattern=[[1, 1], [1, 1]], scalar_offset=c_idx, indirect_dim=0),
            oob_mode=nisa.oob_mode.error,
        )
        for sub in range(nsub):
            nisa.dma_copy(
                dst=tok_sub[sub][0:Tm, 0:1],
                src=chunk_tok.ap(pattern=[[1, Tm], [1, 1]], offset=sub * Tm, scalar_offset=c_idx, indirect_dim=0),
                oob_mode=nisa.oob_mode.error,
            )
            nisa.dma_copy(
                dst=aff_sub[sub][0:Tm, 0:1],
                src=chunk_aff.ap(pattern=[[1, Tm], [1, 1]], offset=sub * Tm, scalar_offset=c_idx, indirect_dim=0),
                oob_mode=nisa.oob_mode.error,
            )
            nisa.memset(x_sub, value=0.0)
            nisa.dma_copy(
                dst=x_sub[0:Tm, 0:H],
                src=x.ap(pattern=[[H, Tm], [1, H]], vector_offset=tok_sub[sub], indirect_dim=0),
                oob_mode=nisa.oob_mode.skip,
            )
            _transpose_tiles(xT_sub[sub], x_sub, ident, NB_U, Tm)

        dma_n = 0
        conv_k = 0
        # ---- Up projection: load + decode each 4-bit tile ONCE, reuse across all nsub sub-chunks
        _preload_up_scales(
            sc_u8_all, sc_bf_all, up_sc, cur, s, N_BLK_U, Ih, NQ, blk_sg_u, n_sg_u, mode, scalar_scale=scalar_scale
        )
        for g in range(NB_U):
            jj = g % up_g
            if jj == 0:
                c = cb[dma_n % nbuf]
                conv_k = dma_n % nconv
                dma_n += 1
                nisa.dma_copy(
                    dst=c.ap(pattern=[[W // 2, P], [Iq, up_g], [1, Iq]], offset=0),
                    src=up_codes.ap(
                        pattern=[[Iq, P], [P * Iq, up_g], [1, Iq]],
                        offset=(s * H + g * P) * Iq,
                        scalar_offset=cur,
                        indirect_dim=0,
                    ),
                    dge_mode=mode,
                    engine=engines[dma_n % 2],
                )
                cv.decode(f8[conv_k], c, Ih, rows=up_g)

            sg = g // grps_per_sg_u
            sub_g = g % grps_per_sg_u
            sc_use = _expand_scale_slice(sc_bf_all, sc_exp, P_UP, sg * CT_N, sub_g, n_blk_grp_u, Tm)

            for sub in range(nsub):
                nisa.memset(slot_g, value=0.0)
                for r in range(N_ROW_TILES):
                    nisa.tensor_copy(
                        dst=slot_g[r * BLK : (r + 1) * BLK, r * Tm : (r + 1) * Tm],
                        src=xT_sub[sub][r * BLK : (r + 1) * BLK, g, 0:Tm],
                    )
                ps_u = nl.ndarray((P_UP, CT_N), dtype=nl.float32, buffer=nl.psum)
                for q in range(NQ):
                    c0 = jj * Ih + q * CT_N
                    nisa.nc_matmul(
                        dst=ps_u[q * CT : (q + 1) * CT, 0:CT_N],
                        stationary=slot_g[0:P, 0:CT],
                        moving=f8[conv_k][0:P, c0 : c0 + CT_N],
                        tile_position=(0, q * CT),
                        tile_size=(P, CT),
                    )
                nisa.tensor_tensor(dst=tmp_up, data1=ps_u, data2=sc_use, op=nl.multiply)
                if g == 0:
                    nisa.tensor_copy(dst=acc_up[sub], src=tmp_up)
                else:
                    nisa.tensor_tensor(dst=acc_up[sub], data1=acc_up[sub], data2=tmp_up, op=nl.add)

        for sub in range(nsub):
            _reduce_quadrants_fp32(acc_up[sub], tmp_up, up_rows, Tm)
            for q in range(NQ):
                nisa.tensor_copy(
                    dst=hpre_sub[0:Tm, q * CT_N : (q + 1) * CT_N],
                    src=acc_up[sub][q * CT : q * CT + Tm, 0:CT_N],
                )
            nisa.activation(dst=hpre_sub, op=nl.relu, data=hpre_sub)
            nisa.activation(dst=h_sub, op=nl.square, data=hpre_sub)
            _transpose_tiles(hT_sub[sub], h_sub, ident, NB_D, Tm)

        # ---- Down projection: load + decode each 4-bit tile ONCE, reuse across all nsub sub-chunks
        _preload_dn_scales(
            sc_u8_all, sc_bf_all, dn_sc, cur, s, N_BLK_D, H, N_BG, blk_sg_d, n_sg_d, mode, scalar_scale=scalar_scale
        )
        for g in range(NB_D):
            c = cb[dma_n % nbuf]
            k = dma_n % nconv
            dma_n += 1
            nisa.dma_copy(
                dst=c[0:P, 0:Hh],
                src=dn_codes.ap(
                    pattern=[[Hh, P], [1, Hh]],
                    offset=(s * Ih + g * P) * Hh,
                    scalar_offset=cur,
                    indirect_dim=0,
                ),
                dge_mode=mode,
                engine=engines[dma_n % 2],
            )
            cv.decode(f8[k], c, H, rows=1)

            sg = g // grps_per_sg_d
            sub_g = g % grps_per_sg_d

            for sub in range(nsub):
                nisa.memset(slot_g, value=0.0)
                for r in range(N_ROW_TILES):
                    nisa.tensor_copy(
                        dst=slot_g[r * BLK : (r + 1) * BLK, r * Tm : (r + 1) * Tm],
                        src=hT_sub[sub][r * BLK : (r + 1) * BLK, g, 0:Tm],
                    )
                ps_d0 = [nl.ndarray((P, CT_N), dtype=nl.float32, buffer=nl.psum) for _ in range(N_BG)]
                for q in range(QB):
                    for bg in range(N_BG):
                        kk = bg * QB + q
                        nisa.nc_matmul(
                            dst=ps_d0[bg][q * CT : (q + 1) * CT, 0:CT_N],
                            stationary=slot_g[0:P, 0:CT],
                            moving=f8[k][0:P, kk * CT_N : (kk + 1) * CT_N],
                            tile_position=(0, q * CT),
                            tile_size=(P, CT),
                        )
                for bg in range(N_BG):
                    col_s = (sg * N_BG + bg) * CT_N
                    sc_use = _expand_scale_slice(sc_bf_all, sc_exp, P, col_s, sub_g, n_blk_grp_d, Tm)
                    nisa.tensor_tensor(dst=tmp_dn, data1=ps_d0[bg], data2=sc_use, op=nl.multiply)
                    if g == 0:
                        nisa.tensor_copy(dst=acc_dn[sub][bg], src=tmp_dn)
                    else:
                        nisa.tensor_tensor(dst=acc_dn[sub][bg], data1=acc_dn[sub][bg], data2=tmp_dn, op=nl.add)

        # ---- Fused streaming epilogue: load expert_norm ONCE, process nsub stripes of Tm=8 rows
        nisa.dma_copy(
            dst=g_row[0:1, 0:Hh],
            src=expert_norm.ap(
                pattern=[[H, 1], [1, Hh]],
                offset=s * Hh,
                scalar_offset=cur,
                indirect_dim=0,
            ),
            oob_mode=nisa.oob_mode.error,
        )
        half_q = HQ // 2
        for sub in range(nsub):
            for bg in range(N_BG):
                _reduce_quadrants_fp32(acc_dn[sub][bg], tmp_dn, dn_rows, Tm)
                for q in range(QB):
                    kk = bg * QB + q
                    c_local = (kk % half_q) * CT_N
                    if (kk < half_q and s == 0) or (kk >= half_q and s == 1):
                        nisa.tensor_copy(
                            dst=y_own[0:Tm, c_local : c_local + CT_N],
                            src=acc_dn[sub][bg][q * CT : q * CT + Tm, 0:CT_N],
                        )
                    else:
                        nisa.tensor_copy(
                            dst=y_oth[0:Tm, c_local : c_local + CT_N],
                            src=acc_dn[sub][bg][q * CT : q * CT + Tm, 0:CT_N],
                        )

            nisa.sendrecv(src=y_oth, dst=y_recv, send_to_rank=1 - s, recv_from_rank=1 - s, pipe_id=0)
            nisa.tensor_tensor(dst=y_own, data1=y_own, data2=y_recv, op=nl.add)
            nisa.activation_reduce(dst=y_recv, op=nl.square, data=y_own, reduce_op=nl.add, reduce_res=ss_own)
            nisa.sendrecv(src=ss_own, dst=ss_recv, send_to_rank=1 - s, recv_from_rank=1 - s, pipe_id=1)
            nisa.tensor_tensor(dst=ss_own, data1=ss_own, data2=ss_recv, op=nl.add)
            nisa.activation(dst=r_inv, op=nl.rsqrt, data=ss_own, scale=1.0 / H, bias=eps_sb)
            nisa.tensor_tensor(dst=r_inv, data1=r_inv, data2=aff_sub[sub], op=nl.multiply)

            nisa.memset(y_recv, value=0.0)
            nisa.dma_copy(
                dst=y_recv[0:Tm, 0:Hh],
                src=out.ap(
                    pattern=[[H, Tm], [1, Hh]],
                    offset=s * Hh,
                    vector_offset=tok_sub[sub],
                    indirect_dim=0,
                ),
                oob_mode=nisa.oob_mode.skip,
            )
            for h_part in range(2):
                c0 = h_part * Hh_half
                _broadcast_row0(g_row[0:1, c0 : c0 + Hh_half], g_tile)
                nisa.scalar_tensor_tensor(
                    dst=y_own[0:Tm, c0 : c0 + Hh_half],
                    data=y_own[0:Tm, c0 : c0 + Hh_half],
                    op0=nl.multiply,
                    operand0=r_inv,
                    op1=nl.multiply,
                    operand1=g_tile,
                )
            nisa.tensor_tensor(dst=y_own, data1=y_own, data2=y_recv, op=nl.add)
            nisa.dma_copy(
                dst=out.ap(
                    pattern=[[H, Tm], [1, Hh]],
                    offset=s * Hh,
                    vector_offset=tok_sub[sub],
                    indirect_dim=0,
                ),
                src=y_own[0:Tm, 0:Hh],
                oob_mode=nisa.oob_mode.skip,
            )

        nisa.core_barrier(out, (0, 1))
        nisa.tensor_scalar(dst=c_idx, data=c_idx, op0=nl.add, operand0=1)
        nisa.core_barrier(c_idx, (0, 1))

    nl.fori_loop(0, cnt, body)
    return out


# ---------------------------------------------------------------------------
# On-chip Exact E5M2 Dense MXFP4 kernel (native 4-bit HBM -> dense 128x32 PE)
# ---------------------------------------------------------------------------


def _col_max_e8m0(src_f32, scratch, dst_row0, tmp_row, nparts: int, width: int):
    """Exact column-wise max of ``src_f32 [nparts, width]`` (float32) into ``dst_row0 [1, width]``.

    ``nparts`` is a power of two in ``{16, 32, 64, 128}``; ``scratch`` has shape
    ``[>= nparts, width]`` (float32). Both ``src_f32`` and ``scratch`` are clobbered.
    """
    q_n = min(32, nparts)
    n_quads = (nparts + 31) // 32
    step = q_n // 2
    while step >= 1:
        mask = [i + step if i < step else 0 for i in range(32)]
        for q in range(n_quads):
            r0 = q * 32
            nisa.nc_stream_shuffle(
                src=src_f32[r0 : r0 + q_n, 0:width],
                dst=scratch[r0 : r0 + q_n, 0:width],
                shuffle_mask=mask,
            )
            nisa.tensor_tensor(
                dst=src_f32[r0 : r0 + q_n, 0:width],
                data1=src_f32[r0 : r0 + q_n, 0:width],
                data2=scratch[r0 : r0 + q_n, 0:width],
                op=nl.maximum,
            )
        step //= 2
    nisa.tensor_copy(dst=dst_row0[0:1, 0:width], src=src_f32[0:1, 0:width])
    for q in range(1, n_quads):
        nisa.tensor_copy(dst=tmp_row[0:1, 0:width], src=src_f32[q * 32 : q * 32 + 1, 0:width])
        nisa.tensor_tensor(
            dst=dst_row0[0:1, 0:width],
            data1=dst_row0[0:1, 0:width],
            data2=tmp_row[0:1, 0:width],
            op=nl.maximum,
        )


def _prepare_e5m2_scales(
    sc_u8,
    sc_f32,
    sc_tmp,
    rel_sc_bf,
    row_sc_dst,
    e_max_row,
    tmp_row,
    n_blk: int,
    width: int,
    rel_col_off: int = 0,
    row_part_off: int = 0,
):
    """From preloaded E8M0 exponents ``sc_u8 [p_blk, n_fold * width]`` (uint8), compute:

    * ``row_sc_dst [row_part_off : row_part_off + 1, 0:width]``: FP32 ``2**(S_row - 127)``,
      where ``S_row = max(e_max - 13, 2)`` (``row_part_off`` in ``{0, 32, 64, 96}``);
    * ``rel_sc_bf [0:p_blk, rel_col_off : rel_col_off + n_fold * width]``: BF16
      ``2**(sc - S_row + 6)`` (exact integer shift in ``[118..146]`` for ``Delta_e <= 26``
      normals-only / ``<= 28`` with subnormals).
    """
    p_blk = min(P, n_blk)
    n_fold = n_blk // p_blk

    # Fold max across n_fold chunks into sc_tmp[0:p_blk, 0:width] using single-width sc_f32.
    nisa.tensor_copy(dst=sc_tmp[0:p_blk, 0:width], src=sc_u8[0:p_blk, 0:width])
    for f in range(1, n_fold):
        nisa.tensor_copy(dst=sc_f32[0:p_blk, 0:width], src=sc_u8[0:p_blk, f * width : (f + 1) * width])
        nisa.tensor_tensor(
            dst=sc_tmp[0:p_blk, 0:width],
            data1=sc_tmp[0:p_blk, 0:width],
            data2=sc_f32[0:p_blk, 0:width],
            op=nl.maximum,
        )
    # Reduce sc_tmp[0:p_blk, 0:width] across partitions into e_max_row using sc_f32 as scratch.
    _col_max_e8m0(
        sc_tmp[0:p_blk, 0:width],
        sc_f32[0:p_blk, 0:width],
        e_max_row,
        tmp_row,
        p_blk,
        width,
    )

    # S_row = max(e_max - 13, 2) -> exact normal FP32 2**(S_row - 127) via bits S_row << 23.
    nisa.tensor_scalar(dst=e_max_row[0:1, 0:width], data=e_max_row[0:1, 0:width], op0=nl.subtract, operand0=13.0)
    nisa.tensor_scalar(dst=e_max_row[0:1, 0:width], data=e_max_row[0:1, 0:width], op0=nl.maximum, operand0=2.0)
    row_u32 = row_sc_dst[row_part_off : row_part_off + 1, 0:width].ap(
        pattern=[[cv._per_part(row_sc_dst), 1], [1, width]], offset=0, dtype=nl.uint32
    )
    nisa.tensor_scalar(
        dst=row_u32,
        data=e_max_row[0:1, 0:width],
        op0=nl.multiply,
        operand0=8388608.0,  # 2**23, bit-exact FP32 exponent field
        engine=nisa.engine.scalar,
    )

    # Broadcast S_row [1, width] -> sc_tmp[0:p_blk, 0:width] and build rel_sc_bf = 2**(sc - S_row + 6).
    _broadcast_row0(e_max_row[0:1, 0:width], sc_tmp[0:p_blk, 0:width])
    for f in range(n_fold):
        c0 = f * width
        nisa.tensor_copy(dst=sc_f32[0:p_blk, 0:width], src=sc_u8[0:p_blk, c0 : c0 + width])
        nisa.tensor_tensor(
            dst=sc_f32[0:p_blk, 0:width],
            data1=sc_f32[0:p_blk, 0:width],
            data2=sc_tmp[0:p_blk, 0:width],
            op=nl.subtract,
        )
        d16 = rel_sc_bf.ap(
            pattern=[[cv._per_part(rel_sc_bf), p_blk], [1, width]],
            offset=rel_col_off + c0,
            dtype=nl.uint16,
        )
        # BF16 bits of 2**(k) are (k + 127) << 7; here k = sc - S_row + 6 -> (sc - S_row) * 128 + 133 * 128.
        nisa.tensor_scalar(
            dst=d16,
            data=sc_f32[0:p_blk, 0:width],
            op0=nl.multiply,
            operand0=128.0,
            op1=nl.add,
            operand1=133.0 * 128.0,
            engine=nisa.engine.scalar,
        )


def _transpose_perm_batched(dst, src, ident, K: int, T: int, perm_buf):
    """``dst[p, b * J + j, t] = src[t, mx4.row_of(K, b, j, p)]`` using double-buffered ``[2, T, P]`` scratch."""
    Gs, R, J, NS = mx4.tiling(K)
    n = NS * J
    TS = T + (T * 2) % 4 // 2
    per_bank = min(n, 1024 // TS)
    for j0 in range(0, n, per_bank):
        nb = min(per_bank, n - j0)
        tp = nl.ndarray((P, nb, TS), dtype=src.dtype, buffer=nl.psum)
        for jj in range(nb):
            t_idx = j0 + jj
            b = t_idx // J
            j = t_idx % J
            pb = perm_buf[jj % 2]
            for r in range(R):
                nisa.tensor_copy(
                    dst=pb[0:T, r * Gs : (r + 1) * Gs],
                    src=src.ap(pattern=[[K, T], [mx4.MX_BLOCK, Gs]], offset=mx4.MX_BLOCK * Gs * b + J * r + j),
                )
            nisa.nc_matmul(dst=tp[0:P, jj, 0:T], stationary=pb[0:T, 0:P], moving=ident, is_transpose=True)
        nisa.tensor_copy(dst=dst[0:P, j0 : j0 + nb, 0:T], src=tp[0:P, 0:nb, 0:T])


def _build_rel_tile_from_row_s(
    sc_u8_blk,
    sc_f32,
    s_bcast,
    rel_dst,
    Gs: int,
    R: int,
    width: int,
    src_col_off: int = 0,
    dst_col_off: int = 0,
):
    """Build ``rel_dst[0:P, dst_col_off : dst_col_off + width]`` BF16 ``2**(sc - S_row + 6)``
    in ``mx4`` super-tile partition order (replicating ``Gs`` block rows ``R`` times into ``P``)."""
    nisa.tensor_copy(dst=sc_f32[0:Gs, 0:width], src=sc_u8_blk[0:Gs, src_col_off : src_col_off + width])
    nisa.tensor_tensor(
        dst=sc_f32[0:Gs, 0:width],
        data1=sc_f32[0:Gs, 0:width],
        data2=s_bcast[0:Gs, 0:width],
        op=nl.subtract,
    )
    d16 = rel_dst.ap(
        pattern=[[cv._per_part(rel_dst), Gs], [1, width]],
        offset=dst_col_off,
        dtype=nl.uint16,
    )
    # BF16 bits of 2**(k) are (k + 127) << 7; here k = sc - S_row + 6 -> (sc - S_row) * 128 + 133 * 128.
    nisa.tensor_scalar(
        dst=d16,
        data=sc_f32[0:Gs, 0:width],
        op0=nl.multiply,
        operand0=128.0,
        op1=nl.add,
        operand1=133.0 * 128.0,
        engine=nisa.engine.scalar,
    )
    for r in range(1, R):
        nisa.tensor_copy(
            dst=rel_dst[r * Gs : (r + 1) * Gs, dst_col_off : dst_col_off + width],
            src=rel_dst[0:Gs, dst_col_off : dst_col_off + width],
        )


def _row_s_to_fp32_scale(s_row_f32, row_sc_dst, width: int, row_part_off: int = 0):
    """Convert integer ``S_row`` in ``s_row_f32 [1, width]`` to exact FP32 ``2**(S_row - 127)``."""
    row_u32 = row_sc_dst[row_part_off : row_part_off + 1, 0:width].ap(
        pattern=[[cv._per_part(row_sc_dst), 1], [1, width]], offset=0, dtype=nl.uint32
    )
    nisa.tensor_scalar(
        dst=row_u32,
        data=s_row_f32[0:1, 0:width],
        op0=nl.multiply,
        operand0=8388608.0,  # 2**23, bit-exact FP32 exponent field
        engine=nisa.engine.scalar,
    )


def e5m2_rows_sbuf_bytes(
    block_t: int,
    H: int,
    Ih: int,
    nbuf: int = 4,
    nconv: int = 2,
    up_g: int = 4,
    precomputed_row_s: bool = False,
) -> int:
    """Conservative SBUF bytes/partition estimate (zero-overlap sum) for ``ergo_moe_tkg_mx_e5m2_rows_kernel``."""
    Hh = H // 2
    _GU, _, JU, NSU = mx4.tiling(H)
    _GD, _, JD, NSD = mx4.tiling(Ih)
    NB_U = NSU * JU
    NB_D = NSD * JD
    W = max(up_g * Ih, H)
    u8_w = Ih if precomputed_row_s else max(NSU, NSD) * Ih
    total = 0
    total += H * 2  # x_sub [block_t, H] bf16
    total += 2 * P * 2  # perm_buf [2 x (block_t, P)] bf16
    total += NB_U * block_t * 2  # xT [P, NB_U, block_t] bf16
    total += nbuf * (W // 2)  # cb uint8
    total += nconv * W  # f8_e4 fp8
    total += nconv * Ih  # w_e5 [P, Ih] fp8 (stripe-pipelined)
    total += u8_w * 1 + Ih * 4 * 2 + H * 2  # sc_u8, sc_f32, sc_tmp, rel_sc [P, H] (NO sc_tile!)
    total += Ih * 4 if precomputed_row_s else Ih * 4 * 2  # e_max_row (+ tmp_row if on-chip max)
    total += Ih * 4 * 2  # row_sc_u, row_sc_d
    total += Ih * 4 + Ih * 2 + NB_D * block_t * 2  # hpre, h, hT
    total += 3 * Hh * 4 + 2 * CT_N * 4  # y_own, y_oth, y_recv, g_row, g_tile
    return total


@nki.jit
def ergo_moe_tkg_mx_e5m2_rows_kernel(
    x,
    chunk_exp,
    chunk_tok,
    chunk_aff,
    num_chunks,
    up_codes,
    up_sc,
    dn_codes,
    dn_sc,
    expert_norm,
    up_row_s=None,
    dn_row_s=None,
    eps: float = 1e-6,
    dge: str = "auto",
    nbuf: int = 4,
    nconv: int = 2,
    up_g: int = 4,
    scale_engine: str = "split",
    vector_frac: float = 0.3125,
):
    """On-chip Exact E5M2 Dense MXFP4 MoE kernel v3 (native 4-bit HBM -> dense 128 x BLOCK_T PE).

    Key hardware optimizations over v2:
    1. **mx4 super-tile interleaved DMA layout**: reads ``up_codes`` / ``dn_codes`` directly in
       ``mx4.row_of`` partition order so one ``rel_sc`` tile aligns 1-to-1 with all 128 partitions
       across all 32 Up tiles and 16 Down tiles, eliminating all 512 ``_expand_4blk_scale_tile``
       ``STREAM_SHUFFLE`` instructions and freeing ``sc_tile`` (4 KiB SBUF).
    2. **Optional precomputed static row exponents (``up_row_s`` / ``dn_row_s``)**: when provided
       (5 MB total across 63 layers, untouched native 4-bit HBM weights), skips on-chip
       ``_col_max_e8m0`` reductions (eliminating 60 more ``STREAM_SHUFFLE`` + 60 ``maximum`` ops
       per expert chunk). Falls back to exact on-chip max when omitted.
    3. **Balanced VectorE / GpSimd scale recoding (``vector_frac = 0.3125``)**: balances
       VectorE (``0.375`` decode + ``0.3125`` scale = ``0.6875``) with GpSimd (``0.6875`` scale),
       cutting conversion wall time by ~31% vs GpSimd-only while staying zero-spill in SBUF.
    """
    T, H = x.shape
    _, block_t = chunk_tok.shape
    assert block_t in (1, 2, 4, 8, 16, 32)

    _E, n_sh, _, Iq = up_codes.shape
    Ih = 2 * Iq
    Hh = H // 2
    s = nl.program_id(axis=0)
    NQ = Ih // CT_N
    HQ = H // CT_N
    GU, RU, JU, NSU = mx4.tiling(H)
    GD, RD, JD, NSD = mx4.tiling(Ih)
    NB_U = NSU * JU
    NB_D = NSD * JD
    N_BG = HQ // QB
    N_BLK_U = H // BLK
    N_BLK_D = Ih // BLK
    n_stripes_d = H // Ih
    up_g_eff = min(up_g, JU)
    assert n_sh == 2 and nl.num_programs(axes=0) == 2
    assert NQ <= QB and HQ % QB == 0 and JU % up_g_eff == 0 and H % Ih == 0 and Ih % CT_N == 0
    assert n_stripes_d <= 4, f"n_stripes_d={n_stripes_d} exceeds 4 SBUF quadrants"
    use_pre_u = up_row_s is not None
    use_pre_d = dn_row_s is not None
    assert e5m2_rows_sbuf_bytes(
        block_t, H, Ih, nbuf, nconv, up_g_eff, precomputed_row_s=(use_pre_u and use_pre_d)
    ) <= SBUF_BUDGET + 8 * 1024

    P_SC = max(32, GU, GD)
    bf = nl.bfloat16
    W = max(up_g_eff * Ih, H)
    out = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.shared_hbm)
    mode = {"auto": nisa.dge_mode.unknown, "hw": nisa.dge_mode.hwdge, "hw2": nisa.dge_mode.hwdge}[dge]
    engines = [nisa.engine.sync, nisa.engine.scalar] if dge == "hw2" else [nisa.engine.unknown] * 2

    def _apply_e5m2_scale(dst_e5, src_e4, sc_bf, src_col_off: int, n_cols: int, sc_col_off: int = 0):
        if scale_engine == "split":
            vc = int(n_cols * vector_frac) // 16 * 16
            if vc > 0:
                nisa.tensor_tensor(
                    dst=dst_e5[0:P, 0:vc],
                    data1=src_e4[0:P, src_col_off : src_col_off + vc],
                    data2=sc_bf[0:P, sc_col_off : sc_col_off + vc],
                    op=nl.multiply,
                    engine=nisa.engine.vector,
                )
            if vc < n_cols:
                nisa.tensor_tensor(
                    dst=dst_e5[0:P, vc:n_cols],
                    data1=src_e4[0:P, src_col_off + vc : src_col_off + n_cols],
                    data2=sc_bf[0:P, sc_col_off + vc : sc_col_off + n_cols],
                    op=nl.multiply,
                    engine=nisa.engine.gpsimd,
                )
        else:
            eng = {"vector": nisa.engine.vector, "gpsimd": nisa.engine.gpsimd}[scale_engine]
            nisa.tensor_tensor(
                dst=dst_e5[0:P, 0:n_cols],
                data1=src_e4[0:P, src_col_off : src_col_off + n_cols],
                data2=sc_bf[0:P, sc_col_off : sc_col_off + n_cols],
                op=nl.multiply,
                engine=eng,
            )

    cnt_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cnt_sb, src=num_chunks)
    cnt = nisa.register_alloc()
    nisa.register_load(cnt, cnt_sb[0:1, 0:1])
    c_idx = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.memset(c_idx, value=0)
    cur = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)

    tok_idx = nl.ndarray((block_t, 1), dtype=nl.int32, buffer=nl.sbuf)
    aff_sb = nl.ndarray((block_t, 1), dtype=nl.float32, buffer=nl.sbuf)
    x_sub = nl.ndarray((block_t, H), dtype=bf, buffer=nl.sbuf)
    perm_buf = [nl.ndarray((block_t, P), dtype=bf, buffer=nl.sbuf) for _ in range(2)]
    ident = nl.shared_identity_matrix(block_t, dtype=bf)
    xT = nl.ndarray((P, NB_U, block_t), dtype=bf, buffer=nl.sbuf)

    cb = [nl.ndarray((P, W // 2), dtype=nl.uint8, buffer=nl.sbuf) for _ in range(nbuf)]
    f8_e4 = [nl.ndarray((P, W), dtype=nl.float8_e4m3, buffer=nl.sbuf) for _ in range(nconv)]
    w_e5 = [nl.ndarray((P, Ih), dtype=nl.float8_e5m2, buffer=nl.sbuf) for _ in range(nconv)]

    # Compact shared on-chip scale work buffers; rel_sc holds [P, H] in mx4 partition order (NO sc_tile!).
    sc_u8_w = Ih if (use_pre_u and use_pre_d) else max(NSU, NSD) * Ih
    sc_u8 = nl.ndarray((P_SC, sc_u8_w), dtype=nl.uint8, buffer=nl.sbuf)
    sc_f32 = nl.ndarray((P_SC, Ih), dtype=nl.float32, buffer=nl.sbuf)
    sc_tmp = nl.ndarray((P_SC, Ih), dtype=nl.float32, buffer=nl.sbuf)
    rel_sc = nl.ndarray((P, H), dtype=bf, buffer=nl.sbuf)

    row_s_u8 = nl.ndarray((1, Ih), dtype=nl.uint8, buffer=nl.sbuf) if (use_pre_u or use_pre_d) else None
    row_sc_u = nl.ndarray((1, Ih), dtype=nl.float32, buffer=nl.sbuf)
    row_sc_d = nl.ndarray((n_stripes_d * 32, Ih), dtype=nl.float32, buffer=nl.sbuf)
    e_max_row = nl.ndarray((1, Ih), dtype=nl.float32, buffer=nl.sbuf)
    tmp_row = None if (use_pre_u and use_pre_d) else nl.ndarray((1, Ih), dtype=nl.float32, buffer=nl.sbuf)

    hpre = nl.ndarray((block_t, Ih), dtype=nl.float32, buffer=nl.sbuf)
    h = nl.ndarray((block_t, Ih), dtype=bf, buffer=nl.sbuf)
    hT = nl.ndarray((P, NB_D, block_t), dtype=bf, buffer=nl.sbuf)

    y_own = nl.ndarray((block_t, Hh), dtype=nl.float32, buffer=nl.sbuf)
    y_oth = nl.ndarray((block_t, Hh), dtype=nl.float32, buffer=nl.sbuf)
    y_recv = nl.ndarray((block_t, Hh), dtype=nl.float32, buffer=nl.sbuf)
    g_row = nl.ndarray((1, CT_N), dtype=nl.float32, buffer=nl.sbuf)
    g_tile = nl.ndarray((block_t, CT_N), dtype=nl.float32, buffer=nl.sbuf)
    ss_own = nl.ndarray((block_t, 1), dtype=nl.float32, buffer=nl.sbuf)
    ss_recv = nl.ndarray((block_t, 1), dtype=nl.float32, buffer=nl.sbuf)
    r_inv = nl.ndarray((block_t, 1), dtype=nl.float32, buffer=nl.sbuf)
    eps_sb = nl.ndarray((block_t, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(eps_sb, value=float(eps))

    # Zero-initialize output in block_t-row stripes (disjoint halves of H per core).
    nisa.memset(y_own, value=0.0)
    for r0 in range(0, T, block_t):
        nr = min(block_t, T - r0)
        nisa.dma_copy(dst=out[r0 : r0 + nr, s * Hh : (s + 1) * Hh], src=y_own[0:nr, 0:Hh])
    nisa.core_barrier(out, (0, 1))

    def body(_i):
        nisa.dma_copy(
            dst=cur.ap(pattern=[[1, 1], [1, 1]]),
            src=chunk_exp.ap(pattern=[[1, 1], [1, 1]], scalar_offset=c_idx, indirect_dim=0),
            oob_mode=nisa.oob_mode.error,
        )
        nisa.dma_copy(
            dst=tok_idx[0:block_t, 0:1],
            src=chunk_tok.ap(pattern=[[1, block_t], [1, 1]], scalar_offset=c_idx, indirect_dim=0),
            oob_mode=nisa.oob_mode.error,
        )
        nisa.dma_copy(
            dst=aff_sb[0:block_t, 0:1],
            src=chunk_aff.ap(pattern=[[1, block_t], [1, 1]], scalar_offset=c_idx, indirect_dim=0),
            oob_mode=nisa.oob_mode.error,
        )
        nisa.memset(x_sub, value=0.0)
        nisa.dma_copy(
            dst=x_sub[0:block_t, 0:H],
            src=x.ap(pattern=[[H, block_t], [1, H]], vector_offset=tok_idx, indirect_dim=0),
            oob_mode=nisa.oob_mode.skip,
        )
        _transpose_perm_batched(xT, x_sub, ident, H, block_t, perm_buf)

        dma_n = 0
        conv_k = 0
        # ---- Up projection: mx4 super-tile layout -> 0 per-tile STREAM_SHUFFLEs
        if use_pre_u:
            nisa.dma_copy(
                dst=row_s_u8[0:1, 0:Ih],
                src=up_row_s.ap(
                    pattern=[[Ih, 1], [1, Ih]],
                    offset=s * Ih,
                    scalar_offset=cur,
                    indirect_dim=0,
                ),
                dge_mode=mode,
            )
            nisa.tensor_copy(dst=e_max_row[0:1, 0:Ih], src=row_s_u8[0:1, 0:Ih])
            _row_s_to_fp32_scale(e_max_row, row_sc_u, Ih, row_part_off=0)
            _broadcast_row0(e_max_row[0:1, 0:Ih], sc_tmp[0:GU, 0:Ih])
        else:
            for b in range(NSU):
                nisa.dma_copy(
                    dst=sc_u8[0:GU, b * Ih : (b + 1) * Ih],
                    src=up_sc.ap(
                        pattern=[[Ih, GU], [1, Ih]],
                        offset=(s * N_BLK_U + GU * b) * Ih,
                        scalar_offset=cur,
                        indirect_dim=0,
                    ),
                    dge_mode=mode,
                )
            nisa.tensor_copy(dst=sc_tmp[0:GU, 0:Ih], src=sc_u8[0:GU, 0:Ih])
            for b in range(1, NSU):
                nisa.tensor_copy(dst=sc_f32[0:GU, 0:Ih], src=sc_u8[0:GU, b * Ih : (b + 1) * Ih])
                nisa.tensor_tensor(
                    dst=sc_tmp[0:GU, 0:Ih], data1=sc_tmp[0:GU, 0:Ih], data2=sc_f32[0:GU, 0:Ih], op=nl.maximum
                )
            _col_max_e8m0(sc_tmp[0:GU, 0:Ih], sc_f32[0:GU, 0:Ih], e_max_row, tmp_row, GU, Ih)
            nisa.tensor_scalar(dst=e_max_row[0:1, 0:Ih], data=e_max_row[0:1, 0:Ih], op0=nl.subtract, operand0=13.0)
            nisa.tensor_scalar(dst=e_max_row[0:1, 0:Ih], data=e_max_row[0:1, 0:Ih], op0=nl.maximum, operand0=2.0)
            _row_s_to_fp32_scale(e_max_row, row_sc_u, Ih, row_part_off=0)
            _broadcast_row0(e_max_row[0:1, 0:Ih], sc_tmp[0:GU, 0:Ih])

        ps_u = nl.ndarray((NQ * CT, CT_N), dtype=nl.float32, buffer=nl.psum)
        for b in range(NSU):
            if use_pre_u:
                nisa.dma_copy(
                    dst=sc_u8[0:GU, 0:Ih],
                    src=up_sc.ap(
                        pattern=[[Ih, GU], [1, Ih]],
                        offset=(s * N_BLK_U + GU * b) * Ih,
                        scalar_offset=cur,
                        indirect_dim=0,
                    ),
                    dge_mode=mode,
                )
                _build_rel_tile_from_row_s(sc_u8, sc_f32, sc_tmp, rel_sc, GU, RU, Ih, src_col_off=0, dst_col_off=0)
            else:
                _build_rel_tile_from_row_s(
                    sc_u8, sc_f32, sc_tmp, rel_sc, GU, RU, Ih, src_col_off=b * Ih, dst_col_off=0
                )
            for g in range(JU // up_g_eff):
                c = cb[dma_n % nbuf]
                conv_k = dma_n % nconv
                dma_n += 1
                for r in range(RU):
                    nisa.dma_copy(
                        dst=c.ap(pattern=[[W // 2, GU], [Iq, up_g_eff], [1, Iq]], offset=r * GU * (W // 2)),
                        src=up_codes.ap(
                            pattern=[[32 * Iq, GU], [Iq, up_g_eff], [1, Iq]],
                            offset=(s * H + 32 * GU * b + JU * r + g * up_g_eff) * Iq,
                            scalar_offset=cur,
                            indirect_dim=0,
                        ),
                        dge_mode=mode,
                        engine=engines[dma_n % 2],
                    )
                cv.decode(f8_e4[conv_k], c, Ih, rows=up_g_eff)
                for jj in range(up_g_eff):
                    t_idx = b * JU + g * up_g_eff + jj
                    wk = jj % nconv
                    _apply_e5m2_scale(w_e5[wk], f8_e4[conv_k], rel_sc, jj * Ih, Ih, sc_col_off=0)
                    for q in range(NQ):
                        nisa.nc_matmul(
                            dst=ps_u[q * CT : q * CT + block_t, 0:CT_N],
                            stationary=xT[0:P, t_idx, 0:block_t],
                            moving=w_e5[wk][0:P, q * CT_N : (q + 1) * CT_N],
                            tile_position=(0, q * CT),
                            tile_size=(P, CT),
                        )

        for q in range(NQ):
            nisa.tensor_copy(
                dst=hpre[0:block_t, q * CT_N : (q + 1) * CT_N],
                src=ps_u[q * CT : q * CT + block_t, 0:CT_N],
            )
            _broadcast_row0(row_sc_u[0:1, q * CT_N : (q + 1) * CT_N], g_tile)
            nisa.tensor_tensor(
                dst=hpre[0:block_t, q * CT_N : (q + 1) * CT_N],
                data1=hpre[0:block_t, q * CT_N : (q + 1) * CT_N],
                data2=g_tile,
                op=nl.multiply,
            )
        nisa.activation(dst=hpre, op=nl.relu, data=hpre)
        nisa.activation(dst=h, op=nl.square, data=hpre)
        _transpose_perm_batched(hT, h, ident, Ih, block_t, perm_buf)

        # ---- Down projection: mx4 super-tile layout -> 0 per-tile STREAM_SHUFFLEs
        ps_d = [nl.ndarray((P, CT_N), dtype=nl.float32, buffer=nl.psum) for _ in range(N_BG)]
        if NSD == 1:
            for st in range(n_stripes_d):
                sc0 = st * Ih
                nisa.dma_copy(
                    dst=sc_u8[0:GD, 0:Ih],
                    src=dn_sc.ap(
                        pattern=[[H, GD], [1, Ih]],
                        offset=(s * N_BLK_D) * H + sc0,
                        scalar_offset=cur,
                        indirect_dim=0,
                    ),
                    dge_mode=mode,
                )
                if use_pre_d:
                    nisa.dma_copy(
                        dst=row_s_u8[0:1, 0:Ih],
                        src=dn_row_s.ap(
                            pattern=[[H, 1], [1, Ih]],
                            offset=s * H + sc0,
                            scalar_offset=cur,
                            indirect_dim=0,
                        ),
                        dge_mode=mode,
                    )
                    nisa.tensor_copy(dst=e_max_row[0:1, 0:Ih], src=row_s_u8[0:1, 0:Ih])
                else:
                    nisa.tensor_copy(dst=sc_tmp[0:GD, 0:Ih], src=sc_u8[0:GD, 0:Ih])
                    _col_max_e8m0(sc_tmp[0:GD, 0:Ih], sc_f32[0:GD, 0:Ih], e_max_row, tmp_row, GD, Ih)
                    nisa.tensor_scalar(
                        dst=e_max_row[0:1, 0:Ih], data=e_max_row[0:1, 0:Ih], op0=nl.subtract, operand0=13.0
                    )
                    nisa.tensor_scalar(
                        dst=e_max_row[0:1, 0:Ih], data=e_max_row[0:1, 0:Ih], op0=nl.maximum, operand0=2.0
                    )
                _row_s_to_fp32_scale(e_max_row, row_sc_d, Ih, row_part_off=st * 32)
                _broadcast_row0(e_max_row[0:1, 0:Ih], sc_tmp[0:GD, 0:Ih])
                _build_rel_tile_from_row_s(sc_u8, sc_f32, sc_tmp, rel_sc, GD, RD, Ih, src_col_off=0, dst_col_off=sc0)

            for j in range(JD):
                c = cb[dma_n % nbuf]
                k = dma_n % nconv
                dma_n += 1
                for r in range(RD):
                    nisa.dma_copy(
                        dst=c[r * GD : (r + 1) * GD, 0:Hh],
                        src=dn_codes.ap(
                            pattern=[[32 * Hh, GD], [1, Hh]],
                            offset=(s * Ih + JD * r + j) * Hh,
                            scalar_offset=cur,
                            indirect_dim=0,
                        ),
                        dge_mode=mode,
                        engine=engines[dma_n % 2],
                    )
                cv.decode(f8_e4[k], c, H, rows=1)
                for st in range(n_stripes_d):
                    wk = st % nconv
                    _apply_e5m2_scale(w_e5[wk], f8_e4[k], rel_sc, st * Ih, Ih, sc_col_off=st * Ih)
                    for q_loc in range(NQ):
                        kk = st * NQ + q_loc
                        bg = kk // QB
                        q = kk % QB
                        nisa.nc_matmul(
                            dst=ps_d[bg][q * CT : q * CT + block_t, 0:CT_N],
                            stationary=hT[0:P, j, 0:block_t],
                            moving=w_e5[wk][0:P, q_loc * CT_N : (q_loc + 1) * CT_N],
                            tile_position=(0, q * CT),
                            tile_size=(P, CT),
                        )
        else:
            # General NSD > 1 path (for Ih > 4096): compute S_row once per stripe, then loop super-tiles.
            for st in range(n_stripes_d):
                sc0 = st * Ih
                if use_pre_d:
                    nisa.dma_copy(
                        dst=row_s_u8[0:1, 0:Ih],
                        src=dn_row_s.ap(
                            pattern=[[H, 1], [1, Ih]],
                            offset=s * H + sc0,
                            scalar_offset=cur,
                            indirect_dim=0,
                        ),
                        dge_mode=mode,
                    )
                    nisa.tensor_copy(dst=e_max_row[0:1, 0:Ih], src=row_s_u8[0:1, 0:Ih])
                else:
                    for b in range(NSD):
                        nisa.dma_copy(
                            dst=sc_u8[0:GD, b * Ih : (b + 1) * Ih],
                            src=dn_sc.ap(
                                pattern=[[H, GD], [1, Ih]],
                                offset=(s * N_BLK_D + GD * b) * H + sc0,
                                scalar_offset=cur,
                                indirect_dim=0,
                            ),
                            dge_mode=mode,
                        )
                    nisa.tensor_copy(dst=sc_tmp[0:GD, 0:Ih], src=sc_u8[0:GD, 0:Ih])
                    for b in range(1, NSD):
                        nisa.tensor_copy(dst=sc_f32[0:GD, 0:Ih], src=sc_u8[0:GD, b * Ih : (b + 1) * Ih])
                        nisa.tensor_tensor(
                            dst=sc_tmp[0:GD, 0:Ih], data1=sc_tmp[0:GD, 0:Ih], data2=sc_f32[0:GD, 0:Ih], op=nl.maximum
                        )
                    _col_max_e8m0(sc_tmp[0:GD, 0:Ih], sc_f32[0:GD, 0:Ih], e_max_row, tmp_row, GD, Ih)
                    nisa.tensor_scalar(
                        dst=e_max_row[0:1, 0:Ih], data=e_max_row[0:1, 0:Ih], op0=nl.subtract, operand0=13.0
                    )
                    nisa.tensor_scalar(
                        dst=e_max_row[0:1, 0:Ih], data=e_max_row[0:1, 0:Ih], op0=nl.maximum, operand0=2.0
                    )
                _row_s_to_fp32_scale(e_max_row, row_sc_d, Ih, row_part_off=st * 32)
            for b in range(NSD):
                for st in range(n_stripes_d):
                    sc0 = st * Ih
                    nisa.dma_copy(
                        dst=sc_u8[0:GD, 0:Ih],
                        src=dn_sc.ap(
                            pattern=[[H, GD], [1, Ih]],
                            offset=(s * N_BLK_D + GD * b) * H + sc0,
                            scalar_offset=cur,
                            indirect_dim=0,
                        ),
                        dge_mode=mode,
                    )
                    # Recover integer S_row from row_sc_d bits (row_u32 >> 23) or reload dn_row_s.
                    if use_pre_d:
                        nisa.dma_copy(
                            dst=row_s_u8[0:1, 0:Ih],
                            src=dn_row_s.ap(
                                pattern=[[H, 1], [1, Ih]],
                                offset=s * H + sc0,
                                scalar_offset=cur,
                                indirect_dim=0,
                            ),
                            dge_mode=mode,
                        )
                        nisa.tensor_copy(dst=e_max_row[0:1, 0:Ih], src=row_s_u8[0:1, 0:Ih])
                    else:
                        row_u32 = row_sc_d[st * 32 : st * 32 + 1, 0:Ih].ap(
                            pattern=[[cv._per_part(row_sc_d), 1], [1, Ih]], offset=0, dtype=nl.uint32
                        )
                        nisa.tensor_scalar(
                            dst=e_max_row[0:1, 0:Ih], data=row_u32, op0=nl.right_shift, operand0=23
                        )
                    _broadcast_row0(e_max_row[0:1, 0:Ih], sc_tmp[0:GD, 0:Ih])
                    _build_rel_tile_from_row_s(sc_u8, sc_f32, sc_tmp, rel_sc, GD, RD, Ih, src_col_off=0, dst_col_off=sc0)
                for j in range(JD):
                    c = cb[dma_n % nbuf]
                    k = dma_n % nconv
                    dma_n += 1
                    for r in range(RD):
                        nisa.dma_copy(
                            dst=c[r * GD : (r + 1) * GD, 0:Hh],
                            src=dn_codes.ap(
                                pattern=[[32 * Hh, GD], [1, Hh]],
                                offset=(s * Ih + 32 * GD * b + JD * r + j) * Hh,
                                scalar_offset=cur,
                                indirect_dim=0,
                            ),
                            dge_mode=mode,
                            engine=engines[dma_n % 2],
                        )
                    cv.decode(f8_e4[k], c, H, rows=1)
                    for st in range(n_stripes_d):
                        wk = st % nconv
                        _apply_e5m2_scale(w_e5[wk], f8_e4[k], rel_sc, st * Ih, Ih, sc_col_off=st * Ih)
                        for q_loc in range(NQ):
                            kk = st * NQ + q_loc
                            bg = kk // QB
                            q = kk % QB
                            nisa.nc_matmul(
                                dst=ps_d[bg][q * CT : q * CT + block_t, 0:CT_N],
                                stationary=hT[0:P, b * JD + j, 0:block_t],
                                moving=w_e5[wk][0:P, q_loc * CT_N : (q_loc + 1) * CT_N],
                                tile_position=(0, q * CT),
                                tile_size=(P, CT),
                            )

        # ---- Fused epilogue: recover per-column FP32 scale BEFORE cross-core sendrecv
        half_q = HQ // 2
        for bg in range(N_BG):
            for q in range(QB):
                kk = bg * QB + q
                st_k = kk // NQ
                q_loc = kk % NQ
                c_local = (kk % half_q) * CT_N
                nisa.tensor_copy(
                    dst=g_row[0:1, 0:CT_N],
                    src=row_sc_d[st_k * 32 : st_k * 32 + 1, q_loc * CT_N : (q_loc + 1) * CT_N],
                )
                _broadcast_row0(g_row, g_tile)
                if (kk < half_q and s == 0) or (kk >= half_q and s == 1):
                    nisa.tensor_copy(
                        dst=y_own[0:block_t, c_local : c_local + CT_N],
                        src=ps_d[bg][q * CT : q * CT + block_t, 0:CT_N],
                    )
                    nisa.tensor_tensor(
                        dst=y_own[0:block_t, c_local : c_local + CT_N],
                        data1=y_own[0:block_t, c_local : c_local + CT_N],
                        data2=g_tile,
                        op=nl.multiply,
                    )
                else:
                    nisa.tensor_copy(
                        dst=y_oth[0:block_t, c_local : c_local + CT_N],
                        src=ps_d[bg][q * CT : q * CT + block_t, 0:CT_N],
                    )
                    nisa.tensor_tensor(
                        dst=y_oth[0:block_t, c_local : c_local + CT_N],
                        data1=y_oth[0:block_t, c_local : c_local + CT_N],
                        data2=g_tile,
                        op=nl.multiply,
                    )

        nisa.sendrecv(src=y_oth, dst=y_recv, send_to_rank=1 - s, recv_from_rank=1 - s, pipe_id=0)
        nisa.tensor_tensor(dst=y_own, data1=y_own, data2=y_recv, op=nl.add)
        nisa.activation_reduce(dst=y_recv, op=nl.square, data=y_own, reduce_op=nl.add, reduce_res=ss_own)
        nisa.sendrecv(src=ss_own, dst=ss_recv, send_to_rank=1 - s, recv_from_rank=1 - s, pipe_id=1)
        nisa.tensor_tensor(dst=ss_own, data1=ss_own, data2=ss_recv, op=nl.add)
        nisa.activation(dst=r_inv, op=nl.rsqrt, data=ss_own, scale=1.0 / H, bias=eps_sb)
        nisa.tensor_tensor(dst=r_inv, data1=r_inv, data2=aff_sb, op=nl.multiply)

        nisa.memset(y_recv, value=0.0)
        nisa.dma_copy(
            dst=y_recv[0:block_t, 0:Hh],
            src=out.ap(
                pattern=[[H, block_t], [1, Hh]],
                offset=s * Hh,
                vector_offset=tok_idx,
                indirect_dim=0,
            ),
            oob_mode=nisa.oob_mode.skip,
        )
        for q_h in range(half_q):
            c0 = q_h * CT_N
            nisa.dma_copy(
                dst=g_row[0:1, 0:CT_N],
                src=expert_norm.ap(
                    pattern=[[H, 1], [1, CT_N]],
                    offset=s * Hh + c0,
                    scalar_offset=cur,
                    indirect_dim=0,
                ),
                oob_mode=nisa.oob_mode.error,
            )
            _broadcast_row0(g_row, g_tile)
            nisa.scalar_tensor_tensor(
                dst=y_own[0:block_t, c0 : c0 + CT_N],
                data=y_own[0:block_t, c0 : c0 + CT_N],
                op0=nl.multiply,
                operand0=r_inv,
                op1=nl.multiply,
                operand1=g_tile,
            )
        nisa.tensor_tensor(dst=y_own, data1=y_own, data2=y_recv, op=nl.add)
        nisa.dma_copy(
            dst=out.ap(
                pattern=[[H, block_t], [1, Hh]],
                offset=s * Hh,
                vector_offset=tok_idx,
                indirect_dim=0,
            ),
            src=y_own[0:block_t, 0:Hh],
            oob_mode=nisa.oob_mode.skip,
        )

        nisa.core_barrier(out, (0, 1))
        nisa.tensor_scalar(dst=c_idx, data=c_idx, op0=nl.add, operand0=1)
        nisa.core_barrier(c_idx, (0, 1))

    nl.fori_loop(0, cnt, body)
    return out
