# SPDX-License-Identifier: Apache-2.0
"""Ergo MoE decode (TKG) with native MXFP4 experts.

The structure of ``moe_tkg.ergo_moe_tkg_ctl_kernel``: one loop over the busy experts,
tokens stationary in the PE array, four 32-column tiles side by side, each physical core
on its half of the intermediate dim. What changes is the weights: each tile arrives as
MXFP4 codes (4 bits per weight, ``mx4.py`` layout) plus the per-32 scales of its
super-tile, and becomes BF16 in SBUF (``mx4_convert``) right before its matmuls. Every
weight keeps its exact checkpoint value, so there is no per-column scale to apply after
the matmuls (the up scale of the FP8 kernel, the down scale its caller applies).

The contraction rows of a tile follow ``mx4.row_of`` (one block per partition), so the
tokens (up) and activations (down) are put in the same row order before their PE
transposes: copies into a scratch tile, then plain transposes (a matmul operand cannot be
read with two strided free dimensions on Trn2).
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

from .. import mx4
from . import mx4_convert as cv
from .moe_tkg import CT, CT_N, P, _transpose_tiles

UP_G = 4  # up tiles per code DMA (consecutive rows of one partition)
# SBUF bytes per partition this kernel may allocate (Trn2: 192 KiB). At T = 32 with the
# defaults it uses ~181 KiB, which compiled on Trn2 (14 Dec).
SBUF_BUDGET = 184 * 1024


def sbuf_bytes(T: int, H: int, Ih: int, E: int, nbuf: int, nconv: int) -> int:
    """SBUF bytes per partition ``ergo_moe_tkg_mx_kernel`` allocates."""
    _, _, JU, NSU = mx4.tiling(H)
    _, _, JD, _ = mx4.tiling(Ih)
    W = max(UP_G * Ih, H)
    return (2 * H + 2 * NSU * JU * T + 2 * H         # x, xT, transpose scratch
            + nbuf * W // 2 + nconv * 3 * W          # codes; FP8 + BF16 tiles
            + NSU * 3 * Ih + 3 * H                   # up / down scale tiles (E8M0 + BF16)
            + 6 * Ih + 2 * JD * T + 4 * H            # hpre, h, hT, y
            + 4 * E + 64)


def transpose_perm(dst, src, ident, K: int, T: int, perm):
    """``dst[p, b J + j, t] = src[t, mx4.row_of(K, b, j, p)]``.

    Copies put the rows in tile order in ``perm`` (``[T, >= K]``), then plain PE transposes
    (``moe_tkg._transpose_tiles``). Transposing strided column slices directly fails on Trn2:
    "RHS AP can only have one free dimension"."""
    Gs, R, J, NS = mx4.tiling(K)
    pp = perm.shape[1]
    for b in range(NS):
        for r in range(R):
            nisa.tensor_copy(dst=perm.ap(pattern=[[pp, T], [P, J], [1, Gs]], offset=b * J * P + r * Gs),
                             src=src.ap(pattern=[[K, T], [1, J], [mx4.MX_BLOCK, Gs]],
                                        offset=mx4.MX_BLOCK * Gs * b + J * r))
    _transpose_tiles(dst, perm, ident, NS * J, T)


@nki.jit
def ergo_moe_tkg_mx_kernel(x, ids, count, up_codes, up_sc, dn_codes, dn_sc, dge: str = "auto", nbuf: int = 4,
                           nconv: int = 2, scale_engine: str = "vector", vector_frac: float = 0.5):
    """Decode MoE over the busy experts, weights in MXFP4.

    Args:
        x: bf16 ``[T, H]``, T <= 32.
        ids, count: as ``ergo_moe_tkg_ctl_kernel`` (busy experts first, their number).
        up_codes: uint8 ``[E, 2, H, I / 4]``: per core s, ``mx4.pack_codes`` of its ``[H, I / 2]``
            slice of the up weight (``pack_experts``).
        up_sc: uint8 ``[E, 2, H / 32, I / 2]``: ``mx4.scales_t`` of the same slice.
        dn_codes: uint8 ``[E, I, H / 2]``: ``mx4.pack_codes`` of the down weight ``[I, H]``.
        dn_sc: uint8 ``[E, I / 32, H]``.
        dge: weight DMA descriptors, as ``ergo_moe_tkg_ctl_kernel``.
        nbuf: code buffers (code DMAs in flight); nconv: FP8 + BF16 tile sets.
        scale_engine: engine of the scale multiply: "vector", "gpsimd", or "split" (the
            first ``vector_frac`` of each row on the Vector Engine, the rest on GpSimd).

    Returns:
        fp32 ``[2, E, T, H]``: per physical core, the partial (over its half of I) of
        ``relu(x Wu)^2 Wd``; idle experts' entries are not written.
    """
    T, H = x.shape
    E, n_sh, _, Iq = up_codes.shape
    Ih = 2 * Iq
    s = nl.program_id(axis=0)
    NQ, HQ, QB = Ih // CT_N, H // CT_N, P // CT
    GU, RU, JU, NSU = mx4.tiling(H)
    GD, RD, JD, NSD = mx4.tiling(Ih)
    assert T <= CT and NQ <= QB and HQ % QB == 0 and JU % UP_G == 0 and NSD == 1
    sbuf = sbuf_bytes(T, H, Ih, E, nbuf, nconv)
    assert sbuf <= SBUF_BUDGET, f"~{sbuf // 1024} KiB of SBUF per partition: lower nbuf or nconv"
    W = max(UP_G * Ih, H)  # weights per partition in one tile set (an up group or a down row)
    bf = nl.bfloat16

    out = nl.ndarray((n_sh, E, T, H), dtype=nl.float32, buffer=nl.shared_hbm)
    mode = {"auto": nisa.dge_mode.unknown, "hw": nisa.dge_mode.hwdge, "hw2": nisa.dge_mode.hwdge}[dge]
    engines = [nisa.engine.sync, nisa.engine.scalar] if dge == "hw2" else [nisa.engine.unknown] * 2

    def scale_kw(n):
        if scale_engine == "split":
            return {"vector_cols": int(n * vector_frac) // 16 * 16}
        return {"engine": {"vector": nisa.engine.vector, "gpsimd": nisa.engine.gpsimd}[scale_engine]}

    x_sb = nl.ndarray((T, H), dtype=bf, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_sb, src=x)
    ident = nl.shared_identity_matrix(T, dtype=bf)
    xT = nl.ndarray((P, NSU * JU, T), dtype=bf, buffer=nl.sbuf)
    perm = nl.ndarray((T, H), dtype=bf, buffer=nl.sbuf)  # transpose scratch (tokens, then h)
    transpose_perm(xT, x_sb, ident, H, T, perm)

    ids_sb = nl.ndarray((1, E, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ids_sb, src=ids)
    cnt_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cnt_sb, src=count)
    cnt = nisa.register_alloc()
    nisa.register_load(cnt, cnt_sb[0:1, 0:1])
    cur = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)

    cb = [nl.ndarray((P, W // 2), dtype=nl.uint8, buffer=nl.sbuf) for _ in range(nbuf)]
    f8 = [nl.ndarray((P, W), dtype=nl.float8_e4m3, buffer=nl.sbuf) for _ in range(nconv)]
    wb = [nl.ndarray((P, W), dtype=bf, buffer=nl.sbuf) for _ in range(nconv)]
    su8 = [nl.ndarray((P, Ih), dtype=nl.uint8, buffer=nl.sbuf) for _ in range(NSU)]
    sup = [nl.ndarray((P, Ih), dtype=bf, buffer=nl.sbuf) for _ in range(NSU)]
    sd8 = nl.ndarray((P, H), dtype=nl.uint8, buffer=nl.sbuf)
    sdn = nl.ndarray((P, H), dtype=bf, buffer=nl.sbuf)
    hpre = nl.ndarray((T, Ih), dtype=nl.float32, buffer=nl.sbuf)
    h = nl.ndarray((T, Ih), dtype=bf, buffer=nl.sbuf)
    hT = nl.ndarray((P, JD, T), dtype=bf, buffer=nl.sbuf)
    y = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.sbuf)

    def body(i):
        nisa.tensor_copy(dst=cur, src=ids_sb.select(1, i))
        n = 0  # tile sets used so far (trace-time counter: buffer rotation)

        # ---- up: x [T, H] @ Wu[:, core half] -> [T, Ih]
        ps_up = nl.ndarray((P, CT_N), dtype=nl.float32, buffer=nl.psum)
        for b in range(NSU):
            for r in range(RU):
                nisa.dma_copy(dst=su8[b][r * GU:(r + 1) * GU, 0:Ih],
                              src=up_sc.ap(pattern=[[Ih, GU], [1, Ih]], offset=(s * (H // 32) + GU * b) * Ih,
                                           scalar_offset=cur, indirect_dim=0))
            cv.build_scale(sup[b], su8[b], P, Ih)
            for g in range(JU // UP_G):
                c, k = cb[n % nbuf], n % nconv
                n += 1
                for r in range(RU):
                    nisa.dma_copy(
                        dst=c.ap(pattern=[[W // 2, GU], [Iq, UP_G], [1, Iq]], offset=r * GU * (W // 2)),
                        src=up_codes.ap(pattern=[[32 * Iq, GU], [Iq, UP_G], [1, Iq]],
                                        offset=(s * H + 32 * GU * b + JU * r + g * UP_G) * Iq,
                                        scalar_offset=cur, indirect_dim=0),
                        dge_mode=mode, engine=engines[n % 2])
                cv.decode(f8[k], c, Ih, rows=UP_G)
                cv.apply_scale(wb[k], f8[k], sup[b], Ih, rows=UP_G, **scale_kw(Ih))
                for jj in range(UP_G):
                    t = b * JU + g * UP_G + jj
                    for q in range(NQ):
                        c0 = jj * Ih + q * CT_N
                        nisa.nc_matmul(dst=ps_up[q * CT:q * CT + T, 0:CT_N], stationary=xT[0:P, t, 0:T],
                                       moving=wb[k][0:P, c0:c0 + CT_N], tile_position=(0, q * CT),
                                       tile_size=(P, CT))
        for q in range(NQ):
            nisa.tensor_copy(dst=hpre[0:T, q * CT_N:(q + 1) * CT_N], src=ps_up[q * CT:q * CT + T, 0:CT_N])
        nisa.activation(dst=hpre, op=nl.relu, data=hpre)
        nisa.activation(dst=h, op=nl.square, data=hpre)
        transpose_perm(hT, h, ident, Ih, T, perm)

        # ---- down: h [T, Ih] @ Wd[core rows, :] -> [T, H]
        for r in range(RD):
            nisa.dma_copy(dst=sd8[r * GD:(r + 1) * GD, 0:H],
                          src=dn_sc.ap(pattern=[[H, GD], [1, H]], offset=s * (Ih // 32) * H,
                                       scalar_offset=cur, indirect_dim=0))
        cv.build_scale(sdn, sd8, P, H)
        ps_dn = [nl.ndarray((P, CT_N), dtype=nl.float32, buffer=nl.psum) for _ in range(HQ // QB)]
        for j in range(JD):
            c, k = cb[n % nbuf], n % nconv
            n += 1
            for r in range(RD):
                nisa.dma_copy(dst=c[r * GD:(r + 1) * GD, 0:H // 2],
                              src=dn_codes.ap(pattern=[[32 * (H // 2), GD], [1, H // 2]],
                                              offset=(s * Ih + JD * r + j) * (H // 2),
                                              scalar_offset=cur, indirect_dim=0),
                              dge_mode=mode, engine=engines[n % 2])
            cv.decode(f8[k], c, H, rows=1)
            cv.apply_scale(wb[k], f8[k], sdn, H, rows=1, **scale_kw(H))
            for kk in range(HQ):
                q = kk % QB
                nisa.nc_matmul(dst=ps_dn[kk // QB][q * CT:q * CT + T, 0:CT_N], stationary=hT[0:P, j, 0:T],
                               moving=wb[k][0:P, kk * CT_N:(kk + 1) * CT_N], tile_position=(0, q * CT),
                               tile_size=(P, CT))
        for kk in range(HQ):
            q = kk % QB
            nisa.tensor_copy(dst=y[0:T, kk * CT_N:(kk + 1) * CT_N], src=ps_dn[kk // QB][q * CT:q * CT + T, 0:CT_N])
        nisa.dma_copy(dst=out.ap(pattern=[[H, T], [1, H]], offset=s * E * T * H, scalar_offset=cur, indirect_dim=1),
                      src=y)

    nl.fori_loop(0, cnt, body)
    return out


def pack_experts(codes_up, sc_up, codes_dn, sc_dn, n_shards: int = 2):
    """Checkpoint-oriented experts -> the kernel's ``(up_codes, up_sc, dn_codes, dn_sc)``.

    Args:
        codes_up: uint8 ``[E, I, H]`` codes (``mx4.codes_from_checkpoint``); sc_up: ``[E, I, H / 32]``.
        codes_dn: uint8 ``[E, H, I]``; sc_dn: ``[E, H, I / 32]``.
    """
    E, I, H = codes_up.shape
    Ih = I // n_shards
    sc_up, sc_dn = mx4.safe_scales(sc_up, codes_up), mx4.safe_scales(sc_dn, codes_dn)
    up_kn = codes_up.transpose(1, 2).reshape(E, H, n_shards, Ih).permute(0, 2, 1, 3).contiguous()
    up_codes = mx4.pack_codes(up_kn)                                           # [E, 2, H, Ih / 2]
    up_sc = mx4.scales_t(sc_up).reshape(E, H // 32, n_shards, Ih).permute(0, 2, 1, 3).contiguous()
    dn_codes = mx4.pack_codes(codes_dn.transpose(1, 2).contiguous())           # [E, I, H / 2]
    dn_sc = mx4.scales_t(sc_dn)                                                # [E, I / 32, H]
    return up_codes, up_sc, dn_codes, dn_sc
