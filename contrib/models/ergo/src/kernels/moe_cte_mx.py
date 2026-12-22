# SPDX-License-Identifier: Apache-2.0
"""Ergo MoE prefill (CTE): block-sparse, dropless, native MXFP4 experts.

Self-contained kernel (no nkilib hooks) that shares the exact HBM weight and scale
tensors with ``moe_tkg_mx`` (``up_codes``, ``up_sc``, ``dn_codes``, ``dn_sc``) and
converts each MXFP4 tile to exact BF16 in SBUF via ``mx4_convert``.

A block holds up to ``B`` tokens routed to one local expert (``-1`` in padding slots).
The two physical cores of a logical NeuronCore (LNC=2) process each real block in
lockstep, skipping trailing empty blocks (``conditions`` is 1 for real blocks first,
0 after):

* Up projection: sharded over the intermediate dim ``I`` (core ``s`` takes half ``s``,
  ``Ih = I / 2``), followed by ``relu(x @ Wu)^2`` rounded to BF16 (matching decode).
* Down projection: processed in ``HC = 1024`` output-column chunks (one 512-column lo
  half at ``c0`` and its paired 512-column hi half at ``H / 2 + c0`` from ``mx4`` byte
  packing). Both cores compute partials over their half of ``I`` and reduce-scatter
  over ``B`` via ``nisa.sendrecv``, so core ``s`` owns the ``B / 2`` tokens of half ``s``.
* Epilogue: per-expert FP32 RMSNorm (``sum(y^2)`` accumulated while reducing the ``HC``
  chunks), scaling by ``expert_norm`` and routing affinity, and FP32 accumulation into
  ``shared_hbm`` ``output [T, H]`` with ``oob_mode.skip`` for ``-1`` slots.
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

from .. import mx4
from . import mx4_convert as cv

P = 128            # partitions / PE rows
CT_N = 512         # moving columns per matmul = one 2 KiB fp32 PSUM bank
HC = 2 * CT_N      # down-proj columns per chunk (512 lo + 512 hi = 1024)
UP_G = 4           # up tiles per code DMA / conversion group
DN_G = 4           # down tiles per code DMA / conversion group
NBUF = 2           # code DMA buffers (3 when B == 128)
NCONV = 2          # double-buffered f8 + wb tile sets (overlaps decode/scale with nc_matmul)
PS_CAP = 4         # max simultaneous live PSUM banks (of 8 on Trn2)
SBUF_BUDGET = 184 * 1024  # bytes per partition (Trn2 has 192 KiB)


def _div_ceil(a: int, b: int) -> int:
    return (a + b - 1) // b


def _max_blocks(T: int, B: int, E: int) -> int:
    total = T * E
    return min(_div_ceil(total - (E - 1), B) + E - 1, total)


def sbuf_bytes(
    T: int, H: int, I: int, B: int, E: int, cond_len: int | None = None, nconv: int = NCONV
) -> int:
    """Total SBUF bytes per partition allocated by ``ergo_moe_cte_mx_kernel`` (no overlap assumed)."""
    Ih = I // 2
    nb = B // P
    nbs = 1 if nb == 1 else nb // 2
    nbuf = 3 if nb == 1 else NBUF
    _, _, ju, _ = mx4.tiling(H)
    _, _, jd, _ = mx4.tiling(Ih)
    up_g = min(UP_G, ju)
    dn_g = min(DN_G, jd)
    W = max(up_g * Ih, dn_g * HC)
    clen = (_max_blocks(T, B, E) + 2) if cond_len is None else cond_len
    return (
        nb * 2 * H                    # block_x [nb x (P, H) bf16]
        + 2 * P                       # perm [(P, P) bf16]
        + nb * up_g * 2 * P           # xT_g [nb x up_g x (P, P) bf16]
        + Ih + 2 * Ih                 # su8, sup [(P, Ih) u8 + bf16]
        + nbuf * (W // 2)             # cb [nbuf x (P, W/2) u8]
        + nconv * (W + 2 * W)         # f8, wb [nconv x (P, W) fp8 + bf16]
        + nb * 4 * Ih                 # hpre [nb x (P, Ih) fp32]
        + nb * 2 * Ih                 # h [nb x (P, Ih) bf16]
        + nb * 2 * Ih                 # hT [nb x (Ih/P) x (P, P) bf16]
        + HC + 2 * HC                 # sd8, sdn [(P, HC) u8 + bf16]
        + 2 * 4 * HC                  # y_part [2 x (P, HC) fp32] (or y_part + y_send when nb==1)
        + 4 * HC                      # y_recv [(p_own, HC) fp32]
        + nbs * 4 * H                 # y_owned [nbs x (p_own, H) fp32]
        + 4 * HC                      # g_row [(1, HC) fp32]
        + 2 * P                       # shared identity matrix [(P, P) bf16]
        + 4 * (nb + 2 * nbs + 6)      # tok_idx, aff, ss, aff_raw, v_expert, addr, ss_tmp, r, eps_sb
        + 4 * (clen + 3)              # conditions_sbuf, cond_sbuf, block_idx, cur
    )


def _build_scale_scalar(dst, src, nparts: int, n: int):
    """Build BF16 ``2**(s - 121)`` on Scalar Engine ``(s * 128) + 768`` to offload VectorE."""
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


def _broadcast(src, dst):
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


def _transpose_perm_tile(dst, src, perm, ident, K: int, Gs: int, R: int, J: int, b: int, j: int):
    """``dst[p, m] = src[m, mx4.row_of(K, b, j, p)]`` for ``src [P, K]`` bf16.

    Copies into contiguous ``perm [P, P]`` first, then runs a plain PE transpose so the
    matmul operand has no strided free dimension.
    """
    for r in range(R):
        nisa.tensor_copy(
            dst=perm[0:P, r * Gs : (r + 1) * Gs],
            src=src.ap(pattern=[[K, P], [mx4.MX_BLOCK, Gs]], offset=mx4.MX_BLOCK * Gs * b + J * r + j),
        )
    tp_dtype = src.dtype if nisa.get_nc_version() >= nisa.nc_version.gen3 else nl.float32
    tp = nl.ndarray((P, P), dtype=tp_dtype, buffer=nl.psum)
    nisa.nc_matmul(dst=tp, stationary=perm, moving=ident, is_transpose=True)
    nisa.tensor_copy(dst=dst, src=tp)


@nki.jit
def ergo_moe_cte_mx_kernel(
    hidden_states,
    expert_affinities_masked,
    up_codes,
    up_sc,
    dn_codes,
    dn_sc,
    expert_norm,
    token_position_to_id,
    block_to_expert,
    conditions,
    block_size: int,
    eps: float = 1e-6,
):
    """Block-sparse prefill MoE over one core's ``E`` local MXFP4 experts (LNC=2).

    Args:
        hidden_states: bf16 ``[T, H]``.
        expert_affinities_masked: fp32 or bf16 ``[T * E, 1]``, affinity of token ``t``
            for local expert ``e`` at ``t * E + e`` (0 if not routed).
        up_codes: uint8 ``[E, 2, H, I / 4]`` (same tensor as ``ergo_moe_tkg_mx_kernel``).
        up_sc: uint8 ``[E, 2, H / 32, I / 2]``.
        dn_codes: uint8 ``[E, I, H / 2]``.
        dn_sc: uint8 ``[E, I / 32, H]``.
        expert_norm: fp32 ``[E, H]``, per-expert RMSNorm weights.
        token_position_to_id: int32 ``[N * B]``, ``-1`` for padding slots.
        block_to_expert: int32 ``[N]`` (or ``[N, 1]``).
        conditions: int32 ``[>= N]``, 1 for real blocks (first), 0 after.
        block_size: ``B``, a multiple of 256.
        eps: RMSNorm epsilon.

    Returns:
        fp32 ``[T, H]``: sum over local experts of ``w * g_e * y / rms(y)``.
    """
    T, H = hidden_states.shape
    E, n_sh, _, Iq = up_codes.shape
    Ih = 2 * Iq
    I = 2 * Ih
    Hh = H // 2
    B = block_size
    N = token_position_to_id.shape[0] // B
    cond_len = conditions.shape[0]
    s = nl.program_id(axis=0)
    assert n_sh == 2 and nl.num_programs(axes=0) == 2
    assert (B == P or B % (2 * P) == 0) and token_position_to_id.shape[0] == N * B
    assert H % HC == 0 and Ih % CT_N == 0
    nb = B // P
    half_tile = nb == 1  # B == 128: core s owns 64 rows [s*64 : (s+1)*64] of the single 128-row tile
    p_own = P // 2 if half_tile else P
    nbs = 1 if half_tile else nb // 2
    nbuf = 3 if half_tile else NBUF
    nconv = NCONV if sbuf_bytes(T, H, I, B, E, cond_len=cond_len, nconv=NCONV) <= SBUF_BUDGET else 1
    sbuf = sbuf_bytes(T, H, I, B, E, cond_len=cond_len, nconv=nconv)
    assert sbuf <= SBUF_BUDGET, f"~{sbuf // 1024} KiB SBUF/partition exceeds {SBUF_BUDGET // 1024} KiB"

    nq = Ih // CT_N
    hc_half = HC // 2  # == CT_N (512)
    n_hc = H // HC
    GU, RU, JU, NSU = mx4.tiling(H)
    GD, RD, JD, NSD = mx4.tiling(Ih)
    up_g = min(UP_G, JU)
    dn_g = min(DN_G, JD)
    assert JU % up_g == 0 and JD % dn_g == 0
    W = max(up_g * Ih, dn_g * HC)
    bf = nl.bfloat16
    up_vcols = (int(Ih * 0.3125) // 16) * 16
    dn_vcols = (int(HC * 0.3125) // 16) * 16

    tok_2d = token_position_to_id.reshape((N, B))
    blk_exp = block_to_expert.reshape((N, 1))
    aff_cols = expert_affinities_masked.shape[1]

    output = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.shared_hbm)

    # Pre-allocate SBUF workspaces once so footprint is bounded by sbuf_bytes.
    block_x = [nl.ndarray((P, H), dtype=bf, buffer=nl.sbuf) for _ in range(nb)]
    perm = nl.ndarray((P, P), dtype=bf, buffer=nl.sbuf)
    xT_g = [[nl.ndarray((P, P), dtype=bf, buffer=nl.sbuf) for _ in range(up_g)] for _ in range(nb)]
    su8 = nl.ndarray((P, Ih), dtype=nl.uint8, buffer=nl.sbuf)
    sup = nl.ndarray((P, Ih), dtype=bf, buffer=nl.sbuf)
    cb = [nl.ndarray((P, W // 2), dtype=nl.uint8, buffer=nl.sbuf) for _ in range(nbuf)]
    f8 = [nl.ndarray((P, W), dtype=nl.float8_e4m3, buffer=nl.sbuf) for _ in range(nconv)]
    wb = [nl.ndarray((P, W), dtype=bf, buffer=nl.sbuf) for _ in range(nconv)]
    hpre = [nl.ndarray((P, Ih), dtype=nl.float32, buffer=nl.sbuf) for _ in range(nb)]
    h = [nl.ndarray((P, Ih), dtype=bf, buffer=nl.sbuf) for _ in range(nb)]
    hT = [[nl.ndarray((P, P), dtype=bf, buffer=nl.sbuf) for _ in range(NSD * JD)] for _ in range(nb)]
    sd8 = nl.ndarray((P, HC), dtype=nl.uint8, buffer=nl.sbuf)
    sdn = nl.ndarray((P, HC), dtype=bf, buffer=nl.sbuf)
    if half_tile:
        y_full = nl.ndarray((P, HC), dtype=nl.float32, buffer=nl.sbuf)
        y_send = nl.ndarray((p_own, HC), dtype=nl.float32, buffer=nl.sbuf)
        y_keep = nl.ndarray((p_own, HC), dtype=nl.float32, buffer=nl.sbuf)
        y_part = [y_keep, y_send]
    else:
        y_part = [nl.ndarray((P, HC), dtype=nl.float32, buffer=nl.sbuf) for _ in range(2)]
    y_recv = nl.ndarray((p_own, HC), dtype=nl.float32, buffer=nl.sbuf)
    y_owned = [nl.ndarray((p_own, H), dtype=nl.float32, buffer=nl.sbuf) for _ in range(nbs)]
    g_row = nl.ndarray((1, HC), dtype=nl.float32, buffer=nl.sbuf)

    tok_idx = [nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf) for _ in range(nb)]
    tok_own = nl.ndarray((p_own, 1), dtype=nl.int32, buffer=nl.sbuf) if half_tile else None
    aff_raw = nl.ndarray((p_own, 1), dtype=expert_affinities_masked.dtype, buffer=nl.sbuf)
    aff = [nl.ndarray((p_own, 1), dtype=nl.float32, buffer=nl.sbuf) for _ in range(nbs)]
    v_expert = nl.ndarray((p_own, 1), dtype=nl.int32, buffer=nl.sbuf)
    addr = nl.ndarray((p_own, 1), dtype=nl.int32, buffer=nl.sbuf)
    ss = [nl.ndarray((p_own, 1), dtype=nl.float32, buffer=nl.sbuf) for _ in range(nbs)]
    ss_tmp = nl.ndarray((p_own, 1), dtype=nl.float32, buffer=nl.sbuf)
    r_inv = nl.ndarray((p_own, 1), dtype=nl.float32, buffer=nl.sbuf)
    eps_sb = nl.ndarray((p_own, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(eps_sb, value=float(eps))
    ident = nl.shared_identity_matrix(P, dtype=bf)

    # Zero-initialize output across the two cores (disjoint p_own-row stripes), then barrier.
    nisa.memset(y_owned[0], value=0.0)
    for tile_idx in range(_div_ceil(T, p_own)):
        if tile_idx % 2 == s:
            r0 = tile_idx * p_own
            nr = min(p_own, T - r0)
            nisa.dma_copy(dst=output[r0 : r0 + nr, 0:H], src=y_owned[0][0:nr, 0:H])
    nisa.core_barrier(output, (0, 1))

    # Count active blocks (real blocks are packed first in conditions).
    conditions_sbuf = nl.ndarray((1, cond_len), dtype=nl.int32, buffer=nl.sbuf)
    cond_sbuf = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=conditions_sbuf, src=conditions.reshape((1, cond_len)))
    if cond_len == 1:
        nisa.tensor_copy(dst=cond_sbuf, src=conditions_sbuf)
    else:
        nisa.tensor_reduce(dst=cond_sbuf, data=conditions_sbuf, op=nl.add, axis=1)
    cond_reg = nisa.register_alloc()
    nisa.register_load(cond_reg, cond_sbuf[0:1, 0:1])
    block_idx = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.memset(block_idx, value=0)
    cur = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)

    def _body(_i):
        nisa.dma_copy(
            dst=cur.ap(pattern=[[1, 1], [1, 1]]),
            src=blk_exp.ap(pattern=[[1, 1], [1, 1]], scalar_offset=block_idx, indirect_dim=0),
            oob_mode=nisa.oob_mode.error,
        )
        for bt in range(nb):
            nisa.dma_copy(
                dst=tok_idx[bt][0:P, 0:1],
                src=tok_2d.ap(
                    pattern=[[1, P], [1, 1]],
                    offset=P * bt,
                    scalar_offset=block_idx,
                    indirect_dim=0,
                ),
                oob_mode=nisa.oob_mode.error,
            )
            nisa.memset(dst=block_x[bt], value=0)
            nisa.dma_copy(
                dst=block_x[bt][0:P, 0:H],
                src=hidden_states.ap(
                    pattern=[[H, P], [1, H]],
                    offset=0,
                    vector_offset=tok_idx[bt],
                    indirect_dim=0,
                ),
                oob_mode=nisa.oob_mode.skip,
            )
        if half_tile:
            nisa.tensor_copy(dst=tok_own[0:p_own, 0:1], src=tok_idx[0][s * p_own : (s + 1) * p_own, 0:1])

        # ---- up: h = relu(x @ Wu[:, core half])^2 -> [B, Ih] bf16
        buf_i = 0
        for b in range(NSU):
            for r in range(RU):
                nisa.dma_copy(
                    dst=su8[r * GU : (r + 1) * GU, 0:Ih],
                    src=up_sc.ap(
                        pattern=[[Ih, GU], [1, Ih]],
                        offset=(s * (H // mx4.MX_BLOCK) + GU * b) * Ih,
                        scalar_offset=cur,
                        indirect_dim=0,
                    ),
                )
            _build_scale_scalar(sup, su8, P, Ih)
            for g in range(JU // up_g):
                c = cb[buf_i % nbuf]
                ck = buf_i % nconv
                buf_i += 1
                for r in range(RU):
                    nisa.dma_copy(
                        dst=c.ap(pattern=[[W // 2, GU], [Iq, up_g], [1, Iq]], offset=r * GU * (W // 2)),
                        src=up_codes.ap(
                            pattern=[[32 * Iq, GU], [Iq, up_g], [1, Iq]],
                            offset=(s * H + 32 * GU * b + JU * r + g * up_g) * Iq,
                            scalar_offset=cur,
                            indirect_dim=0,
                        ),
                    )
                cv.decode(f8[ck], c, Ih, rows=up_g)
                cv.apply_scale(wb[ck], f8[ck], sup, Ih, rows=up_g, vector_cols=up_vcols)
                for bt in range(nb):
                    for jj in range(up_g):
                        _transpose_perm_tile(
                            xT_g[bt][jj], block_x[bt], perm, ident, H, GU, RU, JU, b, g * up_g + jj
                        )
                first_chunk = (b == 0) and (g == 0)
                for q0 in range(0, nq, PS_CAP):
                    nq_cur = min(PS_CAP, nq - q0)
                    for bt in range(nb):
                        ps_up = [nl.ndarray((P, CT_N), dtype=nl.float32, buffer=nl.psum) for _ in range(nq_cur)]
                        for jj in range(up_g):
                            for qq in range(nq_cur):
                                c_off = jj * Ih + (q0 + qq) * CT_N
                                nisa.nc_matmul(
                                    dst=ps_up[qq],
                                    stationary=xT_g[bt][jj],
                                    moving=wb[ck][0:P, c_off : c_off + CT_N],
                                )
                        for qq in range(nq_cur):
                            q = q0 + qq
                            dst_slice = hpre[bt][0:P, q * CT_N : (q + 1) * CT_N]
                            if first_chunk:
                                nisa.tensor_copy(dst=dst_slice, src=ps_up[qq])
                            else:
                                nisa.tensor_tensor(dst=dst_slice, data1=ps_up[qq], data2=dst_slice, op=nl.add)

        for bt in range(nb):
            nisa.activation(dst=hpre[bt], op=nl.relu, data=hpre[bt])
            nisa.activation(dst=h[bt], op=nl.square, data=hpre[bt])
            for b in range(NSD):
                for j in range(JD):
                    _transpose_perm_tile(hT[bt][b * JD + j], h[bt], perm, ident, Ih, GD, RD, JD, b, j)

        # ---- down: h @ Wd[core rows, :] -> reduce-scatter over B into y_owned (fp32)
        for hc in range(n_hc):
            c0 = hc * hc_half
            for bs in range(nbs):
                if half_tile:
                    ps_lo_0 = nl.ndarray((P, CT_N), dtype=nl.float32, buffer=nl.psum)
                    ps_hi_0 = nl.ndarray((P, CT_N), dtype=nl.float32, buffer=nl.psum)
                else:
                    t0, t1 = bs, nbs + bs
                    ps_lo = [nl.ndarray((P, CT_N), dtype=nl.float32, buffer=nl.psum) for _ in range(2)]
                    ps_hi = [nl.ndarray((P, CT_N), dtype=nl.float32, buffer=nl.psum) for _ in range(2)]
                for b in range(NSD):
                    for r in range(RD):
                        nisa.dma_copy(
                            dst=sd8[r * GD : (r + 1) * GD, 0:hc_half],
                            src=dn_sc.ap(
                                pattern=[[H, GD], [1, hc_half]],
                                offset=(s * (Ih // mx4.MX_BLOCK) + GD * b) * H + c0,
                                scalar_offset=cur,
                                indirect_dim=0,
                            ),
                        )
                        nisa.dma_copy(
                            dst=sd8[r * GD : (r + 1) * GD, hc_half:HC],
                            src=dn_sc.ap(
                                pattern=[[H, GD], [1, hc_half]],
                                offset=(s * (Ih // mx4.MX_BLOCK) + GD * b) * H + Hh + c0,
                                scalar_offset=cur,
                                indirect_dim=0,
                            ),
                        )
                    _build_scale_scalar(sdn, sd8, P, HC)
                    for g in range(JD // dn_g):
                        c = cb[buf_i % nbuf]
                        ck = buf_i % nconv
                        buf_i += 1
                        for r in range(RD):
                            nisa.dma_copy(
                                dst=c.ap(
                                    pattern=[[W // 2, GD], [hc_half, dn_g], [1, hc_half]],
                                    offset=r * GD * (W // 2),
                                ),
                                src=dn_codes.ap(
                                    pattern=[[32 * Hh, GD], [Hh, dn_g], [1, hc_half]],
                                    offset=(s * Ih + 32 * GD * b + JD * r + g * dn_g) * Hh + c0,
                                    scalar_offset=cur,
                                    indirect_dim=0,
                                ),
                            )
                        cv.decode(f8[ck], c, HC, rows=dn_g)
                        cv.apply_scale(wb[ck], f8[ck], sdn, HC, rows=dn_g, vector_cols=dn_vcols)
                        for jj in range(dn_g):
                            ti = b * JD + g * dn_g + jj
                            w_lo = wb[ck][0:P, jj * HC : jj * HC + hc_half]
                            w_hi = wb[ck][0:P, jj * HC + hc_half : jj * HC + HC]
                            if half_tile:
                                nisa.nc_matmul(dst=ps_lo_0, stationary=hT[0][ti], moving=w_lo)
                                nisa.nc_matmul(dst=ps_hi_0, stationary=hT[0][ti], moving=w_hi)
                            else:
                                nisa.nc_matmul(dst=ps_lo[0], stationary=hT[t0][ti], moving=w_lo)
                                nisa.nc_matmul(dst=ps_hi[0], stationary=hT[t0][ti], moving=w_hi)
                                nisa.nc_matmul(dst=ps_lo[1], stationary=hT[t1][ti], moving=w_lo)
                                nisa.nc_matmul(dst=ps_hi[1], stationary=hT[t1][ti], moving=w_hi)

                if half_tile:
                    nisa.tensor_copy(dst=y_full[0:P, 0:hc_half], src=ps_lo_0)
                    nisa.tensor_copy(dst=y_full[0:P, hc_half:HC], src=ps_hi_0)
                    nisa.tensor_copy(dst=y_keep[0:p_own, 0:HC], src=y_full[s * p_own : (s + 1) * p_own, 0:HC])
                    nisa.tensor_copy(
                        dst=y_send[0:p_own, 0:HC], src=y_full[(1 - s) * p_own : (2 - s) * p_own, 0:HC]
                    )
                    nisa.sendrecv(
                        src=y_send,
                        dst=y_recv,
                        send_to_rank=1 - s,
                        recv_from_rank=1 - s,
                        pipe_id=0,
                    )
                    keep = y_keep
                else:
                    nisa.tensor_copy(dst=y_part[0][0:P, 0:hc_half], src=ps_lo[0])
                    nisa.tensor_copy(dst=y_part[0][0:P, hc_half:HC], src=ps_hi[0])
                    nisa.tensor_copy(dst=y_part[1][0:P, 0:hc_half], src=ps_lo[1])
                    nisa.tensor_copy(dst=y_part[1][0:P, hc_half:HC], src=ps_hi[1])
                    nisa.sendrecv(
                        src=y_part[1 - s],
                        dst=y_recv,
                        send_to_rank=1 - s,
                        recv_from_rank=1 - s,
                        pipe_id=0,
                    )
                    keep = y_part[s]
                nisa.tensor_tensor(dst=keep, data1=keep, data2=y_recv, op=nl.add)
                nisa.tensor_copy(dst=y_owned[bs][0:p_own, c0 : c0 + hc_half], src=keep[0:p_own, 0:hc_half])
                nisa.tensor_copy(
                    dst=y_owned[bs][0:p_own, Hh + c0 : Hh + c0 + hc_half], src=keep[0:p_own, hc_half:HC]
                )
                nisa.activation_reduce(dst=y_recv, op=nl.square, data=keep, reduce_op=nl.add, reduce_res=ss_tmp)
                if hc == 0:
                    nisa.tensor_copy(dst=ss[bs], src=ss_tmp)
                else:
                    nisa.tensor_tensor(dst=ss[bs], data1=ss[bs], data2=ss_tmp, op=nl.add)

        # ---- affinities for this core's owned token tiles
        _broadcast(cur, v_expert)
        for bs in range(nbs):
            tok_cur = tok_own if half_tile else tok_idx[s * nbs + bs]
            nisa.tensor_scalar(dst=addr, data=tok_cur, op0=nl.multiply, operand0=E)
            nisa.tensor_tensor(dst=addr, data1=addr, data2=v_expert, op=nl.add)
            nisa.tensor_scalar(dst=addr, data=addr, op0=nl.maximum, operand0=-1)
            nisa.memset(dst=aff_raw, value=0)
            nisa.dma_copy(
                dst=aff_raw[0:p_own, 0:1],
                src=expert_affinities_masked.ap(
                    pattern=[[aff_cols, p_own], [1, 1]],
                    offset=0,
                    vector_offset=addr,
                    indirect_dim=0,
                ),
                oob_mode=nisa.oob_mode.skip,
            )
            nisa.tensor_copy(dst=aff[bs], src=aff_raw)

        # ---- RMSNorm, routing weight, and FP32 accumulate into shared_hbm output
        g_tile = y_part[0]
        old_tile = y_recv
        for bs in range(nbs):
            tok_cur = tok_own if half_tile else tok_idx[s * nbs + bs]
            nisa.activation(dst=r_inv, op=nl.rsqrt, data=ss[bs], scale=1.0 / H, bias=eps_sb)
            nisa.tensor_tensor(dst=r_inv, data1=r_inv, data2=aff[bs], op=nl.multiply)
            for e_idx in range(n_hc):
                e0 = e_idx * HC
                nisa.dma_copy(
                    dst=g_row[0:1, 0:HC],
                    src=expert_norm.ap(
                        pattern=[[H, 1], [1, HC]],
                        offset=e0,
                        scalar_offset=cur,
                        indirect_dim=0,
                    ),
                    oob_mode=nisa.oob_mode.error,
                )
                _broadcast(g_row, g_tile)
                nisa.memset(dst=old_tile, value=0.0)
                nisa.dma_copy(
                    dst=old_tile[0:p_own, 0:HC],
                    src=output.ap(
                        pattern=[[H, p_own], [1, HC]],
                        offset=e0,
                        vector_offset=tok_cur,
                        indirect_dim=0,
                    ),
                    oob_mode=nisa.oob_mode.skip,
                )
                nisa.scalar_tensor_tensor(
                    dst=g_tile,
                    data=y_owned[bs][0:p_own, e0 : e0 + HC],
                    op0=nl.multiply,
                    operand0=r_inv,
                    op1=nl.multiply,
                    operand1=g_tile,
                )
                nisa.tensor_tensor(dst=g_tile, data1=g_tile, data2=old_tile, op=nl.add)
                nisa.dma_copy(
                    dst=output.ap(
                        pattern=[[H, p_own], [1, HC]],
                        offset=e0,
                        vector_offset=tok_cur,
                        indirect_dim=0,
                    ),
                    src=g_tile[0:p_own, 0:HC],
                    oob_mode=nisa.oob_mode.skip,
                )

        nisa.core_barrier(output, (0, 1))
        nisa.tensor_scalar(dst=block_idx, data=block_idx, op0=nl.add, operand0=1)
        nisa.core_barrier(block_idx, (0, 1))

    nl.fori_loop(0, cond_reg, _body)
    return output
