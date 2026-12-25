# SPDX-License-Identifier: Apache-2.0
"""Weight-Stationary Adaptive Mid-T MXFP4 MoE kernel for Amazon Ergo (LNC=2, T = 16..256).

Complements ``moe_tkg_mx_opt.py`` (1D Post-Matmul Block Scaling for T <= 8 and sparse
micro-chunks) by eliminating multi-chunk HBM weight re-reads when decode or speculative
verify batches route >= 5 tokens to a local expert (T = 16..32 skewed decode and
T = 33..256 DSpark verify steps).

Key design points (SA-2 & SA-3 compliant: 0 zeroed blocks, BF16 activations, FP32 sum):

- **Shared MXFP4 weights**: consumes the exact ``up_codes``, ``up_sc``, ``dn_codes``,
  ``dn_sc`` HBM tensors from ``mx4.py`` (0 extra HBM weight bytes).
- **In-kernel routing compaction**: compacts all ``E`` local experts' routed token
  indices and builds three flat expert/block schedules in two ``nisa.nonzero_with_count``
  instructions, eliminating external ``torch.argsort`` compaction subgraphs.
- **Weight-stationary adaptive per-expert dispatch (<= 1 weight read per expert for
  T <= 128)**:
  - ``n_e == 0``: skipped (0 HBM reads, 0 compute).
  - ``1 <= n_e <= 4`` (Loop 1): 1D block-diagonal Post-Matmul Block Scaling (``pm1d``,
    ``Tm = 4``), avoiding BF16 ``wb`` weight dequantization on lightly loaded experts.
  - ``5 <= n_e <= 32`` (Loop 2): weight-stationary ``B = 32`` direct BF16-dequant
    (``tile_size = (128, 32)`` 4-way PE column parallelism, persistent PSUM banks,
    ``HC = 2048`` down-projection, ScalarE scale conversion).
  - ``n_e > 32`` (Loop 3, emitted only for ``T > 32``): weight-stationary ``B = 64``
    (for ``33 <= T <= 64``, 2-way PE tiling) or ``B = 128`` (for ``65 <= T <= 256``,
    1 block for ``33..128`` tokens, 2 blocks for ``129..256`` tokens).
- **Zero-HBM-scratch LNC=2 fused epilogue**: cross-core ``nisa.sendrecv`` half-H
  reduction, per-expert FP32 RMSNorm, routing weight multiply, and FP32 accumulation
  into ``output [T, H]`` with ``oob_mode.skip`` for ``-1`` padding slots.
"""

from __future__ import annotations

import numpy as np
import nki
import nki.isa as nisa
import nki.language as nl

from .. import mx4
from . import mx4_convert as cv
from .moe_tkg import CT, CT_N, P, _transpose_tiles
from .moe_tkg_mx_opt import (
    BLK,
    N_ROW_TILES,
    QB,
    _broadcast_row0,
    _build_scale,
    _build_x_slot,
    _expand_scale_slice,
    _preload_dn_scales,
    _preload_up_scales,
    _reduce_quadrants_fp32,
)

PM_T = 4
MID_T_MIN = 16
MID_T_MAX = 256
SBUF_BUDGET = 184 * 1024


def _tier_geometry(T: int) -> tuple[int, int, int, int]:
    """Return ``(B_heavy, max_b, B_max, T_pad)`` for batch size ``T`` (``1 <= T <= 256``)."""
    assert 1 <= T <= MID_T_MAX, f"T={T} outside 1..{MID_T_MAX}"
    if T <= 32:
        return 0, 1, 32, 32
    if T <= 64:
        return 64, 1, 64, 64
    if T <= 128:
        return 128, 1, 128, 128
    return 128, 2, 128, 256


def mid_t_sbuf_bytes(
    T: int,
    H: int,
    Ih: int,
    E: int,
    nbuf: int = 4,
    nconv: int = 2,
    up_g: int = 4,
    dn_g: int = 4,
    hc: int = 2048,
    pm_max: int = PM_T,
) -> int:
    """Conservative zero-overlap SBUF bytes/partition allocated by ``ergo_moe_tkg_mx_mid_t_kernel``."""
    _, _, B_max, T_pad = _tier_geometry(T)
    Hh = H // 2
    hc_use = min(hc, H)
    hc_half = hc_use // 2
    _, _, ju, _ = mx4.tiling(H)
    _, _, jd, _ = mx4.tiling(Ih)
    up_g_eff = min(up_g, ju)
    dn_g_eff = min(dn_g, jd)
    W = max(up_g_eff * Ih, dn_g_eff * hc_use, H)

    NB_U, NB_D = H // P, Ih // P
    HQ = H // CT_N
    N_BG = HQ // QB
    N_BLK_U, N_BLK_D = H // BLK, Ih // BLK
    n_sg_u = max(1, N_BLK_U // min(CT, N_BLK_U))
    n_sg_d = max(1, N_BLK_D // min(CT, N_BLK_D))
    sc_w = max(n_sg_u * CT_N, n_sg_d * N_BG * CT_N)

    shared = (
        nbuf * (W // 2)                        # cb
        + nconv * W                            # f8
        + nconv * 2 * W                        # wb
        + 3 * max(Ih, hc_use)                  # su8 + sup (reused as sd8 + sdn)
        + 2 * H                                # block_x (B_max, H) bf16
        + 4 * Ih + 2 * Ih                      # hpre, h
        + 4 * Hh                               # y_own (B_max, Hh) fp32
        + 4 * 4 * hc_half                      # y_oth, y_recv, g_row, g_tile
        + 2 * P                                # perm (B_max, P) bf16
        + 2 * up_g_eff * B_max                 # xT_g
        + 2 * jd * B_max                       # hT
        + 4 * T_pad + 4 * (T_pad + 1)          # c_sb, nwc
        + 4 * (E * 4 + 32)                     # flags, sched, comb_blk, e_ids, e_mask, tok_idx, aff, ss, r_inv, eps
    )
    pm_only = 0
    if pm_max > 0:
        pm_only = (
            2 * NB_U * PM_T + 2 * NB_U * CT    # xT_pm, x_slot
            + 2 * NB_D * PM_T + 2 * NB_D * CT  # hT_pm, h_slot
            + 3 * sc_w + 2 * CT_N              # sc_u8_all, sc_bf_all, sc_exp
            + 2 * 4 * CT_N                     # acc_up, tmp_up
            + (N_BG + 1) * 4 * CT_N            # acc_dn, tmp_dn
        )
    return shared + pm_only


def _transpose_perm_tile_b(dst, src, perm, ident_b, B: int, K: int, Gs: int, R: int, J: int, b: int, j: int):
    """``dst[p, m] = src[m, mx4.row_of(K, b, j, p)]`` for ``src [B, K]`` bf16 (``B <= 128``)."""
    for r in range(R):
        nisa.tensor_copy(
            dst=perm[0:B, r * Gs : (r + 1) * Gs],
            src=src.ap(pattern=[[K, B], [BLK, Gs]], offset=BLK * Gs * b + J * r + j),
        )
    ps = nl.ndarray((P, B), dtype=src.dtype, buffer=nl.psum)
    nisa.nc_matmul(dst=ps, stationary=perm[0:B, 0:P], moving=ident_b, is_transpose=True)
    nisa.tensor_copy(dst=dst, src=ps)


@nki.jit
def ergo_moe_tkg_mx_mid_t_kernel(
    x,
    comb,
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
    dn_g: int = 4,
    hc: int = 2048,
    pm_max: int = PM_T,
    scalar_scale: bool = True,
):
    """Weight-stationary adaptive mid-T MXFP4 MoE kernel for ``1 <= T <= 256`` (LNC=2).

    Args:
        x: bf16 ``[T, H]`` input tokens.
        comb: fp32 ``[T, E]`` local-expert routing weights (0 where unrouted), ``1 <= E <= 8``.
        up_codes: uint8 ``[E, 2, H, I / 4]`` packed MXFP4 up-projection codes.
        up_sc: uint8 ``[E, 2, H / 32, I / 2]`` E8M0 up-projection scales.
        dn_codes: uint8 ``[E, I, H / 2]`` packed MXFP4 down-projection codes.
        dn_sc: uint8 ``[E, I / 32, H]`` E8M0 down-projection scales.
        expert_norm: fp32 ``[E, H]`` per-expert RMSNorm weights.
        eps: RMSNorm epsilon.
        dge: weight DMA descriptor mode (``"auto"``, ``"hw"``, or ``"hw2"``).
        nbuf: code DMA multi-buffer count (default ``4``).
        nconv: FP8/BF16 conversion buffer count (default ``2``).
        up_g: up-projection tiles per DMA/decode group (default ``4``).
        dn_g: down-projection tiles per DMA/decode group (default ``4``).
        hc: down-projection columns per chunk (default ``2048`` = 1024 lo + 1024 hi).
        pm_max: max routed tokens per expert for Loop 1 post-scale fast path (``4`` or ``0``).
        scalar_scale: offload E8M0->BF16 scale conversion to ScalarE (default ``True``).

    Returns:
        fp32 ``[T, H]``: sum over local experts of ``w * g_e * y / rms(y)``.
    """
    T, H = x.shape
    E, n_sh, _, Iq = up_codes.shape
    Ih = 2 * Iq
    Hh = H // 2
    s = nl.program_id(axis=0)
    assert n_sh == 2 and nl.num_programs(axes=0) == 2
    assert 1 <= T <= MID_T_MAX and 1 <= E <= 8 and comb.shape == (T, E)
    assert pm_max in (0, PM_T)

    B_heavy, max_b, B_max, T_pad = _tier_geometry(T)
    hc_use = min(hc, H)
    hc_half = hc_use // 2
    n_hc = H // hc_use
    n_hc_q = hc_half // CT_N
    NQ = Ih // CT_N
    HQ = H // CT_N
    half_q = HQ // 2
    NB_U = H // P
    NB_D = Ih // P
    N_BG = HQ // QB
    P_UP = NQ * CT
    N_BLK_U = H // BLK
    N_BLK_D = Ih // BLK

    GU, RU, JU, NSU = mx4.tiling(H)
    GD, RD, JD, NSD = mx4.tiling(Ih)
    up_g_eff = min(up_g, JU)
    dn_g_eff = min(dn_g, JD)
    assert H % hc_use == 0 and hc_half % CT_N == 0 and n_hc_q <= 2
    assert Ih % CT_N == 0 and NQ <= QB and HQ % QB == 0
    assert JU % up_g_eff == 0 and JD % dn_g_eff == 0 and NB_U % up_g_eff == 0
    assert mid_t_sbuf_bytes(T, H, Ih, E, nbuf, nconv, up_g, dn_g, hc, pm_max) <= SBUF_BUDGET

    bf = nl.bfloat16
    W = max(up_g_eff * Ih, dn_g_eff * hc_use, H)
    out = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.shared_hbm)
    mode = {"auto": nisa.dge_mode.unknown, "hw": nisa.dge_mode.hwdge, "hw2": nisa.dge_mode.hwdge}[dge]
    engines = [nisa.engine.sync, nisa.engine.scalar] if dge == "hw2" else [nisa.engine.unknown] * 2

    # ------------------------------------------------------------------
    # 1. In-kernel compaction & 3-tier flat schedule build
    # ------------------------------------------------------------------
    c_sb = nl.ndarray((P, T_pad), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(c_sb, value=0.0)
    for e in range(E):
        nisa.dma_copy(dst=c_sb[e * 16 : e * 16 + 1, 0:T], src=comb.ap(pattern=[[0, 1], [E, T]], offset=e))
    nwc = nl.ndarray((P, T_pad + 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.nonzero_with_count(dst=nwc, src=c_sb, index_offset=0, padding_val=-1)

    M = E * max_b
    row_w = B_heavy if max_b > 1 else T_pad
    idx_hbm_all = nl.ndarray((2, M, row_w), dtype=nl.int32, buffer=nl.shared_hbm)
    cnt_hbm_all = nl.ndarray((2, 1, E), dtype=nl.int32, buffer=nl.shared_hbm)
    idx_hbm = idx_hbm_all[s]
    cnt_hbm = cnt_hbm_all[s]
    for e in range(E):
        if max_b == 1:
            nisa.dma_copy(dst=idx_hbm[e : e + 1, 0:row_w], src=nwc[e * 16 : e * 16 + 1, 0:row_w])
        else:
            for b_i in range(max_b):
                nisa.dma_copy(
                    dst=idx_hbm[e * max_b + b_i : e * max_b + b_i + 1, 0:row_w],
                    src=nwc[e * 16 : e * 16 + 1, b_i * row_w : (b_i + 1) * row_w],
                )
        nisa.dma_copy(dst=cnt_hbm[0:1, e : e + 1], src=nwc[e * 16 : e * 16 + 1, T_pad : T_pad + 1])

    cnt_row = nl.ndarray((1, E), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cnt_row, src=cnt_hbm)
    cnt_f = nl.ndarray((1, E), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=cnt_f, src=cnt_row)

    # Place the 3 tier flag rows at partitions 0, 32, 64 (all in {0, 32, 64, 96} for Trn2
    # VectorE 1-partition alignment AND multiples of 16 for nonzero_with_count).
    flags = nl.ndarray((P, M), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(flags, value=0.0)
    t_a = nl.ndarray((1, E), dtype=nl.float32, buffer=nl.sbuf)
    t_b = nl.ndarray((1, E), dtype=nl.float32, buffer=nl.sbuf)
    if pm_max > 0:
        nisa.tensor_scalar(dst=t_a, data=cnt_f, op0=nl.greater_equal, operand0=1.0)
        nisa.tensor_scalar(dst=t_b, data=cnt_f, op0=nl.less_equal, operand0=float(pm_max))
        nisa.tensor_tensor(dst=flags[0:1, 0:E], data1=t_a, data2=t_b, op=nl.multiply)
        nisa.tensor_scalar(dst=t_a, data=cnt_f, op0=nl.greater, operand0=float(pm_max))
    else:
        nisa.tensor_scalar(dst=t_a, data=cnt_f, op0=nl.greater_equal, operand0=1.0)
    nisa.tensor_scalar(dst=t_b, data=cnt_f, op0=nl.less_equal, operand0=32.0)
    nisa.tensor_tensor(dst=flags[32:33, 0:E], data1=t_a, data2=t_b, op=nl.multiply)
    if B_heavy > 0:
        nisa.tensor_scalar(dst=t_a, data=cnt_f, op0=nl.greater, operand0=32.0)
        if max_b == 1:
            nisa.tensor_copy(dst=flags[64:65, 0:E], src=t_a)
        else:
            nisa.tensor_scalar(dst=t_b, data=cnt_f, op0=nl.greater, operand0=float(B_heavy))
            for e in range(E):
                nisa.tensor_copy(dst=flags[64:65, e * 2 : e * 2 + 1], src=t_a[0:1, e : e + 1])
                nisa.tensor_copy(dst=flags[64:65, e * 2 + 1 : e * 2 + 2], src=t_b[0:1, e : e + 1])

    sched = nl.ndarray((P, M + 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.nonzero_with_count(dst=sched, src=flags, index_offset=0, padding_val=-1)

    t1_hbm_all = nl.ndarray((2, M, 1), dtype=nl.int32, buffer=nl.shared_hbm)
    t2_hbm_all = nl.ndarray((2, M, 1), dtype=nl.int32, buffer=nl.shared_hbm)
    t3_hbm_all = nl.ndarray((2, M, 1), dtype=nl.int32, buffer=nl.shared_hbm)
    n_hbm_all = nl.ndarray((2, 3, 1), dtype=nl.int32, buffer=nl.shared_hbm)
    t1_hbm, t2_hbm, t3_hbm, n_hbm = t1_hbm_all[s], t2_hbm_all[s], t3_hbm_all[s], n_hbm_all[s]
    nisa.dma_copy(dst=t1_hbm.reshape((1, M))[0:1, 0:M], src=sched[0:1, 0:M])
    nisa.dma_copy(dst=t2_hbm.reshape((1, M))[0:1, 0:M], src=sched[32:33, 0:M])
    nisa.dma_copy(dst=t3_hbm.reshape((1, M))[0:1, 0:M], src=sched[64:65, 0:M])
    nisa.dma_copy(dst=n_hbm[0:1, 0:1], src=sched[0:1, M : M + 1])
    nisa.dma_copy(dst=n_hbm[1:2, 0:1], src=sched[32:33, M : M + 1])
    nisa.dma_copy(dst=n_hbm[2:3, 0:1], src=sched[64:65, M : M + 1])

    # Load all three trip counts via partition-0 bounce (Trn2 MLIR alignment requirement).
    cnt_p0 = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    r_n1 = nisa.register_alloc()
    nisa.dma_copy(dst=cnt_p0, src=n_hbm[0:1, 0:1])
    nisa.register_load(r_n1, cnt_p0[0:1, 0:1])
    r_n2 = nisa.register_alloc()
    nisa.dma_copy(dst=cnt_p0, src=n_hbm[1:2, 0:1])
    nisa.register_load(r_n2, cnt_p0[0:1, 0:1])
    r_n3 = nisa.register_alloc()
    if B_heavy > 0:
        nisa.dma_copy(dst=cnt_p0, src=n_hbm[2:3, 0:1])
        nisa.register_load(r_n3, cnt_p0[0:1, 0:1])

    # ------------------------------------------------------------------
    # 2. Shared SBUF pools across all flat loops
    # ------------------------------------------------------------------
    cb = [nl.ndarray((P, W // 2), dtype=nl.uint8, buffer=nl.sbuf) for _ in range(nbuf)]
    f8 = [nl.ndarray((P, W), dtype=nl.float8_e4m3, buffer=nl.sbuf) for _ in range(nconv)]
    wb = [nl.ndarray((P, W), dtype=bf, buffer=nl.sbuf) for _ in range(nconv)]
    su8 = nl.ndarray((P, max(Ih, hc_use)), dtype=nl.uint8, buffer=nl.sbuf)
    sup = nl.ndarray((P, max(Ih, hc_use)), dtype=bf, buffer=nl.sbuf)

    block_x = nl.ndarray((B_max, H), dtype=bf, buffer=nl.sbuf)
    perm = nl.ndarray((B_max, P), dtype=bf, buffer=nl.sbuf)
    xT_g = [nl.ndarray((P, B_max), dtype=bf, buffer=nl.sbuf) for _ in range(up_g_eff)]
    hpre = nl.ndarray((B_max, Ih), dtype=nl.float32, buffer=nl.sbuf)
    h = nl.ndarray((B_max, Ih), dtype=bf, buffer=nl.sbuf)
    hT = [nl.ndarray((P, B_max), dtype=bf, buffer=nl.sbuf) for _ in range(NSD * JD)]

    y_own = nl.ndarray((B_max, Hh), dtype=nl.float32, buffer=nl.sbuf)
    y_oth = nl.ndarray((B_max, hc_half), dtype=nl.float32, buffer=nl.sbuf)
    y_recv = nl.ndarray((B_max, hc_half), dtype=nl.float32, buffer=nl.sbuf)
    g_row = nl.ndarray((1, hc_half), dtype=nl.float32, buffer=nl.sbuf)
    g_tile = nl.ndarray((B_max, hc_half), dtype=nl.float32, buffer=nl.sbuf)

    tok_idx = nl.ndarray((B_max, 1), dtype=nl.int32, buffer=nl.sbuf)
    comb_blk = nl.ndarray((B_max, E), dtype=nl.float32, buffer=nl.sbuf)
    e_ids_hbm = nl.shared_constant(np.broadcast_to(np.arange(E, dtype=np.float32), (B_max, E)).copy())
    e_ids = nl.ndarray((B_max, E), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=e_ids, src=e_ids_hbm)
    e_mask = nl.ndarray((B_max, E), dtype=nl.float32, buffer=nl.sbuf)
    aff_sb = nl.ndarray((B_max, 1), dtype=nl.float32, buffer=nl.sbuf)
    ss_own = nl.ndarray((B_max, 1), dtype=nl.float32, buffer=nl.sbuf)
    ss_part = nl.ndarray((B_max, 1), dtype=nl.float32, buffer=nl.sbuf)
    ss_recv = nl.ndarray((B_max, 1), dtype=nl.float32, buffer=nl.sbuf)
    r_inv = nl.ndarray((B_max, 1), dtype=nl.float32, buffer=nl.sbuf)
    eps_sb = nl.ndarray((B_max, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(eps_sb, value=float(eps))

    c_idx = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    cur_blk = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    cur_e = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    cur_f = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    cur_b = nl.ndarray((B_max, 1), dtype=nl.float32, buffer=nl.sbuf)

    # Zero-initialize output using y_own in B_max-row stripes.
    nisa.memset(y_own, value=0.0)
    for r0 in range(0, T, B_max):
        nr = min(B_max, T - r0)
        nisa.dma_copy(dst=out[r0 : r0 + nr, s * Hh : (s + 1) * Hh], src=y_own[0:nr, 0:Hh])
    nisa.core_barrier(out, (0, 1))

    # ------------------------------------------------------------------
    # Shared helpers (capture outer SBUF pools; zero extra SBUF)
    # ------------------------------------------------------------------
    def _gather_inputs(B: int, row_sb, exp_sb):
        nisa.dma_copy(
            dst=tok_idx[0:B, 0:1],
            src=idx_hbm.ap(pattern=[[1, B], [1, 1]], offset=0, scalar_offset=row_sb, indirect_dim=0),
            oob_mode=nisa.oob_mode.error,
        )
        nisa.memset(block_x[0:B, 0:H], value=0.0)
        nisa.dma_copy(
            dst=block_x[0:B, 0:H],
            src=x.ap(pattern=[[H, B], [1, H]], vector_offset=tok_idx[0:B, 0:1], indirect_dim=0),
            oob_mode=nisa.oob_mode.skip,
        )
        nisa.memset(comb_blk[0:B, 0:E], value=0.0)
        nisa.dma_copy(
            dst=comb_blk[0:B, 0:E],
            src=comb.ap(pattern=[[E, B], [1, E]], vector_offset=tok_idx[0:B, 0:1], indirect_dim=0),
            oob_mode=nisa.oob_mode.skip,
        )
        nisa.tensor_copy(dst=cur_f, src=exp_sb)
        _broadcast_row0(cur_f, cur_b[0:B, 0:1])
        nisa.tensor_scalar(dst=e_mask[0:B, 0:E], data=e_ids[0:B, 0:E], op0=nl.equal, operand0=cur_b[0:B, 0:1])
        nisa.tensor_tensor(dst=comb_blk[0:B, 0:E], data1=comb_blk[0:B, 0:E], data2=e_mask[0:B, 0:E], op=nl.multiply)
        nisa.tensor_reduce(dst=aff_sb[0:B, 0:1], op=nl.add, data=comb_blk[0:B, 0:E], axis=1)

    def _fused_epilogue_accum(B: int, exp_sb):
        for hs in range(n_hc):
            c0 = hs * hc_half
            nisa.activation_reduce(
                dst=y_recv[0:B, 0:hc_half],
                op=nl.square,
                data=y_own[0:B, c0 : c0 + hc_half],
                reduce_op=nl.add,
                reduce_res=ss_own[0:B, 0:1] if hs == 0 else ss_part[0:B, 0:1],
            )
            if hs > 0:
                nisa.tensor_tensor(
                    dst=ss_own[0:B, 0:1],
                    data1=ss_own[0:B, 0:1],
                    data2=ss_part[0:B, 0:1],
                    op=nl.add,
                )
        nisa.sendrecv(src=ss_own[0:B, 0:1], dst=ss_recv[0:B, 0:1], send_to_rank=1 - s, recv_from_rank=1 - s, pipe_id=1)
        nisa.tensor_tensor(dst=ss_own[0:B, 0:1], data1=ss_own[0:B, 0:1], data2=ss_recv[0:B, 0:1], op=nl.add)
        nisa.activation(
            dst=r_inv[0:B, 0:1],
            op=nl.rsqrt,
            data=ss_own[0:B, 0:1],
            scale=1.0 / H,
            bias=eps_sb[0:B, 0:1],
        )
        nisa.tensor_tensor(dst=r_inv[0:B, 0:1], data1=r_inv[0:B, 0:1], data2=aff_sb[0:B, 0:1], op=nl.multiply)

        for hs in range(n_hc):
            c0 = hs * hc_half
            c_glob = s * Hh + c0
            nisa.dma_copy(
                dst=g_row[0:1, 0:hc_half],
                src=expert_norm.ap(
                    pattern=[[H, 1], [1, hc_half]],
                    offset=c_glob,
                    scalar_offset=exp_sb,
                    indirect_dim=0,
                ),
                oob_mode=nisa.oob_mode.error,
            )
            _broadcast_row0(g_row, g_tile[0:B, 0:hc_half])
            nisa.memset(y_recv[0:B, 0:hc_half], value=0.0)
            nisa.dma_copy(
                dst=y_recv[0:B, 0:hc_half],
                src=out.ap(
                    pattern=[[H, B], [1, hc_half]],
                    offset=c_glob,
                    vector_offset=tok_idx[0:B, 0:1],
                    indirect_dim=0,
                ),
                oob_mode=nisa.oob_mode.skip,
            )
            nisa.scalar_tensor_tensor(
                dst=y_own[0:B, c0 : c0 + hc_half],
                data=y_own[0:B, c0 : c0 + hc_half],
                op0=nl.multiply,
                operand0=r_inv[0:B, 0:1],
                op1=nl.multiply,
                operand1=g_tile[0:B, 0:hc_half],
            )
            nisa.tensor_tensor(
                dst=y_own[0:B, c0 : c0 + hc_half],
                data1=y_own[0:B, c0 : c0 + hc_half],
                data2=y_recv[0:B, 0:hc_half],
                op=nl.add,
            )
            nisa.dma_copy(
                dst=out.ap(
                    pattern=[[H, B], [1, hc_half]],
                    offset=c_glob,
                    vector_offset=tok_idx[0:B, 0:1],
                    indirect_dim=0,
                ),
                src=y_own[0:B, c0 : c0 + hc_half],
                oob_mode=nisa.oob_mode.skip,
            )
        nisa.core_barrier(out, (0, 1))

    def _run_ws_block(B: int, ident_b, exp_sb):
        """Weight-stationary direct BF16-dequant MXFP4 expert block (``B in {32, 64, 128}``)."""
        tiles_per_bank = P // B
        use_tile = B < P
        n_up_banks = (NQ + tiles_per_bank - 1) // tiles_per_bank
        n_dn_blocks = 2 * n_hc_q
        n_dn_banks = (n_dn_blocks + tiles_per_bank - 1) // tiles_per_bank

        # ---- Up projection (persistent PSUM banks across all NSU * JU tiles)
        ps_up = [nl.ndarray((P, CT_N), dtype=nl.float32, buffer=nl.psum) for _ in range(n_up_banks)]
        dma_n = 0
        for b in range(NSU):
            for r in range(RU):
                nisa.dma_copy(
                    dst=su8[r * GU : (r + 1) * GU, 0:Ih],
                    src=up_sc.ap(
                        pattern=[[Ih, GU], [1, Ih]],
                        offset=(s * (H // BLK) + GU * b) * Ih,
                        scalar_offset=exp_sb,
                        indirect_dim=0,
                    ),
                )
            _build_scale(sup, su8, P, Ih, scalar_scale=scalar_scale)
            for g in range(JU // up_g_eff):
                c = cb[dma_n % nbuf]
                k = dma_n % nconv
                dma_n += 1
                for r in range(RU):
                    nisa.dma_copy(
                        dst=c.ap(pattern=[[W // 2, GU], [Iq, up_g_eff], [1, Iq]], offset=r * GU * (W // 2)),
                        src=up_codes.ap(
                            pattern=[[32 * Iq, GU], [Iq, up_g_eff], [1, Iq]],
                            offset=(s * H + 32 * GU * b + JU * r + g * up_g_eff) * Iq,
                            scalar_offset=exp_sb,
                            indirect_dim=0,
                        ),
                        dge_mode=mode,
                        engine=engines[dma_n % 2],
                    )
                cv.decode(f8[k], c, Ih, rows=up_g_eff)
                cv.apply_scale(wb[k], f8[k], sup, Ih, rows=up_g_eff)
                for jj in range(up_g_eff):
                    _transpose_perm_tile_b(
                        xT_g[jj][0:P, 0:B],
                        block_x,
                        perm,
                        ident_b,
                        B,
                        H,
                        GU,
                        RU,
                        JU,
                        b,
                        g * up_g_eff + jj,
                    )
                for jj in range(up_g_eff):
                    for q in range(NQ):
                        c_off = jj * Ih + q * CT_N
                        bank = ps_up[q // tiles_per_bank]
                        p0 = (q % tiles_per_bank) * B
                        if use_tile:
                            nisa.nc_matmul(
                                dst=bank[p0 : p0 + B, 0:CT_N],
                                stationary=xT_g[jj][0:P, 0:B],
                                moving=wb[k][0:P, c_off : c_off + CT_N],
                                tile_position=(0, p0),
                                tile_size=(P, B),
                            )
                        else:
                            nisa.nc_matmul(
                                dst=bank[0:P, 0:CT_N],
                                stationary=xT_g[jj][0:P, 0:P],
                                moving=wb[k][0:P, c_off : c_off + CT_N],
                            )

        for q in range(NQ):
            bank = ps_up[q // tiles_per_bank]
            p0 = (q % tiles_per_bank) * B
            nisa.tensor_copy(dst=hpre[0:B, q * CT_N : (q + 1) * CT_N], src=bank[p0 : p0 + B, 0:CT_N])
        nisa.activation(dst=hpre[0:B, 0:Ih], op=nl.relu, data=hpre[0:B, 0:Ih])
        nisa.activation(dst=h[0:B, 0:Ih], op=nl.square, data=hpre[0:B, 0:Ih])
        for b in range(NSD):
            for j in range(JD):
                _transpose_perm_tile_b(
                    hT[b * JD + j][0:P, 0:B],
                    h,
                    perm,
                    ident_b,
                    B,
                    Ih,
                    GD,
                    RD,
                    JD,
                    b,
                    j,
                )

        # ---- Down projection (HC-chunked lo/hi paired with LNC=2 sendrecv)
        for hc_i in range(n_hc):
            c0 = hc_i * hc_half
            ps_dn = [nl.ndarray((P, CT_N), dtype=nl.float32, buffer=nl.psum) for _ in range(n_dn_banks)]
            for b in range(NSD):
                for r in range(RD):
                    nisa.dma_copy(
                        dst=su8[r * GD : (r + 1) * GD, 0:hc_half],
                        src=dn_sc.ap(
                            pattern=[[H, GD], [1, hc_half]],
                            offset=(s * (Ih // BLK) + GD * b) * H + c0,
                            scalar_offset=exp_sb,
                            indirect_dim=0,
                        ),
                    )
                    nisa.dma_copy(
                        dst=su8[r * GD : (r + 1) * GD, hc_half:hc_use],
                        src=dn_sc.ap(
                            pattern=[[H, GD], [1, hc_half]],
                            offset=(s * (Ih // BLK) + GD * b) * H + Hh + c0,
                            scalar_offset=exp_sb,
                            indirect_dim=0,
                        ),
                    )
                _build_scale(sup, su8, P, hc_use, scalar_scale=scalar_scale)
                for g in range(JD // dn_g_eff):
                    c = cb[dma_n % nbuf]
                    k = dma_n % nconv
                    dma_n += 1
                    for r in range(RD):
                        nisa.dma_copy(
                            dst=c.ap(
                                pattern=[[W // 2, GD], [hc_half, dn_g_eff], [1, hc_half]],
                                offset=r * GD * (W // 2),
                            ),
                            src=dn_codes.ap(
                                pattern=[[32 * Hh, GD], [Hh, dn_g_eff], [1, hc_half]],
                                offset=(s * Ih + 32 * GD * b + JD * r + g * dn_g_eff) * Hh + c0,
                                scalar_offset=exp_sb,
                                indirect_dim=0,
                            ),
                            dge_mode=mode,
                            engine=engines[dma_n % 2],
                        )
                    cv.decode(f8[k], c, hc_use, rows=dn_g_eff)
                    cv.apply_scale(wb[k], f8[k], sup, hc_use, rows=dn_g_eff)
                    for jj in range(dn_g_eff):
                        ti = b * JD + g * dn_g_eff + jj
                        for qb in range(n_dn_blocks):
                            w_off = jj * hc_use + qb * CT_N
                            bank = ps_dn[qb // tiles_per_bank]
                            p0 = (qb % tiles_per_bank) * B
                            if use_tile:
                                nisa.nc_matmul(
                                    dst=bank[p0 : p0 + B, 0:CT_N],
                                    stationary=hT[ti][0:P, 0:B],
                                    moving=wb[k][0:P, w_off : w_off + CT_N],
                                    tile_position=(0, p0),
                                    tile_size=(P, B),
                                )
                            else:
                                nisa.nc_matmul(
                                    dst=bank[0:P, 0:CT_N],
                                    stationary=hT[ti][0:P, 0:P],
                                    moving=wb[k][0:P, w_off : w_off + CT_N],
                                )
            for jq in range(n_hc_q):
                qb_own = (0 if s == 0 else n_hc_q) + jq
                qb_oth = (n_hc_q if s == 0 else 0) + jq
                b_own, p_own = ps_dn[qb_own // tiles_per_bank], (qb_own % tiles_per_bank) * B
                b_oth, p_oth = ps_dn[qb_oth // tiles_per_bank], (qb_oth % tiles_per_bank) * B
                nisa.tensor_copy(
                    dst=y_own[0:B, c0 + jq * CT_N : c0 + (jq + 1) * CT_N],
                    src=b_own[p_own : p_own + B, 0:CT_N],
                )
                nisa.tensor_copy(
                    dst=y_oth[0:B, jq * CT_N : (jq + 1) * CT_N],
                    src=b_oth[p_oth : p_oth + B, 0:CT_N],
                )
            nisa.sendrecv(
                src=y_oth[0:B, 0:hc_half],
                dst=y_recv[0:B, 0:hc_half],
                send_to_rank=1 - s,
                recv_from_rank=1 - s,
                pipe_id=0,
            )
            nisa.tensor_tensor(
                dst=y_own[0:B, c0 : c0 + hc_half],
                data1=y_own[0:B, c0 : c0 + hc_half],
                data2=y_recv[0:B, 0:hc_half],
                op=nl.add,
            )

        _fused_epilogue_accum(B, exp_sb)

    # ------------------------------------------------------------------
    # 3. Flat Loop 1: light experts (1 <= n_e <= 4) via 1D post-scale pm1d
    # ------------------------------------------------------------------
    if pm_max > 0:
        Tm = PM_T
        mu = min(CT // (N_ROW_TILES * Tm), NB_U)
        md = min(CT // (N_ROW_TILES * Tm), NB_D)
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
        SC_W = max(n_sg_u * CT_N, n_sg_d * N_BG * CT_N)

        ident_pm = nl.shared_identity_matrix(Tm, dtype=bf)
        xT_pm = nl.ndarray((P, NB_U, Tm), dtype=bf, buffer=nl.sbuf)
        x_slot = nl.ndarray((P, NB_U, CT), dtype=bf, buffer=nl.sbuf)
        hT_pm = nl.ndarray((P, NB_D, Tm), dtype=bf, buffer=nl.sbuf)
        h_slot = nl.ndarray((P, NB_D, CT), dtype=bf, buffer=nl.sbuf)
        sc_u8_all = nl.ndarray((P, SC_W), dtype=nl.uint8, buffer=nl.sbuf)
        nisa.memset(sc_u8_all, value=127)
        sc_bf_all = nl.ndarray((P, SC_W), dtype=bf, buffer=nl.sbuf)
        sc_exp = nl.ndarray((P, CT_N), dtype=bf, buffer=nl.sbuf)
        acc_up = nl.ndarray((P_UP, CT_N), dtype=nl.float32, buffer=nl.sbuf)
        tmp_up = nl.ndarray((P_UP, CT_N), dtype=nl.float32, buffer=nl.sbuf)
        acc_dn = [nl.ndarray((P, CT_N), dtype=nl.float32, buffer=nl.sbuf) for _ in range(N_BG)]
        tmp_dn = nl.ndarray((P, CT_N), dtype=nl.float32, buffer=nl.sbuf)

        nisa.memset(c_idx, value=0)

        def body_pm1d(_i):
            nisa.dma_copy(
                dst=cur_e.ap(pattern=[[1, 1], [1, 1]]),
                src=t1_hbm.ap(pattern=[[1, 1], [1, 1]], scalar_offset=c_idx, indirect_dim=0),
                oob_mode=nisa.oob_mode.error,
            )
            if max_b == 1:
                row_sb = cur_e
            else:
                nisa.tensor_scalar(dst=cur_blk, data=cur_e, op0=nl.left_shift, operand0=1)
                row_sb = cur_blk
            _gather_inputs(Tm, row_sb, cur_e)
            _transpose_tiles(xT_pm, block_x[0:Tm, 0:H], ident_pm, NB_U, Tm)
            _build_x_slot(x_slot, xT_pm, NB_U, Tm, mu)

            dma_n = 0
            conv_k = 0
            _preload_up_scales(
                sc_u8_all, sc_bf_all, up_sc, cur_e, s, N_BLK_U, Ih, NQ, blk_sg_u, n_sg_u, mode,
                scalar_scale=scalar_scale,
            )
            for grp in range(NB_U // mu):
                ps_u = nl.ndarray((P_UP, CT_N), dtype=nl.float32, buffer=nl.psum)
                for m in range(mu):
                    g = grp * mu + m
                    jj = g % up_g_eff
                    if jj == 0:
                        c = cb[dma_n % nbuf]
                        conv_k = dma_n % nconv
                        dma_n += 1
                        nisa.dma_copy(
                            dst=c.ap(pattern=[[W // 2, P], [Iq, up_g_eff], [1, Iq]], offset=0),
                            src=up_codes.ap(
                                pattern=[[Iq, P], [P * Iq, up_g_eff], [1, Iq]],
                                offset=(s * H + g * P) * Iq,
                                scalar_offset=cur_e,
                                indirect_dim=0,
                            ),
                            dge_mode=mode,
                            engine=engines[dma_n % 2],
                        )
                        cv.decode(f8[conv_k], c, Ih, rows=up_g_eff)
                    for q in range(NQ):
                        c0 = jj * Ih + q * CT_N
                        nisa.nc_matmul(
                            dst=ps_u[q * CT : (q + 1) * CT, 0:CT_N],
                            stationary=x_slot[0:P, g, 0:CT],
                            moving=f8[conv_k][0:P, c0 : c0 + CT_N],
                            tile_position=(0, q * CT),
                            tile_size=(P, CT),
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
            nisa.activation(dst=hpre[0:Tm, 0:Ih], op=nl.relu, data=hpre[0:Tm, 0:Ih])
            nisa.activation(dst=h[0:Tm, 0:Ih], op=nl.square, data=hpre[0:Tm, 0:Ih])
            _transpose_tiles(hT_pm, h[0:Tm, 0:Ih], ident_pm, NB_D, Tm)
            _build_x_slot(h_slot, hT_pm, NB_D, Tm, md)

            _preload_dn_scales(
                sc_u8_all, sc_bf_all, dn_sc, cur_e, s, N_BLK_D, H, N_BG, blk_sg_d, n_sg_d, mode,
                scalar_scale=scalar_scale,
            )
            for grp in range(NB_D // md):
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
                            scalar_offset=cur_e,
                            indirect_dim=0,
                        ),
                        dge_mode=mode,
                        engine=engines[dma_n % 2],
                    )
                    cv.decode(f8[k], c, H, rows=1)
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

            for bg in range(N_BG):
                _reduce_quadrants_fp32(acc_dn[bg], tmp_dn, dn_rows, Tm)

            for hs in range(n_hc):
                c0 = hs * hc_half
                for jq in range(n_hc_q):
                    kk_own = s * half_q + hs * n_hc_q + jq
                    kk_oth = (1 - s) * half_q + hs * n_hc_q + jq
                    nisa.tensor_copy(
                        dst=y_own[0:Tm, c0 + jq * CT_N : c0 + (jq + 1) * CT_N],
                        src=acc_dn[kk_own // QB][(kk_own % QB) * CT : (kk_own % QB) * CT + Tm, 0:CT_N],
                    )
                    nisa.tensor_copy(
                        dst=y_oth[0:Tm, jq * CT_N : (jq + 1) * CT_N],
                        src=acc_dn[kk_oth // QB][(kk_oth % QB) * CT : (kk_oth % QB) * CT + Tm, 0:CT_N],
                    )
                nisa.sendrecv(
                    src=y_oth[0:Tm, 0:hc_half],
                    dst=y_recv[0:Tm, 0:hc_half],
                    send_to_rank=1 - s,
                    recv_from_rank=1 - s,
                    pipe_id=0,
                )
                nisa.tensor_tensor(
                    dst=y_own[0:Tm, c0 : c0 + hc_half],
                    data1=y_own[0:Tm, c0 : c0 + hc_half],
                    data2=y_recv[0:Tm, 0:hc_half],
                    op=nl.add,
                )

            _fused_epilogue_accum(Tm, cur_e)
            nisa.tensor_scalar(dst=c_idx, data=c_idx, op0=nl.add, operand0=1)
            nisa.core_barrier(c_idx, (0, 1))

        nl.fori_loop(0, r_n1, body_pm1d)

    # ------------------------------------------------------------------
    # 4. Flat Loop 2: medium experts (5..32 tokens) via WS-B32
    # ------------------------------------------------------------------
    ident_32 = nl.shared_identity_matrix(CT, dtype=bf)
    nisa.memset(c_idx, value=0)

    def body_b32(_i):
        nisa.dma_copy(
            dst=cur_e.ap(pattern=[[1, 1], [1, 1]]),
            src=t2_hbm.ap(pattern=[[1, 1], [1, 1]], scalar_offset=c_idx, indirect_dim=0),
            oob_mode=nisa.oob_mode.error,
        )
        if max_b == 1:
            row_sb = cur_e
        else:
            nisa.tensor_scalar(dst=cur_blk, data=cur_e, op0=nl.left_shift, operand0=1)
            row_sb = cur_blk
        _gather_inputs(CT, row_sb, cur_e)
        _run_ws_block(CT, ident_32, cur_e)
        nisa.tensor_scalar(dst=c_idx, data=c_idx, op0=nl.add, operand0=1)
        nisa.core_barrier(c_idx, (0, 1))

    nl.fori_loop(0, r_n2, body_b32)

    # ------------------------------------------------------------------
    # 5. Flat Loop 3: heavy experts (> 32 tokens) via WS-B64 or WS-B128
    # ------------------------------------------------------------------
    if B_heavy > 0:
        ident_heavy = nl.shared_identity_matrix(B_heavy, dtype=bf)
        nisa.memset(c_idx, value=0)

        def body_bheavy(_i):
            nisa.dma_copy(
                dst=cur_blk.ap(pattern=[[1, 1], [1, 1]]),
                src=t3_hbm.ap(pattern=[[1, 1], [1, 1]], scalar_offset=c_idx, indirect_dim=0),
                oob_mode=nisa.oob_mode.error,
            )
            if max_b == 1:
                nisa.tensor_copy(dst=cur_e, src=cur_blk)
            else:
                nisa.tensor_scalar(dst=cur_e, data=cur_blk, op0=nl.right_shift, operand0=1)
            _gather_inputs(B_heavy, cur_blk, cur_e)
            _run_ws_block(B_heavy, ident_heavy, cur_e)
            nisa.tensor_scalar(dst=c_idx, data=c_idx, op0=nl.add, operand0=1)
            nisa.core_barrier(c_idx, (0, 1))

        nl.fori_loop(0, r_n3, body_bheavy)

    return out
