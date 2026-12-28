# SPDX-License-Identifier: Apache-2.0
"""Adaptive weight-stationary Ergo MoE prefill (CTE): dropless FP8 (E5M2/E4M3) routed experts.

Self-contained NKI LNC=2 kernel (no nkilib hooks) that shares the exact existing FP8 HBM
weight and scale tensors with ``moe_tkg`` / ``moe_cte`` (``up_weight``, ``up_scale``,
``down_weight``, ``down_scale``, ``expert_norm``), runs lossless BF16 activation x FP8 weight
Tensor Engine matmuls, and accumulates expert outputs in FP32 (SemiAnalysis SA-3 compliant).

Key optimizations over fixed-block ``moe_cte.py`` (``B=256`` or ``B=128``):

1. **Adaptive weight-stationary multi-block schedule (``B = 128 / 256 / 512``):**
   - Each expert's ``cnt`` routed tokens are decomposed into ``512``-token, ``256``-token,
     and ``128``-token blocks (``1..128 -> B=128``, ``129..256 -> B=256``,
     ``257..512 -> B=512``, ``>512 -> 512`` chunks plus exact remainder).
   - Eliminates both failure modes of fixed block sizes on ``TP=64``: light experts
     (``<= 128`` tokens) run a single 128-row tile without 2nd-tile padding waste, while hot
     straggler-rank experts (``257..2048`` tokens) amortize the 67.1 MB FP8 expert weight load
     across 4 tiles (``2x`` fewer weight reloads than ``B=256``, ``4x`` fewer than fixed ``B=128``).
   - ``B=128`` uses H-sharded epilogue (``hc=2048``, persistent Up PSUM, full-row gather);
     ``B=256`` uses B-sharded epilogue (``hc=2048``, 8 persistent Down PSUM banks, full-row
     gather, zero sum-of-squares cross-core exchange); ``B=512`` uses B-sharded epilogue
     (``hc=1024``, 8 persistent Down PSUM banks, half-H streaming gather).
2. **In-kernel ``nisa.nonzero_with_count`` compaction + 3 flat top-level block loops:**
   - Removes external ``NF.build_blockwise_mapping`` across all 63 MoE layers.
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

from .moe_tkg import expert_fp8_dtype

P = 128            # partitions / PE rows
CT_N = 512         # moving columns per matmul = one 2 KiB fp32 PSUM bank
LANES = 16         # nonzero_with_count operates on partitions 0, 16, 32, ..., 112
UP_G = 4           # up tiles per FP8 DMA group
DN_G = 4           # down tiles per FP8 DMA group
SBUF_BUDGET = 190 * 1024  # conservative check against Trn2 192 KiB/partition SBUF


def _div_ceil(a: int, b: int) -> int:
    return (a + b - 1) // b


def fp8_cte_opt_sbuf_bytes(
    T: int,
    H: int,
    I: int,
    E: int,
    hc_b128: int = 2048,
    hc_b256: int = 2048,
    hc_b512: int = 1024,
    nbuf: int = 2,
    up_g: int = UP_G,
    dn_g: int = DN_G,
    max_block_tiles: int = 4,
) -> int:
    """Upper-bound live SBUF bytes/partition of ``ergo_moe_cte_fp8_opt_kernel``."""
    del E
    Ih = I // 2
    Hh = H // 2
    max_t_tiles = max(1, _div_ceil(T, P))
    use_b512 = (max_block_tiles >= 4) and (max_t_tiles >= 3)
    use_b256 = (max_block_tiles >= 2) and (max_t_tiles >= 2)
    max_nb = 4 if use_b512 else (2 if use_b256 else 1)

    hc128 = hc_b128 if (H % hc_b128 == 0 and hc_b128 % (2 * CT_N) == 0) else 2 * CT_N
    hc256 = hc_b256 if (H % hc_b256 == 0 and hc_b256 % (2 * CT_N) == 0) else 2 * CT_N
    hc512 = hc_b512 if (H % hc_b512 == 0 and hc_b512 % (2 * CT_N) == 0) else 2 * CT_N

    H_su = Hh if (Hh % P == 0) else H
    HT_su = H_su // P
    IT = Ih // P
    ug = min(up_g, HT_su)
    while ug > 1 and HT_su % ug != 0:
        ug //= 2
    dg = min(dn_g, IT)
    while dg > 1 and IT % dg != 0:
        dg //= 2

    hcs = [hc128]
    if use_b256:
        hcs.append(hc256)
    if use_b512:
        hcs.append(hc512)
    max_hc = max(hcs)

    fp32_pool_w = max(T, (max_nb // 2) * H if max_nb >= 2 else Hh, max_nb * Ih)
    b256_in_pool = use_b256 and (H + 3 * hc256 <= fp32_pool_w)
    bf16_pool_w = max(
        max_nb * H_su,
        (2 * H) if use_b256 else H,
        (max_nb + 1) * Ih,
    )
    ep_w = min(1024, Hh)
    y_part_w = max(
        ep_w,
        hc128 // 2,
        0 if b256_in_pool else (hc256 if use_b256 else 0),
        hc512 if use_b512 else 0,
    )
    g_row_w = max(ep_w, hc128 // 2)
    w_buf_cols = max(ug * Ih, dg * max_hc)
    scale_fp32_w = max(Ih, max_hc)

    return (
        4 * fp32_pool_w                 # fp32_pool (w_nz / hpre / y_owned [+ B256 y_part/recv])
        + 2 * bf16_pool_w               # bf16_pool (block_x / block_x_half / hT + h_tmp)
        + nbuf * w_buf_cols             # FP8 weight ring buffer (1 B/elem!)
        + 4 * scale_fp32_w              # up_scale_sb / down_scale_sb (disjoint lifetimes)
        + 2 * P                         # xT transpose scratch
        + 3 * 4 * y_part_w              # y_part[0], y_part[1], y_recv
        + 4 * g_row_w                   # g_row
        + 4 * (T + 1)                   # pos_nz (prologue only, conservatively included)
        + 4 * (max_nb * 3 + 20)         # tok_idx, aff, ss, worklist scalars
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


@nki.jit
def ergo_moe_cte_fp8_opt_kernel(
    hidden_states,
    comb,
    up_weight,
    up_scale,
    down_weight,
    down_scale,
    expert_norm,
    eps: float = 1e-12,
    hc_b128: int = 2048,
    hc_b256: int = 2048,
    hc_b512: int = 1024,
    nbuf: int = 2,
    up_g: int = UP_G,
    dn_g: int = DN_G,
    dge: str = "auto",
    max_block_tiles: int = 4,
):
    """Adaptive weight-stationary prefill MoE over one core's ``E`` local FP8 experts (LNC=2).

    Args:
        hidden_states: bf16 ``[T, H]``.
        comb: fp32 or bf16 ``[T, E]``, routing weight of token ``t`` for local expert ``e``
            (0 if not routed or padded).
        up_weight: fp8 (e5m2 or e4m3) ``[E, H, I]``.
        up_scale: fp32 ``[E, I]``.
        down_weight: fp8 (matching ``up_weight``) ``[E, I, H]``.
        down_scale: fp32 ``[E, H]``.
        expert_norm: fp32 ``[E, H]``.
        eps: RMSNorm epsilon.
        hc_b128, hc_b256, hc_b512: down-proj column chunk width for B=128 / 256 / 512 blocks.
        nbuf: FP8 weight DMA ring buffer count.
        up_g, dn_g: tiles per FP8 weight DMA group.
        dge: ``"auto"``, ``"hw"``, or ``"hw2"``.
        max_block_tiles: maximum block size in 128-token tiles (``4`` = 128/256/512,
            ``2`` = 128/256, ``1`` = 128 only).

    Returns:
        fp32 ``[T, H]``: sum over local experts of ``w * g_e * y / rms(y)``.
    """
    T, H = hidden_states.shape
    E, H_w, I = up_weight.shape
    assert H_w == H and comb.shape[0] == T and comb.shape[1] == E
    assert nl.num_programs(axes=0) == 2
    s = nl.program_id(axis=0)
    Ih = I // 2
    Hh = H // 2
    assert I % (2 * CT_N) == 0 and H % (2 * CT_N) == 0
    assert max_block_tiles in (1, 2, 4)

    f8 = expert_fp8_dtype(up_weight)
    assert expert_fp8_dtype(down_weight) == f8, "up and down weights must share one FP8 format"
    up_w = up_weight.view(f8)
    dn_w = down_weight.view(f8)

    max_t_tiles = max(1, _div_ceil(T, P))
    use_b512 = (max_block_tiles >= 4) and (max_t_tiles >= 3)
    use_b256 = (max_block_tiles >= 2) and (max_t_tiles >= 2)
    max_nb = 4 if use_b512 else (2 if use_b256 else 1)

    hc128 = hc_b128 if (H % hc_b128 == 0 and hc_b128 % (2 * CT_N) == 0) else 2 * CT_N
    hc256 = hc_b256 if (H % hc_b256 == 0 and hc_b256 % (2 * CT_N) == 0) else 2 * CT_N
    hc512 = hc_b512 if (H % hc_b512 == 0 and hc_b512 % (2 * CT_N) == 0) else 2 * CT_N

    sbuf = fp8_cte_opt_sbuf_bytes(
        T, H, I, E,
        hc_b128=hc128, hc_b256=hc256, hc_b512=hc512,
        nbuf=nbuf, up_g=up_g, dn_g=dn_g,
        max_block_tiles=max_nb,
    )
    assert sbuf <= SBUF_BUDGET, f"~{sbuf // 1024} KiB SBUF/partition exceeds {SBUF_BUDGET // 1024} KiB"

    nq = Ih // CT_N
    H_su = Hh if (Hh % P == 0) else H
    NSU = H // H_su
    HT_su = H_su // P
    IT = Ih // P
    ug = min(up_g, HT_su)
    while ug > 1 and HT_su % ug != 0:
        ug //= 2
    dg = min(dn_g, IT)
    while dg > 1 and IT % dg != 0:
        dg //= 2

    hcs_active = [hc128] + ([hc256] if use_b256 else []) + ([hc512] if use_b512 else [])
    max_hc = max(hcs_active)
    w_buf_cols = max(ug * Ih, dg * max_hc)
    scale_fp32_w = max(Ih, max_hc)
    bf = nl.bfloat16

    mode = {"auto": nisa.dge_mode.unknown, "hw": nisa.dge_mode.hwdge, "hw2": nisa.dge_mode.hwdge}[dge]
    engines = [nisa.engine.sync, nisa.engine.scalar] if dge == "hw2" else [nisa.engine.unknown] * 2

    # Pad per-expert token table to a multiple of max_nb * P so the largest block never OOBs.
    row_align = max_nb * P
    T_pad = _div_ceil(T, row_align) * row_align
    n_tiles_per_e = T_pad // P

    max_w512 = E * _div_ceil(max_t_tiles, 4) if use_b512 else 1
    max_w256 = (E if use_b512 else E * _div_ceil(max_t_tiles, 2)) if use_b256 else 1
    max_w128 = E if use_b256 else E * max_t_tiles

    output = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.shared_hbm)
    tok_hbm = nl.ndarray((2, E, T_pad), dtype=nl.int32, buffer=nl.shared_hbm)
    cnt_hbm = nl.ndarray((2, E, 1), dtype=nl.int32, buffer=nl.shared_hbm)
    tok_tiles = tok_hbm[s].reshape((E * n_tiles_per_e, P))
    w512_exp = nl.ndarray((2, max_w512, 1), dtype=nl.int32, buffer=nl.shared_hbm)
    w512_row = nl.ndarray((2, max_w512, 1), dtype=nl.int32, buffer=nl.shared_hbm)
    w256_exp = nl.ndarray((2, max_w256, 1), dtype=nl.int32, buffer=nl.shared_hbm)
    w256_row = nl.ndarray((2, max_w256, 1), dtype=nl.int32, buffer=nl.shared_hbm)
    w128_exp = nl.ndarray((2, max_w128, 1), dtype=nl.int32, buffer=nl.shared_hbm)
    w128_row = nl.ndarray((2, max_w128, 1), dtype=nl.int32, buffer=nl.shared_hbm)
    comb_flat = comb.reshape((T * E, 1))

    # --- Shared same-dtype SBUF pools (disjoint lifetimes across prologue / Up / Down) ---
    fp32_pool_w = max(T, (max_nb // 2) * H if max_nb >= 2 else Hh, max_nb * Ih)
    b256_in_pool = use_b256 and (H + 3 * hc256 <= fp32_pool_w)
    bf16_pool_w = max(
        max_nb * H_su,
        (2 * H) if use_b256 else H,
        (max_nb + 1) * Ih,
    )
    ep_w = min(1024, Hh)
    y_part_w = max(
        ep_w,
        hc128 // 2,
        0 if b256_in_pool else (hc256 if use_b256 else 0),
        hc512 if use_b512 else 0,
    )
    g_row_w = max(ep_w, hc128 // 2)

    fp32_pool = nl.ndarray((P, fp32_pool_w), dtype=nl.float32, buffer=nl.sbuf)
    bf16_pool = nl.ndarray((P, bf16_pool_w), dtype=bf, buffer=nl.sbuf)
    w_buf = [nl.ndarray((P, w_buf_cols), dtype=f8, buffer=nl.sbuf) for _ in range(nbuf)]
    scale_sb = nl.ndarray((P, scale_fp32_w), dtype=nl.float32, buffer=nl.sbuf)
    x_t = nl.ndarray((P, P), dtype=bf, buffer=nl.sbuf)
    y_part = [nl.ndarray((P, y_part_w), dtype=nl.float32, buffer=nl.sbuf) for _ in range(2)]
    y_recv = nl.ndarray((P, y_part_w), dtype=nl.float32, buffer=nl.sbuf)
    g_row = nl.ndarray((1, g_row_w), dtype=nl.float32, buffer=nl.sbuf)

    tok_idx = [nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf) for _ in range(max_nb)]
    aff_raw = nl.ndarray((P, 1), dtype=comb.dtype, buffer=nl.sbuf)
    n_aff = max(1, max_nb // 2)
    aff = [nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf) for _ in range(n_aff)]
    ss = [nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf) for _ in range(n_aff)]
    ss_recv = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    ss_tmp = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    v_expert = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
    addr = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
    r_inv = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    eps_sb = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(eps_sb, value=float(eps))

    # --- Prologue 1: zero-initialize output (core s zeros columns [s*Hh : (s+1)*Hh]) ---
    nisa.memset(dst=fp32_pool[0:P, 0:Hh], value=0.0)
    for tile_idx in range(_div_ceil(T, P)):
        r0 = tile_idx * P
        nr = min(P, T - r0)
        nisa.dma_copy(dst=output[r0 : r0 + nr, s * Hh : (s + 1) * Hh], src=fp32_pool[0:nr, 0:Hh])

    # --- Prologue 2: compact comb [T, E] and build 3 flat worklists (B=512, B=256, B=128) ---
    n512_tot = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    n256_tot = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    n128_tot = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.memset(n512_tot, value=0)
    nisa.memset(n256_tot, value=0)
    nisa.memset(n128_tot, value=0)

    e_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    row_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    cnt_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nt_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    q_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    r_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    n512_e = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    n256_e = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    n128_e = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)

    w512_exp_s = w512_exp[s]
    w512_row_s = w512_row[s]
    w256_exp_s = w256_exp[s]
    w256_row_s = w256_row[s]
    w128_exp_s = w128_exp[s]
    w128_row_s = w128_row[s]

    def _push_512(_j):
        nisa.dma_copy(dst=w512_exp_s.ap(pattern=[[1, 1], [1, 1]], scalar_offset=n512_tot, indirect_dim=0), src=e_sb)
        nisa.dma_copy(dst=w512_row_s.ap(pattern=[[1, 1], [1, 1]], scalar_offset=n512_tot, indirect_dim=0), src=row_sb)
        nisa.tensor_scalar(dst=n512_tot, data=n512_tot, op0=nl.add, operand0=1)
        nisa.tensor_scalar(dst=row_sb, data=row_sb, op0=nl.add, operand0=4)

    def _push_256(_j):
        nisa.dma_copy(dst=w256_exp_s.ap(pattern=[[1, 1], [1, 1]], scalar_offset=n256_tot, indirect_dim=0), src=e_sb)
        nisa.dma_copy(dst=w256_row_s.ap(pattern=[[1, 1], [1, 1]], scalar_offset=n256_tot, indirect_dim=0), src=row_sb)
        nisa.tensor_scalar(dst=n256_tot, data=n256_tot, op0=nl.add, operand0=1)
        nisa.tensor_scalar(dst=row_sb, data=row_sb, op0=nl.add, operand0=2)

    def _push_128(_j):
        nisa.dma_copy(dst=w128_exp_s.ap(pattern=[[1, 1], [1, 1]], scalar_offset=n128_tot, indirect_dim=0), src=e_sb)
        nisa.dma_copy(dst=w128_row_s.ap(pattern=[[1, 1], [1, 1]], scalar_offset=n128_tot, indirect_dim=0), src=row_sb)
        nisa.tensor_scalar(dst=n128_tot, data=n128_tot, op0=nl.add, operand0=1)
        nisa.tensor_scalar(dst=row_sb, data=row_sb, op0=nl.add, operand0=1)

    pos_nz = nl.ndarray((P, T + 1), dtype=nl.int32, buffer=nl.sbuf)
    if T_pad > T:
        neg1 = nl.ndarray((1, T_pad - T), dtype=nl.int32, buffer=nl.sbuf)
        nisa.memset(dst=neg1, value=-1)

    for eg in range(0, E, P // LANES):
        n_grp = min(P // LANES, E - eg)
        w_nz = fp32_pool[0:P, 0:T]
        nisa.memset(dst=w_nz, value=0.0)
        for k in range(n_grp):
            e = eg + k
            if comb.dtype == nl.float32:
                nisa.dma_copy(
                    dst=w_nz[k * LANES : k * LANES + 1, 0:T],
                    src=comb.ap(pattern=[[0, 1], [E, T]], offset=e),
                )
            else:
                tmp_c = nl.ndarray((1, T), dtype=comb.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=tmp_c, src=comb.ap(pattern=[[0, 1], [E, T]], offset=e))
                nisa.tensor_copy(dst=w_nz[k * LANES : k * LANES + 1, 0:T], src=tmp_c)
        nisa.tensor_scalar(dst=w_nz, data=w_nz, op0=nl.not_equal, operand0=0.0)
        nisa.memset(dst=pos_nz, value=0)
        nisa.nonzero_with_count(dst=pos_nz, src=w_nz, index_offset=0, padding_val=-1)

        for k in range(n_grp):
            e = eg + k
            nisa.dma_copy(dst=tok_hbm[s, e : e + 1, 0:T], src=pos_nz[k * LANES : k * LANES + 1, 0:T])
            if T_pad > T:
                nisa.dma_copy(dst=tok_hbm[s, e : e + 1, T:T_pad], src=neg1)

            nisa.dma_copy(dst=cnt_hbm[s, e : e + 1, 0:1], src=pos_nz[k * LANES : k * LANES + 1, T : T + 1])
            nisa.dma_copy(dst=cnt_sb, src=cnt_hbm[s, e : e + 1, 0:1])
            nisa.tensor_scalar(dst=nt_sb, data=cnt_sb, op0=nl.add, operand0=P - 1)
            nisa.tensor_scalar(dst=nt_sb, data=nt_sb, op0=nl.right_shift, operand0=7)
            nisa.memset(e_sb, value=e)
            nisa.memset(row_sb, value=e * n_tiles_per_e)

            if use_b512:
                nisa.tensor_scalar(dst=q_sb, data=nt_sb, op0=nl.right_shift, operand0=2)
                nisa.tensor_scalar(dst=r_sb, data=nt_sb, op0=nl.bitwise_and, operand0=3)
                nisa.tensor_scalar(dst=n512_e, data=r_sb, op0=nl.equal, operand0=3)
                nisa.tensor_tensor(dst=n512_e, data1=q_sb, data2=n512_e, op=nl.add)
                nisa.tensor_scalar(dst=n256_e, data=r_sb, op0=nl.equal, operand0=2)
                nisa.tensor_scalar(dst=n128_e, data=r_sb, op0=nl.equal, operand0=1)

                r5 = nisa.register_alloc()
                r2 = nisa.register_alloc()
                r1 = nisa.register_alloc()
                nisa.register_load(r5, n512_e[0:1, 0:1])
                nisa.register_load(r2, n256_e[0:1, 0:1])
                nisa.register_load(r1, n128_e[0:1, 0:1])
                nl.fori_loop(0, r5, _push_512)
                nl.fori_loop(0, r2, _push_256)
                nl.fori_loop(0, r1, _push_128)
            elif use_b256:
                nisa.tensor_scalar(dst=n256_e, data=nt_sb, op0=nl.right_shift, operand0=1)
                nisa.tensor_scalar(dst=n128_e, data=nt_sb, op0=nl.bitwise_and, operand0=1)
                r2 = nisa.register_alloc()
                r1 = nisa.register_alloc()
                nisa.register_load(r2, n256_e[0:1, 0:1])
                nisa.register_load(r1, n128_e[0:1, 0:1])
                nl.fori_loop(0, r2, _push_256)
                nl.fori_loop(0, r1, _push_128)
            else:
                r1 = nisa.register_alloc()
                nisa.register_load(r1, nt_sb[0:1, 0:1])
                nl.fori_loop(0, r1, _push_128)

    # Ensure both cores finished zeroing output before any block accumulates into it.
    nisa.core_barrier(output, (0, 1))

    # --- Loop control scalars for the 3 flat top-level block loops ---
    blk_i = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    cur = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    tile_row = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)

    def _run_block(nb: int, hc: int, b_sharded: bool, w_exp_t, w_row_t, use_pool_ypart: bool = False):
        """Process one block of ``nb * 128`` tokens at flat worklist index ``blk_i``."""
        hc_half = hc // 2
        n_ct_half = hc_half // CT_N
        n_hc = H // hc
        assert nb * 2 * n_ct_half <= 8
        persist_up_psum = (nb * nq) <= 6
        full_x_gather = (nb * H) <= bf16_pool_w

        nisa.dma_copy(
            dst=cur.ap(pattern=[[1, 1], [1, 1]]),
            src=w_exp_t.ap(pattern=[[1, 1], [1, 1]], scalar_offset=blk_i, indirect_dim=0),
            oob_mode=nisa.oob_mode.error,
        )
        nisa.dma_copy(
            dst=tile_row.ap(pattern=[[1, 1], [1, 1]]),
            src=w_row_t.ap(pattern=[[1, 1], [1, 1]], scalar_offset=blk_i, indirect_dim=0),
            oob_mode=nisa.oob_mode.error,
        )
        for bt in range(nb):
            nisa.dma_copy(
                dst=tok_idx[bt][0:P, 0:1],
                src=tok_tiles.ap(
                    pattern=[[1, P], [1, 1]],
                    offset=bt * P,
                    scalar_offset=tile_row,
                    indirect_dim=0,
                ),
                oob_mode=nisa.oob_mode.error,
            )

        # ---- Up projection: direct bf16 x fp8 matmul -> fp32_pool[0:P, bt*Ih:(bt+1)*Ih] ----
        if full_x_gather:
            for bt in range(nb):
                bx_off = bt * H
                bx_slice = bf16_pool[0:P, bx_off : bx_off + H]
                nisa.memset(dst=bx_slice, value=0)
                nisa.dma_copy(
                    dst=bx_slice,
                    src=hidden_states.ap(
                        pattern=[[H, P], [1, H]],
                        offset=0,
                        vector_offset=tok_idx[bt],
                        indirect_dim=0,
                    ),
                    oob_mode=nisa.oob_mode.skip,
                )

        # Load up_scale[cur, s*Ih:(s+1)*Ih] broadcast to [P, Ih]
        up_sc_sb = scale_sb[0:P, 0:Ih]
        nisa.dma_copy(
            dst=up_sc_sb,
            src=up_scale.ap(
                pattern=[[0, P], [1, Ih]],
                offset=s * Ih,
                scalar_offset=cur,
                indirect_dim=0,
            ),
        )

        buf_i = 0
        if persist_up_psum:
            ps_up_all = [
                [nl.ndarray((P, CT_N), dtype=nl.float32, buffer=nl.psum) for _ in range(nq)]
                for _ in range(nb)
            ]

        for b in range(NSU):
            if not full_x_gather:
                for bt in range(nb):
                    bx_off = bt * H_su
                    bx_slice = bf16_pool[0:P, bx_off : bx_off + H_su]
                    nisa.memset(dst=bx_slice, value=0)
                    nisa.dma_copy(
                        dst=bx_slice,
                        src=hidden_states.ap(
                            pattern=[[H, P], [1, H_su]],
                            offset=b * H_su,
                            vector_offset=tok_idx[bt],
                            indirect_dim=0,
                        ),
                        oob_mode=nisa.oob_mode.skip,
                    )

            for g in range(HT_su // ug):
                wb = w_buf[buf_i % nbuf]
                buf_i += 1
                nisa.dma_copy(
                    dst=wb.ap(pattern=[[w_buf_cols, P], [Ih, ug], [1, Ih]], offset=0),
                    src=up_w.ap(
                        pattern=[[I, P], [P * I, ug], [1, Ih]],
                        offset=(b * HT_su + g * ug) * P * I + s * Ih,
                        scalar_offset=cur,
                        indirect_dim=0,
                    ),
                    dge_mode=mode,
                    engine=engines[buf_i % 2],
                )
                first_chunk = (b == 0) and (g == 0)
                for bt in range(nb):
                    bx_base = (bt * H + b * H_su) if full_x_gather else (bt * H_su)
                    if persist_up_psum:
                        for jj in range(ug):
                            col0 = bx_base + (g * ug + jj) * P
                            tp = nl.ndarray((P, P), dtype=bf, buffer=nl.psum)
                            nisa.nc_transpose(dst=tp, data=bf16_pool[0:P, col0 : col0 + P])
                            nisa.tensor_copy(dst=x_t, src=tp)
                            for q in range(nq):
                                c_off = jj * Ih + q * CT_N
                                nisa.nc_matmul(
                                    dst=ps_up_all[bt][q],
                                    stationary=x_t,
                                    moving=wb[0:P, c_off : c_off + CT_N],
                                )
                    else:
                        ps_up = [nl.ndarray((P, CT_N), dtype=nl.float32, buffer=nl.psum) for _ in range(nq)]
                        for jj in range(ug):
                            col0 = bx_base + (g * ug + jj) * P
                            tp = nl.ndarray((P, P), dtype=bf, buffer=nl.psum)
                            nisa.nc_transpose(dst=tp, data=bf16_pool[0:P, col0 : col0 + P])
                            nisa.tensor_copy(dst=x_t, src=tp)
                            for q in range(nq):
                                c_off = jj * Ih + q * CT_N
                                nisa.nc_matmul(
                                    dst=ps_up[q],
                                    stationary=x_t,
                                    moving=wb[0:P, c_off : c_off + CT_N],
                                )
                        for q in range(nq):
                            dst_slice = fp32_pool[0:P, bt * Ih + q * CT_N : bt * Ih + (q + 1) * CT_N]
                            if first_chunk:
                                nisa.tensor_copy(dst=dst_slice, src=ps_up[q])
                            else:
                                nisa.tensor_tensor(dst=dst_slice, data1=ps_up[q], data2=dst_slice, op=nl.add)

        if persist_up_psum:
            for bt in range(nb):
                for q in range(nq):
                    nisa.tensor_copy(
                        dst=fp32_pool[0:P, bt * Ih + q * CT_N : bt * Ih + (q + 1) * CT_N],
                        src=ps_up_all[bt][q],
                    )

        # ---- Scale + ReLU^2 + transpose h -> hT inside bf16_pool (block_x is now dead) ----
        h_tmp_off = max_nb * Ih
        h_tmp = bf16_pool[0:P, h_tmp_off : h_tmp_off + Ih]
        for bt in range(nb):
            hp = fp32_pool[0:P, bt * Ih : (bt + 1) * Ih]
            nisa.tensor_tensor(dst=hp, data1=hp, data2=up_sc_sb, op=nl.multiply)
            nisa.activation(dst=hp, op=nl.relu, data=hp)
            nisa.activation(dst=h_tmp, op=nl.square, data=hp)
            for ti in range(IT):
                tp = nl.ndarray((P, P), dtype=bf, buffer=nl.psum)
                nisa.nc_transpose(dst=tp, data=h_tmp[0:P, ti * P : (ti + 1) * P])
                nisa.tensor_copy(
                    dst=bf16_pool[0:P, bt * Ih + ti * P : bt * Ih + (ti + 1) * P],
                    src=tp,
                )

        # ---- Down projection: hpre is now dead; fp32_pool holds y_owned ----
        if use_pool_ypart:
            yp0 = fp32_pool[0:P, H : H + hc]
            yp1 = fp32_pool[0:P, H + hc : H + 2 * hc]
            yrc = fp32_pool[0:P, H + 2 * hc : H + 3 * hc]
        else:
            yp0 = y_part[0][0:P, 0:hc] if b_sharded else y_part[0][0:P, 0:hc_half]
            yp1 = y_part[1][0:P, 0:hc] if b_sharded else y_part[1][0:P, 0:hc_half]
            yrc = y_recv[0:P, 0:hc] if b_sharded else y_recv[0:P, 0:hc_half]

        for hc_i in range(n_hc):
            c0 = hc_i * hc_half
            ps_lo = [
                [nl.ndarray((P, CT_N), dtype=nl.float32, buffer=nl.psum) for _ in range(n_ct_half)]
                for _ in range(nb)
            ]
            ps_hi = [
                [nl.ndarray((P, CT_N), dtype=nl.float32, buffer=nl.psum) for _ in range(n_ct_half)]
                for _ in range(nb)
            ]
            for g in range(IT // dg):
                wb = w_buf[buf_i % nbuf]
                buf_i += 1
                nisa.dma_copy(
                    dst=wb.ap(pattern=[[w_buf_cols, P], [hc, dg], [1, hc_half]], offset=0),
                    src=dn_w.ap(
                        pattern=[[H, P], [P * H, dg], [1, hc_half]],
                        offset=(s * Ih + g * dg * P) * H + c0,
                        scalar_offset=cur,
                        indirect_dim=0,
                    ),
                    dge_mode=mode,
                    engine=engines[buf_i % 2],
                )
                nisa.dma_copy(
                    dst=wb.ap(pattern=[[w_buf_cols, P], [hc, dg], [1, hc_half]], offset=hc_half),
                    src=dn_w.ap(
                        pattern=[[H, P], [P * H, dg], [1, hc_half]],
                        offset=(s * Ih + g * dg * P) * H + Hh + c0,
                        scalar_offset=cur,
                        indirect_dim=0,
                    ),
                    dge_mode=mode,
                    engine=engines[(buf_i + 1) % 2],
                )
                for bt in range(nb):
                    for jj in range(dg):
                        ti = g * dg + jj
                        ht_tile = bf16_pool[0:P, bt * Ih + ti * P : bt * Ih + (ti + 1) * P]
                        base_c = jj * hc
                        for q in range(n_ct_half):
                            q_off = q * CT_N
                            nisa.nc_matmul(
                                dst=ps_lo[bt][q],
                                stationary=ht_tile,
                                moving=wb[0:P, base_c + q_off : base_c + q_off + CT_N],
                            )
                            nisa.nc_matmul(
                                dst=ps_hi[bt][q],
                                stationary=ht_tile,
                                moving=wb[0:P, base_c + hc_half + q_off : base_c + hc_half + q_off + CT_N],
                            )

            if b_sharded:
                # Load down_scale for both paired halves [c0:c0+hc_half, Hh+c0:Hh+c0+hc_half] once per hc_i.
                ds_sb = scale_sb[0:P, 0:hc]
                nisa.dma_copy(
                    dst=ds_sb[0:P, 0:hc_half],
                    src=down_scale.ap(
                        pattern=[[0, P], [1, hc_half]],
                        offset=c0,
                        scalar_offset=cur,
                        indirect_dim=0,
                    ),
                )
                nisa.dma_copy(
                    dst=ds_sb[0:P, hc_half:hc],
                    src=down_scale.ap(
                        pattern=[[0, P], [1, hc_half]],
                        offset=Hh + c0,
                        scalar_offset=cur,
                        indirect_dim=0,
                    ),
                )
                nbs = nb // 2
                for bs in range(nbs):
                    t0, t1 = bs, nbs + bs
                    for q in range(n_ct_half):
                        q_off = q * CT_N
                        nisa.tensor_copy(dst=yp0[0:P, q_off : q_off + CT_N], src=ps_lo[t0][q])
                        nisa.tensor_copy(dst=yp0[0:P, hc_half + q_off : hc_half + q_off + CT_N], src=ps_hi[t0][q])
                        nisa.tensor_copy(dst=yp1[0:P, q_off : q_off + CT_N], src=ps_lo[t1][q])
                        nisa.tensor_copy(dst=yp1[0:P, hc_half + q_off : hc_half + q_off + CT_N], src=ps_hi[t1][q])
                    send_b = yp1 if s == 0 else yp0
                    keep_b = yp0 if s == 0 else yp1
                    nisa.sendrecv(
                        src=send_b,
                        dst=yrc,
                        send_to_rank=1 - s,
                        recv_from_rank=1 - s,
                        pipe_id=0,
                    )
                    nisa.tensor_tensor(dst=keep_b, data1=keep_b, data2=yrc, op=nl.add)
                    nisa.tensor_tensor(dst=keep_b, data1=keep_b, data2=ds_sb, op=nl.multiply)
                    y_base = bs * H
                    nisa.tensor_copy(
                        dst=fp32_pool[0:P, y_base + c0 : y_base + c0 + hc_half],
                        src=keep_b[0:P, 0:hc_half],
                    )
                    nisa.tensor_copy(
                        dst=fp32_pool[0:P, y_base + Hh + c0 : y_base + Hh + c0 + hc_half],
                        src=keep_b[0:P, hc_half:hc],
                    )
                    nisa.activation_reduce(
                        dst=yrc, op=nl.square, data=keep_b, reduce_op=nl.add, reduce_res=ss_tmp
                    )
                    if hc_i == 0:
                        nisa.tensor_copy(dst=ss[bs], src=ss_tmp)
                    else:
                        nisa.tensor_tensor(dst=ss[bs], data1=ss[bs], data2=ss_tmp, op=nl.add)
            else:
                ds_half = scale_sb[0:P, 0:hc_half]
                nisa.dma_copy(
                    dst=ds_half,
                    src=down_scale.ap(
                        pattern=[[0, P], [1, hc_half]],
                        offset=s * Hh + c0,
                        scalar_offset=cur,
                        indirect_dim=0,
                    ),
                )
                for q in range(n_ct_half):
                    q_off = q * CT_N
                    nisa.tensor_copy(dst=yp0[0:P, q_off : q_off + CT_N], src=ps_lo[0][q])
                    nisa.tensor_copy(dst=yp1[0:P, q_off : q_off + CT_N], src=ps_hi[0][q])
                send_buf = yp1 if s == 0 else yp0
                keep_buf = yp0 if s == 0 else yp1
                nisa.sendrecv(
                    src=send_buf,
                    dst=yrc,
                    send_to_rank=1 - s,
                    recv_from_rank=1 - s,
                    pipe_id=0,
                )
                y_dst = fp32_pool[0:P, c0 : c0 + hc_half]
                nisa.tensor_tensor(dst=y_dst, data1=keep_buf, data2=yrc, op=nl.add)
                nisa.tensor_tensor(dst=y_dst, data1=y_dst, data2=ds_half, op=nl.multiply)
                nisa.activation_reduce(
                    dst=yrc, op=nl.square, data=y_dst, reduce_op=nl.add, reduce_res=ss_tmp
                )
                if hc_i == 0:
                    nisa.tensor_copy(dst=ss[0], src=ss_tmp)
                else:
                    nisa.tensor_tensor(dst=ss[0], data1=ss[0], data2=ss_tmp, op=nl.add)

        # ---- Affinities & RMSNorm + FP32 accumulate into shared_hbm output ----
        _broadcast(cur, v_expert)
        if b_sharded:
            nbs = nb // 2
            for bs in range(nbs):
                ti = s * nbs + bs
                nisa.tensor_scalar(dst=addr, data=tok_idx[ti], op0=nl.multiply, operand0=E)
                nisa.tensor_tensor(dst=addr, data1=addr, data2=v_expert, op=nl.add)
                nisa.tensor_scalar(dst=addr, data=addr, op0=nl.maximum, operand0=-1)
                nisa.memset(dst=aff_raw, value=0)
                nisa.dma_copy(
                    dst=aff_raw[0:P, 0:1],
                    src=comb_flat.ap(pattern=[[1, P], [1, 1]], offset=0, vector_offset=addr, indirect_dim=0),
                    oob_mode=nisa.oob_mode.skip,
                )
                nisa.tensor_copy(dst=aff[bs], src=aff_raw)

            n_ep = H // ep_w
            g_tile = y_part[0][0:P, 0:ep_w]
            old_tile = y_recv[0:P, 0:ep_w]
            for bs in range(nbs):
                ti = s * nbs + bs
                y_base = bs * H
                nisa.activation(dst=r_inv, op=nl.rsqrt, data=ss[bs], scale=1.0 / H, bias=eps_sb)
                nisa.tensor_tensor(dst=r_inv, data1=r_inv, data2=aff[bs], op=nl.multiply)
                for e_idx in range(n_ep):
                    e0 = e_idx * ep_w
                    nisa.dma_copy(
                        dst=g_row[0:1, 0:ep_w],
                        src=expert_norm.ap(
                            pattern=[[H, 1], [1, ep_w]],
                            offset=e0,
                            scalar_offset=cur,
                            indirect_dim=0,
                        ),
                        oob_mode=nisa.oob_mode.error,
                    )
                    _broadcast(g_row[0:1, 0:ep_w], g_tile)
                    nisa.memset(dst=old_tile, value=0.0)
                    nisa.dma_copy(
                        dst=old_tile,
                        src=output.ap(
                            pattern=[[H, P], [1, ep_w]],
                            offset=e0,
                            vector_offset=tok_idx[ti],
                            indirect_dim=0,
                        ),
                        oob_mode=nisa.oob_mode.skip,
                    )
                    nisa.scalar_tensor_tensor(
                        dst=g_tile,
                        data=fp32_pool[0:P, y_base + e0 : y_base + e0 + ep_w],
                        op0=nl.multiply,
                        operand0=r_inv,
                        op1=nl.multiply,
                        operand1=g_tile,
                    )
                    nisa.tensor_tensor(dst=g_tile, data1=g_tile, data2=old_tile, op=nl.add)
                    nisa.dma_copy(
                        dst=output.ap(
                            pattern=[[H, P], [1, ep_w]],
                            offset=e0,
                            vector_offset=tok_idx[ti],
                            indirect_dim=0,
                        ),
                        src=g_tile,
                        oob_mode=nisa.oob_mode.skip,
                    )
        else:
            nisa.tensor_scalar(dst=addr, data=tok_idx[0], op0=nl.multiply, operand0=E)
            nisa.tensor_tensor(dst=addr, data1=addr, data2=v_expert, op=nl.add)
            nisa.tensor_scalar(dst=addr, data=addr, op0=nl.maximum, operand0=-1)
            nisa.memset(dst=aff_raw, value=0)
            nisa.dma_copy(
                dst=aff_raw[0:P, 0:1],
                src=comb_flat.ap(pattern=[[1, P], [1, 1]], offset=0, vector_offset=addr, indirect_dim=0),
                oob_mode=nisa.oob_mode.skip,
            )
            nisa.tensor_copy(dst=aff[0], src=aff_raw)

            nisa.sendrecv(
                src=ss[0],
                dst=ss_recv,
                send_to_rank=1 - s,
                recv_from_rank=1 - s,
                pipe_id=1,
            )
            nisa.tensor_tensor(dst=ss[0], data1=ss[0], data2=ss_recv, op=nl.add)
            nisa.activation(dst=r_inv, op=nl.rsqrt, data=ss[0], scale=1.0 / H, bias=eps_sb)
            nisa.tensor_tensor(dst=r_inv, data1=r_inv, data2=aff[0], op=nl.multiply)

            n_ep_h = Hh // hc_half
            g_tile = y_part[0][0:P, 0:hc_half]
            old_tile = y_recv[0:P, 0:hc_half]
            for e_idx in range(n_ep_h):
                e0_local = e_idx * hc_half
                e0_global = s * Hh + e0_local
                nisa.dma_copy(
                    dst=g_row[0:1, 0:hc_half],
                    src=expert_norm.ap(
                        pattern=[[H, 1], [1, hc_half]],
                        offset=e0_global,
                        scalar_offset=cur,
                        indirect_dim=0,
                    ),
                    oob_mode=nisa.oob_mode.error,
                )
                _broadcast(g_row[0:1, 0:hc_half], g_tile)
                nisa.memset(dst=old_tile, value=0.0)
                nisa.dma_copy(
                    dst=old_tile,
                    src=output.ap(
                        pattern=[[H, P], [1, hc_half]],
                        offset=e0_global,
                        vector_offset=tok_idx[0],
                        indirect_dim=0,
                    ),
                    oob_mode=nisa.oob_mode.skip,
                )
                nisa.scalar_tensor_tensor(
                    dst=g_tile,
                    data=fp32_pool[0:P, e0_local : e0_local + hc_half],
                    op0=nl.multiply,
                    operand0=r_inv,
                    op1=nl.multiply,
                    operand1=g_tile,
                )
                nisa.tensor_tensor(dst=g_tile, data1=g_tile, data2=old_tile, op=nl.add)
                nisa.dma_copy(
                    dst=output.ap(
                        pattern=[[H, P], [1, hc_half]],
                        offset=e0_global,
                        vector_offset=tok_idx[0],
                        indirect_dim=0,
                    ),
                    src=g_tile,
                    oob_mode=nisa.oob_mode.skip,
                )

        nisa.core_barrier(output, (0, 1))
        nisa.tensor_scalar(dst=blk_i, data=blk_i, op0=nl.add, operand0=1)
        nisa.core_barrier(blk_i, (0, 1))

    # --- Three flat top-level block loops (B=512, B=256, B=128) ---
    if use_b512:
        def _body_512(_i):
            _run_block(4, hc512, True, w512_exp_s, w512_row_s, use_pool_ypart=False)

        nisa.memset(blk_i, value=0)
        r_n512 = nisa.register_alloc()
        nisa.register_load(r_n512, n512_tot[0:1, 0:1])
        nl.fori_loop(0, r_n512, _body_512)

    if use_b256:
        def _body_256(_i):
            _run_block(2, hc256, True, w256_exp_s, w256_row_s, use_pool_ypart=b256_in_pool)

        nisa.memset(blk_i, value=0)
        r_n256 = nisa.register_alloc()
        nisa.register_load(r_n256, n256_tot[0:1, 0:1])
        nl.fori_loop(0, r_n256, _body_256)

    def _body_128(_i):
        _run_block(1, hc128, False, w128_exp_s, w128_row_s, use_pool_ypart=False)

    nisa.memset(blk_i, value=0)
    r_n128 = nisa.register_alloc()
    nisa.register_load(r_n128, n128_tot[0:1, 0:1])
    nl.fori_loop(0, r_n128, _body_128)

    return output
