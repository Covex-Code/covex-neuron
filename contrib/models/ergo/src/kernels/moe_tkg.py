# SPDX-License-Identifier: Apache-2.0
"""Ergo MoE decode (TKG): FP8 experts read directly, idle experts skipped.

At decode a core holds 4 experts but a step routes few tokens: at batch 1
only 8 of 256 experts are used, so most cores have 0, 1 or 2 busy experts.
A dense loop still streams all 4 experts' weights (64 MB each) from HBM.
Here the caller lists the busy experts first and the kernel loops over those
only, so an idle expert costs no HBM traffic and no matmuls.

Per expert, the two physical cores of the logical core split the
intermediate dim: core ``s`` computes ``h_s = relu(x Wu[:, I_s] * su)^2`` and
the partial ``y_s = h_s Wd[I_s, :]``. Nothing crosses cores inside the
kernel; the caller adds the two partials, applies the down scale, the expert
RMSNorm, the routing weights and the sum over experts (small ``[E, H, T]``
tensors).

With weights as the stationary operand, the Tensor Engine would reload a
128x128 weight tile for every T columns of tokens, so a small batch leaves it
waiting on weight loads. Instead the token tile ``[128, T]`` is stationary
and occupies only T of the 128 PE columns, so four matmuls run side by side in
32-column tiles (``tile_position``), each streaming its own 512 FP8 weight
columns. The four tiles write to four 32-partition quarters of one PSUM bank,
so nothing needs a cross-tile reduction:

    up:   quarter c of the bank holds I columns [512c, 512c + 512)
    down: bank b, quarter c holds H columns [512(4b + c), ... + 512)
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

from . import expert_fp8_dtype

P = 128         # partitions / PE rows


CT = 32          # PE column tile width for T <= 32 (4 quarters per PSUM bank)
CT_MED = 64      # PE column tile width for 33..64 (2 halves per PSUM bank, 8 banks for H=8192)
CT_MAX = 128     # PE column tile width for 65..128 (full 128-col PE, 2 half-H down passes for H=8192)
CT_N = 512       # moving columns per matmul = one 2 KB fp32 PSUM bank
UP_G = 4         # H tiles per up-weight DMA


def _transpose_tiles(dst, src, ident, n, T):
    """dst[p, j, t] = src[t, j * P + p] for j < n: PE transposes, batched so that
    one PSUM bank (2 KB per partition) collects many and one copy drains it.
    PSUM writes must be 4-byte aligned, so a bf16 slot is at least 2 wide."""
    TS = T + (T * 2) % 4 // 2           # slot width: T rounded up to 4 bytes of bf16
    per_bank = min(n, 1024 // TS)
    for j0 in range(0, n, per_bank):
        nb = min(per_bank, n - j0)
        tp = nl.ndarray((P, nb, TS), dtype=src.dtype, buffer=nl.psum)
        for jj in range(nb):
            j = j0 + jj
            nisa.nc_matmul(dst=tp[0:P, jj, 0:T], stationary=src[0:T, j * P:(j + 1) * P], moving=ident,
                           is_transpose=True)
        nisa.tensor_copy(dst=dst[0:P, j0:j0 + nb, 0:T], src=tp[0:P, 0:nb, 0:T])


@nki.jit(mode="trace")
def ergo_moe_tkg_ctl_kernel(
    x, ids, count, up_weight, up_scale, down_weight, dge: str = "auto", nbuf: int = 6,
    down_scale=None, expert_norm=None, comb=None, eps: float = 1e-6,
):
    """Column-tiled decode kernel with one loop over the busy experts only.

    A runtime-trip loop per expert would cost a fixed ~20 µs even when it runs
    zero times. Instead the caller lists the busy experts first in ``ids``
    (int32 ``[1, E, 1]``) and passes their number in ``count`` (int32
    ``[1, 1]``). One loop runs ``count`` times. Iteration i copies ``ids[i]``
    to a fixed 1x1 tile, which every weight, scale and output DMA uses as an
    indirect ``scalar_offset`` on the expert dimension.

    When ``down_scale``, ``expert_norm`` and ``comb`` (fp32 ``[E, T]``) are
    provided, the kernel fuses the entire Ergo epilogue in SBUF across LNC2
    (half-H ``sendrecv`` partial reduction, ``down_scale``, per-expert RMSNorm,
    ``expert_norm``, routing weight multiply, and accumulation across busy
    experts) and returns fp32 ``[T, H]`` directly without materializing
    ``[2, E, T, H]`` in HBM.

    Args:
        x: bf16 ``[T, H]`` tokens, T <= 128 (uses 32-col PE tiles for T <= 32,
            64-col PE tiles for 33 <= T <= 64, and full 128-col PE with two
            half-H down passes for 65 <= T <= 128; every weight byte is read once).
        up_weight: FP8 bits ``[E, H, I]``; up_scale: fp32 ``[E, I]``.
        down_weight: FP8 bits ``[E, I, H]``.
        dge: how the weight DMAs inside the loop get their descriptors: "auto"
            (compiler: software DGE on GpSimd), "hw" (DGE hardware block) or
            "hw2" (hardware DGE alternating between the Sync and Scalar queues).
        nbuf: weight buffers per projection (weight DMAs in flight at once).
        down_scale: optional fp32 ``[E, H]`` for fused epilogue.
        expert_norm: optional fp32 ``[E, H]`` for fused epilogue.
        comb: optional fp32 ``[E, T]`` routing weights for fused epilogue.
        eps: RMSNorm epsilon for fused epilogue.

    Returns:
        fp32 ``[T, H]`` when fused (``down_scale is not None``); otherwise
        fp32 ``[2, E, T, H]`` per-core partials.
    """
    T, H = x.shape
    E, _, I = up_weight.shape
    s = nl.program_id(axis=0)
    n_shards = nl.num_programs(axes=0)
    Ih = I // n_shards
    HT, IT = H // P, Ih // P
    NQ = Ih // CT_N
    HQ = H // CT_N
    ct = CT if T <= CT else (CT_MED if T <= CT_MED else CT_MAX)
    QB = P // ct
    up_banks = (NQ + QB - 1) // QB
    dn_banks_full = (HQ + QB - 1) // QB
    two_pass_dn = dn_banks_full > 8
    dn_passes = 2 if two_pass_dn else 1
    dn_q = HQ // dn_passes
    dn_cols = H // dn_passes
    dn_banks = (dn_q + QB - 1) // QB
    fused = down_scale is not None
    assert T <= CT_MAX and up_banks <= 8 and dn_banks <= 8 and HQ % dn_passes == 0 and HT % UP_G == 0, (
        f"moe_tkg shape limits: (1) T={T} <= CT_MAX={CT_MAX}; (2) up_banks={up_banks} (NQ={NQ}, QB={QB}) <= 8; "
        f"(3) dn_banks={dn_banks} (dn_q={dn_q}, QB={QB}) <= 8; (4) HT={HT} (= H/{P}) divisible by UP_G={UP_G}"
    )
    if fused:
        assert expert_norm is not None and comb is not None and H % n_shards == 0
        if two_pass_dn and n_shards == 2:
            assert dn_cols == H // n_shards

    f8 = expert_fp8_dtype(up_weight)  # e5m2 (default format) or legacy e4m3, as the tensor holds
    assert expert_fp8_dtype(down_weight) == f8, "up and down weights must share one FP8 format"
    up_w = up_weight.view(f8)
    dn_w = down_weight.view(f8)
    Hh = H // n_shards
    out = (
        nl.ndarray((T, H), dtype=nl.float32, buffer=nl.shared_hbm)
        if fused
        else nl.ndarray((n_shards, E, T, H), dtype=nl.float32, buffer=nl.shared_hbm)
    )
    mode = {"auto": nisa.dge_mode.unknown, "hw": nisa.dge_mode.hwdge, "hw2": nisa.dge_mode.hwdge}[dge]
    engines = [nisa.engine.sync, nisa.engine.scalar] if dge == "hw2" else [nisa.engine.unknown] * 2

    x_sb = nl.ndarray((T, H), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_sb, src=x)
    ident = nl.shared_identity_matrix(T, dtype=x.dtype)
    xT = nl.ndarray((P, HT, T), dtype=x.dtype, buffer=nl.sbuf)
    _transpose_tiles(xT, x_sb, ident, HT, T)

    ids_sb = nl.ndarray((1, E, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ids_sb, src=ids)
    cnt_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cnt_sb, src=count)
    cnt = nisa.register_alloc()
    nisa.register_load(cnt, cnt_sb[0:1, 0:1])
    cur = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)

    wu = [nl.ndarray((P, UP_G, Ih), dtype=f8, buffer=nl.sbuf) for _ in range(nbuf)]
    wd = [nl.ndarray((P, dn_cols), dtype=f8, buffer=nl.sbuf) for _ in range(nbuf)]
    usb = nl.ndarray((T, Ih), dtype=nl.float32, buffer=nl.sbuf)
    hpre = nl.ndarray((T, Ih), dtype=nl.float32, buffer=nl.sbuf)
    h = nl.ndarray((T, Ih), dtype=x.dtype, buffer=nl.sbuf)
    hT = nl.ndarray((P, IT, T), dtype=x.dtype, buffer=nl.sbuf)
    fused_half_passes = fused and two_pass_dn and n_shards == 2
    y = None if fused_half_passes else nl.ndarray((T, H), dtype=nl.float32, buffer=nl.sbuf)

    if fused:
        acc = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(acc, value=0.0)
        y_half = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
        y_peer = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf) if fused_half_passes else None
        tmp_h = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
        eps_sb = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(eps_sb, value=eps)
        ss_local = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
        ss_peer = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
        r_sb = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
        w_sb = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)

    def _run_down_pass(dst_sb, dst_col_off, weight_col_off):
        ps_dn = [nl.ndarray((P, CT_N), dtype=nl.float32, buffer=nl.psum) for _ in range(dn_banks)]
        for it in range(IT):
            buf = wd[it % nbuf]
            nisa.dma_copy(
                dst=buf,
                src=dn_w.ap(
                    pattern=[[H, P], [1, dn_cols]],
                    offset=(s * Ih + it * P) * H + weight_col_off,
                    scalar_offset=cur,
                    indirect_dim=0,
                ),
                dge_mode=mode,
                engine=engines[it % 2],
            )
            for k in range(dn_q):
                b, p0 = k // QB, (k % QB) * ct
                if ct < P:
                    nisa.nc_matmul(
                        dst=ps_dn[b][p0:p0 + T, 0:CT_N],
                        stationary=hT[0:P, it, 0:T],
                        moving=buf[0:P, k * CT_N:(k + 1) * CT_N],
                        tile_position=(0, p0),
                        tile_size=(P, ct),
                    )
                else:
                    nisa.nc_matmul(
                        dst=ps_dn[b][0:T, 0:CT_N],
                        stationary=hT[0:P, it, 0:T],
                        moving=buf[0:P, k * CT_N:(k + 1) * CT_N],
                    )
        for k in range(dn_q):
            b, p0 = k // QB, (k % QB) * ct
            nisa.tensor_copy(
                dst=dst_sb[0:T, dst_col_off + k * CT_N:dst_col_off + (k + 1) * CT_N],
                src=ps_dn[b][p0:p0 + T, 0:CT_N],
            )

    def body(i):
        nisa.tensor_copy(dst=cur, src=ids_sb.select(1, i))
        nisa.dma_copy(dst=usb, src=up_scale.ap(pattern=[[0, T], [1, Ih]], offset=s * Ih,
                                               scalar_offset=cur, indirect_dim=0))
        ps_up = [nl.ndarray((P, CT_N), dtype=nl.float32, buffer=nl.psum) for _ in range(up_banks)]
        for g in range(HT // UP_G):
            buf = wu[g % nbuf]
            nisa.dma_copy(
                dst=buf,
                src=up_w.ap(pattern=[[I, P], [P * I, UP_G], [1, Ih]], offset=g * UP_G * P * I + s * Ih,
                            scalar_offset=cur, indirect_dim=0),
                dge_mode=mode, engine=engines[g % 2],
            )
            for jj in range(UP_G):
                j = g * UP_G + jj
                for q in range(NQ):
                    b, p0 = q // QB, (q % QB) * ct
                    if ct < P:
                        nisa.nc_matmul(dst=ps_up[b][p0:p0 + T, 0:CT_N], stationary=xT[0:P, j, 0:T],
                                       moving=buf[0:P, jj, q * CT_N:(q + 1) * CT_N],
                                       tile_position=(0, p0), tile_size=(P, ct))
                    else:
                        nisa.nc_matmul(dst=ps_up[b][0:T, 0:CT_N], stationary=xT[0:P, j, 0:T],
                                       moving=buf[0:P, jj, q * CT_N:(q + 1) * CT_N])
        for q in range(NQ):
            b, p0 = q // QB, (q % QB) * ct
            cols = slice(q * CT_N, (q + 1) * CT_N)
            nisa.tensor_tensor(dst=hpre[0:T, cols], data1=ps_up[b][p0:p0 + T, 0:CT_N],
                               data2=usb[0:T, cols], op=nl.multiply)
        nisa.activation(dst=hpre, op=nl.relu, data=hpre)
        nisa.activation(dst=h, op=nl.square, data=hpre)
        _transpose_tiles(hT, h, ident, IT, T)

        if fused_half_passes:
            # Pass 0: peer core's half of H; immediately kick off LNC2 sendrecv so it overlaps Pass 1.
            _run_down_pass(y_peer, 0, (1 - s) * Hh)
            nisa.sendrecv(
                src=y_peer,
                dst=tmp_h,
                send_to_rank=(1 - s),
                recv_from_rank=(1 - s),
                pipe_id=0,
            )
            # Pass 1: own half of H (disjoint weight columns -> 1.0x total weight DMA).
            _run_down_pass(y_half, 0, s * Hh)
            nisa.tensor_tensor(dst=y_half, data1=y_half, data2=tmp_h, op=nl.add)
        else:
            for p_idx in range(dn_passes):
                _run_down_pass(y, p_idx * dn_cols, p_idx * dn_cols)

        if fused:
            # Half-H LNC2 reduce-scatter (already done for fused_half_passes) + down_scale +
            # RMSNorm + expert_norm + routing weight + accumulate.
            if not fused_half_passes:
                if n_shards == 2:
                    nisa.sendrecv(
                        src=y[0:T, (1 - s) * Hh:(2 - s) * Hh],
                        dst=tmp_h[0:T, 0:Hh],
                        send_to_rank=(1 - s),
                        recv_from_rank=(1 - s),
                        pipe_id=0,
                    )
                    nisa.tensor_tensor(dst=y_half, data1=y[0:T, s * Hh:(s + 1) * Hh], data2=tmp_h, op=nl.add)
                else:
                    nisa.tensor_copy(dst=y_half, src=y)
            nisa.dma_copy(dst=tmp_h, src=down_scale.ap(pattern=[[0, T], [1, Hh]], offset=s * Hh,
                                                       scalar_offset=cur, indirect_dim=0))
            nisa.tensor_tensor(dst=y_half, data1=y_half, data2=tmp_h, op=nl.multiply)
            nisa.activation_reduce(dst=tmp_h, op=nl.square, data=y_half, reduce_op=nl.add, reduce_res=ss_local)
            if n_shards == 2:
                nisa.sendrecv(
                    src=ss_local,
                    dst=ss_peer,
                    send_to_rank=(1 - s),
                    recv_from_rank=(1 - s),
                    pipe_id=1,
                )
                nisa.tensor_tensor(dst=ss_local, data1=ss_local, data2=ss_peer, op=nl.add)
            nisa.activation(dst=r_sb, op=nl.rsqrt, data=ss_local, scale=1.0 / H, bias=eps_sb)
            nisa.dma_copy(dst=w_sb, src=comb.ap(pattern=[[1, T], [1, 1]], offset=0,
                                                scalar_offset=cur, indirect_dim=0))
            nisa.tensor_tensor(dst=r_sb, data1=r_sb, data2=w_sb, op=nl.multiply)
            nisa.dma_copy(dst=tmp_h, src=expert_norm.ap(pattern=[[0, T], [1, Hh]], offset=s * Hh,
                                                        scalar_offset=cur, indirect_dim=0))
            nisa.scalar_tensor_tensor(dst=y_half, data=y_half, op0=nl.multiply, operand0=r_sb,
                                      op1=nl.multiply, operand1=tmp_h)
            nisa.tensor_tensor(dst=acc, data1=acc, data2=y_half, op=nl.add)
        else:
            nisa.dma_copy(dst=out.ap(pattern=[[H, T], [1, H]], offset=s * E * T * H, scalar_offset=cur, indirect_dim=1),
                          src=y)

    nl.fori_loop(0, cnt, body)
    if fused:
        nisa.dma_copy(dst=out[0:T, s * Hh:(s + 1) * Hh], src=acc)
    return out


@nki.jit(mode="trace")
def ergo_moe_mid_t_kernel(
    x,
    up_weight,
    up_scale,
    down_weight,
    down_scale,
    expert_norm,
    comb,
    eps: float = 1e-6,
    dge: str = "auto",
    nbuf: int = 6,
):
    """Static "Dense-4" mid-T decode/verify MoE kernel (K3) covering ``1 <= T <= 128``.

    Eliminates ``nl.fori_loop`` + indirect ``scalar_offset`` DGE overhead across all
    ``E`` local experts once expected straggler load approaches ``E`` (e.g. ``T >= 16``
    at ``TP=64, E_local=4``) and processes ``33..128`` verify rows in a single pass
    without 32-token chunking:

    * Supports both ``e5m2`` (default) and ``e4m3`` FP8 weights via ``expert_fp8_dtype``.
    * Lossless BF16 activation x FP8 weight matmuls (no FP8 x FP8 / double-row).
    * Splits ``T`` into ``NT = ceil(T / 32) <= 4`` strips of up to 32 rows; streams each
      weight tile once from HBM and reuses it across all ``NT`` strips while staying
      within Trn2's 8-bank PSUM limit.
    * Uses LNC=2 half-H SBUF-to-SBUF ``nisa.sendrecv`` in the fused epilogue (zero HBM
      scratch tensors), returning FP32 ``[T, H]`` directly.
    """
    T, H = x.shape
    E, _, I = up_weight.shape
    s = nl.program_id(axis=0)
    n_shards = nl.num_programs(axes=0)
    Ih = I // n_shards
    Hh = H // n_shards
    HT, IT = H // P, Ih // P
    NQ = Ih // CT_N
    HQ = H // CT_N
    QB = P // CT
    assert 1 <= T <= P and NQ <= QB and HQ % QB == 0 and HT % UP_G == 0
    assert H % n_shards == 0

    f8 = expert_fp8_dtype(up_weight)
    assert expert_fp8_dtype(down_weight) == f8, "up and down weights must share one FP8 format"
    up_w = up_weight.view(f8)
    dn_w = down_weight.view(f8)
    mode = {"auto": nisa.dge_mode.unknown, "hw": nisa.dge_mode.hwdge, "hw2": nisa.dge_mode.hwdge}[dge]
    engines = [nisa.engine.sync, nisa.engine.scalar] if dge == "hw2" else [nisa.engine.unknown] * 2

    out = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.shared_hbm)

    # Pre-transpose all NT = ceil(T / 32) token strips of x once before the static expert loop.
    NT = (T + CT - 1) // CT
    strip_bounds = [(nt * CT, min(CT, T - nt * CT)) for nt in range(NT)]
    idents = [nl.shared_identity_matrix(tw, dtype=x.dtype) for _, tw in strip_bounds]

    xT_strips = []
    for nt, (t0, tw) in enumerate(strip_bounds):
        x_strip = nl.ndarray((tw, H), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=x_strip, src=x[t0 : t0 + tw, 0:H])
        xT_nt = nl.ndarray((P, HT, tw), dtype=x.dtype, buffer=nl.sbuf)
        _transpose_tiles(xT_nt, x_strip, idents[nt], HT, tw)
        xT_strips.append(xT_nt)

    # Load full routing weights comb [T, E] once into SBUF.
    comb_sb = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=comb_sb, src=comb)

    # SBUF epilogue accumulators (zero HBM scratch).
    acc = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(acc, value=0.0)
    y_half = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    tmp_h = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    eps_sb = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(eps_sb, value=float(eps))
    ss_local = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    ss_peer = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    r_sb = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    w_sb = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)

    n_groups = HQ // QB
    max_groups_per_pass = max(1, 8 // NT)
    wd_cols = min(H, max_groups_per_pass * QB * CT_N)
    wu = [nl.ndarray((P, UP_G, Ih), dtype=f8, buffer=nl.sbuf) for _ in range(nbuf)]
    wd = [nl.ndarray((P, wd_cols), dtype=f8, buffer=nl.sbuf) for _ in range(nbuf)]
    max_tw = max(tw for _, tw in strip_bounds)
    usb = nl.ndarray((max_tw, Ih), dtype=nl.float32, buffer=nl.sbuf)
    hT_strips = [nl.ndarray((P, IT, tw), dtype=x.dtype, buffer=nl.sbuf) for _, tw in strip_bounds]
    y = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.sbuf)

    for e in range(E):
        nisa.dma_copy(
            dst=usb,
            src=up_scale.ap(pattern=[[0, max_tw], [1, Ih]], offset=e * I + s * Ih),
        )
        ps_up = [nl.ndarray((P, CT_N), dtype=nl.float32, buffer=nl.psum) for _ in range(NT)]
        for g in range(HT // UP_G):
            buf = wu[g % nbuf]
            nisa.dma_copy(
                dst=buf,
                src=up_w.ap(
                    pattern=[[I, P], [P * I, UP_G], [1, Ih]],
                    offset=e * H * I + g * UP_G * P * I + s * Ih,
                ),
                dge_mode=mode,
                engine=engines[g % 2],
            )
            for jj in range(UP_G):
                j = g * UP_G + jj
                for q in range(NQ):
                    w_slice = buf[0:P, jj, q * CT_N : (q + 1) * CT_N]
                    for nt, (_, tw) in enumerate(strip_bounds):
                        nisa.nc_matmul(
                            dst=ps_up[nt][q * CT : q * CT + tw, 0:CT_N],
                            stationary=xT_strips[nt][0:P, j, 0:tw],
                            moving=w_slice,
                            tile_position=(0, q * CT),
                            tile_size=(P, CT),
                        )

        for nt, (_, tw) in enumerate(strip_bounds):
            hpre_s = nl.ndarray((tw, Ih), dtype=nl.float32, buffer=nl.sbuf)
            h_s = nl.ndarray((tw, Ih), dtype=x.dtype, buffer=nl.sbuf)
            for q in range(NQ):
                cols = slice(q * CT_N, (q + 1) * CT_N)
                nisa.tensor_tensor(
                    dst=hpre_s[0:tw, cols],
                    data1=ps_up[nt][q * CT : q * CT + tw, 0:CT_N],
                    data2=usb[0:tw, cols],
                    op=nl.multiply,
                )
            nisa.activation(dst=hpre_s, op=nl.relu, data=hpre_s)
            nisa.activation(dst=h_s, op=nl.square, data=hpre_s)
            _transpose_tiles(hT_strips[nt], h_s, idents[nt], IT, tw)

        # Down projection in 8-PSUM-bank-safe passes (1 pass for NT<=2, 2 passes for NT in {3,4})
        for g0 in range(0, n_groups, max_groups_per_pass):
            ng = min(max_groups_per_pass, n_groups - g0)
            ps_dn = [
                [nl.ndarray((P, CT_N), dtype=nl.float32, buffer=nl.psum) for _ in range(ng)]
                for _ in range(NT)
            ]
            col_start = g0 * QB * CT_N
            col_width = ng * QB * CT_N
            for it in range(IT):
                buf = wd[it % nbuf]
                nisa.dma_copy(
                    dst=buf[0:P, 0:col_width],
                    src=dn_w.ap(
                        pattern=[[H, P], [1, col_width]],
                        offset=(e * I + s * Ih + it * P) * H + col_start,
                    ),
                    dge_mode=mode,
                    engine=engines[it % 2],
                )
                for k_local in range(ng * QB):
                    q = k_local % QB
                    gb = k_local // QB
                    w_slice = buf[0:P, k_local * CT_N : (k_local + 1) * CT_N]
                    for nt, (_, tw) in enumerate(strip_bounds):
                        nisa.nc_matmul(
                            dst=ps_dn[nt][gb][q * CT : q * CT + tw, 0:CT_N],
                            stationary=hT_strips[nt][0:P, it, 0:tw],
                            moving=w_slice,
                            tile_position=(0, q * CT),
                            tile_size=(P, CT),
                        )
            for nt, (t0, tw) in enumerate(strip_bounds):
                for k_local in range(ng * QB):
                    q = k_local % QB
                    gb = k_local // QB
                    c0 = col_start + k_local * CT_N
                    nisa.tensor_copy(
                        dst=y[t0 : t0 + tw, c0 : c0 + CT_N],
                        src=ps_dn[nt][gb][q * CT : q * CT + tw, 0:CT_N],
                    )

        # Half-H LNC=2 SBUF sendrecv epilogue (zero HBM scratch)
        if n_shards == 2:
            nisa.sendrecv(
                src=y[0:T, (1 - s) * Hh : (2 - s) * Hh],
                dst=tmp_h[0:T, 0:Hh],
                send_to_rank=(1 - s),
                recv_from_rank=(1 - s),
                pipe_id=0,
            )
            nisa.tensor_tensor(dst=y_half, data1=y[0:T, s * Hh : (s + 1) * Hh], data2=tmp_h, op=nl.add)
        else:
            nisa.tensor_copy(dst=y_half, src=y)
        nisa.dma_copy(dst=tmp_h, src=down_scale.ap(pattern=[[0, T], [1, Hh]], offset=e * H + s * Hh))
        nisa.tensor_tensor(dst=y_half, data1=y_half, data2=tmp_h, op=nl.multiply)
        nisa.activation_reduce(dst=tmp_h, op=nl.square, data=y_half, reduce_op=nl.add, reduce_res=ss_local)
        if n_shards == 2:
            nisa.sendrecv(
                src=ss_local,
                dst=ss_peer,
                send_to_rank=(1 - s),
                recv_from_rank=(1 - s),
                pipe_id=1,
            )
            nisa.tensor_tensor(dst=ss_local, data1=ss_local, data2=ss_peer, op=nl.add)
        nisa.activation(dst=r_sb, op=nl.rsqrt, data=ss_local, scale=1.0 / H, bias=eps_sb)
        nisa.tensor_copy(dst=w_sb, src=comb_sb[0:T, e : e + 1])
        nisa.tensor_tensor(dst=r_sb, data1=r_sb, data2=w_sb, op=nl.multiply)
        nisa.dma_copy(dst=tmp_h, src=expert_norm.ap(pattern=[[0, T], [1, Hh]], offset=e * H + s * Hh))
        nisa.scalar_tensor_tensor(
            dst=y_half, data=y_half, op0=nl.multiply, operand0=r_sb, op1=nl.multiply, operand1=tmp_h
        )
        nisa.tensor_tensor(dst=acc, data1=acc, data2=y_half, op=nl.add)

    nisa.dma_copy(dst=out[0:T, s * Hh : (s + 1) * Hh], src=acc)
    return out
