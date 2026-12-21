# SPDX-License-Identifier: Apache-2.0
"""Fused LNC2 NKI kernels for Ergo FP32 RMSNorm and ErgoResidualGate.

Ergo keeps its residual stream in FP32 and runs four FP32 RMSNorms and two
residual gates (``a * branch + b * residual``) per decoder layer. Unfused torch
ops serialize on the vector/GpSimd engines and spill SBUF between ops.

Here ``T`` rows (``T = 32`` in SP prefill, ``T = 1..32`` in plain decode,
``T = 32..128`` in DSpark verify) are sharded across the two physical cores of
an LNC2 logical core and processed in SBUF-resident tiles of up to ``P_TILE = 64``
rows with zero HBM roundtrips between post-norm, residual gate, and pre-norm.
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

P_TILE = 64  # <= 128 partitions; at H=8192 fp32 each tile is 2 MiB (fits 4+ tiles comfortably in 28 MiB SBUF)


def _broadcast_row(src_1_h, dst_t_h):
    """Broadcast a (1, H) SBUF row onto all rows of a (t, H) SBUF tile via nc_stream_shuffle."""
    t, h = dst_t_h.shape
    mask = [0] * 32
    for i in range((t + 31) // 32):
        cur = min(32, t - i * 32)
        nisa.nc_stream_shuffle(
            src=src_1_h[0:1, 0:h],
            dst=dst_t_h[i * 32 : i * 32 + cur, 0:h],
            shuffle_mask=mask,
        )


def _load_fp32_tile(src_hbm, s: int, t: int, h: int):
    """DMA [s:s+t, 0:h] from HBM into an FP32 SBUF tile, casting BF16->FP32 in SBUF when needed."""
    if src_hbm.dtype == nl.float32:
        dst = nl.ndarray((t, h), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=dst, src=src_hbm[nl.ds(s, t), 0:h])
        return dst
    raw = nl.ndarray((t, h), dtype=src_hbm.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=raw, src=src_hbm[nl.ds(s, t), 0:h])
    dst = nl.ndarray((t, h), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=dst, src=raw)
    return dst


def _broadcast_hbm_row(src_1_h, t: int, h: int):
    """Broadcast a (1, H) HBM row into a (t, H) SBUF tile via zero-stride DMA (offloads VectorE)."""
    dst = nl.ndarray((t, h), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=dst, src=src_1_h.ap(pattern=[[0, t], [1, h]], offset=0))
    return dst


def _rmsnorm_in_sbuf(x_fp32, w_bcast, eps_sb, out_dtype=nl.float32, pre_scale_cb=None):
    """Compute ``x * rsqrt(mean(x^2, -1) + eps) * w`` in FP32 SBUF using ScalarE+VectorE fusion.

    ``activation_reduce(square, add)`` + ``activation(rsqrt, scale=1/H, bias=eps)`` run on the
    Scalar Engine so an optional ``pre_scale_cb`` (e.g. ``res_scaled = r_sb * gb_bcast``) can
    overlap on the Vector Engine before ``scalar_tensor_tensor`` fuses ``x * inv_rms * w`` (and
    optional FP32->BF16 cast) in a single Vector Engine pass.
    """
    t, h = x_fp32.shape
    sq = nl.ndarray((t, h), dtype=nl.float32, buffer=nl.sbuf)
    sum_sq = nl.ndarray((t, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation_reduce(
        dst=sq,
        op=nl.square,
        data=x_fp32,
        reduce_op=nl.add,
        reduce_res=sum_sq,
    )
    inv_rms = nl.ndarray((t, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(
        dst=inv_rms,
        op=nl.rsqrt,
        data=sum_sq,
        scale=1.0 / float(h),
        bias=eps_sb,
    )
    extra = pre_scale_cb() if pre_scale_cb is not None else None
    out = nl.ndarray((t, h), dtype=out_dtype, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(
        dst=out,
        data=x_fp32,
        op0=nl.multiply,
        operand0=inv_rms,
        op1=nl.multiply,
        operand1=w_bcast,
    )
    return (out, extra) if pre_scale_cb is not None else out


def _shard_rows(T: int):
    prg, n_prg = nl.program_id(axis=0), nl.num_programs(axes=0)
    if T % n_prg == 0:
        return prg * (T // n_prg), (prg + 1) * (T // n_prg)
    return (0, T) if prg == 0 else (0, 0)


@nki.jit(mode="trace")
def ergo_rmsnorm_kernel(x, weight, eps: float, out_bf16: bool = False):
    """Fused LNC2 FP32 RMSNorm: ``x [T, H]``, ``weight [1, H]`` fp32 -> ``[T, H]`` fp32 or bf16."""
    T, H = x.shape
    out_dtype = nl.bfloat16 if out_bf16 else nl.float32
    out = nl.ndarray((T, H), dtype=out_dtype, buffer=nl.shared_hbm)
    lo, hi = _shard_rows(T)
    if lo == hi:
        return out
    t_max = min(P_TILE, hi - lo)
    w_bcast = _broadcast_hbm_row(weight, t_max, H)
    eps_sb = nl.ndarray((t_max, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=eps_sb, value=float(eps))
    for s in range(lo, hi, P_TILE):
        t = min(P_TILE, hi - s)
        x_sb = _load_fp32_tile(x, s, t, H)
        y_out = _rmsnorm_in_sbuf(x_sb, w_bcast[0:t, 0:H], eps_sb[0:t, 0:1], out_dtype=out_dtype)
        nisa.dma_copy(dst=out[nl.ds(s, t), 0:H], src=y_out)
    return out


@nki.jit(mode="trace")
def ergo_post_norm_gate_kernel(branch, residual, post_w, gate_a, gate_b, eps: float):
    """Fused LNC2 ``gate_a * rms_norm_fp32(branch, post_w, eps) + gate_b * residual`` -> FP32 ``[T, H]``.

    Pre-multiplies ``eff_w = post_w * gate_a`` once on ``(1, H)`` before broadcasting across ``T``.
    """
    T, H = branch.shape
    out = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.shared_hbm)
    lo, hi = _shard_rows(T)
    if lo == hi:
        return out
    t_max = min(P_TILE, hi - lo)
    pw_row = nl.ndarray((1, H), dtype=nl.float32, buffer=nl.sbuf)
    ga_row = nl.ndarray((1, H), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=pw_row, src=post_w[0:1, 0:H])
    nisa.dma_copy(dst=ga_row, src=gate_a[0:1, 0:H])
    eff_w_row = nl.ndarray((1, H), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=eff_w_row, data1=pw_row, data2=ga_row, op=nl.multiply)
    ew_bcast = nl.ndarray((t_max, H), dtype=nl.float32, buffer=nl.sbuf)
    _broadcast_row(eff_w_row, ew_bcast)
    gb_bcast = _broadcast_hbm_row(gate_b, t_max, H)
    eps_sb = nl.ndarray((t_max, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=eps_sb, value=float(eps))
    for s in range(lo, hi, P_TILE):
        t = min(P_TILE, hi - s)
        b_sb = _load_fp32_tile(branch, s, t, H)
        r_sb = _load_fp32_tile(residual, s, t, H)

        def _scale_res():
            rs = nl.ndarray((t, H), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=rs, data1=r_sb, data2=gb_bcast[0:t, 0:H], op=nl.multiply)
            return rs

        norm_scaled, res_scaled = _rmsnorm_in_sbuf(
            b_sb, ew_bcast[0:t, 0:H], eps_sb[0:t, 0:1], pre_scale_cb=_scale_res
        )
        y = nl.ndarray((t, H), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=y, data1=norm_scaled, data2=res_scaled, op=nl.add)
        nisa.dma_copy(dst=out[nl.ds(s, t), 0:H], src=y)
    return out


@nki.jit(mode="trace")
def ergo_post_norm_gate_pre_norm_kernel(
    branch, residual, post_w, gate_a, gate_b, pre_w, eps: float, out_bf16: bool = True
):
    """Fused LNC2 post-norm + residual-gate + next pre-norm (BF16 or FP32).

    Computes:
      ``hidden = gate_a * rms_norm_fp32(branch, post_w, eps) + gate_b * residual`` (FP32)
      ``normed = rms_norm_fp32(hidden, pre_w, eps)`` (BF16 if ``out_bf16`` else FP32)
    in a single SBUF-resident pass with zero HBM roundtrips between gate and pre-norm.
    """
    T, H = branch.shape
    norm_dtype = nl.bfloat16 if out_bf16 else nl.float32
    hidden_out = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.shared_hbm)
    normed_out = nl.ndarray((T, H), dtype=norm_dtype, buffer=nl.shared_hbm)
    lo, hi = _shard_rows(T)
    if lo == hi:
        return hidden_out, normed_out
    t_max = min(P_TILE, hi - lo)
    pw_row = nl.ndarray((1, H), dtype=nl.float32, buffer=nl.sbuf)
    ga_row = nl.ndarray((1, H), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=pw_row, src=post_w[0:1, 0:H])
    nisa.dma_copy(dst=ga_row, src=gate_a[0:1, 0:H])
    eff_w_row = nl.ndarray((1, H), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=eff_w_row, data1=pw_row, data2=ga_row, op=nl.multiply)
    ew_bcast = nl.ndarray((t_max, H), dtype=nl.float32, buffer=nl.sbuf)
    _broadcast_row(eff_w_row, ew_bcast)
    gb_bcast = _broadcast_hbm_row(gate_b, t_max, H)
    pre_bcast = _broadcast_hbm_row(pre_w, t_max, H)
    eps_sb = nl.ndarray((t_max, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=eps_sb, value=float(eps))
    for s in range(lo, hi, P_TILE):
        t = min(P_TILE, hi - s)
        b_sb = _load_fp32_tile(branch, s, t, H)
        r_sb = _load_fp32_tile(residual, s, t, H)

        def _scale_res():
            rs = nl.ndarray((t, H), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=rs, data1=r_sb, data2=gb_bcast[0:t, 0:H], op=nl.multiply)
            return rs

        norm_scaled, res_scaled = _rmsnorm_in_sbuf(
            b_sb, ew_bcast[0:t, 0:H], eps_sb[0:t, 0:1], pre_scale_cb=_scale_res
        )
        h_fp32 = nl.ndarray((t, H), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=h_fp32, data1=norm_scaled, data2=res_scaled, op=nl.add)
        nisa.dma_copy(dst=hidden_out[nl.ds(s, t), 0:H], src=h_fp32)
        n_out = _rmsnorm_in_sbuf(h_fp32, pre_bcast[0:t, 0:H], eps_sb[0:t, 0:1], out_dtype=norm_dtype)
        nisa.dma_copy(dst=normed_out[nl.ds(s, t), 0:H], src=n_out)
    return hidden_out, normed_out


@nki.jit(mode="trace")
def ergo_moe_post_norm_gate_kernel(
    routed, shared, residual, shared_w, post_w, gate_a, gate_b, eps: float
):
    """Fused LNC2 MoE epilogue: shared_norm + routed_add + post_ffn_norm + residual_gate.

    Computes:
      ``branch = routed + rms_norm_fp32(shared, shared_w, eps)``
      ``hidden = gate_a * rms_norm_fp32(branch, post_w, eps) + gate_b * residual``
    in a single SBUF-resident pass, eliminating the unfused GpSimd ``shared_norm`` and
    intermediate ``routed + shared_norm`` HBM roundtrip.
    """
    T, H = routed.shape
    out = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.shared_hbm)
    lo, hi = _shard_rows(T)
    if lo == hi:
        return out
    t_max = min(P_TILE, hi - lo)
    pw_row = nl.ndarray((1, H), dtype=nl.float32, buffer=nl.sbuf)
    ga_row = nl.ndarray((1, H), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=pw_row, src=post_w[0:1, 0:H])
    nisa.dma_copy(dst=ga_row, src=gate_a[0:1, 0:H])
    eff_w_row = nl.ndarray((1, H), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=eff_w_row, data1=pw_row, data2=ga_row, op=nl.multiply)
    ew_bcast = nl.ndarray((t_max, H), dtype=nl.float32, buffer=nl.sbuf)
    _broadcast_row(eff_w_row, ew_bcast)
    sw_bcast = _broadcast_hbm_row(shared_w, t_max, H)
    gb_bcast = _broadcast_hbm_row(gate_b, t_max, H)
    eps_sb = nl.ndarray((t_max, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=eps_sb, value=float(eps))
    for s in range(lo, hi, P_TILE):
        t = min(P_TILE, hi - s)
        s_sb = _load_fp32_tile(shared, s, t, H)
        r_sb = _load_fp32_tile(residual, s, t, H)

        def _scale_res():
            rs = nl.ndarray((t, H), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=rs, data1=r_sb, data2=gb_bcast[0:t, 0:H], op=nl.multiply)
            return rs

        s_norm, res_scaled = _rmsnorm_in_sbuf(
            s_sb, sw_bcast[0:t, 0:H], eps_sb[0:t, 0:1], pre_scale_cb=_scale_res
        )
        rt_sb = _load_fp32_tile(routed, s, t, H)
        branch_sb = nl.ndarray((t, H), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=branch_sb, data1=rt_sb, data2=s_norm, op=nl.add)
        norm_scaled = _rmsnorm_in_sbuf(branch_sb, ew_bcast[0:t, 0:H], eps_sb[0:t, 0:1])
        h_fp32 = nl.ndarray((t, H), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=h_fp32, data1=norm_scaled, data2=res_scaled, op=nl.add)
        nisa.dma_copy(dst=out[nl.ds(s, t), 0:H], src=h_fp32)
    return out


@nki.jit(mode="trace")
def ergo_moe_post_norm_gate_pre_norm_kernel(
    routed,
    shared,
    residual,
    shared_w,
    post_w,
    gate_a,
    gate_b,
    next_pre_w,
    eps: float,
    next_out_bf16: bool = True,
):
    """Fused LNC2 MoE epilogue + post-FFN norm-gate + next layer input_layernorm (or final norm).

    Computes:
      ``branch = routed + rms_norm_fp32(shared, shared_w, eps)``
      ``hidden = gate_a * rms_norm_fp32(branch, post_w, eps) + gate_b * residual`` (FP32)
      ``next_normed = rms_norm_fp32(hidden, next_pre_w, eps)`` (BF16 or FP32)
    in a single SBUF-resident pass across 63 MoE layers per step (eliminates 190 unfused
    ops and intermediate HBM roundtrips per forward pass).
    """
    T, H = routed.shape
    norm_dtype = nl.bfloat16 if next_out_bf16 else nl.float32
    hidden_out = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.shared_hbm)
    normed_out = nl.ndarray((T, H), dtype=norm_dtype, buffer=nl.shared_hbm)
    lo, hi = _shard_rows(T)
    if lo == hi:
        return hidden_out, normed_out
    t_max = min(P_TILE, hi - lo)
    pw_row = nl.ndarray((1, H), dtype=nl.float32, buffer=nl.sbuf)
    ga_row = nl.ndarray((1, H), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=pw_row, src=post_w[0:1, 0:H])
    nisa.dma_copy(dst=ga_row, src=gate_a[0:1, 0:H])
    eff_w_row = nl.ndarray((1, H), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=eff_w_row, data1=pw_row, data2=ga_row, op=nl.multiply)
    ew_bcast = nl.ndarray((t_max, H), dtype=nl.float32, buffer=nl.sbuf)
    _broadcast_row(eff_w_row, ew_bcast)
    sw_bcast = _broadcast_hbm_row(shared_w, t_max, H)
    gb_bcast = _broadcast_hbm_row(gate_b, t_max, H)
    next_bcast = _broadcast_hbm_row(next_pre_w, t_max, H)
    eps_sb = nl.ndarray((t_max, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=eps_sb, value=float(eps))
    for s in range(lo, hi, P_TILE):
        t = min(P_TILE, hi - s)
        s_sb = _load_fp32_tile(shared, s, t, H)
        r_sb = _load_fp32_tile(residual, s, t, H)

        def _scale_res():
            rs = nl.ndarray((t, H), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=rs, data1=r_sb, data2=gb_bcast[0:t, 0:H], op=nl.multiply)
            return rs

        s_norm, res_scaled = _rmsnorm_in_sbuf(
            s_sb, sw_bcast[0:t, 0:H], eps_sb[0:t, 0:1], pre_scale_cb=_scale_res
        )
        rt_sb = _load_fp32_tile(routed, s, t, H)
        branch_sb = nl.ndarray((t, H), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=branch_sb, data1=rt_sb, data2=s_norm, op=nl.add)
        norm_scaled = _rmsnorm_in_sbuf(branch_sb, ew_bcast[0:t, 0:H], eps_sb[0:t, 0:1])
        h_fp32 = nl.ndarray((t, H), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=h_fp32, data1=norm_scaled, data2=res_scaled, op=nl.add)
        nisa.dma_copy(dst=hidden_out[nl.ds(s, t), 0:H], src=h_fp32)
        n_out = _rmsnorm_in_sbuf(h_fp32, next_bcast[0:t, 0:H], eps_sb[0:t, 0:1], out_dtype=norm_dtype)
        nisa.dma_copy(dst=normed_out[nl.ds(s, t), 0:H], src=n_out)
    return hidden_out, normed_out
