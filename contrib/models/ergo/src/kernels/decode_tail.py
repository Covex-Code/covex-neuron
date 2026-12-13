# SPDX-License-Identifier: Apache-2.0
"""Trn2 Fused Decode Tail for Amazon Ergo: final fp32 RMSNorm + local lm_head + SBUF selection.

Hardware guardrails (Trn2 / NeuronCore-v3):
* Standalone ``nki`` / ``nki.language`` / ``nki.isa`` only.
* NEVER uses ``nisa.topk`` (gen3 / Trn3-only).
* For ``all_greedy``: fuses ``ErgoRMSNorm`` (fp32) + ``lm_head`` GEMM
  (``[T, H] @ [H, V_s]``) + local SBUF row-max value reduction inside NKI, then
  resolves the global argmax across 64 ranks in one tiny ``[T, 2]`` collective.
* For non-greedy ``top_k <= 256``: fuses ``ErgoRMSNorm`` + ``lm_head`` GEMM
  and delegates to Trn2-compatible ``TopkMethod.ROTATIONAL`` via ``Sampler``.
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl
import torch
import torch.distributed as dist

P = 128
CT_N = 512


@nki.jit(mode="trace")
def ergo_fused_norm_lm_head_kernel(
    hidden_states,
    norm_weight,
    lm_head_weight_t,
    eps: float = 1e-12,
):
    """Fused final fp32 ErgoRMSNorm + local lm_head GEMM on LNC=2 (``T <= 128``).

    Args:
        hidden_states: fp32 ``[T, H]`` final hidden states.
        norm_weight: fp32 ``[H]`` final RMSNorm scale.
        lm_head_weight_t: bf16 ``[H, V_s]`` transposed local vocab shard weight
            (e.g. ``[8192, 4096]`` at TP=64).
        eps: RMSNorm epsilon (``1e-12``).

    Returns:
        ``(logits_out bf16 [T, V_s], local_max_vals fp32 [T, 1])``.
    """
    T, H = hidden_states.shape
    _, V_s = lm_head_weight_t.shape
    s = nl.program_id(axis=0)
    n_shards = nl.num_programs(axes=0)
    assert 1 <= T <= P
    assert H % n_shards == 0 and V_s % CT_N == 0
    Hh = H // n_shards
    assert Hh % P == 0
    HT = Hh // P
    NV = V_s // CT_N
    col_off = s * Hh

    logits_out = nl.ndarray((T, V_s), dtype=lm_head_weight_t.dtype, buffer=nl.shared_hbm)
    local_max_out = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    ss_scratch = nl.ndarray((n_shards, T, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    logits_scratch = nl.ndarray((n_shards, T, V_s), dtype=nl.float32, buffer=nl.shared_hbm)

    eps_sb = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(eps_sb, value=eps)

    # 1) Final fp32 RMSNorm split across LNC=2 cores
    h_sb = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=h_sb, src=hidden_states[0:T, col_off : col_off + Hh])
    sq = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    ss = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation_reduce(dst=sq, op=nl.square, data=h_sb, reduce_op=nl.add, reduce_res=ss)

    if n_shards > 1:
        nisa.dma_copy(dst=ss_scratch[s, 0:T, 0:1], src=ss)
        nisa.core_barrier(ss_scratch, (0, 1))
        s0 = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
        s1 = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=s0, src=ss_scratch[0, 0:T, 0:1])
        nisa.dma_copy(dst=s1, src=ss_scratch[1, 0:T, 0:1])
        nisa.tensor_tensor(dst=ss, data1=s0, data2=s1, op=nl.add)

    r = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=r, op=nl.rsqrt, data=ss, scale=1.0 / H, bias=eps_sb)
    w_sb = nl.ndarray((T, Hh), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=w_sb, src=norm_weight.ap(pattern=[[0, T], [1, Hh]], offset=col_off))
    nisa.scalar_tensor_tensor(
        dst=h_sb, data=h_sb, op0=nl.multiply, operand0=r, op1=nl.multiply, operand1=w_sb
    )
    h_bf16 = nl.ndarray((T, Hh), dtype=lm_head_weight_t.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=h_bf16, src=h_sb)

    # 2) Local lm_head GEMM over core s's Hh slice: [T, Hh] @ [Hh, V_s]
    ident = nl.shared_identity_matrix(T, dtype=lm_head_weight_t.dtype)
    TS = ((T + 1) // 2) * 2
    # Process V_s in 4-bank (2048-col) groups to stay well within 8 PSUM banks
    for v0 in range(0, NV, 4):
        nv = min(4, NV - v0)
        ps = [nl.ndarray((T, CT_N), dtype=nl.float32, buffer=nl.psum) for _ in range(nv)]
        c_start = v0 * CT_N
        c_width = nv * CT_N
        w_tile = nl.ndarray((P, c_width), dtype=lm_head_weight_t.dtype, buffer=nl.sbuf)
        for j in range(HT):
            row0 = col_off + j * P
            nisa.dma_copy(
                dst=w_tile,
                src=lm_head_weight_t[row0 : row0 + P, c_start : c_start + c_width],
            )
            tp = nl.ndarray((P, TS), dtype=lm_head_weight_t.dtype, buffer=nl.psum)
            nisa.nc_matmul(
                dst=tp[0:P, 0:T],
                stationary=h_bf16[0:T, j * P : (j + 1) * P],
                moving=ident,
                is_transpose=True,
            )
            x_t = nl.ndarray((P, T), dtype=lm_head_weight_t.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=x_t, src=tp[0:P, 0:T])
            for vv in range(nv):
                nisa.nc_matmul(
                    dst=ps[vv],
                    stationary=x_t,
                    moving=w_tile[0:P, vv * CT_N : (vv + 1) * CT_N],
                )
        for vv in range(nv):
            c0 = c_start + vv * CT_N
            tmp_sb = nl.ndarray((T, CT_N), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=tmp_sb, src=ps[vv])
            nisa.dma_copy(dst=logits_scratch[s, 0:T, c0 : c0 + CT_N], src=tmp_sb)

    if n_shards > 1:
        nisa.core_barrier(logits_scratch, (0, 1))

    # 3) Core 0 reduces the 2 physical cores' partial logits, writes bf16 logits,
    #    and computes SBUF row-max via Trn2-valid nisa.tensor_reduce (no nisa.topk!).
    if s == 0:
        l0 = nl.ndarray((T, V_s), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=l0, src=logits_scratch[0, 0:T, 0:V_s])
        if n_shards > 1:
            l1 = nl.ndarray((T, V_s), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=l1, src=logits_scratch[1, 0:T, 0:V_s])
            nisa.tensor_tensor(dst=l0, data1=l0, data2=l1, op=nl.add)
        l_bf16 = nl.ndarray((T, V_s), dtype=lm_head_weight_t.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=l_bf16, src=l0)
        nisa.dma_copy(dst=logits_out, src=l_bf16)

        row_max = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=row_max, op=nl.max, data=l0, axis=1)
        nisa.dma_copy(dst=local_max_out, src=row_max)

    if n_shards > 1:
        nisa.core_barrier(logits_out, (0, 1))
        nisa.core_barrier(local_max_out, (0, 1))

    return logits_out, local_max_out


def greedy_argmax_from_sharded_logits(
    logits_shard: torch.Tensor,
    local_max_vals: torch.Tensor,
    tp_group,
    tp_rank: torch.Tensor | None = None,
) -> torch.Tensor:
    """Resolve global greedy argmax across TP ranks in one tiny collective."""
    V_s = logits_shard.shape[-1]
    local_idx = logits_shard.argmax(dim=-1)  # [T]
    if tp_group is None or tp_group.world_size <= 1:
        return local_idx.to(torch.int32)

    pg = tp_group.device_group
    rank_t = (
        tp_rank.to(torch.int64).reshape(1)
        if tp_rank is not None
        else tp_group.rank_in_group_tensor.to(torch.int64).reshape(1)
    )
    global_idx = local_idx.to(torch.int64) + rank_t * V_s
    local_vals = local_max_vals.squeeze(-1).float()
    global_max = local_vals.clone()
    dist.all_reduce(global_max, op=dist.ReduceOp.MAX, group=pg)
    winner_idx = torch.where(
        local_vals >= global_max, global_idx, torch.full_like(global_idx, -1)
    )
    dist.all_reduce(winner_idx, op=dist.ReduceOp.MAX, group=pg)
    return winner_idx.to(torch.int32)
