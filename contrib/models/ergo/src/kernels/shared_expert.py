# SPDX-License-Identifier: Apache-2.0
"""Fused LNC=2 Shared-Expert MLP Kernel (K1c) for Amazon Ergo decode/verify (``1 <= T <= 128``).

Across all 63 MoE layers of Ergo (``hidden_size=8192``, ``shared_intermediate_size=8192``,
``TP=64`` -> local ``n = 128`` columns per rank), the unfused path runs separate ops for::

    shared = relu(x @ shared_up).square().to(x.dtype) @ shared_down

writing and re-reading the ``[T, n]`` intermediate through HBM.

Because ``n = 128`` fits in a single Trn2 partition tile (``P = 128``),
``ergo_shared_expert_kernel`` fuses the entire shared expert on LNC=2 with zero HBM scratch:

1. Up-projection H-split across both physical cores (``Hh = H // 2 = 4096``):
   each core accumulates partial ``u_s = x[:, H_s] @ shared_up[H_s, :]`` in PSUM and
   exchanges the tiny ``[T, n]`` FP32 partial directly in SBUF via ``nisa.sendrecv``.
2. In-SBUF ``relu2(u_0 + u_1)`` -> BF16 (matching PyTorch BF16 intermediate rounding).
3. Down-projection output-H-split across both physical cores (``Hh = 4096`` cols per core):
   each core computes ``a @ shared_down[:, col_off : col_off + Hh]`` and writes its
   disjoint half directly to ``shared_out``.
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl
import torch

P = 128


@nki.jit(mode="trace")
def ergo_shared_expert_kernel(
    x,
    shared_up,
    shared_down,
):
    """Fused LNC=2 shared expert ``relu2(x @ shared_up) @ shared_down`` (``1 <= T <= 128``).

    Args:
        x: bf16 ``[T, H]`` pre-FFN normalized hidden states.
        shared_up: bf16 ``[H, n]`` TP-sharded shared up-projection (``n % 128 == 0``, ``n <= 512``).
        shared_down: bf16 ``[n, H]`` TP-sharded shared down-projection.

    Returns:
        bf16 ``[T, H]`` partial shared-expert output (reduced across TP via ``reduce.py``).
    """
    T, H = x.shape
    _, n = shared_up.shape
    s = nl.program_id(axis=0)
    n_shards = nl.num_programs(axes=0)
    assert n_shards in (1, 2)
    assert 1 <= T <= P
    assert H % n_shards == 0
    Hh = H // n_shards
    assert Hh % P == 0
    assert n % P == 0 and 1 <= n <= 512
    HT = Hh // P
    NT = n // P
    col_off = s * Hh

    shared_out = nl.ndarray((T, H), dtype=x.dtype, buffer=nl.shared_hbm)

    # 1) Load core s's Hh slice of x and compute partial up-projection [T, Hh] @ [Hh, n]
    x_sb = nl.ndarray((T, Hh), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_sb, src=x[0:T, col_off : col_off + Hh])

    ident = nl.shared_identity_matrix(T, dtype=x.dtype)
    TS = ((T + 1) // 2) * 2
    ps_u = nl.ndarray((T, n), dtype=nl.float32, buffer=nl.psum)
    w_up_tile = nl.ndarray((P, n), dtype=x.dtype, buffer=nl.sbuf)
    for j in range(HT):
        row0 = col_off + j * P
        nisa.dma_copy(dst=w_up_tile, src=shared_up[row0 : row0 + P, 0:n])
        tp = nl.ndarray((P, TS), dtype=x.dtype, buffer=nl.psum)
        nisa.nc_matmul(
            dst=tp[0:P, 0:T],
            stationary=x_sb[0:T, j * P : (j + 1) * P],
            moving=ident,
            is_transpose=True,
        )
        x_t = nl.ndarray((P, T), dtype=x.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=x_t, src=tp[0:P, 0:T])
        nisa.nc_matmul(dst=ps_u, stationary=x_t, moving=w_up_tile)

    u_sb = nl.ndarray((T, n), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=u_sb, src=ps_u)

    # SBUF-to-SBUF partial sum exchange across LNC=2 cores (zero HBM scratch)
    if n_shards == 2:
        u_peer = nl.ndarray((T, n), dtype=nl.float32, buffer=nl.sbuf)
        nisa.sendrecv(
            src=u_sb,
            dst=u_peer,
            send_to_rank=(1 - s),
            recv_from_rank=(1 - s),
            pipe_id=0,
        )
        nisa.tensor_tensor(dst=u_sb, data1=u_sb, data2=u_peer, op=nl.add)

    # 2) In-SBUF relu2(u) -> bf16 (matches PyTorch bf16 intermediate semantics)
    u_bf16 = nl.ndarray((T, n), dtype=x.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=u_bf16, src=u_sb)
    a_fp32 = nl.ndarray((T, n), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=a_fp32, op=nl.relu, data=u_bf16)
    nisa.activation(dst=a_fp32, op=nl.square, data=a_fp32)
    a_bf16 = nl.ndarray((T, n), dtype=x.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=a_bf16, src=a_fp32)

    # Pre-transpose a_bf16 tiles [T, P] -> a_t[k, P, T] once per k < NT
    a_t_tiles = []
    for k in range(NT):
        tp_a = nl.ndarray((P, TS), dtype=x.dtype, buffer=nl.psum)
        nisa.nc_matmul(
            dst=tp_a[0:P, 0:T],
            stationary=a_bf16[0:T, k * P : (k + 1) * P],
            moving=ident,
            is_transpose=True,
        )
        a_t = nl.ndarray((P, T), dtype=x.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=a_t, src=tp_a[0:P, 0:T])
        a_t_tiles.append(a_t)

    # 3) Down-projection output-H-split: core s writes disjoint columns [col_off : col_off + Hh]
    tile_c = 512 if (Hh % 512 == 0) else P
    num_ct = Hh // tile_c
    w_dn_tile = nl.ndarray((P, tile_c), dtype=x.dtype, buffer=nl.sbuf)
    for c_idx in range(num_ct):
        c0 = col_off + c_idx * tile_c
        ps_d = nl.ndarray((T, tile_c), dtype=nl.float32, buffer=nl.psum)
        for k in range(NT):
            nisa.dma_copy(dst=w_dn_tile, src=shared_down[k * P : (k + 1) * P, c0 : c0 + tile_c])
            nisa.nc_matmul(dst=ps_d, stationary=a_t_tiles[k], moving=w_dn_tile)
        out_tile = nl.ndarray((T, tile_c), dtype=x.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=out_tile, src=ps_d)
        nisa.dma_copy(dst=shared_out[0:T, c0 : c0 + tile_c], src=out_tile)

    return shared_out


def shared_expert_reference(
    x: torch.Tensor,
    shared_up: torch.Tensor,
    shared_down: torch.Tensor,
) -> torch.Tensor:
    """Exact PyTorch reference matching ``ErgoMoE.forward_shared``."""
    u = x @ shared_up
    a = torch.relu(u).square().to(x.dtype)
    return a @ shared_down
