# SPDX-License-Identifier: Apache-2.0
"""Prefill attention of a global layer over a flat key buffer, with a per-query key range.

``VLLM_NEURON_ERGO_PREFILL_GLOBAL_FLAT=1``. The segmented KV-parallel kernel walks the block table in
segments; here the blocks the chunk's requests name are gathered once into one flat buffer per rank and a plain
attention runs over it, each query row limited to its own request's keys that are not later than the row.

Layout. With a DCP group of ``W`` ranks and block size ``I``, global position ``p`` lives on rank
``(p // I) % W`` at local slot ``(p // (W * I)) * I + p % I``. A rank's local slots, in order, hold its global
positions in increasing order, so for a query at global position ``p`` the keys it may see on rank ``r`` are a
prefix of the rank's local keys, of length ``visible(p, r)`` (all its slots of the earlier virtual blocks, plus the
part of ``p``'s own block up to ``p`` when ``r`` owns it). A prior that ends inside a block needs nothing special.

Several requests in one chunk. Row ``i`` of the chunk belongs to request ``j`` with ``start_j <= i < start_j +
len_j`` and sits at global position ``prior_j + i - start_j``. The buffer is the request tables one after another,
``NB * I`` slots per request, so the range of row ``i`` is ``[j * NB * I, j * NB * I + visible)``: the lower bound
keeps a row out of every other request's keys. Rows past the last request (padding) get an empty range and output 0.

Merge. Each rank holds its partial ``(o, m, l)`` per gathered head and row (``kernels/prefill_flat.py``). The
statistics are all-gathered (``2 * heads * rows`` floats), every rank forms the weight of its own partial,
``exp(m - M) / sum_r exp(m_r - M) l_r``, scales its unnormalised ``o`` by it, rounds to BF16, and the group
reduce-scatters along heads with FP32 accumulation (``reduce.py``).

The cache must already hold the chunk's own K and V (the caller writes them first). FP8 caches are read through a
BF16 copy of the gathered blocks only, not of the whole pool.
"""

from __future__ import annotations

import torch

from . import reduce as _reduce
from .kernels.prefill_flat import KEY_TILE, MAX_KEYS, flat_attention_partial

NEG = -1.0e30


def flat_keys(num_requests: int, table_width: int, block_size: int) -> int:
    """Length of the flat key buffer: the request tables one after another, padded to the kernel's key tile."""
    n = num_requests * table_width * block_size
    return -(-n // KEY_TILE) * KEY_TILE


def eligible(num_requests: int, table_width: int, block_size: int, heads: int) -> bool:
    """Whether the flat buffer fits the library kernel (else the caller keeps the segmented path)."""
    return flat_keys(num_requests, table_width, block_size) <= MAX_KEYS and heads <= 512


def visible_keys(pos: torch.Tensor, rank: torch.Tensor, world: int, block_size: int) -> torch.Tensor:
    """How many of rank ``rank``'s local keys a query at global position ``pos`` may see (int64, same shape)."""
    vb = torch.div(pos, block_size, rounding_mode="floor")
    off = pos - vb * block_size
    full = torch.div(vb, world, rounding_mode="floor")
    owner = vb - full * world
    # this round's block of a rank below the owner is wholly earlier; the owner's own is cut at the query; later ranks hold none yet
    own = torch.where(rank < owner, torch.full_like(pos, block_size), torch.where(owner == rank, off + 1, torch.zeros_like(pos)))
    return full * block_size + own


def row_ranges(q_lens, prior, rows: int, per_request: int, rank, world: int, block_size: int):
    """Per chunk row: (lower, upper) bounds in the flat buffer, fp32 ``[rows]`` each, and the row's position.

    ``q_lens`` / ``prior`` int ``[R]`` (rows of the chunk per request; global tokens already cached). ``per_request``
    is ``NB * I``.
    """
    q_lens = q_lens.to(torch.int64).reshape(-1)
    prior = prior.to(torch.int64).reshape(-1)
    r = q_lens.shape[0]
    row = torch.arange(rows, device=q_lens.device, dtype=torch.int64)
    end = torch.cumsum(q_lens, dim=0)
    req = (row.unsqueeze(1) >= end.unsqueeze(0)).sum(dim=1)  # [rows], == r for padding rows
    live = req < r
    req = req.clamp(max=r - 1)
    start = end - q_lens
    pos = prior[req] + row - start[req]
    n = visible_keys(pos, rank, world, block_size).clamp(max=per_request)
    lo = req * per_request
    hi = lo + torch.where(live, n, torch.zeros_like(n))
    return lo.to(torch.float32), hi.to(torch.float32), pos


def gather_flat(k_cache, v_cache, block_tables, to_bf16, flat_len: int):
    """Gather the blocks of every request table into ``[Hkv, flat_len, D]`` K and V (BF16 compute dtype).

    ``to_bf16(k_blocks, v_blocks)`` converts the gathered blocks to standard-layout BF16 (identity for a BF16
    cache; the packed-FP8 un-swizzle and dequantisation otherwise). Negative table entries read block 0; the
    bounds keep such slots out of every row's range.
    """
    ids = block_tables.reshape(-1).to(torch.int64).clamp(min=0)
    k, v = to_bf16(k_cache.index_select(0, ids), v_cache.index_select(0, ids))  # [R * NB, Hkv, I, D]
    hkv, d = k.shape[1], k.shape[3]
    k = k.permute(1, 0, 2, 3).reshape(hkv, -1, d)
    v = v.permute(1, 0, 2, 3).reshape(hkv, -1, d)
    pad = flat_len - k.shape[1]
    if pad:
        k = torch.cat([k, k.new_zeros(hkv, pad, d)], dim=1)
        v = torch.cat([v, v.new_zeros(hkv, pad, d)], dim=1)
    return k, v


def merge(o, m, l, group, world: int):
    """Combine the group's partials. ``o`` [Hg, S, D] fp32 unnormalised, ``m`` / ``l`` [Hg, S] -> [Hg / W, S, D] bf16."""
    if world > 1:
        hg, s = m.shape
        stats = group.all_gather(torch.stack([m, l]).reshape(2 * hg, s).contiguous(), dim=0)
        stats = stats.view(world, 2, hg, s)
        top = stats[:, 0].amax(dim=0)
        denom = (torch.exp(stats[:, 0] - top) * stats[:, 1]).sum(dim=0)
    else:
        top, denom = m, l
    w = torch.exp(m - top) / denom.clamp(min=1e-30)
    out = (o * w.unsqueeze(-1)).to(torch.bfloat16)
    if world > 1:
        out = _reduce.reduce_scatter(group, out.contiguous(), is_decode=False, dim=0)
    return out


def flat_global_prefill(
    q, k_cache, v_cache, block_tables, prior_tokens, q_lens, block_size, cp_rank, cp_world_size, cp_group,
    scale, to_bf16=None, tp_out=True,
):
    """Attention of one chunk's rows over the flat local keys, LSE-merged over the DCP group.

    Args:
        q: ``[Nh_local, S, D]`` this rank's query heads for the whole chunk (not gathered).
        k_cache, v_cache: the paged cache, standard layout ``[blocks, Hkv, I, D]`` (or whatever ``to_bf16`` takes).
        block_tables: ``[R, NB]`` this rank's table per request, covering the chunk's own blocks.
        prior_tokens: ``[R]`` global tokens cached before the chunk, per request.
        q_lens: ``[R]`` rows of the chunk per request, in order; rows after their sum are padding.
        cp_rank: this rank's index in the group (tensor, any shape with one element).
    Returns ``[Nh_local, D, S]`` (``tp_out``) or ``[Nh_local, S, D]``, BF16.
    """
    nh, s, d = q.shape
    r, nb = block_tables.shape
    flat = flat_keys(r, nb, block_size)
    if cp_world_size > 1:
        q = cp_group.all_gather(q.contiguous(), dim=0)
    rank = cp_rank.reshape(-1)[0].to(torch.int64) if cp_world_size > 1 else torch.zeros((), dtype=torch.int64, device=q.device)
    lo, hi, _ = row_ranges(q_lens, prior_tokens, s, nb * block_size, rank, cp_world_size, block_size)
    hg = q.shape[0]
    bmin = lo.view(1, s, 1).expand(hg, s, 1).contiguous()
    bmax = hi.view(1, s, 1).expand(hg, s, 1).contiguous()
    k, v = gather_flat(k_cache, v_cache, block_tables, to_bf16 or (lambda a, b: (a, b)), flat)
    o, m, l = flat_attention_partial((q * scale).to(q.dtype), k, v, bmin, bmax)
    out = merge(o, m, l, cp_group, cp_world_size)
    return out.transpose(1, 2) if tp_out else out
