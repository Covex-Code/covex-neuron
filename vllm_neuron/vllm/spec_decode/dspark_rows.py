# SPDX-License-Identifier: Apache-2.0
"""DSpark verify steps on a fixed row budget (``VLLM_NEURON_DSPARK_ROWS``).

Without the switch a verify step has ``bucket x (K + 1)`` rows: every request drafts the server's K. With it the
verify graph has a fixed number of rows (one graph per entry of the list, for example ``32,64,128``), and the
scheduler shares those rows among the running requests each step:

* the rows of a step are the live requests' rows, one row for each padding request of the request bucket, and
  padding after them; the graph takes the smallest listed row count that holds them;
* every request gets the same number of drafts while they fit; when they do not, the requests whose last block
  was fully accepted come first, and a request left without drafts decodes plain in the same step;
* when no request would get a draft (more requests than rows), the step is the plain decode step.

This module holds the pure parts: parsing, the sharing rule, the list of graphs a server can reach, and the
index arrays of one step. The scheduler (``vllm_neuron/vllm/core/scheduler.py``) cuts each request's drafts with
:func:`plan_step`; the runner builds the step with :func:`build_layout`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

# The decode MoE path serves up to this many rows of one step (up to 256 rows via MXFP4 e5m2_rows_vector /
# Ergo _ROWS_MAX_T = 256, enabling full K=7 verify at B=32); more rows leave it for the prefill kernel.
MAX_ROWS = 256

ENV = "VLLM_NEURON_DSPARK_ROWS"


def parse_bucket_map(text: str) -> dict[int, int] | None:
    """Parse per-bucket row mapping ``"1:8,4:32,8:64,32:128"`` into ``{bucket: rows}``, or ``None`` for bare lists.

    Each ``bucket:rows`` entry assigns an exact verify row graph to that sequence bucket, avoiding unused
    Cartesian ``(bucket, smaller_rows)`` graphs and saving both HBM and compile time.

    Raises:
        ValueError: Mixed bare/mapped entries, invalid integers, ``rows <= bucket``, ``rows > MAX_ROWS``,
            non-ascending buckets, or decreasing rows.

    Example:
        >>> parse_bucket_map("1:8,4:32,8:64,32:128")
        {1: 8, 4: 32, 8: 64, 32: 128}
        >>> parse_bucket_map("32,64,128") is None
        True
    """
    text = (text or "").strip()
    if not text or ":" not in text:
        return None
    out: dict[int, int] = {}
    prev_b = 0
    prev_r = 0
    for item in text.split(","):
        item = item.strip()
        parts = item.split(":")
        if len(parts) != 2 or not parts[0].strip().isdigit() or not parts[1].strip().isdigit():
            raise ValueError(
                f"{ENV} bucket mapping entries must be 'bucket:rows' (e.g. '1:8,4:32,8:64,32:128'), got {text!r}"
            )
        b, r = int(parts[0].strip()), int(parts[1].strip())
        if b < 1 or r < 2 or r > MAX_ROWS or r <= b:
            raise ValueError(
                f"{ENV} entry '{b}:{r}' must satisfy 1 <= bucket < rows <= {MAX_ROWS}, got {text!r}"
            )
        if b <= prev_b:
            raise ValueError(f"{ENV} bucket keys must strictly ascend, got {text!r}")
        if r < prev_r:
            raise ValueError(f"{ENV} mapped row counts must be non-decreasing, got {text!r}")
        out[b] = r
        prev_b, prev_r = b, r
    return out


def parse_rows(text: str) -> tuple[int, ...]:
    """Parse ``"32,64,128"`` or ``"1:8,4:32,8:64,32:128"`` into ascending unique verify row counts; empty is off.

    Raises:
        ValueError: An entry is not a positive whole number, the list does not ascend, or an entry is above
            :data:`MAX_ROWS`.

    Example:
        >>> parse_rows(" 32, 64,128 ")
        (32, 64, 128)
        >>> parse_rows("1:8,4:32,8:64,32:128")
        (8, 32, 64, 128)
        >>> parse_rows("")
        ()
    """
    text = (text or "").strip()
    if not text:
        return ()
    if ":" in text:
        bmap = parse_bucket_map(text)
        return tuple(sorted(set(bmap.values()))) if bmap else ()
    out = []
    for item in text.split(","):
        item = item.strip()
        if not item.isdigit() or int(item) < 2:
            raise ValueError(f"{ENV} must be a list of row counts such as '32,64,128', got {text!r}")
        out.append(int(item))
    if any(b <= a for a, b in zip(out, out[1:])):
        raise ValueError(f"{ENV} entries must ascend, got {text!r}")
    if out[-1] > MAX_ROWS:
        raise ValueError(
            f"{ENV} entries must be at most {MAX_ROWS} rows (what the decode MoE path serves), got {text!r}"
        )
    return tuple(out)


def padded_requests(n: int, buckets: Sequence[int]) -> int:
    """The request bucket of ``n`` live requests: the smallest bucket that holds them, else ``n``.

    Example:
        >>> [padded_requests(n, [1, 2, 4, 8, 32]) for n in (1, 3, 8, 9, 33)]
        [1, 4, 8, 32, 33]
    """
    for b in sorted(buckets):
        if b >= n:
            return b
    return n


def graph_rows_for(
    rows: int,
    graphs: Sequence[int],
    *,
    padded_reqs: int | None = None,
    bucket_map: dict[int, int] | None = None,
) -> int | None:
    """The smallest listed row count that holds ``rows`` (or exact mapped graph when ``bucket_map`` is set).

    Example:
        >>> graph_rows_for(20, (32, 64)), graph_rows_for(33, (32, 64)), graph_rows_for(65, (32, 64))
        (32, 64, None)
    """
    if bucket_map is not None:
        g = bucket_map.get(padded_reqs) if padded_reqs is not None else None
        return g if (g is not None and rows <= g) else None
    for g in graphs:
        if g >= rows:
            return g
    return None


def share_rows(caps: Sequence[int], free: int) -> list[int]:
    """Share ``free`` draft rows among requests, in rank order (best first); ``caps[i]`` is what request i can take.

    Every request gets the same number while they fit (the largest level L with ``sum(min(cap, L)) <= free``);
    the rows left go to the first requests, each up to its cap: a few long blocks and many short ones, the long ones
    for the best ranked.

    Example:
        >>> share_rows([7, 7, 7], 30)  # all fit at 7? 21 <= 30
        [7, 7, 7]
        >>> share_rows([7, 7, 7, 7], 10)  # level 2 uses 8, two rows left go to the first request
        [4, 2, 2, 2]
        >>> share_rows([7, 7, 7], 2)  # fewer rows than requests: the first two get one draft
        [1, 1, 0]
        >>> share_rows([0, 7, 2], 6)
        [0, 4, 2]
    """
    caps = [max(0, int(c)) for c in caps]
    free = max(0, int(free))
    out = [0] * len(caps)
    if not caps or free == 0:
        return out
    level = 0
    while level < max(caps) and sum(min(c, level + 1) for c in caps) <= free:
        level += 1
    out = [min(c, level) for c in caps]
    left = free - sum(out)
    for i, c in enumerate(caps):
        if left <= 0:
            break
        # fewer rows than requests: one draft each for the first ones (the first draft is the likeliest to be accepted)
        give = min(c - out[i], left if level else 1)
        out[i] += give
        left -= give
    return out


def share_rows_adaptive(
    caps: Sequence[int],
    free: int,
    p_accept: Sequence[float],
) -> list[int]:
    """Share free draft rows across requests via proportional-fair marginal utility.

    Each request i has an estimated per-token geometric acceptance probability
    p_accept[i] in (0, 1), so giving it d drafts yields expected committed tokens
    E_i(d) = 1 + sum_{j=1..d} p_i^j.

    1. When free covers at least one draft per eligible request (caps[i] > 0), every
       eligible request starts with a 1-draft floor. That prevents bandit starvation, preserves
       tail per-user latency (P90 tok/s/user), and keeps acceptance estimates fresh every step.
    2. Remaining rows are assigned greedily to maximize the concave proportional-fairness
       objective sum_i log(E_i(d_i)): each marginal step picks the uncapped request with the
       largest relative gain log(1 + p_i^(d_i + 1) / E_i(d_i)) (equivalently largest
       p_i^(d_i + 1) / E_i(d_i)), breaking ties by input order (rank order).

    When all p_accept[i] are equal, this reduces to exact round-robin water-filling.

    Example:
        >>> share_rows_adaptive([7, 7, 7, 7], 10, [0.7, 0.7, 0.7, 0.7])
        [3, 3, 2, 2]
        >>> share_rows_adaptive([7, 7, 7, 7], 10, [0.95, 0.90, 0.20, 0.20])
        [4, 4, 1, 1]
    """
    caps = [max(0, int(c)) for c in caps]
    free = max(0, int(free))
    n = len(caps)
    out = [0] * n
    if n == 0 or free == 0:
        return out
    if sum(caps) <= free:
        return list(caps)

    probs = [min(0.99, max(0.01, float(p))) for p in p_accept]
    exp_tok = [1.0] * n
    next_pow = list(probs)
    left = free

    # Pass 1: 1-draft exploration / P90-fairness floor when budget allows.
    eligible = [i for i, c in enumerate(caps) if c > 0]
    if len(eligible) <= left:
        for i in eligible:
            out[i] = 1
            exp_tok[i] += next_pow[i]
            next_pow[i] *= probs[i]
        left -= len(eligible)
    else:
        for i in eligible[:left]:
            out[i] = 1
        return out

    # Pass 2: exact concave maximization of sum_i log(E_i(d_i)).
    while left > 0:
        best_i = -1
        best_gain = -1.0
        for i in range(n):
            if out[i] >= caps[i]:
                continue
            gain = next_pow[i] / exp_tok[i]
            if gain > best_gain:
                best_gain = gain
                best_i = i
        if best_i < 0:
            break
        out[best_i] += 1
        exp_tok[best_i] += next_pow[best_i]
        next_pow[best_i] *= probs[best_i]
        left -= 1

    return out


@dataclass(frozen=True)
class RowPlan:
    """What one verify step does: the graph's row count, the request bucket, and each request's drafts."""

    graph_rows: int
    padded_reqs: int
    drafts: tuple[int, ...]  # per request, in the order given to plan_step

    @property
    def live_rows(self) -> int:
        return len(self.drafts) + sum(self.drafts)


def plan_step(
    avail: Sequence[int],
    k: int,
    graphs: Sequence[int],
    buckets: Sequence[int],
    rank: Sequence[int] | None = None,
    p_accept: Sequence[float] | None = None,
    *,
    bucket_map: dict[int, int] | None = None,
) -> RowPlan | None:
    """Plan a verify step: how many drafts each request takes, and which graph runs it. None = plain decode step.

    ``avail[i]`` is the drafts request i has (0 for a request that has none yet), ``k`` the most one request may
    use, ``graphs`` the listed row counts, ``buckets`` the request buckets, ``rank`` the request indices best first
    (default: in order; the best are the requests whose last block was fully accepted). When ``bucket_map`` is
    provided, each request bucket uses its exact mapped row graph instead of picking from ``graphs``.

    The rows of the step are one per live request plus its drafts, one per padding request of the bucket, and
    padding up to the graph. The graph is the smallest listed row count that holds every wanted draft; when even
    the largest cannot, the requests share the rows of the largest (:func:`share_rows`).

    Example (graphs 32, 64, 128; K = 7; buckets 1, 2, 4, 8, 16, 32):
        >>> g, b = (32, 64, 128), (1, 2, 4, 8, 16, 32)
        >>> p = plan_step([7], 7, g, b)  # one request: 8 rows, the 32-row graph
        >>> (p.graph_rows, p.padded_reqs, p.drafts)
        (32, 1, (7,))
        >>> p = plan_step([7] * 24, 7, g, b)  # 24 requests, 8 padding: 128 rows, drafts of 4 and 5
        >>> (p.graph_rows, p.padded_reqs, sorted(set(p.drafts)), p.live_rows + 8)
        (128, 32, [4], 128)
        >>> plan_step([7] * 40, 7, (64,), (64,)) is None  # 40 requests, 24 padding rows: 64 rows hold no draft
        True
    """
    n = len(avail)
    if n == 0 or (not graphs and not bucket_map):
        return None
    padded = padded_requests(n, buckets)
    pad_rows = padded - n
    caps = [min(k, max(0, int(a))) for a in avail]
    if sum(caps) == 0:
        return None
    want = n + sum(caps) + pad_rows
    if bucket_map is not None:
        graph = bucket_map.get(padded)
        if graph is None:
            return None
        if want <= graph:
            return RowPlan(graph, padded, tuple(caps))
    else:
        graph = graph_rows_for(want, graphs)
        if graph is not None:
            return RowPlan(graph, padded, tuple(caps))
        graph = graphs[-1]
    free = graph - pad_rows - n
    if free < 1:
        return None
    order = list(rank) if rank is not None else list(range(n))
    if p_accept is not None:
        given = share_rows_adaptive(
            [caps[i] for i in order], free, [p_accept[i] for i in order]
        )
    else:
        given = share_rows([caps[i] for i in order], free)
    drafts = [0] * n
    for i, d in zip(order, given):
        drafts[i] = d
    if sum(drafts) == 0:
        return None
    return RowPlan(graph, padded, tuple(drafts))


def reachable_graphs(
    k: int,
    graphs: Sequence[int],
    buckets: Sequence[int],
    max_num_seqs: int,
    *,
    bucket_map: dict[int, int] | None = None,
) -> list[tuple[int, int]]:
    """Every ``(request bucket, graph rows)`` pair a verify step can take: what the warm-up compiles.

    A step with ``n`` live requests has between ``n + 1`` (one draft) and ``min(n * (K + 1), budget)`` rows, plus
    the padding requests' rows; the graphs it can take are the listed row counts from the smallest that holds the
    first to the smallest that holds the last. With ``bucket_map``, each reachable request bucket maps to at most
    one exact row graph.

    Example:
        >>> reachable_graphs(7, (32, 64, 128), (1, 2, 4, 8, 16, 32), 32)
        [(1, 32), (2, 32), (4, 32), (8, 32), (8, 64), (16, 32), (16, 64), (16, 128), (32, 64), (32, 128)]
    """
    if bucket_map is not None:
        seen = sorted({padded_requests(n, buckets) for n in range(1, max_num_seqs + 1)})
        return [(b, bucket_map[b]) for b in seen if b in bucket_map and bucket_map[b] > b]
    out: set[tuple[int, int]] = set()
    if not graphs:
        return []
    top = graphs[-1]
    for n in range(1, max_num_seqs + 1):
        padded = padded_requests(n, buckets)
        pad_rows = padded - n
        lo = n + 1 + pad_rows
        hi = min(n * (k + 1) + pad_rows, top)
        if lo > hi:
            continue
        first, last = graph_rows_for(lo, graphs), graph_rows_for(hi, graphs)
        if first is None or last is None:
            continue
        out.update((padded, g) for g in graphs if first <= g <= last)
    return sorted(out)


@dataclass
class RowLayout:
    """The index arrays of one verify step on a row graph (numpy, request-major, all of fixed shape per graph).

    ``row_req`` [graph_rows]: the request slot of each row (padding rows name the last slot).
    ``num_draft`` [padded_reqs]: drafts of each slot (0 for padding slots).
    ``cu_draft`` / ``cu_sampled`` [padded_reqs]: running totals of drafts and of ``drafts + 1``.
    ``bonus`` [padded_reqs]: the row of each slot's last sampled token.
    ``target`` [graph_rows - padded_reqs]: the row of each draft's target token (padding entries name row 0).
    ``live_rows``: rows of the live requests; the rest are the padding slots' rows and padding.
    """

    graph_rows: int
    padded_reqs: int
    row_req: np.ndarray
    num_draft: np.ndarray
    cu_draft: np.ndarray
    cu_sampled: np.ndarray
    bonus: np.ndarray
    target: np.ndarray
    live_rows: int

    def draft_source_indices(self, k: int) -> np.ndarray:
        """Flat gather indices ``[graph_rows]`` int64 into a ``[padded_reqs, 1 + k]`` draft tensor.

        Row ``j`` (``0 <= j <= num_draft[i]``) of request slot ``i`` reads ``i * (1 + k) + j``
        (column 0 = anchor/bonus token, columns 1.. = drafts). Trailing padding rows read 0.
        """
        stride = 1 + int(k)
        src = np.zeros(self.graph_rows, dtype=np.int64)
        pos = 0
        for i in range(self.padded_reqs):
            cnt = int(self.num_draft[i]) + 1
            src[pos : pos + cnt] = i * stride + np.arange(cnt, dtype=np.int64)
            pos += cnt
        return src


def build_layout(drafts: Sequence[int], padded_reqs: int, graph_rows: int) -> RowLayout:
    """Index arrays of a step whose live requests hold ``drafts[i]`` drafts each, on a graph of ``graph_rows``.

    Rows run request after request (a request's rows are its anchor and its drafts), then one row for each padding
    slot, then padding rows. Every row is sampled, so the sampler sees ``graph_rows`` rows, and the rejection
    sampler gets one slot per bucket entry.

    Raises:
        ValueError: The rows do not fit the graph.

    Example:
        >>> lay = build_layout([2, 0, 1], 4, 12)
        >>> lay.row_req.tolist()
        [0, 0, 0, 1, 2, 2, 3, 3, 3, 3, 3, 3]
        >>> lay.num_draft.tolist(), lay.cu_draft.tolist(), lay.cu_sampled.tolist()
        ([2, 0, 1, 0], [2, 2, 3, 3], [3, 4, 6, 7])
        >>> lay.bonus.tolist(), lay.target.tolist()
        ([2, 3, 5, 6], [0, 1, 4, 0, 0, 0, 0, 0])
    """
    n = len(drafts)
    if padded_reqs < n:
        raise ValueError(f"{n} requests do not fit {padded_reqs} request slots")
    num_draft = np.zeros(padded_reqs, dtype=np.int64)
    num_draft[:n] = np.asarray(drafts, dtype=np.int64)
    counts = num_draft + 1  # one row for a padding slot too
    total = int(counts.sum())
    if total > graph_rows:
        raise ValueError(f"a step of {total} rows does not fit the {graph_rows}-row graph")
    live = n + int(num_draft.sum())
    row_req = np.full(graph_rows, padded_reqs - 1, dtype=np.int32)
    row_req[:total] = np.repeat(np.arange(padded_reqs, dtype=np.int32), counts)
    cu_draft = np.cumsum(num_draft)
    cu_sampled = np.cumsum(counts)
    bonus = cu_sampled - 1
    target = np.zeros(max(graph_rows - padded_reqs, 0), dtype=np.int64)
    t = 0
    for i in range(n):
        d = int(num_draft[i])
        start = int(cu_sampled[i]) - d - 1
        target[t : t + d] = np.arange(start, start + d)
        t += d
    return RowLayout(graph_rows, padded_reqs, row_req, num_draft, cu_draft, cu_sampled, bonus, target, live)


def validate_config(vllm_config) -> bool:
    """Check the server config against ``VLLM_NEURON_DSPARK_ROWS`` and say whether the switch is on.

    The switch needs DSpark, synchronous scheduling (the drafts of a step are cut on the host, from the drafter's
    last output), and no K table (the table sets K per server; here the rows set the drafts per step) and no synthetic
    acceptance length (it is defined for a fixed number of drafts per step).

    Raises:
        ValueError: The switch is set and one of those does not hold, or the list is malformed.
    """
    from vllm_neuron import envs

    text = envs.VLLM_NEURON_DSPARK_ROWS
    if not parse_rows(text):
        return False
    spec = vllm_config.speculative_config
    if spec is None or getattr(spec, "method", None) != "dspark":
        raise ValueError(f"{ENV} needs speculative decoding with method dspark")
    if envs.VLLM_NEURON_DSPARK_K_TABLE:
        raise ValueError(f"{ENV} replaces VLLM_NEURON_DSPARK_K_TABLE: unset one of them")
    if getattr(spec, "rejection_sample_method", "standard") == "synthetic":
        raise ValueError(f"{ENV} does not combine with rejection_sample_method='synthetic'")
    if getattr(getattr(vllm_config, "parallel_config", None), "data_parallel_size", 1) > 1:
        raise ValueError(f"{ENV} does not combine with data parallelism (an idle rank would run another graph)")
    if vars(vllm_config).get("use_v2_model_runner") is True:
        raise ValueError(f"{ENV} is built for the V1 model runner")
    return True


# Maximum active query tokens per request supported by nkilib attention_block_tkg.
VERIFY_BLOCK_MAX_S = 8


def block_geometry(
    padded_reqs: int,
    graph_rows: int,
    k: int,
    max_s: int = VERIFY_BLOCK_MAX_S,
) -> tuple[int, int]:
    """Fixed ``(num_blocks, block_s)`` for grouped-block DCP verify on ``(padded_reqs, graph_rows)``.

    Depends only on ``(padded_reqs, graph_rows, k)`` so warmup and every runtime step on the
    same row graph keep identical static tensor shapes.

    ``block_s`` rounds up to a power of two in ``{2, 4, 8}`` (capped at ``max_s``) so
    ``q_heads * block_s`` divides ``P_MAX`` (128) cleanly on DCP=8. Every request slot of
    ``1 .. k + 1`` tokens occupies ``1 + num_draft // block_s`` contiguous blocks; when
    ``k < block_s`` (for example ``k <= 7`` with ``block_s = 8`` or ``k <= 3`` with
    ``block_s = 4``), every request fits in one block so ``num_blocks == padded_reqs``.
    """
    if padded_reqs < 1 or graph_rows < padded_reqs:
        raise ValueError(
            f"invalid row graph geometry: padded_reqs={padded_reqs}, graph_rows={graph_rows}"
        )
    raw_s = min(max(int(k) + 1, 2), int(max_s))
    block_s = 2 if raw_s <= 2 else (4 if raw_s <= 4 else min(8, int(max_s)))
    extra = min(
        padded_reqs * (int(k) // block_s),
        max(0, graph_rows - padded_reqs) // block_s,
    )
    return padded_reqs + extra, block_s


@dataclass
class RowBlockLayout:
    """Grouped-block packing of a ``RowLayout`` into fixed ``[num_blocks, block_s]`` request blocks.

    Every block belongs to a single request slot (``block_req[m]``), so DCP global layers read
    each request's KV cache once per block instead of once per row. Unused lanes inside a block
    have ``block_valid[m, j] == 0.0`` and are masked out in ``gen_dcp_verify_mask``.
    """

    num_blocks: int
    block_s: int
    block_req: np.ndarray    # [num_blocks] int64
    block_src: np.ndarray    # [num_blocks * block_s] int64 into [graph_rows]
    block_valid: np.ndarray  # [num_blocks, block_s] float32 (1.0 live, 0.0 masked)
    block_dst: np.ndarray    # [graph_rows] int64 into [num_blocks * block_s]


def build_block_layout(
    layout: RowLayout,
    k: int,
    max_s: int = VERIFY_BLOCK_MAX_S,
) -> RowBlockLayout:
    """Pack a ``RowLayout`` into fixed-shape ``[num_blocks, block_s]`` request-aligned blocks."""
    num_blocks, block_s = block_geometry(
        layout.padded_reqs, layout.graph_rows, k, max_s=max_s
    )
    block_req = np.full(num_blocks, layout.padded_reqs - 1, dtype=np.int64)
    block_src = np.zeros(num_blocks * block_s, dtype=np.int64)
    block_valid = np.zeros((num_blocks, block_s), dtype=np.float32)
    block_dst = np.zeros(layout.graph_rows, dtype=np.int64)

    m = 0
    for i in range(layout.padded_reqs):
        cnt = int(layout.num_draft[i]) + 1
        start = int(layout.cu_sampled[i]) - cnt
        off = 0
        while off < cnt:
            if m >= num_blocks:
                raise ValueError(
                    f"row layout (padded_reqs={layout.padded_reqs}, graph_rows={layout.graph_rows}, "
                    f"k={k}) exceeded num_blocks={num_blocks}"
                )
            take = min(block_s, cnt - off)
            block_req[m] = i
            base = m * block_s
            for j in range(take):
                row_idx = start + off + j
                block_src[base + j] = row_idx
                block_valid[m, j] = 1.0 if row_idx < layout.live_rows else 0.0
                block_dst[row_idx] = base + j
            m += 1
            off += take

    total = int(layout.cu_sampled[-1]) if layout.padded_reqs > 0 else 0
    if total < layout.graph_rows:
        flat_valid = block_valid.reshape(-1)
        zero_slots = np.flatnonzero(flat_valid == 0.0)
        pad_dst = int(zero_slots[-1]) if zero_slots.size > 0 else 0
        block_dst[total : layout.graph_rows] = pad_dst

    return RowBlockLayout(
        num_blocks=num_blocks,
        block_s=block_s,
        block_req=block_req,
        block_src=block_src,
        block_valid=block_valid,
        block_dst=block_dst,
    )
