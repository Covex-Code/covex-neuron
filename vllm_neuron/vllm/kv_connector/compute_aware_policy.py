# SPDX-License-Identifier: Apache-2.0
"""Compute-aware + quick-demotion host KV cache replacement policy.

Implements two prefix-caching improvements over plain LRU on vLLM's ``CachePolicy``
interface (no vLLM core patches required):

1. **Quick demotion for single-turn (one-hit) prompts**:
   Newly inserted chunks start in a probationary tier (``tier = 0``). Chunks only
   promote to the protected working-set tier (``tier = 1``) when reused
   (``reused_keys`` in ``on_request_finished`` or explicit ``touch()``). Transient
   single-turn bursts therefore evict ahead of active multi-turn agentic sessions.

2. **Recompute-cost-weighted recency with strict tail-to-head prefix integrity**:
   Within any victim prefix, chunks are strictly ordered tail-to-head so eviction
   never creates prefix holes or cache fragmentation. Across sessions in the same
   tier, deeper prefixes receive a bounded recency bonus proportional to their
   recomputation cost (bounded by ``max_bonus_fraction * cache_capacity`` so
   abandoned deep sessions still age out cleanly).
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Iterable, Sequence

from typing_extensions import override

from vllm.v1.kv_offload.base import OffloadKey, ReqContext
from vllm.v1.kv_offload.cpu.policies.base import (
    CachePolicy,
    ChunkStatus,
    order_request_keys,
)


class ComputeAwareCachePolicy(CachePolicy):
    """Two-tier (probationary + protected) compute-cost-weighted prefix cache policy.

    Heap key per evictable chunk: ``(tier, effective_rank, tail_order, key)``,
    smallest evicted first:
    - ``tier``: 0 for probationary (inserted once, not yet reused), 1 for protected
      (reused at least once or explicitly touched by a waiting request).
    - ``effective_rank``: logical recency clock + bounded prefix-depth recompute bonus.
      Shared across all chunks of the same session update so sessions compete on
      recompute-adjusted recency while preserving contiguous prefixes.
    - ``tail_order``: strictly increasing from tail (0) to head (L - 1) within a
      session, guaranteeing tail-to-head eviction with zero prefix holes.
    """

    def __init__(
        self,
        cache_capacity: int,
        *,
        max_bonus_fraction: float = 0.25,
        depth_weight: float = 1.0,
        max_idle_turnovers: float = 4.0,
    ) -> None:
        super().__init__(cache_capacity)
        if not (0.0 <= max_bonus_fraction <= 1.0):
            raise ValueError(
                f"max_bonus_fraction must be in [0, 1], got {max_bonus_fraction}"
            )
        if depth_weight < 0.0:
            raise ValueError(f"depth_weight must be >= 0, got {depth_weight}")
        if max_idle_turnovers <= 0.0:
            raise ValueError(
                f"max_idle_turnovers must be > 0, got {max_idle_turnovers}"
            )
        self._max_bonus = max(1, int(cache_capacity * max_bonus_fraction)) if (
            cache_capacity > 0 and max_bonus_fraction > 0.0
        ) else 0
        self._depth_weight = depth_weight
        # Global cross-tier expiration bound measured strictly in new-chunk insertions
        # (_insert_clock): an untouched tier-1 chunk that sees more than
        # max_idle_turnovers * cache_capacity new insertions without being reused
        # expires back to tier 0 so abandoned sessions never lock up Host DRAM.
        self._max_idle_inserts = max(1, int(cache_capacity * max_idle_turnovers)) if (
            cache_capacity > 0
        ) else 1

        self.chunks: dict[OffloadKey, ChunkStatus] = {}
        # key -> (tier, effective_rank, tail_order)
        self._priorities: dict[OffloadKey, tuple[int, int, int]] = {}
        # key -> _insert_clock when last accessed/promoted (for cross-tier expiration)
        self._last_insert_seen: dict[OffloadKey, int] = {}
        self._evictable: set[OffloadKey] = set()
        self._heap: list[tuple[int, int, int, OffloadKey]] = []
        self._tier1_heap: list[tuple[int, int, OffloadKey]] = []
        self._clock = 0
        self._insert_clock = 0

    def _compute_bonus(self, num_prefix_chunks: int) -> int:
        if self._max_bonus <= 0 or self._depth_weight <= 0.0 or num_prefix_chunks <= 1:
            return 0
        # Superlinear proxy for quadratic attention + causal-chain recompute cost,
        # capped at _max_bonus so abandoned deep sessions always age out.
        raw = int(self._depth_weight * num_prefix_chunks * math.log2(1 + num_prefix_chunks))
        return min(self._max_bonus, raw)

    def _push_evictable(self, key: OffloadKey) -> None:
        tier, eff_rank, tail_order = self._priorities[key]
        heapq.heappush(self._heap, (tier, eff_rank, tail_order, key))
        if tier == 1:
            seen = self._last_insert_seen.get(key, self._insert_clock)
            heapq.heappush(self._tier1_heap, (seen, tail_order, key))

    def _is_current(self, entry: tuple[int, int, int, OffloadKey]) -> bool:
        tier, eff_rank, tail_order, key = entry
        return (
            key in self._evictable
            and self._priorities.get(key) == (tier, eff_rank, tail_order)
        )

    def _is_current_tier1(self, entry: tuple[int, int, OffloadKey]) -> bool:
        seen, tail_order, key = entry
        p = self._priorities.get(key)
        return (
            key in self._evictable
            and p is not None
            and p[0] == 1
            and p[2] == tail_order
            and self._last_insert_seen.get(key) == seen
        )

    def _demote_expired_tier1(self, max_demotions: int) -> None:
        """Demote untouched tier-1 chunks older than _max_idle_inserts back to tier 0."""
        cutoff = self._insert_clock - self._max_idle_inserts
        demoted = 0
        while self._tier1_heap and demoted < max_demotions:
            seen, tail_order, key = self._tier1_heap[0]
            if not self._is_current_tier1((seen, tail_order, key)):
                heapq.heappop(self._tier1_heap)
                continue
            if seen >= cutoff:
                break
            heapq.heappop(self._tier1_heap)
            _, eff_rank, t_ord = self._priorities[key]
            self._priorities[key] = (0, eff_rank, t_ord)
            heapq.heappush(self._heap, (0, eff_rank, t_ord, key))
            demoted += 1

    def _rebuild_heap(self) -> None:
        self._heap = [
            (*self._priorities[key], key) for key in self._evictable
        ]
        heapq.heapify(self._heap)
        self._tier1_heap = [
            (self._last_insert_seen.get(key, 0), p[2], key)
            for key in self._evictable
            if (p := self._priorities[key])[0] == 1
        ]
        heapq.heapify(self._tier1_heap)

    def _maybe_compact_heap(self) -> None:
        limit = max(64, 2 * len(self._evictable))
        if len(self._heap) < limit and len(self._tier1_heap) < limit:
            return
        self._rebuild_heap()

    def _apply_updates(
        self,
        ordered_tail_to_head: list[OffloadKey],
        *,
        promoted_keys: set[OffloadKey] | None,
        promote_all: bool,
    ) -> None:
        present = [k for k in ordered_tail_to_head if k in self.chunks]
        if not present:
            return
        n = len(present)
        self._clock += n
        eff_rank = self._clock + self._compute_bonus(n)
        updated_evictable: list[OffloadKey] = []
        for tail_order, key in enumerate(present):
            prev = self._priorities.get(key)
            prev_tier = prev[0] if prev is not None else 0
            if promote_all or (promoted_keys is not None and key in promoted_keys):
                tier = 1
            else:
                tier = prev_tier
            candidate = (tier, eff_rank, tail_order)
            # Never downgrade a shared prefix chunk that already has higher priority
            # (e.g. a system prompt shared with an even deeper or hotter session).
            if prev is None or candidate > prev:
                self._priorities[key] = candidate
                self._last_insert_seen[key] = self._insert_clock
                if key in self._evictable:
                    updated_evictable.append(key)
            elif tier == 1:
                self._last_insert_seen[key] = self._insert_clock
                if key in self._evictable:
                    updated_evictable.append(key)

        if not updated_evictable:
            return
        if len(updated_evictable) >= max(64, len(self._evictable) // 4):
            self._rebuild_heap()
        else:
            for key in updated_evictable:
                self._push_evictable(key)
            self._maybe_compact_heap()

    @override
    def get(self, key: OffloadKey) -> ChunkStatus | None:
        return self.chunks.get(key)

    @override
    def insert(self, key: OffloadKey, chunk: ChunkStatus) -> None:
        self.chunks[key] = chunk
        self._clock += 1
        self._insert_clock += 1
        # Newly inserted chunks enter probationary tier 0 until reused.
        self._priorities[key] = (0, self._clock, 0)
        self._last_insert_seen[key] = self._insert_clock
        if chunk.ref_cnt == 0:
            self._evictable.add(key)
            self._push_evictable(key)

    @override
    def remove(self, key: OffloadKey) -> None:
        del self.chunks[key]
        self._priorities.pop(key, None)
        self._last_insert_seen.pop(key, None)
        self._evictable.discard(key)

    @override
    def touch(self, keys: Iterable[OffloadKey], req_context: ReqContext) -> None:
        del req_context
        # Explicit touch (e.g. waiting-request hit protection or load reuse) promotes
        # the prefix into the protected tier in tail-to-head order.
        self._apply_updates(list(reversed(list(keys))), promoted_keys=None, promote_all=True)

    @override
    def on_store_miss(
        self, keys: Iterable[OffloadKey], req_context: ReqContext
    ) -> None:
        del req_context
        # Store misses are first-time insertions: keep them in probationary tier 0.
        self._apply_updates(list(reversed(list(keys))), promoted_keys=set(), promote_all=False)

    @override
    def on_request_finished(
        self,
        key_groups: Sequence[Sequence[OffloadKey]],
        insertion_only_keys: set[OffloadKey],
        reused_keys: set[OffloadKey],
        req_context: ReqContext,
    ) -> None:
        ordered_head_to_tail = order_request_keys(key_groups, req_context)
        # Promote ONLY keys that were actually reused across turns into protected tier 1.
        # Newly inserted keys (including one-hit bursts that merely share a system prompt!)
        # stay in probationary tier 0 until reused on a subsequent turn, guaranteeing both
        # true quick demotion under shared system prompts and zero prefix holes (a session's
        # newly appended tail in tier 0 always evicts before its reused prefix in tier 1).
        self._apply_updates(
            list(reversed(ordered_head_to_tail)),
            promoted_keys=reused_keys,
            promote_all=False,
        )

    @override
    def clear(self) -> None:
        self.chunks.clear()
        self._priorities.clear()
        self._last_insert_seen.clear()
        self._evictable.clear()
        self._heap.clear()
        self._tier1_heap.clear()
        self._clock = 0
        self._insert_clock = 0

    @override
    def evict(
        self, n: int, protected: set[OffloadKey]
    ) -> list[tuple[OffloadKey, ChunkStatus]] | None:
        if n == 0:
            return []

        self._demote_expired_tier1(max_demotions=n + len(protected))

        selected: list[tuple[tuple[int, int, int, OffloadKey], ChunkStatus]] = []
        selected_keys: set[OffloadKey] = set()
        deferred: list[tuple[int, int, int, OffloadKey]] = []
        while self._heap and len(selected) < n:
            entry = heapq.heappop(self._heap)
            if not self._is_current(entry):
                continue
            key = entry[3]
            if key in selected_keys:
                continue
            if key in protected:
                deferred.append(entry)
                continue
            chunk = self.chunks[key]
            assert chunk.ref_cnt == 0
            selected.append((entry, chunk))
            selected_keys.add(key)

        if len(selected) < n:
            for entry, _ in selected:
                heapq.heappush(self._heap, entry)
            for entry in deferred:
                heapq.heappush(self._heap, entry)
            return None

        for entry in deferred:
            heapq.heappush(self._heap, entry)

        candidates: list[tuple[OffloadKey, ChunkStatus]] = []
        for entry, chunk in selected:
            key = entry[3]
            self._evictable.remove(key)
            del self.chunks[key]
            del self._priorities[key]
            self._last_insert_seen.pop(key, None)
            candidates.append((key, chunk))
        self._maybe_compact_heap()
        return candidates

    @override
    def mark_evictable(self, key: OffloadKey) -> None:
        self._evictable.add(key)
        self._push_evictable(key)
        self._maybe_compact_heap()

    @override
    def mark_non_evictable(self, key: OffloadKey) -> None:
        self._evictable.remove(key)


def register_compute_aware_policy() -> None:
    """Register ``compute_aware`` with vLLM's ``CachePolicyFactory`` (idempotent)."""
    from vllm.v1.kv_offload.cpu.policies.factory import CachePolicyFactory

    if "compute_aware" not in CachePolicyFactory._registry:
        CachePolicyFactory.register_cache_policy(
            "compute_aware",
            "vllm_neuron.vllm.kv_connector.compute_aware_policy",
            "ComputeAwareCachePolicy",
        )
