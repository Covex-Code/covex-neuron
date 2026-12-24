# SPDX-License-Identifier: Apache-2.0
"""Lossless SuffixDecoding + DSpark hybrid draft matcher (host-only, zero HBM/NEFF cost).

Maintains a bounded per-request + shared cross-request n-gram suffix index over prompt and
generated tokens. When a decoding request's recent token suffix matches a previously seen
span of length >= ``min_match`` (e.g. code edits, file excerpts, JSON tool calls, multi-turn
agentic continuations), the matched continuation overrides the prefix of DSpark's draft
tokens. Because every proposed token is still verified by the target model's rejection
sampler, the output distribution is 100% lossless.
"""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Sequence


class _BoundedSeqIndex:
    """Bounded token sequence with an O(1)-amortized ``anchor``-gram -> positions index."""

    def __init__(self, anchor: int, max_tokens: int, max_postings: int = 16) -> None:
        self.anchor = anchor
        self.max_tokens = max_tokens
        self.max_postings = max_postings
        self.tokens: list[int] = []
        self._base: int = 0
        self._index: dict[tuple[int, ...], deque[int]] = defaultdict(
            lambda: deque(maxlen=self.max_postings)
        )

    def __len__(self) -> int:
        return len(self.tokens)

    def append(self, new_tokens: Sequence[int]) -> None:
        if not new_tokens:
            return
        start = len(self.tokens)
        self.tokens.extend(int(t) for t in new_tokens)
        n = len(self.tokens)
        a = self.anchor
        # Index every anchor-gram whose end position lies in [max(a, start), n).
        first_end = max(a, start)
        for end in range(first_end, n + 1):
            key = tuple(self.tokens[end - a : end])
            self._index[key].append(self._base + end)
        # Compact periodically when exceeding 2x max_tokens to keep memory strictly O(max_tokens).
        if n > 2 * self.max_tokens:
            drop = n - self.max_tokens
            self.tokens = self.tokens[drop:]
            self._base += drop
            min_end = self._base + a
            stale_keys = []
            for k, dq in self._index.items():
                while dq and dq[0] < min_end:
                    dq.popleft()
                if not dq:
                    stale_keys.append(k)
            for k in stale_keys:
                del self._index[k]

    def match(
        self,
        tail: Sequence[int],
        max_draft: int,
        max_pattern: int = 32,
        exclude_tail_end: bool = False,
    ) -> tuple[int, list[int]]:
        """Find longest suffix match of ``tail`` with >= 1 continuation token.

        Args:
            tail: Recent tokens of the query request (oldest -> newest).
            max_draft: Maximum continuation tokens to return.
            max_pattern: Maximum suffix length to verify backwards.
            exclude_tail_end: When querying a request's own buffer, skip the final
                position (which is the query suffix itself).

        Returns:
            ``(match_len, continuation)`` where ``match_len == 0`` means no match.
        """
        a = self.anchor
        if max_draft <= 0 or len(tail) < a:
            return 0, []
        key = tuple(int(t) for t in tail[-a:])
        postings = self._index.get(key)
        if not postings:
            return 0, []

        toks = self.tokens
        n_toks = len(toks)
        base = self._base
        q_len = min(len(tail), max_pattern)
        q_slice = tail[-q_len:]

        best_len = 0
        best_end_local = -1
        # Iterate newest-first so ties prefer the most recent occurrence.
        for abs_end in reversed(postings):
            local_end = abs_end - base
            if local_end < a or local_end >= n_toks:
                continue
            if exclude_tail_end and local_end == n_toks:
                continue
            # Already matched the trailing `a` tokens; extend backwards up to q_len.
            max_ext = min(q_len, local_end)
            m = a
            while m < max_ext and toks[local_end - 1 - m] == q_slice[q_len - 1 - m]:
                m += 1
            if m > best_len:
                best_len = m
                best_end_local = local_end
                if best_len == q_len:
                    break

        if best_len < a or best_end_local < 0:
            return 0, []
        # Avoid reading into the currently-being-decoded trailing suffix itself when
        # querying the request's own buffer.
        stop = min(n_toks - best_len, n_toks) if exclude_tail_end else n_toks
        if best_end_local >= stop:
            return 0, []
        cont = toks[best_end_local : min(best_end_local + max_draft, stop)]
        return best_len, list(cont)


class SuffixHybridMatcher:
    """Per-request + shared-corpus suffix matcher for lossless DSpark draft augmentation.

    Example:
        >>> m = SuffixHybridMatcher(min_match=4)
        >>> m.observe_prompt("r1", [10, 20, 30, 40, 50, 60, 70, 80])
        >>> m.observe_tokens("r1", [10, 20, 30, 40])
        >>> m.blend_drafts("r1", [10, 20, 30, 40], [1, 2, 3, 4])
        ([50, 60, 70, 80], True)
    """

    def __init__(
        self,
        min_match: int = 4,
        max_req_tokens: int = 32768,
        max_corpus_tokens: int = 262144,
        max_pattern: int = 32,
        max_postings: int = 16,
    ) -> None:
        if min_match < 2:
            raise ValueError(f"min_match must be >= 2, got {min_match}")
        self.min_match = min_match
        self.max_req_tokens = max_req_tokens
        self.max_corpus_tokens = max_corpus_tokens
        self.max_pattern = max_pattern
        self.max_postings = max_postings
        self._per_req: dict[str, _BoundedSeqIndex] = {}
        self._prompt_indexed: set[str] = set()
        self._corpus = _BoundedSeqIndex(
            anchor=min_match,
            max_tokens=max_corpus_tokens,
            max_postings=max_postings,
        )
        self._last_corpus_owner: str | None = None
        self.queries: int = 0
        self.hits: int = 0
        self.tokens_overridden: int = 0

    def _req_index(self, req_id: str) -> _BoundedSeqIndex:
        idx = self._per_req.get(req_id)
        if idx is None:
            idx = self._per_req[req_id] = _BoundedSeqIndex(
                anchor=self.min_match,
                max_tokens=self.max_req_tokens,
                max_postings=self.max_postings,
            )
        return idx

    def observe_prompt(self, req_id: str, prompt_token_ids: Sequence[int]) -> None:
        """Index the tail of a request's prompt once on first sight."""
        if req_id in self._prompt_indexed or not prompt_token_ids:
            return
        self._prompt_indexed.add(req_id)
        tail = (
            prompt_token_ids[-self.max_req_tokens :]
            if len(prompt_token_ids) > self.max_req_tokens
            else prompt_token_ids
        )
        self._req_index(req_id).append(tail)
        # Index up to last 4096 prompt tokens into the shared corpus (fast & captures
        # shared tool definitions / recent file context without swamping the ring).
        corpus_tail = tail[-4096:] if len(tail) > 4096 else tail
        self._corpus.append(corpus_tail)
        self._last_corpus_owner = req_id

    def observe_tokens(self, req_id: str, new_tokens: Sequence[int]) -> None:
        """Append newly accepted output tokens to both per-request and shared indices."""
        if not new_tokens:
            return
        self._req_index(req_id).append(new_tokens)
        self._corpus.append(new_tokens)
        self._last_corpus_owner = req_id

    def release(self, req_id: str) -> None:
        """Drop per-request state when a request finishes or is preempted."""
        self._per_req.pop(req_id, None)
        self._prompt_indexed.discard(req_id)

    def propose(self, req_id: str, tail_tokens: Sequence[int], max_draft: int) -> tuple[int, list[int]]:
        """Query per-request history first, then shared corpus, returning ``(match_len, tokens)``."""
        if max_draft <= 0 or len(tail_tokens) < self.min_match:
            return 0, []
        req_idx = self._per_req.get(req_id)
        best_len, best_cont = (0, [])
        if req_idx is not None:
            best_len, best_cont = req_idx.match(
                tail_tokens,
                max_draft=max_draft,
                max_pattern=self.max_pattern,
                exclude_tail_end=True,
            )
        # Also consult shared corpus if per-request didn't yield a full max_draft continuation
        # or a strong match, preferring strictly longer matches (or longer continuation on tie).
        if best_len < self.max_pattern or len(best_cont) < max_draft:
            c_len, c_cont = self._corpus.match(
                tail_tokens,
                max_draft=max_draft,
                max_pattern=self.max_pattern,
                exclude_tail_end=(self._last_corpus_owner == req_id),
            )
            if c_len > best_len or (c_len == best_len and len(c_cont) > len(best_cont)):
                best_len, best_cont = c_len, c_cont
        return best_len, best_cont

    def blend_drafts(
        self,
        req_id: str,
        tail_tokens: Sequence[int],
        dspark_drafts: Sequence[int],
    ) -> tuple[list[int], bool]:
        """Blend matched suffix continuation into ``dspark_drafts`` while keeping exact length.

        Returns ``(blended_drafts, did_override)``.
        """
        k = len(dspark_drafts)
        if k == 0:
            return [], False
        self.queries += 1
        match_len, cont = self.propose(req_id, tail_tokens, max_draft=k)
        if match_len < self.min_match or not cont:
            return list(dspark_drafts), False
        take = min(len(cont), k)
        out = list(cont[:take])
        if take < k:
            out.extend(dspark_drafts[take:])
        self.hits += 1
        self.tokens_overridden += take
        return out, True
