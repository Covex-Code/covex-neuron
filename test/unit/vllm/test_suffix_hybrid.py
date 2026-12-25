# SPDX-License-Identifier: Apache-2.0
"""Unit tests for lossless SuffixDecoding + DSpark hybrid draft matcher."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from vllm_neuron.vllm.spec_decode.suffix_hybrid import SuffixHybridMatcher


def test_suffix_matcher_self_prompt_match():
    m = SuffixHybridMatcher(min_match=4)
    prompt = [100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110]
    m.observe_prompt("r1", prompt)
    # Output repeats [102, 103, 104, 105] -> predicts [106..110], blending tail [6, 7] from DSpark.
    tail = [102, 103, 104, 105]
    m.observe_tokens("r1", tail)
    blended, hit = m.blend_drafts("r1", tail, [1, 2, 3, 4, 5, 6, 7])
    assert hit is True
    assert len(blended) == 7
    assert blended[:5] == [106, 107, 108, 109, 110]
    assert blended[5:] == [6, 7]
    assert m.queries == 1 and m.hits == 1 and m.tokens_overridden == 5


def test_suffix_matcher_cross_request_corpus():
    m = SuffixHybridMatcher(min_match=4)
    m.observe_prompt("r1", [10, 20, 30, 40, 50, 60, 70, 80, 90])
    m.release("r1")
    # New request r2 matches corpus from finished r1!
    blended, hit = m.blend_drafts("r2", [20, 30, 40, 50], [1, 1, 1, 1])
    assert hit is True
    assert blended == [60, 70, 80, 90]


def test_suffix_matcher_prefers_longest_then_most_recent():
    m = SuffixHybridMatcher(min_match=4)
    # Earlier short match (len 4): [1,2,3,4] -> [90,91]
    # Later longer match (len 6): [7,8,1,2,3,4] -> [50,51]
    m.observe_prompt("r1", [0, 1, 2, 3, 4, 90, 91, 99, 7, 8, 1, 2, 3, 4, 50, 51])
    tail = [7, 8, 1, 2, 3, 4]
    m.observe_tokens("r1", tail)
    blended, hit = m.blend_drafts("r1", tail, [9, 9])
    assert hit is True
    assert blended == [50, 51]


def test_suffix_matcher_no_match_leaves_dspark_unchanged():
    m = SuffixHybridMatcher(min_match=4)
    m.observe_prompt("r1", [1, 2, 3, 4, 5, 6])
    dspark = [42, 43, 44, 45]
    blended, hit = m.blend_drafts("r1", [10, 20, 30, 40], dspark)
    assert hit is False
    assert blended == dspark


def test_suffix_matcher_bounded_compaction():
    m = SuffixHybridMatcher(min_match=4, max_req_tokens=32, max_corpus_tokens=32)
    # Append > 2x max_req_tokens to trigger compaction and verify recent patterns still match.
    seq = list(range(100))
    m.observe_prompt("r1", seq)
    m.observe_tokens("r1", [80, 81, 82, 83])
    blended, hit = m.blend_drafts("r1", [80, 81, 82, 83], [0, 0, 0])
    assert hit is True
    assert blended == [84, 85, 86]


def test_suffix_matcher_invalid_min_match():
    with pytest.raises(ValueError):
        SuffixHybridMatcher(min_match=1)


def test_scheduler_apply_suffix_hybrid_drafts_hook():
    from vllm_neuron.vllm.core.scheduler import NeuronScheduler

    sched = object.__new__(NeuronScheduler)
    sched._suffix_matcher = SuffixHybridMatcher(min_match=4)
    sched._suffix_synced_len = {}
    sched._is_prefill_request = lambda req: False
    req = SimpleNamespace(
        request_id="r1",
        prompt_token_ids=[11, 12, 13, 14, 15, 16, 17, 18],
        output_token_ids=[11, 12, 13, 14],
        spec_token_ids=[1, 2, 3, 4],
        is_finished=lambda: False,
    )
    sched.requests = {"r1": req}
    out = SimpleNamespace(
        finished_req_ids=set(),
        preempted_req_ids=set(),
        num_scheduled_tokens={"r1": 1},
    )
    NeuronScheduler._apply_suffix_hybrid_drafts(sched, out)
    assert req.spec_token_ids == [15, 16, 17, 18]


def test_suffix_hybrid_safe_env_defaults(monkeypatch):
    """Suffix hybrid must be OFF by default and require conservative min_match >= 6
    (min_match=2 regressed 64L C24 mean_accept from 3.316 -> 2.445 on 113K prompts)."""
    from vllm_neuron import envs

    monkeypatch.delenv("VLLM_NEURON_DSPARK_SUFFIX_HYBRID", raising=False)
    monkeypatch.delenv("VLLM_NEURON_DSPARK_SUFFIX_MIN_MATCH", raising=False)
    assert envs.VLLM_NEURON_DSPARK_SUFFIX_HYBRID == 0
    assert envs.VLLM_NEURON_DSPARK_SUFFIX_MIN_MATCH >= 6
