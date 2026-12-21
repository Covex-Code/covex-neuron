# SPDX-License-Identifier: Apache-2.0
"""CPU tests and trace-replay comparison for ComputeAwareCachePolicy."""

from __future__ import annotations

import pytest

pytest.importorskip("vllm")

from vllm.v1.kv_offload.base import LookupResult, OffloadKey, ReqContext, make_offload_key
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.kv_offload.cpu.policies.base import ChunkStatus
from vllm.v1.kv_offload.cpu.policies.factory import CachePolicyFactory

# Importing neuron_offloading_connector registers "compute_aware".
import vllm_neuron.vllm.kv_connector.neuron_offloading_connector  # noqa: F401
from vllm_neuron.vllm.kv_connector.compute_aware_policy import (
    ComputeAwareCachePolicy,
)


def _key(prefix: str, pos: int) -> OffloadKey:
    return make_offload_key(f"{prefix}:{pos}".encode(), 0)


def _DummyCtx(positions: dict[OffloadKey, int], req_id: str = "r") -> ReqContext:
    ctx = ReqContext(req_id=req_id)
    for k, pos in positions.items():
        ctx.set_offload_key_position(k, pos)
    return ctx


def _insert_ready(policy: ComputeAwareCachePolicy, keys: list[OffloadKey], base_id: int):
    for i, k in enumerate(keys):
        st = ChunkStatus(base_id + i)
        st.ref_cnt = 0
        policy.insert(k, st)


def test_factory_registration():
    cls = CachePolicyFactory.get_cache_policy_cls("compute_aware")
    assert cls is ComputeAwareCachePolicy


def test_quick_demotion_evicts_one_hit_bursts_before_multiturn_session():
    policy = ComputeAwareCachePolicy(cache_capacity=20)
    # Multi-turn session M (6 chunks): turn 1 insert, turn 2 reuse -> promoted to tier 1.
    m_keys = [_key("M", i) for i in range(6)]
    _insert_ready(policy, m_keys, base_id=0)
    m_ctx = _DummyCtx({k: i for i, k in enumerate(m_keys)})
    policy.on_request_finished([m_keys], insertion_only_keys=set(), reused_keys=set(m_keys), req_context=m_ctx)

    # Single-turn one-hit burst B (8 chunks) arrives AFTER M -> stays in probationary tier 0.
    b_keys = [_key("B", i) for i in range(8)]
    _insert_ready(policy, b_keys, base_id=100)
    b_ctx = _DummyCtx({k: i for i, k in enumerate(b_keys)})
    policy.on_request_finished([b_keys], insertion_only_keys=set(b_keys), reused_keys=set(), req_context=b_ctx)

    # Evict 8 chunks: must evict ALL 8 chunks of one-hit burst B, preserving 100% of M!
    evicted = policy.evict(8, protected=set())
    assert evicted is not None
    evicted_keys = [k for k, _ in evicted]
    assert set(evicted_keys) == set(b_keys)
    # Strict tail-to-head order within B (pos 7 down to 0).
    assert evicted_keys == list(reversed(b_keys))
    for k in m_keys:
        assert policy.get(k) is not None


def test_shared_system_prompt_does_not_promote_one_hit_burst_suffix():
    """In real coding agents (Claude Code / AgentX), every one-hit burst shares the
    system prompt. Reusing the shared prefix must NOT promote the burst's unique
    insertion-only suffix into tier 1."""
    policy = ComputeAwareCachePolicy(cache_capacity=30)
    sys_keys = [_key("SYS", 0), _key("SYS", 1)]
    m_keys = sys_keys + [_key("M", i) for i in range(6)]
    _insert_ready(policy, m_keys, base_id=0)
    m_ctx = _DummyCtx({k: i for i, k in enumerate(m_keys)})
    policy.on_request_finished([m_keys], insertion_only_keys=set(), reused_keys=set(m_keys), req_context=m_ctx)

    # One-hit burst shares SYS (reused_keys=set(sys_keys)) + 6 unique chunks (insertion_only).
    b_unique = [_key("B", i) for i in range(6)]
    _insert_ready(policy, b_unique, base_id=100)
    b_all = sys_keys + b_unique
    b_ctx = _DummyCtx({k: i for i, k in enumerate(b_all)})
    policy.on_request_finished(
        [b_all],
        insertion_only_keys=set(b_unique),
        reused_keys=set(sys_keys),
        req_context=b_ctx,
    )

    evicted = policy.evict(6, protected=set())
    assert evicted is not None
    assert [k for k, _ in evicted] == list(reversed(b_unique))
    for k in m_keys:
        assert policy.get(k) is not None


def test_strict_tail_to_head_eviction_and_recompute_cost_protection():
    policy = ComputeAwareCachePolicy(cache_capacity=200)
    # Deep multi-turn session D (40 chunks) -> high recompute bonus.
    d_keys = [_key("D", i) for i in range(40)]
    _insert_ready(policy, d_keys, base_id=0)
    d_ctx = _DummyCtx({k: i for i, k in enumerate(d_keys)})
    policy.on_request_finished([d_keys], set(), set(d_keys), d_ctx)

    # Shallow multi-turn session S (4 chunks) runs right after D -> lower bonus.
    s_keys = [_key("S", i) for i in range(4)]
    _insert_ready(policy, s_keys, base_id=100)
    s_ctx = _DummyCtx({k: i for i, k in enumerate(s_keys)})
    policy.on_request_finished([s_keys], set(), set(s_keys), s_ctx)

    # Evict 4 chunks: shallow session S is evicted strictly tail-to-head before deep D.
    evicted = policy.evict(4, protected=set())
    assert evicted is not None
    assert [k for k, _ in evicted] == list(reversed(s_keys))

    # Partial eviction of D (5 chunks) must take strictly D's tail (39..35), no holes!
    evicted_d = policy.evict(5, protected=set())
    assert evicted_d is not None
    assert [k for k, _ in evicted_d] == [_key("D", i) for i in (39, 38, 37, 36, 35)]


def test_abandoned_deep_session_ages_out_cleanly():
    policy = ComputeAwareCachePolicy(cache_capacity=100, max_bonus_fraction=0.25)
    # Deep session D (30 chunks).
    d_keys = [_key("D", i) for i in range(30)]
    _insert_ready(policy, d_keys, base_id=0)
    d_ctx = _DummyCtx({k: i for i, k in enumerate(d_keys)})
    policy.on_request_finished([d_keys], set(), set(d_keys), d_ctx)

    # Enough new multi-turn sessions run after D that recency clock surpasses D's capped bonus.
    for s_idx in range(10):
        sk = [_key(f"N{s_idx}", i) for i in range(5)]
        _insert_ready(policy, sk, base_id=100 + s_idx * 10)
        sctx = _DummyCtx({k: i for i, k in enumerate(sk)})
        policy.on_request_finished([sk], set(), set(sk), sctx)

    # Old abandoned D should now be evicted ahead of the newest session N9
    # (N0..N1 were shallow & older than D's bonus window, then D ages out well before N9).
    evicted = policy.evict(20, protected=set())
    assert evicted is not None
    evicted_keys = [k for k, _ in evicted]
    assert _key("D", 29) in evicted_keys
    # Newest session N9 remains completely intact.
    for i in range(5):
        assert policy.get(_key("N9", i)) is not None


def test_abandoned_tier1_expires_under_continuous_tier0_one_hit_stream():
    """Cross-tier aging guarantee: even in a capacity-2 cache holding 1 abandoned tier-1
    key under an infinite stream of distinct tier-0 one-hit keys, the abandoned tier-1
    key expires and is evicted after max_idle_turnovers * capacity insertions."""
    policy = ComputeAwareCachePolicy(cache_capacity=2, max_idle_turnovers=2.0)
    k_old = _key("OLD", 0)
    _insert_ready(policy, [k_old], base_id=0)
    policy.touch([k_old], _DummyCtx({k_old: 0}))
    assert policy._priorities[k_old][0] == 1  # promoted to tier 1

    evicted_old = False
    for step in range(10):
        k_new = _key("ONEHIT", step)
        if len(policy.chunks) >= 2:
            ev = policy.evict(1, protected=set())
            assert ev is not None
            if ev[0][0] == k_old:
                evicted_old = True
                break
        _insert_ready(policy, [k_new], base_id=10 + step)

    assert evicted_old, "Abandoned tier-1 key failed to age out under tier-0 stream"


def test_evict_respects_protected_keys_and_rolls_back_when_insufficient():
    policy = ComputeAwareCachePolicy(cache_capacity=10)
    keys = [_key("P", i) for i in range(4)]
    _insert_ready(policy, keys, base_id=0)
    ctx = _DummyCtx({k: i for i, k in enumerate(keys)})
    policy.on_request_finished([keys], set(keys), set(), ctx)

    # Protect tail keys 3 and 2 -> evicting 2 must take 1 then 0 and leave 2, 3 intact.
    ev = policy.evict(2, protected={keys[3], keys[2]})
    assert ev is not None
    assert [k for k, _ in ev] == [keys[1], keys[0]]
    assert policy.get(keys[2]) is not None and policy.get(keys[3]) is not None

    # Asking to evict 3 when only 2 remain -> returns None and preserves both remaining keys.
    assert policy.evict(3, protected=set()) is None
    assert policy.get(keys[2]) is not None and policy.get(keys[3]) is not None


def _run_manager_trace(policy_name: str, capacity: int = 80) -> tuple[int, int]:
    """Replay a mixed AgentX-like workload on real CPUOffloadingManager.

    Returns ``(total_hit_chunks, total_recompute_cost_units)`` where recomputing
    a missed suffix of a prefix of length L costs sum_{i=hit}^{L-1} (i + 1)
    (linear-in-depth proxy for quadratic attention recompute cost).
    """
    mgr = CPUOffloadingManager(num_chunks=capacity, cache_policy=policy_name)

    def run_req(req_id: str, keys: list[OffloadKey]) -> tuple[int, int]:
        ctx = _DummyCtx({k: i for i, k in enumerate(keys)})
        mgr.on_new_request(ctx)
        # Lookup contiguous prefix hit.
        hit = 0
        for k in keys:
            if mgr.lookup(k, ctx) is LookupResult.HIT:
                hit += 1
            else:
                break
        if hit > 0:
            loaded = mgr.prepare_load(keys[:hit], ctx)
            assert loaded is not None
            mgr.complete_load(keys[:hit], ctx)
        miss_keys = keys[hit:]
        if miss_keys:
            res = mgr.prepare_store(miss_keys, ctx)
            if res is not None and res.keys_to_store:
                mgr.complete_store(res.keys_to_store, ctx, success=True)
        mgr.on_request_finished(ctx)
        recompute_cost = sum(i + 1 for i in range(hit, len(keys)))
        return hit, recompute_cost

    # 3 deep multi-turn coding sessions (20 chunks each = 60 chunks active working set)
    # interleaved with transient 12-chunk one-hit prompts that overflow an 80-chunk cache.
    sessions = {
        f"S{s}": [_key(f"S{s}", i) for i in range(20)] for s in range(3)
    }
    total_hits = 0
    total_recompute = 0

    # Turn 1 & Turn 2: establish the 3 multi-turn working sets.
    for turn in range(2):
        for s_id, s_keys in sessions.items():
            h, c = run_req(f"{s_id}_t{turn}", s_keys)
            total_hits += h
            total_recompute += c

    # Interleave 6 rounds: each round gets 3 transient one-hit bursts (36 chunks total),
    # then the 3 deep multi-turn sessions return from their tool calls.
    for rnd in range(6):
        for b in range(3):
            burst_keys = [_key(f"ONEHIT_{rnd}_{b}", i) for i in range(12)]
            h, c = run_req(f"burst_{rnd}_{b}", burst_keys)
            total_hits += h
            total_recompute += c
        for s_id, s_keys in sessions.items():
            # Each turn appends 1 new chunk to the session prefix.
            s_keys.append(_key(s_id, len(s_keys)))
            h, c = run_req(f"{s_id}_r{rnd}", s_keys)
            total_hits += h
            total_recompute += c

    return total_hits, total_recompute


def test_compute_aware_beats_lru_on_real_cpu_offloading_manager_agentx_trace():
    lru_hits, lru_recompute = _run_manager_trace("lru", capacity=80)
    arc_hits, arc_recompute = _run_manager_trace("arc", capacity=80)
    ca_hits, ca_recompute = _run_manager_trace("compute_aware", capacity=80)
    print(
        f"\nTrace comparison (cap=80): "
        f"LRU hits={lru_hits} recompute={lru_recompute} | "
        f"ARC hits={arc_hits} recompute={arc_recompute} | "
        f"ComputeAware hits={ca_hits} recompute={ca_recompute}"
    )

    # Under one-hit bursts that exceed spare capacity, LRU flushes deep multi-turn
    # working sets whereas ComputeAware preserves them cleanly.
    assert ca_hits > lru_hits * 1.4, (
        f"Expected compute_aware hits ({ca_hits}) >> LRU ({lru_hits})"
    )
    assert ca_recompute < lru_recompute * 0.75, (
        f"Expected compute_aware recompute ({ca_recompute}) << LRU ({lru_recompute})"
    )
