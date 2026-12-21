# SPDX-License-Identifier: Apache-2.0
"""CPU tests for zero-bubble overlapped and proactive host-KV prefetch in NeuronScheduler.

Covers:
- Eliminating 0-token decode stall bubbles in Branch 3.2 when the front waiter is an
  async host-tier KV pull (``load_kv_async=True``, ``num_new_tokens=0``).
- Preserving full DSpark verify-row budgets when overlapping host-KV pulls with
  speculative decode steps.
- Proactively kicking off Host->HBM prefetch during interleaved decode steps (Branch 3.0)
  while a long prefill is paused, without disturbing waiting order.
- Enforcing ``host_prefetch_max_inflight`` cap, finished-transfer prefill separation,
  HBM-hit eviction protection, tight-HBM safety fallback, and deferred-lookup guards.
"""

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("vllm")

from vllm.v1.request import RequestStatus

from test_scheduler_prefill_decode_interleave import step
from test_scheduler_ttft_guard import (
    NEW_KEYS,
    finish,
    make_request,
    make_scheduler,
    tokens,
)


@pytest.fixture
def model_dir(tmp_path, monkeypatch):
    for key in NEW_KEYS + (
        "VLLM_NEURON_PREFILL_CHUNKS_PER_DECODE_STEP",
        "VLLM_NEURON_DECODE_STEPS_PER_PREFILL",
        "VLLM_NEURON_DECODE_TARGET_MS",
        "VLLM_NEURON_SCHEDULER_CONTROL_FILE",
        "VLLM_NEURON_HOST_PREFETCH_MAX_INFLIGHT",
    ):
        monkeypatch.delenv(key, raising=False)
    cfg = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "num_hidden_layers": 1,
        "vocab_size": 1000,
        "max_position_embeddings": 8192,
        "torch_dtype": "float16",
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    return str(tmp_path)


class AsyncHostConnector:
    """Minimal KVConnectorBase_V1 scheduler stub simulating NeuronOffloadingConnector."""

    supports_divergent_local_hybrid_hits = False

    def __init__(self, hits: dict[str, int], *, xfer_mode: str = "async"):
        self.hits = dict(hits)
        self.xfer_mode = xfer_mode
        self.deferred: set[str] = set()
        self.allocs: list[tuple[str, int]] = []
        self.finished_recving: set[str] = set()

    def on_new_request(self, request):
        pass

    def get_external_cache_hit_sources(self, request, num_external_tokens: int):
        return {}

    def peek_host_hit(self, request, num_computed_tokens: int) -> int:
        if request.request_id in self.deferred or request.skip_reading_prefix_cache:
            return 0
        total = self.hits.get(request.request_id, 0)
        return max(0, total - num_computed_tokens)

    def lookup_deferred(self, request_id: str) -> bool:
        return request_id in self.deferred

    def get_num_new_matched_tokens(self, request, num_computed_tokens: int):
        if request.request_id in self.deferred:
            return None, False
        hit = self.peek_host_hit(request, num_computed_tokens)
        return hit, bool(hit)

    def update_state_after_alloc(self, request, blocks, num_external_tokens: int):
        self.allocs.append((request.request_id, num_external_tokens))

    def get_loaded_kv_cache_group_ids(self, request):
        return ()

    def build_connector_meta(self, scheduler_output):
        return SimpleNamespace(allocs=list(self.allocs))

    def update_connector_output(self, connector_output):
        pass

    def clear_connector_metadata(self):
        pass

    def get_finished(self, finished_req_ids):
        return None, None

    def request_finished(self, request, block_ids):
        return False, None

    def request_finished_all_groups(self, request, block_ids):
        return False, None

    def get_block_ids_with_load_errors(self):
        return set()

    def get_kv_connector_stats(self):
        return None

    def take_events(self):
        return []


def _attach_connector(scheduler, connector, *, max_inflight: int | None = None):
    scheduler.connector = connector
    opts = dict(scheduler._startup_scheduler_options)
    if max_inflight is not None:
        opts["host_prefetch_max_inflight"] = max_inflight
    else:
        opts["host_prefetch_max_inflight"] = None
    scheduler._set_scheduler_options(opts)


def _start_decodes(scheduler, ids: list[str], prompt_len: int = 32, max_tokens: int = 20):
    """Prefill each request to completion so all of them are actively decoding."""
    reqs = []
    for i, rid in enumerate(ids):
        r = make_request(rid, tokens(100 + i, prompt_len), max_tokens=max_tokens)
        scheduler.add_request(r)
        reqs.append(r)
    for _ in range(len(ids) + 4):
        if len(scheduler.running) == len(ids) and all(
            not scheduler._is_prefill_request(r) for r in scheduler.running
        ):
            break
        step(scheduler)
    assert len(scheduler.running) == len(ids)
    assert all(not scheduler._is_prefill_request(r) for r in scheduler.running)
    return reqs


def test_default_option_enabled_only_for_async_host_connector(model_dir, monkeypatch):
    s = make_scheduler(model_dir)
    assert s.host_prefetch_max_inflight == 0

    _attach_connector(s, AsyncHostConnector({}, xfer_mode="sync"))
    assert s.host_prefetch_max_inflight == 0

    _attach_connector(s, AsyncHostConnector({}, xfer_mode="async"))
    assert s.host_prefetch_max_inflight == 2

    monkeypatch.setenv("VLLM_NEURON_HOST_PREFETCH_MAX_INFLIGHT", "0")
    s_off = make_scheduler(model_dir)
    _attach_connector(s_off, AsyncHostConnector({}, xfer_mode="async"))
    # Explicit env override wins over async default.
    assert s_off._startup_scheduler_options["host_prefetch_max_inflight"] == "0"
    s_off._set_scheduler_options(s_off._startup_scheduler_options)
    assert s_off.host_prefetch_max_inflight == 0

    with pytest.raises(ValueError):
        s._set_scheduler_options({**s._startup_scheduler_options, "host_prefetch_max_inflight": -1})


def test_branch_32_zero_bubble_overlaps_host_pull_with_running_decodes(model_dir):
    """With host_prefetch enabled, Branch 3.2 runs all decodes AND starts the host load
    in the same step instead of hiding decodes for a 0-token bubble."""
    # Baseline (disabled): verify the 0-token decode stall exists when turned off.
    s_off = make_scheduler(model_dir, max_num_seqs=8)
    _start_decodes(s_off, ["D1", "D2"])
    conn_off = AsyncHostConnector({"H1": 64})
    _attach_connector(s_off, conn_off, max_inflight=0)
    h1_off = make_request("H1", tokens(1, 96), max_tokens=5)
    s_off.add_request(h1_off)
    out_off = s_off.schedule()
    assert out_off.total_num_scheduled_tokens == 0
    assert h1_off.status == RequestStatus.WAITING_FOR_REMOTE_KVS

    # Enabled: both running decodes execute AND H1 starts its async host load in 1 step,
    # while cold waiter C1 behind H1 stays untouched in waiting.
    s = make_scheduler(model_dir, max_num_seqs=8)
    _start_decodes(s, ["D1", "D2"])
    conn = AsyncHostConnector({"H1": 64})
    _attach_connector(s, conn)
    assert s.host_prefetch_max_inflight == 2
    h1 = make_request("H1", tokens(1, 96), max_tokens=5)
    c1 = make_request("C1", tokens(2, 96), max_tokens=5)
    s.add_request(h1)
    s.add_request(c1)

    out = s.schedule()
    assert set(out.num_scheduled_tokens.keys()) == {"D1", "D2"}
    assert out.total_num_scheduled_tokens == 2
    assert h1.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert h1 in s.kv_holding_waiting
    assert ("H1", 64) in conn.allocs
    assert [r.request_id for r in s.waiting] == ["C1"]
    assert s.host_kv_pulls_overlapped == 1


def test_branch_32_overlap_preserves_dspark_verify_row_budget(model_dir):
    """Overlapped host-KV pull schedules 0 compute tokens and never disturbs DSpark
    verify-row planning for running decodes."""
    s = make_scheduler(model_dir, max_num_seqs=8)
    # Activate DSpark verify-row budgeting on the scheduler (exact bucket map 1:8, 4:16, 8:32).
    s._rows_graphs = (8, 16, 32)
    s._rows_bucket_map = {1: 8, 2: 16, 4: 16, 8: 32}
    s.num_spec_tokens = 5
    d1, d2 = _start_decodes(s, ["D1", "D2"])
    # Give both decodes draft tokens so _share_verify_rows actively budgets rows.
    d1.spec_token_ids = [11, 12, 13, 14, 15]
    d2.spec_token_ids = [21, 22, 23, 24, 25]

    conn = AsyncHostConnector({"H1": 64})
    _attach_connector(s, conn)
    h1 = make_request("H1", tokens(3, 96), max_tokens=5)
    s.add_request(h1)

    out = s.schedule()
    assert set(out.num_scheduled_tokens.keys()) == {"D1", "D2"}
    assert out.total_num_scheduled_tokens <= 16
    assert out.total_num_scheduled_tokens >= 2
    assert h1.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert s.host_kv_pulls_overlapped == 1


def test_proactive_prefetch_during_branch_30_interleaved_decode(model_dir):
    """During a Branch 3.0 interleaved decode turn (while a long prefill is paused),
    proactively start a host-KV load for a waiting request behind a cold waiter."""
    s = make_scheduler(
        model_dir,
        max_num_seqs=8,
        prefill_chunks_per_decode_step=1,
    )
    _start_decodes(s, ["D1", "D2"], prompt_len=32, max_tokens=20)
    # Run one decode step so _prefill_steps_since_decode resets to 0 before P_LONG starts.
    step(s)

    # Start a long multi-chunk prefill (> CHUNK=256) so Branch 3.0 triggers after chunk 1.
    long_p = make_request("P_LONG", tokens(50, 512), max_tokens=5)
    s.add_request(long_p)
    prefills, decodes, _ = step(s)
    assert prefills == ["P_LONG"] and decodes == []
    assert s._prefill_steps_since_decode == 1

    # Queue a cold waiter C1 ahead of a host-hit waiter H1.
    conn = AsyncHostConnector({"H1": 64})
    _attach_connector(s, conn)
    c1 = make_request("C1", tokens(60, 96), max_tokens=5)
    h1 = make_request("H1", tokens(61, 96), max_tokens=5)
    s.add_request(c1)
    s.add_request(h1)

    # Next step is Branch 3.0 interleaved decode: D1 & D2 decode AND H1 prefetches!
    out_d = s.schedule()
    assert set(out_d.num_scheduled_tokens.keys()) == {"D1", "D2"}
    assert out_d.total_num_scheduled_tokens == 2
    assert h1.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert h1 in s.kv_holding_waiting
    # Cold waiter C1 remains at the front of waiting; P_LONG remains in running.
    assert [r.request_id for r in s.waiting] == ["C1"]
    assert any(r.request_id == "P_LONG" for r in s.running)
    assert s.host_kv_pulls_proactive == 1


def test_inflight_cap_and_finished_transfer_prefill_separation(model_dir):
    """Respect host_prefetch_max_inflight, and once a host load finishes, run its
    remaining uncached tail in a dedicated prefill step (never mixed with decodes)."""
    s = make_scheduler(model_dir, max_num_seqs=8)
    _start_decodes(s, ["D1", "D2"])
    conn = AsyncHostConnector({"H1": 64, "H2": 64})
    _attach_connector(s, conn, max_inflight=1)

    h1 = make_request("H1", tokens(10, 96), max_tokens=5)
    h2 = make_request("H2", tokens(11, 96), max_tokens=5)
    s.add_request(h1)
    s.add_request(h2)

    # Step 1: H1 overlaps with D1, D2 (hits inflight cap=1).
    p1, d1, _ = step(s)
    assert p1 == [] and set(d1) == {"D1", "D2"}
    assert h1.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert s._inflight_host_kv_loads() == 1
    assert s.host_kv_pulls_overlapped == 1

    # Step 2: inflight == cap (1), so H2 is NOT overlapped with decodes; Branch 3.2
    # falls back to normal admission (hides decodes).
    p2, d2, out2 = step(s)
    assert p2 == [] and d2 == [] and out2.total_num_scheduled_tokens == 0
    assert h2.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert s.host_kv_pulls_overlapped == 1

    # Complete H1's transfer: H1 must now run its uncached tail ALONE (not with decodes).
    s.finished_recving_kv_req_ids.add("H1")
    out3 = s.schedule()
    assert set(out3.num_scheduled_tokens.keys()) == {"H1"}
    assert "D1" not in out3.num_scheduled_tokens
    assert "D2" not in out3.num_scheduled_tokens


def test_tight_hbm_and_deferred_lookup_fall_back_safely(model_dir):
    """When HBM free blocks cannot guarantee protection of unpinned local prefix blocks,
    or when a connector lookup is deferred, _prepare_overlap_host_kv_pull returns False."""
    s = make_scheduler(model_dir, max_num_seqs=8, num_blocks=20, block_size=16)
    prefix = tokens(7, 64)  # 4 blocks cached in HBM
    finish(s, make_request("PRE", prefix, max_tokens=1))
    _start_decodes(s, ["D1", "D2"], prompt_len=32, max_tokens=20)

    conn = AsyncHostConnector({"H1": 128, "H_DEF": 128})
    conn.deferred.add("H_DEF")
    _attach_connector(s, conn)

    h_def = make_request("H_DEF", tokens(8, 160), max_tokens=5)
    assert not s._prepare_overlap_host_kv_pull(h_def, running_count=2)

    h1 = make_request("H1", prefix + tokens(9, 128), max_tokens=5)
    # Plenty of free blocks -> allowed, and local prefix blocks stay protected.
    assert s._prepare_overlap_host_kv_pull(h1, running_count=2)

    # Simulate tight HBM where running decodes could evict local prefix blocks.
    orig_free = s.kv_cache_manager.block_pool.get_num_free_blocks
    s.kv_cache_manager.block_pool.get_num_free_blocks = lambda: 4
    try:
        assert not s._prepare_overlap_host_kv_pull(h1, running_count=2)
    finally:
        s.kv_cache_manager.block_pool.get_num_free_blocks = orig_free
