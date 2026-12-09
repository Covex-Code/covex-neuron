# SPDX-License-Identifier: Apache-2.0
"""kv_cache_overcommit: a prompt that does not fit in the free KV blocks must not stall the scheduler.

Upstream admits a new prompt only if its whole prompt fits in the free blocks. The step that tries it
hides the running decodes, so when it does not fit the step schedules nothing, the decodes that hold
the blocks never finish, and every later step repeats it.

Runs the real NeuronScheduler on CPU with a 100-block cache: 4 requests decode and fill most of it,
then a 900-token prompt (57 blocks) arrives.

    pytest test/unit/vllm/core/test_overcommit_blocked_prefill.py
"""

import pytest
import torch
from vllm.config import (
    CacheConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

from vllm_neuron.vllm.core.scheduler import NeuronScheduler

BLOCK, NUM_BLOCKS, MAX_LEN, CHUNK, MAX_SEQS = 16, 100, 1600, 256, 8
STALLED = 200  # this many steps in a row that schedule nothing = stuck


def make_scheduler() -> NeuronScheduler:
    model = ModelConfig(
        model="facebook/opt-125m", dtype="float16", seed=42, max_model_len=MAX_LEN
    )
    sched = SchedulerConfig(
        max_num_seqs=MAX_SEQS,
        max_num_batched_tokens=CHUNK,
        max_model_len=MAX_LEN,
        enable_chunked_prefill=True,
        is_encoder_decoder=False,
        watermark=0.0,
    )
    cache = CacheConfig(
        block_size=BLOCK,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=True,
    )
    neuron = {
        "neuron_config": {
            "kv_cache_overcommit": True,
            "num_batched_tokens_buckets": [CHUNK],
            "num_seqs_buckets": [1, MAX_SEQS],
        }
    }
    config = VllmConfig(
        scheduler_config=sched,
        model_config=model,
        cache_config=cache,
        parallel_config=ParallelConfig(),
        additional_config=neuron,
    )
    spec = FullAttentionSpec(
        block_size=BLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    kv_config = KVCacheConfig(
        num_blocks=NUM_BLOCKS,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["layer"], spec)],
    )
    cache.num_gpu_blocks = NUM_BLOCKS
    register_all_kvcache_specs(config)
    return NeuronScheduler(
        vllm_config=config,
        kv_cache_config=kv_config,
        block_size=BLOCK,
        log_stats=True,
        structured_output_manager=StructuredOutputManager(config),
    )


def make_request(rid: str, prompt_len: int, token: int, max_tokens: int) -> Request:
    params = SamplingParams(ignore_eos=True, max_tokens=max_tokens)
    params.update_from_generation_config({}, 50256)
    return Request(
        request_id=rid,
        prompt_token_ids=[token] * prompt_len,
        sampling_params=params,
        pooling_params=None,
        block_hasher=get_request_block_hasher(BLOCK, sha256),
    )


def step(scheduler: NeuronScheduler) -> int:
    """One schedule() plus a fake model run; returns the tokens scheduled."""
    out = scheduler.schedule()
    ids = list(out.num_scheduled_tokens)
    sampled = []
    for rid in ids:
        req = scheduler.requests[rid]
        sampled.append([7] if req.num_computed_tokens >= req.num_prompt_tokens else [])
    scheduler.update_from_output(
        out,
        ModelRunnerOutput(
            req_ids=ids,
            req_id_to_index={r: i for i, r in enumerate(ids)},
            sampled_token_ids=sampled,
        ),
    )
    return out.total_num_scheduled_tokens


def run_blocked_prompt() -> tuple[int, int]:
    """Returns (unfinished requests, longest run of steps that scheduled nothing)."""
    init_none_hash(sha256)
    scheduler = make_scheduler()
    for i in range(4):
        scheduler.add_request(make_request(f"a{i}", 300, i + 1, 300))
    for _ in range(40):  # prefill the four (two chunks each), then a few decodes
        step(scheduler)
    scheduler.add_request(make_request("big", 900, 9, 50))
    empty = longest = steps = 0
    while scheduler.get_num_unfinished_requests() and steps < 20000 and empty < STALLED:
        empty = empty + 1 if step(scheduler) == 0 else 0
        longest = max(longest, empty)
        steps += 1
    return scheduler.get_num_unfinished_requests(), longest


def test_blocked_prompt_waits_while_decodes_run():
    unfinished, longest_empty = run_blocked_prompt()
    assert unfinished == 0
    assert longest_empty <= 1


def test_without_the_hold_the_scheduler_stalls(monkeypatch: pytest.MonkeyPatch):
    # The bug this fix addresses: with the hold disabled, nothing is ever scheduled again.
    monkeypatch.setattr(NeuronScheduler, "_hold_blocked_prefill", lambda self: False)
    unfinished, longest_empty = run_blocked_prompt()
    assert unfinished > 0
    assert longest_empty >= STALLED
