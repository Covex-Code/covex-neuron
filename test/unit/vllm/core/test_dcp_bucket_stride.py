# SPDX-License-Identifier: Apache-2.0
"""The scheduler's DCP bucket stride must match the runner's when KV groups have different block sizes.

Before it builds the scheduler, the engine core sets cache_config.block_size to the smallest group block size.
With FP8 global layers at block 32 and BF16 sliding layers at block 16 that is 16, while the worker runner
aligns its prefill buckets to DCP x 32. The scheduler takes the block size from the DCP-sharded groups.

    pytest test/unit/vllm/core/test_dcp_bucket_stride.py
"""

from types import SimpleNamespace

import pytest
import torch
from vllm.v1 import kv_cache_interface as kci

from vllm_neuron.utils.bucket_utils import resolve_num_batched_tokens_buckets
from vllm_neuron.vllm.core.scheduler import _dcp_bucket_stride

DCP, WORKER_BLOCK, ENGINE_BLOCK = 8, 32, 16


def kv_cache_config(with_global=True):
    groups = []
    if with_global:
        groups.append(
            kci.KVCacheGroupSpec(
                ["layers.3.self_attn"],
                kci.FullAttentionSpec(
                    block_size=WORKER_BLOCK,
                    num_kv_heads=1,
                    head_size=128,
                    dtype=torch.float8_e4m3fn,
                ),
            )
        )
    for i in range(3):
        groups.append(
            kci.KVCacheGroupSpec(
                [f"layers.{i}.self_attn"],
                kci.SlidingWindowSpec(
                    block_size=ENGINE_BLOCK,
                    num_kv_heads=1,
                    head_size=128,
                    dtype=torch.bfloat16,
                    sliding_window=512,
                    dcp_sharded=False,
                ),
            )
        )
    return kci.KVCacheConfig(num_blocks=64, kv_cache_tensors=[], kv_cache_groups=groups)


def engine_config(dcp=DCP):
    # cache_config.block_size as the engine core leaves it: the smallest group block size.
    return SimpleNamespace(
        cache_config=SimpleNamespace(block_size=ENGINE_BLOCK),
        parallel_config=SimpleNamespace(decode_context_parallel_size=dcp),
    )


def test_stride_comes_from_the_dcp_sharded_group():
    assert _dcp_bucket_stride(engine_config(), kv_cache_config()) == DCP * WORKER_BLOCK


def test_without_dcp_the_stride_is_1():
    assert _dcp_bucket_stride(engine_config(dcp=1), kv_cache_config()) == 1


def test_without_a_sharded_group_the_cache_block_size_is_used():
    stride = _dcp_bucket_stride(engine_config(), kv_cache_config(with_global=False))
    assert stride == DCP * ENGINE_BLOCK


@pytest.mark.parametrize("auto_buckets", [None, [2048]])
def test_scheduler_buckets_match_the_runner(auto_buckets):
    def buckets(stride):
        return resolve_num_batched_tokens_buckets(
            2048, auto_buckets=auto_buckets, dcp_stride=stride
        )

    # NeuronModelRunner.__init__: DCP x the worker's cache_config.block_size.
    runner = buckets(DCP * WORKER_BLOCK)
    assert buckets(_dcp_bucket_stride(engine_config(), kv_cache_config())) == runner
    if auto_buckets is None:
        # The stride from the engine's block size would keep a 128-token bucket the runner never compiles.
        assert buckets(DCP * ENGINE_BLOCK) != runner
