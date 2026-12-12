# SPDX-License-Identifier: Apache-2.0
"""DCP next to sliding-window KV groups on vLLM 0.32: only full-attention KV is sharded.

vLLM 0.32 handles this itself through ``AttentionSpec.dcp_sharded``; the runner
builds sliding-window specs with ``dcp_sharded=False``. These checks replace the
tests of the 0.29-only ``dcp_sliding_window_patch``.

    pytest test/unit/vllm/test_dcp_sliding_window.py
"""

from types import SimpleNamespace

import pytest
import torch
from vllm.v1 import kv_cache_interface as kci
from vllm.v1.core import kv_cache_utils as kcu
from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator

BLOCK = 32
DCP = 8


def full_spec():
    return kci.FullAttentionSpec(
        block_size=BLOCK, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )


def sliding_spec(window=512):
    # As NeuronModelRunner.get_kv_cache_spec builds it.
    return kci.SlidingWindowSpec(
        block_size=BLOCK,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        sliding_window=window,
        dcp_sharded=False,
    )


def vllm_config(dcp, max_model_len=524288):
    return SimpleNamespace(
        max_in_flight_tokens=2048,
        model_config=SimpleNamespace(max_model_len=max_model_len),
        parallel_config=SimpleNamespace(decode_context_parallel_size=dcp),
    )


def hybrid_coordinator(specs, dcp):
    groups = [kci.KVCacheGroupSpec([f"layers.{i}"], s) for i, s in enumerate(specs)]
    return HybridKVCacheCoordinator(
        kci.KVCacheConfig(num_blocks=64, kv_cache_tensors=[], kv_cache_groups=groups),
        max_model_len=4096,
        max_in_flight_tokens=2048,
        use_eagle=False,
        enable_caching=True,
        enable_kv_cache_events=False,
        dcp_world_size=dcp,
        pcp_world_size=1,
        scheduler_block_size=BLOCK * dcp,
        hash_block_size=BLOCK,
    )


def runner_class():
    # The runner needs the Neuron packages (libtorch_neuronx_lite, torch_xla): on a host without them
    # the runner tests are skipped; they run on a Neuron instance.
    pytest.importorskip("torch_xla")
    from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

    return NeuronModelRunner


def test_full_attention_block_scales_with_dcp():
    assert kcu.resolve_dcp_kv_block_size(full_spec(), DCP) == BLOCK * DCP


def test_sliding_window_block_is_not_scaled():
    assert kcu.resolve_dcp_kv_block_size(sliding_spec(), DCP) == BLOCK


def test_sliding_window_memory_does_not_depend_on_dcp():
    spec = sliding_spec()
    assert spec.max_memory_usage_bytes(vllm_config(DCP)) == spec.max_memory_usage_bytes(
        vllm_config(1)
    )


def test_hybrid_coordinator_accepts_replicated_sliding_window_groups_with_dcp():
    coordinator = hybrid_coordinator([full_spec(), sliding_spec()], DCP)
    assert [m.block_size for m in coordinator.single_type_managers] == [BLOCK * DCP, BLOCK]


def test_hybrid_coordinator_refuses_sharded_sliding_window_groups_with_dcp():
    sharded = kci.SlidingWindowSpec(
        block_size=BLOCK, num_kv_heads=1, head_size=128, dtype=torch.bfloat16, sliding_window=512
    )
    with pytest.raises(AssertionError):
        hybrid_coordinator([full_spec(), sharded], DCP)


@pytest.mark.parametrize(
    "spec, sharded", [(full_spec(), True), (sliding_spec(), False)]
)
def test_runner_group_cp(spec, sharded):
    NeuronModelRunner = runner_class()
    runner = SimpleNamespace(cp_world_size=DCP, cp_rank=3)
    runner._spec_is_dcp_sharded = NeuronModelRunner._spec_is_dcp_sharded
    got = NeuronModelRunner._group_cp(runner, spec)
    assert got == ((DCP, 3) if sharded else (1, 0))


def test_runner_refuses_dcp_without_sharded_kv():
    NeuronModelRunner = runner_class()
    runner = SimpleNamespace(cp_world_size=DCP)
    runner._spec_is_dcp_sharded = NeuronModelRunner._spec_is_dcp_sharded
    with pytest.raises(ValueError, match="decode-context-parallel-size"):
        NeuronModelRunner._check_dcp_shards_some_kv(runner, [sliding_spec()])
    NeuronModelRunner._check_dcp_shards_some_kv(runner, [full_spec(), sliding_spec()])
