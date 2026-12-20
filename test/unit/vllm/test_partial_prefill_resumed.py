# SPDX-License-Identifier: Apache-2.0
"""Regression tests for resumed preempted requests in NeuronModelRunner.

When a decoding request is preempted and resumed with chunked prefill,
``num_tokens = num_prompt_tokens + len(output_token_ids)`` exceeds
``num_prompt_tokens``. For resumed chunks past ``num_prompt_tokens``:

1. ``_get_partial_prefill_req_ids`` must compare against ``num_tokens`` so
   intermediate resumed chunks discard their sampled tokens (avoiding
   ``AsyncScheduler`` ``num_output_placeholders`` underflow).
2. ``_create_padded_inputs`` must pad when ``num_scheduled_tokens_padded >
   num_scheduled_tokens`` even after ``num_computed_tokens >= num_prompt_tokens``
   (avoiding unpadded tensors like 610 hitting ``fail_on_recompile``).
3. ``_is_decode_row`` must require ``num_computed >= num_tokens - 1`` so a
   resumed prefill chunk past ``num_prompt_tokens`` is not misclassified as
   decode.
"""

from types import SimpleNamespace

import numpy as np
import torch

from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner


def _make_runner(req_specs):
    """Build a minimal NeuronModelRunner stub."""
    runner = object.__new__(NeuronModelRunner)
    requests = {}
    req_ids = []
    req_id_to_index = {}
    num_computed_tokens_cpu = []
    for idx, (req_id, num_prompt, num_output, num_computed) in enumerate(req_specs):
        requests[req_id] = SimpleNamespace(
            num_prompt_tokens=num_prompt,
            num_tokens=num_prompt + num_output,
            num_computed_tokens=num_computed,
        )
        req_ids.append(req_id)
        req_id_to_index[req_id] = idx
        num_computed_tokens_cpu.append(num_computed)
    runner.requests = requests
    runner.input_batch = SimpleNamespace(
        req_ids=req_ids,
        req_id_to_index=req_id_to_index,
        num_computed_tokens_cpu=num_computed_tokens_cpu,
    )
    return runner


def test_normal_prefill_chunks():
    runner = _make_runner(
        [
            ("mid", 4096, 0, 0),
            ("final", 4096, 0, 2048),
        ]
    )
    sched = SimpleNamespace(num_scheduled_tokens={"mid": 2048, "final": 2048})
    partial = runner._get_partial_prefill_req_ids(sched, ["mid", "final"])
    assert partial == {"mid"}


def test_resumed_preempted_prefill_past_prompt_tokens_is_discarded():
    """Exact C24 crash case 1: resumed chunk past num_prompt_tokens but < num_tokens."""
    runner = _make_runner(
        [
            ("resumed_mid", 96000, 2500, 96000),
            ("resumed_final", 96000, 2500, 98048),
        ]
    )
    sched = SimpleNamespace(
        num_scheduled_tokens={"resumed_mid": 2048, "resumed_final": 452}
    )
    partial = runner._get_partial_prefill_req_ids(
        sched, ["resumed_mid", "resumed_final"]
    )
    assert partial == {"resumed_mid"}


def test_decode_sync_and_async_not_discarded():
    runner = _make_runner(
        [
            ("sync_dec", 1000, 50, 1049),
            ("async_dec", 1000, 50, 1050),
        ]
    )
    sched = SimpleNamespace(num_scheduled_tokens={"sync_dec": 1, "async_dec": 1})
    partial = runner._get_partial_prefill_req_ids(sched, ["sync_dec", "async_dec"])
    assert partial == set()


def test_resumed_preempted_chunk_gets_padded_to_bucket():
    """Exact C24 crash case 2: 610-token resumed tail past num_prompt_tokens pads to 1024."""
    runner = _make_runner([("resumed_tail", 96000, 2658, 98048)])
    sched = SimpleNamespace(
        num_scheduled_tokens={"resumed_tail": 610},
        num_scheduled_tokens_padded={"resumed_tail": 1024},
    )
    input_ids = torch.arange(610, dtype=torch.int32)
    positions = torch.arange(98048, 98048 + 610, dtype=torch.long)
    padded_ids, padded_pos, _, pad_map = runner._create_padded_inputs(
        input_ids,
        positions,
        sched,
        ["resumed_tail"],
        np.array([1024]),
    )
    assert padded_ids.shape == (1024,)
    assert padded_pos.shape == (1024,)
    assert pad_map == {"resumed_tail": 414}


def test_is_decode_row_false_for_resumed_prefill_past_prompt():
    runner = _make_runner(
        [
            ("resumed_tail", 96000, 2658, 98048),
            ("sync_dec", 1000, 50, 1049),
            ("async_dec", 1000, 50, 1050),
        ]
    )
    assert runner._is_decode_row(0) is False
    assert runner._is_decode_row(1) is True
    assert runner._is_decode_row(2) is True


def test_apply_sampled_tokens_strips_optimistic_placeholders():
    """Async spec decode: _update_states appends [-1] * prev_draft before get_output runs.

    When the async-output thread then applies the previous step's real sampled tokens,
    trailing -1 placeholders must be stripped first so output_token_ids neither traps
    -1s in the middle nor inflates req_state.num_tokens (which previously broke both
    _is_decode_row and _get_partial_prefill_req_ids).
    """

    class _ReqState:
        def __init__(self, num_prompt, output_token_ids):
            self.num_prompt_tokens = num_prompt
            self.output_token_ids = list(output_token_ids)

        @property
        def num_tokens(self):
            return self.num_prompt_tokens + len(self.output_token_ids)

    runner = object.__new__(NeuronModelRunner)
    # Prompt=1000, K=50 real outputs, then _update_states(t) optimistically added [-1] * 7
    # for step t-1 (d_{t-1}=7) -> num_computed = 1000 + 50 + 7 = 1057.
    req = _ReqState(1000, list(range(10, 60)) + [-1] * 7)
    runner.requests = {"r0": req}
    runner.input_batch = SimpleNamespace(
        req_ids=["r0"],
        req_id_to_index={"r0": 0},
        num_computed_tokens_cpu=[1057],
        num_tokens_no_spec=np.array([1050], dtype=np.int32),
        token_ids_cpu_tensor=torch.zeros((1, 1100), dtype=torch.int32),
    )

    # Async-output thread materializes step t-1: accepted 6/7 drafts -> 7 real tokens.
    runner._apply_sampled_tokens([[201, 202, 203, 204, 205, 206, 207]], ["r0"])

    assert -1 not in req.output_token_ids
    assert len(req.output_token_ids) == 57
    assert req.output_token_ids[-7:] == [201, 202, 203, 204, 205, 206, 207]
    assert req.num_tokens == 1057
    # Step t still sees r0 as a decode row (1057 >= 1057 - 1).
    assert runner._is_decode_row(0) is True
    # Even with d_t = 2 < a_{t-1} = 6, step t is NOT misclassified as partial prefill.
    sched = SimpleNamespace(
        num_scheduled_tokens={"r0": 3},
        scheduled_spec_decode_tokens={"r0": [-1, -1]},
        scheduled_cached_reqs=SimpleNamespace(req_ids=["r0"], num_output_tokens=[58]),
        scheduled_new_reqs=[],
    )
    assert runner._get_partial_prefill_req_ids(sched, ["r0"]) == set()


def test_partial_prefill_uses_scheduler_snapshot_on_async_decode_with_inflated_state():
    """Even if req_state.num_tokens were inflated past num_computed + num_scheduled,
    _get_partial_prefill_req_ids must trust the scheduler snapshot (both spec decode
    and d_t=0 plain decode) while still catching true resumed partial prefills."""
    runner = _make_runner(
        [
            # Inflated req_state.num_tokens = 1000 + 64 = 1064 > num_computed(1057) + 1 = 1058,
            # but scheduler snapshot says num_output_tokens=58 -> 1057 + 1 >= 1058 (decode!).
            ("async_plain", 1000, 64, 1057),
            ("async_spec", 1000, 64, 1057),
            # True resumed partial prefill: prompt=96000, 2500 outputs, computed=96000, sched=2048.
            ("resumed_mid", 96000, 2500, 96000),
            # Brand-new partial prefill: prompt=4096, computed=0, sched=2048.
            ("new_mid", 4096, 0, 0),
        ]
    )
    sched = SimpleNamespace(
        num_scheduled_tokens={
            "async_plain": 1,
            "async_spec": 3,
            "resumed_mid": 2048,
            "new_mid": 2048,
        },
        scheduled_spec_decode_tokens={"async_spec": [-1, -1]},
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=["async_plain", "async_spec", "resumed_mid"],
            num_output_tokens=[58, 58, 2500],
        ),
        scheduled_new_reqs=[SimpleNamespace(req_id="new_mid")],
    )
    partial = runner._get_partial_prefill_req_ids(
        sched, ["async_plain", "async_spec", "resumed_mid", "new_mid"]
    )
    assert partial == {"resumed_mid", "new_mid"}
