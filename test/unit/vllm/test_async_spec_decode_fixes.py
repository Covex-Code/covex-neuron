# SPDX-License-Identifier: Apache-2.0
"""Regression tests for async speculative decoding correctness fixes in NeuronModelRunner."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner


def _make_minimal_runner(max_num_reqs: int = 8, num_spec: int = 7) -> NeuronModelRunner:
    r = NeuronModelRunner.__new__(NeuronModelRunner)
    r.max_num_reqs = max_num_reqs
    r.speculative_config = SimpleNamespace(num_speculative_tokens=num_spec)
    r.async_execution_buffer = {}
    r.use_async_scheduling = True
    r.device = torch.device("cpu")
    r.requests = {}
    r._async_spec_transition_full_draft_cache = {}
    r._draft_token_ids = None
    r._prefill_draft_tokens_cpu = None
    return r


def test_get_valid_sampled_token_count_uses_per_slot_prev_drafts():
    """Variable draft counts must return 1 + d_i per slot so _update_states does not jump positions."""
    r = _make_minimal_runner(max_num_reqs=6, num_spec=7)
    r.async_execution_buffer["prev_num_draft_tokens_list"] = [2, 1, 0, 2]
    counts = r._get_valid_sampled_token_count()
    assert counts == [3, 2, 1, 3, 8, 8]


def test_get_valid_sampled_token_count_fallback_when_unset():
    """Without prev_num_draft_tokens_list, falls back to [1 + num_spec] * max_num_reqs."""
    r = _make_minimal_runner(max_num_reqs=4, num_spec=5)
    assert r._get_valid_sampled_token_count() == [6, 6, 6, 6]


def test_prefill_transition_cache_prefers_cpu_materialized_drafts():
    """_cache_async_spec_transition_drafts consumes _prefill_draft_tokens_cpu and clears it."""
    r = _make_minimal_runner(max_num_reqs=4, num_spec=3)
    r._uses_async_spec_transition_cache = lambda: True
    r._draft_token_ids = torch.full((2, 4), 99, dtype=torch.int32)
    r._prefill_draft_tokens_cpu = torch.tensor(
        [[10, 11, 12, 13], [20, 21, 22, 23]], dtype=torch.int32
    )

    r._cache_async_spec_transition_drafts(["req-a", "req-b"])

    assert r._prefill_draft_tokens_cpu is None
    assert torch.equal(
        r._async_spec_transition_full_draft_cache["req-a"],
        torch.tensor([10, 11, 12, 13], dtype=torch.int32),
    )
    assert torch.equal(
        r._async_spec_transition_full_draft_cache["req-b"],
        torch.tensor([20, 21, 22, 23], dtype=torch.int32),
    )


def test_get_cached_transition_draft_pieces_slices_variable_draft_counts():
    """Cached transition drafts slice cleanly to 1 + d_i per request."""
    r = _make_minimal_runner(max_num_reqs=4, num_spec=3)
    r._async_spec_transition_full_draft_cache = {
        "req-a": torch.tensor([10, 11, 12, 13], dtype=torch.int32),
        "req-b": torch.tensor([20, 21, 22, 23], dtype=torch.int32),
    }
    res = r._get_cached_transition_draft_pieces(["req-a", "req-b"], [2, 0])
    assert res is not None
    full_flat, drafts_flat = res
    assert full_flat.tolist() == [10, 11, 12, 20]
    assert drafts_flat.tolist() == [11, 12]


def test_sync_spec_decode_without_async_execution_buffer():
    """Synchronous scheduling (--no-async-scheduling, e.g. dstack with DSPARK_ROWS)
    never initializes self.async_execution_buffer in NeuronModelRunner.__init__.
    _get_valid_sampled_token_count() must NOT raise AttributeError.
    """
    r = NeuronModelRunner.__new__(NeuronModelRunner)
    r.max_num_reqs = 32
    r.speculative_config = SimpleNamespace(num_speculative_tokens=7)
    r.use_async_scheduling = False
    assert not hasattr(r, "async_execution_buffer")
    assert r._get_valid_sampled_token_count() == [8] * 32


def test_update_states_sync_spec_decode_no_async_attrs(monkeypatch):
    """End-to-end _update_states() under sync scheduling (use_async_scheduling=False)
    with speculative decoding enabled and NONE of the async-only __init__ attributes
    present. Reproduces the exact 5L dstack Trn2 first-request failure mode.
    """
    import vllm_neuron.vllm.worker.neuron_model_runner as nmr

    monkeypatch.setattr(nmr, "get_pp_group", lambda: SimpleNamespace(is_last_rank=True))

    class _MinimalInputBatch:
        def __init__(self):
            self.req_id_to_index: dict[str, int] = {}
            self.req_ids: list[str] = []
            self.prev_req_id_to_index = None
            self.vocab_size = 32000
            self.num_prompt_tokens = [0] * 8
            self.num_tokens_no_spec = [0] * 8
            self.num_computed_tokens_cpu = [0] * 8
            self.block_table = SimpleNamespace(append_row=lambda *a, **kw: None)

        def remove_request(self, req_id: str) -> None:
            self.req_id_to_index.pop(req_id, None)
            if req_id in self.req_ids:
                self.req_ids.remove(req_id)

        def add_request(self, req_state) -> None:
            idx = len(self.req_id_to_index)
            self.req_id_to_index[req_state.req_id] = idx
            self.req_ids.append(req_state.req_id)
            self.num_prompt_tokens[idx] = len(req_state.prompt_token_ids)
            self.num_tokens_no_spec[idx] = len(req_state.prompt_token_ids)

        def update_req_spec_token_ids(self, *a, **kw) -> None:
            pass

        def condense(self, *a, **kw) -> None:
            pass

        def refresh_metadata(self) -> None:
            pass

    r = NeuronModelRunner.__new__(NeuronModelRunner)
    r.max_num_reqs = 8
    r.speculative_config = SimpleNamespace(num_speculative_tokens=7)
    r.use_async_scheduling = False
    r.drafter = None
    r.device = torch.device("cpu")
    r.requests = {}
    r.input_batch = _MinimalInputBatch()
    r.num_prompt_logprobs = {}
    r.is_pooling_model = False
    r.mm_language_model_only = False
    r.uses_mrope = False
    r.mm_encoder_only = False
    r.encoder_cache = {}
    r._keep_batch_on_empty_step = lambda *a, **kw: False
    r._update_req_block_ids = lambda *a, **kw: None
    r._may_reorder_batch = lambda *a, **kw: None

    # Confirm NONE of the async-only attributes exist on this sync runner.
    for attr in (
        "async_execution_buffer",
        "_async_output_materialized_this_step",
        "_dummy_output_keepalive",
        "_async_steps",
        "_sync_fallback_steps",
        "_batch_composition_changed",
        "_transition_bonus_tensor",
    ):
        assert not hasattr(r, attr)

    new_req = SimpleNamespace(
        req_id="smoke-short-0",
        prompt_token_ids=[1, 2, 3, 4],
        prompt_embeds=None,
        mm_features=[],
        sampling_params=None,
        pooling_params=None,
        block_ids=([0],),
        num_computed_tokens=0,
        lora_request=None,
    )
    sched_prefill = SimpleNamespace(
        finished_req_ids=set(),
        num_scheduled_tokens={"smoke-short-0": 4},
        scheduled_new_reqs=[new_req],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=[],
            resumed_req_ids=set(),
            new_token_ids=[],
            new_block_ids=[],
            num_computed_tokens=[],
            num_output_tokens=[],
        ),
        scheduled_spec_decode_tokens={},
        free_encoder_mm_hashes=[],
    )
    # Must not raise AttributeError: 'NeuronModelRunner' object has no attribute 'async_execution_buffer'
    r._update_states(sched_prefill)
    assert "smoke-short-0" in r.requests

    # Step 2: cached sync spec-decode step with scheduled draft tokens
    sched_decode = SimpleNamespace(
        finished_req_ids=set(),
        num_scheduled_tokens={"smoke-short-0": 4},
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=["smoke-short-0"],
            resumed_req_ids=set(),
            new_token_ids=[],
            new_block_ids=[None],
            num_computed_tokens=[4],
            num_output_tokens=[1],
        ),
        scheduled_spec_decode_tokens={"smoke-short-0": [10, 11, 12]},
        free_encoder_mm_hashes=[],
    )
    r._update_states(sched_decode)
    assert r.requests["smoke-short-0"].num_computed_tokens == 4


def test_neuron_model_runner_async_attr_and_privateuse1_contracts(monkeypatch):
    """Static + dynamic contract guards preventing sync/async attribute leaks and
    mixed-dtype CPU->PrivateUse1 transfers in NeuronModelRunner."""
    import ast
    import inspect

    # 1. Static AST guard: _get_valid_sampled_token_count and _update_states must not
    #    access self.async_execution_buffer directly without getattr/use_async_scheduling.
    src_gvs = inspect.getsource(NeuronModelRunner._get_valid_sampled_token_count)
    assert "self.async_execution_buffer." not in src_gvs, (
        "_get_valid_sampled_token_count must use getattr(self, 'async_execution_buffer', None)"
    )
    src_upd = inspect.getsource(NeuronModelRunner._update_states)
    assert "if self.use_async_scheduling" in src_upd

    # 2. Dynamic strict PrivateUse1 guard for _get_cached_transition_draft_pieces:
    #    int64 CPU draft tensors must cast to int32 ON CPU before H2D .to(device).
    class _StrictDev:
        type = "privateuseone"

    strict_dev = _StrictDev()
    orig_to = torch.Tensor.to

    def _checked_to(self, *args, **kwargs):
        moving = any(a is strict_dev for a in args) or kwargs.get("device") is strict_dev
        if moving:
            for a in args:
                if isinstance(a, torch.dtype) and a != self.dtype:
                    raise RuntimeError("PrivateUse1 rejects mixed-dtype H2D .to()!")
            if kwargs.get("dtype") is not None and kwargs["dtype"] != self.dtype:
                raise RuntimeError("PrivateUse1 rejects mixed-dtype H2D .to()!")
            return self
        return orig_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", _checked_to)
    r = _make_minimal_runner(max_num_reqs=4, num_spec=3)
    r.device = strict_dev
    r._async_spec_transition_full_draft_cache = {
        "req-a": torch.tensor([10, 11, 12, 13], dtype=torch.int64),
    }
    res = r._get_cached_transition_draft_pieces(["req-a"], [2])
    assert res is not None
    full_flat, drafts_flat = res
    assert full_flat.dtype == torch.int32 and drafts_flat.dtype == torch.int32
    assert full_flat.tolist() == [10, 11, 12]
    assert drafts_flat.tolist() == [11, 12]
