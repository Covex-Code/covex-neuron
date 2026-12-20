# SPDX-License-Identifier: Apache-2.0
"""Multi-step closed-loop regression tests for async scheduling + DSpark variable rows.

Closes the unit-test blind spots exposed during 64-layer bring-up:
1. Multi-step ``prefill -> bN(d_i < K) -> steady bN(d_i < K) -> shrink -> resume``
   closed loop through real ``NeuronModelRunner`` helpers, ``DSparkRowsRunnerMixin``,
   ``@async_speculative_decoding``, ``correct_spec_decode_positions_and_slot_mapping``,
   and ``rejection_sampler`` (catches ``_get_valid_sampled_token_count`` position jumps).
2. Zero-recompile verification under ``torch.compile`` across steps whose per-request
   ``num_draft_tokens`` change while graph shape ``(padded_reqs, graph_rows)`` is fixed.
3. Prefill ``draft_pre`` HBM retention invariant across a 24-request prefill burst.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.v1.spec_decode.metadata import SpecDecodeMetadata

from vllm_neuron.nn.rejection_sampler import rejection_sampler
from vllm_neuron.vllm.spec_decode import dspark_rows
from vllm_neuron.vllm.spec_decode.decorator import async_speculative_decoding
from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner


def _make_stub_runner(max_num_reqs: int = 8, k: int = 7, rows_cfg: tuple[int, ...] = (16, 32)):
    """Build a minimal NeuronModelRunner instance with real DSparkRows + async methods."""
    r = NeuronModelRunner.__new__(NeuronModelRunner)
    r.device = torch.device("cpu")
    r.use_async_scheduling = True
    r.is_eagle3_spec = False
    r.is_dflash_spec = True
    r.speculative_config = SimpleNamespace(method="dspark", num_speculative_tokens=k)
    r.max_num_reqs = max_num_reqs
    r.vocab_size = 10000
    r._rows_graphs_cache = rows_cfg
    r._rows_step = None
    r._rows_use_async_draft_source = False
    r._batch_composition_changed = False
    r._transition_bonus_tensor = None
    r._async_steps = 0
    r._sync_fallback_steps = 0
    r.async_execution_buffer = {}
    r._async_spec_transition_full_draft_cache = {}
    r._prefill_draft_tokens_cpu = None
    r._draft_token_ids = None
    r._last_step_num_draft_tokens = None
    r.requests = {}
    r.input_batch = SimpleNamespace(
        req_ids=[],
        req_id_to_index={},
        prev_req_id_to_index={},
        num_reqs=0,
    )
    r._is_decode = lambda: True
    return r


def _make_decorated_target_model(vocab_size: int = 10000):
    @async_speculative_decoding
    class _ToyTarget:
        def __init__(self):
            self.config = SimpleNamespace(vocab_size=vocab_size)
            self.last_seen = {}

        def forward(
            self,
            input_ids,
            positions=None,
            attn_metadata=None,
            spec_decode_metadata=None,
            target_tokens_override=None,
        ):
            self.last_seen = {
                "input_ids": input_ids.clone(),
                "positions": positions.clone(),
                "slot_mapping": attn_metadata["layers.0.self_attn"]["slot_mapping"].clone(),
                "draft_token_ids": spec_decode_metadata.draft_token_ids.clone(),
            }
            sampled = rejection_sampler(spec_decode_metadata, target_tokens_override)
            return (sampled,)

    return _ToyTarget()


def test_multistep_async_variable_drafts_exact_positions_and_inputs():
    """Closed-loop 4-step trace: prefill burst -> b6(d<K) -> steady b6(d<K) -> shrink b5.

    Verifies that CPU _update_states stays an exact no-op when d_i < K, that
    on-device correction computes exact true positions and DCP=8 slot_mapping
    after partial rejections, and that shrink/condense remapping is bit-exact.
    """
    k = 7
    padded_reqs = 8
    graph_rows = 16
    block_size = 32
    cp_world_size = 8
    cp_rank = 3
    r = _make_stub_runner(max_num_reqs=padded_reqs, k=k, rows_cfg=(graph_rows,))
    model = _make_decorated_target_model(vocab_size=r.vocab_size)

    # 6 requests finish prefill at known prompt lengths; draft_pre produces [1+K] rows.
    req_ids = [f"gsm{i}" for i in range(6)]
    true_pos = {rid: 100 + i * 17 for i, rid in enumerate(req_ids)}
    # Per-request block tables: [8, 16] blocks (block_ids > 0 for live reqs, 0 for pad)
    bt = torch.zeros((padded_reqs, 16), dtype=torch.int32)
    for i in range(6):
        bt[i] = torch.arange(1 + i * 16, 1 + (i + 1) * 16, dtype=torch.int32)

    r.requests = {rid: SimpleNamespace(prev_num_draft_len=0) for rid in req_ids}
    # Step 0: prefill burst caches CPU draft rows [anchor, d1..d7] per request.
    prefill_drafts = {}
    for i, rid in enumerate(req_ids):
        row = torch.tensor([1000 + i * 100 + j for j in range(1 + k)], dtype=torch.int32)
        prefill_drafts[rid] = row
        r._draft_token_ids = row.unsqueeze(0)
        r._prefill_draft_tokens_cpu = row.unsqueeze(0).clone()
        r._cache_async_spec_transition_drafts([rid])
        assert r._async_spec_transition_full_draft_cache[rid].device.type == "cpu"

    def _expected_dcp_slot(pos: int, req_slot: int, is_live: bool) -> int:
        if not is_live:
            return 0
        vblock = block_size * cp_world_size
        bnum = pos // vblock
        bid = int(bt[req_slot, bnum].item())
        voff = pos % vblock
        owner = voff // block_size
        if bid <= 0 or owner != cp_rank:
            return 0
        return bid * block_size + (voff % block_size)

    def _run_verify_step(
        cur_req_ids: list[str],
        drafts: list[int],
        sched_optimistic_pos: dict[str, int],
        composition_changed: bool,
        accept_counts: list[int],
    ):
        n = len(cur_req_ids)
        # Simulate _update_states CPU no-op adjustment for continuing requests.
        valid_counts = r._get_valid_sampled_token_count()
        cpu_num_computed = {}
        for rid in cur_req_ids:
            req_state = r.requests[rid]
            num_comp = sched_optimistic_pos[rid]
            if req_state.prev_num_draft_len and r.use_async_scheduling:
                prev_idx = r.input_batch.prev_req_id_to_index.get(rid)
                if prev_idx is not None:
                    num_acc = valid_counts[prev_idx] - 1
                    num_rej = req_state.prev_num_draft_len - num_acc
                    assert num_rej == 0, f"CPU _update_states drifted by {-num_rej} for {rid}"
                    num_comp -= num_rej
            cpu_num_computed[rid] = num_comp

        # Update input_batch and req_state.prev_num_draft_len (as _update_states does).
        r.input_batch.prev_req_id_to_index = dict(r.input_batch.req_id_to_index)
        r.input_batch.req_ids = list(cur_req_ids)
        r.input_batch.req_id_to_index = {rid: idx for idx, rid in enumerate(cur_req_ids)}
        r.input_batch.num_reqs = n
        for rid, d in zip(cur_req_ids, drafts):
            r.requests[rid].prev_num_draft_len = d

        layout = dspark_rows.build_layout(drafts, padded_reqs, graph_rows)
        r._rows_step = layout
        r._batch_composition_changed = composition_changed

        # Build CPU placeholder input_ids and optimistic positions.
        pos_list = []
        for rid, d in zip(cur_req_ids, drafts):
            base = cpu_num_computed[rid]
            pos_list.extend(range(base, base + 1 + d))
        pos_list.extend([0] * (graph_rows - len(pos_list)))
        positions = torch.tensor(pos_list, dtype=torch.int32)
        cpu_input_ids = torch.full((graph_rows,), -1, dtype=torch.int32)
        spec_md = r._rows_spec_metadata(layout, cpu_input_ids)

        input_ids = r._maybe_swap_async_input_ids(cpu_input_ids)
        input_ids = r._fill_transition_input_and_spec_metadata_from_cache(input_ids, spec_md)

        async_kwargs = r._build_async_spec_kwargs(
            spec_md,
            num_total_tokens=graph_rows,
            include_row_draft_gather=True,
        )
        attn_md = {
            "layers.0.self_attn": {
                "block_table_tensor": bt,
                "block_size": block_size,
                "cp_world_size": cp_world_size,
                "cp_rank": torch.tensor([cp_rank], dtype=torch.int32),
                "swa_kv_pos_offset": torch.zeros(padded_reqs, dtype=torch.int32),
                "verify_row_valid_mask": r._rows_valid_mask_tensor(layout, r.device),
                "slot_mapping": torch.full((graph_rows,), -99, dtype=torch.int64),
            }
        }

        # Craft target_tokens_override so request i accepts exactly accept_counts[i] drafts
        # and emits a distinct bonus/correction token 5000 + step*100 + i.
        # Compute expected input_ids after gather/fill first to match drafts.
        if composition_changed:
            expected_drafts = spec_md.draft_token_ids
        else:
            src_flat = async_kwargs["async_draft_source"].reshape(-1)
            gathered = src_flat[async_kwargs["row_draft_src"]]
            expected_drafts = gathered[(spec_md.target_logits_indices + 1).clamp(max=graph_rows - 1)]

        target_override = torch.full((graph_rows,), 7777, dtype=torch.int32)
        cu_start = 0
        row_start = 0
        for i in range(n):
            d = drafts[i]
            acc = accept_counts[i]
            assert 0 <= acc <= d
            for j in range(d):
                if j < acc:
                    target_override[row_start + j] = expected_drafts[cu_start + j]
                else:
                    target_override[row_start + j] = 6000 + i * 10 + j  # mismatch -> correction
            target_override[row_start + d] = 8000 + i  # bonus token if all accepted
            cu_start += d
            row_start += d + 1

        (sampled, last_acc) = model.forward(
            input_ids=input_ids,
            positions=positions,
            attn_metadata=attn_md,
            spec_decode_metadata=spec_md,
            target_tokens_override=target_override,
            **async_kwargs,
        )

        # Verify exact corrected positions and DCP=8 slot_mapping on every single row!
        seen_pos = model.last_seen["positions"].tolist()
        seen_slots = model.last_seen["slot_mapping"].tolist()
        row_cursor = 0
        for i, rid in enumerate(cur_req_ids):
            d = drafts[i]
            tpos = true_pos[rid]
            for j in range(d + 1):
                assert seen_pos[row_cursor] == tpos + j, (
                    f"{rid} row {j}: got pos {seen_pos[row_cursor]}, expected {tpos + j}"
                )
                assert seen_slots[row_cursor] == _expected_dcp_slot(tpos + j, i, True)
                row_cursor += 1
        # Padding rows must ALWAYS map to NULL_BLOCK_ID (0).
        for p_row in range(row_cursor, graph_rows):
            assert seen_slots[p_row] == 0

        # Advance ground-truth positions by actual accepted + 1 bonus/correction token.
        next_draft_future = torch.zeros((padded_reqs, 1 + k), dtype=torch.int32)
        for i, rid in enumerate(cur_req_ids):
            emitted = accept_counts[i] + 1
            true_pos[rid] += emitted
            next_draft_future[i, 0] = last_acc[i]
            for j in range(1, 1 + k):
                next_draft_future[i, j] = 2000 + i * 100 + j

        # Populate async_execution_buffer as _generate_model_runner_output does.
        r._last_step_num_draft_tokens = list(spec_md.num_draft_tokens)
        r._draft_token_ids = next_draft_future
        r._prefill_draft_tokens_cpu = None
        r.async_execution_buffer["futures_sampled_token_ids"] = sampled
        r.async_execution_buffer["prev_num_draft_tokens_list"] = list(r._last_step_num_draft_tokens)
        r.async_execution_buffer["futures_draft_token_ids"] = next_draft_future
        r.async_execution_buffer["prev_req_ids_ordered"] = list(cur_req_ids)
        r._cache_async_spec_transition_drafts(cur_req_ids)
        return model.last_seen

    # Step 1: First b6 verify step after prefill burst (d_i < K=7, including d=0!).
    drafts_s1 = [2, 2, 1, 1, 0, 2]
    opt_pos_s1 = dict(true_pos)  # after prefill, scheduler has exact positions
    acc_s1 = [2, 0, 1, 0, 0, 1]  # mixed: full accept, full reject, partial accept, d=0
    seen1 = _run_verify_step(req_ids, drafts_s1, opt_pos_s1, composition_changed=True, accept_counts=acc_s1)
    # Check gsm0's anchor + 2 drafts came from prefill cache.
    assert seen1["input_ids"][:3].tolist() == [1000, 1001, 1002]

    # Step 2: Steady-state b6 verify step (async zero-sync! Scheduler is optimistic by 1+d_i).
    assert r._rows_use_async_draft_source is False  # was transition on Step 1
    opt_pos_s2 = {rid: opt_pos_s1[rid] + 1 + d for rid, d in zip(req_ids, drafts_s1)}
    drafts_s2 = [1, 2, 2, 0, 2, 1]  # different variable draft counts!
    acc_s2 = [0, 2, 1, 0, 1, 1]
    _run_verify_step(req_ids, drafts_s2, opt_pos_s2, composition_changed=False, accept_counts=acc_s2)
    assert r._rows_use_async_draft_source is True

    # Step 3: Batch shrink (gsm1 finishes; remaining 5 condense; scheduler still optimistic from Step 2!).
    cur_s3 = [rid for rid in req_ids if rid != "gsm1"]
    # Also compact bt row for surviving requests (same as condense).
    keep_idx = [0, 2, 3, 4, 5]
    bt_new = torch.zeros_like(bt)
    for new_i, old_i in enumerate(keep_idx):
        bt_new[new_i] = bt[old_i]
    bt.copy_(bt_new)
    del r.requests["gsm1"]
    # Scheduler applied Step 1's rejections when Step 1 finished, then optimistically added Step 2's 1+d.
    opt_pos_s3 = {
        rid: (true_pos[rid] - (acc_s2[req_ids.index(rid)] + 1)) + (1 + drafts_s2[req_ids.index(rid)])
        for rid in cur_s3
    }
    drafts_s3 = [2, 1, 2, 2, 1]
    acc_s3 = [2, 1, 0, 2, 0]
    _run_verify_step(cur_s3, drafts_s3, opt_pos_s3, composition_changed=True, accept_counts=acc_s3)


def test_decorator_zero_recompile_across_variable_num_drafts():
    """torch.compile with fail_on_recompile=True must NOT recompile when num_draft_tokens varies."""
    k = 7
    padded_reqs = 4
    graph_rows = 12
    model = _make_decorated_target_model(vocab_size=1000)

    def fn(input_ids, positions, attn_md, spec_md, prev_s, prev_d, req_idx, draft_src, row_src, use_src, tgt):
        return model.forward(
            input_ids=input_ids,
            positions=positions,
            attn_metadata=attn_md,
            spec_decode_metadata=spec_md,
            prev_sampled_token_ids=prev_s,
            prev_num_draft_tokens=prev_d,
            req_indices_per_token=req_idx,
            async_draft_source=draft_src,
            row_draft_src=row_src,
            use_async_draft_source=use_src,
            target_tokens_override=tgt,
        )

    compiled = torch.compile(fn, backend="eager")

    def _call(drafts: list[int]):
        lay = dspark_rows.build_layout(drafts, padded_reqs, graph_rows)
        inp = torch.arange(graph_rows, dtype=torch.int32)
        pos = torch.arange(10, 10 + graph_rows, dtype=torch.int32)
        total = int(lay.num_draft.sum())
        d_ids = torch.zeros(lay.target.shape[0], dtype=torch.int32)
        if total:
            d_ids[:total] = inp[torch.from_numpy(lay.target[:total]) + 1]
        spec_md = SpecDecodeMetadata(
            draft_token_ids=d_ids,
            num_draft_tokens=lay.num_draft.tolist(),
            cu_num_draft_tokens=torch.from_numpy(lay.cu_draft.astype(np.int64)),
            cu_num_sampled_tokens=torch.from_numpy(lay.cu_sampled.astype(np.int64)),
            target_logits_indices=torch.from_numpy(lay.target.astype(np.int64)),
            bonus_logits_indices=torch.from_numpy(lay.bonus.astype(np.int64)),
            logits_indices=torch.arange(graph_rows, dtype=torch.int64),
        )
        spec_md.max_spec_len = k
        attn_md = {
            "layers.0.self_attn": {
                "block_table_tensor": torch.ones((padded_reqs, 8), dtype=torch.int32),
                "block_size": 32,
                "cp_world_size": 8,
                "cp_rank": torch.tensor([0], dtype=torch.int32),
                "swa_kv_pos_offset": torch.zeros(padded_reqs, dtype=torch.int32),
                "verify_row_valid_mask": torch.tensor(
                    [i < lay.live_rows for i in range(graph_rows)], dtype=torch.bool
                ),
                "slot_mapping": torch.zeros(graph_rows, dtype=torch.int64),
            }
        }
        return compiled(
            inp,
            pos,
            attn_md,
            spec_md,
            torch.zeros((padded_reqs, k + 1), dtype=torch.int32),
            torch.tensor(lay.num_draft, dtype=torch.int32),
            torch.from_numpy(lay.row_req.astype(np.int64)),
            torch.arange(padded_reqs * (k + 1), dtype=torch.int32).view(padded_reqs, k + 1),
            torch.from_numpy(lay.draft_source_indices(k)),
            torch.tensor(True, dtype=torch.bool),
            torch.arange(graph_rows, dtype=torch.int32),
        )

    # First call compiles; second and third calls with DIFFERENT draft distributions must NOT recompile.
    _call([2, 2, 1, 1])
    with torch.compiler.set_stance("fail_on_recompile"):
        _call([3, 0, 2, 1])
        _call([1, 1, 0, 0])


def test_depth2_prefill_draft_drain_bounds_pending_hbm_across_burst():
    """24-request prefill burst must keep at most 1 deferred prefill draft future live at once."""
    r = _make_stub_runner(max_num_reqs=24, k=7, rows_cfg=(32, 64))
    r.requests = {f"req{i}": object() for i in range(24)}
    cpu_calls: list[int] = []

    class _TrackedDraftTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data, tag: int):
            t = torch.Tensor._make_subclass(cls, data)
            t._tag = tag
            return t

        def cpu(self):
            cpu_calls.append(self._tag)
            return torch.tensor(self.tolist(), dtype=self.dtype)

    for i in range(24):
        rid = f"req{i}"
        # Simulate execute_model prefill step i: flush prior pending prefill draft first.
        r._flush_pending_prefill_draft_to_cpu()
        # After flushing step i-1, zero pending futures remain before registering step i.
        assert getattr(r, "_pending_prefill_draft_reap", None) is None
        r._draft_token_ids = _TrackedDraftTensor(
            torch.tensor([[100 + i + j for j in range(8)]], dtype=torch.int32), tag=i
        )
        r._defer_prefill_draft_reap = True
        r._cache_async_spec_transition_drafts([rid])
        # Only step i is deferred; every earlier request 0..i-1 has already been reaped to CPU.
        assert cpu_calls == list(range(i))
        for prev_i in range(i):
            cached = r._async_spec_transition_full_draft_cache[f"req{prev_i}"]
            assert type(cached) is torch.Tensor
            assert cached.tolist() == [100 + prev_i + j for j in range(8)]

    # Transition decode step consumes all 24 cached rows and flushes the last deferred future (23).
    full_flat, drafts_flat = r._get_cached_transition_draft_pieces(
        [f"req{i}" for i in range(24)], [2] * 16 + [1] * 8
    )
    assert cpu_calls == list(range(24))
    assert getattr(r, "_pending_prefill_draft_reap", None) is None
    assert full_flat.numel() == 24 + 40
    assert drafts_flat.numel() == 40

