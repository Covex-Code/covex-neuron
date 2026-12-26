# SPDX-License-Identifier: Apache-2.0
"""The per-step time split (VLLM_NEURON_SPEC_STEP_TIMING): off by default, and a pure observer when on."""

import json
import types

import pytest
import torch

from vllm_neuron.vllm.spec_decode import dspark_rows, step_timing


class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def advance_ms(self, ms):
        self.t += ms / 1e3


class _Runner:
    """The step methods of the real runner, each spending a fixed fake time."""

    def __init__(self, clock):
        self.clock = clock
        self.calls = []

    def _execute_model_forward(self, x):
        self.clock.advance_ms(30)
        self.calls.append("forward")
        return x + 1

    def _sample(self, x):
        self.clock.advance_ms(2)
        return x * 2

    def _propose_draft_token_ids(self, x):
        self.clock.advance_ms(10)
        with step_timing.span("ring_clear"):
            self.clock.advance_ms(3)
        return x

    def execute_model(self, scheduler_output):
        self.clock.advance_ms(1)  # host work before the forward
        self.out = self._sample(self._execute_model_forward(1))
        return None

    def sample_tokens(self, grammar_output):
        self._propose_draft_token_ids(self.out)
        self.clock.advance_ms(4)  # host work after
        return "output"


@pytest.fixture(autouse=True)
def _reset_active():
    yield
    step_timing._ACTIVE = None


def _install(tmp_path, clock, monkeypatch):
    runner = _Runner(clock)
    real = step_timing.StepTimer
    monkeypatch.setattr(
        step_timing, "StepTimer", lambda path, **kw: real(path, clock=clock, sync=lambda: None, **kw)
    )
    timer = step_timing.install(runner, path=str(tmp_path / "steps"))
    return runner, timer


def test_timing_is_off_unless_a_path_is_given(monkeypatch):
    monkeypatch.delenv("VLLM_NEURON_SPEC_STEP_TIMING", raising=False)
    runner = _Runner(_Clock())
    before = {k: getattr(runner, k) for k in ("execute_model", "sample_tokens", "_sample")}
    assert step_timing.install(runner) is None
    assert all(getattr(runner, k) == v for k, v in before.items())
    assert step_timing._ACTIVE is None
    with step_timing.span("ring_clear"):  # a no-op without a timer
        pass


def test_the_parts_add_up_to_the_step_and_the_gap_is_between_steps(tmp_path, monkeypatch):
    clock = _Clock()
    runner, timer = _install(tmp_path, clock, monkeypatch)
    for _ in range(2):
        clock.advance_ms(7)  # the scheduler, between steps
        runner.execute_model(types.SimpleNamespace(scheduled_spec_decode_tokens={"r": [1, 2]}))
        assert runner.sample_tokens(None) == "output"
    rows = [json.loads(line) for line in open(timer.path)]
    assert len(rows) == 2
    r = rows[1]
    assert r["kind"] == "verify"
    assert r["verify_ms"] == pytest.approx(30)
    assert r["sample_ms"] == pytest.approx(2)
    assert r["draft_ms"] == pytest.approx(13)
    assert r["ring_clear_ms"] == pytest.approx(3)
    assert r["diag_ms"] == pytest.approx(0)
    assert r["host_ms"] == pytest.approx(1 + 4)
    assert r["total_ms"] == pytest.approx(30 + 2 + 13 + 1 + 4)
    assert r["total_ms"] == pytest.approx(r["verify_ms"] + r["sample_ms"] + r["draft_ms"] + r["host_ms"] + r["diag_ms"])
    assert r["gap_ms"] == pytest.approx(7)
    assert rows[0]["gap_ms"] == 0.0  # no previous step


def test_a_step_without_drafts_is_not_a_verify_step(tmp_path, monkeypatch):
    clock = _Clock()
    runner, timer = _install(tmp_path, clock, monkeypatch)
    runner.execute_model(types.SimpleNamespace(scheduled_spec_decode_tokens={}))
    runner.sample_tokens(None)
    assert json.loads(open(timer.path).read())["kind"] == "other"


def test_the_wrapped_runner_returns_what_the_plain_one_returns(tmp_path, monkeypatch):
    plain = _Runner(_Clock())
    plain.execute_model(None)
    want = (plain.out, plain.sample_tokens(None), plain.calls)
    clock = _Clock()
    runner, _ = _install(tmp_path, clock, monkeypatch)
    runner.execute_model(None)
    assert (runner.out, runner.sample_tokens(None), runner.calls) == want


def test_a_synchronous_runner_that_finishes_inside_execute_model_writes_one_line(tmp_path, monkeypatch):
    class _SyncRunner(_Runner):
        def execute_model(self, scheduler_output):
            self.out = self._sample(self._execute_model_forward(1))
            return self.sample_tokens(None)

    clock = _Clock()
    runner = _SyncRunner(clock)
    real = step_timing.StepTimer
    monkeypatch.setattr(
        step_timing, "StepTimer", lambda path, **kw: real(path, clock=clock, sync=lambda: None, **kw)
    )
    timer = step_timing.install(runner, path=str(tmp_path / "sync"))
    assert runner.execute_model(None) == "output"
    assert len(open(timer.path).read().splitlines()) == 1


def test_r005_real_dspark_rowlayout_pre_verify_state_and_fifo_proposal_id(tmp_path, monkeypatch):
    """Verify R005 guarantees with REAL dspark_rows.build_layout([k]*32, 32, 32*(k+1)):
    1. observed_live_rows reads integer RowLayout.live_rows (128 for K=3, 256 for K=7).
    2. pre_verify_state_hash matches across K=3 vs K=7 even with unequal committed tokens.
    3. Changing the last flat anchor without layout STILL changes pre_verify_state_hash.
    4. Repeated identical draft content hashes get distinct FIFO proposal_ids & gen_ms.
    5. Observed zero commitments keep output_observed=True and committed_tokens=0.
    """
    req_ids = [f"r{i:02d}" for i in range(32)]

    class _ObservedRunner:
        def __init__(self, clock, k: int, sampled_out: list[list[int]], draft_ms: float):
            self.clock = clock
            self.k = k
            self.sampled_out = sampled_out
            self.draft_ms = draft_ms
            self.drafter = types.SimpleNamespace(num_speculative_tokens=k)
            self.input_batch = types.SimpleNamespace(num_reqs=32, padded_num_reqs=32, req_ids=req_ids)
            self.device = None

        def _execute_model_forward(self, input_ids, positions, intermediate_tensors, attn_metadata, spec_decode_metadata):
            self.clock.advance_ms(20)
            return input_ids

        def _sample(self, x):
            self.clock.advance_ms(1.5)
            return x

        def _propose_draft_token_ids(self, scheduler_output, sampled_token_ids):
            self.clock.advance_ms(self.draft_ms)
            return [[100 + i for i in range(self.k)] for _ in range(32)]

        def execute_model(self, scheduler_output):
            spec_toks = getattr(scheduler_output, "scheduled_spec_decode_tokens", None) or {}
            if spec_toks:
                g_rows = 32 * (self.k + 1)
                rl = dspark_rows.build_layout([self.k] * 32, 32, g_rows)
                ids_list = []
                pos_list = []
                for idx, r in enumerate(req_ids):
                    ids_list.extend([500 + idx] + list(spec_toks[r]))
                    pos_list.extend([10 + idx + j for j in range(self.k + 1)])
                ids = torch.tensor(ids_list, dtype=torch.int64)
                pos = torch.tensor(pos_list, dtype=torch.int64)
                spec_md = types.SimpleNamespace(rows_layout=rl)
            else:
                ids = torch.tensor([[500 + i, 900 + i] for i in range(32)], dtype=torch.int64)
                pos = torch.tensor([[10 + i, 11 + i] for i in range(32)], dtype=torch.int64)
                spec_md = None
            attn_md = {"l0": {"block_table_tensor": torch.arange(64, dtype=torch.int32).view(32, 2)}}
            self._sample(self._execute_model_forward(ids, pos, None, attn_md, spec_md))
            self.last_drafts = self._propose_draft_token_ids(scheduler_output, self.sampled_out)
            return types.SimpleNamespace(sampled_token_ids=self.sampled_out)

        def sample_tokens(self, _):
            return None

    # Use dynamic binding file (as a real benchmark driver does across events!)
    binding_file = tmp_path / "event_binding.json"
    binding_file.write_text(
        json.dumps({
            "run_id": "run1", "mode_tag": "ondemand", "batch_id": "b0", "pair_id": "p0",
            "repeat_id": "0", "event_id": "s1", "input_id": "in0", "kv_id": "kv0", "rng_id": "rng0",
        }),
        encoding="utf-8",
    )
    monkeypatch.setenv("EXP002_R2_EVENT_BINDING_FILE", str(binding_file))

    real = step_timing.StepTimer
    rows_by_k = {}
    for k, sampled_out, d_ms in [(3, [[11, 12] for _ in range(32)], 6.0), (7, [[11, 12, 13] for _ in range(32)], 11.0)]:
        clk = _Clock()
        monkeypatch.setattr(step_timing, "StepTimer", lambda path, **kw: real(path, clock=clk, sync=lambda: None, **kw))
        r = _ObservedRunner(clk, k=k, sampled_out=sampled_out, draft_ms=d_ms)
        t = step_timing.install(r, path=str(tmp_path / f"obs_k{k}"))
        r.execute_model(types.SimpleNamespace(scheduled_spec_decode_tokens={}))
        r.draft_ms = 99.0  # identical content hash produced on Step 1 — must NOT overwrite Step 0's FIFO entry!
        r.execute_model(
            types.SimpleNamespace(
                scheduled_spec_decode_tokens={rid: r.last_drafts[i] for i, rid in enumerate(req_ids)}
            )
        )
        # Update binding file dynamically for a second event with observed 0 commitments!
        binding_file.write_text(
            json.dumps({
                "run_id": "run1", "mode_tag": "ondemand", "batch_id": "b1", "pair_id": "p1",
                "repeat_id": "0", "event_id": "s2", "input_id": "in1", "kv_id": "kv1", "rng_id": "rng1",
            }),
            encoding="utf-8",
        )
        r.sampled_out = [[] for _ in range(32)]  # observed zero committed tokens!
        r.execute_model(
            types.SimpleNamespace(
                scheduled_spec_decode_tokens={rid: r.last_drafts[i] for i, rid in enumerate(req_ids)}
            )
        )
        rows_by_k[k] = [json.loads(line) for line in open(t.path)]
        # Restore binding for next loop iteration
        binding_file.write_text(
            json.dumps({
                "run_id": "run1", "mode_tag": "ondemand", "batch_id": "b0", "pair_id": "p0",
                "repeat_id": "0", "event_id": "s1", "input_id": "in0", "kv_id": "kv0", "rng_id": "rng0",
            }),
            encoding="utf-8",
        )

    r3, r7 = rows_by_k[3][1], rows_by_k[7][1]
    assert r3["observed_has_layout"] is True and r7["observed_has_layout"] is True
    assert r3["observed_live_rows"] == 128 and r7["observed_live_rows"] == 256
    assert r3["observed_num_draft"] == [3] * 32 and r7["observed_num_draft"] == [7] * 32
    assert r3["pre_verify_state_hash"] == r7["pre_verify_state_hash"]
    assert r3["output_hash_diag"] != r7["output_hash_diag"]
    assert r3["committed_tokens"] == 64 and r7["committed_tokens"] == 96
    assert r3["consumed_draft_gen_ms"] == pytest.approx(6.0)
    assert r7["consumed_draft_gen_ms"] == pytest.approx(11.0)
    # Second event dynamically picked up event_id="s2", FIFO proposal_id from Step 1 (99.0ms), and observed 0!
    r3_s2 = rows_by_k[3][2]
    assert r3_s2["event_id"] == "s2" and r3_s2["batch_id"] == "b1"
    assert r3_s2["consumed_proposal_id"] == r3["produced_proposal_id"] != ""
    assert r3_s2["consumed_proposal_id"] != r3["consumed_proposal_id"]
    assert r3_s2["consumed_draft_gen_ms"] == pytest.approx(99.0)
    assert r3_s2["output_observed"] is True and r3_s2["committed_tokens"] == 0

    # Changing the LAST flat anchor without layout MUST change pre_verify_state_hash!
    def _flat_state(changed: bool, with_layout: bool) -> str:
        st = real(str(tmp_path / "flat.jsonl"), sync=lambda: None)
        st.begin_step()
        spec = {str(i): [1, 2, 3] for i in range(32)}
        st.note_scheduler_input(types.SimpleNamespace(scheduled_spec_decode_tokens=spec), types.SimpleNamespace())
        ids = torch.tensor([0, 1, 2, 3] * 32)
        ids[124] = int(changed)
        md = types.SimpleNamespace(rows_layout=dspark_rows.build_layout([3] * 32, 32, 128) if with_layout else None)
        st.note_forward_inputs(ids, torch.arange(128) % 4, {}, md)
        if not with_layout:
            assert st._meta["observed_has_layout"] is False
            assert st._meta["observed_live_rows"] is None
        return st._meta["pre_verify_state_hash"]

    assert _flat_state(False, True) != _flat_state(True, True)
    assert _flat_state(False, False) != _flat_state(True, False)


def test_r005_frozen7_bank_real_layout_cpu_int32_and_disarm(tmp_path, monkeypatch):
    """Verify immutable key-addressed frozen7 bank with REAL dspark_rows.build_layout."""
    bank_file = tmp_path / "frozen7_bank.json"

    class _BankRunner:
        def __init__(self, clock, k: int, anchor0: int = 42, with_device: bool = False):
            self.clock = clock
            self.k = k
            self.anchor0 = anchor0
            self.drafter = types.SimpleNamespace(num_speculative_tokens=k)
            self.input_batch = types.SimpleNamespace(num_reqs=2, padded_num_reqs=2, req_ids=["r0", "r1"])
            self.device = torch.device("cpu") if with_device else None
            self.propose_calls = 0

        def _execute_model_forward(self, input_ids, positions, intermediate_tensors, attn_metadata, spec_decode_metadata):
            self.clock.advance_ms(15)
            return input_ids

        def _sample(self, x):
            self.clock.advance_ms(1)
            return x

        def _propose_draft_token_ids(self, scheduler_output, sampled_token_ids):
            self.propose_calls += 1
            self.clock.advance_ms(7)
            return [[100 + i for i in range(self.k)], [200 + i for i in range(self.k)]]

        def execute_model(self, scheduler_output):
            spec_toks = getattr(scheduler_output, "scheduled_spec_decode_tokens", None) or {}
            if spec_toks:
                ids = torch.tensor([self.anchor0] + list(spec_toks["r0"]) + [77] + list(spec_toks["r1"]), dtype=torch.int64)
                pos = torch.tensor([10 + i for i in range(self.k + 1)] + [20 + i for i in range(self.k + 1)], dtype=torch.int64)
                rl = dspark_rows.build_layout([self.k, self.k], 2, len(ids))
                spec_md = types.SimpleNamespace(rows_layout=rl)
            else:
                ids = torch.tensor([[self.anchor0, 43], [77, 78]], dtype=torch.int64)
                pos = torch.tensor([[0, 1], [0, 1]], dtype=torch.int64)
                spec_md = None
            self._sample(self._execute_model_forward(ids, pos, None, {}, spec_md))
            self.last_drafts = self._propose_draft_token_ids(scheduler_output, [[11], [21]])
            return types.SimpleNamespace(sampled_token_ids=[[11, 12], [21]] if self.k == 3 else [[11, 12, 13], [21, 22]])

        def sample_tokens(self, _):
            return None

    monkeypatch.setenv("EXP002_R2_BATCH_ID", "b0")
    monkeypatch.setenv("EXP002_R2_KV_ID", "kv0")
    monkeypatch.setenv("EXP002_R2_INPUT_ID", "in0")
    monkeypatch.setenv("VLLM_NEURON_EXP002_FROZEN_DRAFTS_FILE", str(bank_file))
    monkeypatch.setenv("VLLM_NEURON_EXP002_MAX_EVENTS", "1")
    real = step_timing.StepTimer

    monkeypatch.setenv("VLLM_NEURON_EXP002_FROZEN_DRAFTS_MODE", "record")
    c_rec = _Clock()
    monkeypatch.setattr(step_timing, "StepTimer", lambda path, **kw: real(path, clock=c_rec, sync=lambda: None, **kw))
    r_rec = _BankRunner(c_rec, k=7)
    step_timing.install(r_rec, path=str(tmp_path / "rec"))
    r_rec.execute_model(types.SimpleNamespace(scheduled_spec_decode_tokens={}))
    assert bank_file.is_file()
    bank_before = bank_file.read_text(encoding="utf-8")
    r_rec.execute_model(types.SimpleNamespace(scheduled_spec_decode_tokens={"r0": r_rec.last_drafts[0], "r1": r_rec.last_drafts[1]}))
    assert bank_file.read_text(encoding="utf-8") == bank_before

    monkeypatch.setenv("VLLM_NEURON_EXP002_FROZEN_DRAFTS_MODE", "replay")
    verify_rows = {}
    for k in (3, 7):
        clk = _Clock()
        monkeypatch.setattr(step_timing, "StepTimer", lambda path, **kw: real(path, clock=clk, sync=lambda: None, **kw))
        r_rep = _BankRunner(clk, k=k, with_device=True)
        t_rep = step_timing.install(r_rep, path=str(tmp_path / f"rep_k{k}"))
        r_rep.execute_model(types.SimpleNamespace(scheduled_spec_decode_tokens={}))
        assert r_rep.propose_calls == 0
        assert isinstance(r_rep.last_drafts, torch.Tensor)
        assert r_rep.last_drafts.dtype == torch.int32 and r_rep.last_drafts.device.type == "cpu"
        drafts_list = r_rep.last_drafts.tolist()
        r_rep.execute_model(types.SimpleNamespace(scheduled_spec_decode_tokens={"r0": drafts_list[0], "r1": drafts_list[1]}))
        verify_rows[k] = [json.loads(line) for line in open(t_rep.path)][1]

    v3, v7 = verify_rows[3], verify_rows[7]
    assert v3["observed_live_rows"] == 8 and v7["observed_live_rows"] == 16
    assert v3["pre_verify_state_hash"] == v7["pre_verify_state_hash"]
    assert v3["consumed_draft_parent_id"] == v7["consumed_draft_parent_id"] != ""
    assert v3["consumed_draft_prefix3_hash"] == v7["consumed_draft_prefix3_hash"] != ""

    clk_bad = _Clock()
    monkeypatch.setattr(step_timing, "StepTimer", lambda path, **kw: real(path, clock=clk_bad, sync=lambda: None, **kw))
    r_bad = _BankRunner(clk_bad, k=3, anchor0=999)
    step_timing.install(r_bad, path=str(tmp_path / "rep_bad"))
    with pytest.raises(RuntimeError, match="key not found"):
        r_bad.execute_model(types.SimpleNamespace(scheduled_spec_decode_tokens={}))


def test_r005_diag_ms_excluded_from_host_ms_and_strict_fence(tmp_path, monkeypatch):
    """Verify diag_ms is excluded from host_ms, DIAG_OFF skips hashing, and strict_fence raises."""
    clk = _Clock()
    st = step_timing.StepTimer(str(tmp_path / "diag.jsonl"), clock=clk, sync=lambda: None)
    st.begin_step()
    with st._diag_span():
        clk.advance_ms(23.0)  # simulated instrumentation/bank overhead!
    clk.advance_ms(4.0)  # genuine runner host work
    with st.span("verify"):
        clk.advance_ms(30.0)
    row = st.end_step()
    assert row["diag_ms"] == pytest.approx(23.0)
    assert row["host_ms"] == pytest.approx(4.0)
    assert row["total_ms"] == pytest.approx(57.0)

    # DIAG_OFF=1 skips diagnostic hashing
    st_off = step_timing.StepTimer(str(tmp_path / "diag_off.jsonl"), clock=clk, sync=lambda: None, diag_off=True)
    st_off.begin_step()
    st_off.note_scheduler_input(types.SimpleNamespace(scheduled_spec_decode_tokens={"r0": [1, 2, 3]}), types.SimpleNamespace())
    st_off.note_forward_inputs(torch.arange(4), torch.arange(4), {}, None)
    assert st_off._meta["pre_verify_state_hash"] == "" and st_off._meta["diag_off"] is True

    class _BrokenDeviceTensor:
        device = types.SimpleNamespace(type="neuron")

        def numel(self):
            return 4

        def detach(self):
            return self

        def reshape(self, *args):
            return self

        def __getitem__(self, item):
            return self

        def cpu(self):
            raise OSError("simulated NeuronTensorImpl::Await failure")

    with pytest.raises(RuntimeError, match="Lite tensor completion fence failed"):
        step_timing._lite_completion_fence(_BrokenDeviceTensor(), strict=True)
    assert step_timing._lite_completion_fence(_BrokenDeviceTensor(), strict=False) == "fence_failed"
