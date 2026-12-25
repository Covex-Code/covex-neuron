# SPDX-License-Identifier: Apache-2.0
"""The per-step time split (VLLM_NEURON_SPEC_STEP_TIMING): off by default, and a pure observer when on."""

import json
import types

import pytest

from vllm_neuron.vllm.spec_decode import step_timing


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
    # The clock and the sync are injected, so the timer reads fake time.
    real = step_timing.StepTimer
    monkeypatch.setattr(
        step_timing, "StepTimer", lambda path: real(path, clock=clock, sync=lambda: None)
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
    assert r["host_ms"] == pytest.approx(1 + 4)
    assert r["total_ms"] == pytest.approx(30 + 2 + 13 + 1 + 4)
    assert r["total_ms"] == pytest.approx(r["verify_ms"] + r["sample_ms"] + r["draft_ms"] + r["host_ms"])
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
    monkeypatch.setattr(step_timing, "StepTimer", lambda path: real(path, clock=clock, sync=lambda: None))
    timer = step_timing.install(runner, path=str(tmp_path / "sync"))
    assert runner.execute_model(None) == "output"
    assert len(open(timer.path).read().splitlines()) == 1


def test_verify_audit_fields_and_frozen7_record_replay(tmp_path, monkeypatch):
    """Verify per-step B/P/actual_k/valid_rows/committed_tokens/hashes and frozen7 K7->K3/K7 replay."""
    drafts_file = tmp_path / "frozen7_drafts.jsonl"

    class _AuditedRunner:
        def __init__(self, clock, k: int):
            self.clock = clock
            self.drafter = types.SimpleNamespace(num_speculative_tokens=k)
            self.input_batch = types.SimpleNamespace(num_reqs=2, padded_num_reqs=2)
            self.device = None
            self.propose_calls = 0

        def _execute_model_forward(self, x):
            self.clock.advance_ms(20)
            return x

        def _sample(self, x):
            self.clock.advance_ms(1)
            return x

        def _propose_draft_token_ids(self, scheduler_output, sampled_token_ids):
            self.propose_calls += 1
            self.clock.advance_ms(8)
            return [[100 + i for i in range(self.drafter.num_speculative_tokens)],
                    [200 + i for i in range(self.drafter.num_speculative_tokens)]]

        def execute_model(self, scheduler_output):
            self._sample(self._execute_model_forward(scheduler_output))
            sampled = [[11, 12], [21]]  # 3 committed tokens total
            self.last_drafts = self._propose_draft_token_ids(scheduler_output, sampled)
            return types.SimpleNamespace(sampled_token_ids=sampled)

        def sample_tokens(self, _):
            return None

    sched_k7 = types.SimpleNamespace(
        scheduled_spec_decode_tokens={"r0": list(range(7)), "r1": list(range(7))}
    )
    sched_k3 = types.SimpleNamespace(
        scheduled_spec_decode_tokens={"r0": list(range(3)), "r1": list(range(3))}
    )

    real = step_timing.StepTimer

    # 1. Record mode at K=7
    c_rec = _Clock()
    monkeypatch.setenv("VLLM_NEURON_EXP002_FROZEN_DRAFTS_FILE", str(drafts_file))
    monkeypatch.setenv("VLLM_NEURON_EXP002_FROZEN_DRAFTS_MODE", "record")
    monkeypatch.setattr(step_timing, "StepTimer", lambda path: real(path, clock=c_rec, sync=lambda: None))
    r_rec = _AuditedRunner(c_rec, k=7)
    t_rec = step_timing.install(r_rec, path=str(tmp_path / "rec"))
    r_rec.execute_model(sched_k7)
    assert r_rec.propose_calls == 1
    rec_row = json.loads(open(t_rec.path).read().splitlines()[0])
    assert rec_row["kind"] == "verify" and rec_row["B"] == 2 and rec_row["P"] == 2
    assert rec_row["actual_k"] == 7 and rec_row["min_k"] == 7
    assert rec_row["valid_rows"] == 16 and rec_row["graph_rows"] == 16
    assert rec_row["committed_tokens"] == 3 and rec_row["draft_mode"] == "frozen7_record"
    assert rec_row["frozen_draft_id"] and rec_row["anchor_hash"] and rec_row["draft_hash"]

    # 2. Replay mode at K=3 (skips live drafter, slices exact [:3], shares identical frozen_draft_id)
    c_k3 = _Clock()
    monkeypatch.setenv("VLLM_NEURON_EXP002_FROZEN_DRAFTS_MODE", "replay")
    monkeypatch.setattr(step_timing, "StepTimer", lambda path: real(path, clock=c_k3, sync=lambda: None))
    r_k3 = _AuditedRunner(c_k3, k=3)
    t_k3 = step_timing.install(r_k3, path=str(tmp_path / "rep_k3"))
    r_k3.execute_model(sched_k3)
    assert r_k3.propose_calls == 0  # live drafter skipped!
    assert r_k3.last_drafts == [[100, 101, 102], [200, 201, 202]]
    k3_row = json.loads(open(t_k3.path).read().splitlines()[0])
    assert k3_row["draft_mode"] == "frozen7_replay"
    assert k3_row["frozen_draft_id"] == rec_row["frozen_draft_id"]
    assert k3_row["anchor_hash"] == rec_row["anchor_hash"]
    assert k3_row["draft_ms"] == 0.0 and k3_row["verify_ms"] == pytest.approx(20.0)

    # 3. Replay mode at K=7 shares exact same frozen_draft_id and returns all 7 tokens
    c_k7 = _Clock()
    monkeypatch.setattr(step_timing, "StepTimer", lambda path: real(path, clock=c_k7, sync=lambda: None))
    r_k7 = _AuditedRunner(c_k7, k=7)
    t_k7 = step_timing.install(r_k7, path=str(tmp_path / "rep_k7"))
    r_k7.execute_model(sched_k7)
    assert r_k7.propose_calls == 0
    assert r_k7.last_drafts == [list(range(100, 107)), list(range(200, 207))]
    k7_row = json.loads(open(t_k7.path).read().splitlines()[0])
    assert k7_row["frozen_draft_id"] == rec_row["frozen_draft_id"]

    # 4. Anchor mismatch in replay raises RuntimeError (catches initial-KV divergence!)
    c_bad = _Clock()
    monkeypatch.setattr(step_timing, "StepTimer", lambda path: real(path, clock=c_bad, sync=lambda: None))
    r_bad = _AuditedRunner(c_bad, k=3)
    step_timing.install(r_bad, path=str(tmp_path / "rep_bad"))
    with pytest.raises(RuntimeError, match="anchor mismatch"):
        r_bad._propose_draft_token_ids(sched_k3, [[999], [888]])
