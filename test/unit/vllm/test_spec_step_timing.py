# SPDX-License-Identifier: Apache-2.0
"""The per-step time split (VLLM_NEURON_SPEC_STEP_TIMING): off by default, and a pure observer when on."""

import json
import types

import pytest
import torch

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
    monkeypatch.setattr(
        step_timing, "StepTimer", lambda path, **kw: real(path, clock=clock, sync=lambda: None, **kw)
    )
    timer = step_timing.install(runner, path=str(tmp_path / "sync"))
    assert runner.execute_model(None) == "output"
    assert len(open(timer.path).read().splitlines()) == 1


def test_r002_pre_verify_state_observed_layout_and_consumed_draft_attribution(tmp_path, monkeypatch):
    """Verify R002 guarantees:
    1. pre_verify_state_hash depends ONLY on pre-verify inputs (unequal K3/K7 outputs keep same hash!).
    2. observed_graph_rows/observed_padded_reqs/observed_live_rows come directly from forward rows_layout.
    3. consumed_draft_gen_ms attributes Step 0's proposal time to Step 1 (not Step 1's own draft_ms).
    """

    class _ObservedRunner:
        def __init__(self, clock, k: int, sampled_out: list[list[int]], draft_ms: float):
            self.clock = clock
            self.k = k
            self.sampled_out = sampled_out
            self.draft_ms = draft_ms
            self.drafter = types.SimpleNamespace(num_speculative_tokens=k)
            self.input_batch = types.SimpleNamespace(num_reqs=2, padded_num_reqs=2, req_ids=["r0", "r1"])
            self.device = None

        def _execute_model_forward(self, input_ids, positions, intermediate_tensors, attn_metadata, spec_decode_metadata):
            self.clock.advance_ms(20)
            return input_ids

        def _sample(self, x):
            self.clock.advance_ms(1.5)
            return x

        def _propose_draft_token_ids(self, scheduler_output, sampled_token_ids):
            self.clock.advance_ms(self.draft_ms)
            return [[100 + i for i in range(self.k)], [200 + i for i in range(self.k)]]

        def execute_model(self, scheduler_output):
            spec_toks = getattr(scheduler_output, "scheduled_spec_decode_tokens", None) or {}
            if spec_toks:
                g_rows = 2 * (self.k + 1)
                # Anchor tokens at positions 0 and (k+1) are IDENTICAL regardless of K!
                ids = torch.tensor([42] + list(spec_toks["r0"]) + [77] + list(spec_toks["r1"]), dtype=torch.int64)
                pos = torch.tensor([10 + i for i in range(self.k + 1)] + [20 + i for i in range(self.k + 1)], dtype=torch.int64)
                rl = types.SimpleNamespace(
                    graph_rows=g_rows,
                    padded_reqs=2,
                    live=torch.ones(g_rows, dtype=torch.bool),
                    cu_sampled=torch.tensor([self.k + 1, 2 * (self.k + 1)]),
                    num_draft=torch.tensor([self.k, self.k]),
                )
                spec_md = types.SimpleNamespace(rows_layout=rl)
            else:
                ids = torch.tensor([[42, 43], [77, 78]], dtype=torch.int64)
                pos = torch.tensor([[10, 11], [20, 21]], dtype=torch.int64)
                spec_md = None
            attn_md = {"l0": {"block_table_tensor": torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)}}
            self._sample(self._execute_model_forward(ids, pos, None, attn_md, spec_md))
            self.last_drafts = self._propose_draft_token_ids(scheduler_output, self.sampled_out)
            return types.SimpleNamespace(sampled_token_ids=self.sampled_out)

        def sample_tokens(self, _):
            return None

    monkeypatch.setenv("EXP002_R2_RUN_ID", "run1")
    monkeypatch.setenv("EXP002_R2_MODE", "ondemand")
    monkeypatch.setenv("EXP002_R2_BATCH_ID", "b0")
    monkeypatch.setenv("EXP002_R2_PAIR_ID", "p0")
    monkeypatch.setenv("EXP002_R2_REPEAT_ID", "0")
    monkeypatch.setenv("EXP002_R2_EVENT_ID", "s1")
    monkeypatch.setenv("EXP002_R2_INPUT_ID", "in0")
    monkeypatch.setenv("EXP002_R2_KV_ID", "kv0")
    monkeypatch.setenv("EXP002_R2_RNG_ID", "rng0")

    real = step_timing.StepTimer

    # Run K=3 (commits 3 tokens) and K=7 (commits 7 tokens) from IDENTICAL pre-verify state!
    rows_by_k = {}
    for k, sampled_out, d_ms in [(3, [[11, 12], [21]], 6.0), (7, [[11, 12, 13, 14], [21, 22, 23]], 11.0)]:
        clk = _Clock()
        monkeypatch.setattr(step_timing, "StepTimer", lambda path, **kw: real(path, clock=clk, sync=lambda: None, **kw))
        r = _ObservedRunner(clk, k=k, sampled_out=sampled_out, draft_ms=d_ms)
        t = step_timing.install(r, path=str(tmp_path / f"obs_k{k}"))
        # Step 0: prefill produces drafts in d_ms
        r.execute_model(types.SimpleNamespace(scheduled_spec_decode_tokens={}))
        # Step 1: verify consumes Step 0's drafts and produces NEXT step's drafts
        r.draft_ms = 99.0  # distinct next-step draft time — MUST NOT leak into consumed_draft_gen_ms!
        r.execute_model(
            types.SimpleNamespace(
                scheduled_spec_decode_tokens={"r0": r.last_drafts[0], "r1": r.last_drafts[1]}
            )
        )
        rows_by_k[k] = [json.loads(line) for line in open(t.path)]

    r3, r7 = rows_by_k[3][1], rows_by_k[7][1]
    assert r3["pre_verify_state_hash"] == r7["pre_verify_state_hash"]
    assert r3["output_hash_diag"] != r7["output_hash_diag"]
    assert r3["committed_tokens"] == 3 and r7["committed_tokens"] == 7
    assert r3["observed_graph_rows"] == 8 and r3["observed_padded_reqs"] == 2 and r3["observed_live_rows"] == 8
    assert r7["observed_graph_rows"] == 16 and r7["observed_padded_reqs"] == 2 and r7["observed_live_rows"] == 16
    assert r3["layout_conflict"] is False and r7["layout_conflict"] is False
    # Consumed draft cost is Step 0's proposal time (6.0 / 11.0), NOT Step 1's 99.0!
    assert r3["consumed_draft_gen_ms"] == pytest.approx(6.0)
    assert r7["consumed_draft_gen_ms"] == pytest.approx(11.0)
    assert r3["draft_ms"] == pytest.approx(99.0)


def test_r002_frozen7_bank_record_replay_cpu_int32_and_disarm(tmp_path, monkeypatch):
    """Verify immutable key-addressed frozen7 bank:
    - record validates width==7 and writes JSON bank
    - replay slices [:3] / [:7], returns CPU int32 tensor when runner.device is set, shares parent_id & prefix3
    - disarms cleanly after max_events=1 so verify step's post-sample proposal does NOT crash
    - rejects mismatched pre-verify key and non-7 source rows
    """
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
                pos = torch.tensor(
                    [10 + i for i in range(self.k + 1)] + [20 + i for i in range(self.k + 1)],
                    dtype=torch.int64,
                )
                rl = types.SimpleNamespace(
                    graph_rows=len(ids), padded_reqs=2, live=torch.ones(len(ids), dtype=torch.bool),
                    cu_sampled=torch.tensor([self.k + 1, 2 * (self.k + 1)]), num_draft=torch.tensor([self.k, self.k]),
                )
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

    # 1. Record at K=7 during Step 0 (prefill); Step 1 verify disarms cleanly without overwriting bank
    monkeypatch.setenv("VLLM_NEURON_EXP002_FROZEN_DRAFTS_MODE", "record")
    c_rec = _Clock()
    monkeypatch.setattr(step_timing, "StepTimer", lambda path, **kw: real(path, clock=c_rec, sync=lambda: None, **kw))
    r_rec = _BankRunner(c_rec, k=7)
    step_timing.install(r_rec, path=str(tmp_path / "rec"))
    r_rec.execute_model(types.SimpleNamespace(scheduled_spec_decode_tokens={}))
    assert bank_file.is_file()
    bank_before = bank_file.read_text(encoding="utf-8")
    # Verify step runs while bank is disarmed (must NOT overwrite or crash)
    r_rec.execute_model(types.SimpleNamespace(scheduled_spec_decode_tokens={"r0": r_rec.last_drafts[0], "r1": r_rec.last_drafts[1]}))
    assert bank_file.read_text(encoding="utf-8") == bank_before

    # 2. Replay at K=3 (with runner.device set -> MUST return CPU torch.int32 tensor!) and K=7
    monkeypatch.setenv("VLLM_NEURON_EXP002_FROZEN_DRAFTS_MODE", "replay")
    verify_rows = {}
    for k in (3, 7):
        clk = _Clock()
        monkeypatch.setattr(step_timing, "StepTimer", lambda path, **kw: real(path, clock=clk, sync=lambda: None, **kw))
        r_rep = _BankRunner(clk, k=k, with_device=True)
        t_rep = step_timing.install(r_rep, path=str(tmp_path / f"rep_k{k}"))
        # Step 0 prefill replays frozen drafts (skips live proposer!)
        r_rep.execute_model(types.SimpleNamespace(scheduled_spec_decode_tokens={}))
        assert r_rep.propose_calls == 0
        assert isinstance(r_rep.last_drafts, torch.Tensor)
        assert r_rep.last_drafts.dtype == torch.int32 and r_rep.last_drafts.device.type == "cpu"
        assert r_rep.last_drafts.tolist() == [[100 + i for i in range(k)], [200 + i for i in range(k)]]
        # Step 1 verify consumes those exact drafts and disarms cleanly on post-sample proposal
        drafts_list = r_rep.last_drafts.tolist()
        r_rep.execute_model(types.SimpleNamespace(scheduled_spec_decode_tokens={"r0": drafts_list[0], "r1": drafts_list[1]}))
        verify_rows[k] = [json.loads(line) for line in open(t_rep.path)][1]

    v3, v7 = verify_rows[3], verify_rows[7]
    assert v3["pre_verify_state_hash"] == v7["pre_verify_state_hash"]
    assert v3["consumed_draft_parent_id"] == v7["consumed_draft_parent_id"] != ""
    assert v3["consumed_draft_prefix3_hash"] == v7["consumed_draft_prefix3_hash"] != ""
    assert v3["committed_tokens"] == 3 and v7["committed_tokens"] == 5

    # 3. Divergent pre-verify anchor raises RuntimeError on replay lookup!
    clk_bad = _Clock()
    monkeypatch.setattr(step_timing, "StepTimer", lambda path, **kw: real(path, clock=clk_bad, sync=lambda: None, **kw))
    r_bad = _BankRunner(clk_bad, k=3, anchor0=999)
    step_timing.install(r_bad, path=str(tmp_path / "rep_bad"))
    with pytest.raises(RuntimeError, match="key not found"):
        r_bad.execute_model(types.SimpleNamespace(scheduled_spec_decode_tokens={}))

    # 4. Recording non-7 drafts is rejected loudly!
    bad_bank = step_timing._Frozen7DraftBank(str(tmp_path / "bad.json"), mode="record", rank=0)
    with pytest.raises(RuntimeError, match="length 7"):
        bad_bank.record("b0", "h0", "r0", [[1, 2, 3], [4, 5, 6]], ["r0", "r1"])


def test_r002_strict_lite_completion_fence_raises_on_error():
    """Verify strict_fence=True raises loudly when dependent device tensor fence fails."""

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
    # Non-strict mode returns explicit "fence_failed" marker (never silently claims ok!)
    assert step_timing._lite_completion_fence(_BrokenDeviceTensor(), strict=False) == "fence_failed"
