# SPDX-License-Identifier: Apache-2.0
"""Per-step time split of the Neuron model runner (diagnosis; off by default).

``VLLM_NEURON_SPEC_STEP_TIMING=<path prefix>`` makes every worker append one JSON line per
model step to ``<prefix>.<pid>.jsonl``. Unset or empty (the default), nothing is wrapped and
the runner runs as before. The hook only reads clocks (and, on a Neuron device, waits for the
device queue at the end of each timed span): it changes no tensor, no scheduling decision
and no output.

Fields of a line (all times in milliseconds):

    kind        ``"verify"`` when the step carried draft tokens, ``"other"`` otherwise
                (prompt chunks, plain decode)
    gap_ms      from the end of the previous step to the start of this one: the scheduler,
                the engine core's bookkeeping and the process hand-offs
    verify_ms   the target model call (``_execute_model_forward``). With on-device sampling
                the rejection sampler runs inside this call and is part of it
    sample_ms   ``_sample``: the host side of sampling (the CPU rejection path, logprobs)
    draft_ms    ``_propose_draft_token_ids``: the drafter (context K/V into the ring, the
                block forward, the Markov steps); includes ring_clear_ms
    ring_clear_ms  clearing a reused ring slot (``DSparkQwen3Model.free_slot``, eager)
    host_ms     the rest of the step: ``total_ms`` less verify, sample and draft (input
                preparation, output assembly)
    total_ms    ``execute_model`` start to ``sample_tokens`` end

A span ends with a device synchronization when the device has one, so that time is charged
to the part that spent it. Without synchronization the host clock would only see when work
was queued. Reading the file on a device run (R1 of the DSpark plan): take the lines of one
rank, drop the first steps of each shape (graph load), and compare the means of
``verify_ms``, ``draft_ms``, ``host_ms`` and ``gap_ms`` with ``total_ms + gap_ms``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from contextlib import contextmanager
from typing import Any, Callable

logger = logging.getLogger(__name__)

# The timer whose step is open in this process, for spans taken outside the runner
# (the drafter's ring clear). None when timing is off.
_ACTIVE: "StepTimer | None" = None


def _hash_canonical(obj: Any) -> str:
    payload = json.dumps(obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _extract_token_lists(obj: Any) -> list[list[int]]:
    """Normalize sampled/draft token containers (torch.Tensor or nested lists) to list[list[int]]."""
    if obj is None:
        return []
    if hasattr(obj, "detach"):
        arr = obj.detach().cpu().tolist()
    elif isinstance(obj, list):
        arr = obj
    else:
        return []
    if not arr:
        return []
    if isinstance(arr[0], int):
        return [[int(x)] for x in arr]
    return [[int(x) for x in row] for row in arr]


@contextmanager
def span(name: str):
    """Add the time of the block to ``name`` in the open step; a no-op when timing is off."""
    timer = _ACTIVE
    if timer is None:
        yield
        return
    with timer.span(name):
        yield


def _device_synchronize() -> None:
    try:
        import torch

        if hasattr(torch, "neuron") and hasattr(torch.neuron, "synchronize"):
            torch.neuron.synchronize()
    except Exception:  # a missing or refusing runtime must not stop a step
        pass


class _Frozen7DraftController:
    """Opt-in frozen7 draft recorder/replayer for paired K=3 vs K=7 mechanism experiments.

    Activated ONLY when ``VLLM_NEURON_EXP002_FROZEN_DRAFTS_FILE`` is non-empty and
    ``VLLM_NEURON_EXP002_FROZEN_DRAFTS_MODE`` is ``record`` or ``replay``.
    In ``record`` mode (run once at K=7), captures exact per-request 7-token drafts and
    anchor hashes to JSONL. In ``replay`` mode (run at K=3 or K=7), verifies anchor-hash
    equality against the recorded pre-verify state and returns ``drafts[:, :target_k]``
    directly without running the live drafter.
    """

    def __init__(self, path: str, mode: str) -> None:
        if mode not in ("record", "replay"):
            raise ValueError(f"VLLM_NEURON_EXP002_FROZEN_DRAFTS_MODE must be 'record' or 'replay', got {mode!r}")
        self.path = path
        self.mode = mode
        self._records: list[dict[str, Any]] = []
        self._cursor = 0
        self.last_draft_id = ""
        if mode == "replay":
            with open(path, encoding="utf-8") as f:
                self._records = [json.loads(line) for line in f if line.strip()]

    def record(self, sampled_token_ids: Any, draft_out: Any) -> Any:
        anchors = _extract_token_lists(sampled_token_ids)
        drafts = _extract_token_lists(draft_out)
        anchor_hash = _hash_canonical(anchors)
        draft_id = _hash_canonical({"step": self._cursor, "anchors": anchors, "drafts": drafts})
        rec = {
            "idx": self._cursor,
            "draft_id": draft_id,
            "anchor_hash": anchor_hash,
            "k": max((len(r) for r in drafts), default=0),
            "drafts": drafts,
        }
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        self._cursor += 1
        self.last_draft_id = draft_id
        return draft_out

    def replay(self, sampled_token_ids: Any, target_k: int, as_tensor_device: Any = None) -> Any:
        if self._cursor >= len(self._records):
            raise RuntimeError(
                f"frozen7 replay exhausted {len(self._records)} recorded draft steps at idx={self._cursor}"
            )
        rec = self._records[self._cursor]
        anchors = _extract_token_lists(sampled_token_ids)
        anchor_hash = _hash_canonical(anchors)
        if rec["anchor_hash"] != anchor_hash:
            raise RuntimeError(
                f"frozen7 replay anchor mismatch at idx={self._cursor}: "
                f"got {anchor_hash}, recorded {rec['anchor_hash']} (initial KV/state diverged)"
            )
        sliced = [row[:target_k] for row in rec["drafts"]]
        if any(len(row) != target_k for row in sliced):
            raise RuntimeError(
                f"frozen7 recorded drafts have width < target_k={target_k} at idx={self._cursor}"
            )
        self._cursor += 1
        self.last_draft_id = rec["draft_id"]
        if as_tensor_device is not None:
            import torch

            return torch.tensor(sliced, dtype=torch.int32, device=as_tensor_device)
        return sliced


class StepTimer:
    """Collects the spans and per-step audit metadata of each step and writes one JSON line."""

    def __init__(
        self,
        path: str,
        clock: Callable[[], float] = time.perf_counter,
        sync: Callable[[], None] = _device_synchronize,
    ) -> None:
        self.path = path
        self._clock = clock
        self._sync = sync
        self._spans: dict[str, float] = {}
        self._t_start: float | None = None
        self._t_prev_end: float | None = None
        self._gap_ms = 0.0
        self.kind = "other"
        self.steps = 0
        self._meta: dict[str, Any] = {}

    @contextmanager
    def span(self, name: str):
        t0 = self._clock()
        try:
            yield
        finally:
            self._sync()
            self._spans[name] = self._spans.get(name, 0.0) + (self._clock() - t0) * 1e3

    def begin_step(self) -> None:
        now = self._clock()
        self._gap_ms = 0.0 if self._t_prev_end is None else (now - self._t_prev_end) * 1e3
        self._t_start = now
        self._spans = {}
        self.kind = "other"
        self._meta = {}

    def note_scheduler_input(self, scheduler_output: Any, runner: Any) -> None:
        spec_toks = getattr(scheduler_output, "scheduled_spec_decode_tokens", None) or {}
        if spec_toks:
            self.kind = "verify"
            req_ids = list(spec_toks.keys())
            ks = [len(spec_toks[r]) for r in req_ids]
            valid_rows = sum(1 + k for k in ks)
            b_size = len(req_ids)
            actual_k = max(ks) if ks else 0
            min_k = min(ks) if ks else 0
            draft_hash = _hash_canonical([[r, [int(t) for t in spec_toks[r]]] for r in req_ids])
        else:
            b_size = 0
            actual_k = 0
            min_k = 0
            valid_rows = int(getattr(scheduler_output, "total_num_scheduled_tokens", 0) or 0)
            draft_hash = ""
        # Padded batch / graph rows if exposed on runner or scheduler_output
        inp_batch = getattr(runner, "input_batch", None)
        p_size = int(getattr(inp_batch, "padded_num_reqs", 0) or getattr(inp_batch, "num_reqs", 0) or b_size)
        g_rows = int(
            getattr(runner, "_last_verify_graph_rows", 0)
            or getattr(scheduler_output, "padded_total_num_scheduled_tokens", 0)
            or (p_size * (actual_k + 1) if self.kind == "verify" else valid_rows)
        )
        self._meta.update(
            B=b_size,
            P=p_size,
            actual_k=actual_k,
            min_k=min_k,
            valid_rows=valid_rows,
            graph_rows=g_rows,
            draft_hash=draft_hash,
        )

    def note_output(self, out: Any, draft_mode: str = "ondemand", frozen_draft_id: str = "") -> None:
        sampled = _extract_token_lists(getattr(out, "sampled_token_ids", None))
        committed = sum(len(row) for row in sampled)
        anchor_hash = _hash_canonical(sampled) if sampled else ""
        self._meta.update(
            committed_tokens=committed,
            anchor_hash=anchor_hash,
            draft_mode=draft_mode,
            frozen_draft_id=frozen_draft_id,
        )

    def end_step(self) -> dict[str, Any] | None:
        if self._t_start is None:
            return None
        self._sync()
        end = self._clock()
        total = (end - self._t_start) * 1e3
        s = self._spans
        verify, sample, draft = s.get("verify", 0.0), s.get("sample", 0.0), s.get("draft", 0.0)
        row = {
            "step": self.steps,
            "kind": self.kind,
            "gap_ms": round(self._gap_ms, 3),
            "verify_ms": round(verify, 3),
            "sample_ms": round(sample, 3),
            "draft_ms": round(draft, 3),
            "ring_clear_ms": round(s.get("ring_clear", 0.0), 3),
            "host_ms": round(total - verify - sample - draft, 3),
            "total_ms": round(total, 3),
            **self._meta,
        }
        self.steps += 1
        self._t_start, self._t_prev_end = None, end
        with open(self.path, "a") as f:
            f.write(json.dumps(row) + "\n")
        return row


def install(runner: Any, path: str | None = None) -> StepTimer | None:
    """Wrap the runner's step methods with timers when ``VLLM_NEURON_SPEC_STEP_TIMING`` is set.

    Also enables opt-in ``frozen7`` draft recording/replay when
    ``VLLM_NEURON_EXP002_FROZEN_DRAFTS_FILE`` and ``VLLM_NEURON_EXP002_FROZEN_DRAFTS_MODE``
    are configured.

    Args:
        runner: A ``NeuronModelRunner`` (or any object with the same methods).
        path: Path prefix; defaults to the environment variable. Empty or None: off.

    Returns:
        The timer, or None when timing is off (the runner is then untouched).
    """
    global _ACTIVE
    prefix = os.environ.get("VLLM_NEURON_SPEC_STEP_TIMING", "") if path is None else path
    if not prefix:
        return None
    timer = StepTimer(f"{prefix}.{os.getpid()}.jsonl")
    _ACTIVE = timer

    frozen_path = os.environ.get("VLLM_NEURON_EXP002_FROZEN_DRAFTS_FILE", "").strip()
    frozen_mode = os.environ.get("VLLM_NEURON_EXP002_FROZEN_DRAFTS_MODE", "").strip().lower()
    frozen_ctl = _Frozen7DraftController(frozen_path, frozen_mode) if frozen_path else None
    draft_mode_label = f"frozen7_{frozen_mode}" if frozen_ctl is not None else "ondemand"

    def timed(name: str, fn: Callable) -> Callable:
        def wrapper(*args, **kwargs):
            with timer.span(name):
                return fn(*args, **kwargs)

        return wrapper

    runner._execute_model_forward = timed("verify", runner._execute_model_forward)
    runner._sample = timed("sample", runner._sample)

    orig_propose = runner._propose_draft_token_ids
    if frozen_ctl is not None:

        def _propose_wrapped(*args, **kwargs):
            sampled_arg = kwargs.get("sampled_token_ids", args[1] if len(args) > 1 else None)
            if frozen_ctl.mode == "replay":
                drafter = getattr(runner, "drafter", None)
                target_k = int(getattr(drafter, "num_speculative_tokens", 0) or os.environ.get("EXP002_R2_SPEC_K", "7"))
                dev = getattr(runner, "device", None)
                with timer.span("draft"):
                    return frozen_ctl.replay(sampled_arg, target_k=target_k, as_tensor_device=dev)
            with timer.span("draft"):
                out = orig_propose(*args, **kwargs)
            return frozen_ctl.record(sampled_arg, out)

        runner._propose_draft_token_ids = _propose_wrapped
    else:
        runner._propose_draft_token_ids = timed("draft", orig_propose)

    execute, sample_tokens = runner.execute_model, runner.sample_tokens

    def execute_model(scheduler_output, *args, **kwargs):
        timer.begin_step()
        timer.note_scheduler_input(scheduler_output, runner)
        out = execute(scheduler_output, *args, **kwargs)
        if out is not None:  # a synchronous runner finished the step inside execute_model
            timer.note_output(
                out,
                draft_mode=draft_mode_label,
                frozen_draft_id=frozen_ctl.last_draft_id if frozen_ctl is not None else "",
            )
            timer.end_step()
        return out

    def sample_tokens_wrapper(*args, **kwargs):
        out = sample_tokens(*args, **kwargs)
        timer.note_output(
            out,
            draft_mode=draft_mode_label,
            frozen_draft_id=frozen_ctl.last_draft_id if frozen_ctl is not None else "",
        )
        timer.end_step()
        return out

    runner.execute_model = execute_model
    runner.sample_tokens = sample_tokens_wrapper
    logger.info("Step timing on (%s): one JSON line per step in %s", draft_mode_label, timer.path)
    return timer
