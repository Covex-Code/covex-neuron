# SPDX-License-Identifier: Apache-2.0
"""Per-step host time of the Neuron model runner (``VLLM_NEURON_HOST_TRACE``).

``VLLM_NEURON_HOST_TRACE=<path prefix>`` makes the worker append one JSON line per step to
``<prefix>.<pid>.jsonl``. Unset or empty (the default), nothing is wrapped and the runner
runs as before. The trace only reads ``time.perf_counter``: it does not wait for the
device, so it does not change the overlap that async scheduling gives. (The spec-decode
step timing, ``VLLM_NEURON_SPEC_STEP_TIMING``, does wait, and so charges device time to
its spans.) The engine-side counterpart, which times ``schedule()`` and the engine gap, is
``VLLM_NEURON_STEP_TRACE``.

One line per ``execute_model`` / ``sample_tokens`` pair. Times are milliseconds on one
clock:

* ``step``, ``pid``, ``t``: step count, process, and ``time.monotonic()`` seconds when
  ``execute_model`` started (the same clock as ``t`` in the engine trace).
* ``kind``: ``prefill`` when a request schedules more than one token and no draft tokens,
  else ``decode``; ``rows``, ``tokens``: scheduled requests and tokens.
* ``gap_ms``: end of the previous step's ``sample_tokens`` to the start of this step's
  ``execute_model``: the time the worker held no step, waiting for the engine. null for the
  first step.
* ``materialize_ms``: waiting for the previous step's sampled tokens on the host
  (``_materialize_pending_async_output``). This is a device wait, and it is the step the
  async pipeline loses when the batch composition changes.
* ``update_ms``: ``_update_states`` (persistent batch update, including the re-add of
  evicted requests).
* ``prepare_ms``: ``_prepare_model_input`` (input ids, positions, slot mapping, block-table
  upload, attention metadata); a second call after a materialize is added in.
* ``forward_ms``: ``_execute_model_forward``, the launch. Asynchronous on a device.
* ``sample_ms``: ``sample_tokens``.
* ``other_ms``: the rest of ``execute_model`` (async input swap, grammar mask, connector
  hooks).
* ``total_ms``: ``execute_model`` start to ``sample_tokens`` end.

``sample_tokens`` of an asynchronous step returns when the output future is built, so
``total_ms`` is the host time of the step and not its device time.
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Callable

logger = logging.getLogger(__name__)

# Methods of the runner timed as spans, and the field each adds to.
_SPANS = {
    "_materialize_pending_async_output": "materialize_ms",
    "_update_states": "update_ms",
    "_prepare_model_input": "prepare_ms",
    "_execute_model_forward": "forward_ms",
}


class HostStepTrace:
    """Collects the spans of one step and appends its line."""

    def __init__(self, path: str, clock: Callable[[], float] = time.perf_counter) -> None:
        self.path = path
        self._clock = clock
        self._file = open(path, "a", buffering=1, encoding="utf-8")
        self._pid = os.getpid()
        self._spans: dict[str, float] = {}
        self._start: float | None = None
        self._mono = 0.0
        self._prev_end: float | None = None
        self._gap: float | None = None
        self._rows = 0
        self._tokens = 0
        self._kind = "decode"
        self._execute_end = 0.0
        self._dead = False
        self.steps = 0

    def begin(self, scheduler_output: Any) -> None:
        now = self._clock()
        self._gap = None if self._prev_end is None else (now - self._prev_end) * 1e3
        self._start = now
        self._mono = time.monotonic()
        self._spans = {}
        sched = getattr(scheduler_output, "num_scheduled_tokens", None) or {}
        self._rows = len(sched)
        self._tokens = int(getattr(scheduler_output, "total_num_scheduled_tokens", 0) or 0)
        drafts = getattr(scheduler_output, "scheduled_spec_decode_tokens", None)
        self._kind = "prefill" if not drafts and any(n > 1 for n in sched.values()) else "decode"

    def add(self, name: str, seconds: float) -> None:
        self._spans[name] = self._spans.get(name, 0.0) + seconds * 1e3

    def execute_done(self) -> None:
        self._execute_end = self._clock()

    def end(self) -> None:
        if self._start is None or self._dead:
            return
        end = self._clock()
        self._start, start = None, self._start
        if self._tokens <= 0:  # a step that scheduled nothing is not a step
            return
        self._prev_end = end
        s = self._spans
        execute_ms = (self._execute_end - start) * 1e3 if self._execute_end >= start else 0.0
        named = sum(s.get(k, 0.0) for k in _SPANS.values())
        row = {
            "step": self.steps,
            "pid": self._pid,
            "t": round(self._mono, 6),
            "kind": self._kind,
            "rows": self._rows,
            "tokens": self._tokens,
            "gap_ms": None if self._gap is None else round(self._gap, 3),
            "materialize_ms": round(s.get("materialize_ms", 0.0), 3),
            "update_ms": round(s.get("update_ms", 0.0), 3),
            "prepare_ms": round(s.get("prepare_ms", 0.0), 3),
            "forward_ms": round(s.get("forward_ms", 0.0), 3),
            "other_ms": round(max(execute_ms - named, 0.0), 3),
            "sample_ms": round((end - self._execute_end) * 1e3, 3) if execute_ms else 0.0,
            "total_ms": round((end - start) * 1e3, 3),
        }
        self.steps += 1
        self._execute_end = 0.0
        try:
            self._file.write(json.dumps(row) + "\n")
        except Exception:  # a trace must never fail a step
            logger.exception("host step trace write failed; the trace is off.")
            self._dead = True


def install(
    runner: Any,
    path: str | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> HostStepTrace | None:
    """Wrap the runner's step methods with timers when ``VLLM_NEURON_HOST_TRACE`` is set.

    Args:
        runner: A ``NeuronModelRunner`` (or any object with the same methods).
        path: Path prefix; defaults to the environment variable. Empty or None: off.
        clock: Time source in seconds; a test passes a fake one.

    Returns:
        The trace, or None when it is off (the runner is then untouched).
    """
    prefix = os.environ.get("VLLM_NEURON_HOST_TRACE", "") if path is None else path
    if not prefix:
        return None
    trace = HostStepTrace(f"{prefix}.{os.getpid()}.jsonl", clock)

    def timed(name: str, fn: Callable) -> Callable:
        def wrapper(*args, **kwargs):
            t0 = clock()
            try:
                return fn(*args, **kwargs)
            finally:
                trace.add(name, clock() - t0)

        return wrapper

    for method, field in _SPANS.items():
        if hasattr(runner, method):
            setattr(runner, method, timed(field, getattr(runner, method)))

    execute, sample_tokens = runner.execute_model, runner.sample_tokens

    def execute_model(scheduler_output, *args, **kwargs):
        trace.begin(scheduler_output)
        try:
            out = execute(scheduler_output, *args, **kwargs)
        finally:
            trace.execute_done()
        if out is not None:  # the step finished inside execute_model
            trace.end()
        return out

    def sample_tokens_wrapper(*args, **kwargs):
        try:
            return sample_tokens(*args, **kwargs)
        finally:
            trace.end()

    runner.execute_model = execute_model
    runner.sample_tokens = sample_tokens_wrapper
    logger.info("Host step trace on: one JSON line per step in %s", trace.path)
    return trace
