# SPDX-License-Identifier: Apache-2.0
"""Per-step time split and EXP-002 audit hooks of the Neuron model runner (off by default).

``VLLM_NEURON_SPEC_STEP_TIMING=<path prefix>`` makes every worker append one JSON line per
model step to ``<prefix>.rank<rank>.pid<pid>.jsonl``. Unset or empty (the default), nothing
is wrapped and the runner runs as before.

Key guarantees (hardened per Codex Pre-Flight Reviews R002 & R005):
1. **Lite completion fence**: On Neuron Lite (``libtorchneuron.so``), ``torch.neuron.synchronize()``
   may not wait on ``Executor::execute`` ``NrtaFuture``. We therefore fence every timed span via
   a dependent 1-element ``.cpu()`` read (``NeuronTensorImpl::Await()``) on the span's output
   tensor, raising loudly on fence failure when ``VLLM_NEURON_SPEC_STEP_TIMING_STRICT_FENCE=1``.
2. **Pre-verify state identity (no outcome selection)**: ``pre_verify_state_hash`` is hashed
   strictly from pre-verify inputs (ordered ``req_ids``, ALL request anchor token IDs and
   positions, ``kv_id``, KV block-table digest, and ``input_id``) BEFORE ``_execute_model_forward``
   runs. ``output_hash_diag`` is recorded for diagnostics only and never used for paired selection.
3. **Real forward-observed RowLayout geometry**: ``observed_graph_rows``, ``observed_padded_reqs``,
   ``observed_live_rows`` (from ``dspark_rows.RowLayout.live_rows``), ``observed_num_draft``,
   ``observed_cu_sampled``, ``observed_input_shape``, ``observed_has_layout``, and
   ``layout_conflict`` are captured directly inside ``_execute_model_forward``. Missing layout
   is NEVER backfilled with inferred values on verify steps.
4. **Separate consumed vs produced draft attribution & unique proposal IDs**: Every proposal
   gets a monotonic ``produced_proposal_id``; FIFO matching binds each verify step's
   ``consumed_proposal_id`` and ``consumed_draft_gen_ms`` to the exact prior proposal even when
   repeated drafts share an identical content hash.
5. **Dynamic event binding (`EXP002_R2_EVENT_BINDING_FILE`)**: Supports an atomic JSON control
   file updated by the driver before each restored event (falling back to ``EXP002_R2_*`` env
   vars), allowing one long-lived worker to bind successive planned event and state IDs.
6. **Diagnostic overhead separation**: Time spent in instrumentation hooks (hashing, host
   diagnostic copies, frozen7 bank I/O) is tracked separately in ``diag_ms`` and excluded from
   ``host_ms``; ``VLLM_NEURON_SPEC_STEP_TIMING_DIAG_OFF=1`` disables diagnostic hashing for
   direct instrumented-vs-diag-off overhead checks.
7. **Observed zero commitments vs missing output evidence**: ``output_observed`` explicitly
   distinguishes a verified zero-token commit (``sampled_token_ids=[[], ...]``) from missing
   output evidence (``out is None`` or missing ``sampled_token_ids``).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from collections import defaultdict, deque
from contextlib import contextmanager
from typing import Any, Callable

logger = logging.getLogger(__name__)

# Active StepTimer in this worker process (None when timing is off).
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


def _find_first_device_tensor(obj: Any) -> Any:
    """Locate the first non-CPU torch.Tensor inside a return value (tensor/tuple/list/obj)."""
    if obj is None:
        return None
    if hasattr(obj, "device") and hasattr(obj, "reshape") and hasattr(obj, "cpu"):
        dev_type = getattr(obj.device, "type", "cpu")
        if dev_type != "cpu" and getattr(obj, "numel", lambda: 0)() > 0:
            return obj
        return None
    if isinstance(obj, (tuple, list)):
        for item in obj:
            found = _find_first_device_tensor(item)
            if found is not None:
                return found
    if hasattr(obj, "sampled_token_ids"):
        return _find_first_device_tensor(getattr(obj, "sampled_token_ids"))
    return None


def _has_host_materialized_values(obj: Any) -> bool:
    """True when `obj` holds synchronous host-materialized outputs (e.g. Python token lists
    returned by `_sample` / `ModelRunnerOutput`, or a CPU tensor returned by `_propose_draft_token_ids`)."""
    if obj is None:
        return False
    if hasattr(obj, "device") and hasattr(obj, "numel"):
        return getattr(obj.device, "type", "") == "cpu" and obj.numel() > 0
    if isinstance(obj, (list, tuple)):
        return True
    if hasattr(obj, "sampled_token_ids") and getattr(obj, "sampled_token_ids") is not None:
        return True
    return False


def _lite_completion_fence(
    output_obj: Any = None,
    strict: bool = False,
    allow_host_materialized: bool = False,
) -> str:
    """Block until Lite's async NEFF executor finishes producing ``output_obj``.

    - Non-CPU device tensor -> 1-element dependent ``.cpu()`` copy (``NeuronTensorImpl::Await()``)
      returning ``"tensor_await_cpu_slice"``; raises on failure if ``strict=True``.
    - Already-materialized synchronous host return (when ``allow_host_materialized=True``, e.g.
      ``_sample`` token lists, ``_propose_draft_token_ids`` CPU drafts tensor, or ``ModelRunnerOutput``
      with ``output_observed=True``) -> ``"host_materialized_sync_return"``.
    - Otherwise falls back or returns ``"cpu_noop"``.
    """
    dev_t = _find_first_device_tensor(output_obj)
    if dev_t is not None:
        try:
            _ = dev_t.detach().reshape(-1)[0:1].cpu()
            return "tensor_await_cpu_slice"
        except Exception as exc:
            if strict:
                raise RuntimeError(f"Lite tensor completion fence failed: {exc}") from exc
            logger.warning("step_timing: tensor_await_cpu_slice failed: %s", exc)
            return "fence_failed"
    if allow_host_materialized and _has_host_materialized_values(output_obj):
        return "host_materialized_sync_return"
    try:
        import torch

        if hasattr(torch, "neuron") and hasattr(torch.neuron, "synchronize"):
            torch.neuron.synchronize()
            return "torch_neuron_synchronize_fallback"
    except Exception as exc:
        if strict:
            raise RuntimeError(f"Fallback neuron synchronize fence failed: {exc}") from exc
        return "fence_failed"
    return "cpu_noop"


def _device_synchronize() -> None:
    """Backwards-compatible no-arg sync hook for legacy tests & span()."""
    strict = os.environ.get("VLLM_NEURON_SPEC_STEP_TIMING_STRICT_FENCE", "0") == "1"
    _lite_completion_fence(None, strict=strict)


def _worker_rank(runner: Any) -> int:
    for attr in ("rank", "tp_rank", "local_rank"):
        val = getattr(runner, attr, None)
        if isinstance(val, int):
            return val
    env_r = os.environ.get("RANK", os.environ.get("LOCAL_RANK", ""))
    if env_r.isdigit():
        return int(env_r)
    return 0


def _arm_persistent_key_ledger() -> None:
    """Ensure Lite persistent-key mapping is recorded whenever compile ledger dir is configured."""
    if not os.environ.get("NEURON_LIBTORCH_COMPILE_LEDGER_DIR"):
        return
    try:
        from vllm_neuron.vllm.patches.persistent_key_recorder_patch import (
            apply_persistent_key_recorder_patch,
        )

        apply_persistent_key_recorder_patch()
    except Exception as exc:
        logger.debug("step_timing: could not arm persistent_key_recorder_patch: %s", exc)


def _read_event_binding() -> dict[str, str]:
    """Read dynamic per-event binding from ``EXP002_R2_EVENT_BINDING_FILE`` if present, else env vars."""
    binding = {
        "run_id": os.environ.get("EXP002_R2_RUN_ID", ""),
        "mode_tag": os.environ.get("EXP002_R2_MODE", ""),
        "batch_id": os.environ.get("EXP002_R2_BATCH_ID", ""),
        "pair_id": os.environ.get("EXP002_R2_PAIR_ID", ""),
        "repeat_id": os.environ.get("EXP002_R2_REPEAT_ID", ""),
        "event_id": os.environ.get("EXP002_R2_EVENT_ID", ""),
        "input_id": os.environ.get("EXP002_R2_INPUT_ID", ""),
        "kv_id": os.environ.get("EXP002_R2_KV_ID", ""),
        "rng_id": os.environ.get("EXP002_R2_RNG_ID", ""),
    }
    bfile = os.environ.get("EXP002_R2_EVENT_BINDING_FILE", "").strip()
    if bfile and os.path.isfile(bfile):
        try:
            with open(bfile, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                for k in binding:
                    if k in data and data[k] is not None:
                        binding[k] = str(data[k])
        except Exception as exc:
            logger.warning("step_timing: failed to read event binding file %s: %s", bfile, exc)
    return binding


@contextmanager
def span(name: str):
    """Add the time of the block to ``name`` in the open step; a no-op when timing is off."""
    timer = _ACTIVE
    if timer is None:
        yield
        return
    with timer.span(name):
        yield


class _Frozen7DraftBank:
    """Immutable key-addressed frozen7 draft bank (no positional cursor, no append race).

    Entries are keyed by ``(batch_id, pre_verify_state_hash, req_order_hash)``.
    - ``record`` mode (rank 0 only): validates width==7 for every row, rejects duplicate
      overwrites, and writes an immutable JSON bank atomically.
    - ``replay`` mode: looks up exact key, validates width==7 on every source row, slices
      ``[:target_k]``, returns a CPU ``torch.int32`` tensor (matching sync proposer contract),
      and disarms after ``max_events`` events.
    """

    def __init__(self, path: str, mode: str, rank: int = 0, max_events: int = 0) -> None:
        if mode not in ("record", "replay"):
            raise ValueError(f"VLLM_NEURON_EXP002_FROZEN_DRAFTS_MODE must be 'record' or 'replay', got {mode!r}")
        self.path = path
        self.mode = mode
        self.rank = rank
        self.max_events = max_events
        self.events_handled = 0
        self._bank: dict[str, dict[str, Any]] = {}
        self.last_produced_draft_id = ""
        self._consumed_parent_by_draft_hash: dict[str, str] = {}
        if mode == "replay":
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict) or "entries" not in data:
                raise ValueError(f"Invalid frozen7 bank format in {path}")
            self._bank = data["entries"]
            for entry in self._bank.values():
                e_req_ids = entry.get("req_ids") or []
                e_drafts = entry.get("drafts") or []
                e_id = str(entry.get("draft_id", ""))
                if e_req_ids and e_drafts and len(e_req_ids) == len(e_drafts) and e_id:
                    for k_slice in (3, 7):
                        dh = _hash_canonical([[r, row[:k_slice]] for r, row in zip(e_req_ids, e_drafts)])
                        self._consumed_parent_by_draft_hash[dh] = e_id

    @staticmethod
    def make_key(batch_id: str, pre_state_hash: str, req_order_hash: str) -> str:
        return f"{batch_id}|{pre_state_hash}|{req_order_hash}"

    @property
    def disarmed(self) -> bool:
        return self.max_events > 0 and self.events_handled >= self.max_events

    def record(
        self,
        batch_id: str,
        pre_state_hash: str,
        req_order_hash: str,
        draft_out: Any,
        req_ids: list[str],
    ) -> str:
        drafts = _extract_token_lists(draft_out)
        if not drafts or any(len(row) != 7 for row in drafts):
            raise RuntimeError(
                f"frozen7 record requires every source row to have length 7; got lengths {[len(r) for r in drafts[:8]]}"
            )
        key = self.make_key(batch_id, pre_state_hash, req_order_hash)
        if key in self._bank:
            raise RuntimeError(f"frozen7 record duplicate key {key!r}; refusing overwrite of immutable bank")
        draft_id = _hash_canonical({"key": key, "drafts": drafts})
        entry = {
            "key": key,
            "batch_id": batch_id,
            "pre_verify_state_hash": pre_state_hash,
            "req_order_hash": req_order_hash,
            "req_ids": list(req_ids),
            "draft_id": draft_id,
            "num_reqs": len(drafts),
            "k": 7,
            "drafts": drafts,
        }
        self._bank[key] = entry
        for k_slice in (3, 7):
            dh = _hash_canonical([[r, row[:k_slice]] for r, row in zip(req_ids, drafts)])
            self._consumed_parent_by_draft_hash[dh] = draft_id
        self.last_produced_draft_id = draft_id
        self.events_handled += 1
        if self.rank == 0:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            tmp = f"{self.path}.tmp.{os.getpid()}"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"schema": "exp002_frozen7_bank_v2", "entries": self._bank}, f, indent=2)
            os.replace(tmp, self.path)
        return draft_id

    def replay(
        self,
        batch_id: str,
        pre_state_hash: str,
        req_order_hash: str,
        target_k: int,
        req_ids: list[str],
        return_tensor: bool = True,
    ) -> tuple[Any, str]:
        if self.disarmed:
            raise RuntimeError(
                f"frozen7 replay disarmed after {self.events_handled} event(s) (max_events={self.max_events})"
            )
        key = self.make_key(batch_id, pre_state_hash, req_order_hash)
        if key not in self._bank:
            raise RuntimeError(
                f"frozen7 replay key not found: {key!r} (pre-verify state or request order diverged)"
            )
        entry = self._bank[key]
        src_drafts = entry["drafts"]
        if not src_drafts or any(len(row) != 7 for row in src_drafts):
            raise RuntimeError(f"frozen7 bank entry {key!r} corrupted: source rows must all have length 7")
        if target_k <= 0 or target_k > 7:
            raise ValueError(f"Invalid target_k={target_k} for frozen7 replay")
        sliced = [row[:target_k] for row in src_drafts]
        draft_id = entry["draft_id"]
        dh = _hash_canonical([[r, row] for r, row in zip(req_ids, sliced)])
        self._consumed_parent_by_draft_hash[dh] = draft_id
        self.last_produced_draft_id = draft_id
        self.events_handled += 1
        if return_tensor:
            import torch

            return torch.tensor(sliced, dtype=torch.int32, device="cpu"), draft_id
        return sliced, draft_id

    def parent_id_for_consumed_hash(self, consumed_draft_hash: str) -> str:
        return self._consumed_parent_by_draft_hash.get(consumed_draft_hash, "")


class StepTimer:
    """Collects per-step spans and verified pre-/in-forward metadata without outcome selection."""

    def __init__(
        self,
        path: str,
        clock: Callable[[], float] = time.perf_counter,
        sync: Callable[[], None] | None = None,
        rank: int = 0,
        strict_fence: bool = False,
        diag_off: bool = False,
    ) -> None:
        self.path = path
        self._clock = clock
        self._custom_sync = sync
        self.rank = rank
        self.pid = os.getpid()
        self.strict_fence = strict_fence
        self.diag_off = diag_off
        self._spans: dict[str, float] = {}
        self._fences: dict[str, str] = {}
        self._diag_ms = 0.0
        self._t_start: float | None = None
        self._t_prev_end: float | None = None
        self._gap_ms = 0.0
        self.kind = "other"
        self.steps = 0
        self._meta: dict[str, Any] = {}
        self._proposal_seq = 0
        self._produced_proposals_by_hash: dict[str, deque[dict[str, Any]]] = defaultdict(deque)
        self._binding_verify_counts: dict[tuple[str, str, str, str], int] = defaultdict(int)
        self._last_output_obj: Any = None
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)

    def _run_fence(self, output_obj: Any = None, allow_host_materialized: bool = False) -> str:
        if self._custom_sync is not None:
            self._custom_sync()
            return "custom_sync"
        return _lite_completion_fence(
            output_obj,
            strict=self.strict_fence,
            allow_host_materialized=allow_host_materialized,
        )

    @contextmanager
    def _diag_span(self):
        t0 = self._clock()
        try:
            yield
        finally:
            self._diag_ms += (self._clock() - t0) * 1e3

    @contextmanager
    def span(
        self,
        name: str,
        output_getter: Callable[[], Any] | None = None,
        allow_host_materialized: bool = False,
    ):
        t0 = self._clock()
        try:
            yield
        finally:
            out_obj = output_getter() if output_getter is not None else None
            fence = self._run_fence(out_obj, allow_host_materialized=allow_host_materialized)
            dt_ms = (self._clock() - t0) * 1e3
            self._spans[name] = self._spans.get(name, 0.0) + dt_ms
            self._fences[name] = fence

    def begin_step(self) -> None:
        now = self._clock()
        self._gap_ms = 0.0 if self._t_prev_end is None else (now - self._t_prev_end) * 1e3
        self._t_start = now
        self._spans = {}
        self._fences = {}
        self._diag_ms = 0.0
        self.kind = "other"
        self._last_output_obj = None
        with self._diag_span():
            binding = _read_event_binding()
        # Reset every per-step audit field so stale data can NEVER leak across steps
        self._meta = {
            "rank": self.rank,
            "pid": self.pid,
            "diag_off": self.diag_off,
            **binding,
            "B": 0,
            "P_inferred": 0,
            "actual_k": 0,
            "min_k": 0,
            "valid_rows_inferred": 0,
            "graph_rows_inferred": 0,
            "observed_has_layout": False,
            "observed_graph_rows": None,
            "observed_padded_reqs": None,
            "observed_live_rows": None,
            "observed_num_draft": None,
            "observed_cu_sampled": None,
            "observed_input_shape": None,
            "layout_conflict": False,
            "req_order_hash": "",
            "pre_verify_state_hash": "",
            "consumed_draft_hash": "",
            "consumed_draft_prefix3_hash": "",
            "consumed_draft_parent_id": "",
            "consumed_proposal_id": "",
            "consumed_proposal_fence": "",
            "consumed_draft_gen_ms": None,
            "binding_verify_seq": 0,
            "produced_draft_hash": "",
            "produced_draft_id": "",
            "produced_proposal_id": "",
            "output_observed": False,
            "committed_tokens": 0,
            "output_hash_diag": "",
            "draft_mode": "ondemand",
        }

    def note_scheduler_input(self, scheduler_output: Any, runner: Any) -> list[str]:
        """Record pre-step scheduler metadata (tracked in diag_ms, outside timed spans)."""
        with self._diag_span():
            spec_toks = getattr(scheduler_output, "scheduled_spec_decode_tokens", None) or {}
            if spec_toks:
                self.kind = "verify"
                req_ids = list(spec_toks.keys())
                ks = [len(spec_toks[r]) for r in req_ids]
                valid_rows = sum(1 + k for k in ks)
                b_size = len(req_ids)
                actual_k = max(ks) if ks else 0
                min_k = min(ks) if ks else 0
                if self.diag_off:
                    consumed_hash = ""
                    prefix3_hash = ""
                    req_order_hash = ""
                else:
                    consumed_hash = _hash_canonical([[r, [int(t) for t in spec_toks[r]]] for r in req_ids])
                    prefix3_hash = _hash_canonical([[r, [int(t) for t in spec_toks[r][:3]]] for r in req_ids])
                    req_order_hash = _hash_canonical(req_ids)
            else:
                req_ids = list(getattr(getattr(runner, "input_batch", None), "req_ids", []) or [])
                if not req_ids:
                    nst = getattr(scheduler_output, "num_scheduled_tokens", None)
                    if isinstance(nst, dict):
                        req_ids = list(nst.keys())
                ks = []
                b_size = 0
                actual_k = 0
                min_k = 0
                valid_rows = int(getattr(scheduler_output, "total_num_scheduled_tokens", 0) or 0)
                consumed_hash = ""
                prefix3_hash = ""
                req_order_hash = "" if self.diag_off else (_hash_canonical(req_ids) if req_ids else "")

            inp_batch = getattr(runner, "input_batch", None)
            p_inf = int(getattr(inp_batch, "padded_num_reqs", 0) or getattr(inp_batch, "num_reqs", 0) or b_size)
            g_inf = int(
                getattr(scheduler_output, "padded_total_num_scheduled_tokens", 0)
                or (p_inf * (actual_k + 1) if self.kind == "verify" else valid_rows)
            )
            # FIFO lookup links THIS verify step's consumed draft to the EXACT prior proposal_id!
            consumed_prop_id = ""
            consumed_prop_fence = ""
            consumed_gen_ms = None
            if consumed_hash and self._produced_proposals_by_hash.get(consumed_hash):
                entry = self._produced_proposals_by_hash[consumed_hash].popleft()
                consumed_prop_id = str(entry["proposal_id"])
                consumed_prop_fence = str(entry.get("proposal_fence", ""))
                consumed_gen_ms = float(entry["draft_ms"])

            bseq = 0
            if self.kind == "verify":
                bkey = (
                    str(self._meta.get("batch_id", "")),
                    str(self._meta.get("pair_id", "")),
                    str(self._meta.get("repeat_id", "")),
                    str(self._meta.get("event_id", "")),
                )
                if all(bkey):
                    self._binding_verify_counts[bkey] += 1
                    bseq = self._binding_verify_counts[bkey]

            self._meta.update(
                B=b_size,
                P_inferred=p_inf,
                actual_k=actual_k,
                min_k=min_k,
                valid_rows_inferred=valid_rows,
                graph_rows_inferred=g_inf,
                req_order_hash=req_order_hash,
                consumed_draft_hash=consumed_hash,
                consumed_draft_prefix3_hash=prefix3_hash,
                consumed_proposal_id=consumed_prop_id,
                consumed_proposal_fence=consumed_prop_fence,
                consumed_draft_gen_ms=consumed_gen_ms,
                binding_verify_seq=bseq,
                _ks_tmp=ks,
                _req_ids_tmp=req_ids,
            )
            return req_ids

    def note_forward_inputs(
        self,
        input_ids: Any,
        positions: Any,
        attn_metadata: Any,
        spec_decode_metadata: Any,
    ) -> None:
        """Capture REAL observed RowLayout geometry and pre-verify state hash BEFORE forward."""
        if self.diag_off:
            return
        with self._diag_span():
            obs_shape: list[int] | None = None
            obs_input_rows: int | None = None
            if input_ids is not None and hasattr(input_ids, "shape"):
                obs_shape = [int(d) for d in input_ids.shape]
                if len(obs_shape) == 1:
                    obs_input_rows = obs_shape[0]
                elif len(obs_shape) >= 2:
                    obs_input_rows = obs_shape[0] * obs_shape[1]

            rows_layout = getattr(spec_decode_metadata, "rows_layout", None) if spec_decode_metadata is not None else None
            obs_has_layout = False
            obs_g_rows: int | None = None
            obs_p_reqs: int | None = None
            obs_live_rows: int | None = None
            obs_num_draft: list[int] | None = None
            obs_cu_sampled: list[int] | None = None
            conflict = False
            anchor_toks: list[int] = []
            anchor_pos: list[int] = []

            if rows_layout is not None:
                obs_has_layout = True
                obs_g_rows = int(rows_layout.graph_rows)
                obs_p_reqs = int(rows_layout.padded_reqs)
                # Real dspark_rows.RowLayout exposes integer `.live_rows`!
                raw_live = getattr(rows_layout, "live_rows", None)
                if raw_live is not None:
                    obs_live_rows = int(raw_live)
                cu_s = getattr(rows_layout, "cu_sampled", None)
                num_d = getattr(rows_layout, "num_draft", None)
                if num_d is not None:
                    obs_num_draft = [int(x) for x in (num_d.tolist() if hasattr(num_d, "tolist") else list(num_d))]
                if cu_s is not None:
                    obs_cu_sampled = [int(x) for x in (cu_s.tolist() if hasattr(cu_s, "tolist") else list(cu_s))]

                # Validate internal consistency of layout vs actual input_ids shape
                if obs_input_rows is None or obs_input_rows != obs_g_rows:
                    conflict = True
                if obs_live_rows is None or obs_live_rows <= 0 or obs_live_rows > obs_g_rows:
                    conflict = True
                if obs_num_draft is None or len(obs_num_draft) != obs_p_reqs:
                    conflict = True
                if obs_cu_sampled is None or len(obs_cu_sampled) != obs_p_reqs:
                    conflict = True
                elif obs_num_draft is not None and obs_cu_sampled and obs_cu_sampled[-1] != sum(d + 1 for d in obs_num_draft):
                    conflict = True

                # Extract pre-verify anchor token & position for EVERY live request slot
                if obs_cu_sampled and obs_num_draft and input_ids is not None and hasattr(input_ids, "detach"):
                    ids_cpu = input_ids.detach().cpu().reshape(-1).tolist()
                    pos_cpu = positions.detach().cpu().reshape(-1).tolist() if (positions is not None and hasattr(positions, "detach")) else []
                    prev_end = 0
                    for end_i, nd_i in zip(obs_cu_sampled, obs_num_draft):
                        if end_i > prev_end and prev_end < len(ids_cpu):
                            anchor_toks.append(int(ids_cpu[prev_end]))
                            if prev_end < len(pos_cpu):
                                anchor_pos.append(int(pos_cpu[prev_end]))
                        prev_end = int(end_i)
            elif obs_shape is not None:
                obs_g_rows = obs_input_rows
                obs_p_reqs = obs_shape[0] if len(obs_shape) >= 2 else self._meta.get("B", 0)
                # NEVER backfill inferred live_rows on a verify step without rows_layout!
                obs_live_rows = None if self.kind == "verify" else self._meta.get("valid_rows_inferred")
                if input_ids is not None and hasattr(input_ids, "detach"):
                    ids_cpu = input_ids.detach().cpu().tolist()
                    pos_cpu = positions.detach().cpu().tolist() if (positions is not None and hasattr(positions, "detach")) else []
                    if len(obs_shape) == 2:
                        anchor_toks = [int(row[0]) for row in ids_cpu]
                        if isinstance(pos_cpu, list) and pos_cpu and isinstance(pos_cpu[0], list):
                            anchor_pos = [int(row[0]) for row in pos_cpu]
                    elif len(obs_shape) == 1 and ids_cpu:
                        ks = self._meta.get("_ks_tmp") or []
                        if ks and sum(1 + k for k in ks) <= len(ids_cpu):
                            # Walk EVERY request's flat anchor offset so changing the LAST anchor is always caught!
                            off = 0
                            for k_i in ks:
                                anchor_toks.append(int(ids_cpu[off]))
                                if off < len(pos_cpu):
                                    anchor_pos.append(int(pos_cpu[off]))
                                off += 1 + int(k_i)
                        else:
                            anchor_toks = [int(x) for x in ids_cpu]
                            anchor_pos = [int(x) for x in pos_cpu] if isinstance(pos_cpu, list) else []

            kv_meta_digest = ""
            if isinstance(attn_metadata, dict) and attn_metadata:
                first_md = next(iter(attn_metadata.values()))
                if isinstance(first_md, dict):
                    bt = first_md.get("block_table_tensor")
                    if bt is not None and hasattr(bt, "detach"):
                        kv_meta_digest = _hash_canonical(bt.detach().cpu().tolist())

            pre_state_obj = {
                "req_order_hash": self._meta.get("req_order_hash", ""),
                "anchor_toks": anchor_toks,
                "anchor_pos": anchor_pos,
                "kv_id": self._meta.get("kv_id", ""),
                "kv_meta_digest": kv_meta_digest,
                "input_id": self._meta.get("input_id", ""),
            }
            self._meta.update(
                observed_has_layout=obs_has_layout,
                observed_graph_rows=obs_g_rows,
                observed_padded_reqs=obs_p_reqs,
                observed_live_rows=obs_live_rows,
                observed_num_draft=obs_num_draft,
                observed_cu_sampled=obs_cu_sampled,
                observed_input_shape=obs_shape,
                layout_conflict=conflict,
                pre_verify_state_hash=_hash_canonical(pre_state_obj),
            )

    def note_produced_drafts(self, draft_out: Any, req_ids: list[str], draft_ms: float, produced_id: str = "") -> None:
        """Record drafts produced AFTER sampling (for the NEXT verify step) with unique proposal_id."""
        with self._diag_span():
            self._proposal_seq += 1
            prop_id = f"prop_r{self.rank}_p{self.pid}_{self._proposal_seq}"
            if self.diag_off:
                self._meta["produced_proposal_id"] = prop_id
                return
            drafts = _extract_token_lists(draft_out)
            if drafts and req_ids and len(drafts) == len(req_ids):
                dh = _hash_canonical([[r, row] for r, row in zip(req_ids, drafts)])
            elif drafts:
                dh = _hash_canonical(drafts)
            else:
                dh = ""
            if dh:
                self._produced_proposals_by_hash[dh].append({
                    "proposal_id": prop_id,
                    "proposal_fence": self._fences.get("draft", ""),
                    "draft_ms": round(float(draft_ms), 3),
                    "produced_draft_id": produced_id or dh,
                })
            self._meta["produced_draft_hash"] = dh
            self._meta["produced_draft_id"] = produced_id or dh
            self._meta["produced_proposal_id"] = prop_id

    def note_output(self, out: Any, draft_mode: str = "ondemand", consumed_parent_id: str = "") -> None:
        """Record post-step committed token counts (preserving observed 0!) and diagnostic output hash."""
        self._last_output_obj = out
        with self._diag_span():
            raw_sampled = getattr(out, "sampled_token_ids", None) if out is not None else None
            output_observed = raw_sampled is not None
            sampled = _extract_token_lists(raw_sampled) if output_observed else []
            committed = sum(len(row) for row in sampled)
            self._meta.update(
                output_observed=output_observed,
                committed_tokens=committed,
                output_hash_diag="" if (self.diag_off or not output_observed) else _hash_canonical(sampled),
                draft_mode=draft_mode,
                consumed_draft_parent_id=consumed_parent_id,
            )

    def end_step(self) -> dict[str, Any] | None:
        if self._t_start is None:
            return None
        end_fence = self._run_fence(
            self._last_output_obj,
            allow_host_materialized=bool(self._meta.get("output_observed", False)),
        )
        end = self._clock()
        total = (end - self._t_start) * 1e3
        s = self._spans
        verify, sample, draft = s.get("verify", 0.0), s.get("sample", 0.0), s.get("draft", 0.0)
        diag = self._diag_ms
        # Separate instrumentation/bank overhead (`diag_ms`) from runner `host_ms`!
        host = total - verify - sample - draft - diag
        clean_meta = {k: v for k, v in self._meta.items() if not k.startswith("_")}
        row = {
            "step": self.steps,
            "kind": self.kind,
            "gap_ms": round(self._gap_ms, 3),
            "verify_ms": round(verify, 3),
            "sample_ms": round(sample, 3),
            "draft_ms": round(draft, 3),
            "ring_clear_ms": round(s.get("ring_clear", 0.0), 3),
            "diag_ms": round(diag, 3),
            "host_ms": round(host, 3),
            "total_ms": round(total, 3),
            "fences": {**self._fences, "end": end_fence},
            **clean_meta,
        }
        self.steps += 1
        self._t_start, self._t_prev_end = None, end
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        return row


def install(runner: Any, path: str | None = None) -> StepTimer | None:
    """Wrap the runner's step methods with timers when ``VLLM_NEURON_SPEC_STEP_TIMING`` is set."""
    global _ACTIVE
    prefix = os.environ.get("VLLM_NEURON_SPEC_STEP_TIMING", "") if path is None else path
    if not prefix:
        return None
    _arm_persistent_key_ledger()
    rank = _worker_rank(runner)
    strict_fence = os.environ.get("VLLM_NEURON_SPEC_STEP_TIMING_STRICT_FENCE", "0") == "1"
    diag_off = os.environ.get("VLLM_NEURON_SPEC_STEP_TIMING_DIAG_OFF", "0") == "1"
    timer = StepTimer(
        f"{prefix}.rank{rank}.pid{os.getpid()}.jsonl",
        rank=rank,
        strict_fence=strict_fence,
        diag_off=diag_off,
    )
    _ACTIVE = timer

    frozen_path = os.environ.get("VLLM_NEURON_EXP002_FROZEN_DRAFTS_FILE", "").strip()
    frozen_mode = os.environ.get("VLLM_NEURON_EXP002_FROZEN_DRAFTS_MODE", "").strip().lower()
    max_events = int(os.environ.get("VLLM_NEURON_EXP002_MAX_EVENTS", "0") or 0)
    frozen_bank = _Frozen7DraftBank(frozen_path, frozen_mode, rank=rank, max_events=max_events) if frozen_path else None
    draft_mode_label = f"frozen7_{frozen_mode}" if frozen_bank is not None else "ondemand"

    orig_forward = runner._execute_model_forward

    def _forward_wrapped(*args, **kwargs):
        input_ids = kwargs.get("input_ids", args[0] if len(args) > 0 else None)
        positions = kwargs.get("positions", args[1] if len(args) > 1 else None)
        attn_md = kwargs.get("attn_metadata", args[3] if len(args) > 3 else None)
        spec_md = kwargs.get("spec_decode_metadata", args[4] if len(args) > 4 else None)
        timer.note_forward_inputs(input_ids, positions, attn_md, spec_md)
        result_box: list[Any] = [None]
        with timer.span("verify", output_getter=lambda: result_box[0], allow_host_materialized=False):
            res = orig_forward(*args, **kwargs)
            result_box[0] = res
        return res

    runner._execute_model_forward = _forward_wrapped

    orig_sample = runner._sample

    def _sample_wrapped(*args, **kwargs):
        result_box: list[Any] = [None]
        with timer.span("sample", output_getter=lambda: result_box[0], allow_host_materialized=True):
            res = orig_sample(*args, **kwargs)
            result_box[0] = res
        return res

    runner._sample = _sample_wrapped

    orig_propose = runner._propose_draft_token_ids

    def _propose_wrapped(*args, **kwargs):
        req_ids = timer._meta.get("_req_ids_tmp") or []
        batch_id = timer._meta.get("batch_id", "")
        pre_hash = timer._meta.get("pre_verify_state_hash", "")
        req_hash = timer._meta.get("req_order_hash", "")
        if frozen_bank is not None and frozen_bank.mode == "replay" and not frozen_bank.disarmed:
            drafter = getattr(runner, "drafter", None)
            target_k = int(getattr(drafter, "num_speculative_tokens", 0) or os.environ.get("EXP002_R2_SPEC_K", "7"))
            return_tensor = getattr(runner, "device", None) is not None or os.environ.get("EXP002_R2_FORCE_CPU_TENSOR", "0") == "1"
            with timer._diag_span():
                out, prod_id = frozen_bank.replay(
                    batch_id, pre_hash, req_hash, target_k=target_k, req_ids=req_ids, return_tensor=return_tensor
                )
            timer._fences["draft"] = "frozen7_replay_noop"
            timer.note_produced_drafts(out, req_ids, draft_ms=0.0, produced_id=prod_id)
            return out

        result_box: list[Any] = [None]
        prev_d = timer._spans.get("draft", 0.0)
        with timer.span("draft", output_getter=lambda: result_box[0], allow_host_materialized=True):
            out = orig_propose(*args, **kwargs)
            result_box[0] = out
        this_draft_ms = timer._spans.get("draft", 0.0) - prev_d
        prod_id = ""
        if frozen_bank is not None and frozen_bank.mode == "record" and not frozen_bank.disarmed:
            with timer._diag_span():
                prod_id = frozen_bank.record(batch_id, pre_hash, req_hash, out, req_ids)
        timer.note_produced_drafts(out, req_ids, draft_ms=this_draft_ms, produced_id=prod_id)
        return out

    runner._propose_draft_token_ids = _propose_wrapped

    execute, sample_tokens = runner.execute_model, runner.sample_tokens

    def execute_model(scheduler_output, *args, **kwargs):
        timer.begin_step()
        timer.note_scheduler_input(scheduler_output, runner)
        out = execute(scheduler_output, *args, **kwargs)
        if out is not None:
            consumed_h = timer._meta.get("consumed_draft_hash", "")
            parent_id = frozen_bank.parent_id_for_consumed_hash(consumed_h) if frozen_bank is not None else ""
            timer.note_output(out, draft_mode=draft_mode_label, consumed_parent_id=parent_id)
            timer.end_step()
        return out

    def sample_tokens_wrapper(*args, **kwargs):
        out = sample_tokens(*args, **kwargs)
        consumed_h = timer._meta.get("consumed_draft_hash", "")
        parent_id = frozen_bank.parent_id_for_consumed_hash(consumed_h) if frozen_bank is not None else ""
        timer.note_output(out, draft_mode=draft_mode_label, consumed_parent_id=parent_id)
        timer.end_step()
        return out

    runner.execute_model = execute_model
    runner.sample_tokens = sample_tokens_wrapper
    logger.info("Step timing on (%s, rank=%d, diag_off=%s): %s", draft_mode_label, rank, diag_off, timer.path)
    return timer
