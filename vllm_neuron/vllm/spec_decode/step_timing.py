# SPDX-License-Identifier: Apache-2.0
"""Per-step time split and EXP-002 audit hooks of the Neuron model runner (off by default).

``VLLM_NEURON_SPEC_STEP_TIMING=<path prefix>`` makes every worker append one JSON line per
model step to ``<prefix>.rank<rank>.pid<pid>.jsonl`` (or ``<prefix>.<pid>.jsonl`` when rank
is unavailable). Unset or empty (the default), nothing is wrapped and the runner runs as
before.

Key guarantees (hardened per Codex Pre-Flight Review #2 / R002):
1. **Lite completion fence**: On Neuron Lite (``libtorchneuron.so``), ``torch.neuron.synchronize()``
   may not wait on ``Executor::execute`` ``NrtaFuture``. We therefore fence via a dependent
   1-element ``.cpu()`` read (``NeuronTensorImpl::Await()``) on the span's output tensor,
   raising loudly on fence failure when ``VLLM_NEURON_SPEC_STEP_TIMING_STRICT_FENCE=1``.
2. **Pre-verify state identity (no outcome selection)**: ``pre_verify_state_hash`` is hashed
   strictly from pre-verify inputs (ordered ``req_ids``, anchor token IDs, positions, and
   KV block-table/state digest) BEFORE ``_execute_model_forward`` runs. ``output_hash`` is
   recorded for diagnostics only and never used for paired selection.
3. **Observed graph geometry**: ``observed_graph_rows``, ``observed_padded_reqs``,
   ``observed_live_rows``, ``observed_input_shape``, and ``layout_conflict`` are captured
   directly inside ``_execute_model_forward`` from ``spec_decode_metadata.rows_layout`` and
   the actual ``input_ids`` tensor, separately from any inferred values.
4. **Separate consumed vs produced draft attribution**: ``consumed_draft_hash`` (from
   ``scheduler_output.scheduled_spec_decode_tokens``) is tracked separately from
   ``produced_draft_hash`` (generated after sampling for the NEXT step). ``consumed_draft_gen_ms``
   links the current verify step back to the exact prior proposal span that produced its drafts.
5. **Immutable frozen7 replay bank**: Keyed by ``(batch_id, pre_verify_state_hash, req_order_hash)``,
   validates width==7 on every source row, returns a CPU ``int32`` tensor matching sync mode's
   proposer contract, and disarms after ``VLLM_NEURON_EXP002_MAX_EVENTS`` events.
6. **Zero diagnostic overhead inside timed spans**: All hashing, host copies for diagnostics,
   and JSONL disk appends happen strictly outside timed ``t0..t1`` windows.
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


def _lite_completion_fence(output_obj: Any = None, strict: bool = False) -> str:
    """Block until Lite's async NEFF executor finishes producing ``output_obj``.

    Uses a 1-element dependent ``.cpu()`` copy (``NeuronTensorImpl::Await()``) whenever a
    non-CPU tensor is present, avoiding ``torch.neuron.synchronize()`` which can return early
    on ``libtorch_neuronx_lite``. Returns the fence method label used; raises on failure if
    ``strict=True``.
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
    # Fallback when running on CPU or no device tensor was returned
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
    - ``record`` mode (rank 0 only): validates width==7 for every row, rejects partial/warmup
      steps, and writes an immutable JSON bank atomically on each recorded event.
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
        self.last_consumed_parent_draft_id = ""
        self._consumed_parent_by_draft_hash: dict[str, str] = {}
        if mode == "replay":
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict) or "entries" not in data:
                raise ValueError(f"Invalid frozen7 bank format in {path}")
            self._bank = data["entries"]
            # Pre-index consumed draft hashes (K=3 and K=7) so verify steps resolve parent_id immediately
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
        # Register both full-7 and prefix-3 draft hashes for downstream consumed lookup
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

            # Sync-mode proposer returns a CPU int32 tensor (never a device tensor)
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
    ) -> None:
        self.path = path
        self._clock = clock
        self._custom_sync = sync
        self.rank = rank
        self.pid = os.getpid()
        self.strict_fence = strict_fence
        self._spans: dict[str, float] = {}
        self._fences: dict[str, str] = {}
        self._t_start: float | None = None
        self._t_prev_end: float | None = None
        self._gap_ms = 0.0
        self.kind = "other"
        self.steps = 0
        self._meta: dict[str, Any] = {}
        self._produced_draft_ms_by_hash: dict[str, float] = {}
        self._last_output_obj: Any = None
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)

    def _run_fence(self, output_obj: Any = None) -> str:
        if self._custom_sync is not None:
            self._custom_sync()
            return "custom_sync"
        return _lite_completion_fence(output_obj, strict=self.strict_fence)

    @contextmanager
    def span(self, name: str, output_getter: Callable[[], Any] | None = None):
        t0 = self._clock()
        try:
            yield
        finally:
            out_obj = output_getter() if output_getter is not None else None
            fence = self._run_fence(out_obj)
            dt_ms = (self._clock() - t0) * 1e3
            self._spans[name] = self._spans.get(name, 0.0) + dt_ms
            self._fences[name] = fence

    def begin_step(self) -> None:
        now = self._clock()
        self._gap_ms = 0.0 if self._t_prev_end is None else (now - self._t_prev_end) * 1e3
        self._t_start = now
        self._spans = {}
        self._fences = {}
        self.kind = "other"
        self._last_output_obj = None
        # Reset every per-step audit field so stale data can NEVER leak across steps
        self._meta = {
            "rank": self.rank,
            "pid": self.pid,
            "run_id": os.environ.get("EXP002_R2_RUN_ID", ""),
            "mode_tag": os.environ.get("EXP002_R2_MODE", ""),
            "batch_id": os.environ.get("EXP002_R2_BATCH_ID", ""),
            "pair_id": os.environ.get("EXP002_R2_PAIR_ID", ""),
            "repeat_id": os.environ.get("EXP002_R2_REPEAT_ID", ""),
            "event_id": os.environ.get("EXP002_R2_EVENT_ID", ""),
            "input_id": os.environ.get("EXP002_R2_INPUT_ID", ""),
            "kv_id": os.environ.get("EXP002_R2_KV_ID", ""),
            "rng_id": os.environ.get("EXP002_R2_RNG_ID", ""),
            "B": 0,
            "P_inferred": 0,
            "actual_k": 0,
            "min_k": 0,
            "valid_rows_inferred": 0,
            "graph_rows_inferred": 0,
            "observed_graph_rows": None,
            "observed_padded_reqs": None,
            "observed_live_rows": None,
            "observed_input_shape": None,
            "layout_conflict": False,
            "req_order_hash": "",
            "pre_verify_state_hash": "",
            "consumed_draft_hash": "",
            "consumed_draft_prefix3_hash": "",
            "consumed_draft_parent_id": "",
            "consumed_draft_gen_ms": None,
            "produced_draft_hash": "",
            "produced_draft_id": "",
            "committed_tokens": 0,
            "output_hash_diag": "",
            "draft_mode": "ondemand",
        }

    def note_scheduler_input(self, scheduler_output: Any, runner: Any) -> list[str]:
        """Record pre-step scheduler metadata (runs outside timed forward span)."""
        spec_toks = getattr(scheduler_output, "scheduled_spec_decode_tokens", None) or {}
        if spec_toks:
            self.kind = "verify"
            req_ids = list(spec_toks.keys())
            ks = [len(spec_toks[r]) for r in req_ids]
            valid_rows = sum(1 + k for k in ks)
            b_size = len(req_ids)
            actual_k = max(ks) if ks else 0
            min_k = min(ks) if ks else 0
            consumed_hash = _hash_canonical([[r, [int(t) for t in spec_toks[r]]] for r in req_ids])
            prefix3_hash = _hash_canonical([[r, [int(t) for t in spec_toks[r][:3]]] for r in req_ids])
            req_order_hash = _hash_canonical(req_ids)
        else:
            req_ids = list(getattr(getattr(runner, "input_batch", None), "req_ids", []) or [])
            if not req_ids:
                nst = getattr(scheduler_output, "num_scheduled_tokens", None)
                if isinstance(nst, dict):
                    req_ids = list(nst.keys())
            b_size = 0
            actual_k = 0
            min_k = 0
            valid_rows = int(getattr(scheduler_output, "total_num_scheduled_tokens", 0) or 0)
            consumed_hash = ""
            prefix3_hash = ""
            req_order_hash = _hash_canonical(req_ids) if req_ids else ""

        inp_batch = getattr(runner, "input_batch", None)
        p_inf = int(getattr(inp_batch, "padded_num_reqs", 0) or getattr(inp_batch, "num_reqs", 0) or b_size)
        g_inf = int(
            getattr(scheduler_output, "padded_total_num_scheduled_tokens", 0)
            or (p_inf * (actual_k + 1) if self.kind == "verify" else valid_rows)
        )
        # Pre-verify KV/request metadata if available from scheduler_output / input_batch
        num_comp = getattr(scheduler_output, "num_scheduled_tokens", None)
        pre_kv_tokens = (
            {r: int(num_comp.get(r, 0)) for r in req_ids}
            if isinstance(num_comp, dict) and req_ids
            else {}
        )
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
            consumed_draft_gen_ms=self._produced_draft_ms_by_hash.get(consumed_hash),
            _pre_kv_tokens_tmp=pre_kv_tokens,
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
        """Capture REAL observed graph geometry and pre-verify input state hash BEFORE forward."""
        obs_shape: list[int] | None = None
        obs_input_rows: int | None = None
        if input_ids is not None and hasattr(input_ids, "shape"):
            obs_shape = [int(d) for d in input_ids.shape]
            if len(obs_shape) == 1:
                obs_input_rows = obs_shape[0]
            elif len(obs_shape) >= 2:
                obs_input_rows = obs_shape[0] * obs_shape[1]

        rows_layout = getattr(spec_decode_metadata, "rows_layout", None) if spec_decode_metadata is not None else None
        obs_g_rows: int | None = None
        obs_p_reqs: int | None = None
        obs_live_rows: int | None = None
        conflict = False
        anchor_toks: list[int] = []
        anchor_pos: list[int] = []

        if rows_layout is not None:
            obs_g_rows = int(rows_layout.graph_rows)
            obs_p_reqs = int(rows_layout.padded_reqs)
            live_arr = getattr(rows_layout, "live", None)
            if live_arr is not None:
                obs_live_rows = int(sum(1 for x in (live_arr.tolist() if hasattr(live_arr, "tolist") else live_arr) if x))
            if obs_input_rows is not None and obs_input_rows != obs_g_rows:
                conflict = True
            # Extract pre-verify anchor token & position for each live request slot
            cu_s = getattr(rows_layout, "cu_sampled", None)
            num_d = getattr(rows_layout, "num_draft", None)
            if cu_s is not None and num_d is not None and input_ids is not None and hasattr(input_ids, "detach"):
                ids_cpu = input_ids.detach().cpu().reshape(-1).tolist()
                pos_cpu = positions.detach().cpu().reshape(-1).tolist() if (positions is not None and hasattr(positions, "detach")) else []
                cu_list = cu_s.tolist() if hasattr(cu_s, "tolist") else list(cu_s)
                nd_list = num_d.tolist() if hasattr(num_d, "tolist") else list(num_d)
                prev_end = 0
                for end_i, nd_i in zip(cu_list, nd_list):
                    if end_i > prev_end and prev_end < len(ids_cpu):
                        anchor_toks.append(int(ids_cpu[prev_end]))
                        if prev_end < len(pos_cpu):
                            anchor_pos.append(int(pos_cpu[prev_end]))
                    prev_end = int(end_i)
        elif obs_shape is not None:
            obs_g_rows = obs_input_rows
            obs_p_reqs = obs_shape[0] if len(obs_shape) >= 2 else self._meta.get("B", 0)
            obs_live_rows = self._meta.get("valid_rows_inferred")
            if input_ids is not None and hasattr(input_ids, "detach"):
                ids_cpu = input_ids.detach().cpu().tolist()
                if obs_shape and len(obs_shape) == 2:
                    anchor_toks = [int(row[0]) for row in ids_cpu]
                elif obs_shape and len(obs_shape) == 1 and ids_cpu:
                    anchor_toks = [int(ids_cpu[0])]
            if positions is not None and hasattr(positions, "detach"):
                pos_cpu = positions.detach().cpu().tolist()
                if isinstance(pos_cpu, list) and pos_cpu:
                    anchor_pos = [int(row[0]) for row in pos_cpu] if isinstance(pos_cpu[0], list) else [int(pos_cpu[0])]

        # Include block-table digest if present in attn_metadata (proves identical pre-verify KV layout)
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
            observed_graph_rows=obs_g_rows,
            observed_padded_reqs=obs_p_reqs,
            observed_live_rows=obs_live_rows,
            observed_input_shape=obs_shape,
            layout_conflict=conflict,
            pre_verify_state_hash=_hash_canonical(pre_state_obj),
        )

    def note_produced_drafts(self, draft_out: Any, req_ids: list[str], draft_ms: float, produced_id: str = "") -> None:
        """Record drafts produced AFTER sampling (for the NEXT verify step)."""
        drafts = _extract_token_lists(draft_out)
        if drafts and req_ids and len(drafts) == len(req_ids):
            dh = _hash_canonical([[r, row] for r, row in zip(req_ids, drafts)])
        elif drafts:
            dh = _hash_canonical(drafts)
        else:
            dh = ""
        if dh:
            self._produced_draft_ms_by_hash[dh] = round(draft_ms, 3)
        self._meta["produced_draft_hash"] = dh
        self._meta["produced_draft_id"] = produced_id or dh

    def note_output(self, out: Any, draft_mode: str = "ondemand", consumed_parent_id: str = "") -> None:
        """Record post-step committed token counts and diagnostic output hash (never for selection)."""
        self._last_output_obj = out
        sampled = _extract_token_lists(getattr(out, "sampled_token_ids", None))
        committed = sum(len(row) for row in sampled)
        self._meta.update(
            committed_tokens=committed,
            output_hash_diag=_hash_canonical(sampled) if sampled else "",
            draft_mode=draft_mode,
            consumed_draft_parent_id=consumed_parent_id,
        )

    def end_step(self) -> dict[str, Any] | None:
        if self._t_start is None:
            return None
        end_fence = self._run_fence(self._last_output_obj)
        end = self._clock()
        total = (end - self._t_start) * 1e3
        s = self._spans
        verify, sample, draft = s.get("verify", 0.0), s.get("sample", 0.0), s.get("draft", 0.0)
        clean_meta = {k: v for k, v in self._meta.items() if not k.startswith("_")}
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
            "fences": {**self._fences, "end": end_fence},
            **clean_meta,
        }
        self.steps += 1
        self._t_start, self._t_prev_end = None, end
        # Disk write strictly OUTSIDE timed t0..end window!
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
    timer = StepTimer(f"{prefix}.rank{rank}.pid{os.getpid()}.jsonl", rank=rank, strict_fence=strict_fence)
    _ACTIVE = timer

    frozen_path = os.environ.get("VLLM_NEURON_EXP002_FROZEN_DRAFTS_FILE", "").strip()
    frozen_mode = os.environ.get("VLLM_NEURON_EXP002_FROZEN_DRAFTS_MODE", "").strip().lower()
    max_events = int(os.environ.get("VLLM_NEURON_EXP002_MAX_EVENTS", "0") or 0)
    frozen_bank = _Frozen7DraftBank(frozen_path, frozen_mode, rank=rank, max_events=max_events) if frozen_path else None
    draft_mode_label = f"frozen7_{frozen_mode}" if frozen_bank is not None else "ondemand"

    orig_forward = runner._execute_model_forward

    def _forward_wrapped(*args, **kwargs):
        # Capture REAL observed graph geometry & pre-verify state hash BEFORE timed span starts!
        input_ids = kwargs.get("input_ids", args[0] if len(args) > 0 else None)
        positions = kwargs.get("positions", args[1] if len(args) > 1 else None)
        attn_md = kwargs.get("attn_metadata", args[3] if len(args) > 3 else None)
        spec_md = kwargs.get("spec_decode_metadata", args[4] if len(args) > 4 else None)
        timer.note_forward_inputs(input_ids, positions, attn_md, spec_md)
        result_box: list[Any] = [None]
        with timer.span("verify", output_getter=lambda: result_box[0]):
            res = orig_forward(*args, **kwargs)
            result_box[0] = res
        return res

    runner._execute_model_forward = _forward_wrapped

    orig_sample = runner._sample

    def _sample_wrapped(*args, **kwargs):
        result_box: list[Any] = [None]
        with timer.span("sample", output_getter=lambda: result_box[0]):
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
            # Bypass live drafter completely; return CPU int32 tensor matching sync proposer contract
            return_tensor = getattr(runner, "device", None) is not None or os.environ.get("EXP002_R2_FORCE_CPU_TENSOR", "0") == "1"
            out, prod_id = frozen_bank.replay(
                batch_id, pre_hash, req_hash, target_k=target_k, req_ids=req_ids, return_tensor=return_tensor
            )
            timer.note_produced_drafts(out, req_ids, draft_ms=0.0, produced_id=prod_id)
            return out

        result_box: list[Any] = [None]
        prev_d = timer._spans.get("draft", 0.0)
        with timer.span("draft", output_getter=lambda: result_box[0]):
            out = orig_propose(*args, **kwargs)
            result_box[0] = out
        this_draft_ms = timer._spans.get("draft", 0.0) - prev_d
        prod_id = ""
        if frozen_bank is not None and frozen_bank.mode == "record" and not frozen_bank.disarmed:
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
    logger.info("Step timing on (%s, rank=%d): %s", draft_mode_label, rank, timer.path)
    return timer
