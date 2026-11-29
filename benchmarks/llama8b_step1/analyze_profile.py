#!/usr/bin/env python3
"""Analyze all NEFF graphs (prefill & decode) in a Neuron Explorer parquet session.

Safely handles mismatched attribution counts across tables, inspects DmaPacket
endpoint/type columns when available, separates session-level SDK counters from
per-graph intervals, and converts SDK *_percent fraction fields accurately.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
import pyarrow.parquet as pq

BYTES_COLS = ("hbm_read_bytes", "hbm_write_bytes", "spill_reload_bytes", "spill_save_bytes")
DMA_ENDPOINT_CANDIDATE_COLS = (
    "src_mem",
    "dst_mem",
    "src_memory",
    "dst_memory",
    "transfer_type",
    "dma_type",
    "packet_type",
    "engine",
)


def merge_intervals(intervals: np.ndarray) -> np.ndarray:
    """Merge possibly overlapping [start_ts, end_ts] intervals into disjoint sorted spans."""
    arr = np.asarray(intervals, dtype=np.int64).reshape(-1, 2)
    if not len(arr):
        return arr
    if (arr[:, 1] < arr[:, 0]).any():
        raise ValueError("Reversed profile interval encountered (end_ts < start_ts)")
    arr = arr[np.argsort(arr[:, 0], kind="stable")]
    ends = np.maximum.accumulate(arr[:, 1])
    starts = np.r_[True, arr[1:, 0] > ends[:-1]]
    return np.column_stack((arr[starts, 0], ends[np.r_[starts[1:], True]]))


def overlap_ns(spans: np.ndarray, start: int, end: int) -> int:
    """Total nanoseconds covered by disjoint sorted `spans` inside [start, end)."""
    if not len(spans) or end <= start:
        return 0
    first = spans[:, 1].searchsorted(start, side="right")
    last = spans[:, 0].searchsorted(end, side="left")
    if first >= last:
        return 0
    inside = spans[first:last]
    return int((np.minimum(inside[:, 1], end) - np.maximum(inside[:, 0], start)).sum())


def _table_intervals(table) -> np.ndarray:
    return np.column_stack([table[col].to_numpy() for col in ("start_ts", "end_ts")])


def _read_session_summary(folder: Path) -> dict[str, Any]:
    path = folder / "Summary.parquet"
    if not path.is_file():
        return {}
    rows = pq.read_table(path).to_pylist()
    if len(rows) != 1:
        return {"warning": f"Expected 1 Summary.parquet row, found {len(rows)}"}
    row = dict(rows[0])
    # AWS Explorer stores most *_percent fields as fractions in [0, 1].
    normalized = {}
    for k, v in row.items():
        if k.endswith("_percent") and isinstance(v, (int, float)) and 0.0 <= v <= 1.0:
            normalized[f"{k}_as_pct"] = round(v * 100.0, 4)
        normalized[k] = v
    return normalized


def _instruction_bytes_by_execution(folder: Path) -> dict[int, dict[str, int | None]]:
    compact = folder / "instruction_bytes_by_execution.parquet"
    raw = folder / "Instruction.parquet"
    if compact.is_file():
        table = pq.read_table(compact)
    elif raw.is_file():
        schema_names = set(pq.ParquetFile(raw).schema_arrow.names)
        cols = ["execution_index", *[c for c in BYTES_COLS if c in schema_names]]
        table = pq.read_table(raw, columns=cols)
        aggs = [(c, op) for c in BYTES_COLS if c in schema_names for op in ("sum", "count")]
        table = table.group_by("execution_index").aggregate(aggs)
    else:
        return {}

    out: dict[int, dict[str, int | None]] = {}
    for rec in table.to_pylist():
        idx = int(rec["execution_index"])
        out[idx] = {
            c: (int(rec[f"{c}_sum"]) if rec.get(f"{c}_count") else None)
            for c in BYTES_COLS
            if f"{c}_count" in rec
        }
    return out


def _dma_packet_spans(folder: Path) -> dict[str, Any]:
    compact = folder / "dma_packet_union.parquet"
    raw = folder / "DmaPacket.parquet"
    result: dict[str, Any] = {"all": None, "schema_columns": [], "breakdown_cols": {}}

    if compact.is_file():
        result["all"] = merge_intervals(_table_intervals(pq.read_table(compact)))
        return result
    if not raw.is_file():
        return result

    pf = pq.ParquetFile(raw, pre_buffer=False)
    schema_names = list(pf.schema_arrow.names)
    result["schema_columns"] = schema_names
    meta_cols = [c for c in DMA_ENDPOINT_CANDIDATE_COLS if c in schema_names]
    cols = ["start_ts", "end_ts", *meta_cols]

    all_pieces = []
    grouped_pieces: dict[tuple[str, str], list[np.ndarray]] = defaultdict(list)
    for batch in pf.iter_batches(batch_size=262144, columns=cols):
        ts = np.column_stack([batch["start_ts"].to_numpy(), batch["end_ts"].to_numpy()])
        if len(ts):
            all_pieces.append(merge_intervals(ts))
        for mcol in meta_cols:
            vals = batch[mcol].to_pylist()
            buckets: dict[str, list[int]] = defaultdict(list)
            for i, val in enumerate(vals):
                buckets[str(val)].append(i)
            for label, idxs in buckets.items():
                grouped_pieces[(mcol, label)].append(merge_intervals(ts[idxs]))

    if all_pieces:
        result["all"] = merge_intervals(np.concatenate(all_pieces))
    for (mcol, label), pieces in grouped_pieces.items():
        if len(result["breakdown_cols"].setdefault(mcol, {})) < 16:
            result["breakdown_cols"][mcol][label] = merge_intervals(np.concatenate(pieces))
    return result


def analyze_session(folder: Path) -> dict[str, Any]:
    """Produce per-NEFF timings, engine coverages, and byte counters for one session."""
    exec_rows = pq.read_table(folder / "ExecutionInfo.parquet").to_pylist()
    summary = _read_session_summary(folder)

    groups: dict[str, np.ndarray] = {}
    active_path = folder / "ActiveTime.parquet"
    if active_path.is_file():
        active = pq.read_table(active_path, columns=["start_ts", "end_ts", "engine"])
        engines = active["engine"].unique().to_pylist()
        for eng in engines:
            groups[f"engine:{eng}"] = merge_intervals(
                _table_intervals(active.filter(active["engine"].to_numpy() == eng))
            )

    dma_agg_path = folder / "DmaPacketAggregated.parquet"
    if dma_agg_path.is_file():
        groups["dma_aggregated"] = merge_intervals(
            _table_intervals(pq.read_table(dma_agg_path, columns=["start_ts", "end_ts"]))
        )

    dma_info = _dma_packet_spans(folder)
    if dma_info["all"] is not None:
        groups["dma_packets_all"] = dma_info["all"]
    for mcol, label_map in dma_info["breakdown_cols"].items():
        for label, spans in label_map.items():
            groups[f"dma_pkt_{mcol}={label}"] = spans

    cc_path = folder / "CcOp.parquet"
    cc_starts = np.array([], dtype=np.int64)
    if cc_path.is_file():
        cc = pq.read_table(cc_path, columns=["start_ts", "end_ts"])
        groups["collectives"] = merge_intervals(_table_intervals(cc))
        cc_starts = np.sort(cc["start_ts"].to_numpy())

    dma_key = "dma_packets_all" if "dma_packets_all" in groups else "dma_aggregated"
    local_parts = [
        groups[k]
        for k in ("engine:tensor", "engine:vector", "engine:scalar", "engine:gpsimd", dma_key)
        if k in groups
    ]
    local_busy = merge_intervals(np.concatenate(local_parts)) if local_parts else np.empty((0, 2), dtype=np.int64)
    if "collectives" in groups and len(local_busy):
        local_or_cc = merge_intervals(np.concatenate([local_busy, groups["collectives"]]))
    elif "collectives" in groups:
        local_or_cc = groups["collectives"]
    else:
        local_or_cc = local_busy

    all_engine_parts = [spans for k, spans in groups.items() if k.startswith("engine:") or k == dma_key or k == "collectives"]
    all_observed = merge_intervals(np.concatenate(all_engine_parts)) if all_engine_parts else np.empty((0, 2), dtype=np.int64)

    inst_bytes = _instruction_bytes_by_execution(folder)
    by_neff: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for row in sorted(exec_rows, key=lambda r: r["execution_start_ts"]):
        a, b = row["execution_start_ts"], row["execution_end_ts"]
        if a is None or b is None or a >= b:
            continue
        dur_ns = b - a
        wall_ms = {key: round(overlap_ns(spans, a, b) / 1e6, 6) for key, spans in groups.items()}
        lb_ns = overlap_ns(local_busy, a, b)
        loc_cc_ns = overlap_ns(local_or_cc, a, b)
        all_obs_ns = overlap_ns(all_observed, a, b)
        wall_ms["local_busy"] = round(lb_ns / 1e6, 6)
        wall_ms["total_active_local_or_cc"] = round(loc_cc_ns / 1e6, 6)
        wall_ms["collectives_outside_local_busy"] = round((loc_cc_ns - lb_ns) / 1e6, 6)
        wall_ms["outside_compute_dma_and_cc"] = round((dur_ns - loc_cc_ns) / 1e6, 6)
        wall_ms["outside_all_observed_engines"] = round((dur_ns - all_obs_ns) / 1e6, 6)
        cc_cnt = int(cc_starts.searchsorted(b) - cc_starts.searchsorted(a)) if len(cc_starts) else 0
        by_neff[row["neff_name"]].append(
            {
                "execution_index": int(row["execution_index"]),
                "duration_ms": round(dur_ns / 1e6, 6),
                "wall_ms": wall_ms,
                "collective_starts": cc_cnt,
                "instruction_bytes": inst_bytes.get(int(row["execution_index"]), {}),
            }
        )

    graphs_summary = []
    for neff_name, execs in sorted(by_neff.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        byte_medians = {}
        for col in BYTES_COLS:
            vals = [e["instruction_bytes"][col] for e in execs if e["instruction_bytes"].get(col) is not None]
            byte_medians[col] = {
                "median": median(vals) if vals else None,
                "min": min(vals) if vals else None,
                "max": max(vals) if vals else None,
                "executions_with_counter": len(vals),
            }
        wall_medians = {
            k: round(median(e["wall_ms"][k] for e in execs), 6)
            for k in execs[0]["wall_ms"]
        }
        graphs_summary.append(
            {
                "neff_name": neff_name,
                "executions": len(execs),
                "median_duration_ms": round(median(e["duration_ms"] for e in execs), 6),
                "min_duration_ms": round(min(e["duration_ms"] for e in execs), 6),
                "max_duration_ms": round(max(e["duration_ms"] for e in execs), 6),
                "median_collective_starts": median(e["collective_starts"] for e in execs),
                "median_wall_ms": wall_medians,
                "instruction_bytes_stats": byte_medians,
            }
        )

    return {
        "session_dir": str(folder),
        "total_executions": len(exec_rows),
        "unique_neffs": len(by_neff),
        "dma_packet_schema_columns": dma_info["schema_columns"],
        "notes": [
            "engine:sync from ActiveTime excludes semaphore waits per AWS Neuron Explorer schema.",
            "Session summary counters cover ALL NEFFs in the session (prefill + decode); compare medians only within matching attribution scopes.",
        ],
        "session_sdk_counters": summary,
        "graphs": graphs_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session_dir", type=Path, help="Directory containing Neuron Explorer parquet files")
    parser.add_argument("--out", type=Path, help="Optional JSON output file path")
    args = parser.parse_args()
    report = json.dumps(analyze_session(args.session_dir), indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(report)
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
