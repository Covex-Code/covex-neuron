"""Score one AgentX run (agentx-harness's AIPerf artifact directory) with InferenceX's AgentX metric definitions.

    python3 -I benchmarks/agentx/score.py ARTIFACT_DIR [--chips 16] [--price NAME=USD_PER_CHIP_HOUR ...] [--label L] [--markdown-pr [--baseline-dir BASE_DIR]]

A restatement of InferenceX's scoring (SemiAnalysisAI/InferenceX, inferencex-e2e/infx/results/agentic:
artifacts.load_records_with_accounting, request_metrics.compute_latency_stats / compute_throughput_stats,
common.percentile), not its code. InferenceX's own code is the authority; this exists so a run can be scored without it,
and it gave the same numbers as the scores we published for the same artifacts.

- Records come from `profile_export.jsonl`. A record is dropped if its `metadata.benchmark_phase` is set and is not
  "profiling" (warmup), or if it carries an `error`; the rest are the profiled records. Request and error counts are
  reported both overall (`warmup_dropped`, `error_dropped`, `errors`), split by phase (`profiling_requests_ok`,
  `profiling_requests_error`, `warmup_requests_ok`, `warmup_requests_error`, `profiling_errors`, `warmup_errors`), and
  flagged when `metadata.benchmark_phase` is missing or unrecognized (`unknown_phase_requests_ok`,
  `unknown_phase_requests_error`, `unknown_phases`).
- duration = the last profiled request's end - the first profiled request's start; requests per minute = profiled /
  duration x 60.
- Throughput = the profiled records' input_sequence_length (cached input included) and output_sequence_length summed, /
  duration; per chip = / --chips (pass `--chips 16` for a full 16-chip `trn2.48xlarge`; default 8 is half an instance).
- Time to first token, end-to-end latency and inter-token latency: per record, ms -> s, finite and > 0 only; their
  mean and linearly interpolated p50 / p75 / p90 / p95.
- Interactivity (tokens / s / user) at a statistic = 1 / that statistic of the inter-token latency, so P90
  interactivity = 1 / p90 ITL: the slow decile, the classic x axis of InferenceX's AgentX page.
- E2E normalized interactivity (InferenceX `request_metrics._e2e_normalized_interactivity_stats` &
  `published_metrics.x_axes["e2e_norm_intvty"]`, default P90 for AgentX): per record compute
  `e2el_per_osl = (request_latency_ms / 1000.0) / output_sequence_length` for finite positive values, then invert
  each latency statistic (`p90_e2e_norm_interactivity_tok_s_per_user = 1 / p90(e2el_per_osl)`). This includes TTFT
  and queue wait before the first token.
- Tokens per dollar (millions) at each --price = total tokens / s / chip x 3,600 / price per chip-hour / 10^6, with
  the defaults of benchmarks/prices.py (SemiAnalysis's $0.58 and AWS's Capacity Block $2.235 per chip-hour).

Prints one JSON object (or one 8-column PR table row with `--markdown-pr`).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from prices import DEFAULT_PRICES, parse_price, positive_int, tokens_per_usd_millions  # after the path is set


def percentile(data: list[float], p: float) -> float:
    """Linear interpolation between closest ranks (numpy's default), as InferenceX's common.percentile."""
    if not data:
        return 0.0
    s = sorted(data)
    k = (len(s) - 1) * (p / 100)
    f = int(k)
    return s[f] if f + 1 >= len(s) else s[f] + (k - f) * (s[f + 1] - s[f])


def stats(v: list[float]) -> dict[str, float]:
    if not v:
        return {}
    return {"mean": statistics.mean(v), **{f"p{p}": percentile(v, p) for p in (50, 75, 90, 95)}}


def _metric(rec: dict, key: str):
    m = rec.get("metrics", {}).get(key)
    return m.get("value") if isinstance(m, dict) else m


def _seconds(recs: list[dict], key: str) -> list[float]:
    out = []
    for r in recs:
        raw = _metric(r, key)
        if isinstance(raw, bool):
            continue
        try:
            v = float(raw)
        except (TypeError, ValueError):
            continue
        if math.isfinite(v) and v > 0:
            out.append(v / 1000.0)
    return out


def _e2e_per_osl_seconds(recs: list[dict]) -> list[float]:
    """Per-record E2EL (seconds) / OSL (tokens), matching InferenceX `_e2e_normalized_interactivity_stats`."""
    out = []
    for r in recs:
        e2e_raw = _metric(r, "request_latency")
        osl_raw = _metric(r, "output_sequence_length")
        if isinstance(e2e_raw, bool) or isinstance(osl_raw, bool):
            continue
        try:
            e2e_ms = float(e2e_raw)
            osl = float(osl_raw)
        except (TypeError, ValueError):
            continue
        if math.isfinite(e2e_ms) and math.isfinite(osl) and e2e_ms > 0 and osl > 0:
            out.append(e2e_ms / 1000.0 / osl)
    return out


def _total(recs: list[dict], key: str) -> int:
    """The sum of a token count over the profiled records; a record without one is refused, not counted as 0 (that
    would understate the throughput with no sign)."""
    n = 0
    for r in recs:
        v = _metric(r, key)
        try:
            n += int(v)
        except (TypeError, ValueError, OverflowError):  # OverflowError: an infinite count (JSON's Infinity)
            raise SystemExit(f"a profiled record has no {key} ({v!r}): {json.dumps(r)[:200]}") from None
    return n


def load(artifact_dir: Path, *, strict_finalized: bool = False) -> tuple[list[dict], dict]:
    """The profiled records and the accounting of the dropped ones, split by benchmark phase."""
    recs: list[dict] = []
    acc: dict = {
        "total": 0,
        "profiling_requests_ok": 0,
        "profiling_requests_error": 0,
        "warmup_requests_ok": 0,
        "warmup_requests_error": 0,
        "unknown_phase_requests_ok": 0,
        "unknown_phase_requests_error": 0,
        "warmup_dropped": 0,
        "error_dropped": 0,
        "profiling_errors": {},
        "warmup_errors": {},
        "unknown_phases": {},
        "errors": {},
    }
    lines = (artifact_dir / "profile_export.jsonl").read_text().splitlines()
    records = [(i, ln) for i, ln in enumerate(lines, 1) if ln.strip()]  # the file's own line numbers, blanks skipped
    for i, ln in records:
        try:
            o = json.loads(ln)
        except ValueError:
            if not strict_finalized and i == records[-1][0]:  # a half-written last record of a file still being written
                continue
            raise SystemExit(f"profile_export.jsonl line {i} of {len(lines)} is not JSON: {ln[:120]!r}") from None
        acc["total"] += 1
        phase = o.get("metadata", {}).get("benchmark_phase")
        warm = phase is not None and phase != "profiling"
        err = o.get("error")
        if phase not in ("profiling", "warmup"):
            phase_key = "<missing>" if phase is None else str(phase)
            acc["unknown_phases"][phase_key] = acc["unknown_phases"].get(phase_key, 0) + 1
            if err:
                acc["unknown_phase_requests_error"] += 1
            else:
                acc["unknown_phase_requests_ok"] += 1
        kind = None
        if err:
            acc["error_dropped"] += 1
            kind = str(
                (err.get("type") or err.get("error_type") or err.get("code") or "unknown")
                if isinstance(err, dict)
                else str(err)[:40]
            )
            acc["errors"][kind] = acc["errors"].get(kind, 0) + 1
        if warm:
            acc["warmup_dropped"] += 1
            if err:
                acc["warmup_requests_error"] += 1
                acc["warmup_errors"][kind] = acc["warmup_errors"].get(kind, 0) + 1
            else:
                acc["warmup_requests_ok"] += 1
        elif err:
            acc["profiling_requests_error"] += 1
            acc["profiling_errors"][kind] = acc["profiling_errors"].get(kind, 0) + 1
        else:
            acc["profiling_requests_ok"] += 1
            recs.append(o)
    return recs, acc


def score(
    artifact_dir: Path,
    chips: int,
    prices: dict[str, float],
    label: str | None = None,
    *,
    strict_finalized: bool = False,
    include_unrounded: bool = False,
) -> dict:
    recs, acc = load(artifact_dir, strict_finalized=strict_finalized)
    if not recs:
        raise SystemExit(f"{artifact_dir}: no profiled records")
    starts = [
        int(r["metadata"]["request_start_ns"])
        for r in recs
        if r.get("metadata", {}).get("request_start_ns") is not None
    ]
    ends = [
        int(r["metadata"]["request_end_ns"])
        for r in recs
        if r.get("metadata", {}).get("request_end_ns") is not None
    ]
    if not starts or not ends or max(ends) <= min(starts):
        raise SystemExit(f"{artifact_dir}: profiled records lack valid request_start_ns/request_end_ns window")
    dur = (max(ends) - min(starts)) / 1e9
    events: list[tuple[int, int]] = []
    for r in recs:
        md = r.get("metadata") or {}
        rs, re_ns = md.get("request_start_ns"), md.get("request_end_ns")
        if rs is not None and re_ns is not None:
            events.append((int(rs), 1))
            events.append((int(re_ns), -1))
    events.sort(key=lambda x: (x[0], x[1]))
    in_flight = peak_in_flight = 0
    for _, delta in events:
        in_flight += delta
        if in_flight > peak_in_flight:
            peak_in_flight = in_flight
    isl, osl = _total(recs, "input_sequence_length"), _total(recs, "output_sequence_length")
    ttft_vals = _seconds(recs, "time_to_first_token")
    e2e_vals = _seconds(recs, "request_latency")
    itl_vals = _seconds(recs, "inter_token_latency")
    e2e_per_osl_vals = _e2e_per_osl_seconds(recs)
    multi_tok_reqs = sum(1 for r in recs if int(_metric(r, "output_sequence_length") or 0) >= 2)
    ttft = stats(ttft_vals)
    e2e = stats(e2e_vals)
    itl = stats(itl_vals)
    intv = {k: 1.0 / v for k, v in itl.items() if v > 0}
    e2e_per_osl = stats(e2e_per_osl_vals)
    e2e_norm_intv = {k: 1.0 / v for k, v in e2e_per_osl.items() if v > 0}
    tps_chip = (isl + osl) / dur / chips
    out = {
        "label": label or artifact_dir.name,
        "chips": chips,
        "profiled": len(recs),
        **acc,
        "duration_s": round(dur, 1),
        "peak_concurrent_requests": peak_in_flight,
        "requests_per_min": round(len(recs) / dur * 60, 3),
        "input_tok_s": round(isl / dur, 1),
        "output_tok_s": round(osl / dur, 2),
        "total_tok_s_per_chip": round(tps_chip, 1),
        "output_tok_s_per_chip": round(osl / dur / chips, 3),
        "p90_interactivity_tok_s_per_user": round(intv.get("p90", 0.0), 3),
        "mean_interactivity_tok_s_per_user": round(intv.get("mean", 0.0), 2),
        "p90_e2e_norm_interactivity_tok_s_per_user": round(e2e_norm_intv.get("p90", 0.0), 3),
        "p50_e2e_norm_interactivity_tok_s_per_user": round(e2e_norm_intv.get("p50", 0.0), 3),
        "mean_e2e_norm_interactivity_tok_s_per_user": round(e2e_norm_intv.get("mean", 0.0), 3),
        "ttft_p50_s": round(ttft.get("p50", 0.0), 2),
        "ttft_p90_s": round(ttft.get("p90", 0.0), 2),
        "e2e_p50_s": round(e2e.get("p50", 0.0), 2),
        "e2e_p90_s": round(e2e.get("p90", 0.0), 2),
        "itl_p50_ms": round(itl.get("p50", 0.0) * 1000, 2),
        "itl_p90_ms": round(itl.get("p90", 0.0) * 1000, 3),
        "mean_input_tokens": round(isl / len(recs)),
        "mean_output_tokens": round(osl / len(recs)),
        "price_usd_per_chip_hour": prices,
        "total_tokens_per_usd_millions": tokens_per_usd_millions(tps_chip, prices),
        "latency_sample_counts": {
            "time_to_first_token": len(ttft_vals),
            "request_latency": len(e2e_vals),
            "inter_token_latency": len(itl_vals),
            "e2e_per_osl": len(e2e_per_osl_vals),
            "multi_token_requests": multi_tok_reqs,
        },
    }
    if include_unrounded:
        out["_unrounded"] = {
            "p90_interactivity_tok_s_per_user": float(intv.get("p90", 0.0)),
            "p90_e2e_norm_interactivity_tok_s_per_user": float(e2e_norm_intv.get("p90", 0.0)),
            "total_tok_s_per_chip": float(tps_chip),
            "output_tok_s_per_chip": float(osl / dur / chips),
            "ttft_p90_s": float(ttft.get("p90", 0.0)),
            "e2e_p90_s": float(e2e.get("p90", 0.0)),
        }
    return out


def format_pr_markdown_row(result: dict, baseline: dict | None = None, *, label: str | None = None) -> str:
    """Format a scored result (or paired base -> PR) into the 8-column `### Ergo AgentX` PR table row."""
    point = str(label or result.get("label") or "").upper()
    if baseline is None:
        return (
            f"| {point} "
            f"| {result['p90_interactivity_tok_s_per_user']} "
            f"| {result['total_tok_s_per_chip']} "
            f"| {result['output_tok_s_per_chip']} "
            f"| {result['ttft_p90_s']} "
            f"| {result['e2e_p90_s']} "
            f"| {result['duration_s']}s / {result['profiling_requests_ok']} "
            f"| {result['profiling_requests_error']} / {result['warmup_requests_error']} |"
        )
    return (
        f"| {point} "
        f"| {baseline['p90_interactivity_tok_s_per_user']} -> {result['p90_interactivity_tok_s_per_user']} "
        f"| {baseline['total_tok_s_per_chip']} -> {result['total_tok_s_per_chip']} "
        f"| {baseline['output_tok_s_per_chip']} -> {result['output_tok_s_per_chip']} "
        f"| {baseline['ttft_p90_s']} -> {result['ttft_p90_s']} "
        f"| {baseline['e2e_p90_s']} -> {result['e2e_p90_s']} "
        f"| {result['duration_s']}s / {result['profiling_requests_ok']} "
        f"| {result['profiling_requests_error']} / {result['warmup_requests_error']} |"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    ap.add_argument("artifact_dir", type=Path)
    ap.add_argument(
        "--chips",
        type=positive_int,
        default=8,
        help="chips behind the served endpoint (pass 16 for a full trn2.48xlarge; default 8 is half an instance)",
    )
    ap.add_argument("--price", type=parse_price, action="append", default=None, help="NAME=USD_PER_CHIP_HOUR (repeat)")
    ap.add_argument("--label", default=None)
    ap.add_argument(
        "--markdown-pr",
        action="store_true",
        help="print one 8-column `### Ergo AgentX (C1-C32)` Markdown PR table row instead of JSON",
    )
    ap.add_argument(
        "--baseline-dir",
        type=Path,
        default=None,
        help="optional same-instance baseline artifact directory for `base -> PR` formatting with --markdown-pr",
    )
    a = ap.parse_args(argv)
    if a.baseline_dir is not None and not a.markdown_pr:
        ap.error("--baseline-dir requires --markdown-pr")
    prices = dict(a.price) if a.price else dict(DEFAULT_PRICES)
    res = score(a.artifact_dir, a.chips, prices, a.label)
    if a.markdown_pr:
        base = score(a.baseline_dir, a.chips, prices, a.label) if a.baseline_dir is not None else None
        print(format_pr_markdown_row(res, base, label=a.label))
        return 0
    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
