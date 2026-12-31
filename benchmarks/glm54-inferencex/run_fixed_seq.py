#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fixed-sequence serving runner for GLM-5.4 (InferenceX ``fixed-seq-len``).

Measures TTFT / ITL / E2E against any OpenAI-compatible endpoint for the two
InferenceX PR-sweep shapes (``1024/1024`` and ``8192/1024``) across a doubling
concurrency sweep, then scores them with the InferenceX fixed-seq metrics
(P50/P90/P99 TTFT, P90 interactivity, output/total tok/s/chip, tokens/$).

This is the Trainium2 client-side of InferenceX ``fixed-seq-len``; it does not
import InferenceX. It is not the AgentX harness (see ``run_agentx.py``).

Examples:
    # dry-run against the bundled mock server (no hardware)
    python3 -I benchmarks/glm54-inferencex/run_fixed_seq.py --mock
    # real C1..C16 sweep at 1024/1024 against a served GLM-5.4
    python3 -I benchmarks/glm54-inferencex/run_fixed_seq.py \\
        --base-url http://127.0.0.1:8000 --model glm-5.4 \\
        --isl 1024 --osl 1024 --conc-start 1 --conc-end 16 --chips 16 \\
        --output-dir /tmp/glm54-fixedseq-1024
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import DEFAULT_PRICES, interactivity, stats, tokens_per_usd


def _stream_completion(base_url, model, prompt_ids, max_tokens, timeout=7200):
    """One streaming /v1/completions request -> (ttft_s, itls_ms, e2e_s, n_out, n_prompt, err)."""
    url = base_url.rstrip("/") + "/v1/completions"
    payload = json.dumps({
        "model": model,
        "prompt": prompt_ids,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode()
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    ttft = None
    times = []
    n_prompt = len(prompt_ids)
    n_out = 0
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                body = line[len("data:"):].strip()
                if body == "[DONE]":
                    break
                try:
                    ev = json.loads(body)
                except json.JSONDecodeError:
                    continue
                if ev.get("usage"):
                    u = ev["usage"]
                    n_out = u.get("completion_tokens", n_out)
                    n_prompt = u.get("prompt_tokens", n_prompt)
                choices = ev.get("choices") or []
                if choices and (choices[0].get("text") or ""):
                    now = time.perf_counter() - t0
                    if ttft is None:
                        ttft = now
                    times.append(now)
        e2e = time.perf_counter() - t0
    except urllib.error.HTTPError as e:
        return None, [], time.perf_counter() - t0, 0, n_prompt, f"HTTP {e.code}"
    except Exception as e:  # noqa: BLE001
        return None, [], time.perf_counter() - t0, 0, n_prompt, f"{type(e).__name__}: {e}"
    itls = [(times[i] - times[i - 1]) * 1000.0 for i in range(1, len(times))]
    if ttft is None and times:
        ttft = times[0]
    return ttft, itls, e2e, n_out or len(times), n_prompt, None


def _run_wave(base_url, model, prompt, osl, wave):
    results = []
    threads = [threading.Thread(
        target=lambda r=results: r.append(_stream_completion(base_url, model, prompt, osl))
    ) for _ in range(wave)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results


def _run_point(base_url, model, isl, osl, conc, requests, duration_s, warmup):
    """Run `conc` concurrent fixed-shape requests; return (recs, errors, submitted, wall)."""
    prompt = [random.randint(0, 150000) for _ in range(isl)]
    recs = []
    errors = 0
    for _ in range(warmup):
        _stream_completion(base_url, model, prompt, osl, timeout=7200)

    submitted = 0
    start = time.perf_counter()
    if duration_s:
        end = start + duration_s
        while time.perf_counter() < end:
            for r in _run_wave(base_url, model, prompt, osl, conc):
                submitted += 1
                if r[-1]:
                    errors += 1
                else:
                    recs.append(r)
    else:
        remaining = requests
        while remaining > 0:
            wave = min(conc, remaining)
            for r in _run_wave(base_url, model, prompt, osl, wave):
                submitted += 1
                if r[-1]:
                    errors += 1
                else:
                    recs.append(r)
            remaining -= wave
    wall = time.perf_counter() - start
    return recs, errors, submitted, wall


def _summarize(recs, wall, chips, prices):
    ttft = stats([r[0] for r in recs if r[0] is not None])
    itl = []
    for r in recs:
        itl.extend(r[1])
    itl_s = stats(itl)
    e2e = stats([r[2] for r in recs])
    n_prompt = sum(r[4] for r in recs)
    n_out = sum(r[3] for r in recs)
    wall = max(1e-9, wall)
    out_tok_s_chip = n_out / wall / chips
    total_tok_s_chip = (n_prompt + n_out) / wall / chips
    return {
        "requests_ok": len(recs),
        "ttft_s": {k: round(v, 3) for k, v in ttft.items()},
        "itl_ms": {k: round(v, 3) for k, v in itl_s.items()},
        "interactivity_tok_s_user": {k: round(v, 3) for k, v in interactivity(itl_s).items()},
        "e2e_s": {k: round(v, 3) for k, v in e2e.items()},
        "input_tokens": n_prompt,
        "output_tokens": n_out,
        "output_tok_s_per_chip": round(out_tok_s_chip, 3),
        "total_tok_s_per_chip": round(total_tok_s_chip, 1),
        "tokens_per_usd_millions": tokens_per_usd(total_tok_s_chip, prices),
    }


def _render_md(summary):
    lines = [
        f"# Fixed-seq {summary['isl']}/{summary['osl']} — {summary['model']}",
        f"- chips={summary['chips']}, prices={summary['prices']}",
        "",
        "| conc | req ok | TTFT p50/p90/p99 (s) | ITL p50/p90 (ms) | P90 intv (tok/s/user) | E2E p50/p90 (s) | out tok/s/chip | total tok/s/chip |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for p in summary["points"]:
        t, i, e = p["ttft_s"], p["itl_ms"], p["e2e_s"]
        lines.append(
            f"| {p['concurrency']} | {p['requests_ok']}/{p['submitted']} | "
            f"{t['p50']}/{t['p90']}/{t['p99']} | {i['p50']}/{i['p90']} | "
            f"{p['interactivity_tok_s_user'].get('p90', 0)} | {e['p50']}/{e['p90']} | "
            f"{p['output_tok_s_per_chip']} | {p['total_tok_s_per_chip']} |"
        )
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8999")
    ap.add_argument("--model", default="mock-glm-5.4")
    ap.add_argument("--isl", type=int, default=1024)
    ap.add_argument("--osl", type=int, default=1024)
    ap.add_argument("--conc-start", type=int, default=1)
    ap.add_argument("--conc-end", type=int, default=16)
    ap.add_argument("--requests", type=int, default=8, help="requests per concurrency point (ignored with --duration)")
    ap.add_argument("--duration", type=float, default=0, help="seconds per concurrency point (overrides --requests)")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--chips", type=int, default=16)
    ap.add_argument("--price", action="append", default=[], help="NAME=USD_PER_CHIP_HOUR")
    ap.add_argument("--output-dir", default="/tmp/glm54-fixedseq")
    ap.add_argument("--mock", action="store_true", help="dry-run against the bundled mock server")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    proc = None
    if args.mock:
        proc = subprocess.Popen([
            sys.executable, "-I",
            str(Path(__file__).resolve().parent / "mock_openai_server.py"),
            "--port", "8999", "--ttft-ms", "40", "--itl-ms", "20",
        ])
        time.sleep(1.0)
        args.base_url = "http://127.0.0.1:8999"
        args.model = "mock-glm-5.4"
        args.isl, args.osl = 32, 16  # tiny for a fast dry-run

    prices = dict(DEFAULT_PRICES)
    for p in args.price:
        name, _, v = p.partition("=")
        try:
            prices[name] = float(v)
        except ValueError:
            ap.error(f"--price {p!r}: want NAME=USD_PER_CHIP_HOUR")
    random.seed(args.seed)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary = {"model": args.model, "isl": args.isl, "osl": args.osl, "chips": args.chips,
               "prices": prices, "points": []}

    conc = args.conc_start
    while conc <= args.conc_end:
        recs, errors, submitted, wall = _run_point(
            args.base_url, args.model, args.isl, args.osl, conc,
            args.requests, args.duration, args.warmup)
        point = _summarize(recs, wall, args.chips, prices)
        point["concurrency"] = conc
        point["errors"] = errors
        point["submitted"] = submitted
        summary["points"].append(point)
        print(json.dumps(point), flush=True)
        conc *= 2

    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    md = _render_md(summary)
    (out / "summary.md").write_text(md)
    print(md, flush=True)

    if proc is not None:
        proc.terminate()
    ok = bool(summary["points"]) and all(p["requests_ok"] > 0 and p["errors"] == 0 for p in summary["points"])
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
