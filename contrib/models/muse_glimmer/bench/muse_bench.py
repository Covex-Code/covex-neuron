#!/usr/bin/env python3
"""Muse-Glimmer rollout benchmark over OpenAI-compatible vLLM Neuron endpoint.

Modes:
  n         one /v1/chat/completions request per prompt with n=G
  separate  G separate /v1/chat/completions requests per prompt (OTel style)

Reports throughput, per-request latency/tok-s (median/P90), TTFT, error and
truncation rates, and tokens-per-dollar using the Trainium hourly rate.
"""
import argparse
import json
import statistics
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor


def _pct(vals, p):
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def _stats(vals):
    if not vals:
        return {"n": 0, "mean": None, "median": None, "p90": None, "min": None, "max": None}
    return {
        "n": len(vals),
        "mean": round(statistics.fmean(vals), 4),
        "median": round(statistics.median(vals), 4),
        "p90": round(_pct(vals, 90), 4),
        "min": round(min(vals), 4),
        "max": round(max(vals), 4),
    }


def post(url, payload, timeout=3600):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode()), time.perf_counter() - t0
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")
        try:
            body = json.loads(body)
        except Exception:
            body = {"raw": body[:800]}
        return e.code, body, time.perf_counter() - t0
    except Exception as e:
        return -1, {"error": repr(e)}, time.perf_counter() - t0


def wait_models(base, timeout=3600, interval=5):
    url = f"{base}/v1/models"
    t0 = time.time()
    last = None
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url, timeout=10) as r:
                if r.status == 200:
                    return json.loads(r.read().decode())
        except Exception as e:
            last = repr(e)
        time.sleep(interval)
    raise TimeoutError(f"server not ready after {timeout}s: {last}")


def parse_choice(c):
    m = c.get("message") or {}
    lp = c.get("logprobs") or {}
    lp_content = lp.get("content") if isinstance(lp, dict) else None
    return {
        "index": c.get("index"),
        "finish_reason": c.get("finish_reason"),
        "content": m.get("content"),
        "reasoning": m.get("reasoning") if m.get("reasoning") is not None else m.get("reasoning_content"),
        "content_len": len(m.get("content") or ""),
        "reasoning_len": len(m.get("reasoning") or m.get("reasoning_content") or ""),
        "token_ids": c.get("token_ids"),
        "prompt_token_ids": c.get("prompt_token_ids"),
        "logprobs_count": len(lp_content) if lp_content else 0,
        "logprobs_all_present": bool(lp_content)
        and all(x.get("logprob") is not None for x in lp_content),
    }


def request_chat(base, model, messages, n, max_tokens, temperature, logprobs):
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "n": n,
        "max_tokens": max_tokens,
    }
    if logprobs:
        payload.update(logprobs=True, top_logprobs=5, return_token_ids=True)
    st, out, wall = post(f"{base}/v1/chat/completions", payload)
    rec = {
        "http": st,
        "wall_s": round(wall, 4),
        "prompt_tokens": None,
        "completion_tokens": 0,
        "choices": [],
        "error": None,
        "logprobs_ok": None,
    }
    if st == 200:
        usage = out.get("usage") or {}
        rec["prompt_tokens"] = usage.get("prompt_tokens", 0)
        rec["completion_tokens"] = usage.get("completion_tokens", 0)
        rec["total_tokens"] = usage.get("total_tokens")
        rec["choices"] = [parse_choice(c) for c in out.get("choices", [])]
        if logprobs:
            rec["logprobs_ok"] = all(c["logprobs_all_present"] for c in rec["choices"])
    else:
        rec["error"] = out if isinstance(out, dict) else str(out)
    rec["completion_tokens_per_s"] = (
        round(rec["completion_tokens"] / wall, 4) if wall > 0 else None
    )
    return rec


def request_stream_ttft(base, model, messages, max_tokens, temperature):
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first = None
    first_any = None
    chunks = 0
    completion_tokens = 0
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            for raw in r:
                line = raw.decode().strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                try:
                    obj = json.loads(body)
                except Exception:
                    continue
                chunks += 1
                if first_any is None:
                    first_any = time.perf_counter() - t0
                for c in obj.get("choices") or []:
                    d = c.get("delta") or {}
                    txt = d.get("content") or d.get("reasoning") or d.get("reasoning_content")
                    if first is None and (txt or d.get("tool_calls") or d.get("token_ids")):
                        first = time.perf_counter() - t0
                u = obj.get("usage")
                if u:
                    completion_tokens = u.get("completion_tokens", completion_tokens)
        total = time.perf_counter() - t0
        return {
            "http": 200,
            "ttft_s": first,
            "ttft_any_chunk_s": first_any,
            "total_s": total,
            "chunks": chunks,
            "completion_tokens": completion_tokens,
            "itl_s": (
                (total - first) / max(1, completion_tokens - 1)
                if first is not None and completion_tokens > 1
                else None
            ),
        }
    except Exception as e:
        return {"http": -1, "error": repr(e), "ttft_s": None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="Muse-Glimmer-30B")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--mode", choices=["n", "separate"], default="n")
    ap.add_argument("--g", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--logprobs", action="store_true")
    ap.add_argument("--seed-base", type=int, default=0)
    ap.add_argument("--ttft-samples", type=int, default=0)
    ap.add_argument("--hourly-rate", type=float, default=13.9728)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    prompts = json.load(open(args.prompts))
    if isinstance(prompts, dict):
        prompts = prompts.get("prompts", prompts)
    prompts = [p if isinstance(p, str) else p.get("prompt", p.get("content", "")) for p in prompts]

    print("waiting for server ...", flush=True)
    models = wait_models(args.base)
    print("models:", [m.get("id") for m in models.get("data", [])], flush=True)

    t_start = time.perf_counter()
    results = []

    if args.mode == "n":
        def run_prompt(i):
            rec = request_chat(
                args.base,
                args.model,
                [{"role": "user", "content": prompts[i]}],
                args.g,
                args.max_tokens,
                args.temperature,
                args.logprobs,
            )
            rec["prompt_index"] = i
            return rec

        with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
            results = list(ex.map(run_prompt, range(len(prompts))))
    else:
        jobs = [(i, j) for i in range(len(prompts)) for j in range(args.g)]

        def run_job(job):
            i, j = job
            rec = request_chat(
                args.base,
                args.model,
                [{"role": "user", "content": prompts[i]}],
                1,
                args.max_tokens,
                args.temperature,
                args.logprobs,
            )
            rec["prompt_index"] = i
            rec["g_index"] = j
            return rec

        with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
            results = list(ex.map(run_job, jobs))

    makespan = time.perf_counter() - t_start
    requests = results
    ok = [r for r in requests if r["http"] == 200]
    failed = [r for r in requests if r["http"] != 200]
    all_choices = [c for r in ok for c in r["choices"]]
    completion_tokens = sum(r["completion_tokens"] for r in ok)
    prompt_tokens = sum((r.get("prompt_tokens") or 0) for r in ok)
    trunc = sum(1 for c in all_choices if c.get("finish_reason") == "length")
    logprob_checked = [r for r in ok if r.get("logprobs_ok") is not None]

    summary = {
        "mode": args.mode,
        "g": args.g,
        "prompts": len(prompts),
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "concurrency": args.concurrency,
        "logprobs": args.logprobs,
        "requests": len(requests),
        "successful_requests": len(ok),
        "failed_requests": len(failed),
        "error_rate": round(len(failed) / max(1, len(requests)), 6),
        "choices": len(all_choices),
        "truncated_choices": trunc,
        "truncation_rate": round(trunc / max(1, len(all_choices)), 6),
        "completion_tokens": completion_tokens,
        "prompt_tokens": prompt_tokens,
        "makespan_s": round(makespan, 4),
        "throughput_completion_tokens_per_s": round(completion_tokens / makespan, 4)
        if makespan > 0
        else None,
        "throughput_total_tokens_per_s": round((completion_tokens + prompt_tokens) / makespan, 4)
        if makespan > 0
        else None,
        "tokens_per_dollar_completion": round(
            completion_tokens / ((makespan / 3600.0) * args.hourly_rate), 2
        )
        if makespan > 0
        else None,
        "tokens_per_dollar_total": round(
            (completion_tokens + prompt_tokens) / ((makespan / 3600.0) * args.hourly_rate), 2
        )
        if makespan > 0
        else None,
        "hourly_rate_usd": args.hourly_rate,
        "request_wall_s": _stats([r["wall_s"] for r in ok]),
        "request_tok_s": _stats(
            [r["completion_tokens_per_s"] for r in ok if r.get("completion_tokens_per_s") is not None]
        ),
        "choice_content_len": _stats([c["content_len"] for c in all_choices]),
        "choice_reasoning_len": _stats([c["reasoning_len"] for c in all_choices]),
        "logprobs_checked_requests": len(logprob_checked),
        "logprobs_ok_requests": sum(1 for r in logprob_checked if r["logprobs_ok"]),
    }
    if args.ttft_samples > 0:
        ttfts = []
        for i in range(args.ttft_samples):
            t = request_stream_ttft(
                args.base,
                args.model,
                [{"role": "user", "content": prompts[i % len(prompts)]}],
                min(64, args.max_tokens),
                args.temperature,
            )
            t["sample"] = i
            ttfts.append(t)
        summary["ttft_samples"] = ttfts
        summary["ttft_s"] = _stats([t["ttft_s"] for t in ttfts if t.get("ttft_s") is not None])
        summary["itl_s"] = _stats([t["itl_s"] for t in ttfts if t.get("itl_s") is not None])

    print(json.dumps(summary, indent=2), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"summary": summary, "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
