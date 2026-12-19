#!/usr/bin/env python3
"""Smoke + sampling validation for Muse-Glimmer-30B on vLLM Neuron (TP4)."""
import json
import time
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:8000"
MODEL = "Muse-Glimmer-30B"

PROMPT = (
    "A customer on an AT&T Unlimited Premium PL plan is traveling in Canada and "
    "uses 12 GB of data in a billing cycle. Explain briefly what their data "
    "charges and throttling look like, and what they should do next."
)


def post(path, payload, timeout=900):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        BASE + path, data=data, headers={"Content-Type": "application/json"}
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode()), time.perf_counter() - t0
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")
        try:
            parsed = json.loads(body)
        except Exception:
            parsed = {"raw": body[:800]}
        return e.code, parsed, time.perf_counter() - t0


def summarize(out):
    out_choices = []
    for c in (out.get("choices") or []) if isinstance(out, dict) else []:
        m = c.get("message") or {}
        lp = c.get("logprobs")
        lp_items = []
        if isinstance(lp, dict):
            lp_items = lp.get("content") or []
        out_choices.append(
            {
                "finish_reason": c.get("finish_reason"),
                "content_len": len(m.get("content") or ""),
                "reasoning_len": len(m.get("reasoning") or ""),
                "content_head": (m.get("content") or "")[:160],
                "reasoning_head": (m.get("reasoning") or "")[:120],
                "has_logprobs": bool(lp_items),
                "logprob_tokens": len(lp_items),
                "logprob_none": sum(1 for x in lp_items if x.get("logprob") is None),
            }
        )
    return out_choices


def report(name, status, out, wall, extra=None):
    rec = {
        "check": name,
        "http": status,
        "wall_s": round(wall, 3),
        "usage": out.get("usage") if isinstance(out, dict) else None,
        "choices": summarize(out) if status == 200 else None,
        "error": None
        if status == 200
        else (out.get("error") if isinstance(out, dict) else str(out)),
    }
    if extra:
        rec.update(extra)
    print(json.dumps(rec), flush=True)
    return rec


def full_text(c):
    m = c.get("message") or {}
    return ((m.get("reasoning") or "") + "\n" + (m.get("content") or "")).strip()


def main():
    results = []

    # 1. greedy smoke
    st, out, wall = post(
        "/v1/chat/completions",
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": PROMPT}],
            "temperature": 0.0,
            "max_tokens": 64,
        },
    )
    results.append(report("greedy", st, out, wall))

    # 2. T=1.0 with logprobs
    st, out, wall = post(
        "/v1/chat/completions",
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": PROMPT}],
            "temperature": 1.0,
            "max_tokens": 64,
            "logprobs": True,
            "top_logprobs": 5,
        },
    )
    rec = report("t1_logprobs", st, out, wall)
    if st == 200 and out.get("choices"):
        lp = out["choices"][0].get("logprobs") or {}
        content = lp.get("content") or []
        rec["sample_logprob_keys"] = list(content[0].keys()) if content else None
        rec["all_have_logprob"] = bool(content) and all(
            x.get("logprob") is not None for x in content
        )
    results.append(rec)

    # 3. T=1.0 diversity (4 calls, no fixed seed)
    texts = []
    for i in range(4):
        st, out, wall = post(
            "/v1/chat/completions",
            {
                "model": MODEL,
                "messages": [{"role": "user", "content": PROMPT}],
                "temperature": 1.0,
                "max_tokens": 64,
            },
        )
        rec = report(f"t1_call_{i}", st, out, wall)
        if st == 200 and out.get("choices"):
            texts.append(full_text(out["choices"][0]))
        results.append(rec)
    print(json.dumps({"check": "diversity", "unique": len(set(texts)), "total": len(texts)}), flush=True)

    # 4. n=8 in one request with logprobs
    st, out, wall = post(
        "/v1/chat/completions",
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": PROMPT}],
            "temperature": 1.0,
            "n": 8,
            "max_tokens": 32,
            "logprobs": True,
            "top_logprobs": 5,
        },
    )
    rec = report("n8_logprobs", st, out, wall)
    if st == 200:
        choices = out.get("choices") or []
        contents = [full_text(c) for c in choices]
        rec["n_choices"] = len(choices)
        rec["unique_full"] = len(set(contents))
        rec["all_have_logprobs"] = all(
            bool((c.get("logprobs") or {}).get("content")) for c in choices
        )
        rec["logprob_len_per_choice"] = [
            len((c.get("logprobs") or {}).get("content") or []) for c in choices
        ]
    results.append(rec)

    print(json.dumps({"summary": results}), flush=True)


if __name__ == "__main__":
    main()
