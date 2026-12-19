#!/usr/bin/env python3
"""OTel ScalarLM-style probe: /v1/completions with seed + logprobs + token ids."""
import json
import time
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:8000"
MODEL = "Muse-Glimmer-30B"
PROMPT = "What is the capital of France? Answer in one word."


def post(path, payload, timeout=300):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode()), time.perf_counter() - t0
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")
        try:
            body = json.loads(body)
        except Exception:
            body = {"raw": body[:500]}
        return e.code, body, time.perf_counter() - t0


def one(seed):
    payload = {
        "model": MODEL,
        "prompt": PROMPT,
        "max_tokens": 16,
        "temperature": 1.0,
        "top_p": 1.0,
        "seed": seed,
        "logprobs": 0,
        "return_token_ids": True,
    }
    st, out, wall = post("/v1/completions", payload)
    rec = {"seed": seed, "http": st, "wall_s": round(wall, 3)}
    if st == 200:
        ch = out["choices"][0]
        lp = ch.get("logprobs") or {}
        tids = ch.get("token_ids")
        tl = lp.get("token_logprobs")
        rec.update(
            {
                "usage": out.get("usage"),
                "finish_reason": ch.get("finish_reason"),
                "text": ch.get("text", "")[:200],
                "has_prompt_token_ids": ch.get("prompt_token_ids") is not None,
                "prompt_token_ids_len": len(ch.get("prompt_token_ids") or []),
                "token_ids": tids,
                "token_ids_len": None if tids is None else len(tids),
                "logprob_keys": sorted(lp.keys()),
                "token_logprobs_len": None if tl is None else len(tl),
                "token_logprobs_head": (tl or [])[:5],
                "lengths_match": bool(
                    tids is not None and tl is not None and len(tids) == len(tl)
                ),
            }
        )
    else:
        rec["error"] = out
    return rec


def main():
    a = one(42)
    b = one(42)
    c = one(43)
    print(json.dumps(a), flush=True)
    print(json.dumps(b), flush=True)
    print(json.dumps(c), flush=True)
    print(
        json.dumps(
            {
                "same_seed_same_tokens": (
                    a.get("token_ids") is not None
                    and a.get("token_ids") == b.get("token_ids")
                ),
                "diff_seed_diff_tokens": (
                    a.get("token_ids") is not None
                    and a.get("token_ids") != c.get("token_ids")
                ),
                "otel_probe_ok": bool(
                    a.get("lengths_match")
                    and a.get("has_prompt_token_ids")
                    and a.get("token_ids") is not None
                ),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
