#!/usr/bin/env python3
"""Chat-completions rollout client for Muse-Glimmer on vLLM Neuron.

Drop-in companion for OTel's `training/llm/scalarlm/utils.py::rollout`, but
speaks the OpenAI /v1/chat/completions endpoint with `n=G` grouped rollouts.
Returns the same generation-dict shape consumed by OTel's GRPO loop:
  text, finish_reason, completion_tokens, prompt_token_ids,
  completion_token_ids, old_logprobs, error  (+ reasoning/content fields).
"""
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor


def _post(api_url, path, payload, timeout=3600.0):
    req = urllib.request.Request(
        f"{api_url}{path}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def _messages(prompt):
    if isinstance(prompt, dict):
        if "messages" in prompt:
            return prompt["messages"]
        if "rendered" in prompt:
            return [{"role": "user", "content": prompt["rendered"]}]
        if "prompt" in prompt:
            return [{"role": "user", "content": prompt["prompt"]}]
    if isinstance(prompt, list):
        return prompt
    return [{"role": "user", "content": str(prompt)}]


def _parse_choice(choice, want_logprobs):
    msg = choice.get("message") or {}
    content = msg.get("content")
    reasoning = msg.get("reasoning")
    if reasoning is None:
        reasoning = msg.get("reasoning_content")
    lp = (choice.get("logprobs") or {}).get("content") if choice.get("logprobs") else None
    old_logprobs = None
    if want_logprobs:
        if lp and all(item.get("logprob") is not None for item in lp):
            old_logprobs = [item["logprob"] for item in lp]
    text = content if content is not None else ""
    return {
        "text": text,
        "reasoning": reasoning,
        "content": content,
        "finish_reason": choice.get("finish_reason"),
        "completion_tokens": None,  # filled by caller from usage
        "prompt_token_ids": choice.get("prompt_token_ids"),
        "completion_token_ids": choice.get("token_ids"),
        "old_logprobs": old_logprobs,
        "logprob_tokens": len(lp) if lp else 0,
        "error": None,
    }


def _one_n_request(api_url, model, prompt, g, max_tokens, temperature,
                   want_logprobs, top_logprobs, timeout):
    messages = _messages(prompt)
    payload = {
        "model": model,
        "messages": messages,
        "n": g,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 1.0,
    }
    if want_logprobs:
        payload.update(
            logprobs=True,
            top_logprobs=top_logprobs,
            return_token_ids=True,
        )
    else:
        payload["return_token_ids"] = True
    try:
        out = _post(api_url, "/v1/chat/completions", payload, timeout=timeout)
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, Exception) as e:
        body = ""
        if isinstance(e, urllib.error.HTTPError):
            try:
                body = e.read().decode(errors="replace")[:1000]
            except Exception:
                pass
        return [
            {
                "text": "",
                "reasoning": None,
                "content": None,
                "finish_reason": "error",
                "completion_tokens": 0,
                "prompt_token_ids": None,
                "completion_token_ids": None,
                "old_logprobs": None,
                "logprob_tokens": 0,
                "error": f"{e!r} {body}",
            }
            for _ in range(g)
        ]
    usage = out.get("usage") or {}
    prompt_ids = out.get("prompt_token_ids")
    choices = out.get("choices") or []
    # vLLM usage.completion_tokens is summed across choices for n>1.
    total_ct = usage.get("completion_tokens", 0)
    per_ct = total_ct // len(choices) if choices else 0
    gens = []
    for gi in range(g):
        if gi < len(choices):
            gen = _parse_choice(choices[gi], want_logprobs)
            gen["completion_tokens"] = len(gen["completion_token_ids"] or []) or per_ct
            if gen.get("prompt_token_ids") is None:
                gen["prompt_token_ids"] = prompt_ids
        else:
            gen = {
                "text": "",
                "reasoning": None,
                "content": None,
                "finish_reason": "error",
                "completion_tokens": 0,
                "prompt_token_ids": prompt_ids,
                "completion_token_ids": None,
                "old_logprobs": None,
                "logprob_tokens": 0,
                "error": f"missing choice index {gi}",
            }
        gens.append(gen)
    return gens


def _one_separate_request(api_url, model, prompt, seed, max_tokens, temperature,
                          want_logprobs, top_logprobs, timeout):
    payload = {
        "model": model,
        "messages": _messages(prompt),
        "n": 1,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 1.0,
        "seed": seed,
        "return_token_ids": True,
    }
    if want_logprobs:
        payload.update(logprobs=True, top_logprobs=top_logprobs)
    try:
        out = _post(api_url, "/v1/chat/completions", payload, timeout=timeout)
        choice = (out.get("choices") or [])[0]
        gen = _parse_choice(choice, want_logprobs)
        gen["completion_tokens"] = (out.get("usage") or {}).get("completion_tokens", 0)
        if gen.get("prompt_token_ids") is None:
            gen["prompt_token_ids"] = out.get("prompt_token_ids")
        return gen
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, Exception) as e:
        body = ""
        if isinstance(e, urllib.error.HTTPError):
            try:
                body = e.read().decode(errors="replace")[:1000]
            except Exception:
                pass
        return {
            "text": "",
            "reasoning": None,
            "content": None,
            "finish_reason": "error",
            "completion_tokens": 0,
            "prompt_token_ids": None,
            "completion_token_ids": None,
            "old_logprobs": None,
            "logprob_tokens": 0,
            "error": f"{e!r} {body}",
        }


def chat_rollout(
    api_url,
    model,
    prompts,
    G=8,
    max_tokens=256,
    seed_base=0,
    concurrency=1,
    want_logprobs=False,
    temperature=1.0,
    mode="n",
    top_logprobs=5,
    timeout=3600.0,
):
    """Run G completions per prompt over /v1/chat/completions.

    Args:
        prompts: list of prompts (string, messages list, or dict with messages/rendered/prompt)
        mode: "n" (one request per prompt with n=G) or "separate" (G concurrent requests, seeded)
        concurrency: in-flight prompts for mode="n", or in-flight requests for mode="separate"
    Returns:
        (gens, elapsed_s) where gens has len(prompts)*G entries in (prompt, group) order.
    """
    t0 = time.time()
    if mode == "n":
        def run_prompt(pi):
            gens = _one_n_request(
                api_url, model, prompts[pi], G, max_tokens, temperature,
                want_logprobs, top_logprobs, timeout,
            )
            for gi, gen in enumerate(gens):
                gen["prompt_index"] = pi
                gen["g_index"] = gi
            return gens

        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
            per_prompt = list(ex.map(run_prompt, range(len(prompts))))
        gens = [g for pg in per_prompt for g in pg]
    elif mode == "separate":
        jobs = [(pi, gi) for pi in range(len(prompts)) for gi in range(G)]

        def run_job(job):
            pi, gi = job
            gen = _one_separate_request(
                api_url, model, prompts[pi], seed_base + pi * 1000 + gi,
                max_tokens, temperature, want_logprobs, top_logprobs, timeout,
            )
            gen["prompt_index"] = pi
            gen["g_index"] = gi
            return gen

        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
            gens = list(ex.map(run_job, jobs))
    else:
        raise ValueError(f"unknown mode {mode!r} (use 'n' or 'separate')")
    return gens, time.time() - t0


def rollout_stats(gens, elapsed_s):
    ok = [g for g in gens if not g.get("error")]
    total_tokens = sum(g.get("completion_tokens") or 0 for g in gens)
    trunc = sum(1 for g in gens if g.get("finish_reason") == "length")
    return {
        "rollout_s": round(elapsed_s, 4),
        "completions": len(gens),
        "errors": len(gens) - len(ok),
        "error_rate": round((len(gens) - len(ok)) / max(1, len(gens)), 6),
        "truncated": trunc,
        "truncation_rate": round(trunc / max(1, len(gens)), 6),
        "completion_tokens": total_tokens,
        "tokens_per_s": round(total_tokens / elapsed_s, 4) if elapsed_s > 0 else None,
        "completions_with_old_logprobs": sum(1 for g in gens if g.get("old_logprobs") is not None),
    }
