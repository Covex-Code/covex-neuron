#!/usr/bin/env python3
"""Evaluate COVEX candidates against the predeclared Tier 1 / Tier 2 accuracy contract."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any
import urllib.request

import numpy as np

DEFAULT_MAX_ABS_LOGIT_GATE = 0.25
DEFAULT_MAX_MEAN_KL_GATE = 1e-3


def _softmax_top_probs(logit_map: dict[str, float]) -> dict[str, float]:
    if not logit_map:
        return {}
    max_l = max(logit_map.values())
    exps = {k: math.exp(v - max_l) for k, v in logit_map.items()}
    denom = sum(exps.values())
    return {k: v / denom for k, v in exps.items()}


def _kl_divergence(p: dict[str, float], q: dict[str, float], eps: float = 1e-12) -> float:
    keys = set(p) | set(q)
    total = 0.0
    for k in keys:
        pk = max(p.get(k, eps), eps)
        qk = max(q.get(k, eps), eps)
        total += pk * math.log(pk / qk)
    return max(0.0, total)


def evaluate_full_vocab_logits(
    stock_logits: Any,
    cand_logits: Any,
    stock_token_ids: list[int | str] | None = None,
    cand_token_ids: list[int | str] | None = None,
    *,
    max_abs_logit_gate: float = DEFAULT_MAX_ABS_LOGIT_GATE,
    max_mean_kl_gate: float = DEFAULT_MAX_MEAN_KL_GATE,
) -> dict[str, Any]:
    """Evaluate full-vocabulary FP32 raw logits against the Tier 1 / Tier 2 contract."""
    s = np.asarray(stock_logits, dtype=np.float64)
    c = np.asarray(cand_logits, dtype=np.float64)
    if s.ndim != 2 or c.ndim != 2 or s.shape != c.shape:
        raise ValueError(f"Expected matching 2D [N, V] logits arrays, got {s.shape} vs {c.shape}")
    n, v = s.shape
    if n == 0 or v < 2:
        raise ValueError(f"Expected non-empty logits with vocab >= 2, got shape {s.shape}")
    if not (np.all(np.isfinite(s)) and np.all(np.isfinite(c))):
        raise ValueError("Non-finite values encountered in full-vocab logits")

    if (stock_token_ids is None) != (cand_token_ids is None):
        raise ValueError("Pass both stock_token_ids and cand_token_ids, or neither")
    if stock_token_ids is not None and cand_token_ids is not None:
        if len(stock_token_ids) != n or len(cand_token_ids) != n:
            raise ValueError(
                f"Token ID counts ({len(stock_token_ids)}, {len(cand_token_ids)}) != N ({n})"
            )
        s_toks: list[int | str] = list(stock_token_ids)
        c_toks: list[int | str] = list(cand_token_ids)
    else:
        s_toks = [int(x) for x in np.argmax(s, axis=-1)]
        c_toks = [int(x) for x in np.argmax(c, axis=-1)]

    diff = s - c
    abs_diff = np.abs(diff)
    measured_eps = float(np.max(abs_diff))
    flat_sorted = np.sort(abs_diff.ravel())
    p99_diff = float(flat_sorted[min(flat_sorted.size - 1, int(0.99 * flat_sorted.size))])
    rmse = float(np.sqrt(np.mean(diff * diff)))

    s_max = np.max(s, axis=-1, keepdims=True)
    s_logp = s - (s_max + np.log(np.sum(np.exp(s - s_max), axis=-1, keepdims=True)))
    c_max = np.max(c, axis=-1, keepdims=True)
    c_logp = c - (c_max + np.log(np.sum(np.exp(c - c_max), axis=-1, keepdims=True)))

    kl_f_vec = np.maximum(0.0, np.sum(np.exp(s_logp) * (s_logp - c_logp), axis=-1))
    kl_r_vec = np.maximum(0.0, np.sum(np.exp(c_logp) * (c_logp - s_logp), axis=-1))
    mean_kl_f = float(np.mean(kl_f_vec))
    mean_kl_r = float(np.mean(kl_r_vec))

    top2 = np.partition(s, -2, axis=-1)[:, -2:]
    margins = np.abs(top2[:, 1] - top2[:, 0])

    exact_matches = 0
    flipped_steps: list[dict[str, Any]] = []
    for idx in range(n):
        if str(s_toks[idx]) == str(c_toks[idx]):
            exact_matches += 1
        else:
            flipped_steps.append(
                {
                    "step": idx,
                    "stock_token": s_toks[idx],
                    "cand_token": c_toks[idx],
                    "stock_top2_margin": float(margins[idx]),
                    "step_max_abs_diff": float(np.max(abs_diff[idx])),
                }
            )

    if not flipped_steps:
        return {
            "verdict": "TIER1_EXACT_PASS",
            "scope": "full_vocab_fp32_raw_logits",
            "vocab_size": v,
            "total_steps": n,
            "exact_matches": exact_matches,
            "exact_match_rate": 1.0,
            "flipped_count": 0,
            "max_abs_logit_diff": measured_eps,
            "p99_abs_logit_diff": p99_diff,
            "logit_rmse": rmse,
            "mean_kl_forward": mean_kl_f,
            "mean_kl_reverse": mean_kl_r,
        }

    tie_threshold = 2.0 * measured_eps
    near_tie_positions = int(np.sum(margins <= tie_threshold))
    illegal_flips = [f for f in flipped_steps if f["stock_top2_margin"] > tie_threshold]
    worst_flipped_margin = max(f["stock_top2_margin"] for f in flipped_steps)
    tier2_pass = (
        measured_eps <= max_abs_logit_gate
        and mean_kl_f <= max_mean_kl_gate
        and len(illegal_flips) == 0
    )
    return {
        "verdict": "TIER2_EQUIV_PASS" if tier2_pass else "FAIL",
        "scope": "full_vocab_fp32_raw_logits",
        "vocab_size": v,
        "total_steps": n,
        "exact_matches": exact_matches,
        "exact_match_rate": exact_matches / n,
        "flipped_count": len(flipped_steps),
        "max_abs_logit_diff": measured_eps,
        "p99_abs_logit_diff": p99_diff,
        "logit_rmse": rmse,
        "mean_kl_forward": mean_kl_f,
        "mean_kl_reverse": mean_kl_r,
        "tie_threshold_2eps": tie_threshold,
        "excluded_near_tie_positions": near_tie_positions,
        "margin_conditioned_illegal_flips": len(illegal_flips),
        "worst_flipped_margin": worst_flipped_margin,
        "illegal_flip_details": illegal_flips[:10],
        "gates": {
            "max_abs_logit_gate": max_abs_logit_gate,
            "max_mean_kl_gate": max_mean_kl_gate,
        },
    }


def evaluate_trace_pairs(
    stock_steps: list[dict[str, Any]],
    cand_steps: list[dict[str, Any]],
    *,
    vocab_size: int | None = None,
    max_abs_logit_gate: float = DEFAULT_MAX_ABS_LOGIT_GATE,
    max_mean_kl_gate: float = DEFAULT_MAX_MEAN_KL_GATE,
) -> dict[str, Any]:
    """Score aligned shared-prefix decoded/teacher-forced steps.

    Full-vocabulary dense dicts (matching ``vocab_size >= 2`` and identical keys across
    all steps) are evaluated via :func:`evaluate_full_vocab_logits`. Sparse top-k dicts
    can pass **Tier 1** (exact token parity) or fail early on observed violations, but
    can NEVER return ``TIER2_EQUIV_PASS``.
    """
    if len(stock_steps) != len(cand_steps) or not stock_steps:
        raise ValueError(f"Mismatched or empty step counts: {len(stock_steps)} vs {len(cand_steps)}")

    if vocab_size is not None and vocab_size >= 2:
        first_keys = sorted(str(k) for k in stock_steps[0].get("top_logits", {}))
        first_key_set = set(first_keys)
        if len(first_keys) == vocab_size and all(
            len(s.get("top_logits", {})) == vocab_size
            and set(str(k) for k in s.get("top_logits", {})) == first_key_set
            and set(str(k) for k in c.get("top_logits", {})) == first_key_set
            for s, c in zip(stock_steps, cand_steps)
        ):
            stock_mat = np.array(
                [[float(s["top_logits"][k]) for k in first_keys] for s in stock_steps],
                dtype=np.float64,
            )
            cand_mat = np.array(
                [[float(c["top_logits"][k]) for k in first_keys] for c in cand_steps],
                dtype=np.float64,
            )
            return evaluate_full_vocab_logits(
                stock_mat,
                cand_mat,
                stock_token_ids=[s["token_id"] for s in stock_steps],
                cand_token_ids=[c["token_id"] for c in cand_steps],
                max_abs_logit_gate=max_abs_logit_gate,
                max_mean_kl_gate=max_mean_kl_gate,
            )

    exact_matches = 0
    logit_diffs: list[float] = []
    kl_forward: list[float] = []
    margins: list[float] = []
    flipped_steps: list[dict[str, Any]] = []
    key_mismatch = False

    for idx, (s_step, c_step) in enumerate(zip(stock_steps, cand_steps)):
        s_tok_raw = s_step["token_id"]
        c_tok_raw = c_step["token_id"]
        is_match = str(s_tok_raw) == str(c_tok_raw)
        if is_match:
            exact_matches += 1

        s_logits = {str(k): float(v) for k, v in s_step.get("top_logits", {}).items()}
        c_logits = {str(k): float(v) for k, v in c_step.get("top_logits", {}).items()}
        if set(s_logits) != set(c_logits):
            key_mismatch = True
        common_keys = set(s_logits) & set(c_logits)
        step_max_diff = max((abs(s_logits[k] - c_logits[k]) for k in common_keys), default=0.0)
        for k in common_keys:
            logit_diffs.append(abs(s_logits[k] - c_logits[k]))

        ordered = sorted(s_logits.values(), reverse=True)
        margin = (ordered[0] - ordered[1]) if len(ordered) >= 2 else float("inf")
        margins.append(margin)

        if s_logits and c_logits:
            ps = _softmax_top_probs(s_logits)
            pc = _softmax_top_probs(c_logits)
            kl_forward.append(_kl_divergence(ps, pc))

        if not is_match:
            flipped_steps.append(
                {
                    "step": idx,
                    "stock_token": s_tok_raw,
                    "cand_token": c_tok_raw,
                    "stock_top2_margin": margin,
                    "common_max_abs_diff": step_max_diff,
                }
            )

    n = len(stock_steps)
    observed_eps = max(logit_diffs) if logit_diffs else 0.0
    observed_kl = sum(kl_forward) / len(kl_forward) if kl_forward else 0.0
    if not flipped_steps:
        return {
            "verdict": "TIER1_EXACT_PASS",
            "scope": "exact_tokens_only",
            "total_steps": n,
            "exact_matches": exact_matches,
            "exact_match_rate": 1.0,
            "flipped_count": 0,
            "observed_common_max_abs_diff": observed_eps,
            "observed_top_kl_forward": observed_kl,
        }

    tie_threshold = 2.0 * observed_eps
    illegal_flips = [f for f in flipped_steps if f["stock_top2_margin"] > tie_threshold]
    early_fail = (
        len(illegal_flips) > 0
        or observed_eps > max_abs_logit_gate
        or key_mismatch
    )
    return {
        "verdict": "FAIL" if early_fail else "INCONCLUSIVE_REQUIRES_FULL_VOCAB_TIER2",
        "scope": "sparse_top_k_cannot_prove_tier2",
        "note": (
            "Sparse top-k traces cannot verify full-vocabulary max|Δlogit| or KL; "
            "run --full-logits-npz with full-vocab FP32 raw_logits for Tier 2 sign-off."
        ),
        "total_steps": n,
        "exact_matches": exact_matches,
        "exact_match_rate": exact_matches / n,
        "flipped_count": len(flipped_steps),
        "key_mismatch_observed": key_mismatch,
        "observed_common_max_abs_diff": observed_eps,
        "observed_top_kl_forward": observed_kl,
        "observed_illegal_flips": len(illegal_flips),
        "illegal_flip_details": illegal_flips[:10],
    }


def evaluate_live_completions(
    stock_responses: list[dict[str, Any]],
    cand_responses: list[dict[str, Any]],
) -> dict[str, Any]:
    """Strict Tier 1 parity check over live OpenAI completion responses."""
    if len(stock_responses) != len(cand_responses) or not stock_responses:
        raise ValueError(
            f"Mismatched or empty response lists: {len(stock_responses)} vs {len(cand_responses)}"
        )

    mismatch_details: list[dict[str, Any]] = []
    exact_prompts = 0
    has_non_divergence_structural_fail = False

    for p_idx, (s_resp, c_resp) in enumerate(zip(stock_responses, cand_responses)):
        s_choice = s_resp["choices"][0]
        c_choice = c_resp["choices"][0]
        s_lp = s_choice.get("logprobs") or {}
        c_lp = c_choice.get("logprobs") or {}

        s_tokens = s_lp.get("token_ids") if s_lp.get("token_ids") is not None else s_lp.get("tokens")
        c_tokens = c_lp.get("token_ids") if c_lp.get("token_ids") is not None else c_lp.get("tokens")
        if s_tokens is None or c_tokens is None:
            raise ValueError(f"Prompt {p_idx}: response missing logprobs.tokens / token_ids")

        s_finish = s_choice.get("finish_reason")
        c_finish = c_choice.get("finish_reason")
        s_text = s_choice.get("text")
        c_text = c_choice.get("text")

        length_mismatch = (len(s_tokens) != len(c_tokens)) or len(s_tokens) == 0 or len(c_tokens) == 0
        finish_mismatch = s_finish != c_finish
        text_mismatch = (s_text is not None or c_text is not None) and (s_text != c_text)

        first_div_step = None
        for idx in range(min(len(s_tokens), len(c_tokens))):
            if str(s_tokens[idx]) != str(c_tokens[idx]):
                first_div_step = idx
                break

        if not (length_mismatch or finish_mismatch or text_mismatch or first_div_step is not None):
            exact_prompts += 1
            continue

        if (length_mismatch or finish_mismatch or text_mismatch) and first_div_step is None:
            has_non_divergence_structural_fail = True

        top_margin = None
        s_top_lps = s_lp.get("top_logprobs")
        if first_div_step is not None and isinstance(s_top_lps, list) and first_div_step < len(s_top_lps):
            vals = sorted((float(v) for v in (s_top_lps[first_div_step] or {}).values()), reverse=True)
            if len(vals) >= 2:
                top_margin = vals[0] - vals[1]

        mismatch_details.append(
            {
                "prompt_idx": p_idx,
                "length_mismatch": length_mismatch,
                "finish_reason_mismatch": finish_mismatch,
                "text_mismatch": text_mismatch,
                "first_token_mismatch_step": first_div_step,
                "stock_token": s_tokens[first_div_step] if first_div_step is not None else None,
                "cand_token": c_tokens[first_div_step] if first_div_step is not None else None,
                "stock_len": len(s_tokens),
                "cand_len": len(c_tokens),
                "stock_finish_reason": s_finish,
                "cand_finish_reason": c_finish,
                "stock_top_logprob_margin": top_margin,
            }
        )

    total = len(stock_responses)
    if not mismatch_details:
        return {
            "verdict": "TIER1_EXACT_PASS",
            "scope": "live_exact_parity",
            "total_prompts": total,
            "exact_prompts": exact_prompts,
            "mismatch_count": 0,
        }

    verdict = "FAIL" if has_non_divergence_structural_fail else "TIER1_FAIL_REQUIRES_FULL_VOCAB_TIER2"
    return {
        "verdict": verdict,
        "scope": "live_exact_parity",
        "note": (
            "Live endpoint mode checks Tier 1 exact parity (actual generated tokens, lengths, "
            "text, and finish_reason). Formal Tier 2 equivalence requires --full-logits-npz "
            "with shared-prefix FP32 raw_logits."
        ),
        "total_prompts": total,
        "exact_prompts": exact_prompts,
        "mismatch_count": len(mismatch_details),
        "mismatch_details": mismatch_details[:20],
    }


def _query_completion(
    base_url: str,
    model: str,
    prompt: str | list[int],
    max_tokens: int,
    top_logprobs: int,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/completions"
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "logprobs": top_logprobs,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--full-logits-npz",
        type=Path,
        help="Official Tier 2 NPZ with stock_logits [N, V], cand_logits [N, V], optional token_ids",
    )
    group.add_argument(
        "--traces-json",
        type=Path,
        help="Offline JSON with {'stock': [...], 'cand': [...]} (use --vocab-size for dense traces)",
    )
    group.add_argument("--stock-url", help="Base URL of stock OpenAI-compatible server (Tier 1 check)")
    parser.add_argument("--cand-url", help="Base URL of candidate server (required with --stock-url)")
    parser.add_argument("--vocab-size", type=int, help="Expected vocabulary size for dense --traces-json")
    parser.add_argument("--model", default="m")
    parser.add_argument("--prompts-json", type=Path, help="JSON list of prompts for live comparison")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--top-logprobs", type=int, default=5)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    if args.full_logits_npz:
        with np.load(args.full_logits_npz) as npz:
            s_ids = npz["stock_token_ids"].tolist() if "stock_token_ids" in npz else None
            c_ids = npz["cand_token_ids"].tolist() if "cand_token_ids" in npz else None
            verdict = evaluate_full_vocab_logits(npz["stock_logits"], npz["cand_logits"], s_ids, c_ids)
    elif args.traces_json:
        data = json.loads(args.traces_json.read_text())
        verdict = evaluate_trace_pairs(data["stock"], data["cand"], vocab_size=args.vocab_size)
    else:
        if not args.cand_url or not args.prompts_json:
            raise ValueError("--cand-url and --prompts-json are required with --stock-url")
        prompts = json.loads(args.prompts_json.read_text())
        stock_resps = [
            _query_completion(args.stock_url, args.model, p, args.max_tokens, args.top_logprobs)
            for p in prompts
        ]
        cand_resps = [
            _query_completion(args.cand_url, args.model, p, args.max_tokens, args.top_logprobs)
            for p in prompts
        ]
        verdict = evaluate_live_completions(stock_resps, cand_resps)

    text = json.dumps(verdict, indent=2) + "\n"
    if args.out:
        args.out.write_text(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
