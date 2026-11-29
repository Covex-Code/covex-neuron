# COVEX Predeclared Accuracy & Performance Acceptance Contract

This contract is committed prior to launching hardware experiments and **must not be loosened retroactively** based on observed benchmark outputs or failure counts.

## 1. Two Distinct Correctness Tiers

### Tier 1 — Exact Parity
- **Definition:** `0` greedy (`temperature=0`) token mismatches vs. pinned stock `vllm-neuron` (`e16d424`) across:
  - Fixed prompt suite (short prompts + long prompts spanning context boundaries up to `max_model_len`, including `128`, `1024`, `2048`, `4096`, `4097`, `8192`, `8193`, `12289`, `16384`, `16385` when within `max_model_len`).
  - All tested serving concurrencies (`c1`, `c8`, and `c16`/`c32` if reported).
- **Labeling Rule:** Only Tier 1 passing candidates may be described as **"exact greedy-token match"** or **"exact parity"**.

### Tier 2 — Predeclared Numerical-Equivalence Contract
Applies **only** when an explicit summation-order or fusion optimization fails Tier 1. Passing Tier 2 **must never** be labeled as exact parity or used to pass prior failed runs retroactively.

1. **Score Stage:** Compare **FP32 `raw_logits`** (`logprobs_mode="raw_logits"` in `vllm_neuron/vllm/worker/neuron_model_runner_v2.py`), **not** post-softmax logprobs alone.
2. **Teacher-Forced Shared-Prefix Logit Fidelity:** Across a fixed teacher-forced prompt suite (short + long up to `max_model_len`), report:
   - `max|Δlogit|`
   - `p99|Δlogit|`
   - Logit RMSE
   - Mean forward and reverse KL divergence $D_{\mathrm{KL}}(P_{\text{stock}} \| P_{\text{cand}})$
   - Gate: `max|Δlogit| <= 0.25` (with exact measured distribution always published) and `mean KL <= 1e-3`.
3. **Margin-Conditioned Argmax Integrity:**
   - Using measured per-step worst-case `ε = measured max|Δlogit|`, verify **`0` argmax flips** at any shared-prefix position where the stock top-2 raw logit margin exceeds `2 * ε`.
   - Always report: raw greedy mismatch rate, count of excluded near-tie positions (`margin <= 2 * ε`), and worst flipped margin.
4. **Task Quality Non-Inferiority Gates:**
   - **Perplexity:** Fixed WikiText/long-context slice, relative ΔPPL `<= +0.2%` (`ratio <= 1.002`) with uncertainty reported.
   - **GSM8K:** Fixed `N >= 200` greedy evaluation, exact-match Δ `>= -1.0%` (candidate minus stock) with 95% paired bootstrap confidence interval reported.

## 2. Throughput & Latency Gate (README Promotion Bar)
- **Measurement Discipline:** `>= 3` repeated **unprofiled** serving windows (`PROFILE=0`) against pinned stock on identical hardware (`trn2.48xlarge`), checkpoint, precision (`bfloat16`), TP degree, `max_model_len`, `max_num_seqs`, and input/output workload.
- **Metrics Reported:** Whole-window `output tok/s` (derived from full window elapsed time), p50 & p90 TTFT, and p50 & p90 TPOT.
- **Promotion Threshold:** Verified **`>= +5.0%` whole-window `output tok/s`** gain over stock AND passing either Tier 1 or predeclared Tier 2 contract, with p90 TTFT and p90 TPOT within limits (no unflagged regression).
