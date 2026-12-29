# Amazon Ergo — Opt-In Prefill Async Host Pipeline & DSpark `free_slot()` Drain Fix (2026-12-29, internal, unofficial)

> **Status:** Internal, unofficial validation on `main` (`169a744`, PRs `#56`/`#60` merged) + `feat/ergo-prefill-host-pipeline` (`26dedd4`): full 1-hour `C32` & `C16` AgentX (`0` errors), full 1,319-question GSM8K parity (`94.77%`, `0` errors), and same-instance, same-NEFF `seed=42` 20-min paired A/B (`VLLM_NEURON_PREFILL_ASYNC_PIPELINE=0` vs `1`). Pure host-side worker/DSpark change (default `0`, zero model/NEFF graph changes). Not a 6-point headline curve promotion.

## 1. Provenance

- **Model:** `Amazon-FMR/Ergo` (revision `746d7568105afa62f08e88f7632cef007897e1be`, native per-32-block MXFP4 routed experts, `0` zeroed blocks) + native BF16 `Amazon-FMR/Ergo-dspark` (`K=7`, `32,768` window, `real` acceptance)
- **Hardware:** `1× trn2.48xlarge` (`16` Trainium2 chips, `TP=64, DCP=8, LNC=2`)
- **Stack:** `Covex-Code/covex-neuron` `feat/ergo-prefill-host-pipeline` (`26dedd4` on `main` `169a744`), vLLM `0.32.0`, `vllm-neuron 0.32.0.1.3.0`, Neuron SDK `2.34`
- **KV Cache:** Split FP8 global (`23,399` block IDs) / BF16 sliding-window (`16,000` block IDs), `5,130,647` on-device tokens (`max_model_len=524,288`) + `512 GiB` async Host RAM `OffloadingConnector`
- **Scorer:** `python3 -I benchmarks/agentx/score.py benchmarks/results/2026-12-28-ergo-prefill-host-pipeline/{c16,c32,ab_base_c32_20m,ab_cand_c32_20m} --chips 16`
- **Sanitized exports:**
  - 1h `C32` (`ttft_guard_target_ms=180`): [`c32/profile_export.jsonl`](2026-12-28-ergo-prefill-host-pipeline/c32/profile_export.jsonl)
  - 1h `C16` (`ttft_guard_target_ms=180`): [`c16/profile_export.jsonl`](2026-12-28-ergo-prefill-host-pipeline/c16/profile_export.jsonl)
  - Same-instance `seed=42` 20m `C32` A/B: [`ab_base_c32_20m/profile_export.jsonl`](2026-12-28-ergo-prefill-host-pipeline/ab_base_c32_20m/profile_export.jsonl) (`PIPELINE=0`) vs [`ab_cand_c32_20m/profile_export.jsonl`](2026-12-28-ergo-prefill-host-pipeline/ab_cand_c32_20m/profile_export.jsonl) (`PIPELINE=1`)

## 2. What Changed

1. **Slice-only prefill block-table H2D uploads** (`vllm_neuron/vllm/worker/neuron_model_runner.py`, under existing `VLLM_NEURON_SWA_TABLE_ON_DEMAND=1`): uploads only `padded_num_reqs` rows instead of `max_num_seqs` rows on prefill steps (`32×` smaller for single-request prefill).
2. **Opt-in `VLLM_NEURON_PREFILL_ASYNC_PIPELINE=1`** (`vllm_neuron/envs.py`, `neuron_model_runner.py`, default `0`):
   - Defers prior-step async output materialization on disjoint pure-prompt prefill steps until after target prefill `forward()` is queued on the NPU and before `self._propose_draft_token_ids()` (`forward < prev_materialize < propose`), overlapping the host drain with prefill execution while ensuring zero in-flight prior async output enters DSpark proposal.
   - Replaces synchronous `self._draft_token_ids.cpu()` inside `sample_tokens()` on prefill chunks with depth-2 deferred reaping, and reaps `_inflight_prefill_draft` inside `_drain_async_output_before_kv_copy()`.
3. **64-rank `NRT_TIMEOUT` deadlock fix in `DSparkProposer`** (`vllm_neuron/vllm/spec_decode/dspark.py`):
   - Calls `self._drain_async()` before both `base.model.free_slot(slot)` sites under `VLLM_NEURON_DSPARK_GROUP_RING=1`, eliminating a 64-rank collective barrier deadlock where only the 8 slot-owning ranks executed `ring_pos.detach().to("cpu", copy=True)` while an async output remained in flight.

## 3. Isolated Same-Instance `seed=42` Paired A/B (`PIPELINE=0` vs `1`)

Run back-to-back on the exact same `trn2.48xlarge` instance, identical compiled NEFFs (`neuronx-cc=0` on warm boot), identical `ttft_guard_target_ms=180.0`, identical `keepalive=120s`, and identical AgentX `C=32 --seed 42` 20-minute window (`1,200 s`), toggling **only** `VLLM_NEURON_PREFILL_ASYNC_PIPELINE` (`0` vs `1`):

| Metric (`C32`, 20m `seed=42`, same instance & NEFFs) | `PIPELINE=0` (Base) | **`PIPELINE=1` (PR `#65`)** | Delta |
|---|---:|---:|---:|
| Window (`s`) / Profiling OK / Err | `1,224.3` / `247 / 0` | **`1,229.4` / `254 / 0`** | `+7` reqs (`+2.4%` req/min: `12.105 → 12.396`) |
| **P90 decode (`tok/s/user`)** | `4.559` | **`5.131`** | **`+12.5%`** (`+0.572 tok/s/u`) |
| Mean decode (`tok/s/user`) | `7.12` | **`7.76`** | **`+9.0%`** |
| **ITL p50 / p90 (`ms`)** | `134.54 / 219.34` | **`126.08 / 194.88`** | **`−6.3% / −11.2%`** (`−24.46 ms` at P90) |
| TTFT p50 / p90 (`s`) | `9.22 / 199.40` | **`7.67 / 215.15`** | **`−16.8%`** p50 / `+7.9%` p90 *(20m short window)* |
| E2E p50 / p90 (`s`) | `45.27 / 359.27` | **`41.66 / 293.70`** | **`−8.0% / −18.3%`** (`−65.6 s` at P90) |
| Total throughput (`tok/s/chip`) *(20m prompt-length variance)* | `1,493.6` | `1,461.2` | `−2.2%` *(1h `C32` below reaches `1,555.0`)* |
| **Matched-turn paired analysis (`238` identical `(conv, turn)` pairs)** | — | — | **ITL p50 `135.08 → 123.70 ms` (`+9.20%`); ITL p90 `215.12 → 195.19 ms` (`4.649 → 5.123`, `+10.21%`); TTFT p50 `9.12 → 7.23 s` (`−20.7%`); E2E p50 `42.78 → 40.63 s` (`−5.0%`)** |
| Live `scheduler.py` prefill step latency | `754 ms` | **`670 ms`** | **`−84 ms` (`−11.1%`)** |

## 4. Full-Hour Zero-Error AgentX Validation (`C32` & `C16`)

> **Attribution disclosure:** The 1-hour runs below exercised `VLLM_NEURON_PREFILL_ASYNC_PIPELINE=1` together with `ttft_guard_target_ms=180.0` (loaded via `VLLM_NEURON_SCHEDULER_CONTROL_FILE`) and `VLLM_HTTP_TIMEOUT_KEEP_ALIVE=120` on `main` (`#56`/`#60` merged) using the Stage 2 `v8b` SA-2 MXFP4 stack (`num_batched_tokens=4096`, `TKG_DGE=hw2`, `DSPARK_ROWS=32,64,128`, identical compiled NEFFs).

| Metric | PR `#60` (`v7` C32) | Stage 2 `v8b` C32 ref *(1 err)* | Prior PR `#65` C32 (`t195`) | **PR `#65` 1h `C32` (`t180`)** | **PR `#65` 1h `C16` (`t180`)** |
|---|---:|---:|---:|---:|---:|
| Window (`s`) | `3,627.1` | `3,628.8` | `3,628.7` | **`3,623.2`** | **`3,622.4`** |
| Profiling OK / Err *(Warmup OK / Err)* | `614 / 0` *(23 / 44)* | `656 / 1` *(22 / 45)* | `771 / 0` *(16 / 51)* | **`763 / 0`** *(20 / 47)* | **`594 / 0`** *(9 / 26)* |
| **Total throughput (`tok/s/chip`)** | `1,199.0` | `1,429.4` | `1,532.7` | **`1,555.0`** (`+8.8%` vs `v8b`, `+29.7%` vs `#60`) | **`1,224.2`** |
| **Output throughput (`tok/s/chip`)** | `7.134` | `7.778` | `8.846` | **`8.801`** (`+13.2%` vs `v8b`) | **`8.251`** |
| **P90 decode (`tok/s/user`)** | `3.376` | `3.780` | `4.594` | **`5.110`** (`+35.2%` vs `v8b`, `+51.4%` vs `#60`) | **`6.716`** |
| Mean decode (`tok/s/user`) | `5.65` | `6.33` | `6.47` | **`7.09`** | **`9.77`** |
| ITL p50 / p90 (`ms`) | `157.85 / 296.21` | `136.49 / 264.52` | `154.31 / 217.69` | **`139.09 / 195.71`** | **`99.71 / 148.89`** |
| TTFT p50 / p90 (`s`) | `11.88 / 124.93` | `9.25 / 73.64` | `12.22 / 151.98` | **`11.44 / 110.70`** | **`4.16 / 30.30`** |
| E2E p50 / p90 (`s`) | `75.55 / 314.05` | `68.02 / 286.97` | `68.87 / 334.15` | **`63.67 / 302.19`** | **`38.19 / 215.72`** |
| P90 E2E-norm (`tok/s/user`) | `1.507` | `1.931` | `1.380` | **`1.713`** (`P50 5.052`) | **`3.661`** (`P50 8.064`) |
| Total `M tok/$` (SA `$0.58` / CB `$2.235`) | `7.442 / 1.931` | `8.872 / 2.302` | `9.513 / 2.469` | **`9.651 / 2.505`** | **`7.598 / 1.972`** |

*Companion `C1` diagnostic on the reused `ROWS=32,64,128` cache (`2026-12-28`): `3,621.2 s`, `104 ok / 1 err` (known deterministic 381K turn-121 `InvalidInferenceResultError`), `P90 = 17.783 tok/s/user` (`0` server errors), confirming smaller `ROWS=8,16` buckets + small-T MXFP4 kernel work are required for `C1` latency.*

## 5. Accuracy & Unit Tests

- **Full 1,319-question GSM8K (`max_model_len=524,288`, reasoning off, greedy, `C=32`):** **`1,250 / 1,319` (`94.77%`)**, **`0` errors**, **`0` truncations** (`634.2 s`), matching full SA-2 Ergo parity.
- **Unit tests (`Linux Neuron` venv):** `pytest test/unit/vllm/test_prefill_host_pipeline.py` — **`13 / 13` passed** (`10.12 s`), covering slice-only prefill uploads, `forward < prev_materialize < propose`, depth-2 prefill draft reaping, and `dspark.py` `free_slot()` async-drain ordering.
- **Smoke accuracy gate:** greedy GSM8K `16 / 16` (`100%`, `0` errors) verified prior to every AgentX arm.
