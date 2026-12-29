# Amazon Ergo — Opt-In Prefill Async Host Pipeline & DSpark `free_slot()` Drain Fix (2026-12-28, internal, unofficial)

> **Status:** Internal, unofficial stacked full-hour `C32` validation on `main` (`169a744`, PRs `#56`/`#60` merged) + `feat/ergo-prefill-host-pipeline` (`26dedd4`). Pure host-side worker/DSpark change (`VLLM_NEURON_PREFILL_ASYNC_PIPELINE=0` default-OFF, zero model/NEFF graph changes). Not a 6-point headline curve promotion.

## 1. Provenance

- **Model:** `Amazon-FMR/Ergo` (revision `746d7568105afa62f08e88f7632cef007897e1be`, native per-32-block MXFP4 routed experts, `0` zeroed blocks) + native BF16 `Amazon-FMR/Ergo-dspark` (`K=7`, `32,768` window, `real` acceptance)
- **Hardware:** `1× trn2.48xlarge` (`16` Trainium2 chips, `TP=64, DCP=8, LNC=2`)
- **Stack:** `Covex-Code/covex-neuron` `feat/ergo-prefill-host-pipeline` (`26dedd4` on `main` `169a744`), vLLM `0.32.0`, `vllm-neuron 0.32.0.1.3.0`, Neuron SDK `2.34`
- **KV Cache:** Split FP8 global (`23,399` block IDs) / BF16 sliding-window (`16,000` block IDs), `5,130,647` on-device tokens (`max_model_len=524,288`) + `512 GiB` async Host RAM `OffloadingConnector`
- **Scorer:** `python3 -I benchmarks/agentx/score.py benchmarks/results/2026-12-28-ergo-prefill-host-pipeline/c32 --chips 16`
- **Sanitized export:** [`c32/profile_export.jsonl`](2026-12-28-ergo-prefill-host-pipeline/c32/profile_export.jsonl)

## 2. What Changed

1. **Slice-only prefill block-table H2D uploads** (`vllm_neuron/vllm/worker/neuron_model_runner.py`, under existing `VLLM_NEURON_SWA_TABLE_ON_DEMAND=1`): uploads only `padded_num_reqs` rows instead of `max_num_seqs` rows on prefill steps (`32×` smaller for single-request prefill).
2. **Opt-in `VLLM_NEURON_PREFILL_ASYNC_PIPELINE=1`** (`vllm_neuron/envs.py`, `neuron_model_runner.py`, default `0`):
   - Defers prior-step async output materialization on disjoint pure-prompt prefill steps until after target prefill `forward()` is queued on the NPU and before `self._propose_draft_token_ids()` (`forward < prev_materialize < propose`), overlapping the host drain with prefill execution while ensuring zero in-flight prior async output enters DSpark proposal.
   - Replaces synchronous `self._draft_token_ids.cpu()` inside `sample_tokens()` on prefill chunks with depth-2 deferred reaping, and reaps `_inflight_prefill_draft` inside `_drain_async_output_before_kv_copy()`.
3. **64-rank `NRT_TIMEOUT` deadlock fix in `DSparkProposer`** (`vllm_neuron/vllm/spec_decode/dspark.py`):
   - Calls `self._drain_async()` before both `base.model.free_slot(slot)` sites under `VLLM_NEURON_DSPARK_GROUP_RING=1`, eliminating a 64-rank collective barrier deadlock where only the 8 slot-owning ranks executed `ring_pos.detach().to("cpu", copy=True)` while an async output remained in flight.

## 3. Full-Stack 1-Hour AgentX `C32` Validation

> **Attribution disclosure:** This run exercised `VLLM_NEURON_PREFILL_ASYNC_PIPELINE=1` together with `ttft_guard_target_ms=195.0` (loaded via `VLLM_NEURON_SCHEDULER_CONTROL_FILE`) and `VLLM_HTTP_TIMEOUT_KEEP_ALIVE=120` on `main` (`#56`/`#60` merged) using the Stage 2 `v8b` SA-2 MXFP4 stack (`num_batched_tokens=4096`, `TKG_DGE=hw2`, `DSPARK_ROWS=32,64,128`, identical compiled NEFFs). It is not an isolated single-variable `flag=0` vs `flag=1` A/B; isolated A/B attribution and full 1,319-question GSM8K are queued before enabling by default.

| Metric | PR `#60` (`v7` SA-2 C32) | Stage 2 `v8b` C32 ref *(1 err)* | **This PR stacked C32** |
|---|---:|---:|---:|
| Window (`s`) | `3,627.1` | `3,628.8` | **`3,628.7`** |
| Profiling OK / Err *(Warmup OK / Err)* | `614 / 0` *(23 / 44)* | `656 / 1` *(22 / 45)* | **`771 / 0`** *(16 / 51)* |
| **Total throughput (`tok/s/chip`)** | `1,199.0` | `1,429.4` | **`1,532.7`** (`+7.2%` vs `v8b`, `+27.8%` vs `#60`) |
| **Output throughput (`tok/s/chip`)** | `7.134` | `7.778` | **`8.846`** (`+13.7%` vs `v8b`, `+24.0%` vs `#60`) |
| **P90 decode (`tok/s/user`)** | `3.376` | `3.780` | **`4.594`** (`+21.5%` vs `v8b`, `+36.1%` vs `#60`) |
| Mean decode (`tok/s/user`) | `5.65` | `6.33` | **`6.47`** |
| ITL p50 / p90 (`ms`) | `157.85 / 296.21` | `136.49 / 264.52` | **`154.31 / 217.69`** |
| TTFT p50 / p90 (`s`) | `11.88 / 124.93` | `9.25 / 73.64` | **`12.22 / 151.98`** |
| E2E p50 / p90 (`s`) | `75.55 / 314.05` | `68.02 / 286.97` | **`68.87 / 334.15`** |
| P90 E2E-norm (`tok/s/user`) | `1.507` | `1.931` | **`1.380`** |
| Total `M tok/$` (SA `$0.58` / CB `$2.235`) | `7.442 / 1.931` | `8.872 / 2.302` | **`9.513 / 2.469`** |

*Companion `C1` diagnostic (`ROWS=32,64,128` cache, same server config): `3,621.2 s`, `104 ok / 1 err` (known deterministic 381K turn-121 `InvalidInferenceResultError`), `P90 = 17.783 tok/s/user` (`0` server errors across 2 consecutive hours of load), confirming a smaller `ROWS=8,16` bucket is needed for `C1` latency.*

## 4. Accuracy & Unit Tests

- **Unit tests (`Linux Neuron`):** `pytest test/unit/vllm/test_prefill_host_pipeline.py` — **13/13 passed**.
- **Smoke accuracy gate:** greedy GSM8K **16/16 (`100%`, `0` errors)** + non-garbled multi-step decode verification on device before AgentX C32 and C1.
- **Full 1,319-question GSM8K & needle:** pending follow-up (pure host-side change with identical compiled NEFFs; `flag=0` restores stock behavior).
