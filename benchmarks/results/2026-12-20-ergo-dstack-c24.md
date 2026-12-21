# Ergo Full-Stack C24 Benchmark (DSpark + Async + FP8 Split KV + Async Host Offload)

> **Internal and unofficial (`C24` 1-hour validation; not a 6-point headline curve promotion).**

- **Date**: 2026-12-20
- **Hardware / SDK**: 1× `trn2.48xlarge` (16 Trainium2 chips, `TP=64, DCP=8, LNC=2`), vLLM `0.32.0`, `vllm-neuron` `0.32.0.1.3.0`, Neuron SDK `2.34`
- **Measured commit**: `fd1e3c25877512139fd4b5ea6d59d45062db807b` (merged into `main` via `#46`, `#26`, `#25` at `76942ed`)
- **Sanitized raw export**: [`2026-12-20-ergo-dstack-c24/c24/profile_export.jsonl`](2026-12-20-ergo-dstack-c24/c24/profile_export.jsonl) (`466` records: `415/0` profiling OK/err, `18/33` warmup OK/err; re-scored with `python3 -I benchmarks/agentx/score.py benchmarks/results/2026-12-20-ergo-dstack-c24/c24 --chips 16`)
- **Stack**: Native BF16 `Amazon-FMR/Ergo-dspark` (`K=7`, `32K` split-ring `VLLM_NEURON_DSPARK_GROUP_RING=1`, `VLLM_NEURON_DSPARK_ROWS=32,64`), `--async-scheduling`, FP8 global / BF16 sliding split KV (`VLLM_NEURON_KV_SPLIT_POOL=1`), async Host RAM KV offloading (`OffloadingConnector`, `xfer_mode=async`, `batched_copy=true`), and Ergo decode/prefill optimizations (`MEM=0.80`, `num_seqs_buckets=[4, 8, 24]`).

## 1-Hour AgentX C24 Results (scored with `benchmarks/agentx/score.py`)

| Metric | BF16 Baseline (2026-12-13) | Full Stack (2026-12-20) | Change |
|---|---:|---:|---:|
| P90 decode interactivity (`1 / P90 ITL`) | 5.051 tok/s/u | **6.283 tok/s/u** | **+24.4%** |
| P90 E2E-normalized interactivity | 0.291 tok/s/u | **0.604 tok/s/u** | **2.08×** |
| Total throughput | 368.4 tok/s/chip | **838.0 tok/s/chip** | **2.27×** |
| Output throughput | 2.66 tok/s/chip | **5.232 tok/s/chip** | **1.97×** |
| TTFT P90 | 1,038.7 s | **268.17 s** | **3.87× faster** |
| E2E P90 | 1,249.6 s | **439.21 s** | **2.85× faster** |
| Profiling window / OK / Errors | 3,600s / – / 0 | **3,629.5s / 415 / 0** | **0 errors** |

## Accuracy Gates (64-layer `trn2.48xlarge`, greedy)

- **GSM8K (reasoning off, 1,319 questions)**: **`1,247 / 1,319` (`94.54%`, `0` truncations)**
- **Needle-in-a-haystack (up to 409K)**: **`12 / 12` PASS** (`repeat_identical: true`)
- **HBM peak (`MEM=0.80`)**: `22.387 GiB / 24.00 GiB` (`+1.613 GiB` free under full-batch 24-req load)
- **Async & Offload telemetry**: `93.12%` zero-sync decode steps (`materialize_ms p50=0.00 ms, p90=0.00 ms`), `1.589 TB` KV loaded from host RAM (`85.2%` cumulative / `90–94%` steady-state external hit), DSpark `2.82 tok/step/user`.
