# Ergo Native DSpark Speculative Decoding (`K=7`, `32K` Split-Ring, Row-Budget, Async)

> **Internal and unofficial (`C24` 1-hour validation; not a 6-point headline curve promotion).**

- **Hardware / SDK**: 1× `trn2.48xlarge` (`TP=64, DCP=8, LNC=2`), vLLM `0.32.0`, `vllm-neuron` `0.32.0.1.3.0`, Neuron SDK `2.34`
- **Measured commit**: `fd1e3c25877512139fd4b5ea6d59d45062db807b`
- **1-Hour C24 (strict `score.py`, `3,629.5s`, `415/415` OK, `0` errors)**:
  - **P90 decode interactivity (`1 / P90 ITL`)**: **`6.283 tok/s/user`** (`+24.4%` vs Dec 13 BF16 `5.051`; ITL p50/p90 `124.4 / 159.2 ms`)
  - **Total throughput**: **`838.0 tok/s/chip`** (`2.27×` vs `368.4`; output `5.232 tok/s/chip`)
  - **TTFT P90**: **`268.17s`** (`3.87×` faster vs `1,038.7s`) · **E2E-norm P90**: **`0.604`** (`2.08×`)
  - **Accuracy**: GSM8K **`1,247 / 1,319` (`94.54%`, `0` truncations)**, **`12 / 12` needles** up to `409K` (`repeat_identical: true`)
  - **Runtime telemetry**: `93.12%` zero-sync decode steps, `2.82 tok/step/user` accepted, `22.387 / 24.00 GiB` full-batch HBM peak (see `benchmarks/results/2026-12-20-ergo-dstack-c24.json`).
