# Amazon Ergo: 1D Post-Matmul Block Scaling for native 4-bit MXFP4 decode

**Internal and unofficial.** Opt-in decode kernel optimization stacked on SemiAnalysis SA-2 (`VLLM_NEURON_ERGO_EXPERTS_MXFP4=1`, PR #42); two AgentX concurrencies (`C1` same-instance A/B, `C24` 1h validation), not a 6-point headline curve promotion.

- **Change:** `VLLM_NEURON_ERGO_MXFP4_POST_SCALE` in `contrib/models/ergo/src/kernels/moe_tkg_mx_opt.py` and `contrib/models/ergo/src/moe.py` (registered as a `graph` switch in `switches.py` and `vllm_neuron/vllm/inductor_cache.py`). Off (`0`) by default (stock SA-2 `moe_tkg_mx.py` unchanged); `1` replaces per-element pre-matmul E8M0 weight scaling with `(128, 32)` 1D block-diagonal **Post-Matmul Block Scaling** (`O(T)` VectorE scaling after Tensor Engine matmul, exact FP32 accumulation, `0` zeroed MXFP4 blocks, identical `9.59 GiB/core` `pack_experts()` HBM weight layout):
  - `T in {1, 2, 4}`: drop-in `ergo_moe_tkg_mx_pm_kernel` (`tile_mode="1d"`, `scalar_scale=True`).
  - `T in {8, 16, 32}`: token-selective fused `ergo_moe_tkg_mx_pm_fused_kernel` with dropless per-expert token packing (`build_decode_chunks_torch`) and fused SBUF RMSNorm + affinity weighted scatter-add (`chunk_t=2` for `T=8`, `chunk_t=4` for `T in {16, 32}`).
- **Engine:** `Covex-Code/covex-neuron` branch `feat/ergo-mxfp4-tkg-postscale`, full-server run measured at `55561e6` (`VLLM_NEURON_ERGO_EXPERTS_MXFP4=1`, `VLLM_NEURON_ERGO_MXFP4_POST_SCALE=1` vs `0` on the same box). Subsequent PR commits merge `main` / PR #42, register `VLLM_NEURON_ERGO_MXFP4_POST_SCALE` in `model_switches`, and lower the `chunk_t=4` threshold from `T > 16` to `T > 8` based on the Trn2 skewed-routing silicon probe below (strictly faster at `T=16`, identical at `T in {1, 2, 4, 8, 32}`).
- **Software:** vLLM `0.32.0`, `vllm-neuron` `0.32.0.1.3.0`, Neuron SDK `2.34` (`neuronx-cc` `2.29.16866.0+afdc7c06`, `nki` `0.8.0+44686950052.g5b291982`, `torch` `2.13.0+cpu`, `transformers` `5.17.0`, Neuron driver `2.32.6.0`).
- **Instance:** one `trn2.48xlarge` (16 Trainium2 chips, `TP=64, DCP=8`, `LNC=2`). **Same-instance A/B** for `C1` and 5-rep uncached prefill (`2K–131K`). For `C24`, same-instance baseline (`POST_SCALE=0`) was skipped after a baseline compile-cache miss left insufficient margin inside the 450-minute job budget; `C24` is compared against the published PR #42 SA-2 baseline ([`2026-12-19-ergo-sa2-mxfp4.md`](2026-12-19-ergo-sa2-mxfp4.md)) on the same instance type and software stack (note: same-instance `base C1` matched `2026-12-19` `C1` within `0.15%`: `52.21` vs `52.29 ms` ITL p50).
- **Model:** `Amazon-FMR/Ergo` @ `746d7568105afa62f08e88f7632cef007897e1be` (`0` blocks zeroed on all 63 MoE layers, BF16 KV cache, real lossless decoding).
- **Client and data:** `agentx-harness 1.0.12` (`taskset -c 144-191`) on `semianalysis_cc_traces_weka_062126`, `--max-context-length 524288`, `--warmup-requests-per-lane 1`, `POST /reset_prefix_cache` before each point. Scored with [`benchmarks/agentx/score.py`](../agentx/score.py) (`--chips 16`), which reproduces all numbers below identically from the sanitized records in [`2026-12-21-ergo-mxfp4-tkg-postscale/`](2026-12-21-ergo-mxfp4-tkg-postscale/).
- **Server command:**
  ```bash
  export NEURON_SKIP_EFA_AFFINITY=1 NEURON_LOGICAL_NC_CONFIG=2
  export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=14400
  export VLLM_SERVER_DEV_MODE=1
  export VLLM_NEURON_ERGO_EXPERTS_MXFP4=1
  export VLLM_NEURON_ERGO_MXFP4_POST_SCALE=1          # 0 for baseline arm
  export VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION=0.60
  vllm serve /nvme/ergo --tokenizer /nvme/ergo-tok --served-model-name ergo \
    --tensor-parallel-size 64 --decode-context-parallel-size 8 \
    --max-model-len 524288 --max-num-batched-tokens 2048 --max-num-seqs 32 \
    --enable-chunked-prefill --enable-prefix-caching \
    --kv-cache-dtype auto --gpu-memory-utilization 0.82 \
    --additional-config '{"neuron_config": {"on_device_sampling_config": {}, "num_batched_tokens_buckets": [2048], "kv_segment_size_buckets": [2048], "num_seqs_buckets": [1, 2, 4, 8, 16, 32], "decode_context_length_buckets": [65536, 262144], "kv_cache_overcommit": true}}' \
    --port 8000
  ```

## HBM & KV cache capacity (per logical NeuronCore, 24 GiB HBM)

- **Model weights:** `9.59 GiB/core` (identical to SA-2 baseline `POST_SCALE=0`; `0` blocks zeroed).
- **KV cache budget (`gmu=0.82`, `cap_fraction=0.60`):** `10.09 GiB/core` → **`8,727,505` KV tokens** on both arms.
- **Cold startup (empty compile cache):** `4,192 s` (`69.9 min`) for `POST_SCALE=1`, `3,816 s` (`63.6 min`) for `POST_SCALE=0`.

## AgentX results (`C1` same-instance A/B and `C24` 1h validation)

### `C1` (same-instance A/B, 1 hour each, `--warmup-requests-per-lane 1`)

| Build (`c1`, 1h, 16 chips) | Window (`s`) | **P90 ITL (`tok/s/u`)** | P90 E2E-norm (`tok/s/u`) | P50 E2E-norm (`tok/s/u`) | ITL p50 / p90 (`ms`) | TTFT p50 / p90 (`s`) | E2E p50 / p90 (`s`) | Output `tok/s/chip` | Total `tok/s/chip` | Profiling OK / Err | Warmup OK / Err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Same-box base (`POST_SCALE=0`) | 3,628.0 | 18.734 | 13.283 | 17.527 | 52.21 / 53.38 | 1.77 / 2.89 | 15.56 / 131.81 | 0.997 | 315.3 | 74 / 1 | 0 / 2 |
| **Candidate (`POST_SCALE=1`)** | 3,564.1 | **28.165** | 11.401\* | **25.344** | **34.33 / 35.51** | 1.85 / 4.15\* | **14.34 / 99.70** | **1.506** | **376.9** | **105 / 1** | 0 / 2 |
| **Change (`base -> cand`)** | – | **+50.3%** | −14.2%\* | **+44.6%** | **−34.2% (`1.52×`)** | +43.6%\* | **−24.4%** | **+51.1%** | **+19.5%** | **+41.9% reqs** | same |

- **Closing the batch-1 MXFP4 gap:** Single-request decode ITL p50 drops from **`52.21 ms` to `34.33 ms`** (**`1.52×` faster**, saving `17.88 ms/token`, closing **83%** of the `+21.5 ms` overhead vs FP8 `main` `30.7 ms`), raising P90 decode interactivity by **`+50.3%`** (`18.734 → 28.165 tok/s/u`) and output throughput by **`+51.1%`**.
- **\*Why full-window `C1` TTFT P90 (`2.89 → 4.15 s`) and P90 E2E-norm (`13.283 → 11.401`) shift:** Because `POST_SCALE=1` finished turns `+41.9%` faster (`105` vs `74` profiling requests in 1 hour), it advanced past turn 74 into a multi-subagent trace burst (`peak_concurrent_requests=4` vs `1`). On the exact **matched first 74 turns** (`0` `(session_num, turn_index)` mismatches), `POST_SCALE=1` wins **every** metric: ITL p50 **`52.21 → 34.07 ms`** (`−34.7%`), ITL p90 **`53.38 → 35.37 ms`**, TTFT p90 **`2.89 → 2.84 s`** (`−1.7%`), E2E p90 **`131.81 → 88.05 s`** (`−33.2%`), and P90 E2E-norm **`13.283 → 17.413 tok/s/u`** (**`+31.1%`**).
- The single profiling error on both arms (`InvalidInferenceResultError`, `session_num=36, turn_index=121`, `error_isl=381,375`) is the same empty-content prompt seen in the Dec 5, Dec 10, and Dec 19 runs.

### `C24` (1-hour validation; compared against separate-instance PR #42 `2026-12-19` reference)

| Build (`c24`, 1h, 16 chips) | Window (`s`) | **P90 ITL (`tok/s/u`)** | **P90 E2E-norm (`tok/s/u`)** | ITL p50 / p90 (`ms`) | TTFT p50 / p90 (`s`) | E2E p50 / p90 (`s`) | Output `tok/s/chip` | Total `tok/s/chip` | Profiling OK / Err | Warmup OK / Err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dec 12 `main` (`0.32`, `2.33M` KV) | 3,608.5 | 0.849 | 0.148 | 604.3 / 1,177.9 | 386.1 / 507.8 | 544.4 / 1,340.3 | 0.989 | 201.1 | 107 / 0 | 15 / 36 |
| Dec 20 D-Stack (`0.32`, FP8 KV + Offload + DSpark) | 3,629.5 | 6.283 | 0.604 | 124.4 / 159.2 | 56.3 / 268.2 | 128.1 / 439.2 | 5.232 | 838.0 | 415 / 0 | 18 / 33 |
| Dec 19 SA-2 base (`POST_SCALE=0`, `8.73M` KV) | 3,621.0 | 3.033 | 2.556 | 248.6 / 329.7 | 1.86 / 9.89 | 64.1 / 340.1 | 4.697 | 924.9 | 510 / 0 | 19 / 32 |
| **Candidate (`POST_SCALE=1`, `8.73M` KV)** | 3,628.6 | **3.236** | **2.762** | **224.1 / 309.0** | **1.82 / 10.01** | **59.95 / 322.8** | **5.094** | **999.3** | **553 / 0** | 14 / 37 |
| **Change vs Dec 19 SA-2 ref** | – | **+6.7%** | **+8.1%** | **−9.8% / −6.3%** | −2.2% / +1.2% | **−6.5% / −5.1%** | **+8.5%** | **+8.0%** | **+8.4% reqs** | – |

- **Decode step improvement at `C24`:** Server pure-decode step latency (`Avg prompt throughput == 0`, `Running >= 20`, `n=49` log windows) drops from `185.2 ms` (Dec 19 SA-2) to **`166.7 ms`** (**`−10.0%`**), lifting total throughput to **`999.3 tok/s/chip`** (*derived* `6.202M` total tok/$ at SemiAnalysis TCO `$0.58/chip-hr`, `1.610M` at AWS Capacity Block `$2.235/chip-hr`) with **`553` completed requests and `0` profiling errors**, **`89.0%`** prefix cache hit rate, and **`47.0%`** peak KV usage (`34.1%` median).

## Same-instance uncached prefill (5 reps/len, `0` errors, `0` token-count mismatches)

`POST_SCALE` only alters decode kernels (`T <= 32`); uncached prefill (`moe_cte_mx.py`) shows zero regression on the same instance:

| Prompt length (tokens) | Same-box `base` (`POST_SCALE=0`) | `cand` pre-acc (`prefill_a`) | `cand` post-acc (`prefill`) | Change (`cand` vs `base`) |
|---:|---:|---:|---:|---:|
| 2,048 | 0.6969 s | 0.6909 s | 0.6960 s | −0.13% |
| 8,192 | 2.6687 s | 2.6604 s | 2.6617 s | −0.26% |
| 32,768 | 10.5911 s | 10.5897 s | 10.5874 s | −0.03% |
| 131,072 | 44.1233 s | 44.1138 s | 44.1240 s | +0.00% |

## Accuracy (full 64-layer server, greedy)

| Check | `MXFP4=1` + `POST_SCALE=1` | Notes |
|---|---|---|
| GSM8K (reasoning off, 1,319 questions) | **93.78%** (`1,237 / 1,319`, `0` err, `0` trunc, `21.2 min`) | vs `94.09%` (`1,241/1,319`) SA-2 base and `93.93%` (`1,239/1,319`) `main 0.32` |
| Needle-in-a-haystack (32K / 131K / 409K) | **12 / 12** (`repeat_identical: true`) | All pass |
| Echo (30K / 128K, 219-word passage) | **1.0 / 1.0** (exact) | Both pass |
| Tokenizer vs `tokenizer.json` | **0 / 307** mismatches | Pass |
| Smoke | `11 / 12` | Identical answers to `main` and SA-2 |
| Consistency (32 prompts) | `29 / 32` cold vs warm, `7 / 32` seq vs batch, `0` err | Normal batch-rounding drift |

## Hardware kernel-only verification (Trn2 SDK 2.34, `0.000 MB` spill, 100% PASS)

Standalone `neuron-explorer capture` (`H=8192, I=4096, E=4`, `0.000 MB` spill across every variant; includes skewed-routing sweep validating `chunk_t = 2 if T <= 8 else 4`):

| Kernel & bucket | Case | Exec time (`µs`) | Per unit (`µs`) | Rel err vs FP64 | Notes |
|---|---|---:|---:|---:|---|
| Baseline `moe_tkg_mx` `T=1` (PR #42) | `c1` / `c4` | `403.1` / `1,546.0` | `380.8 / exp` | `9.0e-8` | Excludes separate RMSNorm + gather epilogue |
| **Drop-in `pm1d` `T=1`** (`scalar_scale=True`) | `c1` / `c4` / `far_c4` | **`189.7` / `703.1` / `702.6`** | **`170.8 / exp`** | `6.4e-8` / `0.0` | **`2.12×` (`c1`) / `2.23×` (`/exp`)**; `far` `99.86%` nz |
| Baseline `moe_tkg_mx` `T=8` | `c4` | `1,567.6` | `385.4 / exp` | `3.8e-6` | Excludes separate epilogue |
| Drop-in `pm1d` `T=8` | `c4` / `far_c4` | `1,514.2` / `1,513.8` | `372.9 / exp` | `9.6e-8` / `0.0` | VE-bound (`91.9%`); slower than fused |
| **Fused `pmf1d` `T=8, Tm=2`** *(chosen)* | `real` / `skew_t8` | **`947.2`** / **`1,180.4`** | **`230.8 / ck`** | `2.4e-7` / `3.6e-7` | **Includes RMSNorm + scatter epilogue**; beats `Tm=4` (`1,158.0 µs` `real`) |
| **Fused `pmf1d` `T=16, Tm=4`** *(chosen)* | `real` / `skew_t16` | **`1,164.9`** / **`1,454.4`** | **`284.5 / ck`** | `4.6e-7` / `4.0e-7` | Beats `Tm=8` (`1,645.4 / 1,649.7 µs`) & `Tm=2` (`~1,181 / ~1,874 µs`) |
| Fused `pmf1d` `T=16, Tm=8` *(rejected)* | `real` / `skew_t16` | `1,645.4` / `1,649.7` | `407.2 / ck` | `3.9e-6` / `3.8e-7` | VE-bound (`90.8%`) |
| Baseline `moe_tkg_mx` `T=32` | `c4` | `1,568.6` | `385.2 / exp` | `1.4e-5` | Excludes separate epilogue |
| **Fused `pmf1d` `T=32, Tm=4`** *(chosen)* | `real` / `skew_code` / `skew_gsm` | **`1,175.0`** / **`2,033.7`** / **`2,038.6`** | **`285.5 / ck`** | `4.5e-7` / `3.4e-7` / `8.7e-6` | Beats `Tm=8` on `real`, `skew_code [11,5,2,1]`, and `skew_gsm [20,4,2,0]` |
| Fused `pmf1d` `T=32, Tm=8` *(rejected)* | `real` / `skew_code` / `skew_gsm` / `skew_ext` | `1,647.7` / `2,057.0` / `2,061.6` / `2,063.3` | `406.4 / ck` | `6.8e-6` / `4.8e-6` | Only beats `Tm=4` (`2,325.8 µs`) at extreme `[28,4,0,0]` skew; `far` `2.44e-7` / `99.87%` nz |

## Limits & why the flag stays off (`0`) by default

- **Opt-in under `VLLM_NEURON_ERGO_EXPERTS_MXFP4=1`:** Because `VLLM_NEURON_ERGO_EXPERTS_MXFP4` itself is opt-in (`0` by default), `VLLM_NEURON_ERGO_MXFP4_POST_SCALE` defaults to `0` so PR #42's baseline behavior remains completely unchanged unless enabled.
- **Partial concurrency coverage:** Only `C1` (same-instance A/B) and `C24` (vs separate-instance PR #42 ref) were measured on the full 64-layer server; `C4, C8, C16, C32` and combined validation with `block_size=128` MXFP4 prefill (`moe_cte_mx_opt.py`) remain for follow-up runs.
