# Amazon Ergo: Adaptive weight-stationary multi-block MXFP4 prefill (`CTE_OPT`)

**Internal and unofficial.** Opt-in prefill MoE kernel optimization stacked on native 4-bit MXFP4 (`VLLM_NEURON_ERGO_EXPERTS_MXFP4=1`, PR #42) and Post-Matmul Block Scaling decode (`VLLM_NEURON_ERGO_MXFP4_POST_SCALE=1`, PR #49); same-instance A/B on 3-pass uncached prefill (`2K–131K`) and `C24` plus full 1-hour zero-error `C16 / C24 / C32` sweeps, not a 6-point headline curve promotion.

- **Change:** `VLLM_NEURON_ERGO_MXFP4_CTE_OPT` in `contrib/models/ergo/src/kernels/moe_cte_mx_opt.py` and `contrib/models/ergo/src/moe.py` (registered as a `graph` switch in `switches.py`, `vllm_neuron/vllm/inductor_cache.py`, and `contrib/models/ergo/README.md`). Off (`0`) by default (stock SA-2 `moe_cte_mx.py` unchanged); `1` replaces fixed `block_size=256` + external `NF.build_blockwise_mapping` with:
  - **Adaptive weight-stationary multi-block schedule (`B = 128 / 256 / 512`):** `1..128` routed tokens run `B=128` (H-sharded, `hc=2048`, persistent Up PSUM, full-row gather), `129..256` run `B=256` (B-sharded, `hc=2048`, 8 persistent Down PSUM banks reusing the unused upper half of `fp32_pool`), and `257..512+` run `B=512` (B-sharded, `hc=1024`, 8 persistent Down PSUM banks — `2×` fewer 35.6 MB expert weight loads than `B=256` and `4×` fewer than fixed `B=128` on `TP=64` straggler ranks).
  - **In-kernel `nisa.nonzero_with_count` compaction + 3 flat top-level `nl.fori_loop` schedules:** reads `comb [T, E]` directly inside the kernel, removing `NF.build_blockwise_mapping` (`find_nonzero_indices` + `_cumsum_matmul` + `indexed_flatten`) on all 63 MoE layers.
  - **Exact SemiAnalysis SA-2 & SA-3 compliance:** shares the exact `9.59 GiB/core` `pack_experts()` HBM layout (`0` zeroed MXFP4 blocks), BF16 activations, exact FP32 expert output accumulation, `scalar_scale=True` ScalarE E8M0 scale build, `0 B` compiler SBUF register spill.
- **Engine:** `Covex-Code/covex-neuron` branch `feat/ergo-mxfp4-cte-opt`, full-server same-instance A/B measured at `d86c80c` (`VLLM_NEURON_ERGO_EXPERTS_MXFP4=1`, `VLLM_NEURON_ERGO_MXFP4_POST_SCALE=1`, `VLLM_NEURON_ERGO_MXFP4_CTE_OPT=1` vs `0` on the same box). Subsequent PR commits merge `origin/main` (`f6ea701`) and add these benchmark docs/exports without modifying `moe_cte_mx_opt.py` or `moe.py`.
- **Software:** vLLM `0.32.0`, `vllm-neuron` `0.32.0.1.3.0`, Neuron SDK `2.34` (`neuronx-cc` `2.29.16866.0+afdc7c06`, `nki` `0.8.0+44686950052.g5b291982`, `torch` `2.13.0+cpu`, `transformers` `5.17.0`).
- **Instance:** one `trn2.48xlarge` (16 Trainium2 chips, `TP=64, DCP=8`, `LNC=2`). **Same-instance A/B** for 3-pass uncached prefill (`2K–131K`) and 1-hour `C24`, plus 1-hour zero-error `C16` and `C32` on the same `CTE_OPT=1` server.
- **Model:** `Amazon-FMR/Ergo` @ `746d7568105afa62f08e88f7632cef007897e1be` (`0` blocks zeroed on all 63 MoE layers, BF16 KV cache, real lossless decoding).
- **Client and data:** `agentx-harness 1.0.12` (`pyarrow==26.0.1`, `datasets==5.2.0`, `taskset -c 144-191`) on `semianalysis_cc_traces_weka_062126`, `--max-context-length 524288`, `--warmup-requests-per-lane 1`, `POST /reset_prefix_cache` before each point. Scored with [`benchmarks/agentx/score.py`](../agentx/score.py) (`--chips 16`), which reproduces all numbers below identically from the sanitized records in [`2026-12-23-ergo-mxfp4-cte-opt/`](2026-12-23-ergo-mxfp4-cte-opt/).
- **Server command:**
  ```bash
  export NEURON_SKIP_EFA_AFFINITY=1 NEURON_LOGICAL_NC_CONFIG=2
  export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=14400
  export VLLM_SERVER_DEV_MODE=1
  export VLLM_NEURON_ERGO_EXPERTS_MXFP4=1
  export VLLM_NEURON_ERGO_MXFP4_POST_SCALE=1
  export VLLM_NEURON_ERGO_MXFP4_CTE_OPT=1             # 0 for baseline arm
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

- **Model weights:** `9.59 GiB/core` (identical to `CTE_OPT=0`; `0` blocks zeroed).
- **KV cache budget (`gmu=0.82`, `cap_fraction=0.60`):** `10.09 GiB/core` → **`8,727,505` KV tokens** on both arms.
- **Startup:** `4,057 s` (`67.6 min`) cold empty cache for `CTE_OPT=1`; `2,615 s` (`43.6 min`) warm restore for `CTE_OPT=1`; `2,466 s` (`41.1 min`) warm shared-`VLLM_CACHE_ROOT` restart for `CTE_OPT=0` (reusing all 18 decode NEFFs + local `_mx4` weight shards).

## Same-instance uncached prefill A/B (3 passes × 5 reps/len, `0` errors, `0` token-count mismatches)

| Prompt length (tokens) | Same-box `base` (`CTE_OPT=0`, 3-pass med) | **Same-box `cand` (`CTE_OPT=1`, 3-pass med)** | **Change (`cand` vs `base`)** | Ref: BF16 FP8 `main 0.32` ([`2026-12-18`](2026-12-18-ergo-sa3-fp32-prefill.md)) | Ref: SA-3 FP8 ([`2026-12-18`](2026-12-18-ergo-sa3-fp32-prefill.md)) |
|---:|---:|---:|---:|---:|---:|
| 2,048 | 0.7169 s | **0.6059 s** | **−15.48%** | 0.620 s (−2.3%) | 0.655 s (−7.5%) |
| 8,192 | 2.7619 s | **2.3182 s** | **−16.07%** | 2.368 s (−2.1%) | 2.515 s (−7.8%) |
| 32,768 | 10.9790 s | **9.2319 s** | **−15.91%** | 9.435 s (−2.2%) | 10.003 s (−7.7%) |
| 131,072 | 45.7063 s | **38.7396 s** | **−15.24%** | 39.518 s (−2.0%) | 41.811 s (−7.3%) |

- Across all 4 lengths (each measured over 3 independent 5-rep passes: `cand` `2K: 0.6059 / 0.6121 / 0.6050 s`, `131K: 38.7287 / 38.7461 / 38.7396 s`; `base` `2K: 0.7210 / 0.7169 / 0.7163 s`, `131K: 45.7063 / 45.7090 / 45.6965 s`), **`CTE_OPT=1` cuts full-server prefill latency by `−15.24%` to `−16.07%`** (`1.18×–1.19×` faster), making native 4-bit MXFP4 + FP32 accumulation faster than stock BF16 FP8 `main 0.32` (`−2.0%` to `−2.3%`) and SA-3 FP8 (`−7.3%` to `−7.8%`).
- **Why adaptive `B = 128 / 256 / 512` beat fixed `B = 128` by ~30 percentage points:** An earlier fixed `B=128` prototype regressed `+13.4%–14.5%` on the 64-rank server (`0.823 s` vs `0.726 s` at 2K) despite looking `−26%` faster on uniform standalone kernels, because `TP=64` collective barriers wait on the single straggler rank where hot experts receive `200–800` tokens (`B=128` reloads the 35.6 MB expert weights `2×–4×`). Adaptive `B=128/256/512` eliminates both padding waste on light experts and redundant weight reloads on hot experts.

## AgentX results (`C24` same-instance A/B and zero-error `C16 / C24 / C32` sweep)

### `C24` same-instance A/B (1 hour each, `MXFP4=1 + POST_SCALE=1`, `--warmup-requests-per-lane 1`)

| Build (`c24`, 1h, 16 chips) | Window (`s`) | **P90 ITL (`tok/s/u`)** | **P90 E2E-norm (`tok/s/u`)** | ITL p50 / p90 (`ms`) | TTFT p50 / p90 (`s`) | E2E p50 / p90 (`s`) | Output `tok/s/chip` | Total `tok/s/chip` | Profiling OK / Err | Warmup OK / Err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Same-box `base` (`CTE_OPT=0`) | 3,626.0 | 2.967 | 2.599 | 233.33 / 337.03 | 1.92 / 9.32 | 61.28 / 330.00 | 4.850 | 954.3 | 531 / 0 | 16 / 35 |
| **Same-box `cand` (`CTE_OPT=1`)** | 3,625.0 | **3.293** | **2.971** | **225.86 / 303.69** | **1.75 / 8.90** | **58.97 / 332.39** | **5.314** | **1,014.3** | **560 / 0** | 19 / 32 |
| **Change (`base -> cand`)** | – | **+11.0%** | **+14.3%** | **−3.2% / −9.9%** | **−8.9% / −4.5%** | **−3.8%** / +0.7% | **+9.6%** | **+6.3%** | **+5.5% reqs** | – |

- **Why a prefill-only kernel lifts `C24` P90 decode interactivity by `+11.0%`:** Under continuous batching, every arriving 2,048-token prefill chunk briefly pauses active decode lanes. Cutting prefill chunk latency by `−15.5%` trims prefill-decode stalls (`ITL p90` `337.0 → 303.7 ms`, `−9.9%`), lowers `TTFT p50 / p90` (`−8.9% / −4.5%`), lifts `P90 E2E-norm` by **`+14.3%`** (`2.599 → 2.971 tok/s/u`, `20.1×` `main 0.32`), raises output throughput **`+9.6%`**, and pushes total throughput past `1,000 tok/s/chip` (**`1,014.3 tok/s/chip`**, *derived* `6.296M` total tok/$ at SemiAnalysis TCO `$0.58/chip-hr`, `1.634M` at AWS Capacity Block `$2.235/chip-hr`) with **`0` profiling errors**.
- Both arms ran at identical KV occupancy (`cand`: `89.1%` vLLM prefix cache hit, `34.2%` median / `46.9%` peak KV; `base`: `88.9%` hit, `34.3%` median / `46.5%` peak KV; pure-decode step median `169.5` vs `172.4 ms`).

### Zero-error `C16 / C24 / C32` sweep on `CTE_OPT=1` (`MXFP4=1 + POST_SCALE=1`, 1h each)

| Concurrency | Window (`s`) | **P90 ITL (`tok/s/u`)** | **P90 E2E-norm (`tok/s/u`)** | ITL p50 / p90 (`ms`) | TTFT p50 / p90 (`s`) | E2E p50 / p90 (`s`) | Output `tok/s/chip` | Total `tok/s/chip` | SA TCO `tok/$` *(derived)* | vLLM Prefix Hit / Peak KV | Profiling OK / Err | Warmup OK / Err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`C16`** | 3,623.9 | **3.807** | **3.272** | 184.11 / 262.69 | 1.74 / **7.89** | 51.37 / 252.27 | 4.143 | **862.8** | 5.355M | 89.3% / 33.5% | **456 / 0** | 10 / 25 |
| **`C24`** | 3,625.0 | **3.293** | **2.971** | 225.86 / 303.69 | 1.75 / **8.90** | 58.97 / 332.39 | **5.314** | **1,014.3** | 6.296M | 89.1% / 46.9% | **560 / 0** | 19 / 32 |
| **`C32`** | 3,629.5 | **2.104** | **1.123** | 280.89 / 475.32 | 19.34 / **74.43** | 114.38 / 420.34 | 4.659 | **1,056.2** | **6.556M** | 85.8% / 51.6% | **546 / 0** | 20 / 47 |

- Even at **`C32`** (peak `38` concurrent in-flight requests), native 4-bit MXFP4's `8.73M`-token BF16 KV pool peaks at only **`51.6%`** (`43.0%` median) with **`85.8%`** prefix cache hits, **`546 / 0`** profiling requests/errors, **`2.104` P90 ITL** (`4.56×` Dec 6 baseline `0.461`), and **`1,056.2 tok/s/chip`** (*derived* `6.556M` total tok/$ @ SA TCO, `1.701M` @ AWS Capacity Block).

## Accuracy (full 64-layer server, greedy)

| Check | `MXFP4=1` + `POST_SCALE=1` + `CTE_OPT=1` | Notes |
|---|---|---|
| GSM8K (reasoning off, 1,319 questions) | **93.78%** (`1,237 / 1,319`, `0` err, `0` trunc, `21.1 min`) | Exact match to PR #49 `93.78%` (`1,237/1,319`), vs `94.09%` SA-2 base and `93.93%` `main 0.32` |
| Needle-in-a-haystack (32K / 131K / 409K) | **12 / 12** (`repeat_identical: true`) | All pass |
| Echo (30K / 128K, 219-word passage) | **1.0 / 1.0** (exact) | Both pass |
| Tokenizer vs `tokenizer.json` | **0 / 307** mismatches | Pass |
| Smoke | `11 / 12` | Identical answers to `main`, SA-2, and PR #49 |
| Consistency (32 prompts) | `25 / 32` cold vs warm, `9 / 32` seq vs batch, `0` err | Normal batch-rounding drift |

## Hardware kernel-only verification (Trn2 SDK 2.34, `0 B` SBUF register spill, `24/24` PASS)

Standalone `neuron-explorer capture` (`H=8192, I=4096, E=4, LNC=2`, `0 B` actual compiler SBUF register spill — `local scratchpad = 0.000000 GB`, `SpillPSum changed=False`; **before** counting the eliminated external `NF.build_blockwise_mapping` XLA op):

| Shape & routing (`[e0, e1, e2, e3]` tokens) | PR #42 `moe_cte_mx` (`B=256`) | **New `moe_cte_mx_opt` (`v3.1b`, `d86c80c`)** | Kernel delta | Rel err vs FP64 / SA-2 & SA-3 |
|---|---:|---:|---:|---|
| `T=2048 uni` `[55, 54, 67, 67]` | `2,614.5 µs` | **`2,180.6 µs`** | **`−16.6%`** | `2.01e-5` |
| `T=2048 med_skew` `[250, 180, 140, 80]` | `2,632.8 µs` | **`2,638.5 µs`** | `0.0%` *(VE `−158 µs`; net win w/o mapping)* | `2.40e-5` |
| `T=2048 straggler` `[450, 280, 180, 120]` | `3,892.8 µs` | **`3,303.5 µs`** | **`−15.1%`** | `1.50e-5` |
| `T=2048 hot_1k` `[1000, 300, 200, 150]` | `5,168.6 µs` | **`4,416.1 µs`** | **`−14.6%`** | `3.50e-5` |
| `T=2048 super_hot` `[1600, 100, 80, 60]` | `6,439.0 µs` | **`5,062.7 µs`** | **`−21.4%`** | `2.80e-5` |
| `T=2048 all` `[2048, 2048, 2048, 2048]` | `20,648.5 µs` | **`15,667.3 µs`** | **`−24.1%`** | `2.67e-5` |
| `T=2048 mixed_edge` `[1, 128, 129, 384]` | — | `2,810.0 µs` | *(all 3 paths + `128/129` edge)* | `2.82e-5` |
| `T=2048 far` (SA-2, 20 binades down) | `5,260 µs` | **`4,139.3 µs`** | **`−21.3%`** | `2.45e-7`, **`99.87%` nonzero** |
| `T=2048 eps_both` (SA-3, `2^-12` sum) | `10,377 µs` | **`7,980.2 µs`** | **`−23.1%`** | `sa3_diff` `1.04e-4`, **`99.99%` kept** |
| `T=256 v_real` (DSpark `C32` `[10, 8, 6, 4]`) | `2,500.7 µs` | **`1,984.0 µs`** | **`−20.7%`** | `1.62e-5` |
| `T=256 v_skew` (DSpark `C32` `[60, 20, 10, 5]`) | `2,511.3 µs` | **`1,989.8 µs`** | **`−20.8%`** | `3.52e-5` |

## Limits & why the flag stays off (`0`) by default

- **Opt-in under `VLLM_NEURON_ERGO_EXPERTS_MXFP4=1`:** Because `VLLM_NEURON_ERGO_EXPERTS_MXFP4` itself defaults to `0`, `VLLM_NEURON_ERGO_MXFP4_CTE_OPT` defaults to `0` so PR #42's baseline `moe_cte_mx.py` path stays completely unchanged unless enabled.
- **Partial concurrency coverage:** Full-server AgentX covers same-instance `C24` A/B plus zero-error `C16` and `C32`; `C1, C4, C8` and stacking with DSpark speculative decoding (`#25`) + Batch 1/2 kernels (`#53`) remain for follow-up runs.
