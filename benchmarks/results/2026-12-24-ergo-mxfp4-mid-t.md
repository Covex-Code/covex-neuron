# Amazon Ergo: Opt-In Weight-Stationary Adaptive Mid-T MXFP4 MoE Kernel (`VLLM_NEURON_ERGO_MXFP4_MID_T`)

> **Internal and unofficial (`C24` 1-hour same-instance A/B validation; not a 6-point headline curve promotion).**

- **Date**: 2026-12-24
- **Hardware / SDK**: 1× `trn2.48xlarge` (16 Trainium2 chips, `TP=64, DCP=8, LNC=2`), vLLM `0.32.0`, `vllm-neuron` `0.32.0.1.3.0`, Neuron SDK `2.34` (`neuronx-cc` `2.29.16866.0+afdc7c06`, `nki` `0.8.0+44686950052.g5b291982`, `torch` `2.13.0+cpu`, `transformers` `5.17.0`)
- **Model**: `Amazon-FMR/Ergo` (`746d7568105afa62f08e88f7632cef007897e1be`, native 4-bit MXFP4 routed experts, `0` zeroed blocks, SA-2/SA-3/SA-4 compliant) + native BF16 `Amazon-FMR/Ergo-dspark` (`K=7`, `32,768` shipped window, `ring_slots=24`, `draft_kv_dtype=bfloat16`, real lossless acceptance)
- **Measured commit**: `feat/ergo-mxfp4-mid-t` (measured at `14c8066` based on `78acc3a`; rebased cleanly onto `origin/main` `2d91d35` at `379dbf8` with zero kernel/MoE code changes; flag `VLLM_NEURON_ERGO_MXFP4_MID_T=0` by default)
- **Sanitized raw exports**:
  - Candidate (`VLLM_NEURON_ERGO_MXFP4_MID_T=1`): [`2026-12-24-ergo-mxfp4-mid-t/c24/profile_export.jsonl`](2026-12-24-ergo-mxfp4-mid-t/c24/profile_export.jsonl) (`626` records: `575/0` profiling OK/err, `15/36` warmup OK/err)
  - Same-instance baseline (`VLLM_NEURON_ERGO_MXFP4_MID_T=0`, PR #52 `VLLM_NEURON_ERGO_MXFP4_VERIFY_CHUNK_T=4`): [`2026-12-24-ergo-mxfp4-mid-t/base_c24/profile_export.jsonl`](2026-12-24-ergo-mxfp4-mid-t/base_c24/profile_export.jsonl) (`503` records: `452/0` profiling OK/err, `17/34` warmup OK/err)
  - Both reproduce every metric identically via `python3 -I benchmarks/agentx/score.py benchmarks/results/2026-12-24-ergo-mxfp4-mid-t/{c24,base_c24} --chips 16`.

## What Changed

When serving native 4-bit MXFP4 routed experts (`VLLM_NEURON_ERGO_EXPERTS_MXFP4=1`) with DSpark speculative decoding or high-batch decode (`T = 16..256`), earlier token-selective micro-chunk kernels (`moe_tkg_mx_opt.py`, `chunk_t = 4`, including single-pass `VLLM_NEURON_ERGO_MXFP4_VERIFY_CHUNK_T=4`) re-load and re-dequantize an expert's ~35 MB MXFP4 weights from HBM for every 4-token micro-chunk. At `T = 128`, hot routed experts receiving `20–72` tokens stream the same weights `5×–18×` per MoE layer across all 63 MoE layers.

Setting `VLLM_NEURON_ERGO_MXFP4_MID_T=1` (off by default) dispatches `16 <= T <= 256` routed MoE calls to [`contrib/models/ergo/src/kernels/moe_tkg_mx_mid_t.py`](../../contrib/models/ergo/src/kernels/moe_tkg_mx_mid_t.py):
- Compacts routed tokens per local expert on-chip via `nisa.nonzero_with_count` (zero external host/torch routing maps).
- Dispatches each local expert dynamically by routed token count `n_e`:
  - `n_e == 0`: skipped cleanly.
  - `1 <= n_e <= 4`: fast 1D post-matmul block scaling path.
  - `5 <= n_e <= 32`: weight-stationary `B = 32` schedule (reads expert weights once from HBM).
  - `n_e > 32`: weight-stationary `B = 64` (`T <= 128`) or `B = 128` (`T > 128`) multi-block schedule (`<= 1` weight read for `T <= 128`, `<= 2` reads for `T = 256`).
- Uses LNC=2 `sendrecv` fused FP32 per-expert RMSNorm + weighted FP32 accumulation (`0` zeroed MXFP4 blocks, BF16 activations, SA-2/SA-3 compliant).

## Exact Server & Client Commands

```bash
export NEURON_SKIP_EFA_AFFINITY=1 NEURON_LOGICAL_NC_CONFIG=2
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=14400
export VLLM_SERVER_DEV_MODE=1 VLLM_NEURON_BACKEND=neuron_native TORCHINDUCTOR_AUTOGRAD_CACHE=1
export VLLM_NEURON_ERGO_EXPERTS_MXFP4=1 VLLM_NEURON_ERGO_MXFP4_POST_SCALE=1
export VLLM_NEURON_ERGO_MXFP4_CTE_OPT=1 VLLM_NEURON_ERGO_MXFP4_VERIFY_CHUNK_T=4
export VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION=0.55
export VLLM_NEURON_DSPARK_WINDOW=32768 VLLM_NEURON_DSPARK_GROUP_RING=1
export VLLM_NEURON_DSPARK_RING_KERNEL=1 VLLM_NEURON_DSPARK_ROWS=8,32,64,128
export VLLM_NEURON_ERGO_VERIFY_ATTN=rows VLLM_NEURON_ERGO_DECODE_FLAT=1
export VLLM_NEURON_ERGO_EMBED_DTYPE=bf16 VLLM_NEURON_DRAFT_ALIAS_BEFORE_LOAD=1
export VLLM_NEURON_ERGO_HEAD_ROWS=1 VLLM_NEURON_ERGO_ROUTE_LOCAL=1
export VLLM_NEURON_ERGO_FP32_REDUCE=all VLLM_NEURON_ERGO_PREFILL_SPLIT_REDUCE=1
export VLLM_NEURON_ERGO_PREFILL_QKV_PE_TRANSPOSE=1 VLLM_NEURON_ERGO_OPROJ_FP32_OUT=1
export VLLM_NEURON_ERGO_FUSED_NORM_GATE=1 VLLM_NEURON_CP_SEG_MAX=1024
export VLLM_NEURON_ERGO_TKG_DGE=auto
export VLLM_NEURON_INPUT_BATCH_CACHE=1 VLLM_NEURON_TAIL_TOKEN_IDS=1
export VLLM_NEURON_SPEC_PREP_CACHE=1 VLLM_NEURON_SWA_TABLE_ON_DEMAND=1
export VLLM_NEURON_SPEC_STATS_EVERY=0
export VLLM_NEURON_ERGO_MXFP4_MID_T=1   # 0 for same-instance PR #52 baseline

vllm serve /path/to/Ergo --tokenizer /path/to/ergo-tok --served-model-name ergo \
  --tensor-parallel-size 64 --decode-context-parallel-size 8 \
  --max-model-len 524288 --max-num-batched-tokens 2048 --max-num-seqs 24 \
  --enable-chunked-prefill --enable-prefix-caching --enable-prompt-tokens-details \
  --async-scheduling --kv-cache-dtype auto --gpu-memory-utilization 0.80 \
  --speculative-config '{"method": "dspark", "model": "/path/to/Ergo-dspark", "num_speculative_tokens": 7}' \
  --additional-config '{"neuron_config": {"on_device_sampling_config": {}, "num_batched_tokens_buckets": [2048], "kv_segment_size_buckets": [2048], "num_seqs_buckets": [1, 4, 8, 24], "decode_context_length_buckets": [65536, 262144], "kv_cache_overcommit": true, "prefill_chunks_per_decode_step": 1, "decode_target_ms": 200, "ttft_guard_s": 10.0, "ttft_guard_target_ms": 0.0, "waiting_order": "hit_first", "waiting_order_age_s": 120, "prefix_refresh_s": 10, "prefill_pass_tokens": 2048}}' \
  --port 8000

# Client (agentx-harness 1.0.12 with pyarrow==26.0.1)
curl -sf -X POST http://localhost:8000/reset_prefix_cache
agentx profile --url http://localhost:8000 --endpoint /v1/chat/completions --model ergo \
  --tokenizer /path/to/ergo-tok --max-context-length 524288 --concurrency 24 \
  --public-dataset semianalysis_cc_traces_weka_062126 --warmup-requests-per-lane 1 \
  --output-artifact-dir ./artifacts
```

## Same-Instance 1-Hour AgentX `C24` A/B Results (`score.py --chips 16`)

Both arms ran back-to-back on the same `trn2.48xlarge` with identical weights, shared compile cache, pure BF16 KV (`7,755,999` HBM tokens, `0` host offload), `MXFP4=1 + POST_SCALE=1 + CTE_OPT=1 + DSpark K=7 (32K split-ring) + ttft_guard_s=10.0`, toggling **only** `VLLM_NEURON_ERGO_MXFP4_MID_T=1` vs `0` (`VERIFY_CHUNK_T=4`):

| Metric | Same-Box Baseline (`MID_T=0`, PR #52 `VERIFY_CHUNK_T=4`) | **This PR (`MXFP4_MID_T=1`)** | Change |
|---|---:|---:|---:|
| **Total throughput (incl. cached input)** | 852.8 tok/s/chip (`5.293M/$` SA TCO) | **1,110.2 tok/s/chip** (`6.891M/$` SA TCO) | **+30.2%** |
| **Output throughput** | 4.522 tok/s/chip (`72.34 tok/s`) | **6.143 tok/s/chip** (`98.29 tok/s`) | **+35.8%** |
| **P90 decode interactivity (`1000 / P90 ITL`)** | 2.531 tok/s/u (mean `3.62`) | **3.396 tok/s/u** (mean `5.03`) | **+34.2%** |
| **P90 E2E-normalized interactivity** | 1.422 tok/s/u (`P50 2.940`) | **1.906 tok/s/u** (`P50 4.147`) | **+34.0%** |
| ITL p50 / p90 | 268.69 / 395.15 ms | **188.55 / 294.46 ms** | **−29.8% / −25.5%** |
| TTFT p50 / p90 | 9.92 / 89.05 s | **7.64 / 64.97 s** | **−23.0% / −27.0%** |
| E2E p50 / p90 | 90.34 / 411.83 s | **71.38 / 331.96 s** | **−21.0% / −19.4%** |
| Mean input / output tokens | 108,905 / 580 | 111,476 / 620 | +2.4% / +6.9% |
| Profiling window / OK / Errors | 3,626.9 s / 452 / 0 | **3,628.6 s / 575 / 0** | **+27.2% reqs, 0 err** |
| Warmup OK / Errors | 17 / 34 | 15 / 36 | Warmup-only (`InvalidInferenceResultError`) |

### Same-Instance Controlled Verify Latency Probes (`64` new tokens, 3 repeats, `ignore_eos=True`)

| Probe | Baseline (`VERIFY_CHUNK_T=4`) | **Candidate (`MXFP4_MID_T=1`)** | Delta |
|---|---:|---:|---:|
| `32K @ c=1` (`T=8`, `POST_SCALE`) | `42.70 ms/tok` | `42.68 ms/tok` | `−0.1%` (no regression) |
| `131K @ c=1` (`T=8`, `POST_SCALE`) | `61.40 ms/tok` | `61.52 ms/tok` | `+0.2%` (no regression) |
| `32K @ c=8` (`T=64`) | `274.10 ms/tok` | **`237.28 ms/tok`** | **`−13.4%` (`1.16×`)** |
| `131K @ c=8` (`T=64`) | `298.61 ms/tok` | **`226.22 ms/tok`** | **`−24.2%` (`1.32×`)** |
| **`32K @ c=24` (`T=128`)** | `699.52 ms/tok` | **`384.57 ms/tok`** | **`−45.0%` (`1.82×`)** |
| **`80K @ c=24` (`T=128`)** | `764.79 ms/tok` | **`409.78 ms/tok`** | **`−46.4%` (`1.87×`)** |

### Server Telemetry Highlights (`MXFP4_MID_T=1`)
- **HBM & KV cache:** `10.23 GiB/core` weights (native MXFP4, `0` zeroed blocks + BF16 DSpark drafter), `336.2 MB/core` 32K split-ring (`effective_window=32768`, `meets_shipped_window=true`, `draft_kv_dtype=bfloat16`), **`7,755,999` pure BF16 KV tokens** (`36.2%–37.9%` steady-state KV usage, `0` host offload, `0` OOMs).
- **Prefix cache & live throughput:** `94.3%` prefix cache hit rate (`95.8%` theoretical), steady-state `tput_out_srv = 114 tok/s` vs `81 tok/s` baseline (`+40.7%`).
- **Compile & boot:** Cold boot `43.4 min` (`2,602 s`); same-box Pass 2 warm boot `30.6 min` (`1,835 s`).

## Accuracy & Hardware Kernel Verification

- **Full 64-layer `trn2.48xlarge` greedy accuracy suite (`MXFP4_MID_T=1`, `0` errors):**
  - **GSM8K (1,319 questions, reasoning off, greedy):** **`94.24%`** (`1,243 / 1,319`, `0` errors, `1` truncated, `14.4 min` — exceeds prior MXFP4 references `94.09%` PR #42 and `93.78%` PR #49 / #54).
  - **Needle-in-a-haystack (`32K / 131K / 409K` at 10/50/90% depth):** **`12 / 12` PASS** (`repeat_identical: true`).
  - **Verbatim passage copy / echo (`30K` & `128K`, 219 words):** **`1.0 / 1.0` PASS**.
  - **Tokenizer parity:** `0 / 307` mismatches.
- **Standalone Trn2 SDK 2.34 hardware kernel validation (`28 / 28` checks PASS across `T = 16, 32, 64, 128, 256`):**
  - All 5 compiled kernels (`midt_T16_auto`, `midt_T32_auto`, `midt_T64_auto`, `midt_T128_auto`, `midt_T256_hw2`) pass `< 1e-4` relative error vs FP64 reference, `c0 == 0.0`, `<= 0.002 MB` spill.
  - **SA-2 far-exponent blocks:** `far_64`, `far_128`, `far_256` all pass (`rel_err = 2.44e-7–2.45e-7`, `99.93–99.94%` non-zero, `0` zeroed blocks).
  - **SA-3 FP32 expert accumulation:** `sa3_delta_T64 = 7.51e-5` PASS, `sa3_delta_T128 = 7.29e-5` PASS.
  - **Standalone speedups vs `pmf_Tm4`:** `T=64` `1.075×` (real) / `1.735×` (skew) / `3.050×` (hot); `T=128` `1.439×` (real) / `2.907×` (skew) / `4.503×` (hot); `T=256` `1,832.3 µs` (`real`).

## Disclosure & Why Flag Remains Default-OFF

1. This validation targets `C24` on the opt-in native MXFP4 + DSpark stack (`VLLM_NEURON_ERGO_EXPERTS_MXFP4=1`); `main` remains FP8 by default (`VLLM_NEURON_ERGO_MXFP4_MID_T=0` is bit-identical to `main`).
2. This run used `VLLM_NEURON_ERGO_DECODE_FLAT=1` (without `VLLM_NEURON_ERGO_VERIFY_BLOCK_ROWS=1` from #55) to isolate the MoE kernel delta against #52 cleanly; combining `MXFP4_MID_T=1` + `VERIFY_BLOCK_ROWS=1` across `C16 / C24 / C32` is tracked in follow-up work.
