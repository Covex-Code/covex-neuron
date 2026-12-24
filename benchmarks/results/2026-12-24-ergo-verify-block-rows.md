# Amazon Ergo: Opt-In Grouped-Block DCP Verify Attention for `VLLM_NEURON_DSPARK_ROWS`

> **Internal and unofficial (`C24` 1-hour validation; not a 6-point headline curve promotion).**

- **Date**: 2026-12-24
- **Hardware / SDK**: 1× `trn2.48xlarge` (16 Trainium2 chips, `TP=64, DCP=8, LNC=2`), vLLM `0.32.0`, `vllm-neuron` `0.32.0.1.3.0`, Neuron SDK `2.34` (`neuronx-cc` `2.29.16866.0+afdc7c06`, `nki` `0.8.0+44686950052.g5b291982`, `torch` `2.13.0+cpu`, `transformers` `5.17.0`)
- **Model**: `Amazon-FMR/Ergo` (`746d7568105afa62f08e88f7632cef007897e1be`, MXFP4 → FP8 E5M2 routed experts, `0` zeroed blocks, SA-3 FP32 prefill MoE accumulation, SA-4 FP32 collectives) + native BF16 `Amazon-FMR/Ergo-dspark` (`K=7`, `32,768` shipped window, `ring_slots=24`, `draft_kv_dtype=bfloat16`, real lossless acceptance)
- **Measured commit**: `feat/ergo-verify-block-rows` (measured at `a4baaa3` based on `f6ea701`; rebased cleanly onto `origin/main` `78acc3a` at `3bf8454` with zero kernel/attention/runner changes; flag `VLLM_NEURON_ERGO_VERIFY_BLOCK_ROWS=0` by default)
- **Sanitized raw export**: [`2026-12-24-ergo-verify-block-rows/c24/profile_export.jsonl`](2026-12-24-ergo-verify-block-rows/c24/profile_export.jsonl) (`509` records: `458/0` profiling OK/err, `15/36` warmup OK/err; reproduces every score identically via `python3 -I benchmarks/agentx/score.py benchmarks/results/2026-12-24-ergo-verify-block-rows/c24 --chips 16`)

## What Changed

When serving DSpark speculative decoding with a fixed verify row budget (`VLLM_NEURON_DSPARK_ROWS=32,64,128`), each running request can hold a different number of draft tokens in the same step (`1..K+1` tokens per request). Previously, the 16 global DCP attention layers expanded every token into an independent 1-token row, reading each request's long-context global KV cache up to `K + 1` (`8×`) redundantly per step (`128` full KV reads for `24` requests).

Setting `VLLM_NEURON_ERGO_VERIFY_BLOCK_ROWS=1` (off by default) packs each request's anchor + draft tokens into a fixed-shape `[num_blocks, block_s]` request-aligned block (`block_s <= 8`, power of 2 dividing `P_MAX / q_heads = 16`, so `num_blocks == padded_reqs` for `K <= 7`) and masks unused lanes in `gen_dcp_verify_mask`. Each global DCP layer now reads every request's KV cache **once per block** instead of once per row (`5.33×` less KV read at `(24, 128)`, `8.0×` less at `(16, 128)` and `(8, 64)`), works for both FP8 and BF16 global KV caches, and leaves sliding-window layers, DSpark scheduling, and `--async-scheduling` unchanged.

## Exact Server & Client Commands

```bash
export NEURON_SKIP_EFA_AFFINITY=1 NEURON_LOGICAL_NC_CONFIG=2
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=14400
export VLLM_SERVER_DEV_MODE=1 VLLM_NEURON_BACKEND=neuron_native TORCHINDUCTOR_AUTOGRAD_CACHE=1
export VLLM_NEURON_ERGO_EXPERTS_MXFP4=0 VLLM_NEURON_ERGO_EXPERT_FP8=e5m2
export VLLM_NEURON_ERGO_FP32_REDUCE=all VLLM_NEURON_ERGO_PREFILL_FP32_ACC=1
export VLLM_NEURON_KV_SPLIT_POOL=1 VLLM_NEURON_KV_SPLIT_SLIDING_BLOCKS=4000
export VLLM_NEURON_DSPARK_STACK=1 VLLM_NEURON_DSPARK_WINDOW=32768
export VLLM_NEURON_DSPARK_GROUP_RING=1 VLLM_NEURON_DSPARK_RING_KERNEL=1
export VLLM_NEURON_DSPARK_ROWS=32,64,128 VLLM_NEURON_ERGO_VERIFY_ATTN=rows
export VLLM_NEURON_ERGO_DECODE_FLAT=0 VLLM_NEURON_ERGO_PREFILL_SPLIT_REDUCE=1
export VLLM_NEURON_ERGO_FP8_PREFILL_GATHER=1 VLLM_NEURON_ERGO_HEAD_ROWS=1
export VLLM_NEURON_ERGO_ROUTE_LOCAL=1 VLLM_NEURON_ERGO_EMBED_DTYPE=bf16
export VLLM_NEURON_DRAFT_ALIAS_BEFORE_LOAD=1 VLLM_NEURON_ERGO_PREFILL_QKV_PE_TRANSPOSE=1
export VLLM_NEURON_ERGO_OPROJ_FP32_OUT=1 VLLM_NEURON_CP_SEG_MAX=1024
export VLLM_NEURON_ERGO_FP8_DECODE_CLAMP_NARROW=1 VLLM_NEURON_ERGO_FP8_DECODE_HOIST_INDEX=1
export VLLM_NEURON_ERGO_FP8_DECODE_LANE_SCATTER=1 VLLM_NEURON_ERGO_FUSED_NORM_GATE=1
export VLLM_NEURON_INPUT_BATCH_CACHE=1 VLLM_NEURON_TAIL_TOKEN_IDS=1
export VLLM_NEURON_SPEC_PREP_CACHE=1 VLLM_NEURON_SWA_TABLE_ON_DEMAND=1
export VLLM_NEURON_SPEC_STATS_EVERY=0
export VLLM_NEURON_ERGO_VERIFY_BLOCK_ROWS=1   # 0 for baseline control

vllm serve /path/to/Ergo --tokenizer /path/to/ergo-tok --served-model-name ergo \
  --tensor-parallel-size 64 --decode-context-parallel-size 8 \
  --max-model-len 524288 --max-num-batched-tokens 2048 --max-num-seqs 24 \
  --enable-chunked-prefill --enable-prefix-caching --enable-prompt-tokens-details \
  --async-scheduling \
  --kv-cache-dtype fp8_e4m3 --kv-cache-dtype-skip-layers sliding_window \
  --gpu-memory-utilization 0.80 \
  --speculative-config '{"method": "dspark", "model": "/path/to/Ergo-dspark", "num_speculative_tokens": 7}' \
  --kv-transfer-config '{"kv_connector": "OffloadingConnector", "kv_role": "kv_both", "kv_load_failure_policy": "recompute", "kv_connector_extra_config": {"cpu_bytes_to_use": 549755813888, "xfer_mode": "async"}}' \
  --additional-config '{"neuron_config": {"on_device_sampling_config": {}, "num_batched_tokens_buckets": [2048], "kv_segment_size_buckets": [2048], "num_seqs_buckets": [8, 24], "decode_context_length_buckets": [262144], "kv_cache_overcommit": true, "fp8_packed_kv": true, "prefill_chunks_per_decode_step": 1, "decode_target_ms": 120, "waiting_order": "hit_first", "waiting_order_age_s": 120, "prefix_refresh_s": 10, "prefill_pass_tokens": 2048}}' \
  --port 8000

# Client (agentx-harness 1.0.12 with pyarrow==26.0.1)
curl -sf -X POST http://localhost:8000/reset_prefix_cache
agentx profile --url http://localhost:8000 --endpoint /v1/chat/completions --model ergo \
  --tokenizer /path/to/ergo-tok --max-context-length 524288 --concurrency 24 \
  --public-dataset semianalysis_cc_traces_weka_062126 --warmup-requests-per-lane 1 \
  --output-artifact-dir ./artifacts
```

## 1-Hour AgentX `C24` Results (512K context, scored with `benchmarks/agentx/score.py --chips 16`)

Tested on clean `main` FP8 D-Stack (all Batch 1+2 kernel flags from #53 OFF), compared against upstream `main`'s published Dec 20 D-Stack `C24` reference ([`2026-12-20-ergo-dstack-c24.md`](2026-12-20-ergo-dstack-c24.md)):

| Metric | Upstream D-Stack Ref (2026-12-20) | **This PR (`VERIFY_BLOCK_ROWS=1`, 2026-12-24)** | Change |
|---|---:|---:|---:|
| **P90 decode interactivity (`1000 / P90 ITL`)** | 6.283 tok/s/u | **7.494 tok/s/u** | **+19.3%** |
| **P90 E2E-normalized interactivity** | 0.604 tok/s/u | **0.723 tok/s/u** | **+19.7%** |
| **P50 E2E-normalized interactivity** | 3.509 tok/s/u | **5.501 tok/s/u** | **+56.8%** |
| ITL p50 / p90 | 124.43 / 159.16 ms | **97.63 / 133.44 ms** | **−21.5% / −16.2%** |
| TTFT p50 / p90 | 56.30 / 268.17 s | **15.85** / 398.84 s | **−71.8%** / +48.7% |
| E2E p50 / p90 | 128.09 / 439.21 s | **66.08** / 516.35 s | **−48.4%** / +17.6% |
| **Output throughput** | 5.232 tok/s/chip | **5.993 tok/s/chip** (`95.89 tok/s`) | **+14.5%** |
| **Total throughput (incl. cached input)** | 838.0 tok/s/chip | **911.5 tok/s/chip** (`5.658M/$` TCO) | **+8.8%** |
| Mean input / output tokens | 116,531 / 732 | 114,580 / 758 | −1.7% / +3.6% |
| Profiling window / OK / Errors | 3,629.5 s / 415 / 0 | **3,622.1 s / 458 / 0** | **+10.4% reqs, 0 err** |
| Warmup OK / Errors | 18 / 33 | 15 / 36 | Warmup-only (`InvalidInferenceResultError`) |

### Direct Same-Instance Control Comparison (Matched First-25 Profiling Requests)

Pass 2 (`VLLM_NEURON_ERGO_VERIFY_BLOCK_ROWS=0`, identical settings & shared `VLLM_CACHE_ROOT`) started back-to-back on the same `trn2.48xlarge`, completed warmup with `0` errors, and processed `25` profiling requests (`02:34` into profiling) before the Spot instance was reclaimed. Comparing the matched first `25` profiling requests (`ISL p50/p90 = 102K/226K`, `OSL p50/p90 = 205–208/393`, `kv_usage = 36%`) on the same instance:

| Matched First-25 Metric (Same Instance) | Baseline (`VERIFY_BLOCK_ROWS=0`) | **Candidate (`VERIFY_BLOCK_ROWS=1`)** | Change |
|---|---:|---:|---:|
| **ITL p50 / p90 / mean** | `76.10 / 99.22 / 77.80 ms` | **`55.84 / 80.23 / 59.41 ms`** | **−26.6% / −19.1% / −23.6%** |
| **E2E request latency p50 / p90** | `20.17 / 38.45 s` | **`16.43 / 28.15 s`** | **−18.6% / −26.8%** |
| **Decode `1/tpot` (`p50 / p75 / p95 / p99`)** | `13 / 15 / 19 / 22 tok/s/u` | **`18 / 20 / 27 / 30 tok/s/u`** | **+33% to +42%** |
| **Live server output throughput (`02:30`)** | `58 tok/s` | **`72 tok/s`** | **+24.1%** |

### Server Telemetry Highlights (`VERIFY_BLOCK_ROWS=1`)
- **KV cache & DSpark ring:** `2,259,712` HBM KV tokens (`KV split pool`: global `G=8827` FP8 + sliding `S=4000` BF16), `DSPARK_WINDOW_RECORD` `effective_window=32768`, `meets_shipped_window=true`, `draft_kv_dtype=bfloat16`, `ring_slots=24` (`336.2 MB/core`).
- **Host step trace (`VLLM_NEURON_HOST_TRACE`, 64 ranks):** `prepare_p50_ms = 3.1–3.5 ms` (`92–94%` zero-sync decode steps, zero host regression from cached per-group block tensors); `5,816` verify steps hit `(padded_reqs=24, graph_rows=128, 512K)` (`5.33×` KV read reduction) and `3,461` hit `(padded_reqs=8, graph_rows=64, 512K)` (`8.0×` KV read reduction).
- **DSpark real acceptance (`K=7`, `32,768` window, BF16 draft KV):** steady-state mean acceptance length `3.50–4.01` tokens/step, `40.7%` HBM prefix cache hit rate, `80.6%` external Host RAM prefix cache hit rate, `0` OOMs, `0` profiling errors across all `458` requests.

## Accuracy & Off-Device Verification

- **Full 64-layer `trn2.48xlarge` greedy accuracy suite (`VERIFY_BLOCK_ROWS=1`, `0` errors):**
  - **GSM8K (1,319 questions, reasoning off, greedy):** **`94.62%`** (`1,248 / 1,319`, `0` errors — matches/exceeds Dec 20 D-Stack reference `94.54%` = `1,247 / 1,319`).
  - **Needle-in-a-haystack (`32K / 131K / 409K` at 10/50/90% depth):** **`12 / 12` PASS** (`repeat_identical: true`).
  - **Verbatim passage copy / echo (`30K` & `128K`, 219 words):** **`1.0 / 1.0` PASS**.
  - **Tokenizer parity:** `0 / 307` mismatches.
- **Unit, multi-rank NKI simulator, and Trn2 LNC=2 BIRSim (real `vLLM 0.32 / nkilib 2.34`):**
  - **336 / 336** unit tests PASS (`test_dspark_verify_block_rows.py`, `test_dspark_verify_block.py`, `test_dspark_rows_model.py`, `test_dcp_block_verify_limit.py`) + **6 / 6** `test_inductor_cache_switches.py` PASS.
  - Real `nkilib attention_block_tkg` `nki.multi_rank_simulate` (`CPCollectiveMode.ALL_TO_ALL`, ragged blocks + all-zero padding block): `W=4` PASS (`max_live_err=0.00282`, `max_pad_abs=0.000000`) and `W=8` PASS (`max_live_err=0.00347`, `max_pad_abs=0.000000`).
  - Real Trn2 LNC=2 `StandaloneKernel` BIRSim at full Ergo `B=8, S=8, s_prior=32768 (262K)` with masked C24-like 5-tok/req + all-zero padding block: **BF16 KV (`fp8=False`) PASS** and **FP8 KV (`fp8=True`) PASS**, `shape=(64, 8192)`, 100% finite.

## Disclosure & Why Flag Remains Default-OFF

1. Same-instance Pass 2 (`VERIFY_BLOCK_ROWS=0`) was interrupted by Spot reclaim after `25` profiling requests (`02:34`), so the full 1-hour table compares against the published Dec 20 D-Stack reference (separate instance, `decode_target_ms` / `DSPARK_ROWS=32,64` / `num_seqs_buckets=[4, 8, 24]`), supplemented by the matched first-25 same-instance comparison.
2. Under the tighter `decode_target_ms=120` decode-priority scheduler setting, `TTFT p90` (`398.8 s` vs `268.2 s`) and `E2E p90` (`516.4 s` vs `439.2 s`) reflect tail prefill queuing on the higher request throughput (`458` vs `415` reqs) while median TTFT drops `3.55×` (`56.3 → 15.85 s`) and P90 E2E-normalized interactivity rises `+19.7%` (`0.604 → 0.723`).
3. The flag stays opt-in (`0` default, bit-identical to `main`) until full 1-hour same-instance A/B across `C1–C32` and MXFP4 + DSpark validation complete.
