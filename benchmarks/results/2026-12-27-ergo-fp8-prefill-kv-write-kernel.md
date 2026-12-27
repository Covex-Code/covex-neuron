# Amazon Ergo: Opt-In In-Place Single-Lane NKI Packed-FP8 Prefill K-Write Kernel (`VLLM_NEURON_ERGO_FP8_PREFILL_KV_WRITE_KERNEL`)

> **Internal and unofficial (isolated 16-layer Trn2 silicon A/B microbench + full 64-layer stacked `C24` & `C32` 1-hour zero-error AgentX validation; not a 6-point headline curve promotion).**

- **Date**: 2026-12-27
- **Hardware / SDK**: 1× `trn2.48xlarge` (16 Trainium2 chips, `TP=64, DCP=8, LNC=2`), vLLM `0.32.0`, `vllm-neuron` `0.32.0.1.3.0`, Neuron SDK `2.34` (`neuronx-cc` `2.29.16866.0+afdc7c06`, `nki` `0.8.0+44686950052.g5b291982`, `torch` `2.13.0+cpu`, `transformers` `5.17.0`)
- **Model**: `Amazon-FMR/Ergo` (`746d7568105afa62f08e88f7632cef007897e1be`, native 4-bit MXFP4 routed experts, `0` zeroed blocks, SA-2/SA-3/SA-4 compliant) + native BF16 `Amazon-FMR/Ergo-dspark` (`K=7`, `32,768` shipped window, `ring_slots=32`, `draft_kv_dtype=bfloat16`, real lossless acceptance)
- **Branch / Commit**: `feat/ergo-fp8-prefill-kv-write-kernel` (`8e6b809` on top of `main` `2d91d35`; flag `VLLM_NEURON_ERGO_FP8_PREFILL_KV_WRITE_KERNEL=0` by default)
- **Sanitized raw exports** (full 64-layer stacked `C24` & `C32` server validation):
  - `C24`: [`2026-12-27-ergo-fp8-prefill-kv-write-kernel/c24/profile_export.jsonl`](2026-12-27-ergo-fp8-prefill-kv-write-kernel/c24/profile_export.jsonl) (`765` records: `714/0` profiling OK/err, `15/36` warmup OK/err)
  - `C32`: [`2026-12-27-ergo-fp8-prefill-kv-write-kernel/c32/profile_export.jsonl`](2026-12-27-ergo-fp8-prefill-kv-write-kernel/c32/profile_export.jsonl) (`681` records: `614/0` profiling OK/err, `23/44` warmup OK/err)
  - Both reproduce every metric identically via `python3 -I benchmarks/agentx/score.py benchmarks/results/2026-12-27-ergo-fp8-prefill-kv-write-kernel/{c24,c32} --chips 16`.

## What Changed

When serving Ergo with packed FP8 global KV (`--kv-cache-dtype fp8_e4m3 --kv-cache-dtype-skip-layers sliding_window`, `fp8_packed_kv: true`), decode and speculative verify steps already write K rows into the packed `[pages, 1, block/2, D, 2]` pool in place through `kv_write_packed_k_kernel` (`contrib/models/ergo/src/kernels/kv_write.py`). Prefill chunks, however, still fell back to two-pass torch `_write_packed_k` (which slices even/odd lanes and scatters through torch ops), forcing pool-sized K layout copies and longer compile times across all 16 global layers on every prefill chunk.

Setting `VLLM_NEURON_ERGO_FP8_PREFILL_KV_WRITE_KERNEL=1` (off by default; requires `VLLM_NEURON_ERGO_KV_WRITE_KERNEL != 0`) routes prefill K writes on plain packed-FP8 global KV pools through two dedicated single-lane NKI kernel passes:
- `kv_write_packed_k_even_kernel` (lane 0 only, even positions) followed by `kv_write_packed_k_odd_kernel` (lane 1 only, odd positions), sharing `_kv_write_packed_k_body(K, k_new, slot, lanes)` in [`contrib/models/ergo/src/kernels/kv_write.py`](../../contrib/models/ergo/src/kernels/kv_write.py).
- Because each parity pass touches only one lane of any `(block, pos // 2)` pair and masks out non-owned DCP rows (`slot == -1` via `oob_mode.skip`), both LNC=2 cores update disjoint byte lanes in place with zero cross-core races and zero writes to null block 0.
- Registered in `contrib/models/ergo/src/switches.py`, `vllm_neuron/vllm/inductor_cache.py` (compile-cache fingerprint while on), and `contrib/models/ergo/README.md`.

## 1. Isolated 16-Layer Trn2 Silicon A/B Microbench (`VLLM_NEURON_ERGO_FP8_PREFILL_KV_WRITE_KERNEL=0 → 1`)

Measured directly on Trainium2 (`neuron:0`, `backend=neuron_native_lite`, `LNC=2`) in one `torch.compile(..., fullgraph=True)` graph across all **16 global Ergo layers** over a full served-size packed FP8 K pool (`N = 37,162` blocks, `block_size = 32`, `D = 128`, `50` timed iterations after `10` warmup, rotating `4` slot mappings), comparing `VLLM_NEURON_ERGO_FP8_PREFILL_KV_WRITE_KERNEL=0` (`torch_prefill`) against `=1` (`nki_prefill_single_lane`) and a `noop` harness floor. Both `dcp8` (~1/8 live rows, ~7/8 non-owned `-1` as in served `DCP=8`) and `full_live` (all rows live starting from odd offsets) were validated and timed on the same compiled graph:

| Workload (`16` global layers, `N=37,162` blocks) | `noop` (ms) | Torch (`=0`) median / net (ms) | **NKI (`=1`) median / net (ms)** | Gross / Net Delta | Speedup | Compile (`=0 → =1`) | Byte Parity (`1..N-1` & block 0) |
|---|---:|---:|---:|---:|---:|---:|---|
| **`dcp8`, `T = 2048` (served DCP=8 chunk)** | 0.126 | 2.054 / 1.928 | **1.468 / 1.343** | **−28.5% / −30.4%** | **1.40×** | `15.05 → 8.47 s` (**−43.7%**) | **PASS (`0` mismatches, block 0 untouched)** |
| **`full_live`, `T = 2048`** | 0.126 | 1.786 / 1.660 | **1.481 / 1.355** | **−17.1% / −18.4%** | **1.21×** | *(shared `T=2048` graph)* | **PASS (`0` mismatches, block 0 untouched)** |
| `dcp8`, `T = 512` (tail chunk) | 0.114 | 0.660 / 0.545 | **0.644 / 0.529** | **−2.4% / −2.9%** | **1.03×** | `14.22 → 9.44 s` (**−33.6%**) | **PASS (`0` mismatches, block 0 untouched)** |
| `full_live`, `T = 512` | 0.114 | 0.641 / 0.528 | 0.643 / 0.530 | +0.3% / +0.4% | 1.00× | *(shared `T=512` graph)* | **PASS (`0` mismatches, block 0 untouched)** |

- **Per-layer `dcp8 T = 2048` latency**: `128.35 → 91.76 µs/layer` (`−0.585 ms` across 16 global layers per chunk, `−28.5%` gross / `−30.4%` net of harness overhead).
- **Strict byte-level parity**: `0` mismatched bytes across blocks `1..37,161` vs. plain CPU reference across all four cases; poisoned block `0` (`13.0` FP8) remained 100% unmodified.

## 2. Full 64-Layer End-to-End Serving Validation (`C24` & `C32`, 1h Zero-Error AgentX)

> **Transparency note:** The full 64-layer `trn2.48xlarge` runs below exercised `VLLM_NEURON_ERGO_FP8_PREFILL_KV_WRITE_KERNEL=1` on a stacked native MXFP4 + split FP8-global/BF16-sliding KV + async Host RAM offload + BF16 DSpark `K=7` serving configuration (combining opt-in flags from `main` plus open PRs #56 and #59; exact server command listed below). These runs validate zero-error end-to-end stability, full accuracy, and production throughput at `512K` max context; the isolated delta attributable strictly to `VLLM_NEURON_ERGO_FP8_PREFILL_KV_WRITE_KERNEL=1` is reported in Section 1 above.

### Exact Server & Client Commands

```bash
export NEURON_SKIP_EFA_AFFINITY=1 NEURON_LOGICAL_NC_CONFIG=2
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=14400
export VLLM_SERVER_DEV_MODE=1 VLLM_NEURON_BACKEND=neuron_native TORCHINDUCTOR_AUTOGRAD_CACHE=1

# This PR (opt-in packed-FP8 prefill K-write kernel)
export VLLM_NEURON_ERGO_FP8_PREFILL_KV_WRITE_KERNEL=1

# Stacked opt-in MXFP4 + split FP8/BF16 KV + DSpark K=7 + host-prep flags (incl. PR #56 & PR #59)
export VLLM_NEURON_ERGO_EXPERTS_MXFP4=1 VLLM_NEURON_ERGO_MXFP4_POST_SCALE=1
export VLLM_NEURON_ERGO_MXFP4_CTE_OPT=1 VLLM_NEURON_ERGO_MXFP4_MID_T=1
export VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION=0.45
export VLLM_NEURON_KV_SPLIT_POOL=1 VLLM_NEURON_KV_SPLIT_SLIDING_BLOCKS=16000
export VLLM_NEURON_DSPARK_STACK=1 VLLM_NEURON_ERGO_FP8_PREFILL_GATHER=1
export VLLM_NEURON_ERGO_FP8_DECODE_CLAMP_NARROW=1 VLLM_NEURON_ERGO_FP8_DECODE_HOIST_INDEX=1
export VLLM_NEURON_ERGO_FP8_DECODE_LANE_SCATTER=1 VLLM_NEURON_PREFILL_TAIL_BUCKETS="512"
export VLLM_NEURON_ERGO_VERIFY_BLOCK_ROWS=1 VLLM_NEURON_ERGO_VERIFY_BLOCK_SWA=1
export VLLM_NEURON_ERGO_VERIFY_BLOCK_TIERED=1 VLLM_NEURON_ERGO_DECODE_FLAT=0
export VLLM_NEURON_ERGO_VERIFY_ATTN=rows VLLM_NEURON_ERGO_FUSED_NORM_GATE=1
export VLLM_NEURON_DSPARK_WINDOW=32768 VLLM_NEURON_DSPARK_GROUP_RING=1
export VLLM_NEURON_DSPARK_RING_KERNEL=1 VLLM_NEURON_DSPARK_RING_LNC2=1
export VLLM_NEURON_DSPARK_RING_PREFIX_CACHE=1 VLLM_NEURON_DSPARK_RING_EXTRA_SLOTS=0
export VLLM_NEURON_DSPARK_RING_HOST_SLOTS=32 VLLM_NEURON_DSPARK_ROWS="32,64,128"
export VLLM_NEURON_DSPARK_ROWS_SHARE_PAD=1 VLLM_NEURON_DSPARK_CONFIDENCE_ADAPTIVE=1
export VLLM_NEURON_DSPARK_CONF_MIN_PROB=0.15
export VLLM_NEURON_ERGO_FP32_REDUCE=all VLLM_NEURON_ERGO_EMBED_DTYPE=bf16
export VLLM_NEURON_DRAFT_ALIAS_BEFORE_LOAD=1 VLLM_NEURON_ERGO_HEAD_ROWS=1
export VLLM_NEURON_ERGO_ROUTE_LOCAL=1 VLLM_NEURON_ERGO_PREFILL_SPLIT_REDUCE=1
export VLLM_NEURON_ERGO_PREFILL_QKV_PE_TRANSPOSE=1 VLLM_NEURON_ERGO_OPROJ_FP32_OUT=1
export VLLM_NEURON_CP_SEG_MAX=0 VLLM_NEURON_ERGO_TKG_DGE=auto
export VLLM_NEURON_INPUT_BATCH_CACHE=1 VLLM_NEURON_TAIL_TOKEN_IDS=1
export VLLM_NEURON_SPEC_PREP_CACHE=1 VLLM_NEURON_SWA_TABLE_ON_DEMAND=1
export VLLM_NEURON_SPEC_STATS_EVERY=0

vllm serve /path/to/Ergo --tokenizer /path/to/ergo-tok --served-model-name ergo \
  --tensor-parallel-size 64 --decode-context-parallel-size 8 \
  --max-model-len 524288 --max-num-batched-tokens 2048 --max-num-seqs 32 \
  --enable-chunked-prefill --enable-prefix-caching --enable-prompt-tokens-details \
  --async-scheduling \
  --kv-cache-dtype fp8_e4m3 --kv-cache-dtype-skip-layers sliding_window \
  --gpu-memory-utilization 0.65 \
  --speculative-config '{"method": "dspark", "model": "/path/to/Ergo-dspark", "num_speculative_tokens": 7}' \
  --kv-transfer-config '{"kv_connector": "OffloadingConnector", "kv_role": "kv_both", "kv_load_failure_policy": "recompute", "kv_connector_extra_config": {"cpu_bytes_to_use": 549755813888, "xfer_mode": "async"}}' \
  --additional-config '{"neuron_config": {"on_device_sampling_config": {}, "num_batched_tokens_buckets": [2048], "kv_segment_size_buckets": [2048], "num_seqs_buckets": [8, 24, 32], "decode_context_length_buckets": [65536], "decode_grid_buckets": [[8, 65536], [8, 524288], [24, 524288], [32, 524288]], "kv_cache_overcommit": true, "fp8_packed_kv": true, "prefill_chunks_per_decode_step": 1, "decode_target_ms": 150, "ttft_guard_s": 10.0, "ttft_guard_target_ms": 0.0, "waiting_order": "hit_first", "waiting_order_age_s": 120, "prefix_refresh_s": 10, "prefill_pass_tokens": 2048}}' \
  --port 8000

# Client (agentx-harness 1.0.12 with pyarrow==26.0.1; run at --concurrency 24 and --concurrency 32)
curl -sf -X POST http://localhost:8000/reset_prefix_cache
agentx profile --url http://localhost:8000 --endpoint /v1/chat/completions --model ergo \
  --tokenizer /path/to/ergo-tok --max-context-length 524288 --concurrency 24 \
  --public-dataset semianalysis_cc_traces_weka_062126 --warmup-requests-per-lane 1 \
  --output-artifact-dir ./artifacts
```

### Full-Hour AgentX Results (`score.py --chips 16`)

| Metric | `C24` (1h, 0 err) | `C32` (1h, 0 err) |
|---|---:|---:|
| **Total throughput (incl. cached input)** | **1,330.7 tok/s/chip** (`8.260M/$` SA TCO / `2.143M/$` AWS CB) | **1,199.0 tok/s/chip** (`7.442M/$` SA TCO / `1.931M/$` AWS CB) |
| **Output throughput** | **8.472 tok/s/chip** (`135.56 tok/s`) | **7.134 tok/s/chip** (`114.15 tok/s`) |
| **P90 decode interactivity (`1000 / P90 ITL`)** | **4.442 tok/s/u** (mean `6.82`) | **3.376 tok/s/u** (mean `5.65`) |
| **P90 E2E-normalized interactivity** | **3.018 tok/s/u** (`P50 5.833`, mean `4.058`) | **1.507 tok/s/u** (`P50 3.969`, mean `2.758`) |
| ITL p50 / p90 | `137.19 / 225.12 ms` | `157.85 / 296.21 ms` |
| TTFT p50 / p90 | `5.38 / 35.56 s` | `11.88 / 124.93 s` |
| E2E p50 / p90 | `47.60 / 256.70 s` | `75.55 / 314.05 s` |
| Mean input / output tokens | `107,309 / 688` | `112,655 / 674` |
| Profiling window / OK / Errors | `3,621.7 s / 714 / 0` | `3,627.1 s / 614 / 0` |
| Warmup OK / Errors | `15 / 36` *(warmup-only `InvalidInferenceResultError`)* | `23 / 44` *(warmup-only `InvalidInferenceResultError`)* |
| Combined prefix cache hit / KV usage (avg / peak) | `94.5%` / `40.2%` (`59.1%` peak) | `93.8%` / `56.2%` (`72.2%` peak) |
| Mean draft acceptance length / Preemptions | `3.010` / `0` | `2.727` / `0` |

### Server Telemetry Highlights
- **HBM & KV capacity**: `9.53 GiB/core` native MXFP4 Ergo weights (`0` zeroed blocks) + `0.37 GiB/core` BF16 DSpark drafter (`9.90 GiB/core` total); `420.2 MB/core` 32K split-ring (`effective_window=32768`, `meets_shipped_window=true`, `draft_kv_dtype=bfloat16`); **`6,996,992` HBM KV tokens** (`43,332` split-pool ids = `27,332` FP8 global + `16,000` BF16 sliding) + `480.00 GiB` async Host RAM offload (`0` OOMs, `0` preemptions).

## Accuracy & Unit Verification

- **Full 64-layer `trn2.48xlarge` greedy accuracy suite (`0` errors):**
  - **GSM8K (1,319 questions, reasoning off, greedy):** **`94.69%`** (`1,249 / 1,319`, `0` errors, `0` truncated, `11.8 min`).
  - **Needle-in-a-haystack (`32K / 131K / 403K` at 10/50/90% depth):** **`12 / 12` PASS** (`repeat_identical: true`).
  - **Verbatim passage copy / echo (`30K` & `128K`, 219 words):** **`1.0 / 1.0` PASS**.
  - **Tokenizer parity:** `0 / 307` mismatches.
- **Unit & NKI Simulator Tests (`contrib/models/ergo/test/unit/test_nki_sim_kv_write.py`):**
  - Verifies two-pass single-lane `kv_write_packed_k_even_kernel` + `kv_write_packed_k_odd_kernel` against torch `_write_packed_k` byte-for-byte across multi-tile 512-token chunks, DCP=8 non-owned `-1` rows, odd start offsets (`start ∈ {0, 5, 31}`), packed second-request tails, and reverse-order LNC=2 core execution (`core 1` before `core 0`), plus null block-0 invariance, compile-cache fingerprinting, and default-OFF restoration.

## Disclosure & Why Flag Remains Default-OFF

1. `VLLM_NEURON_ERGO_FP8_PREFILL_KV_WRITE_KERNEL` remains `0` by default to keep stock `main` behavior unchanged; it applies only when serving plain packed-FP8 global KV (`fp8_packed_kv: true`) with `VLLM_NEURON_ERGO_KV_WRITE_KERNEL=1`.
2. Standalone speedup and byte-exactness are isolated in the 16-layer Trn2 silicon microbench (`−28.5%` gross / `−30.4%` net at `dcp8 T=2048`, `−43.7%` compile time, `0` mismatches); full-server AgentX `C24` & `C32` runs validate the kernel end-to-end on the stacked opt-in serving configuration without promoting a 6-point public curve.
