# Amazon Ergo / vLLM-Neuron: Split-Pool Prefix Refresh Integrity & Duplicate Host-Prep Elimination

> **Internal and unofficial (`498/498` CPU unit tests + full 64-layer stacked `C24` & `C32` 1-hour zero-error AgentX validation and full greedy accuracy suite; not a 6-point headline curve promotion).**

- **Date**: 2026-12-29
- **Hardware / SDK**: 1× `trn2.48xlarge` (16 Trainium2 chips, `TP=64, DCP=8, LNC=2`), vLLM `0.32.0`, `vllm-neuron` `0.32.0.1.3.0`, Neuron SDK `2.34` (`neuronx-cc` `2.29.16866.0+afdc7c06`, `nki` `0.8.0+44686950052.g5b291982`, `torch` `2.13.0+cpu`, `transformers` `5.17.0`)
- **Model**: `Amazon-FMR/Ergo` (`746d7568105afa62f08e88f7632cef007897e1be`, native 4-bit MXFP4 routed experts, `0` zeroed blocks, SA-2/SA-3/SA-4 compliant) + native BF16 `Amazon-FMR/Ergo-dspark` (`K=7`, `32,768` shipped window, `ring_slots=32`, `draft_kv_dtype=bfloat16`, real lossless acceptance)
- **Branch / Commit**: `fix/split-pool-prefix-refresh-and-host-prep` (`8ae9ec7` on top of `main` `169a744`)
- **Sanitized raw exports** (full 64-layer stacked `C24` & `C32` server validation):
  - `C24`: [`2026-12-29-ergo-split-pool-refresh-and-host-prep/c24/profile_export.jsonl`](2026-12-29-ergo-split-pool-refresh-and-host-prep/c24/profile_export.jsonl) (`827` records: `776/0` profiling OK/err, `18/33` warmup OK/err)
  - `C32`: [`2026-12-29-ergo-split-pool-refresh-and-host-prep/c32/profile_export.jsonl`](2026-12-29-ergo-split-pool-refresh-and-host-prep/c32/profile_export.jsonl) (`723` records: `656/0` profiling OK/err, `18/49` warmup OK/err)
  - Both reproduce every metric identically via `python3 -I benchmarks/agentx/score.py benchmarks/results/2026-12-29-ergo-split-pool-refresh-and-host-prep/{c24,c32} --chips 16`.

## What Changed

Four targeted reliability and host-prep fixes (no new environment flags):

1. **Prevent silent cross-pool free-list corruption under `VLLM_NEURON_KV_SPLIT_POOL=1` (`vllm_neuron/vllm/core/hit_first.py`, `vllm_neuron/vllm/core/scheduler.py`):**
   - `KVCacheBlock` has no `.pool` attribute, so `getattr(block, "pool", None) in (None, pool)` in `move_hit_blocks_to_mru()` previously matched blocks from *both* `global_pool` and `sliding_pool`. Whenever `waiting_order=hit_first` (`_protect_hit_paths`) or `prefix_refresh_s` (`_refresh_waiting_prefixes`) ran with split KV pools enabled, free sliding-window blocks were unlinked from `sliding_pool.free_block_queue` (without updating `sliding_pool.num_free_blocks`) and spliced onto `global_pool.free_block_queue`.
   - Fix: resolve each KV group's owning `BlockPool` via `group_pools` (`[sub.block_pool for sub in coordinator.single_type_managers]`) and verify ownership via `owner.blocks[block_id] is block` (defensively blocking cross-pool splicing even if `group_pools` is omitted). Both pools refresh their own MRU free queues cleanly, and `_protect_hit_paths` tracks `sliding_pool.free_block_queue.num_free_blocks` in its change stamp.
2. **Skip duplicate `_prepare_model_input()` after composition-change async materialization (`vllm_neuron/vllm/worker/neuron_model_runner.py`):**
   - On batch-composition-change steps under `--async-scheduling`, `execute_model()` already materializes the previous async output before the first `_prepare_model_input()`. Checking `self._async_output_materialized_this_step` in the `swap_declined` fallback prevents re-running `_prepare_model_input()` a second time, running only `_apply_async_fallback_token_fixup()` instead. For non-materialized `swap_declined` steps (such as non-spec `_use_async_reorder()` decode-to-prefill transitions), `_materialize_pending_async_output()` still drains the pending output while pure-prefill rows skip the redundant `_prepare_model_input()`.
3. **Slim `T <= 512` MXFP4 CTE prefill (`contrib/models/ergo/src/moe.py`):**
   - Pass `max_block_tiles=2 if x.shape[0] <= 512 else 4` to `ergo_moe_cte_mx_opt_kernel` so `T <= 512` tail chunks omit the `B=512` loop (unreachable for `T <= 256` and rarely hit at `T = 512`, where two `B=256` tiles remain exact).
4. **Align two stale unit test stubs on `main` (`test/unit/vllm/test_kv_cache_dtype_skip_layers.py`, `test/unit/vllm/test_spec_prep_cache.py`):**
   - Mock `nmr.make_input_batch` (restoring 8 `test/unit/vllm/test_split_kv_pool.py` tests) and initialize `_SpyDSpark._prefix_cache_on = False` and `_SpyDSpark._async_drain_fn = None` (restoring 2 `test/unit/vllm/test_spec_prep_cache.py` tests).

## 1. Full 64-Layer End-to-End Serving Validation (`C24` & `C32`, 1h Zero-Error AgentX)

> **Transparency note:** The full 64-layer `trn2.48xlarge` runs below validated these fixes on a stacked native MXFP4 + split FP8-global/BF16-sliding KV (`S=19,000`) + 480 GiB async Host RAM offload + BF16 DSpark `K=7` serving configuration (including opt-in flags from open PR #63 such as `VLLM_NEURON_DSPARK_ROWS_SKIP_NO_SPEC=1` and `num_batched_tokens_buckets=[4096]`; exact server command listed below). These runs validate zero-error end-to-end stability, full accuracy, clean split-pool prefix caching (`91.7%` HBM prefix hit at `C32`), and single-pass prefill host prep (`3.17–4.05 ms` median across `64K–512K` contexts).

### Exact Server & Client Commands

```bash
export NEURON_SKIP_EFA_AFFINITY=1 NEURON_LOGICAL_NC_CONFIG=2
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=14400
export VLLM_SERVER_DEV_MODE=1 VLLM_NEURON_BACKEND=neuron_native TORCHINDUCTOR_AUTOGRAD_CACHE=1

# Stacked opt-in MXFP4 + split FP8/BF16 KV + DSpark K=7 + host-prep flags (incl. PR #63)
export VLLM_NEURON_ERGO_EXPERTS_MXFP4=1 VLLM_NEURON_ERGO_MXFP4_POST_SCALE=1
export VLLM_NEURON_ERGO_MXFP4_CTE_OPT=1 VLLM_NEURON_ERGO_MXFP4_MID_T=1
export VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION=0.45
export VLLM_NEURON_KV_SPLIT_POOL=1 VLLM_NEURON_KV_SPLIT_SLIDING_BLOCKS=19000
export VLLM_NEURON_DSPARK_STACK=1 VLLM_NEURON_ERGO_FP8_PREFILL_GATHER=1
export VLLM_NEURON_ERGO_FP8_PREFILL_KV_WRITE_KERNEL=1 VLLM_NEURON_ERGO_FP8_PREFILL_BF16=1
export VLLM_NEURON_ERGO_FP8_DECODE_CLAMP_NARROW=1 VLLM_NEURON_ERGO_FP8_DECODE_HOIST_INDEX=1
export VLLM_NEURON_ERGO_FP8_DECODE_LANE_SCATTER=1
export VLLM_NEURON_PREFILL_TAIL_BUCKETS="512,2048"
export VLLM_NEURON_ERGO_VERIFY_BLOCK_ROWS=1 VLLM_NEURON_ERGO_VERIFY_BLOCK_SWA=1
export VLLM_NEURON_ERGO_VERIFY_BLOCK_TIERED=1 VLLM_NEURON_ERGO_DECODE_FLAT=0
export VLLM_NEURON_ERGO_VERIFY_ATTN=rows VLLM_NEURON_ERGO_FUSED_NORM_GATE=1
export VLLM_NEURON_DSPARK_WINDOW=32768 VLLM_NEURON_DSPARK_GROUP_RING=1
export VLLM_NEURON_DSPARK_RING_KERNEL=1 VLLM_NEURON_DSPARK_RING_LNC2=1
export VLLM_NEURON_DSPARK_RING_PREFIX_CACHE=1 VLLM_NEURON_DSPARK_RING_EXTRA_SLOTS=0
export VLLM_NEURON_DSPARK_RING_HOST_SLOTS=32 VLLM_NEURON_DSPARK_ROWS="32,64,128"
export VLLM_NEURON_DSPARK_ROWS_SHARE_PAD=1 VLLM_NEURON_DSPARK_ROWS_SKIP_NO_SPEC=1
export VLLM_NEURON_DSPARK_CONFIDENCE_ADAPTIVE=1 VLLM_NEURON_DSPARK_CONF_MIN_PROB=0.08
export VLLM_NEURON_INTERLEAVE_ITL_GUARD=1 VLLM_NEURON_INTERLEAVE_ITL_GUARD_OSL=64
export VLLM_NEURON_INTERLEAVE_MAX_DECODE_STEPS=6 VLLM_NEURON_INTERLEAVE_SUBCHUNK_TOKENS=0
export VLLM_NEURON_ERGO_FP32_REDUCE=all VLLM_NEURON_ERGO_EMBED_DTYPE=bf16
export VLLM_NEURON_DRAFT_ALIAS_BEFORE_LOAD=1 VLLM_NEURON_ERGO_HEAD_ROWS=1
export VLLM_NEURON_ERGO_ROUTE_LOCAL=1 VLLM_NEURON_ERGO_PREFILL_SPLIT_REDUCE=1
export VLLM_NEURON_ERGO_PREFILL_QKV_PE_TRANSPOSE=1 VLLM_NEURON_ERGO_OPROJ_FP32_OUT=1
export VLLM_NEURON_CP_SEG_MAX=2048 VLLM_NEURON_ERGO_TKG_DGE=auto
export VLLM_NEURON_INPUT_BATCH_CACHE=1 VLLM_NEURON_TAIL_TOKEN_IDS=1
export VLLM_NEURON_SPEC_PREP_CACHE=1 VLLM_NEURON_SWA_TABLE_ON_DEMAND=1
export VLLM_NEURON_SPEC_STATS_EVERY=0

vllm serve /path/to/Ergo --tokenizer /path/to/ergo-tok --served-model-name ergo \
  --tensor-parallel-size 64 --decode-context-parallel-size 8 \
  --max-model-len 524288 --max-num-batched-tokens 4096 --max-num-seqs 32 \
  --enable-chunked-prefill --enable-prefix-caching --enable-prompt-tokens-details \
  --async-scheduling \
  --kv-cache-dtype fp8_e4m3 --kv-cache-dtype-skip-layers sliding_window \
  --gpu-memory-utilization 0.66 \
  --speculative-config '{"method": "dspark", "model": "/path/to/Ergo-dspark", "num_speculative_tokens": 7}' \
  --kv-transfer-config '{"kv_connector": "OffloadingConnector", "kv_role": "kv_both", "kv_load_failure_policy": "recompute", "kv_connector_extra_config": {"cpu_bytes_to_use": 549755813888, "xfer_mode": "async"}}' \
  --additional-config '{"neuron_config": {"on_device_sampling_config": {}, "num_batched_tokens_buckets": [4096], "kv_segment_size_buckets": [2048], "num_seqs_buckets": [8, 24, 32], "decode_context_length_buckets": [65536], "decode_grid_buckets": [[8, 65536], [8, 524288], [24, 524288], [32, 524288]], "kv_cache_overcommit": true, "fp8_packed_kv": true, "prefill_chunks_per_decode_step": 1, "decode_target_ms": 130, "ttft_guard_s": 6.0, "ttft_guard_target_ms": 0.0, "waiting_order": "hit_first", "waiting_order_age_s": 35, "prefix_refresh_s": 10, "prefill_pass_tokens": 4096}}' \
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
| **Total throughput (incl. cached input)** | **1,360.0 tok/s/chip** (`8.441M/$` SA TCO / `2.191M/$` AWS CB) | **1,422.3 tok/s/chip** (`8.828M/$` SA TCO / `2.291M/$` AWS CB) |
| **Output throughput** | **8.816 tok/s/chip** (`141.05 tok/s`) | **8.189 tok/s/chip** (`131.03 tok/s`) |
| **P90 decode interactivity (`1000 / P90 ITL`)** | **4.802 tok/s/u** (mean `7.23`) | **4.058 tok/s/u** (mean `6.86`) |
| **P90 E2E-normalized interactivity** | **3.124 tok/s/u** (`P50 6.533`, mean `5.099`) | **2.253 tok/s/u** (`P50 5.774`, mean `3.274`) |
| ITL p50 / p90 | `126.20 / 208.23 ms` | `121.88 / 246.44 ms` |
| TTFT p50 / p90 | `5.09 / 18.30 s` | `7.86 / 40.78 s` |
| E2E p50 / p90 | `36.22 / 229.10 s` | `53.71 / 262.19 s` |
| Mean input / output tokens | `101,104 / 660` | `125,057 / 724` |
| Profiling window / OK / Errors | `3,629.1 s / 776 / 0` | `3,625.9 s / 656 / 0` |
| Warmup OK / Errors | `18 / 33` *(warmup-only `InvalidInferenceResultError`)* | `18 / 49` *(warmup-only `InvalidInferenceResultError`)* |
| Prefix cache hit (HBM / host offload / combined) | `89.5% / 4.3% / 93.8%` | `91.7% / 3.4% / 95.1%` |
| KV usage (avg / peak) | `42.8% / 65.5%` | `54.5% / 68.6%` |
| Prefill host `prepare_p50` (`64K` / `262K` / `512K`) | `3.17 / 3.80 / 3.39 ms` | `3.48 / 4.05 / 3.53 ms` |
| Mean draft acceptance length / Preemptions | `3.07` / `0` | `2.73` / `0` |

### Server Telemetry Highlights
- **Split-pool KV capacity & integrity**: **`6,092,643` HBM KV tokens** (`45,298` total stock block IDs = `26,298` FP8 global + `19,000` BF16 sliding) + `480.00 GiB` async Host RAM offload (`0` OOMs, `0` preemptions, `0` zeroed MXFP4 blocks); `420.2 MB/core` 32K BF16 DSpark split-ring (`effective_window=32768`, `meets_shipped_window=true`, `draft_kv_dtype=bfloat16`).
- **Host-prep elimination**: per-step prefill host `prepare_p50` dropped to **`3.17–4.05 ms`** across `64K`, `262K`, and `512K` buckets (from `~33 ms` prior to removing the duplicate post-materialization `_prepare_model_input()`).

## 2. Accuracy & Unit Verification

- **Full 64-layer `trn2.48xlarge` greedy accuracy suite (`0` errors):**
  - **GSM8K (1,319 questions, reasoning off, greedy):** **`94.92%`** (`1,252 / 1,319`, `0` errors, `0` truncated, `11.0 min`).
  - **Needle-in-a-haystack (`32K / 131K / 403K` at 10/50/90% depth):** **`12 / 12` PASS** (`repeat_identical: true`).
  - **Verbatim passage copy / echo (`30K` & `128K`, 219 words):** **`1.0 / 1.0` PASS**.
  - **Tokenizer parity:** `0 / 307` mismatches.
- **CPU Unit Test Suite (Trn2 Neuron venv, 15 test modules):**
  - **`498 passed, 0 failed`** (`5` deselected, `106.36 s`), including:
    - `test_move_hit_blocks_to_mru_split_pool_no_cross_pool_corruption` (`test/unit/core/test_scheduler_hit_first.py`): verifies both `global_pool` and `sliding_pool` maintain exact `num_free_blocks` and disjoint free-queue membership across MRU refreshes, plus defensive rejection of foreign blocks when `group_pools` is omitted.
    - `test_execute_model_skips_duplicate_prepare_after_composition_materialize` and `test_execute_model_async_reorder_pure_prefill_drains_without_reprep` (`test/unit/vllm/test_spec_prep_cache.py`): verifies `_prepare_model_input()` is called once (not twice) when composition-change async materialization already ran while `_apply_async_fallback_token_fixup()` still executes, and verifies `_use_async_reorder()` decode-to-prefill steps still drain the pending decode output without re-prepping.
    - All 8 restored `test/unit/vllm/test_split_kv_pool.py` tests and all `test/unit/vllm/test_spec_prep_cache.py` tests.
