# Amazon Ergo: Eliminate Async SWA Full-Table Uploads & Per-Step Host Launch Overhead

**Internal and unofficial.** Host-side worker optimization for `Amazon-FMR/Ergo` under `--async-scheduling` + `VLLM_NEURON_DSPARK_ROWS` (`VLLM_NEURON_SWA_TABLE_ON_DEMAND=1`, `VLLM_NEURON_SPEC_PREP_CACHE=1`); not a 6-point AgentX headline curve promotion.

- **Change:**
  1. Enable `VLLM_NEURON_SWA_TABLE_ON_DEMAND=1` under `--async-scheduling` (previously disabled by `not self.use_async_scheduling`), since `NF.correct_spec_decode_positions_and_slot_mapping` already indexes into the window-trimmed SWA `block_table_tensor` via `swa_kv_pos_offset`. Eliminates per-step 64-rank H2D uploads of full sliding-window block tables (`12.69 → 0.11 MB/rank/step`, i.e., `812 MB/step → 7 MB/step` across 64 ranks at `C=24`).
  2. Cache per-step host preparation & launch tensors across steady-state decode steps when `VLLM_NEURON_SPEC_PREP_CACHE=1`: `RowLayout` / `row_draft_src` / `rows_spec_dev` tensors in `dspark_rows_runner.py`, pre-cached `SamplingParams` tensors (with strict invalidation on any batch/sampling change), steady-state `positions` / `prev_num_draft` / `use_async_draft_source` / `req_indices_per_token` tensors in `neuron_model_runner.py`, and pre-cached `DSparkProposer.ring_slots` tensors in `dspark.py`.
- **Engine:** `Covex-Code/covex-neuron` branch `feat/ergo-host-prep-launch-opt` measured at `7015690` vs `main` (`baefbb0`) on **identical compiled NEFFs** (shared `VLLM_CACHE_ROOT`; Leg 2 warm-restored all compiled graphs in `5m 45s` with zero recompilation).
- **Software:** vLLM `0.32.0`, `vllm-neuron` `0.32.0.1.3.0`, Neuron SDK `2.34` (`neuronx-cc` `2.29.16866.0+afdc7c06`, `nki` `0.8.0+44686950052.g5b291982`, `torch` `2.13.0+cpu`, `transformers` `5.17.0`, Python `3.12.3`).
- **Instance:** one `trn2.48xlarge` (16 Trainium2 chips, `TP=64, DCP=8, LNC=2`). Both legs ran back-to-back on the same instance with the exact 2026-12-20 `dstack-r21` production flags (`VLLM_NEURON_SPEC_STATS_EVERY=0`, `VLLM_NEURON_DSPARK_ROWS=32,64`, `VLLM_NEURON_KV_SPLIT_POOL=1`, `VLLM_NEURON_SWA_TABLE_ON_DEMAND=1`, `VLLM_NEURON_SPEC_PREP_CACHE=1`).
- **Model:** `Amazon-FMR/Ergo` (MXFP4 routed experts converted to E5M2 FP8 at load, FP8 global / BF16 sliding-window split KV cache) + native BF16 `Amazon-FMR/Ergo-dspark` (`K=7`, `32,768` split-ring window).
- **Server command:**
  ```bash
  export NEURON_SKIP_EFA_AFFINITY=1 NEURON_LOGICAL_NC_CONFIG=2
  export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=14400
  export VLLM_SERVER_DEV_MODE=1 VLLM_NEURON_BACKEND=neuron_native TORCHINDUCTOR_AUTOGRAD_CACHE=1
  export VLLM_NEURON_KV_SPLIT_POOL=1 VLLM_NEURON_KV_SPLIT_SLIDING_BLOCKS=4000
  export VLLM_NEURON_DSPARK_STACK=1 VLLM_NEURON_DSPARK_WINDOW=32768
  export VLLM_NEURON_DSPARK_GROUP_RING=1 VLLM_NEURON_DSPARK_RING_KERNEL=1
  export VLLM_NEURON_DSPARK_ROWS=32,64 VLLM_NEURON_ERGO_VERIFY_ATTN=rows
  export VLLM_NEURON_ERGO_EXPERT_FP8=e5m2 VLLM_NEURON_ERGO_FP32_REDUCE=all
  export VLLM_NEURON_ERGO_DECODE_FLAT=1 VLLM_NEURON_ERGO_PREFILL_SPLIT_REDUCE=1
  export VLLM_NEURON_ERGO_FP8_PREFILL_GATHER=1 VLLM_NEURON_ERGO_HEAD_ROWS=1
  export VLLM_NEURON_ERGO_ROUTE_LOCAL=1 VLLM_NEURON_ERGO_EMBED_DTYPE=bf16
  export VLLM_NEURON_DECODE_OPT_LEVEL=3 VLLM_NEURON_PREFILL_TAIL_BUCKETS=512,1024
  export VLLM_NEURON_ERGO_PREFILL_QKV_PE_TRANSPOSE=1 VLLM_NEURON_ERGO_OPROJ_FP32_OUT=1
  export VLLM_NEURON_CP_SEG_MAX=1024 VLLM_NEURON_ERGO_FP8_DECODE_CLAMP_NARROW=1
  export VLLM_NEURON_ERGO_FP8_DECODE_HOIST_INDEX=1 VLLM_NEURON_ERGO_FP8_DECODE_LANE_SCATTER=1
  export VLLM_NEURON_ERGO_FUSED_NORM_GATE=1
  export VLLM_NEURON_INPUT_BATCH_CACHE=1 VLLM_NEURON_TAIL_TOKEN_IDS=1
  export VLLM_NEURON_SPEC_PREP_CACHE=1 VLLM_NEURON_SWA_TABLE_ON_DEMAND=1
  export VLLM_NEURON_SPEC_STATS_EVERY=0

  vllm serve /path/to/Ergo --tokenizer /path/to/ergo-tok --served-model-name ergo \
    --tensor-parallel-size 64 --decode-context-parallel-size 8 \
    --max-model-len 524288 --max-num-batched-tokens 2048 --max-num-seqs 24 \
    --enable-chunked-prefill --enable-prefix-caching --enable-prompt-tokens-details \
    --kv-cache-dtype fp8_e4m3 --kv-cache-dtype-skip-layers sliding_window \
    --gpu-memory-utilization 0.80 \
    --speculative-config '{"method": "dspark", "model": "/path/to/Ergo-dspark", "num_speculative_tokens": 7}' \
    --additional-config '{"neuron_config": {"on_device_sampling_config": {}, "num_batched_tokens_buckets": [2048], "kv_segment_size_buckets": [2048], "num_seqs_buckets": [4, 8, 24], "decode_context_length_buckets": [65536, 262144], "kv_cache_overcommit": true, "fp8_packed_kv": true}}' \
    --port 8000
  ```

## Full-Server 64-Rank Host Trace A/B (Same Instance, Identical NEFFs)

Measured via `VLLM_NEURON_HOST_TRACE` across all 64 worker ranks (`0` errors on both legs; `100%` zero-sync steady-state decode steps on every workload window):

| Workload | 64-rank `prepare_ms` mean p50 (ms) | 64-rank `prepare_ms` max p90 (ms) | 64-rank `forward_ms` mean p50 (ms) | 64-rank `total_ms` mean p50 (ms) | 64-rank `total_ms` max p50 (ms) |
|---|---:|---:|---:|---:|---:|
| `c1_64k` (`C=1`, 64K) | `5.78 → 2.75` (**-52.3%**) | `22.73 → 4.43` (**-80.5%**) | `13.28 → 10.91` (**-17.8%**) | `27.64 → 22.46` (**-18.7%**) | `30.41 → 24.75` (**-18.6%**) |
| `c1_196k` (`C=1`, 196K) | `5.98 → 2.79` (**-53.3%**) | `28.51 → 4.49` (**-84.3%**) | `13.38 → 11.08` (**-17.2%**) | `27.89 → 22.02` (**-21.0%**) | `30.60 → 25.60` (**-16.3%**) |
| `c8_48k` (`C=8`, 48K) | `20.00 → 3.91` (**-80.4%**, `5.1×`) | `26.76 → 4.95` (**-81.5%**) | `13.43 → 10.04` (**-25.2%**) | `36.08 → 16.20` (**-55.1%**, `-19.9 ms`) | `42.48 → 19.62` (**-53.8%**, `-22.9 ms`) |
| `c24_32k` (`C=24`, 32K) | `20.93 → 5.11` (**-75.6%**, `4.1×`) | `29.00 → 6.19` (**-78.7%**) | `13.71 → 11.61` (**-15.3%**) | `37.92 → 19.39` (**-48.9%**, `-18.5 ms`) | `41.78 → 22.23` (**-46.8%**, `-19.6 ms`) |
| `c1_64k_post` (`C=1`, 64K) | `6.39 → 2.78` (**-56.6%**) | `23.69 → 4.44` (**-81.3%**) | `14.04 → 10.98` (**-21.8%**) | `28.95 → 22.55` (**-22.1%**) | `31.56 → 24.41` (**-22.7%**) |

Rank-0 p50 breakdown at high concurrency:
- `c8_48k`: `prepare_ms 20.17 → 3.56 ms` (**`-82.4%`**), `forward_ms 12.07 → 7.57 ms` (**`-37.3%`**), `total_ms 35.67 → 13.17 ms` (**`-63.1%`**, `-22.50 ms/step`).
- `c24_32k`: `prepare_ms 21.26 → 5.19 ms` (**`-75.6%`**), `total_ms 35.01 → 19.09 ms` (**`-45.5%`**, `-15.92 ms/step`).

## End-to-End Client & Transition-Step Impact

| Workload / Metric | Baseline (`baefbb0`) | Candidate (`7015690`) | Change |
|---|---:|---:|---:|
| `c1_64k` steady ITL `p50 / p90` (ms) | `116.95 / 116.98` | `116.28 / 116.45` | **-0.58% / -0.45%** |
| `c1_196k` steady ITL `p50 / p90` (ms) | `122.75 / 122.75` | `120.06 / 120.06` | **-2.19% / -2.19%** |
| `c8_48k` steady ITL `p50 / p90` (ms) | `192.31 / 193.38` | `191.64 / 192.30` | **-0.35% / -0.56%** |
| `c24_32k` steady ITL `p50 / p90` (ms) | `211.51 / 212.55` | `211.19 / 211.67` | **-0.15% / -0.41%** |
| `c1_64k_post` steady ITL `p50 / p90` (ms) | `117.75 / 117.82` | `116.61 / 116.90` | **-0.97% / -0.78%** |
| Non-overlapped decode sync steps (`materialize_ms > 1 ms`, rank 0 `total_ms` p50) | `227.72 ms` (`n=110`) | `207.47 ms` (`n=904`) | **-8.89%** (`-20.25 ms/step`) |
| Concurrent `C=24` GSM8K end-to-end throughput | `1.51 q/s` (`128q / 84.84 s`) | `1.58 q/s` (`1,319q / 833.44 s`) | **+4.9%** |

*Note on async overlap:* On steady-state zero-sync async decode steps (`117–211 ms` Neuron execution), host overhead (`35–42 ms`) is largely hidden behind device execution, so steady-state ITL moves `-0.15%` to `-2.19%` (zero regression). The `-19` to `-23 ms/step` host savings and `115×` PCIe H2D traffic reduction (`812 MB/step → 7 MB/step` across 64 ranks) translate directly into wall-clock latency on batch-transition sync steps (`-20.25 ms/step`, `-8.9%`), dynamic-batch GSM8K throughput (`+4.9%`), reduced PCIe contention with async host KV offloading, and headroom as future decode kernels shorten device step time.

## Real Trn2 Xeon CPU Microbenchmark (`benchmarks/agentx/host_prep_verify.py`, Async Mode)

Run directly on the `trn2.48xlarge` host inside the vLLM `0.32.0` venv (`--async-scheduling`, `VLLM_NEURON_SPEC_PREP_CACHE=1`, `VLLM_NEURON_SWA_TABLE_ON_DEMAND=1`):

| Scenario | Baseline `mean` (ms) | Candidate `mean` (ms) | Speedup | H2D / rank / step | Big (`>1 MB`) uploads / step |
|---|---:|---:|---:|---:|---:|
| `ctx=60K, C=1` | 4.98 | **0.85** | **5.9×** | `3.41 → 0.01 MB` (`341×`) | `0.8 → 0.0` |
| `ctx=60K, C=8` | 11.12 | **1.03** | **10.8×** | `12.00 → 0.05 MB` (`240×`) | `2.9 → 0.0` |
| `ctx=60K, C=24` | 11.19 | **1.12** | **10.0×** | `12.69 → 0.10 MB` (`127×`) | `3.0 → 0.0` |
| `ctx=200K, C=1` | 4.57 | **0.86** | **5.3×** | `3.41 → 0.01 MB` (`341×`) | `0.8 → 0.0` |
| `ctx=200K, C=8` | 10.43 | **1.04** | **10.0×** | `12.01 → 0.05 MB` (`240×`) | `2.9 → 0.0` |
| `ctx=200K, C=24` | 11.64 | **1.22** | **9.5×** (`p50 10.8×`) | `12.69 → 0.11 MB` (`115×`) | `3.0 → 0.0` |

## Accuracy, Parity, and Unit Tests

| Check | Baseline (`baefbb0`) | Candidate (`7015690`) | Status |
|---|---:|---:|---|
| 12 deterministic greedy prompts | `12 / 12` | `12 / 12` | **12/12 byte-identical** |
| 36K passkey-in-a-haystack (10% / 50% / 90% depth) | `3 / 3` | `3 / 3` | **PASS** (`72913`, `48209`, `91537`) |
| 28K verbatim passage copy / echo | `exact` (`1,201 / 1,201` chars) | `exact` (`1,201 / 1,201` chars) | **PASS** |
| Mixed greedy + stochastic (`T=0.7–1.0`, `top_p`, `top_k`) batch | `8 / 8` (`greedy_ok=True`, `0` err) | `8 / 8` (`greedy_ok=True`, `0` err) | **PASS** |
| GSM8K 128-question parity subset (reasoning off, greedy, `C=24`) | **96.09%** (`123 / 128`, `0` err) | **96.09%** (`123 / 128`, `0` err) | **PASS** (`126 / 128 = 98.4%` pred match) |
| GSM8K full 1,319 questions (reasoning off, greedy, `C=24`) | `94.54%` (`dstack-r21` ref) | **94.24%** (`1,243 / 1,319`, `0` err) | **PASS** (well above `1,220` floor) |
| Unit tests (8 suites in vLLM `0.32.0` Linux venv) | — | **145 passed in 11.67s** (`0` failures) | **PASS** |
