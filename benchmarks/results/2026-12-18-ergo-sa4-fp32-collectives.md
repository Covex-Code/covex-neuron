# Amazon Ergo: opt-in FP32 cross-chip TP/EP collectives (SemiAnalysis SA-4)

**Internal and unofficial.** Correctness fix for SemiAnalysis gate SA-4 (cross-chip TP/EP collective reductions in FP32); not an AgentX headline curve promotion.

- **Change:** `VLLM_NEURON_ERGO_FP32_COLLECTIVES` in `vllm_neuron/envs.py` and `contrib/models/ergo/src/model.py`. Off (`0`) by default (BF16 collectives, identical to `main`); `1` casts attention (`reduce_scatter` / `all_reduce`), layer-0 dense MLP, and MoE `routed` + `shared` partial sums to `float32` before cross-chip collectives so 64-rank ring reductions do not round at every hop or downcast already-FP32 routed-expert partials.
- **Engine:** `Covex-Code/covex-neuron` branch `fix/ergo-fp32-collectives` measured at `58deb69` (rebased onto `main` `4c5791b`) with `VLLM_NEURON_ERGO_FP32_COLLECTIVES=0` (baseline) vs `1` (candidate).
- **Software:** vLLM `0.32.0`, `vllm-neuron` `0.32.0.1.3.0`, Neuron SDK `2.34` (`neuronx-cc` `2.29.16866.0+afdc7c06`, `nki` `0.8.0+44686950052.g5b291982`, `torch` `2.13.0+cpu`, `transformers` `5.17.0`, Python `3.12.3`).
- **Instance:** one `trn2.48xlarge` (16 Trainium2 chips, `TP=64, DCP=8`, `LNC=2`). Both legs ran back-to-back on the same instance with separate compile caches (`VLLM_CACHE_ROOT`) and shared converted-weight cache (`VLLM_NEURON_ERGO_SHARD_CACHE`).
- **Model:** `Amazon-FMR/Ergo` (MXFP4 routed experts converted to per-row FP8 at load, BF16 KV cache).
- **Server command:**
  ```bash
  export NEURON_SKIP_EFA_AFFINITY=1 NEURON_LOGICAL_NC_CONFIG=2
  export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=14400
  export VLLM_SERVER_DEV_MODE=1
  export VLLM_NEURON_ERGO_FP32_COLLECTIVES=0   # 0 = baseline (BF16), 1 = candidate (FP32)
  vllm serve /path/to/Ergo --tokenizer /path/to/ergo-tok --served-model-name ergo \
    --tensor-parallel-size 64 --decode-context-parallel-size 8 \
    --max-model-len 65536 --max-num-batched-tokens 2048 --max-num-seqs 24 \
    --enable-chunked-prefill --enable-prefix-caching \
    --kv-cache-dtype auto --gpu-memory-utilization 0.82 \
    --additional-config '{"neuron_config": {"on_device_sampling_config": {}, "num_batched_tokens_buckets": [2048], "kv_segment_size_buckets": [2048], "num_seqs_buckets": [1, 24], "kv_cache_overcommit": true}}' \
    --port 8000
  ```

## Full-server prefill A/B (same instance, 3-pass median)

Each leg ran 3 independent uncached passes with `POST /reset_prefix_cache` before every prompt (`0` errors; actual prompt tokens `2,128/2,129`, `8,268/8,269`, `32,829/32,830` due to 1-token label nonce difference):

| Target length (tokens) | BF16 (`=0`, s) | FP32 (`=1`, s) | Change | 3-pass spread (`=0` / `=1`) |
|---:|---:|---:|---:|---:|
| 2,048 | 0.8429 | 0.9102 | **+7.98%** | 0.62% / 0.80% |
| 8,192 | 2.3250 | 2.4938 | **+7.26%** | 0.49% / 0.19% |
| 32,768 | 8.5664 | 9.1112 | **+6.36%** | 0.49% / 0.27% |

36K passkey-in-a-haystack prefill wall time (3 depths, identical 36,086-token prompts): `9.24–9.26 s → 9.87–9.89 s` (`+6.7%`).

## Full-server decode A/B (same instance, `ignore_eos=True`)

Measured via steady-state streaming inter-token timestamps (dropping the first 3 tokens) across 3×48-token batch-1 requests and 24×40-token concurrent batch-24 requests:

| Metric | BF16 (`=0`, ms) | FP32 (`=1`, ms) | Change |
|---|---:|---:|---:|
| Batch-1 decode ITL `p50` | 29.728 | 29.987 | **+0.87%** (+0.259 ms) |
| Batch-1 decode ITL `p90` | 30.342 | 30.671 | **+1.08%** (+0.329 ms) |
| Batch-1 decode ITL `mean` | 29.721 | 29.998 | **+0.93%** (+0.277 ms) |
| Batch-24 decode ITL `p50` | 149.772 | 153.304 | **+2.36%** (+3.532 ms) |
| Batch-24 decode ITL `p90` | 151.926 | 155.024 | **+2.04%** (+3.098 ms) |
| Batch-24 decode ITL `mean` | 150.194 | 153.922 | **+2.48%** (+3.728 ms) |

## Accuracy and parity (same instance, greedy)

| Check | BF16 (`=0`) | FP32 (`=1`) | Notes |
|---|---:|---:|---|
| GSM8K (reasoning off, 1,319 questions, c=24) | **94.31%** (`1,244 / 1,319`, 0 err) | **93.86%** (`1,238 / 1,319`, 0 err) | `-6` (`-0.45 pp`), within concurrent-batching noise (`95.68%` answer agreement; `27` vs `21` discordant pairs) |
| 36K passkey-in-a-haystack (10% / 50% / 90% depth) | **3 / 3** | **3 / 3** | All exact (`72913`, `48209`, `91537`) |
| 28K passage verbatim copy / echo (33,880 prompt tok) | **exact** (`1,201 / 1,201` chars) | **exact** (`1,201 / 1,201` chars) | Identical |
| Short greedy factual prompts | **12 / 12** correct | **12 / 12** correct | `9 / 12` byte-identical; 3 minor formatting paraphrases confirming active FP32 reduction path |

## Why the flag stays off (`0`) by default

- Doubling the cross-chip TP/EP collective payload from BF16 (2 bytes) to FP32 (4 bytes) across 64 ranks adds only `+0.87%` to batch-1 decode latency, `+2.36%` to batch-24 decode latency, and `+6.36%–7.98%` to prefill latency.
- Because prefill (`+6.4%–8.0%`) and batch-24 decode (`+2.36%`) exceed the `2%` no-regression threshold in `CONTRIBUTING-COVEX.md`, `VLLM_NEURON_ERGO_FP32_COLLECTIVES` stays **`0` (off) by default** and is opted into with `VLLM_NEURON_ERGO_FP32_COLLECTIVES=1` (with a separate `VLLM_CACHE_ROOT`) for SemiAnalysis SA-4 compliance runs.
- Note on engine compile time: `leg1_bf16` compiled in `838.0 s` (`14m 0s`) and `leg2_fp32` compiled in `824.3 s` (`13m 44s`) on the 3-graph `[1, 24]` bucket configuration (`max_model_len=65536`).
