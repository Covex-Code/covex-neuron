# Amazon Ergo: opt-in FP32 prefill MoE accumulation (SemiAnalysis SA-3)

**Internal and unofficial.** Correctness fix for SemiAnalysis gate SA-3 (issue #30); not an AgentX headline curve promotion.

- **Change:** `VLLM_NEURON_ERGO_PREFILL_FP32_ACC` in `contrib/models/ergo/src/moe.py` and `contrib/models/ergo/src/kernels/moe_cte.py`. Off (`0`) by default (BF16 accumulation, bit-identical to `main` on device); `1` allocates an FP32 output buffer and keeps each core's running expert sum in FP32 during prefill.
- **Engine:** `Covex-Code/covex-neuron` branch `fix/ergo-cte-fp32-accumulation` measured at `03bc7cc` (merged `main` `e4741ef`, `VLLM_NEURON_ERGO_PREFILL_FP32_ACC=1`) vs `main` at `e4741ef` (BF16). Subsequent PR commits merge `747e921` (scheduler-only, no files under `contrib/models/ergo/`) and switch the flag default from `1` to `0`.
- **Software:** vLLM `0.32.0`, `vllm-neuron` `0.32.0.1.3.0`, Neuron SDK `2.34` (`neuronx-cc` `2.29.16866.0+afdc7c06`, `nki` `0.8.0+44686950052.g5b291982`, `torch` `2.13.0+cpu`, `transformers` `5.17.0`, Neuron driver `2.32.6.0`).
- **Instance:** one `trn2.48xlarge` (16 Trainium2 chips, `TP=64, DCP=8`, `LNC=2`). Both servers ran back-to-back on the same instance with fresh compile caches (`VLLM_CACHE_ROOT`) and the same KV pool (`3,162,620` tokens).
- **Model:** `Amazon-FMR/Ergo` @ `746d7568105afa62f08e88f7632cef007897e1be` (MXFP4 routed experts converted to per-row FP8 at load, BF16 KV cache, real lossless decoding).
- **Server command:**
  ```bash
  export NEURON_SKIP_EFA_AFFINITY=1 NEURON_LOGICAL_NC_CONFIG=2
  export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=7200 NEURON_LIBTORCH_COMPILATION_TIMEOUT=14400
  export VLLM_SERVER_DEV_MODE=1
  export VLLM_NEURON_ERGO_PREFILL_FP32_ACC=1   # candidate only (absent on main baseline)
  vllm serve /nvme/ergo --tokenizer /nvme/ergo-tok --served-model-name ergo \
    --tensor-parallel-size 64 --decode-context-parallel-size 8 \
    --max-model-len 524288 --max-num-batched-tokens 2048 --max-num-seqs 32 \
    --enable-chunked-prefill --enable-prefix-caching \
    --kv-cache-dtype auto --gpu-memory-utilization 0.86 \
    --additional-config '{"neuron_config": {"on_device_sampling_config": {}, "num_batched_tokens_buckets": [2048], "kv_segment_size_buckets": [2048], "num_seqs_buckets": [1, 2, 4, 8, 16, 32], "decode_context_length_buckets": [65536, 262144], "kv_cache_overcommit": true}}' \
    --port 8000
  ```

## Full-server prefill A/B (same instance)

Each side ran 3 independent passes (`prefill_a` before the accuracy suite, `prefill` and `prefill_c` after, with `POST /reset_prefix_cache` between prompts; `0` errors, `0` token-count mismatches). Values below are the median across the 3 passes per side.

| Prompt length (tokens) | `main` `e4741ef` (BF16, s) | SA-3 `03bc7cc` (FP32, s) | Change | Pass spread (`main` / FP32) |
|---:|---:|---:|---:|---:|
| 2,048 | 0.620 | 0.655 | **+5.6%** (+35 ms) | 1.6% / 1.0–2.4% |
| 8,192 | 2.368 | 2.515 | **+6.2%** | 1.7% / 0.9–1.1% |
| 32,768 | 9.435 | 10.003 | **+6.0%** | 0.3% / 0.1–0.2% |
| 131,072 | 39.518 | 41.811 | **+5.8%** | 0.2% / 0.2% |

Needle-in-a-haystack latency (same 9 long-context prompts, same order): `+4.5%` to `+5.7%` slower on FP32 across 32K (`7.73–8.32 s → 8.17–8.79 s`), 131K (`26.95–33.42 s → 28.42–35.27 s`), and 409K (`93.46–116.16 s → 97.65–121.63 s`).

## Accuracy (same instance, greedy)

| Check | `main` `e4741ef` (BF16) | SA-3 `03bc7cc` (FP32) | Notes |
|---|---:|---:|---|
| GSM8K (reasoning off, 1,319 questions) | **93.93%** (`1,239 / 1,319`, 0 err) | **94.24%** (`1,243 / 1,319`, 0 err) | +4 correct |
| Needle-in-a-haystack (32K / 131K / 409K) | **12 / 12** | **12 / 12** | All pass |
| Echo / smoke | `True` / `11 / 12` | `True` / `11 / 12` | Same pass counts |
| KV cache pool | `3,162,620` tokens | `3,162,620` tokens | Identical |

## Kernel-only check on the same instance (SDK 2.34)

Standalone `neuron-explorer capture` (4 local experts, `H=8192, I=4096, B=256`, median of 3 captures, `0.000 MB` spill):

| Case | FP32 (`on`) | BF16 (`off`) | `main` | `on` vs `off` | `on` HBM write / read delta |
|---|---:|---:|---:|---:|---:|
| `T=2048 uni` (4 blocks) | 2,366.4 µs | 3,575.2 µs | 3,580.8 µs | −33.8% | +83.9 MB / +16.8 MB |
| `T=2048 all` (32 blocks) | 17,672.7 µs | 27,971.2 µs | 27,973.5 µs | −36.8% | +201.3 MB / +134.2 MB |

- **Device exactness (`T=2048`):** relative error vs float64 reference drops from `3.00e-3` (`uni`) / `3.96e-3` (`all`) on `off`/`main` to `1.03e-4` / `4.80e-5` on `on`. In the `2^-12` second-expert share test, `on` has `1.04e-4` error (`0.013%` lost) vs `0.933` (`93.5%` lost) on `off`.
- **Flag-off parity:** `off_T2048` is **bit-identical** to `main_T2048` on device for both `uni` and `all`.

## Why kernel-only and full-server speeds differ, and limits

- In isolated 2-core kernel captures, BF16 tripped the matmul power-throttle cap more often than FP32, masking FP32's extra HBM traffic. Inside the full 64-layer, 16-chip server (attention, shared experts, and collectives running continuously), that throttle difference disappears and the extra HBM traffic adds `+35 ms` per 2,048-token chunk (`~+0.56 ms` per MoE layer).
- Because prefill latency is `+5.6%` to `+6.2%` higher (above the 2% no-regression bar in `CONTRIBUTING-COVEX.md`), `VLLM_NEURON_ERGO_PREFILL_FP32_ACC` stays **`0` (off) by default**.
- AgentX `c24` was not completed on this run: the baseline `main` server hit a device HBM OOM (`nrt_tensor_allocate status=4`, `23.791 / 24.0 GB` used) at `--gpu-memory-utilization 0.86` on vLLM 0.32 (PR #21 used `0.82`), and the automation stopped before running `c24` on the FP32 side once 32K prefill measured `+6.0%`.
