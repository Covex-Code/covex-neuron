# Amazon Ergo: Opt-in Single-Pass MXFP4 Verify Dispatch (`VLLM_NEURON_ERGO_MXFP4_VERIFY_CHUNK_T`)

**Internal and unofficial.** Opt-in speculative verify dispatch stacked on SemiAnalysis SA-2 (`VLLM_NEURON_ERGO_EXPERTS_MXFP4=1`, PR #42) and 1D Post-Matmul Block Scaling (`VLLM_NEURON_ERGO_MXFP4_POST_SCALE=1`, PR #49); single-concurrency (`C24`) 1h validation with native BF16 `Ergo-dspark` (`K=7`, `32,768` window), pure BF16 KV cache, and SA-4 FP32 collectives — not a 6-point headline curve promotion.

- **Change:** `VLLM_NEURON_ERGO_MXFP4_VERIFY_CHUNK_T` (`0` = off default, or `1|2|4|8`) in `contrib/models/ergo/src/moe.py` (registered in `switches.py` and `vllm_neuron/vllm/inductor_cache.py`).
  - When `VLLM_NEURON_ERGO_EXPERTS_MXFP4=1` and `VLLM_NEURON_ERGO_MXFP4_POST_SCALE=1`, speculative verify steps (`33 <= T <= 128`, e.g., DSpark `T=64` and `T=128`) previously split into `2–4×` 32-token chunks (`_routed_tkg_mx_chunks`), re-reading per-expert MXFP4 weights/scales from HBM multiple times per step and concatenating with `torch.cat`.
  - Setting `VLLM_NEURON_ERGO_MXFP4_VERIFY_CHUNK_T=4` (or `8`) runs `33 <= T <= 128` in a **single** `ergo_moe_tkg_mx_pm_fused_kernel` pass (`0` zeroed blocks, BF16 activations, exact FP32 accumulation).
  - Also fixes MXFP4 dispatch so enabling FP8-only `VLLM_NEURON_ERGO_MOE_COMPACT=1` or `VLLM_NEURON_ERGO_MOE_ROWS_KERNEL=1` never routes MXFP4 verify steps to `_routed_reference_mx`.
- **Engine:** `Covex-Code/covex-neuron` branch `feat/ergo-mxfp4-dspark-singlepass` (`b76b14a`, based on `main` `9b0182f`).
- **Software:** vLLM `0.32.0`, `vllm-neuron` `0.32.0.1.3.0`, Neuron SDK `2.34`.
- **Instance:** one `trn2.48xlarge` (16 Trainium2 chips, `TP=64, DCP=8`, `LNC=2`).
- **Model:** `Amazon-FMR/Ergo` @ `746d7568105afa62f08e88f7632cef007897e1be` (`0` blocks zeroed on all 63 MoE layers) + `Amazon-FMR/Ergo-dspark` (BF16, `32,768` window, `K=7`, real lossless speculative acceptance).
- **Client and scorer:** `agentx-harness 1.0.12` on `semianalysis_cc_traces_weka_062126`, `--max-context-length 524288`, `--concurrency 24`, `--warmup-requests-per-lane 1`, `POST /reset_prefix_cache` before the run. Scored with [`benchmarks/agentx/score.py`](../agentx/score.py) (`--chips 16`), which reproduces every metric below identically from [`2026-12-22-ergo-mxfp4-verify-single-pass/c24/profile_export.jsonl`](2026-12-22-ergo-mxfp4-verify-single-pass/c24/profile_export.jsonl).

## HBM & KV Cache Capacity (per logical NeuronCore, 24 GiB HBM)

- **Model weights:** `10.23 GiB/core` (native MXFP4 routed experts, `0` zeroed blocks + BF16 DSpark drafter).
- **DSpark 32K ring buffers:** `320.6 MiB/core` (counted inside the KV budget).
- **Pure BF16 KV cache budget (`gmu=0.80`, `cap_fraction=0.55`):** `8.97 GiB/core` → **`7,755,999` KV tokens** (`14.79×` 512K concurrency, zero Host Offload, zero FP8 `NO_SWAP` decode attention penalty).

## AgentX `C24` 1-Hour Validation (`VLLM_NEURON_ERGO_MXFP4_VERIFY_CHUNK_T=4`)

| Build (`c24`, 1h, 16 chips) | Window (`s`) | **P90 ITL (`tok/s/u`)** | Mean ITL (`tok/s/u`) | ITL p50 / p90 (`ms`) | TTFT p50 / p90 (`s`) | E2E p50 / p90 (`s`) | Output `tok/s/chip` | Total `tok/s/chip` | Profiling OK / Err | Warmup OK / Err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PR #49 ref (`MXFP4 + POST_SCALE=1`, BF16 KV, no DSpark) | 3,628.6 | 3.236 | — | 224.1 / 309.0 | 1.82 / 10.01 | 59.95 / 322.8 | 5.094 | 999.3 | 553 / 0 | 14 / 37 |
| **This PR (`+ VERIFY_CHUNK_T=4 + DSpark K=7 + SA-4`, BF16 KV)** | 3,618.8 | **3.765** | **5.15** | **194.0 / 265.6** | 7.99 / 511.8\* | 90.96 / 703.5\* | 3.408\* | 577.0\* | **304 / 0** | 16 / 35 |

- **Decode interactivity & step wall-clock:** P90 decode interactivity reaches **`3.765 tok/s/user`** (`+16.3%` vs PR #49's `3.236 tok/s/user` without DSpark), with `mean_accept_len = 3.661 tok/step` across `59,128` drafts, `0` profiling errors, `0` preemptions, and `93.16%` overall prefix cache hit rate.
- **Full-run step wall-clock breakdown (`step.jsonl`):**
  - `decode T<=8`: `p50 = 118.9 ms` (`n=130`)
  - `decode T<=32`: `p50 = 228.2 ms` (`n=297`)
  - **`decode T<=64`**: **`p50 = 361.1 ms`** (`p90 = 703.9 ms`, `n=2,067`)
  - **`decode T<=128`**: **`p50 = 522.4 ms`** (`p90 = 621.6 ms`, `n=3,937`)
  - `prefill T<=2048` (profiling window): `p50 = 461.4 ms` (`p90 = 583.2 ms`, `n=1,321`)
- **\*Why `TTFT p90 = 511.8 s` and `total_tok_s_per_chip = 577.0` in this run (scheduler config finding):** This run reused FP8's `scheduler.ctl` (`prefill_chunks_per_decode_step=1`, `decode_target_ms=200`, no `ttft_guard_s`). Because MXFP4 `decode T<=128` runs at `~522 ms/step`, `decode_target_ms=200` forced median `M=4` (often `5–7`, up to `11`) decode steps per prefill chunk — starving prefill to only **`16.0%` of profiling wall time** (`578.5 s / 3,620.0 s`, `mean_waiting = 15.3`, `mean_running = 10.6`). During the first 5 minutes before queue buildup, throughput reached `~938 tok/s/chip` with `TTFT p95 = 3.8 s`. Enabling `ttft_guard_s` in a warm-cache follow-up run is tracked separately; this PR strictly adds the default-off single-pass verify dispatch (`0` default).

## Unit, Simulator & Smoke Verification

- **CPU unit tests (`contrib/models/ergo/test/unit/test_mx4_verify_single_pass.py`):** `7/7` passed (`_parse_mxfp4_verify_chunk_t`, boundary dispatch for `T=1..256`, chunked vs single-pass parity, dropless chunk builder for `T=64/96/128`, SBUF budget check at `H=8192, I=4096, E_L=4`, FP8 flag isolation, and `switches.py`/`inductor_cache.py`/`README.md` sync).
- **Trn2 NKI simulator exactness (`NEURON_PLATFORM_TARGET_OVERRIDE=trn2 NEURON_LOGICAL_NC_CONFIG=2`):** `12/12` passed across `test_mx4_tkg_opt.py`, `test_mx4_wiring.py`, and `test_mx4_verify_single_pass.py`, including new `T=64, Tm=4` and `T=64, Tm=8` single-pass simulator tests against exact FP32 reference.
- **Full 64-rank smoke gate:** `15/16` (`93.75%`) GSM8K greedy at `C=8` (`0` errors) + `C1/C8/C24` verify probe (`C1=23.56`, `C8=7.01`, `C24=2.73 tok/s/user`, `0` errors).
