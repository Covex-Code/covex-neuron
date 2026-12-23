# Amazon Ergo: Opt-In Batch 1 & Batch 2 P90 Decode/Prefill Optimizations (1-Hour AgentX C24)

> **Internal and unofficial (`C24` 1-hour validation; not a 6-point headline curve promotion).**

- **Date**: 2026-12-22
- **Hardware / SDK**: 1× `trn2.48xlarge` (16 Trainium2 chips, `TP=64, DCP=8, LNC=2`), vLLM `0.32.0`, `vllm-neuron` `0.32.0.1.3.0`, Neuron SDK `2.34`
- **Model**: `Amazon-FMR/Ergo` (`MXFP4 → FP8 e5m2` routed experts, `VLLM_NEURON_ERGO_FP32_REDUCE=all`) + native BF16 `Amazon-FMR/Ergo-dspark` (`K=8`, `32,768` shipped window, `ring_slots=24`, `draft_kv_dtype=bfloat16`, real lossless acceptance)
- **Measured branch**: `port/ergo-batch2-p90` (rebased onto `Covex-Code/covex-neuron` `main` `9b0182f`; all 8 new flags default-OFF, restoring upstream `main` behavior identically)
- **Sanitized raw export**: [`2026-12-22-ergo-batch1-batch2-c24/c24/profile_export.jsonl`](2026-12-22-ergo-batch1-batch2-c24/c24/profile_export.jsonl) (`431` records: `380/0` profiling OK/err, `16/35` warmup OK/err; reproduces exact scores via `python3 -I benchmarks/agentx/score.py benchmarks/results/2026-12-22-ergo-batch1-batch2-c24/c24 --chips 16`)

## Opt-In Flags Tested in This C24 Run

- **Batch 1 (all 4 ON):**
  - `VLLM_NEURON_ERGO_TKG_DGE=hw2`, `VLLM_NEURON_ERGO_TKG_NBUF=6` (dual-queue HW DGE for decode MoE)
  - `VLLM_NEURON_ERGO_FUSED_POST_FFN=1` (K1b: LNC=2 H-split SBUF `sendrecv` post-FFN epilogue + next-layer `input_layernorm`)
  - `VLLM_NEURON_ERGO_FUSED_ROUTER=1` (K1: LNC=2 H-split SBUF `sendrecv` post-attn norm + residual gate + pre-FFN norm + sigmoid router)
  - `VLLM_NEURON_ERGO_MOE_PREFILL_BLOCK=auto` (K4: block-128 LNC=2 prefill MoE CTE for `T <= 4096`)
- **Batch 2 (3 kernel/collective ON; `VLLM_NEURON_ERGO_EXPERT_PERM_PATH` unset):**
  - `VLLM_NEURON_ERGO_DENSE4_AUTO_CROSSOVER=1` (K3: static dense-4 mid-T MoE kernel `T=16..128` with LNC=2 SBUF `sendrecv` epilogue)
  - `VLLM_NEURON_ERGO_HIERARCHICAL_AR=1` (2-level `stride-1 x stride-4` hierarchical all-reduce preserving FP32 reduction)
  - `VLLM_NEURON_ERGO_FUSED_SHARED_EXPERT=1` (K1c: LNC=2 SBUF `sendrecv` fused shared-expert kernel)
- **Base D-Stack (`main`):** Native BF16 DSpark (`K=8`, `32K` split-ring `VLLM_NEURON_DSPARK_GROUP_RING=1`, `VLLM_NEURON_DSPARK_ROWS`, `VLLM_NEURON_DSPARK_STACK=1`), `--async-scheduling`, FP8 global / BF16 sliding split KV (`VLLM_NEURON_KV_SPLIT_POOL=1`, `fp8_packed_kv=true`, `VLLM_NEURON_ERGO_FP8_PREFILL_GATHER=1`), async Host RAM KV offloading (`OffloadingConnector`, `512 GiB`, `xfer_mode=async`, `batched_copy=true`), `prefill_chunks_per_decode_step=1`, `decode_target_ms=120`, `VLLM_NEURON_INPUT_BATCH_CACHE=1`, `VLLM_NEURON_TAIL_TOKEN_IDS=1`, `VLLM_NEURON_SPEC_PREP_CACHE=1`, `max_model_len=524288`, `max_num_seqs=24`, `gmu=0.80`, `num_seqs_buckets=[8, 24]`, `decode_context_length_buckets=[262144]`.

## 1-Hour AgentX C24 Results (512K context, scored with `benchmarks/agentx/score.py --chips 16`)

Reference column is upstream `main`'s published Dec 20 D-Stack C24 run ([`2026-12-20-ergo-dstack-c24.md`](2026-12-20-ergo-dstack-c24.md), separate instance, `decode_target_ms` / `num_seqs_buckets=[4, 8, 24]`, `K=7`):

| Metric | Upstream D-Stack Ref (2026-12-20) | Batch 1 + Batch 2 + D-Stack (2026-12-22) | Change |
|---|---:|---:|---:|
| **P90 decode interactivity (`1000 / P90 ITL`)** | 6.283 tok/s/u | **7.897 tok/s/u** | **+25.7%** |
| **P90 E2E-normalized interactivity** | 0.604 tok/s/u | **0.943 tok/s/u** | **+56.1%** |
| ITL p50 / p90 | 124.43 / 159.16 ms | **90.85 / 126.62 ms** | **−27.0% / −20.4%** |
| TTFT p50 / p90 | 56.30 / 268.17 s | **22.69 / 259.23 s** | **−59.7% / −3.3%** |
| E2E p50 / p90 | 128.09 / 439.21 s | **67.92 / 419.29 s** | **−47.0% / −4.5%** |
| Output throughput | 5.232 tok/s/chip | **5.303 tok/s/chip** | **+1.4%** |
| Total throughput (incl. cached input) | 838.0 tok/s/chip | 793.4 tok/s/chip | −5.3% *(see caveats)* |
| Mean input / output tokens | 116,531 / 732 | 119,969 / 807 | +3.0% / +10.2% |
| Profiling window / OK / Errors | 3,629.5 s / 415 / 0 | **3,615.6 s / 380 / 0** | **0 profiling errors** |
| Warmup OK / Errors | 18 / 33 | 16 / 35 | Warmup-only (`InvalidInferenceResultError`) |

### Server Telemetry Highlights (from live `trn2.48xlarge` log)
- **DSpark real acceptance (`K=8`, `32,768` window, BF16 draft KV)**: steady-state mean acceptance length `2.80–3.52` tokens/step.
- **Prefix cache**: `37.5%` HBM prefix hit rate, `80.9%` external Host RAM prefix cache hit rate.
- **KV cache headroom**: `37%–59%` steady-state KV usage, `0` OOMs, `0` profiling errors across all 380 profiled requests.

## Correctness, Verification & Caveats

- **Off-device Trn2 LNC=2 `neuronx-cc` + BIRSim & NKI-sim**: **25/25** full-scale production shape (`H=8192, I=4096, E=4/256`) Trn2 LNC=2 BIRSim tests passed across all 6 NKI kernels (`hw2` DGE 3/3, K1b 5/5, K1 5/5, K4 3/3, K3 Dense-4 4/4, K1c Shared Expert 5/5), plus **399/399** CPU/NKI-sim unit tests (including multi-rank bit-exactness for `expert_placement` and 64-rank FP32 equivalence for `hierarchical_ar`).
- **GSM8K device accuracy parity**: **Pending** (not yet executed on this server; reproducible command ready via `bash benchmarks/ergo-batch1/run_gsm8k_parity.sh`).
- **Disclosure / why all flags remain default-OFF**:
  1. This C24 run is a **separate-instance** comparison against the published Dec 20 D-Stack reference (`decode_target_ms=120`, `K=8`, `num_seqs_buckets=[8, 24]`), not a same-instance flag-off/flag-on A/B.
  2. `total_tok_s_per_chip` is `−5.3%` vs the Dec 20 reference (`793.4` vs `838.0`), reflecting higher mean output length (`807` vs `732` tokens, `+10.2%`) and tighter `decode_target_ms=120` decode priority; therefore the `<= 2% no-regression` box is intentionally unchecked.
  3. Individual same-box A/B at `C1, C4, C16` and GSM8K parity remain to be completed before enabling any flag by default.
