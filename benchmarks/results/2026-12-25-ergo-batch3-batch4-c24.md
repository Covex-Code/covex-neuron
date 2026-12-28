# Amazon Ergo: Opt-In Batch 3 & Batch 4 P90 DSpark, Scheduler, Prefill & Verify-Block Optimizations (1-Hour AgentX C24)

> **Internal and unofficial (`C24` 1-hour validation; not a 6-point headline curve promotion).**

- **Date**: 2026-12-25
- **Hardware / SDK**: 1× `trn2.48xlarge` (16 Trainium2 chips, `TP=64, DCP=8, LNC=2`), vLLM `0.32.0`, `vllm-neuron` `0.32.0.1.4.0`, Neuron SDK `2.34`
- **Model**: `Amazon-FMR/Ergo` (`MXFP4 → FP8 e5m2` routed experts, `VLLM_NEURON_ERGO_FP32_REDUCE=all`) + native BF16 `Amazon-FMR/Ergo-dspark` (`K=8`, `32,768` shipped window, `ring_slots=24`, `draft_kv_dtype=bfloat16`, real lossless acceptance)
- **Base / Measured commit**: Rebased onto `Covex-Code/covex-neuron` `main` `2d91d35` (`0` commits behind `main`); measured at `ac01e98` (`port/ergo-batch3-batch4-p90`). Every new optimization is independently opt-in and **default-OFF**, preserving upstream `main` behavior identically when unset.
- **Sanitized raw export**: [`2026-12-25-ergo-batch3-batch4-c24/c24/profile_export.jsonl`](2026-12-25-ergo-batch3-batch4-c24/c24/profile_export.jsonl) (`435` records: `384/0` profiling OK/err, `15/36` warmup OK/err; reproduces exact scores via `python3 -I benchmarks/agentx/score.py benchmarks/results/2026-12-25-ergo-batch3-batch4-c24/c24 --chips 16`)

## Opt-In Flags Included in This PR (All Default-OFF)

- **Batch 3 — DSpark Ring, Prefix Cache & Adaptive Verify (all ON in this C24 run):**
  - `VLLM_NEURON_DSPARK_RING_LNC2=1` — LNC=2 even/odd tile-split DSpark NKI ring attention kernel with SBUF `nisa.sendrecv` online-softmax merge.
  - `VLLM_NEURON_DSPARK_RING_PREFIX_CACHE=1` (with `VLLM_NEURON_DSPARK_RING_EXTRA_SLOTS=0`, `VLLM_NEURON_DSPARK_RING_HOST_SLOTS=32`) — prefix-persistent 32K DSpark KV ring across multi-turn prefix hits via deterministic SPMD rolling hashes, zero-copy HBM LRU slot affinity, and replica-matched Host-RAM snapshot/restore.
  - `VLLM_NEURON_DSPARK_ROWS_SHARE_PAD=1` — collapses padding slots in `VLLM_NEURON_DSPARK_ROWS` graphs into one shared tail padding row (`graph_rows - 1`), reclaiming up to `padded_reqs - n - 1` draft rows per step.
  - `VLLM_NEURON_DSPARK_CONFIDENCE_ADAPTIVE=1` (`VLLM_NEURON_DSPARK_CONF_MIN_PROB=0.15`) — activates DSpark's `confidence_head.proj` inside the drafter Markov loop and runs CoRe-Draft max-marginal-gain row allocation + graph downshifting in `NeuronScheduler._share_verify_rows`.
- **Batch 4 — Scheduler ITL Guard, Adaptive FP8 Prefill CTE & Grouped-Block SWA/Tiered Verify:**
  - `VLLM_NEURON_INTERLEAVE_ITL_GUARD=1` (`VLLM_NEURON_INTERLEAVE_ITL_GUARD_OSL=200`, `VLLM_NEURON_INTERLEAVE_MAX_DECODE_STEPS=24`, `VLLM_NEURON_INTERLEAVE_SUBCHUNK_TOKENS=512`, `VLLM_NEURON_INTERLEAVE_MIN_DECODE_CONCURRENCY=1`, `VLLM_NEURON_DECODE_TARGET_MS=100`, `VLLM_NEURON_PREFILL_TAIL_BUCKETS=512`) — **ON in this C24 run**: projected-ITL interleave guard and risk-gated adaptive `512`-token prefill sub-chunking.
  - `VLLM_NEURON_ERGO_FP8_CTE_OPT=1` — **ON in this C24 run**: adaptive multi-block (`B=128/256/512`) FP8 prefill MoE NKI kernel with in-kernel `nisa.nonzero_with_count` compaction (recovers small-subchunk prefill latency).
  - `VLLM_NEURON_ERGO_VERIFY_BLOCK_SWA=1` & `VLLM_NEURON_ERGO_VERIFY_BLOCK_TIERED=1` — **kept OFF (`0`) in this conservative C24 run** (alongside `VLLM_NEURON_ERGO_VERIFY_BLOCK_ROWS=0`); verified via unit tests, multi-rank DCP=4 parity, and Trn2 LNC=2 `nkilib` simulation (including the `ac01e98` power-of-2 `<= 128` gather chunking fix for `[NCC_EBIR026]` on `padded_reqs=24, K=8`).
- **Base Stack (`main`):** Batch 1 + Batch 2 flags (`TKG_DGE=hw2`, `TKG_NBUF=6`, `DENSE4_AUTO_CROSSOVER=1`, `FUSED_ROUTER=1`, `FUSED_POST_FFN=1`, `FUSED_SHARED_EXPERT=1`, `HIERARCHICAL_AR=1`, `PREFILL_GLOBAL_FLAT=1`), D-Stack (`KV_SPLIT_POOL=1`, `fp8_packed_kv=true`, `DSPARK_STACK=1`, `DSPARK_GROUP_RING=1`, `DSPARK_RING_KERNEL=1`, `DSPARK_ROWS=32,64`, `--async-scheduling`, async Host RAM `OffloadingConnector` `512 GiB`, `INPUT_BATCH_CACHE=1`, `SPEC_PREP_CACHE=1`, `SWA_TABLE_ON_DEMAND=1`, `TAIL_TOKEN_IDS=1`), `max_model_len=524288`, `max_num_seqs=24`, `gmu=0.80`, `num_seqs_buckets=[24]`, `decode_context_length_buckets=[262144]`, `decode_grid_buckets=[[24, 524288]]`.

## 1-Hour AgentX C24 Results (512K context, scored with `benchmarks/agentx/score.py --chips 16`)

| Metric | Upstream D-Stack Ref (2026-12-20) | PR #53 Batch 1+2 Ref (2026-12-22) | Batch 3+4 + Batch 1+2 + D-Stack (2026-12-25) | vs PR #53 | vs D-Stack |
|---|---:|---:|---:|---:|---:|
| **P90 decode interactivity (`1000 / P90 ITL`)** | 6.283 tok/s/u | 7.897 tok/s/u | **10.398 tok/s/u** | **+31.7%** | **+65.5%** |
| **Mean decode interactivity** | — | 10.73 tok/s/u | **14.16 tok/s/u** | **+32.0%** | — |
| **ITL p50 / p90** | 124.43 / 159.16 ms | 90.85 / 126.62 ms | **70.07 / 96.17 ms** | **−22.9% / −24.1%** | **−43.7% / −39.6%** |
| **Total throughput (incl. cached input)** | 838.0 tok/s/chip | 793.4 tok/s/chip | **862.7 tok/s/chip** | **+8.7%** | **+2.9%** |
| **Output throughput** | 5.232 tok/s/chip | 5.303 tok/s/chip | **5.449 tok/s/chip** | **+2.8%** | **+4.1%** |
| **TTFT p50 / p90** | 56.30 / 268.17 s | 22.69 / 259.23 s | 64.26 / **237.63 s** | +183% / **−8.3%** | +14.1% / **−11.4%** |
| **E2E p50 / p90** | 128.09 / 439.21 s | 67.92 / 419.29 s | 115.17 / **307.03 s** | +69.6% / **−26.8%** | **−10.1% / −30.1%** |
| **P90 E2E-normalized interactivity** | 0.604 tok/s/u | 0.943 tok/s/u | 0.717 tok/s/u | −24.0% *(see caveats)* | **+18.7%** |
| **Mean input / output tokens** | 116,531 / 732 | 119,969 / 807 | 129,093 / 821 | +7.6% / +1.7% | +10.8% / +12.2% |
| **Profiling window / OK / Errors** | 3,629.5 s / 415 / 0 | 3,615.6 s / 380 / 0 | **3,614.1 s / 384 / 0** | **0 profiling errors** | **0 profiling errors** |
| **Warmup OK / Errors** | 18 / 33 | 16 / 35 | 15 / 36 | Warmup-only (`InvalidInferenceResultError`) | Warmup-only |

### Server Telemetry Highlights (from live `trn2.48xlarge` log)
- **DSpark real lossless acceptance (`K=8`, `32,768` window, BF16 draft KV, `meets_shipped_window=true`)**: mean acceptance length **`3.666` tokens/step** (`p50 = 3.490`, `p90 = 4.751`, `61.3%` accepted/drafted).
- **ITL clamping**: `p50 = 70.07 ms`, `p90 = 96.17 ms`, `p95 = 99.89 ms`, `max = 116.05 ms` across all 384 profiled requests (tightly bounded under `DECODE_TARGET_MS=100`).
- **Prefix cache**: `49.3%` HBM prefix hit rate, `79.1%` external Host RAM prefix cache hit rate; `0` server errors across the full 1-hour run.

## Correctness, Verification & Caveats

- **Off-device CPU / NKI-sim unit & regression suites**: **257/257 PASS** across all Batch 3 + Batch 4 unit, scheduler, multi-rank DCP=4 parity, and Trn2 LNC=2 `nki.simulate` kernel tests (`moe_cte_fp8_opt.py` FP8 e5m2/e4m3, `dspark_ring_lnc2`, SWA grouped-block odd `B=11/27/31`, and `[NCC_EBIR026]` power-of-2 `<= 128` gather regression tests for `padded_reqs=24, K=8`).
- **GSM8K device accuracy parity**: **Pending** (not yet executed on this server).
- **Disclosure / why all flags remain default-OFF**:
  1. This C24 run is a **separate-instance** comparison against the published Dec 22 PR #53 and Dec 20 D-Stack references (not a same-instance flag-off/flag-on A/B).
  2. `TTFT p50` (`64.26 s`) and `P90 E2E-normalized interactivity` (`0.717` vs `0.943` in PR #53) reflect setting `VLLM_NEURON_WAITING_ORDER=hit_first` with `VLLM_NEURON_TTFT_GUARD_S=0` (starving cold turn-1 prompts) plus tighter `decode_target_ms=100` decode priority; therefore the `<= 2% no-regression` box is intentionally unchecked.
  3. `VLLM_NEURON_ERGO_VERIFY_BLOCK_SWA` and `VLLM_NEURON_ERGO_VERIFY_BLOCK_TIERED` were kept `0` in this run and remain opt-in default-OFF pending dedicated device A/B runs alongside GSM8K and `C1/C4/C16` sweeps.
