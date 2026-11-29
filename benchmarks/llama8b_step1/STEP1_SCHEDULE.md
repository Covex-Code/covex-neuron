# Step 1 Trainium2 Execution Runbook (Fail-Fast, Budget-Capped)

## Guardrails, Ownership & Cache Policy
- **Launch & Push Ownership:** The **user** launches the `trn2.48xlarge` Spot instance and approves any GitHub pushes (`fix/attention-tkg-dynamic-fa` / `feat/llama8b-dynamic-fa` feature branches only, **never `main`**). Local edits can also be synced directly to the instance via `rsync` of `/Users/covex/Downloads/antigravitytest/{nki-library,covex-neuron,step1}`.
- **Instance Budget & Watchdog:** Single `trn2.48xlarge` Spot (`16` chips, `64` logical cores at LNC2), hard shutdown watchdog timer (`<= 60` min) + `$13` total budget cap (`~$4` cap on Phase 1A).
- **Scope Guard:** `Qwen3-32B` wiring in `qwen3/model.py` stays parked (flag off) outside Llama Phase 1A/1B spend.
- **Isolated Compile Caches:** Never share compile caches across arms or between `32K` kernel tests and `16K` serving:
  - Kernel boundary tests: `/tmp/cache_trn2_boundaries_{old,fixed}_{16k,32k}`
  - Serving arms: `/tmp/cache_serve/<arm>` with `unset NEURON_LIBTORCH_REMOTE_CACHE` and per-arm `NEURON_LIBTORCH_CACHE_ROOT`, `VLLM_CACHE_ROOT`, `TORCH_NEURONX_NEFF_CACHE_DIR`.
- **Same Matched Config (`c8` & `c32`):** Every compared stock vs candidate pair uses identical checkpoint (`Llama-3.1-8B-Instruct` BF16), `TP=8` (`cores 0-7`), `--max-model-len 16384`, `--no-enable-prefix-caching`, `num_batched_tokens_buckets=[1024,8192]`, `all_greedy=true`, and matched `--max-num-seqs` (`8` for `c8`; `32` in its own server pair for `c16`/`c32`).

---

## Phase 1A — Adversarial Gate + Matched Stock Decode & Prefill Profiles (~20 min, ~$3–4 Cap)
**Pre-Registered Phase 1A Pass Gate (all 3 required before spending on Phase 1B; any failure stops Step 1 here):**
1. **On-Device Dynamic-FA Boundary Proof (`~5 min`):**
   - Run `nki-library/test/integration/nkilib/core/attention/test_dynamic_fa_boundaries_trn2.py` with `COVEX_NKILIB_FA_TILE_SIZE ∈ {1024, 2048, 4096, 8192}` on both `S_ctx=16384` and `S_ctx=32768`, `batch ∈ {8, 32}`, including `--compare-old` against pinned `726c501`.
   - Pass gate: Old `726c501` fails adversarial needle at `2*tile*k + 1`; fixed `bd02719+` passes all boundary lengths (`diff < 0.05` vs static).
2. **Stock (`e16d424`) Baseline Profiles — BOTH Decode AND 1024-Prefill (`~10 min`):**
   - Note from Step 0 code inspection: MRv2 already sets `kv_segment_size_buckets=[8192]` for `1024`-token prefills (`use_block_kv=True` + `NF.segmented_attention`, **not** `_write_kv_cache` / `index_put_`).
   - Run `PROFILE=1` on stock `c8` (`1024/256`) capturing **all ranks summary + rank-0 parquet** for **every NEFF** (decode NEFF + `1024`-token prefill NEFF with default `kv_segment_size_buckets=[8192]`, plus 1 quick prefill check with `kv_segment_size_buckets=[1024]` if time allows).
   - Run `step1/analyze_profile.py` to parse cleanly and answer:
     1. Exact stock decode NEFF median ms (vs `11.07 ms` client steady ITL).
     2. Exact stock `1024`-prefill NEFF median ms, HBM reads, HBM writes, and spill bytes — locating the actual source of the `~102 ms` / `~20 GB` write cost (e.g., `prior_seg_size=8192`, full-KV aliasing, or `qkv_proj`/`mlp`).
     3. Whether `DmaPacket` endpoint filtering and GpSIMD activity confirm paged-KV descriptor generation overhead.
3. **Flags-Off Stock Regression Check (`~5 min`):**
   - Verify `feat/llama8b-dynamic-fa` with `COVEX_DECODE_DYNAMIC_FA=0` and `COVEX_LLAMA_FUSE_POST_ATTN_NORM=0` achieves exact Tier 1 parity (`TIER1_EXACT_PASS` via `eval_accuracy_contract.py --stock-url`) and matched speed vs `e16d424` on Trn2 hardware.

---

## Phase 1B — Isolated Unprofiled Serving & Contract Gate (~25–35 min, ~$5–9 Remaining Cap)
**Gate Rule:** `eval_accuracy_contract.py --stock-url ...` is a **Tier 1 exact-parity gate only**. Any candidate failing Tier 1 may only advance to `3` repeated **unprofiled** (`PROFILE=0`) serving windows if full-vocabulary FP32 `raw_logits` pass `eval_accuracy_contract.py --full-logits-npz` + WikiText PPL + GSM8K `N>=200`.

### Candidate Priority Order
1. **Priority 1 — Dynamic FA (`COVEX_DECODE_DYNAMIC_FA=1`):**
   - Test `COVEX_NKILIB_FA_TILE_SIZE=2048` (`blk_len=16`, scans `4K` at `B=8` and `2K` at `B=32`) and `4096` (`blk_len=32`, scans `8K` at `B=8` and `4K` at `B=32`), plus `1024` (`blk_len=8`) only if `2048` shows clear attention win and clean accuracy.
   - Check both `c8` (`--max-num-seqs 8`) and `c16`/`c32` (`--max-num-seqs 32`, `B=32` batch-sharded path).
2. **Priority 2 — Prefill Segment-Size / KV-Aliasing Optimization (conditional on Phase 1A prefill profile):**
   - Only if Phase 1A `1024`-prefill profile identifies a clear, addressable bottleneck (such as `prior_seg_size=8192` vs `[1024]` or full-KV aliasing overhead), evaluate an isolated prefill-only candidate arm first, then combine with Dynamic FA.
3. **Priority 3 — Post-Attention RMSNorm + Residual Fusion (`COVEX_LLAMA_FUSE_POST_ATTN_NORM=1`):**
   - Run isolated against stock (`c8`) only if budget remains; expect `< 5%` alone, useful data before combining or planning Step 2 NKI decode kernels.

## Promotion Criteria
- Must clear **`>= +5.0%` whole-window `output tok/s`** over matched stock across 3 unprofiled windows, report p90 TTFT/TPOT, and pass `accuracy_contract.md`.
- Same `nki-library` dynamic-FA fix unblocks follow-up verification on **Qwen3-32B** (`q32-F4`) without extra kernel work.
