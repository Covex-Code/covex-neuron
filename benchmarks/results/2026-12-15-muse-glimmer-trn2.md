# Muse-Glimmer-30B on AWS Trainium2 — Findings Report

**Date:** 2026-12-15 (updated 2026-12-16)  
**Model:** `meta-models/Muse-Glimmer-30B` (BF16, 52 layers, 32 Q / 2 KV heads, hidden 6656, vocab 202048)  
**Environment:** `trn2.48xlarge` Spot, us-west-2b — `i-0878e4e15a9990741` (TP4/TP8 bring-up and TP4 benchmarks, 15 Dec) and `i-0560beb6b2a2d79b0` (restored from snapshot; TP8 benchmarks, prefix-cache test, OTel GRPO check, 16 Dec); `NEURON_LOGICAL_NC_CONFIG=2`, Neuron SDK 2.33.1, vLLM 0.29.0, vLLM Neuron 0.29.0.1.2.0, torch 2.13.0, transformers 5.17.0, Python 3.14 Neuron DLC venv  
**Scope:** A — fixed-weight rollout serving + throughput / TTFT / tokens-per-dollar benchmark (not full online GRPO training); plus OTel GRPO feasibility check

## 1. Executive summary

- Got Muse-Glimmer-30B serving on Trainium2 at **TP=4** and **TP=8** with host sampling, reasoning parsing, `n=8`/concurrent rollouts, and per-token logprobs.
- Found and fixed three blocking issues:
  1. Vision-encoder GELU was not Dynamo-traceable under `libtorch_neuronx_lite` (PR **#31**).
  2. Host sampling crashed on mixed CPU logits / Neuron `SamplingMetadata` and on CPU-unfriendly seeded generators (PR **#32**).
  3. Host sampling crashed on `num_seqs_buckets`-padded decode logits (8 padded vs 3 real requests) (PR **#32**).
- TP=4 benchmark (G=8, 5 telecom prompts, max_tokens=128, logprobs on):
  - **27.3–27.5 completion tok/s** aggregate across `n` concurrency 1/2 and separate concurrency 8/16.
  - **~7,040–7,100 completion tokens per dollar** (derived at us-west-2b Spot $13.9728/hr).
  - TTFT median **0.58 s**; single-stream ITL **~103.5 ms** (~9.66 tok/s); logprobs present on every token.
  - Throughput saturates at decode batch 8; concurrency 16 increases queueing latency (median 66 s vs 40 s) but not tokens/s.
  - Logprobs-off gives 28.55 tok/s vs 27.33 with logprobs on (~4.5% overhead), so the ceiling is model/graph-bound, not CPU logprob overhead.
- TP=8 compiled and served; short greedy/seeded probes match TP4 exactly, seeded `/v1/completions` tokens match 32/32 (max logprob delta 0.0398), but greedy wording on the long telecom prompt diverged (near-tie bf16 reduction-order flip).
- TP=8 benchmark (restored Spot, 5 telecom prompts, G=8, max_tokens=128, T=1.0, logprobs on): **29.96 completion tok/s** (`n=8`, +9.6% vs TP4) and **30.02 tok/s** (`separate` c=8, +9.4%); TTFT median **0.467 s** (−19.5%); tokens/$ 7,718 completion.
- Prefix-cache test on the TP8 restored Spot: text-only 477-token repeated prompt hits 1344/1908 (~70.4%); text-only path works, multimodal end-marker crash not triggered without images.
- OTel GRPO feasibility check: launcher dry-run and host unit tests pass (70 judge + 36 loss/config), but full GRPO on Trainium2 is blocked by OTel as shipped (no published Trainium image, no live LoRA adapter serving, training bases absent). Porting plan is in PR **#34**.
- All work saved locally and in PR #33/#34; instances terminated and final snapshot `snap-036c10a7905949e4a` remains. Total Spot runtime across three stints: ~4.02 h.

## 2. Code and platform fixes

| Area | Finding | Fix / PR |
|---|---|---|
| Vision GELU | `torch._dynamo.exc.Unsupported: Attempted to call function marked as skipped ... torch._C._nn.gelu` from `MuseGlimmerVisionMLP.forward` / `MuseGlimmerVisionAdapter.forward`; `libtorch_neuronx_lite` wraps `F.gelu` in a Python wrapper Dynamo cannot trace | Replace vision MLP/adapter forwards with exact erf GELU (`_gelu_erf`, `@allow_in_graph_cacheable`) — **PR #31**, commit `57426a0` |
| Host-sampling device mismatch | `RuntimeError: Expected all tensors to be on the same device, but found at least two devices, neuron:1 and cpu!` in `Sampler.apply_temperature` because logits are moved to CPU while `SamplingMetadata` stays on Neuron | Copy tensor fields of `SamplingMetadata` to CPU before host `Sampler` (host, ODS-logprob, spec-decode branches) — **PR #32**, commit `ce542f6` |
| Seeded host sampling | `torch.Generator(device=self.device)` creates a Neuron generator while CPU sampler consumes it with CPU noise tensors | Create per-request generator on CPU when `not on_device_sampling` — **PR #32**, commit `32d79c5` |
| Padded decode bucket | `The size of tensor a (8) must match the size of tensor b (3)` in `apply_temperature`; decode padded to `num_seqs_buckets` returns logits for padded rows while metadata has only real requests | Trim `logits[:input_batch.num_reqs]` before host sampler / ODS-logprob sampler — **PR #32**, commit `8d01b21` |
| Launcher | `neuronx-cc` not found under systemd → `posix_spawn failed: No such file or directory`; TP=2 at LNC=2 OOMs; missing EFA device | Add Neuron venv `bin` to PATH; `NEURON_LOGICAL_NC_CONFIG=2`; `NEURON_SKIP_EFA_AFFINITY=1`; explicit `on_device_sampling_config: null` + `--no-async-scheduling` for host sampling |

## 3. Serving configuration (TP=4, final benchmark config)

```bash
export NEURON_LOGICAL_NC_CONFIG=2
export NEURON_SKIP_EFA_AFFINITY=1
export PATH=/opt/aws_neuronx_venv_pytorch_inference_vllm_0_29_0_1_2_0/bin:$PATH
vllm serve /opt/models/Muse-Glimmer-30B \
  --served-model-name Muse-Glimmer-30B \
  --tensor-parallel-size 4 \
  --max-model-len 2048 \
  --max-num-seqs 16 \
  --max-num-batched-tokens 1024 \
  --num-gpu-blocks-override 1024 \
  --limit-mm-per-prompt '{"image": 1, "video": 1}' \
  --media-io-kwargs '{"video": {"num_frames": -1}}' \
  --no-enable-prefix-caching \
  --no-async-scheduling \
  --reasoning-parser muse_glimmer \
  --default-chat-template-kwargs '{"reasoning_strength": "low"}' \
  --additional-config '{"neuron_config": {"num_batched_tokens_buckets": [1024], "num_seqs_buckets": [1, 8, 16], "on_device_sampling_config": null}, "encoder_neuron_config": {"encoder_attention_block_size": 1024, "num_encoder_input_buckets": [1024, 1564, 1632, 2080], "encoder_cache_num_blocks": 16}}' \
  --host 127.0.0.1 --port 8000
```

Notes:
- `on_device_sampling_config` must be **explicitly `null`**; key absent defaults to ODS enabled in vLLM Neuron 0.29.0.1.2.0.
- `--no-async-scheduling` is required with host sampling; async scheduling drops logprobs.
- vLLM 0.29 returns reasoning in `message.reasoning` (not `reasoning_content`); parser sends `to=self` to `reasoning` and `to=user` answer to `content`.

## 4. Validation evidence (TP=4)

- Text smoke: `"What is the capital of France?"` → `content="The capital of France is **Paris**."`, `reasoning` populated.
- Logprobs: `temperature=1.0`, `logprobs=true`, `top_logprobs=5` → HTTP 200, **64/64 tokens** with non-None logprobs and top-k entries.
- Sampling diversity:
  - `n=8` at T=1.0 returns 8 choices; 6 of 8 unique in one max_tokens=64 run (distribution is peaked; diversity is non-zero).
  - 20 repeated T=1.0 calls → 6 unique responses.
- OTel `/v1/completions` probe (`temperature=1.0`, `seed=42`, `logprobs=0`, `return_token_ids=true`): HTTP 200, `token_logprobs` length == `token_ids` length (16/16), `prompt_token_ids` present; same seed produced identical token ids. (Different seeds did not change the first 16 tokens on that short probe because logits are sharply peaked.)
- OTel-shaped chat client (`/v1/chat/completions` with `return_token_ids=true`, `logprobs=true`, `top_logprobs=5`):
  - `mode=n`, G=8 on short prompt, max_tokens=64: 8/8 OK, 314 tokens in 12.25 s = **25.64 tok/s**, 8/8 with `old_logprobs`, 6 unique.
  - `mode=separate`, G=8 concurrency 8: 8/8 OK, 324 tokens in 13.32 s = **24.33 tok/s**, 8/8 with `old_logprobs`, 7 unique.

## 5. TP=4 rollout benchmarks

Workload: 5 telecom prompts (`prompts_telecom.json`), G=8, T=1.0, logprobs on unless noted.  
Tok/$ is **derived** from **$13.9728/hr** (dated us-west-2b `trn2.48xlarge` Spot price, 2026-12-15 08:00 UTC) and makespan: `tokens / (makespan_h × rate)`.

| Config | Requests OK | Completion tokens | Makespan (s) | Completion tok/s | Total tok/s | tok/$ (comp) | tok/$ (total) | Wall median / P90 (s) | Truncation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| n=8, c=1, max 128 | 5/5 | 5,120 | 187.32 | 27.33 | 29.51 | 7,042 | 7,603 | 37.50 / 37.56 | 40/40 length cap |
| n=8, c=2, max 128 | 5/5 | 5,120 | 186.15 | 27.51 | 29.70 | 7,087 | 7,651 | 66.04 / 80.31 | 40/40 length cap |
| separate, c=8, max 128 | 40/40 | 5,120 | 186.59 | 27.44 | 44.93 | 7,070 | 11,576 | 39.56 / 39.88 | 40/40 length cap |
| separate, c=16, max 128 | 40/40 | 5,120 | 185.90 | 27.54 | 45.10 | 7,096 | 11,620 | 65.95 / 79.18 | 40/40 length cap |
| n=8, c=1, max 128, logprobs OFF | 5/5 | 5,120 | 179.33 | 28.55 | 30.83 | 7,356 | 7,942 | 35.91 / 35.99 | 40/40 length cap |
| n=8, c=1, max 256, 1 prompt | 1/1 | 2,048 | 73.50 | 27.86 | — | 7,179 | 7,474 | 73.50 / 73.50 | 8/8 length cap |

Additional metrics for the primary setup (`n=8`, c=1, max 128):
- TTFT (3 streamed single-completion samples, max 64): median **0.580 s**, P90 0.601 s.
- ITL: ~**0.1035 s** (~9.66 tok/s single stream).
- Logprobs: 5/5 requests OK; all generated tokens present.
- Per-request tok/s (separate c=8): median 3.24, P90 4.86; at c=16 median 1.94, P90 4.83.

Key observations:
- Aggregate throughput plateaus at ~27–28 completion tok/s once the decode batch reaches 8; higher concurrency mostly increases queueing latency.
- Longer prompt/generation (256 tokens) shows the same ~27.9 tok/s; content channel is generated (~755 chars mean) alongside ~537 chars reasoning.
- All capped runs hit `finish_reason=length` at max_tokens=128/256; this model with `reasoning_strength: low` naturally runs longer than 128/256 tokens on these prompts.

### TP=8 rollout benchmarks (restored Spot `i-0560beb6b2a2d79b0`)

| Config | Requests OK | Completion tok/s | Total tok/s | tok/$ (comp) | Request wall median / P90 (s) | TTFT median | Logprobs |
|---|---:|---:|---:|---:|---:|---:|---:|
| TP=8 `n=8`, c=1 | 5/5 | **29.96** | 32.34 | 7,718 | 34.13 / 34.55 | **0.467 s** | 5/5 |
| TP=8 `separate`, c=8 | 40/40 | **30.02** | 49.15 | 7,733 | 36.15 / 36.34 | — | 40/40 |

- TP=8 vs TP=4: `n=8` **+9.6%** (27.33 → 29.96 tok/s), `separate` c=8 **+9.4%** (27.44 → 30.02 tok/s);
  TTFT median improves **−19.5%** (0.580 → 0.467 s); ITL median 0.0969 s vs ~0.1035 s.
- Truncation 100% at max_tokens=128 (as on TP4). Raw artifacts: `bench_tp8_n_c1.*`, `bench_tp8_sep_c8.*`.

### Prefix-caching test (TP8, text-only prompt, multimodal config retained)

- Baseline (prefix caching disabled): 477-token prompt repeated 4×, max_tokens=8, wall
  0.801 / 0.789 / 0.784 / 0.787 s; `vllm:prefix_cache_queries_total=0`, hits=0.
- Enabled (`--enable-prefix-caching`): same prompt repeated 4×, wall 0.825 / 0.804 / 0.789 / 0.787 s;
  **prefix queries 1908, hits 1344** (3 × 448 cached tokens; ~70.4% hit rate) — cache works on the
  text-only path and the 0.29 multimodal end-marker crash was not triggered (no image content).
  Wall is dominated by 8-token decode (~0.78 s), so the prefill-cache TTFT gain is small at this
  tiny completion length.
- Raw artifacts: `prefix_baseline.out`, `prefix_enabled.out`. Prefix caching remains off in the
  default launcher because the validated multimodal path is disabled for the 0.29 end-marker bug.

## 6. TP=8 parity

- TP=8 (`muse-glimmer@8`, same flags) compiled fresh graphs (~22 min) and served.
- Comparison against saved `parity_tp4.json`:
  - Short greedy (`capital of France`, T=0): **token ids and text exact match** (36 tokens, stop).
  - Short seeded T=1 (seed=42): **token ids and text exact match** (36 tokens, stop).
  - Seeded `/v1/completions` (seed=1234, logprobs=0): **32/32 token ids exact match**; token logprobs max abs diff **0.039765** (bf16 TP reduction-order delta).
  - Greedy telecom prompt (T=0, max 128): wording diverged (`TP4: "RF propagation problem"` vs `TP8: "handover problem"`; both 128 tokens, finish length) — near-tie greedy flip; TP=8 full long-prompt parity is not exact.
- TP=8 rollout throughput was subsequently benchmarked on a restored Spot instance (see Section 5).

## 7. OTel GRPO on Trainium2 — feasibility check

Checked fresh `farbodtavakkoli/OTel` (`a3b23c7`) on the restored Spot `i-0560beb6b2a2d79b0`:

- **Client/config path works:** `training/llm/scalarlm/train_llm_grpo_scalarlm.py --dry-run` with Muse-Glimmer-30B and `grpo_common/data/grpo_prompts.jsonl` (70 prompts) produced a valid GRPO config: `objective=grpo`, LoRA `r=16, alpha=32`, `pytorch_fsdp`, bf16, `clip_eps=0.2`, `kl_beta=0`, `learning_rate=1e-5`, `batch_size=8`, `max_steps=1`, `verify=true`; `rows_needed=16`, `policy_sync_supported=true`.
- **Host unit tests pass:** `training/llm/grpo_common/tests` **70 passed** (5.44 s); `test_grpo_loss.py` + `test_grpo_config.py` **36 passed** (5.61 s). The dataset-loader test was not collected because the `datasets` package was not installed on the host.
- **Full Trainium2 GRPO is blocked as shipped:** OTel's `DOCKER_IMAGE_TRAINIUM2.md` is documentation-only/unverified and states the Neuron branch does not enable live adapter serving ("Do not claim job hash inference or GRPO support"); no `farbodatdocker/scalarlm:trainium2-v1.0` image is published; the host lacks `/opt/venv` and `/opt/neuron-beta`. OTel's supported GRPO path is GPU (`GRPO_PLATFORM=rocm|cuda`).
- **Next steps:** PR **#34** records the feasibility evidence and staged porting plan (`benchmarks/results/2026-12-16-otel-grpo-trainium2-feasibility.md`): B1 build Trainium image + control plane/API judge + training smoke; B2 Muse-Glimmer training + offline merged-adapter loop; B3 live fixed-rank LoRA buffers + adapter sync (Phase 4). Fastest actual basic GRPO demo today is a supported GPU box.

## 8. Time, cost, and persistence

- Spot runtime total: **4h 01m 24s (~4.02 h)** across three stints:
  - `i-008731149e1b84f0d` (us-west-2a, Spot-reclaimed): 06:59:45–08:15:43 UTC = 1h 15m 58s
  - `i-0878e4e15a9990741` (us-west-2b, terminated): 08:21:09–10:11:14 UTC = 1h 50m 05s
  - `i-0560beb6b2a2d79b0` (us-west-2b, restored from snapshot, terminated 16 Dec): 09:41:38–10:36:59 UTC = 55m 21s
- Approx Spot compute cost: **~$56** before credits (first two stints ~$43.3 at dated $13.9728/hr; restored stint ~$12.8 at dated $13.9232/hr), plus small EBS/snapshot storage.
- Final EBS snapshot: `snap-036c10a7905949e4a` (`muse-trn2-uspw2b-final-tp8-20261215`, completed). Three older snapshots deleted; temporary restore volume `vol-00216614ab46a22ad` deleted.
- No trn2 instances are running in us-west-2; all instances were terminated after reports and artifacts were saved.

## 9. Artifacts and PRs

- Local artifacts: `~/Desktop/muse-glimmer-trn2-artifacts/` and archive `~/Desktop/muse-glimmer-trn2-artifacts.tar.gz`
  - `FINDINGS.md` (detailed append-only log), `SUMMARY.json`, all benchmark `.json`/`.out` files, validation logs, parity JSONs, scripts, prompts
- Local planning docs: `~/Desktop/muse-glimmer-trainium-rollout-plan.md`, `~/Desktop/otel-grpo-trainium2-porting-plan.md`
- GitHub PRs on `Covex-Code/covex-neuron` (all **open, not merged** — awaiting explicit approval):
  - PR **#31** — `fix(muse_glimmer): use traceable erf GELU in vision encoder` (branch `fix/shivam-muse-glimmer-gelu`)
  - PR **#32** — `fix(neuron): move host-sampling metadata to CPU before vLLM Sampler` incl. CPU generators + padded decode trim (branch `fix/shivam-neuron-host-sampling-cpu`)
  - PR **#33** — `docs(muse_glimmer): add Trainium2 bring-up findings and rollout benchmarks` (branch `docs/shivam-muse-glimmer-trn2-findings`; report + summary JSON + bench scripts)
  - PR **#34** — `docs(muse_glimmer): add OTel GRPO Trainium2 feasibility and porting plan` (branch `docs/shivam-otel-grpo-trainium2-plan`; report only)

## 10. Open follow-ups

1. Deeper TP8 parity on long greedy prompts (short/seeded probes exact; long greedy wording differs from near-tie bf16 reduction order).
2. Text-only config validation (`--limit-mm-per-prompt {"image":0,"video":0}` hit encoder-cache issues earlier; kept validated multimodal config; prefix cache was tested on text-only prompts under multimodal config).
3. Prefix cache hit rate was 1344/1908 on repeated 477-token prompt; test with image content remains blocked by the vLLM Neuron 0.29 end-marker bug.
4. OTel Trainium2 GRPO porting is gated on AT&T scope confirmation and Phase 4 (live adapter sync); OTel upstream fork/PR needs explicit fork/upstream approval (repo access is read-only).
5. Investigate ~27–28 tok/s decode plateau (bucketed batch 16 did not scale over 8; model is plain PyTorch paged-KV, optional Phase 3 NKI attention).
6. No further AWS spend unless requested; next benchmark run must be Spot-only.
