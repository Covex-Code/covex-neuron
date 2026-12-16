# Muse-Glimmer-30B on Trainium2 — bring-up, fixes, validation, and rollout benchmark

**Date:** 2026-12-15
**Model:** `meta-models/Muse-Glimmer-30B` (BF16, 52 layers, 32 Q heads / 2 KV heads, hidden 6656, vocab 202048)
**Environment:** `trn2.48xlarge` Spot (`i-0878e4e15a9990741`, us-west-2b), `NEURON_LOGICAL_NC_CONFIG=2`,
Neuron SDK 2.33.1, vLLM 0.29.0, vLLM Neuron 0.29.0.1.2.0, torch 2.13.0, transformers 5.17.0,
Neuron DLC Python 3.14 venv, model weights at `/opt/models/Muse-Glimmer-30B`.
**Spot backups:** EBS snapshots `snap-0b896d154e5787b1c` (first Spot), `snap-0bcf856154a470382` (second Spot host-sampling state), `snap-0fbcb557e9d5576cf` (TP4 G8 state), `snap-036c10a7905949e4a` (final TP8 state; created before terminate).
**Instance status:** `i-0878e4e15a9990741` terminated on 2026-12-15 after saving all reports/artifacts, to stop Spot spend (no trn2 instances remain running in us-west-2). All artifacts are in this folder and pushed on PR #33 branch `docs/shivam-muse-glimmer-trn2-findings`.

## 1. Fixes found and pushed

### 1.1 Vision-encoder GELU is not Dynamo-traceable (`covex-neuron` PR #31)

- Branch: `fix/shivam-muse-glimmer-gelu`, commit `57426a0`
- Failure during TP=4 fullgraph compile:
  `torch._dynamo.exc.Unsupported: Attempted to call function marked as skipped ... torch._C._nn.gelu`
  from `MuseGlimmerVisionMLP.forward` / `MuseGlimmerVisionAdapter.forward`.
- Cause: `libtorch_neuronx_lite` replaces `torch.nn.functional.gelu` with a Python wrapper
  around `torch._C._nn.gelu`, which the fullgraph vision compile cannot trace. Same workaround
  already exists in `qwen3_vl/vision_encoder_bf16.py` and `contrib/models/d1_3b/src/vision.py`.
- Fix: `_gelu_erf` (`0.5 * x * (1 + erf(x * 0.7071067811865476))`, same exact erf math as
  `F.gelu(approximate="none")`) decorated with `@allow_in_graph_cacheable`; patch
  `MuseGlimmerVisionMLP.forward` and `MuseGlimmerVisionAdapter.forward` on the class before
  building the vision tower.

### 1.2 Host sampling / logprobs on Neuron (`covex-neuron` PR #32)

- Branch: `fix/shivam-neuron-host-sampling-cpu`, commits `ce542f6`, `32d79c5`, `8d01b21`
- Failure 1 (logprobs/device mismatch):
  `RuntimeError: Expected all tensors to be on the same device, but found at least two devices, neuron:1 and cpu!`
  in `Sampler.apply_temperature` (`logits.div_(temp.unsqueeze(dim=1))`).
  Fix: copy `SamplingMetadata` tensor fields (`temperature`, `top_p`, `top_k`,
  `prompt_token_ids`, penalties, `allowed_token_ids_mask`) to CPU before invoking the host
  `Sampler` (host-sampling, ODS-logprobs, and non-ODS spec-decode branches).
- Failure 2 (seeded requests):
  `torch.Generator(device=self.device)` creates a Neuron generator for `SamplingType.RANDOM_SEED`
  while host sampling runs on CPU. Fix: create the per-request generator on CPU when
  `not self.on_device_sampling`.
- Failure 3 (bucket-padded decode batch):
  `RuntimeError: The size of tensor a (8) must match the size of tensor b (3) at non-singleton dimension 0`
  in `apply_temperature`. Decode is padded to a `num_seqs_buckets` size, so the model returns
  logits for padded rows while `sampling_metadata` has one row per real request. Fix: trim
  `logits[:input_batch.num_reqs]` before the host sampler (and before the ODS-logprobs sampler).

### 1.3 Launcher / platform notes (instance-level, not repo code)

- `NEURON_LOGICAL_NC_CONFIG=2` is required; TP=2 (48 GiB/rank) OOMs on ~56 GB BF16 weights.
- `NEURON_SKIP_EFA_AFFINITY=1` avoids `No EFA device found` on the Spot instance.
- The systemd service PATH must include the Neuron venv `bin`; otherwise `neuronx-cc` is not
  found and compilation fails with `posix_spawn failed: No such file or directory`.
- `on_device_sampling_config` must be explicitly `null` to disable ODS (key absent defaults to
  ODS enabled in vLLM Neuron 0.29.0.1.2.0), and `--no-async-scheduling` is required with host
  sampling (async scheduling drops logprobs and requires ODS).
- In vLLM 0.29 the reasoning channel is returned in `message.reasoning` (not
  `reasoning_content`); `--reasoning-parser muse_glimmer` puts `to=self` in `reasoning` and
  the final answer in `content`.

## 2. Serving configuration (TP=4, Phase 2 buckets)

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

## 3. Validation results (TP=4, 2026-12-15 UTC)

- Text chat works: `"What is the capital of France?"` → `content="The capital of France is **Paris**."`
  (`reasoning` populated from `to=self`).
- Host sampling with `temperature=1.0`, `logprobs=true`, `top_logprobs=5`: HTTP 200,
  64/64 generated tokens have non-None logprobs, each with `token/logprob/bytes/top_logprobs`.
- Diversity:
  - `n=8` T=1.0 on short prompt → 8 choices, 8 distinct texts (unique reasoning+content 8 in final check;
    6 unique in one earlier check due peaked logits; non-zero diversity).
  - 20 repeated T=1.0 calls → 6 unique outputs.
- OTel-style `/v1/completions` probe (`temperature=1.0`, `seed=42`, `logprobs=0`,
  `return_token_ids=true`): 200, `token_logprobs` length == `token_ids` length (16/16),
  `prompt_token_ids` present; same seed produced identical token ids.
- OTel chat client (`otel_muse_rollout.py`, `/v1/chat/completions`, `return_token_ids=true`,
  `logprobs=true`, `top_logprobs=5`):
  - `mode=n` G=8 on "capital of France": 8/8 OK, 314 completion tokens in 12.25 s =
    **25.64 tok/s**, 8/8 with `old_logprobs`, 6 unique completions (1/8 length-truncated at
    max_tokens=64).
  - `mode=separate` G=8 seed 0..7 concurrency 8: 8/8 OK, 324 tokens in 13.32 s =
    **24.33 tok/s**, 8/8 with `old_logprobs`, 7 unique.
- 20-call diversity check: 6 unique responses (max_tokens=16).

## 4. Rollout benchmarks (TP=4, 2026-12-15)

Prompts: 5 telecom prompts in `prompts_telecom.json`. Hourly rate used for derived
tokens/$: **$13.9728/hr** (Spot `trn2.48xlarge`, us-west-2b, 2026-12-15 08:00 UTC
price from AWS Spot price history). Tokens/$ is derived: `tokens / (makespan_h * rate)`.

### TP=4 G=8, mode=n (one request per prompt, n=8), concurrency=1, max_tokens=128, logprobs=true

- Requests: 5/5 OK, choices 40, completion tokens 5120 (=5×8×128), prompt tokens 408
- Makespan: 187.32 s → **27.33 completion tok/s**, 29.51 total tok/s
- Tokens/$ (derived): **7,042 completion** / **7,603 total**
- Request wall (s): median 37.50, P90 37.56
- Truncation: 40/40 hit max_tokens=128 (reasoning ~454 chars mean; content ~132 chars mean)
- Logprobs: 5/5 requests OK
- TTFT (3 streamed single-completion samples, max_tokens=64): median **0.580 s**,
  P90 0.601 s; ITL ~0.1035 s (≈9.66 tok/s single stream)
- Raw artifacts: `bench_tp4_n_c1.out`, `bench_tp4_n_c1.json`

### TP=4 G=8, mode=separate (OTel-style individual requests with seeds), concurrency=8, max_tokens=128, logprobs=true

- Requests: 40/40 OK, completion tokens 5120 (=40×128), prompt tokens 3264
- Makespan: 186.59 s → **27.44 completion tok/s**, 44.93 total tok/s
- Tokens/$ (derived): **7,070 completion** / **11,576 total**
- Per-request wall (s): median 39.56, P90 39.88, min 13.33 (early requests finish before queue clears)
- Per-request tok/s: median 3.24, P90 4.86, max 9.60
- Truncation: 40/40 hit max_tokens=128
- Logprobs: 40/40 requests OK
- Raw artifacts: `bench_tp4_sep_c8.out`, `bench_tp4_sep_c8.json`

### TP=4 G=8, mode=separate, concurrency=16, max_tokens=128, logprobs=true

- Requests: 40/40 OK, completion tokens 5120, prompt tokens 3264
- Makespan: 185.90 s → **27.54 completion tok/s**, 45.10 total tok/s
- Tokens/$ (derived): **7,096 completion** / **11,620 total**
- Per-request wall (s): median 65.95, P90 79.18, min 13.28 (queueing; throughput saturated vs concurrency 8)
- Per-request tok/s: median 1.94, P90 4.83, max 9.64
- Truncation: 40/40 hit max_tokens=128
- Logprobs: 40/40 requests OK
- Raw artifacts: `bench_tp4_sep_c16.out`, `bench_tp4_sep_c16.json`

Note: aggregate decode throughput is ~27.3–27.5 completion tok/s at both concurrency 8 and
concurrency 16 (and in n=8 mode), i.e. it saturates at a decode batch of 8; higher concurrency
raises queueing latency but not tokens/s.

### TP=4 G=8, mode=n, concurrency=2 prompts in flight (16 sequences), max_tokens=128, logprobs=true

- Requests: 5/5 OK, choices 40, completion tokens 5120, prompt tokens 408
- Makespan: 186.15 s → **27.51 completion tok/s**, 29.70 total tok/s
- Tokens/$ (derived): **7,087 completion** / **7,651 total**
- Request wall (s): median 66.04, P90 80.31, min 39.78 (two 8-completion requests in flight;
  first prompt finishes earlier as second prefills/waits)
- Per-request tok/s: median 15.51, P90 25.74, min 12.75, max 25.74
- Truncation: 40/40 hit max_tokens=128
- Logprobs: 5/5 requests OK
- Raw artifacts: `bench_tp4_n_c2.out`, `bench_tp4_n_c2.json`

### TP=4 G=8, mode=n, concurrency=1, max_tokens=128, logprobs=OFF (attribution)

- Requests: 5/5 OK, completion tokens 5120, prompt tokens 408
- Makespan: 179.33 s → **28.55 completion tok/s**, 30.83 total tok/s
- Tokens/$ (derived): **7,356 completion** / **7,942 total**
- Request wall (s): median 35.91, P90 35.99
- Truncation: 40/40 hit max_tokens=128
- Vs logprobs-ON `n=8` (27.33 tok/s): host sampling + logprobs adds only ~4.5% overhead;
  the ~27–28 tok/s decode ceiling is model/graph bound, not CPU logprobs.

### TP=4 G=8, mode=n, concurrency=1, max_tokens=256, 1 prompt, logprobs=true (longer-cap check)

- Requests: 1/1 OK, choices 8, completion tokens 2048 (=8×256), prompt tokens 84
- Makespan: 73.50 s → **27.86 completion tok/s**
- Tokens/$ (derived): **7,179 completion** / **7,474 total**
- Truncation: 8/8 hit max_tokens=256 (content ~755 chars mean, reasoning ~537 chars mean)
- Logprobs: 1/1 request OK
- Confirms ~27–28 tok/s holds at longer sequence length; content channel is generated
  (not just reasoning), but this model with `reasoning_strength: low` still runs past 256 tokens.

### TP=4 fixed-request parity artifact (for TP8 comparison)

Saved `parity_tp4.json`:
- chat greedy short: `content="The capital of France is **Paris**."`, 36 tokens, finish stop
- chat seeded T=1 seed=42: same content, 36 tokens, finish stop
- `/v1/completions` seeded T=1 seed=1234, `logprobs=0`: 32 tokens, 32 token logprobs
- chat greedy telecom prompt: 128 tokens, finish length, content starts "Dropped calls on entry..."

### TP=8 G=8 benchmark (2026-12-16, restored Spot)

Same workload/config as TP4 (`mode=n`, 5 telecom prompts, max_tokens=128, T=1.0,
logprobs on, concurrency=1), on restored Spot `i-0560beb6b2a2d79b0`:
- Requests: 5/5 OK, completion tokens 5120, prompt tokens 408
- Makespan: 170.92 s → **29.96 completion tok/s**, 32.34 total tok/s
- Vs TP4 n c1 (27.33 tok/s): **+9.6%**; TTFT median **0.467 s** vs 0.580 s (−19.5%);
  ITL median **0.0969 s** vs ~0.1035 s; tokens/$ (derived) **7,718 completion** / 8,333 total
- Request wall (s): median 34.13, P90 34.55; logprobs 5/5; truncation 40/40 at cap
- Raw artifacts: `bench_tp8_n_c1.out`, `bench_tp8_n_c1.json`

TP8 `separate` concurrency=8 (OTel-style, 40 requests, max_tokens=128, logprobs on):
- Requests: 40/40 OK; completion tokens 5120; prompt tokens 3264; makespan 170.58 s
- **30.02 completion tok/s**, 49.15 total tok/s; tokens/$ **7,733 completion** / 12,663 total
- Request wall (s): median 36.15, P90 36.34; per-request tok/s median 3.54, P90 5.32
- Logprobs 40/40; truncation 40/40 at cap
- Vs TP4 separate c8 (27.44 tok/s): **+9.4%**
- Raw artifacts: `bench_tp8_sep_c8.out`, `bench_tp8_sep_c8.json`

### TP=8 bring-up and KV-head replication parity

- TP=8 service (`muse-glimmer@8`, same flags, LNC=2, host sampling, buckets [1,8,16]) compiled
  fresh TP=8 graphs (~22 min) and started successfully.
- Fixed probes against saved `parity_tp4.json`:
  - `chat_greedy_short` (capital of France, T=0): **token ids and text exact match** (36 tokens, stop)
  - `chat_seeded_t1` (capital of France, T=1, seed=42): **token ids and text exact match** (36 tokens, stop)
  - `/v1/completions` seeded T=1 seed=1234, logprobs=0: **32/32 token ids exact match**;
    token logprobs max abs diff **0.039765** (bf16 TP reduction-order difference; same tokens)
  - `chat_greedy_telecom` (T=0, max_tokens=128): diverged in greedy wording
    (`TP4: "RF propagation problem"` vs `TP8: "handover problem"`; both 128 tokens, finish length).
    This is a near-tie greedy flip consistent with the bf16 reduction-order logprob delta above;
    full TP8 parity on the long greedy prompt is not exact — flag for follow-up validation.
- TP=8 rollout throughput benchmark was **not run**; the instance was terminated to stop spend
  after saving the TP8 parity data and final snapshot. Raw parity files: `parity_tp4.json`,
  `parity_tp8.json`, `parity_tp4.out`, `parity_tp8.out`.

### Final data-retention checklist

- Local artifacts: `~/Desktop/muse-glimmer-trn2-artifacts/` (FINDINGS.md, all benchmark JSON/out,
  validation logs, parity files, scripts, prompts, log listing).
- GitHub: PR #33 branch `docs/shivam-muse-glimmer-trn2-findings` (report + bench scripts).
- EBS snapshots: `snap-0b896d154e5787b1c`, `snap-0bcf856154a470382`,
  `snap-0fbcb557e9d5576cf`, `snap-036c10a7905949e4a` (final TP8 state).
- Running trn2 instances in us-west-2: none (terminated). Ergo instance in us-east-2 was untouched.

## 5. Reproduction scripts

Saved in this artifacts folder:
- `muse_bench.py` — OpenAI chat rollout benchmark (n/separate modes, latency, tok/s, TTFT,
  truncation/error, tokens/$)
- `otel_muse_rollout.py` — OTel-shaped chat rollout client (`chat_rollout`, `rollout_stats`)
- `probe_otel.py` — OTel `/v1/completions` seed/logprobs/token-id probe
- `validate_muse.py` — Phase 1 smoke + logprobs + diversity + n=8 checks
- `bench_rollout.py` — initial G-completion benchmark helper
- `run_muse.sh` — launcher with current TP=4 serving config
- `prompts_telecom.json` — 5 telecom prompts
