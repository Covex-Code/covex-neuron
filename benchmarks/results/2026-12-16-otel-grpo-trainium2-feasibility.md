# OTel GRPO on Trainium2 — feasibility check and porting plan

**Date:** 2026-12-16  
**OTel revision checked:** `farbodtavakkoli/OTel` `a3b23c7` (fresh clone `/tmp/OTel-full`)  
**Trainium host checked:** `trn2.48xlarge` Spot `i-0560beb6b2a2d79b0` (us-west-2b), Neuron SDK 2.33.1, vLLM 0.29.0, vLLM Neuron 0.29.0.1.2.0, torch 2.13.0, Python 3.14 DLC venv  
**Scope:** can `training/llm/scalarlm/train_llm_grpo_scalarlm.py` run the basic GRPO loop on Trainium2 with Muse-Glimmer-30B?

## 1. Result in one paragraph

The OTel GRPO **client/config path works** on Trainium2: the launcher dry-run succeeds against Muse-Glimmer-30B and the 70-prompt `grpo_prompts.jsonl` dataset, and the host-side tests pass (`70/70` judge tests, `36/36` GRPO loss/config tests). A **real GRPO training run is not supported as shipped**: OTel's `DOCKER_IMAGE_TRAINIUM2.md` is documentation-only/unverified, there is no published Trainium image, and the Neuron serving branch explicitly strips live LoRA/adapter serving. Full GRPO on Trainium requires the porting work below (image + training stack + live adapter sync). The shortest path to *see basic GRPO work today* is a supported GPU box (`GRPO_PLATFORM=rocm` or `cuda`).

**Status:** feasibility/planning report only — implementation stages B1–B3 have not started; no code or runtime change is included in this PR.

## 2. Evidence from the Trainium2 check

### Dry-run (succeeded)

Ran in the Neuron venv on the restored Spot with Muse-Glimmer-30B and OTel's `training/llm/grpo_common/data/grpo_prompts.jsonl` (70 prompts):

- `objective: grpo`, `training_mode: grpo`
- LoRA: `r=16`, `lora_alpha=32`
- `distribution_strategy: pytorch_fsdp`, `bfloat16`, `attn_implementation: sdpa`
- `clip_eps: 0.2`, `kl_beta: 0.0`, `learning_rate: 1e-5`, `batch_size: 8`
- `max_steps: 1`, `verify: true`, `rows_needed: 16`, `policy_sync_supported: true`
- Reward/judge: shared `grpo_common` contract; 70-prompt telecom dataset

### Unit tests (passed on host venv)

- `training/llm/grpo_common/tests`: **70 passed** in 5.44 s
- `training/llm/scalarlm/repo/test/unit/test_grpo_loss.py` + `test_grpo_config.py`: **36 passed**
- (Dataset-loader test was not collected because the `datasets` package is not installed on the host; `jsonlines` was installed and the launcher imports worked.)

### What is blocked as shipped

OTel's own `training/llm/scalarlm/docs/DOCKER_IMAGE_TRAINIUM2.md` states:

> Status: recipe documentation only. No Trainium image was found in the local Docker inventory.
> Registry availability, build success and all runtime behavior remain unverified, awaiting
> the Trainium agent.
>
> The Neuron branch does not enable live adapter serving. Do not claim job hash inference
> or GRPO support.

And the README image table lists `farbodatdocker/scalarlm:trainium2-v1.0` as "Build target only, not an available image; build and hardware validation pending."

On the checked host:

- No published `farbodatdocker/scalarlm:trainium2-v1.0` image was available.
- The host has the vLLM Neuron venv (`/opt/aws_neuronx_venv_pytorch_inference_vllm_0_29_0_1_2_0`) but not the training prerequisites `/opt/venv` or `/opt/neuron-beta`.
- Docker 29.9.3 is present, but there is no Trainium ScalarLM image to run.
- The supported GRPO paths in OTel are GPU (`GRPO_PLATFORM=rocm|cuda`); H100 GRPO is also noted unverified in OTel's README.

## 3. Gap analysis (what must change for Trainium2 GRPO)

| # | Gap | Evidence in OTel / our stack | Porting action |
|---|---|---|---|
| 1 | No Trainium2 ScalarLM image | `repo/Dockerfile.trainium` needs `NEURON_BASE` + `NEURON_TRAIN_BASE` (training base must contain `/opt/venv`, `/opt/neuron-beta`); `build_image.sh TARGET=trainium` output is unverified | Pin exact serving/training Neuron DLC image digests, build image, publish provenance labels; validate imports and runtime |
| 2 | No live LoRA adapter serving on Neuron | GPU path sets `SCALARLM_ENABLE_LORA=true`, uses `--enable-lora` and `/v1/load_lora_adapter`; `infra/cray_infra/one_server/create_vllm.py:68-71` drops `--enable-lora`, `--enable-tokenformer`, `--gpu-memory-utilization` when `VLLM_TARGET_DEVICE=neuron` | Build Phase 4 path: precompiled fixed-rank LoRA buffers in Muse-Glimmer plugin + worker endpoint updating HBM buffers, then connect OTel `sync_adapter` (see section 5) |
| 3 | ScalarLM control plane endpoints absent on vanilla vLLM Neuron | OTel loop calls `/v1/health` expecting `{"all":"up"}`, submits training through `/v1/megatron/train/{job}`, polls job status, and calls `/v1/generate` + `/v1/generate/get_results` for adapter sync (`utils.py:109-303`) | Run the ScalarLM API/fastapi wrapper from the Trainium image around the vLLM Neuron server, or add a thin ScalarLM compatibility shim; our vLLM Neuron `/v1/completions` already returns logprobs + token ids |
| 4 | Training stack/model support unvalidated | Trainium Dockerfile copies `ml/`, `sdk/`, `infra/`, `scripts/` and installs Slurm; `train_job_entrypoint_neuron.sh` sources `neuron_train_env.sh`; the docs call FSDP/Slurm/model fit "candidates, not verified requirements" | Validate a small LoRA job on Neuron (`/opt/venv`, `pytorch_fsdp`, `sdpa`, bf16) and add Muse-Glimmer LoRA target-module/model support if the Megatron-side model registry lacks it |
| 5 | Judge allocation | `grpo_common/judge_server.sh` launches Qwen3.8-27B-FP8 on a GPU (`GRPO_PLATFORM=rocm|cuda`); no Trainium judge recipe | Fastest path: use API judge (`GRPO_JUDGE_MODULE=grpo_judge_api`, `GRPO_JUDGE_BASE_URL`, `GRPO_JUDGE_MODEL`, `GRPO_JUDGE_API_KEY`). Alternative: serve a smaller judge on separate Neuron cores |
| 6 | Trainium core allocation / isolation | `neuron_train_env.sh` maps `/dev/neuronN` to 4 logical cores and assigns the last `SLURM_NTASKS_PER_NODE`; docs say serving-vs-training isolation is unproven | Decide split (e.g. some chips serving, some training), set device visibility/core ranges explicitly, verify both processes see intended devices and do not collide |
| 7 | Model/training coverage for Muse-Glimmer | Serving plugin runs Muse-Glimmer; OTel training uses its Megatron-derived stack and LoRA regex/target-module discovery; no Muse-Glimmer training validation exists in OTel | Check/extend training model registry + LoRA target modules for Muse-Glimmer (52 layers, gated attention, 2 KV heads, global/local pattern); validate loss decreases and checkpoint export |
| 8 | Recompile/reload latency | Each new serving shape/TP compiles NEFFs (~15–22 min observed for Muse-Glimmer TP4/TP8); OTel GRPO expects an adapter sync per cycle | Do not use merge+restart per GRPO step; implement Phase 4 hot adapter update (or validate a low-frequency offline merge loop only if cadence allows) |

## 4. Recommended routes

### A. Fastest path to an actual basic GRPO run (not Trainium)

Run OTel's supported GPU stack:

- ROCm: `GRPO_PLATFORM=rocm`, `farbodatdocker/scalarlm:mi355-v1.8` (README reference)
- CUDA: `GRPO_PLATFORM=cuda`, H100 image (README notes GRPO optimizer updates unverified on H100)
- Use the shared `grpo_common` judge, `train_llm_grpo_scalarlm.py`, 70-prompt dataset, 1–2 cycles, verify enabled

This tests the algorithm/reward/dataset path end to end while Trainium porting proceeds.

### B. Trainium2 staged port

1. **Stage B1 — image + control plane + training smoke (1–2 days)**
   - Build `farbodatdocker/scalarlm:trainium2-v1.0` with pinned `NEURON_BASE` (our vLLM Neuron serving image) and `NEURON_TRAIN_BASE` (PyTorch Neuron training image with `/opt/venv` and `/opt/neuron-beta`).
   - Validate `/v1/health`, `/v1/completions` logprobs/token ids, and a tiny LoRA language-model training job on Neuron cores.
   - Use API judge via `GRPO_JUDGE_MODULE=grpo_judge_api` to avoid a GPU judge.
   - Acceptance: finite loss, intended ranks, readable checkpoint, merged model can be served.

2. **Stage B2 — offline adapter loop (2–4 days)**
   - Add/verify Muse-Glimmer training support and LoRA target regex; run a small GRPO training step from recorded rollouts.
   - Validate `ml/adapters/merge_lora_and_push.py` offline merge + relaunch (measures compile/weight-conversion cost).
   - Acceptance: GRPO loss/advantages computed correctly on fixed dataset; adapter export usable; measure end-to-end cycle time (expect compile/restart to dominate).

3. **Stage B3 — live adapter sync / Phase 4 (3–5+ days, gated on AT&T scope)**
   - Precompile fixed-rank `(lora_A, lora_B)` HBM buffers into the Muse-Glimmer model.
   - Add worker endpoint to overwrite LoRA weights in place and expose `/v1/generate`-compatible sync probe for OTel.
   - Wire OTel `sync_adapter` to update adapter without NEFF recompile; verify output changes after update and rollback to base works.
   - Acceptance: adapter swap latency measured, no recompile, 1–2 full GRPO cycles on Trainium with reward/loss trend logged.

## 5. Concrete integration points to change

- **OTel `utils.py`** (`server_command`, health/generate/rollout): add a Trainium server command/launch mode and confirm `GRPO_PLATFORM=neuron` (or equivalent) branches; endpoint contract: `/v1/health` → `{"all":"up"}`, `/v1/completions` → `choices[].token_ids` + `logprobs.token_logprobs` + `prompt_token_ids`, `/v1/generate` + `/v1/generate/get_results` for adapter probe.
- **OTel `infra/cray_infra/one_server/create_vllm.py`**: Neuron branch currently drops LoRA flags; once Muse-Glimmer plugin supports adapter buffers, keep/route adapter config into Neuron startup.
- **OTel `repo/Dockerfile.trainium` + `scripts/neuron_train_env.sh`**: pin image bases, validate Slurm/device mapping, and ensure training base includes `torch-neuron` / `torch_neuronx` expectations of `cray_megatron` (verify `pytorch_fsdp` on Neuron).
- **OTel `docs/DOCKER_IMAGE_TRAINIUM2.md`**: replace "unverified/documentation only" with measured build/launch/training evidence once gates pass; keep "live adapter serving not supported" until B3 lands.
- **Muse-Glimmer plugin**: add optional LoRA adapter modules and update endpoint (Phase 4), plus training-side model registry/LoRA target list if `cray_megatron` needs it.

## 6. Open questions / inputs needed

1. Does the team need a **basic GRPO demo now** (GPU option A) or **Trainium2 online GRPO** (option B)?
2. Which Neuron base images/digests are approved for a ScalarLM Trainium image? (Need `NEURON_BASE`, `NEURON_TRAIN_BASE`.)
3. Judge choice: API judge model/credentials vs serving a Judge model on Trainium cores.
4. Resource split on one `trn2.48xlarge`: how many cores for policy serving vs training vs judge.
5. If online GRPO on Trainium is required: LoRA rank, adapter format, update cadence, and AT&T confirmation of full loop scope (this gates Phase 4).
6. OTel upstream write access / fork approval if the port is to be contributed upstream rather than kept in this repo.

## 7. References checked

- `farbodtavakkoli/OTel@a3b23c7`:
  - `training/llm/scalarlm/train_llm_grpo_scalarlm.py`
  - `training/llm/scalarlm/utils.py`
  - `training/llm/scalarlm/readme_scalarlm.md`
  - `training/llm/scalarlm/docs/DOCKER_IMAGE_TRAINIUM2.md`
  - `training/llm/scalarlm/repo/Dockerfile.trainium`
  - `training/llm/scalarlm/repo/scripts/neuron_train_env.sh`
  - `training/llm/scalarlm/repo/infra/cray_infra/one_server/create_vllm.py`
  - `training/llm/grpo_common/` (`grpo_judge_local.py`, `grpo_judge_api.py`, `tests/`)
- Our rollout findings and benchmarks: `benchmarks/results/2026-12-15-muse-glimmer-trn2.md` (PR #33 branch).
