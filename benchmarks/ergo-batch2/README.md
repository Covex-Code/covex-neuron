# Ergo Batch 2 (P90 `tok/s/user`) — 512K Benchmark & GSM8K Parity Runbook

Batch 2 adds four opt-in decode/verify optimizations on top of Batch 1 (`port/ergo-batch2-p90`,
based on upstream `Covex-Code/covex-neuron` `34d75ce`, vLLM `0.32.0` / `vllm-neuron 0.32.0.1.3.0`).

## 1. Batch 2 Opt-In Flags & Profiles

All four Batch 2 flags default to upstream behavior (`baseline`). Use `benchmarks/ergo-batch1/serve_ergo_512k.sh`
(which cleanly resets all 8 Batch 1 + Batch 2 flags and isolates `VLLM_CACHE_ROOT` per profile):

| Profile | `EXPERT_PERM_PATH` | `DENSE4_AUTO_CROSSOVER` / `MIN_T` | `HIERARCHICAL_AR` | `FUSED_SHARED_EXPERT` |
|---|---|---|---|---|
| `baseline` | unset | `0` / `0` | `0` | `0` |
| `expert_perm` | `--perm-path <json>` | `0` / `0` | `0` | `0` |
| `k3_dense4` | unset | **`1`** / `0` (`T>=16` @ TP64) | `0` | `0` |
| `k3_dense4_t16` | unset | `0` / **`16`** | `0` | `0` |
| `hier_ar` | unset | `0` / `0` | **`1`** | `0` |
| `k1c_shared_expert` | unset | `0` / `0` | `0` | **`1`** |
| `batch2_all` | optional `--perm-path` | **`1`** / `0` | **`1`** | **`1`** |
| `batch1_and_2` | optional `--perm-path` | **`1`** / `0` (+ all 4 Batch 1 flags) | **`1`** | **`1`** |

## 2. Launching 512K Server (With Optional `--interleave` for C16)

Pass `--interleave` on **both** `baseline` and candidate arms when measuring C16 so chunked
prefills do not starve active decodes (zero recompile overhead; reuses the exact same `VLLM_CACHE_ROOT`):

```bash
export ERGO_MODEL_PATH=/mnt/nvme-model/Ergo
export ERGO_TOKENIZER_PATH=/mnt/nvme-model/ergo-tok
export VLLM_NEURON_ERGO_SHARD_CACHE=/mnt/nvme/ergo_shards

# Baseline (with interleaving for fair C16 A/B; omit --interleave for raw stock scheduler):
bash benchmarks/ergo-batch1/serve_ergo_512k.sh --profile baseline --interleave

# Individual Batch 2 candidates or combined:
bash benchmarks/ergo-batch1/serve_ergo_512k.sh --profile k3_dense4 --interleave
bash benchmarks/ergo-batch1/serve_ergo_512k.sh --profile hier_ar --interleave
bash benchmarks/ergo-batch1/serve_ergo_512k.sh --profile k1c_shared_expert --interleave
bash benchmarks/ergo-batch1/serve_ergo_512k.sh --profile batch2_all --interleave
bash benchmarks/ergo-batch1/serve_ergo_512k.sh --profile batch1_and_2 --interleave
```

## 3. AgentX C1, C4, C16 (512K) & GSM8K Accuracy Parity

```bash
# AgentX C1, C4 (regression check), and C16 at verified 512K context:
bash benchmarks/ergo-batch1/run_agentx_c1_c16.sh \
  --profile batch2_all --include-c4 \
  --url http://127.0.0.1:8000 --tokenizer /mnt/nvme-model/ergo-tok

# GSM8K reasoning-off accuracy parity:
bash benchmarks/ergo-batch1/run_gsm8k_parity.sh \
  --profile batch2_all --url http://127.0.0.1:8000

# Compare baseline vs candidate GSM8K:
COMMIT=$(git rev-parse --short HEAD)
python3 benchmarks/ergo-batch1/eval_gsm8k_openai.py --compare \
  "artifacts/ergo-batch1/gsm8k/${COMMIT}/baseline/summary.json" \
  "artifacts/ergo-batch1/gsm8k/${COMMIT}/batch2_all/summary.json"
```

Raw `profile_export.jsonl` files are preserved at:
`artifacts/ergo-batch1/agentx/<commit_short>/<profile>/c{1,4,16}/profile_export.jsonl`
