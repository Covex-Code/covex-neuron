#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Launch Amazon Ergo on vLLM 0.32 (vllm-neuron 0.32.0.1.3.0, trn2.48xlarge) at 512K context
# for Batch 1 & Batch 2 optimization A/B benchmarks (baseline vs individual flags vs combined).
set -euo pipefail

PROFILE="baseline"
MODEL_PATH="${ERGO_MODEL_PATH:-/nvme/ergo}"
TOKENIZER_PATH="${ERGO_TOKENIZER_PATH:-/nvme/ergo-tok}"
SERVED_MODEL_NAME="${ERGO_SERVED_MODEL_NAME:-ergo}"
PORT="${ERGO_PORT:-8000}"
MAX_MODEL_LEN="${ERGO_MAX_MODEL_LEN:-524288}"
MAX_NUM_SEQS="${ERGO_MAX_NUM_SEQS:-32}"
MAX_NUM_BATCHED_TOKENS="${ERGO_MAX_NUM_BATCHED_TOKENS:-2048}"
GPU_MEM_UTIL="${ERGO_GPU_MEM_UTIL:-0.82}"
CACHE_BASE="${ERGO_CACHE_BASE:-/nvme/vllm-cache-batch1}"
SHARD_CACHE="${VLLM_NEURON_ERGO_SHARD_CACHE:-}"
PERM_PATH="${ERGO_EXPERT_PERM_PATH:-}"
INTERLEAVE=0
DECODE_TARGET_MS="${ERGO_DECODE_TARGET_MS:-200}"
DRY_RUN=0
ALLOW_NON_512K=0

usage() {
  cat <<'EOF'
Usage: serve_ergo_512k.sh [OPTIONS]

Batch 1 Profiles (--profile):
  baseline           All Batch 1 & Batch 2 flags explicitly at upstream defaults (control)
  dge_hw2            VLLM_NEURON_ERGO_TKG_DGE=hw2 only
  k1b_post_ffn       VLLM_NEURON_ERGO_FUSED_POST_FFN=1 only
  k1_fused_router    VLLM_NEURON_ERGO_FUSED_ROUTER=1 only
  k4_cte_b128        VLLM_NEURON_ERGO_MOE_PREFILL_BLOCK=auto (128 for T<=4096) only
  k4_cte_b128_force  VLLM_NEURON_ERGO_MOE_PREFILL_BLOCK=128 only
  batch1_all         All 4 Batch 1 optimizations enabled together

Batch 2 Profiles (--profile):
  expert_perm        VLLM_NEURON_ERGO_EXPERT_PERM_PATH=<path> only (requires --perm-path)
  k3_dense4          VLLM_NEURON_ERGO_DENSE4_AUTO_CROSSOVER=1 only
  k3_dense4_t16      VLLM_NEURON_ERGO_DENSE4_MIN_T=16 only
  hier_ar            VLLM_NEURON_ERGO_HIERARCHICAL_AR=1 only
  k1c_shared_expert  VLLM_NEURON_ERGO_FUSED_SHARED_EXPERT=1 only
  batch2_all         All Batch 2 optimizations enabled (adds expert_perm if --perm-path set)
  batch1_and_2       All 8 Batch 1 + Batch 2 optimizations enabled together

Options:
  --profile NAME        Optimization profile (default: baseline)
  --model PATH          Ergo checkpoint path (default: $ERGO_MODEL_PATH or /nvme/ergo)
  --tokenizer PATH      Patched fast tokenizer path (default: $ERGO_TOKENIZER_PATH or /nvme/ergo-tok)
  --port PORT           Server port (default: 8000)
  --max-model-len N     Context length (default: 524288; 512K required for PR evidence)
  --gmu FLOAT           --gpu-memory-utilization (default: 0.82 for vLLM 0.32)
  --cache-base DIR      Base directory for per-profile VLLM_CACHE_ROOT
  --perm-path FILE      Per-layer expert permutation JSON (for expert_perm/batch2_all/batch1_and_2)
  --interleave          Opt-in zero-recompile decode/prefill interleaving + host cache flags
                        (prefill_chunks_per_decode_step=1, decode_target_ms=200,
                         waiting_order=uncached_first, prefix_refresh_s=10,
                         INPUT_BATCH_CACHE=1, TAIL_TOKEN_IDS=1, --async-scheduling).
                        Apply identically to BOTH baseline and candidate arms when used.
  --decode-target-ms N  Target ITL ms when --interleave is enabled (default: 200)
  --dry-run             Print resolved environment and command without executing
  --allow-non-512k      Allow non-524288 max_model_len (not for PR benchmarks)
  -h, --help            Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile) PROFILE="$2"; shift 2 ;;
    --model) MODEL_PATH="$2"; shift 2 ;;
    --tokenizer) TOKENIZER_PATH="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --max-model-len) MAX_MODEL_LEN="$2"; shift 2 ;;
    --gmu) GPU_MEM_UTIL="$2"; shift 2 ;;
    --cache-base) CACHE_BASE="$2"; shift 2 ;;
    --perm-path) PERM_PATH="$2"; shift 2 ;;
    --interleave) INTERLEAVE=1; shift ;;
    --decode-target-ms) DECODE_TARGET_MS="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --allow-non-512k) ALLOW_NON_512K=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ "$MAX_MODEL_LEN" != "524288" && "$ALLOW_NON_512K" != "1" ]]; then
  echo "ERROR: PR benchmarks require 512K context (--max-model-len 524288), got ${MAX_MODEL_LEN}." >&2
  echo "       Pass --allow-non-512k only for non-PR diagnostics." >&2
  exit 2
fi

# Reset all Batch 1 & Batch 2 opt-in flags to their upstream defaults first so no
# stale shell exports leak across profiles.
export VLLM_NEURON_ERGO_TKG_DGE="auto"
export VLLM_NEURON_ERGO_TKG_NBUF="6"
export VLLM_NEURON_ERGO_FUSED_POST_FFN="0"
export VLLM_NEURON_ERGO_FUSED_ROUTER="0"
export VLLM_NEURON_ERGO_MOE_PREFILL_BLOCK="256"
unset VLLM_NEURON_ERGO_EXPERT_PERM_PATH
export VLLM_NEURON_ERGO_DENSE4_MIN_T="0"
export VLLM_NEURON_ERGO_DENSE4_AUTO_CROSSOVER="0"
export VLLM_NEURON_ERGO_HIERARCHICAL_AR="0"
export VLLM_NEURON_ERGO_FUSED_SHARED_EXPERT="0"

case "$PROFILE" in
  baseline)
    ;;
  dge_hw2)
    export VLLM_NEURON_ERGO_TKG_DGE="hw2"
    ;;
  k1b_post_ffn)
    export VLLM_NEURON_ERGO_FUSED_POST_FFN="1"
    ;;
  k1_fused_router)
    export VLLM_NEURON_ERGO_FUSED_ROUTER="1"
    ;;
  k4_cte_b128)
    export VLLM_NEURON_ERGO_MOE_PREFILL_BLOCK="auto"
    ;;
  k4_cte_b128_force)
    export VLLM_NEURON_ERGO_MOE_PREFILL_BLOCK="128"
    ;;
  batch1_all)
    export VLLM_NEURON_ERGO_TKG_DGE="hw2"
    export VLLM_NEURON_ERGO_FUSED_POST_FFN="1"
    export VLLM_NEURON_ERGO_FUSED_ROUTER="1"
    export VLLM_NEURON_ERGO_MOE_PREFILL_BLOCK="auto"
    ;;
  expert_perm)
    if [[ -z "$PERM_PATH" ]]; then
      echo "ERROR: --profile expert_perm requires --perm-path <file> (or ERGO_EXPERT_PERM_PATH)." >&2
      exit 2
    fi
    export VLLM_NEURON_ERGO_EXPERT_PERM_PATH="$PERM_PATH"
    ;;
  k3_dense4)
    export VLLM_NEURON_ERGO_DENSE4_AUTO_CROSSOVER="1"
    ;;
  k3_dense4_t16)
    export VLLM_NEURON_ERGO_DENSE4_MIN_T="16"
    ;;
  hier_ar)
    export VLLM_NEURON_ERGO_HIERARCHICAL_AR="1"
    ;;
  k1c_shared_expert)
    export VLLM_NEURON_ERGO_FUSED_SHARED_EXPERT="1"
    ;;
  batch2_all)
    if [[ -n "$PERM_PATH" ]]; then
      export VLLM_NEURON_ERGO_EXPERT_PERM_PATH="$PERM_PATH"
    fi
    export VLLM_NEURON_ERGO_DENSE4_AUTO_CROSSOVER="1"
    export VLLM_NEURON_ERGO_HIERARCHICAL_AR="1"
    export VLLM_NEURON_ERGO_FUSED_SHARED_EXPERT="1"
    ;;
  batch1_and_2)
    export VLLM_NEURON_ERGO_TKG_DGE="hw2"
    export VLLM_NEURON_ERGO_FUSED_POST_FFN="1"
    export VLLM_NEURON_ERGO_FUSED_ROUTER="1"
    export VLLM_NEURON_ERGO_MOE_PREFILL_BLOCK="auto"
    if [[ -n "$PERM_PATH" ]]; then
      export VLLM_NEURON_ERGO_EXPERT_PERM_PATH="$PERM_PATH"
    fi
    export VLLM_NEURON_ERGO_DENSE4_AUTO_CROSSOVER="1"
    export VLLM_NEURON_ERGO_HIERARCHICAL_AR="1"
    export VLLM_NEURON_ERGO_FUSED_SHARED_EXPERT="1"
    ;;
  *)
    echo "ERROR: unknown profile '${PROFILE}'" >&2
    usage >&2
    exit 2
    ;;
esac

# Mandatory Neuron SDK 2.34 / vLLM 0.32 environment for Ergo on trn2.48xlarge.
export NEURON_SKIP_EFA_AFFINITY=1
export NEURON_LOGICAL_NC_CONFIG=2
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS="${VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS:-7200}"
export NEURON_LIBTORCH_COMPILATION_TIMEOUT="${NEURON_LIBTORCH_COMPILATION_TIMEOUT:-14400}"
export VLLM_SERVER_DEV_MODE=1
export VLLM_CACHE_ROOT="${CACHE_BASE}/${PROFILE}"

if [[ -n "$SHARD_CACHE" ]]; then
  export VLLM_NEURON_ERGO_SHARD_CACHE="$SHARD_CACHE"
fi

EXTRA_VLLM_ARGS=()
if [[ "$INTERLEAVE" == "1" ]]; then
  export VLLM_NEURON_INPUT_BATCH_CACHE=1
  export VLLM_NEURON_TAIL_TOKEN_IDS=1
  EXTRA_VLLM_ARGS+=(--async-scheduling)
  ADDITIONAL_CONFIG="{
    \"neuron_config\": {
      \"on_device_sampling_config\": {},
      \"num_batched_tokens_buckets\": [2048],
      \"kv_segment_size_buckets\": [2048],
      \"num_seqs_buckets\": [1, 2, 4, 8, 16, 32],
      \"decode_context_length_buckets\": [65536, 262144],
      \"kv_cache_overcommit\": true,
      \"prefill_chunks_per_decode_step\": 1,
      \"decode_target_ms\": ${DECODE_TARGET_MS},
      \"waiting_order\": \"uncached_first\",
      \"prefix_refresh_s\": 10
    }
  }"
else
  ADDITIONAL_CONFIG='{
    "neuron_config": {
      "on_device_sampling_config": {},
      "num_batched_tokens_buckets": [2048],
      "kv_segment_size_buckets": [2048],
      "num_seqs_buckets": [1, 2, 4, 8, 16, 32],
      "decode_context_length_buckets": [65536, 262144],
      "kv_cache_overcommit": true
    }
  }'
fi
ADDITIONAL_CONFIG_COMPACT="$(printf '%s' "$ADDITIONAL_CONFIG" | tr -d '\n' | sed -E 's/[[:space:]]+/ /g')"

CMD=(
  vllm serve "$MODEL_PATH"
  --tokenizer "$TOKENIZER_PATH"
  --served-model-name "$SERVED_MODEL_NAME"
  --tensor-parallel-size 64
  --decode-context-parallel-size 8
  --max-model-len "$MAX_MODEL_LEN"
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
  --max-num-seqs "$MAX_NUM_SEQS"
  --enable-chunked-prefill
  --enable-prefix-caching
  --kv-cache-dtype auto
  --gpu-memory-utilization "$GPU_MEM_UTIL"
  --additional-config "$ADDITIONAL_CONFIG_COMPACT"
  --port "$PORT"
)
if [[ ${#EXTRA_VLLM_ARGS[@]} -gt 0 ]]; then
  CMD+=("${EXTRA_VLLM_ARGS[@]}")
fi

echo "=== Ergo Batch 1/2 Server Config ==="
echo "PROFILE=${PROFILE}"
echo "INTERLEAVE=${INTERLEAVE} (decode_target_ms=${DECODE_TARGET_MS})"
echo "MAX_MODEL_LEN=${MAX_MODEL_LEN}"
echo "VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT}"
echo "NEURON_LOGICAL_NC_CONFIG=${NEURON_LOGICAL_NC_CONFIG}"
echo "VLLM_NEURON_ERGO_TKG_DGE=${VLLM_NEURON_ERGO_TKG_DGE}"
echo "VLLM_NEURON_ERGO_TKG_NBUF=${VLLM_NEURON_ERGO_TKG_NBUF}"
echo "VLLM_NEURON_ERGO_FUSED_POST_FFN=${VLLM_NEURON_ERGO_FUSED_POST_FFN}"
echo "VLLM_NEURON_ERGO_FUSED_ROUTER=${VLLM_NEURON_ERGO_FUSED_ROUTER}"
echo "VLLM_NEURON_ERGO_MOE_PREFILL_BLOCK=${VLLM_NEURON_ERGO_MOE_PREFILL_BLOCK}"
echo "VLLM_NEURON_ERGO_EXPERT_PERM_PATH=${VLLM_NEURON_ERGO_EXPERT_PERM_PATH:-<unset>}"
echo "VLLM_NEURON_ERGO_DENSE4_MIN_T=${VLLM_NEURON_ERGO_DENSE4_MIN_T}"
echo "VLLM_NEURON_ERGO_DENSE4_AUTO_CROSSOVER=${VLLM_NEURON_ERGO_DENSE4_AUTO_CROSSOVER}"
echo "VLLM_NEURON_ERGO_HIERARCHICAL_AR=${VLLM_NEURON_ERGO_HIERARCHICAL_AR}"
echo "VLLM_NEURON_ERGO_FUSED_SHARED_EXPERT=${VLLM_NEURON_ERGO_FUSED_SHARED_EXPERT}"
echo "COMMAND:"
printf '  '
printf '%q ' "${CMD[@]}"
echo

if [[ "$DRY_RUN" == "1" ]]; then
  exit 0
fi

mkdir -p "$VLLM_CACHE_ROOT"
exec "${CMD[@]}"
