#!/bin/bash
set -euo pipefail
TP="${1:-4}"
V=/opt/aws_neuronx_venv_pytorch_inference_vllm_0_29_0_1_2_0
MODEL=/opt/models/Muse-Glimmer-30B
export PATH="$V/bin:$PATH"
export VIRTUAL_ENV="$V"
export NEURON_LOGICAL_NC_CONFIG=2
export NEURON_SKIP_EFA_AFFINITY=1
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=7200
export NEURON_LIBTORCH_COMPILATION_TIMEOUT=14400
exec "$V/bin/vllm" serve "$MODEL" \
  --served-model-name Muse-Glimmer-30B \
  --tensor-parallel-size "$TP" \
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
