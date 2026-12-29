# SPDX-License-Identifier: Apache-2.0
"""Small synthetic GLM-5.4 configs shared by the P0 CPU tests."""

from __future__ import annotations

import copy
import json

TINY_TEXT_CONFIG = {
    "model_type": "glm_loop_text",
    "vocab_size": 64,
    "hidden_size": 16,
    "intermediate_size": 8,
    "num_hidden_layers": 6,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "qk_nope_head_dim": 2,
    "qk_rope_head_dim": 6,
    "qk_head_dim": 8,
    "v_head_dim": 4,
    "q_lora_rank": 4,
    "kv_lora_rank": 2,
    "max_position_embeddings": 128,
    "rms_norm_eps": 1e-5,
    "hidden_act": "silu",
    "attention_bias": False,
    "attention_dropout": 0.0,
    "tie_word_embeddings": False,
    "dtype": "bfloat16",
    "loop_prelude_layers": 2,
    "loop_layers": 2,
    "loop_cycles": 2,
    "loop_coda_layers": 2,
    "loop_swa_window": 4,
    "layer_types": ["indexed_attention"] * 6,
    "indexer_types": ["full", "full", "shared", "full", "shared", "shared"],
    "mlp_layer_types": ["dense", "sparse", "sparse", "sparse", "sparse", "sparse"],
    "first_k_dense_replace": 1,
    "index_n_heads": 2,
    "index_head_dim": 8,
    "index_topk": 8,
    "indexer_rope_interleave": True,
    "index_share_for_mtp_iteration": True,
    "n_routed_experts": 4,
    "num_experts_per_tok": 2,
    "n_shared_experts": 1,
    "moe_intermediate_size": 4,
    "n_group": 1,
    "topk_group": 1,
    "routed_scaling_factor": 2.5,
    "norm_topk_prob": True,
    "scoring_func": "sigmoid",
    "topk_method": "noaux_tc",
    "moe_router_dtype": "float32",
    "rope_interleave": True,
    "rope_parameters": {
        "mrope_section": [1, 1, 1],
        "partial_rotary_factor": 1.0,
        "rope_theta": 8000000,
        "rope_type": "default",
    },
    "num_nextn_predict_layers": 1,
}

TINY_VISION_CONFIG = {
    "model_type": "glm_loop_vision",
    "hidden_size": 8,
    "intermediate_size": 16,
    "depth": 2,
    "num_heads": 2,
    "patch_size": 2,
    "image_size": 8,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2,
    "out_hidden_size": 16,
    "projection_intermediate_size": 32,
    "hidden_act": "silu",
    "attention_bias": True,
    "rms_norm_eps": 1e-5,
    "in_channels": 3,
}


def tiny_top_config(*, quantization: str | None = "mxfp8", **overrides) -> dict:
    text = copy.deepcopy(TINY_TEXT_CONFIG)
    text.update(overrides)
    cfg = {
        "architectures": ["GlmLoopForConditionalGeneration"],
        "model_type": "glm_loop",
        "tie_word_embeddings": False,
        "text_config": text,
        "vision_config": copy.deepcopy(TINY_VISION_CONFIG),
    }
    if quantization is not None:
        cfg["quantization_config"] = {
            "quant_method": quantization,
            "activation_scheme": "dynamic",
            "fmt": "e4m3",
            "weight_block_size": [1, 32],
            "scale_fmt": "ue8m0",
        }
    return cfg


def glm54_top_config() -> dict:
    """The released GLM-5.4 config.json shape (78 physical layers)."""
    n = 78
    indexer_types = [
        "full" if i < 3 or (i >= 3 and i % 4 == 2) else "shared" for i in range(n)
    ]
    return {
        "architectures": ["GlmLoopForConditionalGeneration"],
        "model_type": "glm_loop",
        "eos_token_id": [154820, 154827, 154829],
        "image_end_token_id": 154831,
        "image_start_token_id": 154830,
        "image_token_id": 154854,
        "video_end_token_id": 154833,
        "video_start_token_id": 154832,
        "video_token_id": 154855,
        "tie_word_embeddings": False,
        "transformers_version": "5.28.0",
        "text_config": {
            "model_type": "glm_loop_text",
            "vocab_size": 154880,
            "hidden_size": 6144,
            "intermediate_size": 12288,
            "moe_intermediate_size": 2048,
            "num_hidden_layers": n,
            "num_attention_heads": 64,
            "num_key_value_heads": 64,
            "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64,
            "qk_head_dim": 256,
            "v_head_dim": 256,
            "q_lora_rank": 2048,
            "kv_lora_rank": 512,
            "max_position_embeddings": 1048576,
            "rms_norm_eps": 1e-5,
            "hidden_act": "silu",
            "attention_bias": False,
            "attention_dropout": 0.0,
            "tie_word_embeddings": False,
            "dtype": "bfloat16",
            "loop_prelude_layers": 26,
            "loop_layers": 28,
            "loop_cycles": 2,
            "loop_coda_layers": 24,
            "loop_swa_window": 128,
            "layer_types": ["indexed_attention"] * n,
            "indexer_types": indexer_types,
            "mlp_layer_types": ["dense"] * 3 + ["sparse"] * (n - 3),
            "first_k_dense_replace": 3,
            "index_n_heads": 32,
            "index_head_dim": 128,
            "index_topk": 2048,
            "indexer_rope_interleave": True,
            "index_share_for_mtp_iteration": True,
            "n_routed_experts": 256,
            "num_experts_per_tok": 8,
            "n_shared_experts": 1,
            "n_group": 1,
            "topk_group": 1,
            "routed_scaling_factor": 2.5,
            "norm_topk_prob": True,
            "scoring_func": "sigmoid",
            "topk_method": "noaux_tc",
            "moe_router_dtype": "float32",
            "rope_interleave": True,
            "rope_parameters": {
                "mrope_section": [8, 12, 12],
                "partial_rotary_factor": 1.0,
                "rope_theta": 8000000,
                "rope_type": "default",
            },
            "num_nextn_predict_layers": 1,
        },
        "vision_config": {
            "model_type": "glm_loop_vision",
            "hidden_size": 1024,
            "intermediate_size": 4096,
            "depth": 24,
            "num_heads": 16,
            "patch_size": 14,
            "image_size": 448,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "out_hidden_size": 6144,
            "projection_intermediate_size": 10240,
            "hidden_act": "silu",
            "attention_bias": True,
            "rms_norm_eps": 1e-5,
            "in_channels": 3,
        },
        "quantization_config": {
            "quant_method": "mxfp8",
            "activation_scheme": "dynamic",
            "fmt": "e4m3",
            "scale_fmt": "ue8m0",
            "weight_block_size": [1, 32],
            "modules_to_not_convert": ["lm_head"],
        },
    }


def write_json(path, data) -> None:
    path.write_text(json.dumps(data))
