# SPDX-License-Identifier: Apache-2.0
"""vLLM ModelRegistry entry for GLM-5.4 (``GlmLoopForConditionalGeneration``)."""

from __future__ import annotations

import json
import math
from typing import Any

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from .config import GlmLoopConfig, GlmLoopTextConfig
from .weight_index import quantization_name


def _raw_config_dict(hf_config: Any) -> dict[str, Any]:
    if isinstance(hf_config, (str, bytes)):
        with open(hf_config) as f:
            return json.load(f)
    if isinstance(hf_config, PretrainedConfig):
        raw = hf_config.to_dict()
        if getattr(hf_config, "glm_loop_quantization", None) is not None:
            raw["quantization_config"] = hf_config.glm_loop_quantization
        return raw
    return dict(hf_config)


def _parse_text_config(
    hf_config: Any, neuron_config: Any = None
) -> tuple[GlmLoopTextConfig, dict[str, Any]]:
    raw = _raw_config_dict(hf_config)
    text_config = GlmLoopTextConfig.from_configs(hf_config, neuron_config)
    return text_config, raw


def _validate_common(raw: dict[str, Any], text: GlmLoopTextConfig) -> None:
    quantization = quantization_name(raw.get("quantization_config"))
    if quantization not in (None, "mxfp8"):
        raise ValueError(
            f"GLM-5.4 on Neuron supports MXFP8 or BF16 checkpoints, got "
            f"quantization_config={raw.get('quantization_config')!r}"
        )
    if text.torch_dtype not in (torch.bfloat16, "bfloat16"):
        raise ValueError(
            "GLM-5.4 on Neuron supports bfloat16 activations only, got "
            f"dtype={text.torch_dtype!r}"
        )


def supported_tensor_parallel_sizes(hf_config: Any) -> list[int]:
    """Tensor parallel sizes that evenly shard attention, MoE and vocabulary."""
    text_config, _ = _parse_text_config(hf_config)
    return supported_tensor_parallel_sizes_from_text(text_config)


def validate_text_parallel(text: GlmLoopTextConfig, tp: int) -> None:
    """Refuse a TP size that does not divide GLM-5.4's sharded dimensions."""
    if tp < 1 or tp not in supported_tensor_parallel_sizes_from_text(text):
        raise ValueError(
            f"--tensor-parallel-size {tp} must divide the GLM-5.4 query/KV heads "
            f"({text.num_attention_heads}), routed experts "
            f"({text.n_routed_experts}), MLP sizes "
            f"({text.intermediate_size}/{text.moe_intermediate_size}) and vocab "
            f"({text.vocab_size}). Supported TP sizes: "
            f"{supported_tensor_parallel_sizes_from_text(text)[:16]}"
        )


def supported_tensor_parallel_sizes_from_text(text: GlmLoopTextConfig) -> list[int]:
    dims = (
        text.num_attention_heads,
        text.num_key_value_heads,
        text.n_routed_experts,
        text.moe_intermediate_size,
        text.intermediate_size,
        text.vocab_size,
    )
    common = math.gcd(*dims)
    return [tp for tp in range(1, common + 1) if common % tp == 0]


def validate(hf_config: Any, tp: int | None = None) -> GlmLoopTextConfig:
    """Parse and validate a GLM-5.4 config; optionally check a TP size."""
    text, raw = _parse_text_config(hf_config)
    _validate_common(raw, text)
    if tp is not None:
        validate_text_parallel(text, tp)
    return text


def _current_vllm_config():
    try:
        from vllm.config import get_current_vllm_config

        return get_current_vllm_config()
    except Exception:
        return None


def _is_neuron_runtime(neuron_config: Any) -> bool:
    if neuron_config is not None:
        return True
    return _current_vllm_config() is not None


def validate_neuron_engine(hf_config: Any, neuron_config: Any = None) -> None:
    """Validate the vLLM Neuron engine settings for the P3 short-context path."""
    text = GlmLoopTextConfig.from_configs(hf_config, neuron_config)
    vllm_config = _current_vllm_config()
    if vllm_config is None:
        return
    parallel = getattr(vllm_config, "parallel_config", None)
    if parallel is not None:
        if getattr(parallel, "data_parallel_size", 1) > 1:
            raise ValueError(
                "GLM-5.4 Neuron does not support data parallelism. Set "
                "--data-parallel-size 1."
            )
        if getattr(parallel, "pipeline_parallel_size", 1) > 1:
            raise ValueError(
                "GLM-5.4 Neuron does not support pipeline parallelism. Set "
                "--pipeline-parallel-size 1."
            )
        if getattr(parallel, "decode_context_parallel_size", 1) > 1:
            raise ValueError(
                "GLM-5.4 Neuron does not support decode context parallelism. "
                "Set --decode-context-parallel-size 1."
            )
        tp_size = getattr(parallel, "tensor_parallel_size", 1) or 1
        if tp_size > 1:
            validate_text_parallel(text, tp_size)
        if not getattr(parallel, "enable_expert_parallel", False) and tp_size > 1:
            raise ValueError(
                "GLM-5.4 Neuron requires --enable-expert-parallel so each TP "
                "rank owns a disjoint subset of the 256 routed experts."
            )
    if getattr(vllm_config, "speculative_config", None) is not None:
        raise ValueError(
            "GLM-5.4 Neuron does not support speculative decoding. Remove the "
            "speculative config."
        )
    model_config = getattr(vllm_config, "model_config", None)
    if model_config is not None:
        cache = getattr(vllm_config, "cache_config", None)
        if cache is not None and getattr(cache, "enable_prefix_caching", False):
            raise ValueError(
                "GLM-5.4 Neuron does not support prefix caching. The attention "
                "finds the request of each token from its KV-cache block. Set "
                "--no-enable-prefix-caching."
            )
        max_len = getattr(model_config, "max_model_len", 0) or 0
        if max_len > text.index_topk:
            raise ValueError(
                f"max_model_len {max_len} is larger than {text.index_topk}. "
                "The P3 GLM-5.4 Neuron path does not run the DSA indexer yet, "
                f"so it is exact only up to index_topk = {text.index_topk} "
                "tokens. Set --max-model-len "
                f"{text.index_topk} or less."
            )


class GlmLoopForConditionalGeneration(nn.Module):
    """Factory registered for the Hugging Face ``GlmLoopForConditionalGeneration``.

    vLLM's front end inspects this class (``__init__`` with ``vllm_config``,
    ``embed_input_ids``, ``forward``, ``compute_logits``). The Neuron runner
    calls :meth:`from_configs`, which validates the config and returns the model
    implementation from ``model.py``.
    """

    is_text_generation_model = True
    supports_multimodal = False

    def __init__(
        self,
        hf_config: PretrainedConfig | None = None,
        neuron_config: Any = None,
        *,
        vllm_config: Any = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if hf_config is None and vllm_config is not None:
            hf_config = vllm_config.model_config.hf_config
        if neuron_config is None and vllm_config is not None:
            neuron_config = getattr(vllm_config, "neuron_config", None)
        self._model = (
            self.from_configs(hf_config, neuron_config)
            if hf_config is not None
            else None
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self._model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ):
        return self._model(input_ids, positions, *args, **kwargs)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self._model.compute_logits(hidden_states)

    @classmethod
    def from_configs(
        cls,
        hf_config: Any,
        neuron_config: Any = None,
        *,
        text_neuron_config: Any = None,
        encoder_neuron_config: Any = None,
    ) -> nn.Module:
        if neuron_config is None:
            neuron_config = text_neuron_config
        text_config, raw = _parse_text_config(hf_config, neuron_config)
        _validate_common(raw, text_config)

        tp = None
        try:
            from vllm.distributed.parallel_state import get_tp_group

            tp = get_tp_group().world_size
        except Exception:
            tp = None
        if tp is not None:
            validate_text_parallel(text_config, tp)

        if _is_neuron_runtime(neuron_config):
            validate_neuron_engine(hf_config, neuron_config)
            from .neuron_model import GlmLoopForCausalLM as NeuronModel

            return NeuronModel.from_configs(hf_config, neuron_config)

        from .model import GlmLoopForConditionalGeneration as Model

        return Model.from_configs(
            hf_config,
            neuron_config,
            encoder_neuron_config=encoder_neuron_config,
        )


__all__ = [
    "GlmLoopConfig",
    "GlmLoopForConditionalGeneration",
    "GlmLoopTextConfig",
    "supported_tensor_parallel_sizes",
    "validate",
    "validate_neuron_engine",
    "validate_text_parallel",
]
