# SPDX-License-Identifier: Apache-2.0
"""GLM-5.4 text-decoder skeleton for vLLM Neuron (P0).

P0 builds the config/layout/weight plan and proves that a checkpoint's tensors
can be discovered and loaded on CPU. The device model (MLA + DSA indexer,
256-expert MoE, looped decoder execution, MXFP8 kernels, vision encoder) lands
in P1-P4; ``forward`` deliberately raises until then.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PretrainedConfig

from .config import GlmLoopTextConfig, GlmLoopVisionConfig
from .weight_index import (
    WeightSpec,
    expected_weight_specs,
    quantization_name,
)

EMBED_TOKENS_KEY = "model.language_model.embed_tokens.weight"


def _quantization_from_hf(hf_config: Any) -> str | None:
    if isinstance(hf_config, (str, bytes)):
        with open(hf_config) as f:
            raw = json.load(f)
    elif isinstance(hf_config, PretrainedConfig):
        raw = hf_config.to_dict()
        if getattr(hf_config, "glm_loop_quantization", None) is not None:
            raw["quantization_config"] = hf_config.glm_loop_quantization
    else:
        raw = dict(hf_config)
    return quantization_name(raw.get("quantization_config"))


class GlmLoopForConditionalGeneration(nn.Module):
    """P0 text-only GLM-5.4 skeleton: config, weight plan, CPU weight loading."""

    is_text_generation_model = True
    supports_multimodal = False

    def __init__(
        self,
        config: GlmLoopTextConfig,
        *,
        quantization: str | None = "mxfp8",
        vision_config: GlmLoopVisionConfig | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.quantization = quantization
        self.vision_config = vision_config
        self.weight_specs: dict[str, WeightSpec] = expected_weight_specs(
            config, quantization=quantization
        )
        # P0 skeleton keeps loaded tensors in memory to validate CPU weight
        # loading. The P1/P3 Neuron weight loader replaces this with sharded
        # device parameters; do not run a full 754B checkpoint through P0.
        self._weights: dict[str, torch.Tensor] = {}
        self.loaded_weight_names: set[str] = set()
        self.ignored_weight_names: set[str] = set()

    @classmethod
    def from_configs(
        cls,
        hf_config: Any,
        neuron_config: Any = None,
        *,
        encoder_neuron_config: Any = None,
    ) -> "GlmLoopForConditionalGeneration":
        if isinstance(hf_config, (str, bytes, Path)):
            config_dict = json.loads(Path(hf_config).read_text())
            quantization = quantization_name(config_dict.get("quantization_config"))
        else:
            config_dict = hf_config.to_dict() if isinstance(hf_config, PretrainedConfig) else dict(hf_config)
            quantization = _quantization_from_hf(hf_config)
        text_config = GlmLoopTextConfig.from_configs(hf_config, neuron_config)
        vision_config = None
        if isinstance(config_dict, dict) and config_dict.get("vision_config"):
            vision_config = GlmLoopVisionConfig.from_configs(
                config_dict["vision_config"]
            )
        return cls(
            text_config,
            quantization=quantization,
            vision_config=vision_config,
        )

    def load_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> set[str]:
        """Validate names/shapes against the plan and keep CPU tensors.

        Unknown tensors (vision tower, MTP layer 78) are recorded in
        ``ignored_weight_names`` rather than rejected: the P0 plan covers the
        main text decoder only.
        """
        for name, tensor in weights:
            spec = self.weight_specs.get(name)
            if spec is None:
                self.ignored_weight_names.add(name)
                continue
            shape = tuple(int(d) for d in tensor.shape)
            if shape != spec.shape:
                raise ValueError(
                    f"{name}: shape {shape} does not match expected {spec.shape} "
                    f"({spec.dtype})"
                )
            self._weights[name] = tensor
            self.loaded_weight_names.add(name)
        return set(self.loaded_weight_names)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        weight = self._weights.get(EMBED_TOKENS_KEY)
        if weight is None:
            raise NotImplementedError(
                "GLM-5.4 P0 skeleton has no embedding until weights are loaded"
            )
        return F.embedding(input_ids, weight)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ):
        raise NotImplementedError(
            "GLM-5.4 Neuron forward pass is not implemented in the P0 skeleton; "
            "MLA + DSA indexer parity is P1, MoE + looped decoder is P2"
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("vllm-neuron runs the LM head inside forward()")
