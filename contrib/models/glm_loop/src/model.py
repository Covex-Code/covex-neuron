# SPDX-License-Identifier: Apache-2.0
"""GLM-5.4 text model with looped decoder execution (P2 CPU/reference path).

P2 assembles the full tiny-model forward pass:
* embeddings + per-physical-layer decoder blocks (MLA + DSA attention, dense
  MLP for layers 0..2, 256-expert MoE for layers 3..77);
* prelude layers ``0..25`` executed once;
* loop region physical layers ``26..53`` executed ``loop_cycles=2`` times,
  with a per-cycle loop damp gate
  ``hidden = entry + sigmoid(gate(F.rms_norm(entry))) * (loop_out - entry)``;
  the first cycle saves each physical layer's latent KV bank and DSA top-K
  selection, and the second cycle reads those selected prefix keys plus a local
  ``loop_swa_window`` (128) causal window of its own bank;
* coda layers ``54..77``; final RMSNorm + untied LM head.

The CPU path is a reference/parity implementation (explicit loops, dense
sequence, float32-capable). The MTP layer 78 and ``model.visual.*`` vision
tensors are ignored until P4/P5; the P1 attention blocks already provide the
absorbed-latent form and P3 will bind these shapes to Neuron kernels.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PretrainedConfig

from .attention import RMSNorm
from .config import GlmLoopTextConfig, GlmLoopVisionConfig
from .decoder import GlmLoopDecoderLayer
from .weight_index import WeightSpec, expected_weight_specs, quantization_name

EMBED_TOKENS_KEY = "model.language_model.embed_tokens.weight"
_LAYER_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.(.+)$")
_GATE_CKPT_RE = re.compile(r"^loop_region_gate_1_(\d+)\.(weight|bias)$")
_GATE_NATIVE_RE = re.compile(
    r"^model\.language_model\.loop_damp_gates\.(\d+)\.(weight|bias)$"
)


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


def _copy_param(param: torch.Tensor, tensor: torch.Tensor, name: str) -> None:
    if tuple(param.shape) != tuple(tensor.shape):
        raise ValueError(
            f"{name}: shape {tuple(tensor.shape)} does not match expected "
            f"{tuple(param.shape)}"
        )
    param.data.copy_(tensor.detach().to(param.dtype))


def _loop_gate_rms_norm(x: torch.Tensor) -> torch.Tensor:
    """Weightless RMSNorm used before each loop damp gate.

    Matches the GLM-5.4 reference ``F.rms_norm(x, (x.shape[-1],))`` call.
    PyTorch >= 2.4 provides it; the fallback mirrors its default eps
    (``torch.finfo(x.dtype).eps``) for older CPU test environments.
    """
    if hasattr(F, "rms_norm"):
        return F.rms_norm(x, (x.shape[-1],))
    eps = torch.finfo(x.dtype).eps
    xf = x.float()
    return (
        xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    ).to(x.dtype)


class GlmLoopForConditionalGeneration(nn.Module):
    """GLM-5.4 text model (P2 CPU reference): full looped decoder forward."""

    is_text_generation_model = True
    supports_multimodal = False

    def __init__(
        self,
        config: GlmLoopTextConfig,
        *,
        dtype: torch.dtype | None = None,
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
        self.dtype = dtype or config.torch_dtype
        dtype = self.dtype

        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, dtype=dtype
        )
        self.layers = nn.ModuleList(
            [
                GlmLoopDecoderLayer(config, layer_index, dtype=dtype)
                for layer_index in range(config.num_hidden_layers)
            ]
        )
        self.loop_gates = nn.ModuleList(
            [
                nn.Linear(config.hidden_size, 1, bias=True, dtype=dtype)
                for _ in range(config.loop_cycles)
            ]
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps, dtype=dtype)
        self.lm_head = nn.Linear(
            config.hidden_size, config.vocab_size, bias=False, dtype=dtype
        )
        self.loaded_weight_names: set[str] = set()
        self.ignored_weight_names: set[str] = set()

    @classmethod
    def from_configs(
        cls,
        hf_config: Any,
        neuron_config: Any = None,
        *,
        encoder_neuron_config: Any = None,
        dtype: torch.dtype | None = None,
    ) -> "GlmLoopForConditionalGeneration":
        if isinstance(hf_config, (str, bytes, Path)):
            config_dict = json.loads(Path(hf_config).read_text())
            quantization = quantization_name(config_dict.get("quantization_config"))
        else:
            if isinstance(hf_config, PretrainedConfig):
                config_dict = hf_config.to_dict()
            else:
                config_dict = dict(hf_config)
            quantization = _quantization_from_hf(hf_config)
        text_config = GlmLoopTextConfig.from_configs(hf_config, neuron_config)
        vision_config = None
        if isinstance(config_dict, dict) and config_dict.get("vision_config"):
            vision_config = GlmLoopVisionConfig.from_configs(
                config_dict["vision_config"]
            )
        return cls(
            text_config,
            dtype=dtype,
            quantization=quantization,
            vision_config=vision_config,
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden_states)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor | None = None,
        *,
        return_hidden_states: bool = False,
    ):
        """Run the full text decoder and return logits ``[tokens, vocab]``.

        P2 CPU reference: one unbatched sequence ``[tokens]`` or ``[1, tokens]``.
        ``positions`` is ``[tokens]`` (text) or ``[3, tokens]`` (T/H/W MRoPE),
        defaulting to ``arange(tokens)``.
        """
        squeezed = False
        if input_ids.ndim == 2 and input_ids.shape[0] == 1:
            squeezed = True
            input_ids = input_ids[0]
        elif input_ids.ndim != 1:
            raise ValueError(
                "GLM-5.4 P2 CPU forward supports a single sequence [tokens] or "
                f"[1, tokens], got {tuple(input_ids.shape)}"
            )
        tokens = input_ids.shape[0]
        if positions is None:
            positions = torch.arange(tokens, dtype=torch.long, device=input_ids.device)
        else:
            valid_1d = positions.ndim == 1 and positions.shape[0] == tokens
            valid_mrope = (
                positions.ndim == 2
                and positions.shape[0] == 3
                and positions.shape[1] == tokens
            )
            if not (valid_1d or valid_mrope):
                raise ValueError(
                    "positions must be [tokens] or [3, tokens], got "
                    f"{tuple(positions.shape)} for {tokens} tokens"
                )

        hidden = self.embed_tokens(input_ids)
        topk_carry: torch.Tensor | None = None
        loop_start = self.config.loop_prelude_layers
        loop_end = loop_start + self.config.loop_layers

        # Prelude layers run once.
        for layer_index in range(loop_start):
            hidden, topk_carry, _ = self.layers[layer_index](
                hidden, positions, prev_topk_indices=topk_carry
            )

        # Recurrent loop region: prelude..loop_end-1, executed loop_cycles times.
        prefix: list[tuple[torch.Tensor, torch.Tensor]] = []
        for cycle in range(self.config.loop_cycles):
            cycle_input = hidden
            gate = self.loop_gates[cycle]
            normed = _loop_gate_rms_norm(cycle_input)
            if gate.weight.dtype != normed.dtype:
                normed = normed.to(gate.weight.dtype)
            beta = torch.sigmoid(gate(normed)).to(cycle_input.dtype)
            if cycle == 0:
                prefix = []
                for offset, layer_index in enumerate(range(loop_start, loop_end)):
                    hidden, selected, saved_bank = self.layers[layer_index](
                        hidden,
                        positions,
                        prev_topk_indices=topk_carry,
                        save_kv=True,
                    )
                    prefix.append((selected, saved_bank))
                    topk_carry = selected
            else:
                for offset, layer_index in enumerate(range(loop_start, loop_end)):
                    layer_topk, layer_kv = prefix[offset]
                    hidden, _, _ = self.layers[layer_index](
                        hidden,
                        positions,
                        prev_topk_indices=layer_topk,
                        loop_prefix_kv=layer_kv,
                    )
            hidden = cycle_input + beta * (hidden - cycle_input)

        # Coda layers run once.
        for layer_index in range(loop_end, self.config.num_hidden_layers):
            hidden, topk_carry, _ = self.layers[layer_index](
                hidden, positions, prev_topk_indices=topk_carry
            )

        hidden = self.norm(hidden)
        logits = self.lm_head(hidden)
        if squeezed:
            logits = logits.unsqueeze(0)
            hidden = hidden.unsqueeze(0)
        if return_hidden_states:
            return logits, hidden
        return logits

    def load_weights(
        self,
        weights: Iterable[tuple[str, torch.Tensor]],
        prefix: str = "",
    ) -> set[str]:
        """Load dequantized checkpoint tensors into the module parameters.

        Accepts released names (``model.language_model.*``,
        ``loop_region_gate_1_{cycle}.*``) and the HF-5.28 native gate names
        (``model.language_model.loop_damp_gates.{cycle}.*``). Run
        ``loader.dequantize_state_dict`` on MXFP8 checkpoints first.
        Vision (``model.visual.*``) and MTP layer tensors (index >=
        ``num_hidden_layers``) are recorded in ``ignored_weight_names``.
        """
        loaded: set[str] = set()
        for name, tensor in weights:
            if prefix:
                if not name.startswith(prefix):
                    continue
                key = name[len(prefix) :]
            else:
                key = name
            if key.endswith("_scale_inv"):
                raise ValueError(
                    f"{name}: model.load_weights expects dequantized tensors; "
                    "call loader.dequantize_state_dict first"
                )
            if key.startswith("model.visual.") or key.startswith("visual."):
                self.ignored_weight_names.add(name)
                continue
            gate_match = _GATE_CKPT_RE.match(key) or _GATE_NATIVE_RE.match(key)
            if gate_match:
                cycle = int(gate_match.group(1))
                parameter = gate_match.group(2)
                if not 0 <= cycle < len(self.loop_gates):
                    raise ValueError(
                        f"{name}: loop gate cycle {cycle} outside "
                        f"0..{len(self.loop_gates) - 1}"
                    )
                _copy_param(getattr(self.loop_gates[cycle], parameter), tensor, name)
                loaded.add(name)
                self.loaded_weight_names.add(name)
                continue
            if key == "model.language_model.embed_tokens.weight":
                _copy_param(self.embed_tokens.weight, tensor, name)
                loaded.add(name)
                self.loaded_weight_names.add(name)
                continue
            if key == "model.language_model.norm.weight":
                _copy_param(self.norm.weight, tensor, name)
                loaded.add(name)
                self.loaded_weight_names.add(name)
                continue
            if key == "lm_head.weight":
                _copy_param(self.lm_head.weight, tensor, name)
                loaded.add(name)
                self.loaded_weight_names.add(name)
                continue
            layer_match = _LAYER_RE.match(key)
            if layer_match:
                layer_index = int(layer_match.group(1))
                if layer_index >= self.config.num_hidden_layers:
                    self.ignored_weight_names.add(name)
                    continue
                subprefix = (
                    f"{prefix}model.language_model.layers.{layer_index}."
                    if prefix
                    else f"model.language_model.layers.{layer_index}."
                )
                self.layers[layer_index].load_weights([(name, tensor)], prefix=subprefix)
                loaded.add(name)
                self.loaded_weight_names.add(name)
                continue
            raise ValueError(f"Unexpected GLM-5.4 model weight: {name}")
        return loaded


__all__ = ["GlmLoopForConditionalGeneration"]
