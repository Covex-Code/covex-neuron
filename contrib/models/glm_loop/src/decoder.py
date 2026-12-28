# SPDX-License-Identifier: Apache-2.0
"""GLM-5.4 decoder block (P2 CPU/reference implementation)."""

from __future__ import annotations

from collections.abc import Iterable

import torch
import torch.nn as nn

from .attention import GlmLoopMLA, RMSNorm
from .config import GlmLoopTextConfig
from .moe import GlmLoopMLP, GlmLoopMoE


def _copy_param(param: torch.Tensor, tensor: torch.Tensor, name: str) -> None:
    if tuple(param.shape) != tuple(tensor.shape):
        raise ValueError(
            f"{name}: shape {tuple(tensor.shape)} does not match parameter "
            f"{tuple(param.shape)}"
        )
    param.data.copy_(tensor.detach().to(param.dtype))


class GlmLoopDecoderLayer(nn.Module):
    """Pre-norm decoder layer: MLA + DSA attention, then dense MLP or MoE."""

    def __init__(
        self,
        config: GlmLoopTextConfig,
        layer_index: int,
        *,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if not 0 <= layer_index < config.num_hidden_layers:
            raise IndexError(
                f"layer_index {layer_index} outside 0..{config.num_hidden_layers - 1}"
            )
        self.config = config
        self.layer_index = layer_index
        self.is_moe = config.is_sparse(layer_index)
        dtype = dtype or config.torch_dtype
        self.input_layernorm = RMSNorm(
            config.hidden_size, config.rms_norm_eps, dtype=dtype
        )
        self.self_attn = GlmLoopMLA(config, layer_index, dtype=dtype)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, config.rms_norm_eps, dtype=dtype
        )
        if self.is_moe:
            self.mlp: nn.Module = GlmLoopMoE(config, dtype=dtype)
        else:
            self.mlp = GlmLoopMLP(
                config.hidden_size, config.intermediate_size, dtype=dtype
            )

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        *,
        prev_topk_indices: torch.Tensor | None = None,
        loop_prefix_kv: torch.Tensor | None = None,
        save_kv: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Return ``(hidden_states, topk_indices, saved_kv_bank)``.

        ``saved_kv_bank`` is the current-cycle latent bank when ``save_kv`` is
        true (loop first pass), otherwise ``None``.
        """
        normed = self.input_layernorm(x)
        if save_kv:
            attn_out, topk, saved = self.self_attn(
                normed,
                positions,
                prev_topk_indices=prev_topk_indices,
                return_topk_indices=True,
                loop_prefix_kv=loop_prefix_kv,
                save_kv=True,
            )
        else:
            attn_out, topk = self.self_attn(
                normed,
                positions,
                prev_topk_indices=prev_topk_indices,
                return_topk_indices=True,
                loop_prefix_kv=loop_prefix_kv,
                save_kv=False,
            )
            saved = None
        x = x + attn_out
        mlp_out = self.mlp(self.post_attention_layernorm(x))
        x = x + mlp_out
        return x, topk, saved

    def load_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]], prefix: str = ""
    ) -> set[str]:
        loaded: set[str] = set()
        for name, tensor in weights:
            if prefix:
                if not name.startswith(prefix):
                    continue
                key = name[len(prefix) :]
                subprefix = prefix
            else:
                key = name
                subprefix = ""
            if key == "input_layernorm.weight":
                _copy_param(self.input_layernorm.weight, tensor, name)
            elif key == "post_attention_layernorm.weight":
                _copy_param(self.post_attention_layernorm.weight, tensor, name)
            elif key.startswith("self_attn."):
                self.self_attn.load_weights(
                    [(name, tensor)], prefix=f"{subprefix}self_attn."
                )
            elif key.startswith("mlp."):
                self.mlp.load_weights([(name, tensor)], prefix=f"{subprefix}mlp.")
            else:
                raise ValueError(f"Unexpected GLM-5.4 decoder weight: {name}")
            loaded.add(name)
        return loaded


__all__ = ["GlmLoopDecoderLayer"]
