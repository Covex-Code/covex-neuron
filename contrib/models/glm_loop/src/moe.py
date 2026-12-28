# SPDX-License-Identifier: Apache-2.0
"""GLM-5.4 dense MLP and 256-expert MoE (P2 CPU/reference implementation).

GLM-5.4 uses:
* Dense layers 0..2: SwiGLU MLP with ``intermediate_size=12288``.
* Sparse layers 3..77 (and the MTP layer): 256 routed SwiGLU experts with
  ``moe_intermediate_size=2048``, top-8 routing with a float32 sigmoid router
  (``noaux_tc``): the ``e_score_correction_bias`` is added only to choose the
  top-8 experts, the mixture weights are the raw sigmoid scores gathered at
  those indices, normalized to sum to 1 (``norm_topk_prob``) and scaled by
  ``routed_scaling_factor=2.5``; plus 1 shared SwiGLU expert of width
  ``moe_intermediate_size * n_shared_experts`` added directly to the routed sum.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import GlmLoopTextConfig


def _copy_param(param: torch.Tensor, tensor: torch.Tensor, name: str) -> None:
    if tuple(param.shape) != tuple(tensor.shape):
        raise ValueError(
            f"{name}: shape {tuple(tensor.shape)} does not match parameter "
            f"{tuple(param.shape)}"
        )
    param.data.copy_(tensor.detach().to(param.dtype))


class GlmLoopMLP(nn.Module):
    """SwiGLU MLP used for dense layers, routed experts and the shared expert."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False, dtype=dtype)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False, dtype=dtype)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    def load_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]], prefix: str = ""
    ) -> set[str]:
        params = {
            "gate_proj.weight": self.gate_proj.weight,
            "up_proj.weight": self.up_proj.weight,
            "down_proj.weight": self.down_proj.weight,
        }
        loaded: set[str] = set()
        for name, tensor in weights:
            if prefix:
                if not name.startswith(prefix):
                    continue
                key = name[len(prefix) :]
            else:
                key = name
            if key not in params:
                raise ValueError(f"Unexpected GLM-5.4 MLP weight: {name}")
            _copy_param(params[key], tensor, name)
            loaded.add(name)
        return loaded


class GlmLoopMoE(nn.Module):
    """GLM-5.4 sparse MoE layer: 256 routed experts, top-8, one shared expert."""

    def __init__(
        self,
        config: GlmLoopTextConfig,
        *,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if config.n_group != 1 or config.topk_group != 1 or not config.norm_topk_prob:
            raise ValueError(
                "GLM-5.4 MoE requires single-group normalized sigmoid routing "
                "(n_group=1, topk_group=1, norm_topk_prob=True)"
            )
        self.config = config
        self.n_experts = config.n_routed_experts
        self.topk = config.num_experts_per_tok
        self.routed_scaling_factor = float(config.routed_scaling_factor)
        dtype = dtype or config.torch_dtype
        self.gate = nn.Linear(config.hidden_size, self.n_experts, bias=False, dtype=dtype)
        # Router correction bias stays FP32 in the checkpoint and in the router.
        self.e_score_correction_bias = nn.Parameter(
            torch.zeros(self.n_experts, dtype=torch.float32)
        )
        self.experts = nn.ModuleList(
            [
                GlmLoopMLP(
                    config.hidden_size, config.moe_intermediate_size, dtype=dtype
                )
                for _ in range(self.n_experts)
            ]
        )
        shared_intermediate = config.moe_intermediate_size * config.n_shared_experts
        self.shared_experts = (
            GlmLoopMLP(config.hidden_size, shared_intermediate, dtype=dtype)
            if config.n_shared_experts > 0
            else None
        )

    def route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(topk_indices [tokens, k], weights [tokens, k] fp32)``.

        The float32 sigmoid router uses ``e_score_correction_bias`` only for
        expert selection; weights are the raw sigmoid scores gathered at the
        selected experts, normalized over the top-k and multiplied by
        ``routed_scaling_factor``.
        """
        scores = torch.sigmoid(F.linear(x.float(), self.gate.weight.float()))
        choice = scores + self.e_score_correction_bias.float()
        k = min(self.topk, self.n_experts)
        indices = choice.topk(k, dim=-1, sorted=False).indices
        weights = scores.gather(1, indices)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        weights = weights * self.routed_scaling_factor
        return indices, weights.float()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        topk_idx, topk_w = self.route(x)
        out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
        for expert_id, expert in enumerate(self.experts):
            token_ids, slot_ids = torch.where(topk_idx == expert_id)
            if token_ids.numel() == 0:
                continue
            expert_out = expert(x[token_ids]).float()
            out.index_add_(
                0,
                token_ids,
                expert_out * topk_w[token_ids, slot_ids].unsqueeze(-1),
            )
        if self.shared_experts is not None:
            out = out + self.shared_experts(x).float()
        return out.to(x.dtype)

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
            if key == "gate.weight":
                _copy_param(self.gate.weight, tensor, name)
            elif key == "gate.e_score_correction_bias":
                _copy_param(self.e_score_correction_bias, tensor, name)
            elif key.startswith("shared_experts."):
                if self.shared_experts is None:
                    raise ValueError(
                        f"Got shared expert weight {name} but n_shared_experts=0"
                    )
                self.shared_experts.load_weights(
                    [(name, tensor)], prefix=f"{subprefix}shared_experts."
                )
            elif key.startswith("experts."):
                rest = key[len("experts.") :]
                expert_str, _, leaf = rest.partition(".")
                if not expert_str.isdigit() or not leaf:
                    raise ValueError(f"Unexpected GLM-5.4 expert weight: {name}")
                expert_id = int(expert_str)
                if not 0 <= expert_id < self.n_experts:
                    raise ValueError(
                        f"{name}: expert index {expert_id} outside 0..{self.n_experts - 1}"
                    )
                self.experts[expert_id].load_weights(
                    [(name, tensor)], prefix=f"{subprefix}experts.{expert_id}."
                )
            else:
                raise ValueError(f"Unexpected GLM-5.4 MoE weight: {name}")
            loaded.add(name)
        return loaded


__all__ = ["GlmLoopMLP", "GlmLoopMoE"]
