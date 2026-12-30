# SPDX-License-Identifier: Apache-2.0
"""GLM-5.4 MLA attention and DSA indexer (P1, CPU/reference implementation).

Implements one physical decoder layer's attention block for GLM-5.4:

* **MLA:** ``q_a_proj`` → RMSNorm → ``q_b_proj`` produces 64 heads of
  ``qk_nope(192) + qk_rope(64)``; ``kv_a_proj_with_mqa`` produces the
  ``kv_lora_rank(512)`` latent plus shared ``k_rope(64)``; ``kv_b_proj`` turns
  the normed latent into per-head ``k_nope(192)`` and ``v(256)``. The sparse
  softmax runs over the selected causal keys and ``o_proj`` maps
  ``64 * 256 → 6144``. ``absorbed=True`` computes the mathematically equivalent
  absorbed-latent form (``w_kc`` folded into the query, ``w_vc`` after the
  softmax), which the Neuron kernels in P3 will use.
* **DSA indexer (full layers):** ``wq_b(q_resid)`` gives 32 index heads of
  128; ``wk(x)`` gives a shared 128-d key normalized by LayerNorm(eps=1e-6);
  the leading 64 channels of both are MRoPE-rotated, then both get the
  normalized Hadamard transform; per-token head weights come from
  ``weights_proj(x) * 32**-0.5``; scores are
  ``sum_h w_h * relu(q_h·k * 128**-0.5)``, causal-masked, and top-
  ``min(index_topk, tokens)`` indices are selected.
* **Shared indexer layers:** layers with ``indexer_types == "shared"`` own no
  indexer and must be given ``prev_topk_indices`` from the last full layer
  (GLM IndexShare); loop-cycle repeat anchors are handled by the caller in P2.

Weight loading accepts the released checkpoint names under
``model.language_model.layers.{i}.self_attn.`` after ``loader.dequantize_state_dict``
(MXFP8 → full precision) or directly from BF16 tensors.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import GlmLoopTextConfig
from .rope import apply_rope, build_rope_cos_sin, hadamard_transform


def _copy_param(param: torch.Tensor, tensor: torch.Tensor, name: str) -> None:
    if tuple(param.shape) != tuple(tensor.shape):
        raise ValueError(
            f"{name}: shape {tuple(tensor.shape)} does not match parameter "
            f"{tuple(param.shape)}"
        )
    param.data.copy_(tensor.detach().to(param.dtype))


class RMSNorm(nn.Module):
    """RMSNorm with weight, computed in FP32 then cast back to the input dtype."""

    def __init__(self, dim: int, eps: float, dtype: torch.dtype | None = None):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        out = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (out * self.weight.float()).to(x.dtype)


def sparse_causal_mask(topk_indices: torch.Tensor, seq_len: int) -> torch.Tensor:
    """Build a ``[seq_len, seq_len]`` bool mask of selected, causal keys.

    Invalid slots (negative or out-of-range indices) are ignored; future keys
    are always masked.
    """
    if topk_indices.ndim != 2 or topk_indices.shape[0] != seq_len:
        raise ValueError(
            f"topk_indices must be [seq_len, k], got {tuple(topk_indices.shape)} "
            f"for seq_len={seq_len}"
        )
    if topk_indices.dtype not in (torch.int32, torch.int64):
        raise ValueError(
            f"topk_indices must have an integer dtype, got {topk_indices.dtype}"
        )
    device = topk_indices.device
    valid = (topk_indices >= 0) & (topk_indices < seq_len)
    # Invalid slots go to a sentinel column so they cannot overwrite a valid key.
    sentinel = torch.full_like(topk_indices, seq_len)
    safe = torch.where(valid, topk_indices, sentinel).long()
    padded = torch.zeros(seq_len, seq_len + 1, dtype=torch.bool, device=device)
    padded.scatter_(1, safe, valid)
    mask = padded[:, :seq_len]
    causal = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device))
    return mask & causal


def loop_window_mask(seq_len: int, window: int, device: torch.device) -> torch.Tensor:
    """Causal local-window mask: key ``s`` is visible to query ``t`` when
    ``t + 1 - window <= s <= t`` (at most ``window`` current-cycle keys,
    including the query's own key)."""
    if window < 1:
        raise ValueError(f"loop_swa_window must be >= 1, got {window}")
    positions = torch.arange(seq_len, device=device)
    causal = positions[None, :] <= positions[:, None]
    in_window = positions[None, :] >= (positions[:, None] + 1 - window)
    return causal & in_window


class GlmLoopIndexer(nn.Module):
    """GLM-5.4 DSA Lightning indexer for one ``full``-indexer layer."""

    def __init__(
        self,
        config: GlmLoopTextConfig,
        *,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.num_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.rope_dim = config.qk_rope_head_dim
        self.topk = config.index_topk
        self.softmax_scale = float(self.head_dim**-0.5)
        if self.rope_dim > self.head_dim:
            raise ValueError(
                f"qk_rope_head_dim ({self.rope_dim}) must be <= index_head_dim "
                f"({self.head_dim})"
            )
        dtype = dtype or config.torch_dtype
        self.wq_b = nn.Linear(
            config.q_lora_rank, self.num_heads * self.head_dim, bias=False, dtype=dtype
        )
        self.wk = nn.Linear(config.hidden_size, self.head_dim, bias=False, dtype=dtype)
        # GLM-5.4 indexer keys use LayerNorm (not RMSNorm) with eps=1e-6.
        self.k_norm = nn.LayerNorm(self.head_dim, eps=1e-6, dtype=dtype)
        self.weights_proj = nn.Linear(
            config.hidden_size, self.num_heads, bias=False, dtype=dtype
        )

    def rotate_projected(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        """MRoPE-rotate the leading channels, then apply normalized Hadamard."""
        rot = x[..., : self.rope_dim]
        plain = x[..., self.rope_dim :]
        rotated = torch.cat((apply_rope(rot, cos, sin), plain), dim=-1)
        return hadamard_transform(
            rotated.float(), scale=self.head_dim**-0.5
        ).to(rotated.dtype)

    def scores(
        self,
        x: torch.Tensor,
        q_resid: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        causal: bool = True,
    ) -> torch.Tensor:
        """Return FP32 ``[tokens, tokens]`` indexer scores (head-weighted, ReLU)."""
        tokens = x.shape[0]
        q = self.wq_b(q_resid).view(tokens, self.num_heads, self.head_dim)
        q = self.rotate_projected(q, cos, sin)

        k = self.wk(x)
        k = F.layer_norm(
            k.float(),
            (self.head_dim,),
            self.k_norm.weight.float(),
            self.k_norm.bias.float(),
            self.k_norm.eps,
        ).to(k.dtype)
        k = self.rotate_projected(k.unsqueeze(1), cos, sin).squeeze(1)

        weights = (
            F.linear(x.float(), self.weights_proj.weight.float())
            * (self.num_heads**-0.5)
        )  # [tokens, heads] fp32

        with torch.autocast(device_type=x.device.type, enabled=False):
            scores = torch.matmul(
                q.float().reshape(tokens * self.num_heads, self.head_dim),
                k.float().transpose(-1, -2),
            )
            scores = scores.unflatten(0, (tokens, self.num_heads))
            scores = scores.mul_(self.softmax_scale).relu_()
            scores = torch.matmul(weights.unsqueeze(-2), scores).squeeze(-2)
        if causal:
            causal_mask = torch.triu(
                torch.ones(tokens, tokens, dtype=torch.bool, device=x.device),
                diagonal=1,
            )
            scores = scores.masked_fill(causal_mask, float("-inf"))
        return scores

    def forward(
        self,
        x: torch.Tensor,
        q_resid: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        causal: bool = True,
    ) -> torch.Tensor:
        """Return ``[tokens, min(index_topk, tokens)]`` selected key indices."""
        scores = self.scores(x, q_resid, cos, sin, causal=causal)
        k = min(self.topk, scores.shape[-1])
        # Deterministic tie-break: equal scores prefer the lower key index.
        # torch.topk tie order is not stable across PyTorch versions (the
        # neuron path lowers to a deterministic topk/cumsum merge).
        return torch.argsort(scores, dim=-1, descending=True, stable=True)[:, :k]

    def load_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]], prefix: str = ""
    ) -> set[str]:
        params = {
            "wq_b.weight": self.wq_b.weight,
            "wk.weight": self.wk.weight,
            "k_norm.weight": self.k_norm.weight,
            "k_norm.bias": self.k_norm.bias,
            "weights_proj.weight": self.weights_proj.weight,
        }
        loaded: set[str] = set()
        for name, tensor in weights:
            key = name[len(prefix) :] if prefix and name.startswith(prefix) else name
            if prefix and not name.startswith(prefix):
                continue
            if key not in params:
                raise ValueError(f"Unexpected GLM-5.4 indexer weight: {name}")
            _copy_param(params[key], tensor, name)
            loaded.add(name)
        return loaded


class GlmLoopMLA(nn.Module):
    """One physical GLM-5.4 decoder layer's MLA + DSA attention block."""

    def __init__(
        self,
        config: GlmLoopTextConfig,
        layer_index: int,
        *,
        dtype: torch.dtype | None = None,
        latent_norm_eps: float | None = None,
    ) -> None:
        super().__init__()
        if not 0 <= layer_index < config.num_hidden_layers:
            raise IndexError(
                f"layer_index {layer_index} outside 0..{config.num_hidden_layers - 1}"
            )
        self.config = config
        self.layer_index = layer_index
        self.num_heads = config.num_attention_heads
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.qk_head_dim = config.qk_head_dim
        self.v_head_dim = config.v_head_dim
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.softmax_scale = float(self.qk_head_dim**-0.5)
        self.rope_theta = config.rope_theta
        self.window = int(config.loop_swa_window)
        rope_parameters = config.rope_parameters or {}
        self.mrope_section = list(rope_parameters.get("mrope_section", []))
        if latent_norm_eps is None:
            # GLM-5.4 loop layers pass config.rms_norm_eps for the MLA latent norms.
            latent_norm_eps = config.rms_norm_eps
        self.latent_norm_eps = float(latent_norm_eps)
        dtype = dtype or config.torch_dtype

        self.q_a_proj = nn.Linear(
            config.hidden_size, self.q_lora_rank, bias=False, dtype=dtype
        )
        self.q_a_layernorm = RMSNorm(self.q_lora_rank, self.latent_norm_eps, dtype=dtype)
        self.q_b_proj = nn.Linear(
            self.q_lora_rank, self.num_heads * self.qk_head_dim, bias=False, dtype=dtype
        )
        self.kv_a_proj_with_mqa = nn.Linear(
            config.hidden_size,
            self.kv_lora_rank + self.qk_rope_head_dim,
            bias=False,
            dtype=dtype,
        )
        self.kv_a_layernorm = RMSNorm(self.kv_lora_rank, self.latent_norm_eps, dtype=dtype)
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
            dtype=dtype,
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.v_head_dim, config.hidden_size, bias=False, dtype=dtype
        )
        self.indexer: GlmLoopIndexer | None = (
            GlmLoopIndexer(config, dtype=dtype) if config.has_indexer(layer_index) else None
        )

    @property
    def is_shared_indexer(self) -> bool:
        return self.indexer is None

    def load_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]], prefix: str = ""
    ) -> set[str]:
        params = {
            "q_a_proj.weight": self.q_a_proj.weight,
            "q_a_layernorm.weight": self.q_a_layernorm.weight,
            "q_b_proj.weight": self.q_b_proj.weight,
            "kv_a_proj_with_mqa.weight": self.kv_a_proj_with_mqa.weight,
            "kv_a_layernorm.weight": self.kv_a_layernorm.weight,
            "kv_b_proj.weight": self.kv_b_proj.weight,
            "o_proj.weight": self.o_proj.weight,
        }
        loaded: set[str] = set()
        for name, tensor in weights:
            if prefix:
                if not name.startswith(prefix):
                    continue
                key = name[len(prefix) :]
            else:
                key = name
            if key.startswith("indexer."):
                if self.indexer is None:
                    raise ValueError(
                        f"Layer {self.layer_index} has a shared indexer but got {name}"
                    )
                subprefix = f"{prefix}indexer." if prefix else "indexer."
                loaded |= self.indexer.load_weights([(name, tensor)], prefix=subprefix)
                continue
            if key not in params:
                raise ValueError(f"Unexpected GLM-5.4 MLA weight: {name}")
            _copy_param(params[key], tensor, name)
            loaded.add(name)
        return loaded

    def cos_sin(
        self, positions: torch.Tensor, device: torch.device | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        positions = positions.to(device=device) if device is not None else positions
        return build_rope_cos_sin(
            positions,
            rope_dim=self.qk_rope_head_dim,
            theta=self.rope_theta,
            mrope_section=self.mrope_section,
        )

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        *,
        prev_topk_indices: torch.Tensor | None = None,
        return_topk_indices: bool = False,
        absorbed: bool = False,
        loop_prefix_kv: torch.Tensor | None = None,
        save_kv: bool = False,
    ):
        """Run one physical layer's sparse MLA block on ``[tokens, hidden]`` states.

        Modes:
        * **First pass / normal layer** (``loop_prefix_kv is None``): the DSA
          selection comes from this layer's indexer (full layer, which always
          computes its own selection and ignores any carried
          ``prev_topk_indices``) or from ``prev_topk_indices`` (shared layer).
          With ``save_kv=True`` the current latent bank
          ``[tokens, kv_lora_rank + qk_rope_head_dim]`` is returned for the
          loop's second cycle.
        * **Loop repeat pass** (``loop_prefix_kv is not None``): DSA selects
          keys from the saved first-cycle bank via ``prev_topk_indices`` and
          adds the last ``loop_swa_window`` causal keys from the current-cycle
          bank (a local sliding window), exactly as GLM-5.4's loop repeat
          attention does. Both banks share one softmax.
        * ``absorbed=True`` folds ``kv_b_proj`` into the query/value path;
          otherwise K/V are materialized per head via ``kv_b_proj``. Both forms
          are mathematically identical and tested for parity.
        """
        if x.ndim != 2 or x.shape[-1] != self.config.hidden_size:
            raise ValueError(
                f"x must be [tokens, {self.config.hidden_size}], got {tuple(x.shape)}"
            )
        tokens = x.shape[0]
        cos, sin = self.cos_sin(positions, device=x.device)

        q_resid = self.q_a_layernorm(self.q_a_proj(x))
        if loop_prefix_kv is not None:
            if prev_topk_indices is None:
                raise ValueError(
                    "A loop repeat pass (loop_prefix_kv) requires prev_topk_indices "
                    "from the first cycle"
                )
            topk = prev_topk_indices
        elif self.indexer is not None:
            # Full-indexer layers always compute their own selection; a carried
            # prev_topk_indices from an earlier layer is for shared layers only.
            topk = self.indexer(x, q_resid, cos, sin)
        elif prev_topk_indices is not None:
            topk = prev_topk_indices
        else:
            raise ValueError(
                f"GLM-5.4 layer {self.layer_index} has a shared indexer and requires "
                "prev_topk_indices"
            )
        if topk.ndim != 2 or topk.shape[0] != tokens:
            raise ValueError(
                f"topk indices must be [tokens, k], got {tuple(topk.shape)}"
            )

        q = self.q_b_proj(q_resid).view(tokens, self.num_heads, self.qk_head_dim)
        q_nope, q_rot = q.split((self.qk_nope_head_dim, self.qk_rope_head_dim), dim=-1)
        q_rot = apply_rope(q_rot, cos, sin)

        kv = self.kv_a_proj_with_mqa(x)
        latent, k_rot = kv.split((self.kv_lora_rank, self.qk_rope_head_dim), dim=-1)
        latent = self.kv_a_layernorm(latent)
        k_rot = apply_rope(k_rot.unsqueeze(1), cos, sin).squeeze(1)
        bank = torch.cat((latent, k_rot), dim=-1)
        saved = bank if save_kv else None

        if loop_prefix_kv is not None:
            if loop_prefix_kv.ndim != 2 or tuple(loop_prefix_kv.shape) != tuple(bank.shape):
                raise ValueError(
                    "loop_prefix_kv must match the current bank shape "
                    f"{tuple(bank.shape)}, got {tuple(loop_prefix_kv.shape)}"
                )
            prefix_mask = sparse_causal_mask(topk, tokens)
            window_mask = loop_window_mask(tokens, self.window, x.device)
            mask = torch.cat((prefix_mask, window_mask), dim=-1)
        else:
            mask = sparse_causal_mask(topk, tokens)

        if absorbed:
            w = self.kv_b_proj.weight.view(
                self.num_heads,
                self.qk_nope_head_dim + self.v_head_dim,
                self.kv_lora_rank,
            )
            w_kc = w[:, : self.qk_nope_head_dim, :]
            w_vc = w[:, self.qk_nope_head_dim :, :]
            q_latent = torch.einsum("thn,hnl->thl", q_nope, w_kc.to(q_nope.dtype))
            q_abs = torch.cat((q_latent, q_rot), dim=-1)
            if loop_prefix_kv is not None:
                attn_bank = torch.cat((loop_prefix_kv.to(bank.dtype), bank), dim=0)
            else:
                attn_bank = bank
            scores = (
                torch.einsum("thd,sd->ths", q_abs.float(), attn_bank.float())
                * self.softmax_scale
            )
            scores = scores.masked_fill(~mask[:, None, :], float("-inf"))
            probs = torch.softmax(scores, dim=-1)
            latent_out = torch.einsum(
                "ths,sl->thl", probs, attn_bank[..., : self.kv_lora_rank].float()
            ).to(q_abs.dtype)
            attn = torch.einsum("thl,hvl->thv", latent_out, w_vc.to(latent_out.dtype))
        else:
            def _expand(bank_vec: torch.Tensor):
                latent_part = bank_vec[:, : self.kv_lora_rank]
                rotated_part = bank_vec[:, self.kv_lora_rank :]
                kvb = self.kv_b_proj(latent_part).view(
                    tokens, self.num_heads, self.qk_nope_head_dim + self.v_head_dim
                )
                k_nope, v = kvb.split((self.qk_nope_head_dim, self.v_head_dim), dim=-1)
                keys = torch.cat(
                    (
                        k_nope,
                        rotated_part.unsqueeze(1).expand(
                            tokens, self.num_heads, self.qk_rope_head_dim
                        ),
                    ),
                    dim=-1,
                )
                return keys, v

            if loop_prefix_kv is not None:
                prefix_keys, prefix_v = _expand(loop_prefix_kv.to(bank.dtype))
                cur_keys, cur_v = _expand(bank)
                keys = torch.cat((prefix_keys, cur_keys), dim=0)
                values = torch.cat((prefix_v, cur_v), dim=0)
            else:
                keys, values = _expand(bank)
            q_full = torch.cat((q_nope, q_rot), dim=-1)
            scores = (
                torch.einsum("thd,shd->ths", q_full.float(), keys.float())
                * self.softmax_scale
            )
            scores = scores.masked_fill(~mask[:, None, :], float("-inf"))
            probs = torch.softmax(scores, dim=-1)
            attn = torch.einsum("ths,shv->thv", probs, values.float()).to(x.dtype)

        out = self.o_proj(
            attn.reshape(tokens, self.num_heads * self.v_head_dim).to(x.dtype)
        )
        if return_topk_indices:
            if save_kv:
                return out, topk, saved
            return out, topk
        if save_kv:
            return out, saved
        return out

__all__ = [
    "GlmLoopIndexer",
    "GlmLoopMLA",
    "RMSNorm",
    "loop_window_mask",
    "sparse_causal_mask",
]
