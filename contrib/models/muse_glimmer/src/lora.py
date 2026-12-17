# SPDX-License-Identifier: Apache-2.0
"""Fixed-rank LoRA adapter layout and PEFT loader for Muse-Glimmer (B3).

The model allocates fixed-shape LoRA buffers at startup so serving graphs do
not need a recompile when a new adapter arrives. This module owns the pure
tensor mapping between PEFT adapter tensors and the per-TP-rank storage layout
used by ``model_bf16.py``:

* ``load_peft_adapter(adapter_dir)`` reads ``adapter_config.json`` and
  ``adapter_model.safetensors``.
* ``rank_lora_shapes(...)`` / ``empty_rank_lora_state(...)`` describe the
  fixed buffer shapes for one TP rank.
* ``build_rank_lora_state(...)`` slices/transposes full PEFT tensors into the
  exact orientation and TP sharding of ``MuseGlimmerAttention`` and
  ``MuseGlimmerMLP``.

PEFT linear LoRA stores ``lora_A.weight`` as ``[r, in]`` and
``lora_B.weight`` as ``[out, r]``; the model stores base weights transposed as
``[in, out]`` and computes ``x @ W``. In that storage orientation a delta is
``A.T @ B.T``: ``A.T`` is ``[in, r]``, ``B.T`` is ``[r, out]``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import torch

ATTN_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
PROJECTIONS = ATTN_PROJECTIONS + MLP_PROJECTIONS

_ADAPTER_KEY_RE = re.compile(
    r"(?:^|\.)layers\.(\d+)\.(self_attn|mlp)\."
    r"(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
    r"\.lora_([AB])(?:\.default)?\.weight$"
)

_VALID_TARGETS = {
    ("self_attn", "q_proj"),
    ("self_attn", "k_proj"),
    ("self_attn", "v_proj"),
    ("self_attn", "o_proj"),
    ("self_attn", "gate_proj"),
    ("mlp", "gate_proj"),
    ("mlp", "up_proj"),
    ("mlp", "down_proj"),
}


@dataclass(frozen=True)
class LoRAConfig:
    rank: int = 16
    alpha: float = 32.0

    def __post_init__(self) -> None:
        if self.rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {self.rank}")
        if self.alpha <= 0:
            raise ValueError(f"LoRA alpha must be positive, got {self.alpha}")

    @property
    def scale(self) -> float:
        return float(self.alpha) / float(self.rank)


@dataclass(frozen=True)
class ModelShapes:
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    num_hidden_layers: int

    def __post_init__(self) -> None:
        for name in (
            "hidden_size",
            "intermediate_size",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "num_hidden_layers",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"ModelShapes.{name} must be positive")


@dataclass(frozen=True)
class RankLayout:
    rank: int
    world_size: int
    hidden_size: int
    intermediate_per_rank: int
    q_size: int
    kv_size: int
    q_full_size: int
    kv_full_size: int
    q_start: int
    kv_rank: int
    inter_start: int
    num_q_heads_per_rank: int
    num_kv_heads_per_rank: int
    num_kv_replicas: int


def rank_layout(shapes: ModelShapes, rank: int, world_size: int) -> RankLayout:
    if world_size <= 0:
        raise ValueError(f"world_size must be positive, got {world_size}")
    if not 0 <= rank < world_size:
        raise ValueError(f"rank must be in [0, {world_size}), got {rank}")
    if shapes.num_attention_heads % world_size:
        raise ValueError(
            f"num_attention_heads={shapes.num_attention_heads} is not divisible by "
            f"world_size={world_size}"
        )
    if shapes.intermediate_size % world_size:
        raise ValueError(
            f"intermediate_size={shapes.intermediate_size} is not divisible by "
            f"world_size={world_size}"
        )
    if world_size >= shapes.num_key_value_heads:
        if world_size % shapes.num_key_value_heads:
            raise ValueError(
                f"world_size={world_size} is not divisible by "
                f"num_key_value_heads={shapes.num_key_value_heads}"
            )
        num_kv_heads_per_rank = 1
        num_kv_replicas = world_size // shapes.num_key_value_heads
    else:
        if shapes.num_key_value_heads % world_size:
            raise ValueError(
                f"num_key_value_heads={shapes.num_key_value_heads} is not divisible by "
                f"world_size={world_size}"
            )
        num_kv_heads_per_rank = shapes.num_key_value_heads // world_size
        num_kv_replicas = 1

    num_q_heads_per_rank = shapes.num_attention_heads // world_size
    q_size = num_q_heads_per_rank * shapes.head_dim
    kv_size = num_kv_heads_per_rank * shapes.head_dim
    q_full_size = shapes.num_attention_heads * shapes.head_dim
    kv_full_size = shapes.num_key_value_heads * shapes.head_dim
    kv_rank = rank // num_kv_replicas if num_kv_replicas > 1 else rank
    return RankLayout(
        rank=rank,
        world_size=world_size,
        hidden_size=shapes.hidden_size,
        intermediate_per_rank=shapes.intermediate_size // world_size,
        q_size=q_size,
        kv_size=kv_size,
        q_full_size=q_full_size,
        kv_full_size=kv_full_size,
        q_start=rank * q_size,
        kv_rank=kv_rank,
        inter_start=rank * (shapes.intermediate_size // world_size),
        num_q_heads_per_rank=num_q_heads_per_rank,
        num_kv_heads_per_rank=num_kv_heads_per_rank,
        num_kv_replicas=num_kv_replicas,
    )


def canonical_key(layer: int, group: str, target: str, kind: str) -> str:
    """Canonical adapter tensor key, e.g. ``layers.0.self_attn.q_proj.lora_A.weight``."""
    return f"layers.{int(layer)}.{group}.{target}.lora_{kind}.weight"


def load_peft_adapter(adapter_dir: str | Path) -> tuple[dict[str, torch.Tensor], LoRAConfig]:
    """Load a PEFT adapter directory into canonical full-size A/B tensors."""
    from safetensors.torch import load_file

    root = Path(adapter_dir)
    config_path = root / "adapter_config.json"
    weights_path = root / "adapter_model.safetensors"
    if not config_path.is_file():
        raise FileNotFoundError(f"adapter_config.json not found in {root}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"adapter_model.safetensors not found in {root}")

    raw_cfg = json.loads(config_path.read_text())
    if raw_cfg.get("use_rslora"):
        raise NotImplementedError("rsLoRA (use_rslora=true) is not supported")
    if raw_cfg.get("fan_in_fan_out"):
        raise NotImplementedError("fan_in_fan_out=true is not supported")
    rank = raw_cfg.get("r", raw_cfg.get("rank"))
    alpha = raw_cfg.get("lora_alpha", raw_cfg.get("alpha"))
    if rank is None or alpha is None:
        raise ValueError("adapter_config.json must define r and lora_alpha")
    cfg = LoRAConfig(rank=int(rank), alpha=float(alpha))

    weights = load_file(str(weights_path), device="cpu")
    tensors: dict[str, torch.Tensor] = {}
    for raw_key, tensor in weights.items():
        if "lora_" not in raw_key:
            continue
        match = _ADAPTER_KEY_RE.search(raw_key)
        if match is None:
            raise ValueError(f"unsupported Muse-Glimmer adapter tensor: {raw_key}")
        layer_s, group, target, kind = match.groups()
        if (group, target) not in _VALID_TARGETS:
            raise ValueError(f"unsupported target {group}.{target} in {raw_key}")
        if tensor.ndim != 2:
            raise ValueError(f"adapter tensor {raw_key} must be 2-D, got {tensor.shape}")
        key = canonical_key(int(layer_s), group, target, kind)
        if key in tensors:
            raise ValueError(f"duplicate adapter tensor for {key}")
        tensors[key] = tensor
    if not tensors:
        raise ValueError(f"no LoRA tensors found in {weights_path}")
    return tensors, cfg


def _validate_full_tensor_shape(
    shapes: ModelShapes,
    group: str,
    target: str,
    kind: str,
    shape: tuple[int, ...],
    rank: int,
) -> None:
    h = shapes.hidden_size
    inter = shapes.intermediate_size
    q_full = shapes.num_attention_heads * shapes.head_dim
    kv_full = shapes.num_key_value_heads * shapes.head_dim
    expected_by_target = {
        ("self_attn", "q_proj"): {"A": (rank, h), "B": (q_full, rank)},
        ("self_attn", "k_proj"): {"A": (rank, h), "B": (kv_full, rank)},
        ("self_attn", "v_proj"): {"A": (rank, h), "B": (kv_full, rank)},
        ("self_attn", "o_proj"): {"A": (rank, q_full), "B": (h, rank)},
        ("self_attn", "gate_proj"): {"A": (rank, h), "B": (q_full, rank)},
        ("mlp", "gate_proj"): {"A": (rank, h), "B": (inter, rank)},
        ("mlp", "up_proj"): {"A": (rank, h), "B": (inter, rank)},
        ("mlp", "down_proj"): {"A": (rank, inter), "B": (h, rank)},
    }[(group, target)][kind]
    if tuple(shape) != expected_by_target:
        raise ValueError(
            f"{group}.{target}.lora_{kind} has shape {tuple(shape)}, "
            f"expected {expected_by_target}"
        )


def _require_layer_tensors(
    full_tensors: Mapping[str, torch.Tensor],
    layer: int,
    config: LoRAConfig,
    shapes: ModelShapes,
):
    for group, target in sorted(_VALID_TARGETS):
        for kind in ("A", "B"):
            key = canonical_key(layer, group, target, kind)
            if key not in full_tensors:
                raise ValueError(f"missing adapter tensor: {key}")
            tensor = full_tensors[key]
            if not isinstance(tensor, torch.Tensor) or tensor.ndim != 2:
                raise ValueError(f"{key} must be a 2-D torch tensor")
            _validate_full_tensor_shape(
                shapes, group, target, kind, tensor.shape, config.rank
            )


def rank_lora_shapes(
    shapes: ModelShapes, config: LoRAConfig, rank: int, world_size: int
) -> dict[str, tuple[int, ...]]:
    """Fixed per-rank LoRA buffer shapes keyed by model attribute name."""
    lay = rank_layout(shapes, rank, world_size)
    r = config.rank
    h = shapes.hidden_size
    out: dict[str, tuple[int, ...]] = {}
    for i in range(shapes.num_hidden_layers):
        out[f"layers.{i}.self_attn.lora_qkv_A"] = (h, 3 * r)
        out[f"layers.{i}.self_attn.lora_qkv_B"] = (
            3 * r,
            lay.q_size + 2 * lay.kv_size,
        )
        out[f"layers.{i}.self_attn.lora_gate_A"] = (h, r)
        out[f"layers.{i}.self_attn.lora_gate_B"] = (r, lay.q_size)
        out[f"layers.{i}.self_attn.lora_o_A"] = (lay.q_size, r)
        out[f"layers.{i}.self_attn.lora_o_B"] = (r, h)
        out[f"layers.{i}.mlp.lora_gate_A"] = (h, r)
        out[f"layers.{i}.mlp.lora_gate_B"] = (r, lay.intermediate_per_rank)
        out[f"layers.{i}.mlp.lora_up_A"] = (h, r)
        out[f"layers.{i}.mlp.lora_up_B"] = (r, lay.intermediate_per_rank)
        out[f"layers.{i}.mlp.lora_down_A"] = (lay.intermediate_per_rank, r)
        out[f"layers.{i}.mlp.lora_down_B"] = (r, h)
    return out


def empty_rank_lora_state(
    shapes: ModelShapes,
    config: LoRAConfig,
    rank: int,
    world_size: int,
    *,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    return {
        name: torch.zeros(shape, dtype=dtype, device=device)
        for name, shape in rank_lora_shapes(shapes, config, rank, world_size).items()
    }


def build_rank_lora_state(
    full_tensors: Mapping[str, torch.Tensor],
    shapes: ModelShapes,
    config: LoRAConfig,
    rank: int,
    world_size: int,
    *,
    dtype: torch.dtype | None = None,
) -> dict[str, torch.Tensor]:
    """Convert full PEFT tensors into the fixed per-rank storage layout."""
    lay = rank_layout(shapes, rank, world_size)
    r = config.rank
    result: dict[str, torch.Tensor] = {}
    for layer in range(shapes.num_hidden_layers):
        _require_layer_tensors(full_tensors, layer, config, shapes)

        def get(group: str, target: str, kind: str) -> torch.Tensor:
            return full_tensors[canonical_key(layer, group, target, kind)]

        # Attention: fused QKV delta [H, q_rank + 2*kv_rank].
        a_q = get("self_attn", "q_proj", "A").T  # [H, r]
        b_q = get("self_attn", "q_proj", "B").T  # [r, q_full]
        a_k = get("self_attn", "k_proj", "A").T
        b_k = get("self_attn", "k_proj", "B").T  # [r, kv_full]
        a_v = get("self_attn", "v_proj", "A").T
        b_v = get("self_attn", "v_proj", "B").T
        qkv_a = torch.cat([a_q, a_k, a_v], dim=1)  # [H, 3r]
        qkv_b = torch.zeros(
            (3 * r, lay.q_size + 2 * lay.kv_size),
            dtype=b_q.dtype,
            device=b_q.device,
        )
        q_end = lay.q_start + lay.q_size
        kv_start = lay.kv_rank * lay.kv_size
        kv_end = kv_start + lay.kv_size
        qkv_b[0:r, : lay.q_size] = b_q[:, lay.q_start:q_end]
        qkv_b[r : 2 * r, lay.q_size : lay.q_size + lay.kv_size] = b_k[:, kv_start:kv_end]
        qkv_b[2 * r : 3 * r, lay.q_size + lay.kv_size :] = b_v[:, kv_start:kv_end]

        # Attention output gate projection (output-sharded like Q).
        gate_a = get("self_attn", "gate_proj", "A").T
        gate_b = get("self_attn", "gate_proj", "B").T[:, lay.q_start:q_end]

        # Attention o_proj (input-sharded over this rank's Q heads).
        o_a = get("self_attn", "o_proj", "A").T[lay.q_start:q_end, :]
        o_b = get("self_attn", "o_proj", "B").T

        # MLP gate/up (output-sharded) and down (input-sharded) projections.
        inter_end = lay.inter_start + lay.intermediate_per_rank
        mlp_gate_a = get("mlp", "gate_proj", "A").T
        mlp_gate_b = get("mlp", "gate_proj", "B").T[:, lay.inter_start:inter_end]
        mlp_up_a = get("mlp", "up_proj", "A").T
        mlp_up_b = get("mlp", "up_proj", "B").T[:, lay.inter_start:inter_end]
        mlp_down_a = get("mlp", "down_proj", "A").T[lay.inter_start:inter_end, :]
        mlp_down_b = get("mlp", "down_proj", "B").T

        layer_tensors = {
            f"layers.{layer}.self_attn.lora_qkv_A": qkv_a,
            f"layers.{layer}.self_attn.lora_qkv_B": qkv_b,
            f"layers.{layer}.self_attn.lora_gate_A": gate_a,
            f"layers.{layer}.self_attn.lora_gate_B": gate_b,
            f"layers.{layer}.self_attn.lora_o_A": o_a,
            f"layers.{layer}.self_attn.lora_o_B": o_b,
            f"layers.{layer}.mlp.lora_gate_A": mlp_gate_a,
            f"layers.{layer}.mlp.lora_gate_B": mlp_gate_b,
            f"layers.{layer}.mlp.lora_up_A": mlp_up_a,
            f"layers.{layer}.mlp.lora_up_B": mlp_up_b,
            f"layers.{layer}.mlp.lora_down_A": mlp_down_a,
            f"layers.{layer}.mlp.lora_down_B": mlp_down_b,
        }
        if dtype is not None:
            layer_tensors = {
                k: v.to(dtype) for k, v in layer_tensors.items()
            }
        result.update(layer_tensors)
    return result
