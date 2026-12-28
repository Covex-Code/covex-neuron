# SPDX-License-Identifier: Apache-2.0
"""GLM-5.4 config, loop layout and HF config registration for vLLM Neuron.

Reference checkpoint: ``zai-org/GLM-5.4`` (``GlmLoopForConditionalGeneration``,
``model_type: glm_loop``). This module is text-only; the vision fields of the
checkpoint's ``vision_config`` are carried as a plain dataclass and are not used
until P4.

The released config.json uses ``transformers_version 5.28.0`` (``model_type:
glm_loop``), which the transformers in the Neuron image does not know. The
classes below register ``glm_loop`` / ``glm_loop_text`` / ``glm_loop_vision``
with ``AutoConfig`` and park the MXFP8 ``quantization_config`` out of vLLM's
sight (as ``GlmLoopHFConfig.glm_loop_quantization``); the weight loader handles
the MXFP8 scales (see ``weight_index.py``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import torch
from transformers import PretrainedConfig

try:  # Type-only in environments without vllm-neuron (CPU unit tests).
    from vllm_neuron.model.neuron_config import NeuronConfig
except Exception:  # pragma: no cover - exercised only outside vllm-neuron
    NeuronConfig = Any  # type: ignore[assignment,misc]


# ---------------------------------------------------------------------------
# Loop layout: physical layers (checkpoint) vs effective slots (forward pass)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GlmLoopLayout:
    """Map the checkpoint's physical decoder layers to executed layer slots.

    The GLM-5.4 decoder has ``prelude + loop + coda`` physical layers. The loop
    region is executed ``cycles`` times and shares weights between cycles:

    * slots ``0 .. prelude-1``                      -> prelude physical layers
    * slots ``prelude .. prelude + loop*cycles-1``  -> loop physical layers,
      repeated once per cycle (``prelude .. prelude + loop - 1``)
    * slots ``prelude + loop*cycles .. effective-1`` -> coda physical layers

    For GLM-5.4: prelude 26, loop 28, cycles 2, coda 24, physical 78,
    effective slots 106.
    """

    prelude_layers: int
    loop_layers: int
    cycles: int
    coda_layers: int

    def __post_init__(self) -> None:
        if min(self.prelude_layers, self.coda_layers) < 0:
            raise ValueError("GLM-5.4 prelude and coda layer counts must be >= 0")
        if self.loop_layers < 1 or self.cycles < 1:
            raise ValueError("GLM-5.4 needs loop_layers >= 1 and loop_cycles >= 1")

    @classmethod
    def from_config(cls, config: "GlmLoopTextConfig") -> "GlmLoopLayout":
        return cls(
            prelude_layers=config.loop_prelude_layers,
            loop_layers=config.loop_layers,
            cycles=config.loop_cycles,
            coda_layers=config.loop_coda_layers,
        )

    @property
    def physical_layers(self) -> int:
        return self.prelude_layers + self.loop_layers + self.coda_layers

    @property
    def first_loop_end(self) -> int:
        return self.prelude_layers + self.loop_layers

    @property
    def first_coda_slot(self) -> int:
        return self.prelude_layers + self.loop_layers * self.cycles

    @property
    def effective_layers(self) -> int:
        return self.first_coda_slot + self.coda_layers

    @property
    def region_boundaries(self) -> tuple[int, ...]:
        """First slot of every loop cycle, plus the first coda slot."""
        return tuple(
            range(
                self.prelude_layers,
                self.first_coda_slot + 1,
                self.loop_layers,
            )
        )

    def region_boundary_index(self, slot: int) -> int | None:
        """Return the loop cycle index if ``slot`` starts a loop region."""
        offset = slot - self.prelude_layers
        region, within_region = divmod(offset, self.loop_layers)
        if within_region == 0 and 0 <= region <= self.cycles:
            return region
        return None

    def slot_to_physical(self, slot: int) -> int:
        if not 0 <= slot < self.effective_layers:
            raise IndexError(f"slot {slot} outside 0..{self.effective_layers - 1}")
        if slot < self.prelude_layers:
            return slot
        if slot < self.first_coda_slot:
            return self.prelude_layers + (slot - self.prelude_layers) % self.loop_layers
        return slot - (self.first_coda_slot - self.first_loop_end)

    def physical_to_slots(self, physical: int) -> tuple[int, ...]:
        if not 0 <= physical < self.physical_layers:
            raise IndexError(
                f"physical layer {physical} outside 0..{self.physical_layers - 1}"
            )
        if physical < self.prelude_layers:
            return (physical,)
        if physical < self.first_loop_end:
            return tuple(
                physical + cycle * self.loop_layers for cycle in range(self.cycles)
            )
        return (physical + self.first_coda_slot - self.first_loop_end,)

    def index_anchors(self, indexer_types: list[str]) -> tuple[int, ...]:
        """Map every effective slot to the slot that produces its top-K index.

        ``full`` indexer layers compute a fresh top-K; ``shared`` layers reuse
        the last full layer's selection. A repeat visit of a loop layer reuses
        the anchor of its first-pass slot (the selection captured on the first
        cycle). The first slot must be ``full``.
        """
        if len(indexer_types) != self.physical_layers:
            raise ValueError(
                f"indexer_types has {len(indexer_types)} entries for "
                f"{self.physical_layers} physical layers"
            )
        anchors: list[int] = []
        anchor: int | None = None
        for slot in range(self.effective_layers):
            physical = self.slot_to_physical(slot)
            if self.first_loop_end <= slot < self.first_coda_slot:
                anchors.append(anchors[physical])
                continue
            layer_indexer_type = indexer_types[physical]
            if layer_indexer_type == "full":
                anchor = slot
            if anchor is None:
                raise ValueError(
                    "The first GLM-5.4 slot must use a full indexer "
                    f"(layer 0 indexer_type={layer_indexer_type!r})"
                )
            anchors.append(anchor)
        return tuple(anchors)

    def index_topk_pattern(self, indexer_types: list[str]) -> str:
        """Return ``'F'`` for slots that compute top-K and ``'S'`` for shared."""
        anchors = self.index_anchors(indexer_types)
        return "".join("F" if slot == anchor else "S" for slot, anchor in enumerate(anchors))


# ---------------------------------------------------------------------------
# HF config classes (registered with transformers AutoConfig)
# ---------------------------------------------------------------------------


class GlmLoopTextHFConfig(PretrainedConfig):
    """Raw ``text_config`` of ``zai-org/GLM-5.4`` (``model_type: glm_loop_text``)."""

    model_type = "glm_loop_text"

    def __init__(self, **kwargs: Any) -> None:
        # Transformers 5.17+ runs a fixed-enum validator on ``layer_types`` /
        # ``mlp_layer_types`` inside ``PretrainedConfig.__init__``; GLM-5.4 uses
        # its own ``indexed_attention`` / ``dense`` / ``sparse`` names. Park
        # them across the base init and restore them afterwards.
        layer_types = kwargs.pop("layer_types", None)
        mlp_layer_types = kwargs.pop("mlp_layer_types", None)
        super().__init__(**kwargs)
        if layer_types is not None:
            self.layer_types = layer_types
        if mlp_layer_types is not None:
            self.mlp_layer_types = mlp_layer_types

    def validate_layer_type(self) -> None:
        """Allow GLM-5.4's ``indexed_attention`` / ``dense`` / ``sparse`` names.

        Transformers 5.17+ validates ``layer_types`` and ``mlp_layer_types``
        against its fixed attention/MLP enums in ``PretrainedConfig.__init__``
        and rejects GLM-5.4's config. The model's own ``GlmLoopTextConfig``
        validates these patterns for GLM-5.4.
        """
        layers = getattr(self, "layer_types", None)
        if layers is not None and hasattr(self, "num_hidden_layers"):
            if any(t != "indexed_attention" for t in layers) or (
                self.num_hidden_layers is not None
                and len(layers) != self.num_hidden_layers
            ):
                raise ValueError(
                    "GLM-5.4 layer_types must map every physical layer to "
                    f"indexed_attention, got {layers}"
                )
        mlp_layers = getattr(self, "mlp_layer_types", None)
        if mlp_layers is not None and hasattr(self, "num_hidden_layers"):
            if any(t not in ("dense", "sparse") for t in mlp_layers) or (
                self.num_hidden_layers is not None
                and len(mlp_layers) != self.num_hidden_layers
            ):
                raise ValueError(
                    "GLM-5.4 mlp_layer_types must be dense/sparse per physical "
                    f"layer, got {mlp_layers}"
                )


class GlmLoopVisionHFConfig(PretrainedConfig):
    """Raw ``vision_config`` of ``zai-org/GLM-5.4`` (``model_type: glm_loop_vision``)."""

    model_type = "glm_loop_vision"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)


class GlmLoopHFConfig(PretrainedConfig):
    """Top-level ``zai-org/GLM-5.4`` config (``model_type: glm_loop``).

    vLLM would otherwise try to resolve the checkpoint's MXFP8
    ``quantization_config`` through a quantization method Neuron does not have;
    keep it aside for the model's own weight loader.
    """

    model_type = "glm_loop"
    sub_configs = {
        "text_config": GlmLoopTextHFConfig,
        "vision_config": GlmLoopVisionHFConfig,
    }

    def __init__(
        self,
        text_config: dict[str, Any] | GlmLoopTextHFConfig | None = None,
        vision_config: dict[str, Any] | GlmLoopVisionHFConfig | None = None,
        quantization_config: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if isinstance(text_config, dict):
            text_config = GlmLoopTextHFConfig(**text_config)
        if isinstance(vision_config, dict):
            vision_config = GlmLoopVisionHFConfig(**vision_config)
        self.text_config = text_config
        self.vision_config = vision_config
        self.glm_loop_quantization = quantization_config
        super().__init__(**kwargs)

    def __setattr__(self, key: str, value: Any) -> None:
        # vLLM copies quantization_config from the raw config.json after
        # construction; keep it aside here too.
        if key == "quantization_config":
            key = "glm_loop_quantization"
        super().__setattr__(key, value)

    def get_text_config(self, *args: Any, **kwargs: Any):
        """Return the nested text config (used by vLLM's ModelConfig)."""
        return self.text_config if self.text_config is not None else self


def register_hf_config() -> None:
    """Make ``AutoConfig`` resolve GLM-5.4's ``model_type`` values. Idempotent."""
    from transformers import AutoConfig

    for model_type, config_cls in (
        ("glm_loop", GlmLoopHFConfig),
        ("glm_loop_text", GlmLoopTextHFConfig),
        ("glm_loop_vision", GlmLoopVisionHFConfig),
    ):
        try:
            AutoConfig.register(model_type, config_cls)
        except ValueError:
            pass  # already registered (or transformers gained native support)


# ---------------------------------------------------------------------------
# Model dataclass configs
# ---------------------------------------------------------------------------


@dataclass
class GlmLoopVisionConfig:
    hidden_size: int = 1024
    intermediate_size: int = 4096
    depth: int = 24
    num_heads: int = 16
    patch_size: int = 14
    image_size: int = 448
    spatial_merge_size: int = 2
    temporal_patch_size: int = 2
    out_hidden_size: int = 6144
    projection_intermediate_size: int = 10240
    hidden_act: str = "silu"
    attention_bias: bool = True
    rms_norm_eps: float = 1e-5
    in_channels: int = 3
    torch_dtype: torch.dtype = torch.bfloat16

    @classmethod
    def from_configs(cls, hf_config: Any) -> "GlmLoopVisionConfig":
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
        else:
            config_dict = dict(hf_config)
        if "vision_config" in config_dict:
            config_dict = config_dict["vision_config"] or {}
        names = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in config_dict.items() if k in names})


@dataclass
class GlmLoopTextConfig:
    """Text-decoder config of GLM-5.4 (``zai-org/GLM-5.4`` text_config)."""

    # Decoder / vocabulary
    vocab_size: int = 154880
    hidden_size: int = 6144
    intermediate_size: int = 12288
    num_hidden_layers: int = 78
    num_attention_heads: int = 64
    num_key_value_heads: int = 64
    qk_nope_head_dim: int = 192
    qk_rope_head_dim: int = 64
    qk_head_dim: int = 256
    v_head_dim: int = 256
    q_lora_rank: int = 2048
    kv_lora_rank: int = 512
    max_position_embeddings: int = 1048576
    rms_norm_eps: float = 1e-5
    hidden_act: str = "silu"
    attention_bias: bool = False
    attention_dropout: float = 0.0
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16

    # Looped decoder
    loop_prelude_layers: int = 26
    loop_layers: int = 28
    loop_cycles: int = 2
    loop_coda_layers: int = 24
    loop_swa_window: int = 128

    # Per-physical-layer patterns (length == num_hidden_layers)
    layer_types: list[str] = field(default_factory=list)
    indexer_types: list[str] = field(default_factory=list)
    mlp_layer_types: list[str] = field(default_factory=list)
    first_k_dense_replace: int = 3

    # MLA + DSA indexer
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 2048
    indexer_rope_interleave: bool = True
    index_share_for_mtp_iteration: bool = True

    # Mixture of experts
    n_routed_experts: int = 256
    num_experts_per_tok: int = 8
    n_shared_experts: int = 1
    moe_intermediate_size: int = 2048
    n_group: int = 1
    topk_group: int = 1
    routed_scaling_factor: float = 2.5
    norm_topk_prob: bool = True
    scoring_func: str = "sigmoid"
    topk_method: str = "noaux_tc"
    moe_router_dtype: str = "float32"

    # Position embeddings
    rope_interleave: bool = True
    rope_parameters: dict[str, Any] | None = None

    # MTP (not built by the P0 text skeleton)
    num_nextn_predict_layers: int = 1

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self) -> None:
        layout = GlmLoopLayout.from_config(self)
        if layout.physical_layers != self.num_hidden_layers:
            raise ValueError(
                "GLM-5.4 loop regions "
                f"({self.loop_prelude_layers}+{self.loop_layers}+"
                f"{self.loop_coda_layers}={layout.physical_layers}) must sum to "
                f"num_hidden_layers ({self.num_hidden_layers})"
            )
        self._validate_layer_patterns()

        if self.qk_nope_head_dim + self.qk_rope_head_dim != self.qk_head_dim:
            raise ValueError(
                "GLM-5.4 requires qk_nope_head_dim + qk_rope_head_dim == "
                f"qk_head_dim (got {self.qk_nope_head_dim} + "
                f"{self.qk_rope_head_dim} != {self.qk_head_dim})"
            )
        if self.num_attention_heads != self.num_key_value_heads:
            raise ValueError(
                "GLM-5.4 requires equal Q and KV head counts, got "
                f"{self.num_attention_heads} and {self.num_key_value_heads}"
            )
        if not self.q_lora_rank:
            raise ValueError("GLM-5.4 requires q_lora_rank (MLA query projection)")
        if self.index_head_dim < self.qk_rope_head_dim or (
            self.index_head_dim & (self.index_head_dim - 1)
        ):
            raise ValueError(
                "GLM-5.4 index_head_dim must be a power of two >= "
                f"qk_rope_head_dim, got {self.index_head_dim}"
            )
        if (
            self.scoring_func != "sigmoid"
            or self.topk_method != "noaux_tc"
            or self.moe_router_dtype != "float32"
        ):
            raise ValueError(
                "GLM-5.4 requires a float32 sigmoid noaux_tc router, got "
                f"scoring_func={self.scoring_func!r}, topk_method="
                f"{self.topk_method!r}, moe_router_dtype={self.moe_router_dtype!r}"
            )
        if self.n_group != 1 or self.topk_group != 1 or not self.norm_topk_prob:
            raise ValueError(
                "GLM-5.4 requires single-group normalized sigmoid routing "
                f"(n_group=1, topk_group=1, norm_topk_prob=True; got "
                f"{self.n_group}, {self.topk_group}, {self.norm_topk_prob})"
            )
        if self.hidden_act != "silu":
            raise ValueError(
                f"GLM-5.4 requires hidden_act='silu', got {self.hidden_act!r}"
            )
        if self.attention_bias or self.attention_dropout != 0.0:
            raise ValueError(
                "GLM-5.4 requires attention_bias=False and attention_dropout=0"
            )
        self._validate_rope()

    def _validate_layer_patterns(self) -> None:
        n = self.num_hidden_layers
        if len(self.layer_types) != n or set(self.layer_types) != {"indexed_attention"}:
            raise ValueError(
                "layer_types must specify indexed_attention for every physical "
                f"GLM-5.4 layer ({n} entries)"
            )
        if (
            len(self.indexer_types) != n
            or set(self.indexer_types) - {"full", "shared"}
            or self.indexer_types[0] != "full"
        ):
            raise ValueError(
                "indexer_types must begin with full and specify full/shared for "
                f"every physical GLM-5.4 layer ({n} entries)"
            )
        if len(self.mlp_layer_types) != n or set(self.mlp_layer_types) - {
            "dense",
            "sparse",
        }:
            raise ValueError(
                "mlp_layer_types must specify dense/sparse for every physical "
                f"GLM-5.4 layer ({n} entries)"
            )
        k = self.first_k_dense_replace
        if self.mlp_layer_types[:k] != ["dense"] * k or any(
            t != "sparse" for t in self.mlp_layer_types[k:]
        ):
            raise ValueError(
                "GLM-5.4 mlp_layer_types must be dense for the first "
                f"first_k_dense_replace={k} layers and sparse afterwards"
            )

    def _validate_rope(self) -> None:
        rope = self.rope_parameters or {}
        if rope.get("rope_type", "default") != "default":
            raise ValueError(
                "GLM-5.4 requires default RoPE, got "
                f"rope_type={rope.get('rope_type')!r}"
            )
        if rope.get("partial_rotary_factor", 1.0) != 1.0:
            raise ValueError("GLM-5.4 requires full-head RoPE (partial_rotary_factor=1)")
        sections = rope.get("mrope_section")
        if sections is None:
            raise ValueError("GLM-5.4 requires rope_parameters.mrope_section")
        if (
            not isinstance(sections, list)
            or len(sections) != 3
            or not all(isinstance(s, int) and s > 0 for s in sections)
            or 2 * sum(sections) != self.qk_rope_head_dim
        ):
            raise ValueError(
                "GLM-5.4 mrope_section needs three positive widths summing to "
                f"half qk_rope_head_dim ({self.qk_rope_head_dim // 2}), got {sections!r}"
            )
        if not (self.rope_interleave and self.indexer_rope_interleave):
            raise ValueError(
                "GLM-5.4 requires interleaved MRoPE in attention and the indexer"
            )

    # -- derived helpers ----------------------------------------------------

    @property
    def layout(self) -> GlmLoopLayout:
        return GlmLoopLayout.from_config(self)

    @property
    def effective_num_hidden_layers(self) -> int:
        """Number of decoder block invocations per forward pass (106 for GLM-5.4)."""
        return self.layout.effective_layers

    @property
    def rope_theta(self) -> float:
        rope = self.rope_parameters or {}
        return float(rope.get("rope_theta", 8_000_000.0))

    @property
    def head_dim(self) -> int:
        return self.qk_head_dim

    def is_dense(self, physical_layer: int) -> bool:
        return self.mlp_layer_types[physical_layer] == "dense"

    def is_sparse(self, physical_layer: int) -> bool:
        return self.mlp_layer_types[physical_layer] == "sparse"

    def has_indexer(self, physical_layer: int) -> bool:
        """``full`` indexer layers own indexer weights; ``shared`` layers reuse top-K."""
        return self.indexer_types[physical_layer] == "full"

    def index_topk_anchors(self) -> tuple[int, ...]:
        return self.layout.index_anchors(self.indexer_types)

    def index_topk_pattern(self) -> str:
        return self.layout.index_topk_pattern(self.indexer_types)

    @classmethod
    def from_configs(
        cls,
        hf_config: Any,
        neuron_config: NeuronConfig | None = None,
    ) -> "GlmLoopTextConfig":
        """Build the config from a HF config, a config dict, or a JSON path.

        Accepts either the top-level multimodal ``config.json`` (unwrapping its
        ``text_config``) or the text config itself.
        """
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                raw = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            raw = hf_config.to_dict()
        else:
            raw = dict(hf_config)
        text = raw.get("text_config", raw)
        if isinstance(text, PretrainedConfig):
            text = text.to_dict()
        config_dict = dict(text)

        if isinstance(hf_config, PretrainedConfig) and getattr(
            hf_config, "torch_dtype", None
        ):
            config_dict.setdefault("torch_dtype", hf_config.torch_dtype)
        if "torch_dtype" not in config_dict and config_dict.get("dtype") is not None:
            config_dict["torch_dtype"] = config_dict["dtype"]

        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_dict = {k: v for k, v in config_dict.items() if k in field_names}
        if isinstance(filtered_dict.get("torch_dtype"), str):
            filtered_dict["torch_dtype"] = getattr(
                torch, filtered_dict["torch_dtype"]
            )
        if filtered_dict.get("torch_dtype") is None:
            filtered_dict.pop("torch_dtype", None)
        if neuron_config is not None:
            filtered_dict["neuron_config"] = neuron_config
        return cls(**filtered_dict)


@dataclass
class GlmLoopConfig:
    """Top-level multimodal config wrapper (text decoder + optional vision)."""

    text: GlmLoopTextConfig
    vision: GlmLoopVisionConfig | None = None
    quantization_config: dict[str, Any] | None = None
    torch_dtype: torch.dtype = torch.bfloat16
    vocab_size: int = 154880
    tie_word_embeddings: bool = False
    neuron_config: NeuronConfig | None = None

    @classmethod
    def from_configs(
        cls,
        hf_config: Any,
        neuron_config: NeuronConfig | None = None,
    ) -> "GlmLoopConfig":
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                raw = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            raw = hf_config.to_dict()
        else:
            raw = dict(hf_config)
        text = GlmLoopTextConfig.from_configs(raw, neuron_config)
        vision = None
        if isinstance(hf_config, GlmLoopHFConfig):
            raw_vision = hf_config.vision_config
        else:
            raw_vision = raw.get("vision_config")
        if raw_vision is not None:
            vision = GlmLoopVisionConfig.from_configs(
                raw_vision.to_dict()
                if isinstance(raw_vision, PretrainedConfig)
                else raw_vision
            )
        if isinstance(hf_config, GlmLoopHFConfig):
            quant = hf_config.glm_loop_quantization
        else:
            quant = raw.get("quantization_config")
        return cls(
            text=text,
            vision=vision,
            quantization_config=quant,
            torch_dtype=text.torch_dtype,
            vocab_size=text.vocab_size,
            tie_word_embeddings=text.tie_word_embeddings,
            neuron_config=neuron_config,
        )
