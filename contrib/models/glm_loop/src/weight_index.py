# SPDX-License-Identifier: Apache-2.0
"""GLM-5.4 weight index reader and expected-weights planner.

The released ``zai-org/GLM-5.4`` checkpoint is 282 safetensors shards with an
``model.safetensors.index.json`` mapping 118,980 parameter names to shards:
117,064 main text decoder tensors, 1,569 MTP-layer tensors (layer 78) and 347
vision tensors (``model.visual.*``). ``expected_weight_specs`` derives the
117,064 main text names and shapes from the config alone, so the P0 skeleton and
the later Neuron weight loader can check a checkpoint before loading a single
byte. Shapes and dtypes were verified against the released shard headers.

MXFP8 layout: every quantized linear weight is ``F8_E4M3`` with a
``U8`` ``*_scale_inv`` power-of-two scale per ``[1, block_cols]`` block
(GLM-5.4 uses ``block_cols=32``). Norms, embeddings, the LM head, ``mlp.gate``,
``indexer.k_norm`` and ``indexer.weights_proj`` stay BF16; the router's
``e_score_correction_bias`` is FP32.
"""

from __future__ import annotations

import json
import math
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .config import GlmLoopTextConfig

TEXT_PREFIX = "model.language_model."
LOOP_GATE_PATTERN = re.compile(r"^loop_region_gate_1_(\d+)\.(weight|bias)$")
LAYER_PATTERN = re.compile(r"^model\.language_model\.layers\.(\d+)\.")


@dataclass(frozen=True)
class WeightSpec:
    """One expected checkpoint tensor (weight or MXFP8 scale)."""

    name: str
    shape: tuple[int, ...]
    dtype: str
    quantized: bool = False
    scale_for: str | None = None


def _scale_shape(shape: tuple[int, ...], block_cols: int) -> tuple[int, ...]:
    if len(shape) != 2:
        raise ValueError(f"MXFP8 scale needs a 2-D weight, got shape {shape}")
    rows, cols = shape
    return (rows, math.ceil(cols / block_cols))


def expected_weight_specs(
    config: GlmLoopTextConfig,
    *,
    quantization: str | None = "mxfp8",
    scale_block_cols: int = 32,
) -> dict[str, WeightSpec]:
    """Return every main-decoder tensor expected in the checkpoint.

    The MTP layer (index ``config.num_hidden_layers``) and ``model.visual.*``
    are intentionally not part of this plan; they are deferred to P4/P5.
    """
    if quantization in (None, "bf16"):
        quantized_dtype = None
    elif quantization == "mxfp8":
        quantized_dtype = "F8_E4M3"
    else:
        raise ValueError(
            f"GLM-5.4 weight plan supports mxfp8 or bf16, got {quantization!r}"
        )

    specs: dict[str, WeightSpec] = {}

    def add(
        name: str,
        shape: Iterable[int],
        dtype: str,
        *,
        quantized: bool = False,
    ) -> None:
        shape = tuple(int(d) for d in shape)
        if quantized and quantized_dtype is not None:
            specs[name] = WeightSpec(name, shape, quantized_dtype, quantized=True)
            scale_name = f"{name}_scale_inv"
            specs[scale_name] = WeightSpec(
                scale_name,
                _scale_shape(shape, scale_block_cols),
                "U8",
                quantized=True,
                scale_for=name,
            )
        elif quantized:
            # A BF16 plan dequantizes the linear weights in the loader.
            specs[name] = WeightSpec(name, shape, "BF16", quantized=False)
        else:
            specs[name] = WeightSpec(name, shape, dtype, quantized=False)

    hidden = config.hidden_size
    vocab = config.vocab_size
    heads = config.num_attention_heads
    qk_nope = config.qk_nope_head_dim
    qk_rope = config.qk_rope_head_dim
    qk_head = config.qk_head_dim
    v_head = config.v_head_dim
    q_lora = config.q_lora_rank
    kv_lora = config.kv_lora_rank
    n_experts = config.n_routed_experts
    shared_intermediate = config.moe_intermediate_size * config.n_shared_experts

    # Embedding, final norm, untied LM head and the per-cycle loop gates.
    add(f"{TEXT_PREFIX}embed_tokens.weight", (vocab, hidden), "BF16")
    add(f"{TEXT_PREFIX}norm.weight", (hidden,), "BF16")
    add("lm_head.weight", (vocab, hidden), "BF16")
    for cycle in range(config.loop_cycles):
        add(f"loop_region_gate_1_{cycle}.weight", (1, hidden), "BF16")
        add(f"loop_region_gate_1_{cycle}.bias", (1,), "BF16")

    for layer in range(config.num_hidden_layers):
        p = f"{TEXT_PREFIX}layers.{layer}."
        add(p + "input_layernorm.weight", (hidden,), "BF16")
        add(p + "post_attention_layernorm.weight", (hidden,), "BF16")

        # MLA projections (all quantized except their RMSNorms).
        a = p + "self_attn."
        add(a + "q_a_proj.weight", (q_lora, hidden), "F8_E4M3", quantized=True)
        add(a + "q_a_layernorm.weight", (q_lora,), "BF16")
        add(
            a + "q_b_proj.weight",
            (heads * qk_head, q_lora),
            "F8_E4M3",
            quantized=True,
        )
        add(
            a + "kv_a_proj_with_mqa.weight",
            (kv_lora + qk_rope, hidden),
            "F8_E4M3",
            quantized=True,
        )
        add(a + "kv_a_layernorm.weight", (kv_lora,), "BF16")
        add(
            a + "kv_b_proj.weight",
            (heads * (qk_nope + v_head), kv_lora),
            "F8_E4M3",
            quantized=True,
        )
        add(
            a + "o_proj.weight",
            (hidden, heads * v_head),
            "F8_E4M3",
            quantized=True,
        )

        # DSA Lightning-style indexer lives only on "full" indexer layers.
        if config.has_indexer(layer):
            ix = a + "indexer."
            add(
                ix + "wq_b.weight",
                (config.index_n_heads * config.index_head_dim, q_lora),
                "F8_E4M3",
                quantized=True,
            )
            add(
                ix + "wk.weight",
                (config.index_head_dim, hidden),
                "F8_E4M3",
                quantized=True,
            )
            add(ix + "k_norm.weight", (config.index_head_dim,), "BF16")
            add(ix + "k_norm.bias", (config.index_head_dim,), "BF16")
            add(
                ix + "weights_proj.weight",
                (config.index_n_heads, hidden),
                "BF16",
            )

        # Dense MLP for the first layers, 256-expert MoE for the rest.
        if config.is_dense(layer):
            inter = config.intermediate_size
            add(p + "mlp.gate_proj.weight", (inter, hidden), "F8_E4M3", quantized=True)
            add(p + "mlp.up_proj.weight", (inter, hidden), "F8_E4M3", quantized=True)
            add(
                p + "mlp.down_proj.weight",
                (hidden, inter),
                "F8_E4M3",
                quantized=True,
            )
        else:
            add(p + "mlp.gate.weight", (n_experts, hidden), "BF16")
            add(
                p + "mlp.gate.e_score_correction_bias",
                (n_experts,),
                "F32",
            )
            mi = config.moe_intermediate_size
            for expert in range(n_experts):
                e = p + f"mlp.experts.{expert}."
                add(e + "gate_proj.weight", (mi, hidden), "F8_E4M3", quantized=True)
                add(e + "up_proj.weight", (mi, hidden), "F8_E4M3", quantized=True)
                add(e + "down_proj.weight", (hidden, mi), "F8_E4M3", quantized=True)
            s = p + "mlp.shared_experts."
            add(
                s + "gate_proj.weight",
                (shared_intermediate, hidden),
                "F8_E4M3",
                quantized=True,
            )
            add(
                s + "up_proj.weight",
                (shared_intermediate, hidden),
                "F8_E4M3",
                quantized=True,
            )
            add(
                s + "down_proj.weight",
                (hidden, shared_intermediate),
                "F8_E4M3",
                quantized=True,
            )

    return specs


def quantization_name(quantization_config: dict[str, Any] | None) -> str | None:
    """Map a checkpoint ``quantization_config`` to our plan's quantization name."""
    if not quantization_config:
        return None
    quant_method = quantization_config.get("quant_method")
    if quant_method in (None, "bf16"):
        return None
    if quant_method == "mxfp8":
        return "mxfp8"
    raise ValueError(
        f"GLM-5.4 weight plan does not support quant_method={quant_method!r}"
    )


def native_parameter_name(checkpoint_name: str) -> str:
    """Map a released checkpoint name to the HF-5.28 native parameter name.

    The released gate tensors are stored at top level as
    ``loop_region_gate_1_{cycle}.{weight,bias}``; transformers 5.28 names them
    ``model.language_model.loop_damp_gates.{cycle}.{weight,bias}`` (the same
    path the checkpoint's ``modules_to_not_convert`` lists). Other names pass
    through unchanged.
    """
    match = LOOP_GATE_PATTERN.match(checkpoint_name)
    if match:
        cycle, parameter = match.groups()
        return f"{TEXT_PREFIX}loop_damp_gates.{cycle}.{parameter}"
    return checkpoint_name


# ---------------------------------------------------------------------------
# safetensors index and header reader
# ---------------------------------------------------------------------------


def read_safetensors_header(path: str | Path) -> dict[str, dict[str, Any]]:
    """Read a safetensors header without loading tensor data.

    Returns ``{name: {"dtype": ..., "shape": [...], "data_offsets": [...]}}``.
    """
    with open(path, "rb") as f:
        prefix = f.read(8)
        if len(prefix) != 8:
            raise ValueError(f"{path}: not a safetensors file (short header length)")
        header_len = struct.unpack("<Q", prefix)[0]
        if header_len > 512 * 1024 * 1024:
            raise ValueError(f"{path}: implausible safetensors header length {header_len}")
        header_bytes = f.read(header_len)
    if len(header_bytes) != header_len:
        raise ValueError(f"{path}: truncated safetensors header")
    header = json.loads(header_bytes)
    header.pop("__metadata__", None)
    return header


@dataclass
class WeightPlanReport:
    """Comparison of a checkpoint index with an expected weight plan."""

    planned: int
    matched: int
    ignored: int
    missing: list[str]
    unexpected: list[str]

    @property
    def ok(self) -> bool:
        return not self.missing and not self.unexpected

    def summary(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "planned": self.planned,
            "matched": self.matched,
            "ignored": self.ignored,
            "missing_count": len(self.missing),
            "unexpected_count": len(self.unexpected),
            "missing_sample": self.missing[:10],
            "unexpected_sample": self.unexpected[:10],
        }


class WeightIndex:
    """Reader for ``model.safetensors.index.json`` or safetensors checkpoint files."""

    def __init__(
        self,
        weight_map: dict[str, str],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if not isinstance(weight_map, dict):
            raise TypeError("weight_map must be a dict of tensor name -> shard")
        self.weight_map = dict(weight_map)
        self.metadata = dict(metadata or {})

    @classmethod
    def from_pretrained(cls, path: str | Path) -> "WeightIndex":
        path = Path(path)
        if path.is_dir():
            index_path = path / "model.safetensors.index.json"
            if index_path.is_file():
                return cls.from_pretrained(index_path)
            shards = sorted(path.glob("*.safetensors"))
            if not shards:
                raise FileNotFoundError(f"No safetensors files found in {path}")
            weight_map: dict[str, str] = {}
            for shard in shards:
                for name in read_safetensors_header(shard):
                    weight_map[name] = shard.name
            return cls(weight_map)
        if path.suffix == ".json":
            with open(path) as f:
                data = json.load(f)
            if "weight_map" not in data:
                raise ValueError(f"{path}: missing 'weight_map'")
            return cls(data["weight_map"], data.get("metadata"))
        if path.suffix == ".safetensors":
            header = read_safetensors_header(path)
            return cls({name: path.name for name in header})
        raise ValueError(f"Unsupported checkpoint path: {path}")

    @property
    def keys(self) -> set[str]:
        return set(self.weight_map)

    @property
    def shards(self) -> set[str]:
        return set(self.weight_map.values())

    def shard_for(self, name: str) -> str:
        return self.weight_map[name]

    def keys_with_prefix(self, prefix: str) -> list[str]:
        return sorted(k for k in self.weight_map if k.startswith(prefix))

    def plan_report(
        self,
        specs: dict[str, WeightSpec],
        *,
        ignore_prefixes: tuple[str, ...] = ("model.visual.",),
        ignore_layer_at_or_above: int | None = None,
    ) -> WeightPlanReport:
        """Compare the checkpoint keys with ``specs``.

        Keys under ``ignore_prefixes`` (vision) and decoder layer keys whose
        layer index is at or above ``ignore_layer_at_or_above`` (the MTP layer,
        e.g. 78 for GLM-5.4) are counted as ignored rather than unexpected.
        """
        ignored = 0
        actual: set[str] = set()
        for name in self.weight_map:
            if any(name.startswith(prefix) for prefix in ignore_prefixes):
                ignored += 1
                continue
            if ignore_layer_at_or_above is not None:
                match = LAYER_PATTERN.match(name)
                if match and int(match.group(1)) >= ignore_layer_at_or_above:
                    ignored += 1
                    continue
            actual.add(name)
        planned = set(specs)
        missing = sorted(planned - actual)
        unexpected = sorted(actual - planned)
        return WeightPlanReport(
            planned=len(planned),
            matched=len(planned) - len(missing),
            ignored=ignored,
            missing=missing,
            unexpected=unexpected,
        )
