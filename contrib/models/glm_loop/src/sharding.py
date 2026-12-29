# SPDX-License-Identifier: Apache-2.0
"""Rank-local GLM-5.4 weight sharding plan for TP/EP loading (P3).

The released checkpoint is a single 282-shard, 780 GB MXFP8 checkpoint. P3
cannot materialize it on one CPU; each Neuron rank must stream only its slices
from the safetensors shards. This module turns ``expected_weight_specs`` +
``GlmLoopParallelPlan`` into per-rank local tensor specs, including the block
alignment of MXFP8 ``*_scale_inv`` tensors.

Sharding rules (matching the DeepSeek MLA/MoE Neuron precedent):

* attention heads over TP: ``q_b_proj`` and ``kv_b_proj`` split rows per head,
  ``o_proj`` splits columns per head (v_head_dim columns each); ``q_a_proj``,
  ``q_a_layernorm``, ``kv_a_proj_with_mqa`` and ``kv_a_layernorm`` stay
  replicated;
* indexer input projections split columns over TP: ``wq_b`` splits
  ``q_lora_rank``, ``wk`` and ``weights_proj`` split ``hidden_size``; ``k_norm``
  stays replicated;
* dense MLP and shared expert: gate/up split rows, down splits columns over TP;
* routed experts over EP: rank owns ``n_routed_experts / ep_size`` complete
  experts (the GLM-5.4 full plan uses TP=EP=64, i.e. 4 experts per rank, so no
  intra-expert TP split);
* embeddings and LM head split vocabulary rows over TP;
* norms, router gate/correction bias and loop gates stay replicated.

MXFP8 scale tensors follow their parent weight: row shards slice scale rows;
column shards slice scale blocks, which requires every column shard to be a
multiple of the 32-column MXFP8 block (true for GLM-5.4 at TP64: 256-column
head slices, 192-column dense slices, 32-column MoE slices).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .config import GlmLoopTextConfig
from .parallel import GlmLoopParallelPlan
from .weight_index import WeightSpec, expected_weight_specs

_BLOCK_COLS = 32
_LAYER_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.(.+)$")
_EXPERT_RE = re.compile(
    r"^mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$"
)
_DTYPE_BYTES = {"F8_E4M3": 1, "U8": 1, "BF16": 2, "F32": 4}


def dtype_bytes(dtype: str) -> int:
    try:
        return _DTYPE_BYTES[dtype]
    except KeyError as exc:
        raise ValueError(f"Unknown weight dtype {dtype!r}") from exc


@dataclass(frozen=True)
class LocalWeightSpec:
    """The part of one checkpoint tensor that a rank owns."""

    name: str
    shape: tuple[int, ...]  # local shape
    dtype: str
    slice_dim: int | None
    start: int
    stop: int | None
    replicated: bool
    quantized: bool = False
    scale_for: str | None = None

    def slice_tensor(self, tensor):
        """Return this rank's slice of ``tensor`` (no copy when replicated)."""
        if self.slice_dim is None:
            return tensor
        expected = self.shape[self.slice_dim]
        stop = self.stop if self.stop is not None else self.start + expected
        return tensor.narrow(self.slice_dim, self.start, stop - self.start)

    @property
    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    @property
    def nbytes(self) -> int:
        return self.numel * dtype_bytes(self.dtype)


def _row_slice(
    name: str, spec: WeightSpec, local_rows: int, rank: int, replicated: bool = False
) -> LocalWeightSpec:
    return LocalWeightSpec(
        name=name,
        shape=(local_rows, *spec.shape[1:]),
        dtype=spec.dtype,
        slice_dim=0,
        start=rank * local_rows,
        stop=(rank + 1) * local_rows,
        replicated=replicated,
        quantized=spec.quantized,
        scale_for=spec.scale_for,
    )


def _col_slice(
    name: str,
    spec: WeightSpec,
    local_cols: int,
    rank: int,
    *,
    require_block_alignment: bool = False,
) -> LocalWeightSpec:
    if len(spec.shape) != 2:
        raise ValueError(f"{name}: column sharding needs a 2-D spec, got {spec.shape}")
    start = rank * local_cols
    if require_block_alignment and (
        start % _BLOCK_COLS or local_cols % _BLOCK_COLS
    ):
        raise ValueError(
            f"{name}: column shard [{start}, {start + local_cols}) is not aligned "
            f"to the {_BLOCK_COLS}-column MXFP8 block"
        )
    return LocalWeightSpec(
        name=name,
        shape=(spec.shape[0], local_cols),
        dtype=spec.dtype,
        slice_dim=1,
        start=start,
        stop=start + local_cols,
        replicated=False,
        quantized=spec.quantized,
        scale_for=spec.scale_for,
    )


def _replicated(name: str, spec: WeightSpec) -> LocalWeightSpec:
    return LocalWeightSpec(
        name=name,
        shape=spec.shape,
        dtype=spec.dtype,
        slice_dim=None,
        start=0,
        stop=None,
        replicated=True,
        quantized=spec.quantized,
        scale_for=spec.scale_for,
    )


def _shard_rule(
    parent_name: str,
    parent_spec: WeightSpec,
    config: GlmLoopTextConfig,
    plan: GlmLoopParallelPlan,
) -> tuple[str, int | None]:
    """Return ``(kind, slice_size)`` for a checkpoint tensor name.

    ``kind`` is one of ``replicate``, ``row``, ``col``, ``drop``, ``owned``;
    ``slice_size`` is the rows/columns owned by one TP rank for row/col.
    """
    if parent_name in ("model.language_model.embed_tokens.weight", "lm_head.weight"):
        return "row", plan.vocab_per_rank
    if parent_name == "model.language_model.norm.weight":
        return "replicate", None
    if parent_name.startswith("loop_region_gate_1_"):
        return "replicate", None

    layer_match = _LAYER_RE.match(parent_name)
    if not layer_match:
        raise ValueError(f"Unrecognized GLM-5.4 weight name: {parent_name}")
    layer = int(layer_match.group(1))
    suffix = layer_match.group(2)
    if layer >= config.num_hidden_layers:
        raise ValueError(f"GLM-5.4 weight outside main decoder: {parent_name}")

    replicated_suffixes = {
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "mlp.gate.weight",
        "mlp.gate.e_score_correction_bias",
    }
    if suffix in replicated_suffixes:
        return "replicate", None

    replicated_attention = {
        "self_attn.q_a_proj.weight": (config.q_lora_rank, config.hidden_size),
        "self_attn.q_a_layernorm.weight": (config.q_lora_rank,),
        "self_attn.kv_a_proj_with_mqa.weight": (
            config.kv_lora_rank + config.qk_rope_head_dim,
            config.hidden_size,
        ),
        "self_attn.kv_a_layernorm.weight": (config.kv_lora_rank,),
    }
    if suffix in replicated_attention:
        return "replicate", None

    if suffix == "self_attn.q_b_proj.weight":
        rows_per_head = config.qk_head_dim
        return "row", plan.attention_heads_per_rank * rows_per_head
    if suffix == "self_attn.kv_b_proj.weight":
        rows_per_head = config.qk_nope_head_dim + config.v_head_dim
        return "row", plan.attention_heads_per_rank * rows_per_head
    if suffix == "self_attn.o_proj.weight":
        cols_per_head = config.v_head_dim
        return "col", plan.attention_heads_per_rank * cols_per_head
    if suffix == "self_attn.indexer.wq_b.weight":
        return "col", config.q_lora_rank // plan.tp_size
    if suffix in (
        "self_attn.indexer.wk.weight",
        "self_attn.indexer.weights_proj.weight",
    ):
        return "col", config.hidden_size // plan.tp_size
    if suffix.startswith("self_attn.indexer."):
        return "replicate", None

    if suffix in (
        "mlp.gate_proj.weight",
        "mlp.up_proj.weight",
        "mlp.shared_experts.gate_proj.weight",
        "mlp.shared_experts.up_proj.weight",
    ):
        if suffix.startswith("mlp.shared_experts."):
            total_rows = config.moe_intermediate_size * config.n_shared_experts
        else:
            total_rows = config.intermediate_size
        return "row", total_rows // plan.tp_size
    if suffix in ("mlp.down_proj.weight", "mlp.shared_experts.down_proj.weight"):
        if suffix.startswith("mlp.shared_experts."):
            total_cols = config.moe_intermediate_size * config.n_shared_experts
        else:
            total_cols = config.intermediate_size
        return "col", total_cols // plan.tp_size

    expert_match = _EXPERT_RE.match(suffix)
    if expert_match:
        expert_id = int(expert_match.group(1))
        if plan.tp_size != plan.ep_size:
            raise ValueError(
                "GLM-5.4 routed-expert sharding currently supports tp_size == "
                f"ep_size (full plan TP64/EP64); got TP={plan.tp_size}, "
                f"EP={plan.ep_size}"
            )
        start, stop = plan.expert_range
        if not start <= expert_id < stop:
            return "drop", None
        return "owned", None

    raise ValueError(f"Unrecognized GLM-5.4 layer weight: {parent_name}")


def local_weight_specs(
    config: GlmLoopTextConfig,
    plan: GlmLoopParallelPlan,
    *,
    quantization: str | None = "mxfp8",
    block_cols: int = _BLOCK_COLS,
) -> dict[str, LocalWeightSpec]:
    """Return the tensors (including MXFP8 scales) that ``plan``'s TP rank loads."""
    global_specs = expected_weight_specs(config, quantization=quantization)
    rules: dict[str, tuple[str, int | None, LocalWeightSpec]] = {}
    local: dict[str, LocalWeightSpec] = {}

    for name, spec in global_specs.items():
        if spec.scale_for is not None:
            continue  # handled together with its parent weight
        kind, slice_size = _shard_rule(name, spec, config, plan)
        if kind == "drop":
            rules[name] = (kind, None, None)  # type: ignore[assignment]
            continue
        if kind == "replicate":
            local_spec = _replicated(name, spec)
        elif kind == "owned":
            local_spec = LocalWeightSpec(
                name=name,
                shape=spec.shape,
                dtype=spec.dtype,
                slice_dim=None,
                start=0,
                stop=None,
                replicated=False,
                quantized=spec.quantized,
                scale_for=None,
            )
        elif kind == "row":
            local_spec = _row_slice(name, spec, int(slice_size), plan.tp_rank)
        elif kind == "col":
            local_spec = _col_slice(
                name,
                spec,
                int(slice_size),
                plan.tp_rank,
                require_block_alignment=spec.quantized,
            )
        else:  # pragma: no cover - _shard_rule returns only the kinds above
            raise AssertionError(kind)
        rules[name] = (kind, slice_size, local_spec)
        local[name] = local_spec

    # Scale tensors follow their parent weight's sharding.
    for name, scale_spec in global_specs.items():
        if scale_spec.scale_for is None:
            continue
        parent_name = scale_spec.scale_for
        kind, slice_size, parent_local = rules[parent_name]
        if kind == "drop":
            continue
        if kind in ("replicate", "owned"):
            local_spec = LocalWeightSpec(
                name=name,
                shape=scale_spec.shape,
                dtype=scale_spec.dtype,
                slice_dim=None,
                start=0,
                stop=None,
                replicated=kind == "replicate",
                quantized=True,
                scale_for=parent_name,
            )
        elif kind == "row":
            local_spec = _row_slice(
                name, scale_spec, int(slice_size), plan.tp_rank
            )
        elif kind == "col":
            local_cols = int(slice_size)
            if local_cols % block_cols:
                raise ValueError(
                    f"{name}: column shard {local_cols} is not aligned to "
                    f"block_cols={block_cols}"
                )
            start_block = parent_local.start // block_cols
            local_blocks = local_cols // block_cols
            local_spec = LocalWeightSpec(
                name=name,
                shape=(scale_spec.shape[0], local_blocks),
                dtype=scale_spec.dtype,
                slice_dim=1,
                start=start_block,
                stop=start_block + local_blocks,
                replicated=False,
                quantized=True,
                scale_for=parent_name,
            )
        else:  # pragma: no cover
            raise AssertionError(kind)
        local[name] = local_spec

    return local


def local_weight_bytes(specs: dict[str, LocalWeightSpec]) -> int:
    """Total bytes of the local tensors represented by ``specs``."""
    return sum(spec.nbytes for spec in specs.values())


__all__ = [
    "LocalWeightSpec",
    "dtype_bytes",
    "local_weight_bytes",
    "local_weight_specs",
]
