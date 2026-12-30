# SPDX-License-Identifier: Apache-2.0
"""GLM-5.4 Neuron implementation (P3 short-context bring-up).

This module binds the P2 GLM-5.4 forward semantics to the vLLM Neuron model
runner. It targets a short context where the DSA indexer has no effect:
``max_model_len <= index_topk`` (2048 for GLM-5.4) means every causal position
is selected, so the forward pass uses dense causal masks and does not load or
run the indexer weights.

The full 754B checkpoint is streamed per rank through dequantizing
``SafetensorsWeightLoader`` transforms (MXFP8 -> BF16 once at load). The TP/EP
layout follows the repo's MLA/MoE contrib precedent: attention heads, dense
and shared MLPs and vocabulary are TP-sharded; routed experts are EP-owned
(TP=EP=64 -> 4 experts per rank); the low-rank ``q_a_proj`` and
``kv_a_proj_with_mqa`` are additionally column-sharded over TP (one fp32
all-reduce per attention block) so the BF16 weights fit in the 24 GiB HBM of
one logical NeuronCore at LNC=2.

The loop region is executed twice. Each effective decoder slot has its own
paged latent-KV cache (26 prelude + 28 loop cycle 0 + 28 loop cycle 1 + 24
coda = 106 slots). A cycle-1 loop layer attends to the full causal prefix of
its cycle-0 bank and the local ``loop_swa_window`` (128) of its own bank in one
softmax, matching P2 loop-repeat attention.
"""

from __future__ import annotations

import dataclasses

import torch
import torch.nn.functional as F
from torch import nn

from .config import GlmLoopLayout, GlmLoopTextConfig
from .neuron_weights import (
    FallbackWeightLoader,
    dequant_loader,
    plain_loader,
    qkv_a_loader,
    stacked_dequant_loader,
)
from .rope import build_mrope_axis_map

try:  # Real vLLM Neuron environment.
    import vllm_neuron.nn as neuron_nn  # noqa: F401
    from vllm_neuron import envs as neuron_envs
    from vllm_neuron.model.kv_cache import KVSpec, LayerSpec, paged_slot_indices
    from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
    from vllm_neuron.nn.sampler import Sampler
    from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
    from vllm_neuron.utils.weight_loader import (
        SafetensorsWeightLoader,
        get_weight_loader,
        set_weight_loader,
        sharding_weight_loader,
    )

    _HAS_VLLM_NEURON = True
except Exception:  # pragma: no cover - CPU unit tests without vllm-neuron
    _HAS_VLLM_NEURON = False

    class _NeuronNamespace:
        pass

    neuron_nn = _NeuronNamespace()  # type: ignore[assignment]

    class _NeuronEnvs:
        VLLM_NEURON_CPU_MODE = False

    neuron_envs = _NeuronEnvs()  # type: ignore[assignment]

    @dataclasses.dataclass(frozen=True)
    class LayerSpec:  # type: ignore[no-redef]
        name: str
        num_kv_heads: int
        head_size: int
        dtype: torch.dtype
        sliding_window_size: int | None = None
        chunk_size: int | None = None
        key_only: bool = False

    @dataclasses.dataclass
    class KVSpec:  # type: ignore[no-redef]
        layers: list

    def paged_slot_indices(slot_mapping, block_size, num_blocks):  # noqa: ANN001
        max_slot = num_blocks * block_size
        safe_slots = torch.where(
            (slot_mapping < 0) | (slot_mapping >= max_slot),
            torch.zeros_like(slot_mapping),
            slot_mapping,
        )
        return safe_slots // block_size, safe_slots % block_size

    class _FallbackCPL(nn.Module):
        def __init__(
            self,
            in_features,
            out_features,
            bias=False,
            gather_output=True,
            dtype=None,
            tp_group=None,
            **kwargs,
        ):
            super().__init__()
            self.weight = nn.Parameter(
                torch.empty(out_features, in_features, dtype=dtype)
            )
            self.bias = None
            self.gather_output = gather_output
            self.tp_group = tp_group

        def forward(self, x):
            return F.linear(x, self.weight, self.bias)

    neuron_nn.ColumnParallelLinear = _FallbackCPL

    class _FallbackEmbedding(nn.Module):
        def __init__(
            self, vocab_size, embed_dim, dtype=None, tp_group=None, **kwargs
        ):
            super().__init__()
            self.weight = nn.Parameter(torch.empty(vocab_size, embed_dim, dtype=dtype))
            self.vocab_size_per_rank = vocab_size
            self.tp_size = 1

        def forward(self, input, scatter_tokens=False, rank=None):
            del scatter_tokens, rank
            return F.embedding(input.to(torch.long), self.weight)

    VocabDimShardedEmbedding = _FallbackEmbedding  # type: ignore[assignment]

    class Sampler:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            raise RuntimeError("Sampler requires vllm_neuron")

    class SafetensorsCheckpoint:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            raise RuntimeError("SafetensorsCheckpoint requires vllm_neuron")

    SafetensorsWeightLoader = FallbackWeightLoader  # type: ignore[assignment]

    def set_weight_loader(param, loader):  # noqa: ANN001
        setattr(param, "_glm_weight_loader", loader)

    def get_weight_loader(param):  # noqa: ANN001
        return getattr(param, "_glm_weight_loader", FallbackWeightLoader())

    def sharding_weight_loader(  # noqa: ANN001
        shard_dim, shard_size, num_shards, is_storage_transposed=False, pad_shard=False
    ):
        del num_shards, is_storage_transposed, pad_shard

        def transform(slices, rank):
            t = slices[0]
            start = rank * shard_size
            if shard_dim == 0:
                return t[start : start + shard_size]
            return t[:, start : start + shard_size]

        return FallbackWeightLoader(transform)


_NULL_BLOCK_ID = 0
_SLOT_CACHE_PREFIX = "slots."
_INDEXER_CACHE_PREFIX = "indexer."
_FP8_CACHE_DTYPES = tuple(
    getattr(torch, name)
    for name in ("float8_e4m3fn", "float8_e5m2")
    if hasattr(torch, name)
)
# TRN2 e4m3fn with inf: max finite is 240 (vllm_neuron.utils.dtype_utils).
_FP8_CLAMP_MAX = 240.0


def _slot_cache_name(slot: int) -> str:
    return f"{_SLOT_CACHE_PREFIX}{slot}.attn"


def _indexer_cache_name(physical_layer: int) -> str:
    return f"{_INDEXER_CACHE_PREFIX}{physical_layer}.keys"


# ---------------------------------------------------------------------------
# Parallel helpers
# ---------------------------------------------------------------------------


class _SingleTPGroup:
    world_size = 1
    rank_in_group = 0
    rank_in_group_tensor = None
    device_group = None

    def all_reduce(self, x):
        return x

    def all_gather(self, x, dim=0):
        return x


def _tp_info():
    if _HAS_VLLM_NEURON:
        try:
            from vllm.distributed.parallel_state import get_tp_group

            group = get_tp_group()
            return group, group.world_size, group.rank_in_group
        except Exception:
            pass
    group = _SingleTPGroup()
    return group, 1, 0


def _ep_info(tp_size: int, tp_rank: int):
    """Return ``(ep_degree, ep_rank, ep_tp_size, ep_tp_rank)`` for this rank."""
    if _HAS_VLLM_NEURON:
        try:
            from vllm_neuron.parallel.neuron_parallel_state import (
                get_neuron_ep_degree,
                get_neuron_ep_rank,
                get_neuron_ep_tp_group,
            )

            ep_degree = get_neuron_ep_degree()
            if ep_degree > 1:
                ep_tp_group = get_neuron_ep_tp_group()
                return (
                    ep_degree,
                    get_neuron_ep_rank(),
                    ep_tp_group.world_size,
                    ep_tp_group.rank_in_group,
                )
        except Exception:
            pass
    if tp_size == 1:
        return 1, 0, 1, 0
    # Without expert-parallel metadata, fall back to EP=TP only when the
    # runtime explicitly built that layout; otherwise keep TP-internal split.
    return 1, 0, tp_size, tp_rank


def _ep_rank_tensor(ep_degree: int, device: torch.device) -> torch.Tensor:
    if ep_degree <= 1:
        return torch.zeros(1, dtype=torch.int32, device=device)
    if _HAS_VLLM_NEURON:
        try:
            from vllm_neuron.parallel.neuron_parallel_state import get_neuron_ep_group

            return get_neuron_ep_group().rank_in_group_tensor.to(torch.int32)
        except Exception:
            pass
    return torch.zeros(1, dtype=torch.int32, device=device)


# ---------------------------------------------------------------------------
# Norms and RoPE (matching P1/P2 reference arithmetic)
# ---------------------------------------------------------------------------


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.empty(dim, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        out = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (out * self.weight.float()).to(x.dtype)


def _loop_gate_rms_norm(x: torch.Tensor) -> torch.Tensor:
    """Weightless RMSNorm used before each loop damp gate.

    Matches ``F.rms_norm(x, (x.shape[-1],))`` with its default
    ``eps = torch.finfo(x.dtype).eps``, written from primitives so the Neuron
    compiler does not need an RMSNorm lowering.
    """
    eps = torch.finfo(x.dtype).eps
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


def build_mrope_cos_sin(
    positions: torch.Tensor,
    *,
    rope_dim: int,
    theta: float,
    mrope_section: list[int],
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = positions.device
    inv_freq = 1.0 / (
        theta
        ** (
            torch.arange(0, rope_dim, 2, dtype=torch.float32, device=device)
            / rope_dim
        )
    )
    if positions.ndim == 2 and positions.shape[0] == 3:
        axes = torch.tensor(
            build_mrope_axis_map(mrope_section), dtype=torch.long, device=device
        )
        angles = positions[axes].transpose(0, 1).to(torch.float32) * inv_freq.unsqueeze(0)
    else:
        angles = positions.to(torch.float32).unsqueeze(-1) * inv_freq.unsqueeze(0)
    return angles.cos().to(dtype), angles.sin().to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    cos = cos.to(x.dtype)
    sin = sin.to(x.dtype)
    shape = [cos.shape[0]] + [1] * (x.ndim - 2) + [cos.shape[-1]]
    c = cos.reshape(shape)
    s = sin.reshape(shape)
    left = x[..., ::2]
    right = x[..., 1::2]
    return torch.cat((left * c - right * s, right * c + left * s), dim=-1)


# ---------------------------------------------------------------------------
# Paged KV cache helpers (same contract as DeepSeek-V4 contrib)
# ---------------------------------------------------------------------------


def _write_cache(cache: torch.Tensor, values: torch.Tensor, meta: dict) -> None:
    block_size = meta["block_size"]
    blocks, offsets = paged_slot_indices(
        meta["slot_mapping"], block_size, cache.shape[0]
    )
    heads = torch.zeros_like(blocks)
    if cache.dtype in _FP8_CACHE_DTYPES:
        # Static unit-scale FP8 KV cache: clamp to the TRN2 e4m3 finite range
        # before the cast. Write through a uint8 view: float8 index_put_ is not
        # implemented on CPU torch. Read paths cast back to the model dtype.
        stored = (
            values.float()
            .clamp(-_FP8_CLAMP_MAX, _FP8_CLAMP_MAX)
            .to(cache.dtype)
            .contiguous()
        )
        if not cache.is_cpu:
            # Device float8 index_put_ (same op as dense FP8 contrib caches).
            cache.index_put_((blocks, heads, offsets), stored)
            return
        width = cache.shape[-1]
        slots = blocks * block_size + offsets
        flat_idx = (
            slots[:, None] * width + torch.arange(width, device=values.device)[None, :]
        ).reshape(-1)
        cache.view(torch.uint8).view(-1)[flat_idx] = stored.view(torch.uint8).reshape(-1)
    else:
        cache.index_put_(
            (blocks, heads, offsets),
            values.to(cache.dtype),
        )


def _safe_block_table(cache: torch.Tensor, block_table: torch.Tensor) -> torch.Tensor:
    """Clamp block ids to the cache's block range.

    Runner block tables pad unused/trimmed slots with ``-1``. Negative ids are
    valid for eager advanced indexing (wrap to the last block) but become
    out-of-range indices in the lowered ``index_select`` / indirect DMA and
    wedge the NEFF queue (``nrta status=1006``). Clamped cells are masked by
    the request/causal masks.
    """
    num_blocks = cache.shape[0]
    return block_table.to(torch.long).clamp(0, max(num_blocks - 1, 0))


def _gather_cache(cache: torch.Tensor, block_table: torch.Tensor) -> torch.Tensor:
    b, nb = block_table.shape
    block_size = cache.shape[2]
    width = cache.shape[-1]
    blocks = _safe_block_table(cache, block_table)
    row_ids = (
        blocks.unsqueeze(-1) * block_size
        + torch.arange(block_size, device=blocks.device).view(1, 1, block_size)
    ).reshape(-1)
    cache_rows = cache.reshape(cache.shape[0] * cache.shape[1] * block_size, width)
    if cache.dtype in _FP8_CACHE_DTYPES:
        rows = cache_rows.view(torch.uint8)
        return rows.index_select(0, row_ids).reshape(
            b, nb * block_size, width
        ).view(cache.dtype)
    return cache_rows.index_select(0, row_ids).reshape(b, nb * block_size, width)


def token_request_map(meta: dict, num_tokens: int, num_blocks: int) -> torch.Tensor:
    slots = meta["slot_mapping"].to(torch.int64)
    block_table = meta["block_table_tensor"].to(torch.int64)
    blocks, _ = paged_slot_indices(slots, meta["block_size"], num_blocks)
    valid = blocks != _NULL_BLOCK_ID
    hit = (block_table.unsqueeze(0) == blocks.view(num_tokens, 1, 1)).any(dim=-1)
    return hit & valid.unsqueeze(1)


def _sparse_context_mask(
    topk_indices: torch.Tensor, num_tokens: int, num_cells: int
) -> torch.Tensor:
    """Build a ``[T, B*S]`` selected-key mask from indexer column indices.

    Invalid entries (negative or outside ``B*S``) are ignored; the caller
    intersects the result with its causal/request mask.
    """
    valid = (topk_indices >= 0) & (topk_indices < num_cells)
    sentinel = torch.full_like(topk_indices, num_cells)
    safe = torch.where(valid, topk_indices, sentinel).long()
    padded = torch.zeros(
        num_tokens,
        num_cells + 1,
        dtype=torch.float32,
        device=topk_indices.device,
    )
    padded.scatter_(1, safe, valid.to(torch.float32))
    return padded[:, :num_cells] > 0


_INDEXER_CHUNK_TOKENS = 1024
#: Bound the static chunk-loop trip count for compiled graphs (long-context
#: decode scans the whole paged context in at most this many chunks).
_INDEXER_MAX_CHUNKS = 8
#: Cap the float32 score elements ``heads * T * B * chunk_tokens`` per chunk
#: (~64 MiB) so growing the chunk for long contexts stays within HBM.
_INDEXER_CHUNK_SCORE_BUDGET = 16 * 1024 * 1024


def _prefer_sparse_context(sparse_rows: int, dense_rows: int) -> bool:
    """Use gathered sparse attention when fewer rows are gathered than dense."""
    return sparse_rows <= dense_rows


def _indexer_chunk_blocks(
    nb: int, block_size: int, num_tokens: int, batch: int, heads: int
) -> int:
    """Pick the block-table chunk width for the indexer scan.

    Keeps at least ``_INDEXER_CHUNK_TOKENS`` tokens per chunk. For long
    contexts the chunk grows (bounded by the per-chunk score budget) so
    decode completes the scan in at most ``_INDEXER_MAX_CHUNKS`` static loop
    iterations.
    """
    min_blocks = max(1, _INDEXER_CHUNK_TOKENS // block_size)
    target = max(1, -(-nb // _INDEXER_MAX_CHUNKS))
    budget_tokens = _INDEXER_CHUNK_SCORE_BUDGET // max(
        num_tokens * batch * heads, 1
    )
    budget_blocks = max(1, budget_tokens // block_size)
    return max(min_blocks, min(target, budget_blocks))


def _gather_selected_bank(
    cache: torch.Tensor, block_table: torch.Tensor, cells: torch.Tensor
) -> torch.Tensor:
    """Gather only the selected paged bank rows for flattened ``[B*S]`` cells.

    ``cells`` has shape ``[T, K]`` of global context cells (request * S +
    context position). Returns ``[T, K, latent_width]``. Out-of-range cells
    are clamped to a valid slot; callers mask them separately.
    """
    b_layout, nb = block_table.shape
    block_size = cache.shape[2]
    width = cache.shape[-1]
    s = nb * block_size
    total = b_layout * s
    safe = cells.to(torch.long).clamp(0, max(total - 1, 0))
    req_idx = safe // s
    ctx_pos = safe % s
    # Leading-dim index_select on flat cache rows keeps this lowering to the
    # compact gather op (no multi-index advanced indexing).
    table = _safe_block_table(cache, block_table).reshape(-1)
    block_ids = table.index_select(
        0, (req_idx * nb + ctx_pos // block_size).reshape(-1)
    ).reshape_as(ctx_pos)
    offsets = ctx_pos % block_size
    row_ids = (block_ids * block_size + offsets).reshape(-1)
    cache_rows = cache.reshape(cache.shape[0] * cache.shape[1] * block_size, width)
    if cache.dtype in _FP8_CACHE_DTYPES:
        # Byte gather for FP8 (CPU torch has no float8 index_select; the view
        # is also the simplest graph op for the device compiler).
        rows = cache_rows.view(torch.uint8)
        return rows.index_select(0, row_ids).reshape(
            *ctx_pos.shape, width
        ).view(cache.dtype)
    return cache_rows.index_select(0, row_ids).reshape(*ctx_pos.shape, width)


def _gather_window_bank(
    cache: torch.Tensor,
    block_table: torch.Tensor,
    req_idx: torch.Tensor,
    positions: torch.Tensor,
    window: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather each token's causal local window from its own request cache."""
    block_size = cache.shape[2]
    width = cache.shape[-1]
    nb = block_table.shape[1]
    s = nb * block_size
    offsets = torch.arange(1 - window, 1, device=positions.device)
    win_pos = positions.to(torch.int64).unsqueeze(1) + offsets.unsqueeze(0)
    valid = (win_pos >= 0) & (win_pos < s)
    safe = win_pos.clamp(0, s - 1)
    table = _safe_block_table(cache, block_table).reshape(-1)
    req = req_idx.to(torch.long).unsqueeze(1)
    block_ids = table.index_select(
        0, (req * nb + safe // block_size).reshape(-1)
    ).reshape_as(safe)
    offsets_in_block = safe % block_size
    row_ids = (block_ids * block_size + offsets_in_block).reshape(-1)
    cache_rows = cache.reshape(cache.shape[0] * cache.shape[1] * block_size, width)
    if cache.dtype in _FP8_CACHE_DTYPES:
        rows = cache_rows.view(torch.uint8)
        bank = rows.index_select(0, row_ids).reshape(
            *safe.shape, width
        ).view(cache.dtype)
    else:
        bank = cache_rows.index_select(0, row_ids).reshape(*safe.shape, width)
    return bank, win_pos, valid


def _hadamard_transform(x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    """Normalized Walsh-Hadamard transform on a power-of-two last axis."""
    width = x.shape[-1]
    values = x.float()
    stride = 1
    while stride < width:
        left, right = values.reshape(
            *values.shape[:-1], -1, 2, stride
        ).unbind(-2)
        values = torch.stack((left + right, left - right), dim=-2).reshape_as(
            values
        )
        stride *= 2
    return values * (width**-0.5) * scale


def _rotate_projected(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rope_dim: int,
    head_dim: int,
) -> torch.Tensor:
    rot = x[..., :rope_dim]
    plain = x[..., rope_dim:]
    rotated = torch.cat((apply_rope(rot, cos, sin), plain), dim=-1)
    return _hadamard_transform(rotated, scale=head_dim**-0.5).to(rotated.dtype)


# ---------------------------------------------------------------------------
# Small parameter modules
# ---------------------------------------------------------------------------


class _Weight(nn.Module):
    def __init__(self, out_features: int, in_features: int, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty(out_features, in_features, dtype=dtype)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight)


class _LoopGate(nn.Module):
    def __init__(self, hidden_size: int, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(1, hidden_size, dtype=dtype))
        self.bias = nn.Parameter(torch.empty(1, dtype=dtype))


class _Router(nn.Module):
    def __init__(
        self,
        n_experts: int,
        hidden_size: int,
        dtype: torch.dtype,
        world_size: int = 1,
    ):
        super().__init__()
        if hidden_size % world_size:
            raise ValueError(
                f"Hidden size {hidden_size} is not divisible by TP {world_size}"
            )
        self.cols_per_rank = hidden_size // world_size
        self.weight = nn.Parameter(
            torch.empty(n_experts, self.cols_per_rank, dtype=dtype)
        )
        self.e_score_correction_bias = nn.Parameter(
            torch.empty(n_experts, dtype=torch.float32)
        )


class GlmLoopNeuronDenseMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        world_size: int,
        dtype: torch.dtype,
    ):
        super().__init__()
        if intermediate_size % world_size:
            raise ValueError(
                f"MLP intermediate size {intermediate_size} is not divisible by "
                f"TP {world_size}"
            )
        self.world_size = world_size
        self.local_inter = intermediate_size // world_size
        self.gate_proj = _Weight(self.local_inter, hidden_size, dtype)
        self.up_proj = _Weight(self.local_inter, hidden_size, dtype)
        self.down_proj = _Weight(hidden_size, self.local_inter, dtype)
        li = self.local_inter
        set_weight_loader(
            self.gate_proj.weight,
            dequant_loader(dtype, rows_fn=lambda r: (r * li, (r + 1) * li)),
        )
        set_weight_loader(
            self.up_proj.weight,
            dequant_loader(dtype, rows_fn=lambda r: (r * li, (r + 1) * li)),
        )
        set_weight_loader(
            self.down_proj.weight,
            dequant_loader(dtype, cols_fn=lambda r: (r * li, (r + 1) * li)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = F.linear(x, self.gate_proj.weight)
        up = F.linear(x, self.up_proj.weight)
        return F.linear(F.silu(gate) * up, self.down_proj.weight)


class GlmLoopNeuronMoE(nn.Module):
    def __init__(
        self,
        config: GlmLoopTextConfig,
        *,
        tp_group,
        world_size: int,
        tp_rank: int,
        ep_degree: int,
        ep_rank: int,
        ep_tp_size: int,
        ep_tp_rank: int,
        dtype: torch.dtype,
    ):
        super().__init__()
        self.config = config
        self.dtype = dtype
        self.tp_group = tp_group
        self.world_size = world_size
        self.tp_rank = tp_rank
        self.n_experts = config.n_routed_experts
        self.top_k = config.num_experts_per_tok
        self.scaling = float(config.routed_scaling_factor)
        hidden = config.hidden_size
        if self.n_experts % ep_degree:
            raise ValueError(
                f"EP degree {ep_degree} does not divide {self.n_experts} experts"
            )
        if config.moe_intermediate_size % ep_tp_size:
            raise ValueError(
                f"MoE intermediate size {config.moe_intermediate_size} is not "
                f"divisible by the TP degree {ep_tp_size} of an EP partition"
            )
        self.ep_degree = ep_degree
        self.num_local = self.n_experts // ep_degree
        self.local_experts = list(
            range(ep_rank * self.num_local, (ep_rank + 1) * self.num_local)
        )
        self.expert_inter = config.moe_intermediate_size // ep_tp_size
        self._expert_rows = (
            ep_tp_rank * self.expert_inter,
            (ep_tp_rank + 1) * self.expert_inter,
        )
        self._expert_cols = self._expert_rows

        self.gate = _Router(self.n_experts, hidden, dtype, world_size)
        rcols = self.gate.cols_per_rank
        set_weight_loader(
            self.gate.weight,
            dequant_loader(
                dtype, cols_fn=lambda r: (r * rcols, (r + 1) * rcols)
            ),
        )
        set_weight_loader(
            self.gate.e_score_correction_bias, plain_loader(torch.float32)
        )

        ei = self.expert_inter
        # Stored matmul-ready: gate/up are [L, H, I] and down is [L, I, H] so
        # the compiled graph multiplies the (small) activations against
        # contiguous expert weights without materializing per-layer transposed
        # weight copies in HBM.
        self.experts_gate = nn.Parameter(
            torch.empty(self.num_local, hidden, ei, dtype=dtype)
        )
        self.experts_up = nn.Parameter(
            torch.empty(self.num_local, hidden, ei, dtype=dtype)
        )
        self.experts_down = nn.Parameter(
            torch.empty(self.num_local, ei, hidden, dtype=dtype)
        )
        self._expert_with_scale = True
        self.set_expert_loaders(True)

        self.shared_experts = GlmLoopNeuronDenseMLP(
            hidden,
            config.moe_intermediate_size * config.n_shared_experts,
            world_size=world_size,
            dtype=dtype,
        )

    def set_expert_loaders(self, with_scale: bool) -> None:
        self._expert_with_scale = with_scale
        rows = self._expert_rows
        cols = self._expert_cols
        set_weight_loader(
            self.experts_gate,
            stacked_dequant_loader(
                self.dtype,
                rows_fn=lambda r: rows,
                with_scale=with_scale,
                transpose_last2=True,
            ),
        )
        set_weight_loader(
            self.experts_up,
            stacked_dequant_loader(
                self.dtype,
                rows_fn=lambda r: rows,
                with_scale=with_scale,
                transpose_last2=True,
            ),
        )
        set_weight_loader(
            self.experts_down,
            stacked_dequant_loader(
                self.dtype,
                cols_fn=lambda r: cols,
                with_scale=with_scale,
                transpose_last2=True,
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.shape[0]
        if self.world_size > 1:
            c0 = self.tp_rank * self.gate.cols_per_rank
            c1 = c0 + self.gate.cols_per_rank
            partial = F.linear(x[:, c0:c1], self.gate.weight).float()
            logits = self.tp_group.all_reduce(partial)
        else:
            logits = F.linear(x, self.gate.weight).float()
        scores = torch.sigmoid(logits)
        choice = scores + self.gate.e_score_correction_bias.float()
        k = min(self.top_k, self.n_experts)
        indices = torch.topk(choice, k, dim=-1, sorted=False).indices
        weights = scores.gather(1, indices)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        weights = weights * self.scaling

        dense = torch.zeros(
            t, self.n_experts, dtype=torch.float32, device=x.device
        )
        dense = dense.scatter_add(1, indices, weights)
        ep_rank = _ep_rank_tensor(self.ep_degree, x.device).to(torch.long)
        local_ids = ep_rank * self.num_local + torch.arange(
            self.num_local, device=x.device
        )
        local_weights = dense.index_select(1, local_ids)  # [T, L]

        # Explicit batched matmuls over the contiguous stored weight layouts:
        # x [T, H] -> [L, T, H], gate/up [L, H, I] -> [L, T, I],
        # act [L, T, I] @ down [L, I, H] -> [L, T, H] -> [T, L, H].
        x_exp = x.unsqueeze(0).expand(self.num_local, t, x.shape[-1])
        gate = torch.matmul(x_exp, self.experts_gate).float()
        up = torch.matmul(x_exp, self.experts_up).float()
        act = (F.silu(gate) * up).to(x.dtype)
        down = torch.matmul(act, self.experts_down).float().permute(1, 0, 2)
        routed = (down * local_weights.unsqueeze(-1)).sum(dim=1)
        shared = self.shared_experts(x).float()
        return routed + shared


class _LayerNorm(nn.Module):
    def __init__(self, dim: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.empty(dim, dtype=dtype))
        self.bias = nn.Parameter(torch.empty(dim, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(
            x.float(),
            (x.shape[-1],),
            self.weight.float(),
            self.bias.float(),
            self.eps,
        ).to(x.dtype)


class GlmLoopNeuronIndexer(nn.Module):
    """DSA Lightning indexer for one full-indexer physical layer."""

    def __init__(
        self,
        config: GlmLoopTextConfig,
        dtype: torch.dtype,
        *,
        tp_group,
        world_size: int,
        rank: int,
    ):
        super().__init__()
        self.config = config
        self.tp_group = tp_group
        self.world_size = world_size
        self.rank = rank
        self.heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.rope_dim = config.qk_rope_head_dim
        self.topk = config.index_topk
        self.softmax_scale = float(self.head_dim**-0.5)
        if self.rope_dim > self.head_dim:
            raise ValueError(
                f"qk_rope_head_dim ({self.rope_dim}) must be <= index_head_dim "
                f"({self.head_dim})"
            )
        if config.q_lora_rank % world_size:
            raise ValueError(
                f"TP {world_size} does not divide q_lora_rank {config.q_lora_rank}"
            )
        self.hidden_cols = config.hidden_size // world_size
        self.q_cols = config.q_lora_rank // world_size
        if config.q_lora_rank >= 32 and self.q_cols % 32:
            raise ValueError(
                "Indexer q_lora_rank shard "
                f"{self.q_cols} is not aligned to the 32-column MXFP8 block"
            )
        if config.hidden_size >= 32 and self.hidden_cols % 32:
            raise ValueError(
                "Indexer hidden-size shard "
                f"{self.hidden_cols} is not aligned to the 32-column MXFP8 block"
            )
        self.wq_b = _Weight(self.heads * self.head_dim, self.q_cols, dtype)
        self.wk = _Weight(self.head_dim, self.hidden_cols, dtype)
        self.k_norm = _LayerNorm(self.head_dim, 1e-6, dtype)
        self.weights_proj = _Weight(self.heads, self.hidden_cols, dtype)
        q_cols = self.q_cols
        hidden_cols = self.hidden_cols
        set_weight_loader(
            self.wq_b.weight,
            dequant_loader(
                dtype, cols_fn=lambda r: (r * q_cols, (r + 1) * q_cols)
            ),
        )
        set_weight_loader(
            self.wk.weight,
            dequant_loader(
                dtype,
                cols_fn=lambda r: (r * hidden_cols, (r + 1) * hidden_cols),
            ),
        )
        set_weight_loader(self.k_norm.weight, plain_loader(dtype))
        set_weight_loader(self.k_norm.bias, plain_loader(dtype))
        set_weight_loader(
            self.weights_proj.weight,
            plain_loader(
                dtype,
                cols_fn=lambda r: (r * hidden_cols, (r + 1) * hidden_cols),
            ),
        )

    def forward(
        self,
        x: torch.Tensor,
        q_resid: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        positions: torch.Tensor,
        meta: dict,
        cache: torch.Tensor,
    ) -> torch.Tensor:
        t = x.shape[0]
        dtype = x.dtype
        if self.world_size > 1:
            q0 = self.rank * self.q_cols
            q1 = q0 + self.q_cols
            partial = F.linear(q_resid[:, q0:q1], self.wq_b.weight)
            q = self.tp_group.all_reduce(partial.float()).to(dtype)
        else:
            q = F.linear(q_resid, self.wq_b.weight)
        q = q.view(t, self.heads, self.head_dim)
        q = _rotate_projected(q, cos, sin, self.rope_dim, self.head_dim)

        if self.world_size > 1:
            c0 = self.rank * self.hidden_cols
            c1 = c0 + self.hidden_cols
            partial = F.linear(x[:, c0:c1], self.wk.weight)
            k = self.tp_group.all_reduce(partial.float()).to(dtype)
        else:
            k = F.linear(x, self.wk.weight)
        k = self.k_norm(k)
        k = _rotate_projected(k, cos, sin, self.rope_dim, self.head_dim)
        _write_cache(cache, k, meta)

        block_table = meta["block_table_tensor"].to(torch.long)
        b, nb = block_table.shape
        block_size = cache.shape[2]
        s = nb * block_size
        total_cells = b * s
        token_req = token_request_map(meta, t, cache.shape[0])
        pos = positions.to(torch.int64)

        q_by_head = q.float().permute(1, 0, 2)  # [H, T, D]
        if self.world_size > 1:
            c0 = self.rank * self.hidden_cols
            c1 = c0 + self.hidden_cols
            partial = F.linear(
                x[:, c0:c1].float(), self.weights_proj.weight.float()
            )
            weights = self.tp_group.all_reduce(partial) * (self.heads**-0.5)
        else:
            weights = F.linear(
                x.float(), self.weights_proj.weight.float()
            ) * (self.heads**-0.5)  # [T, H] fp32
        w_by_head = weights.float().permute(1, 0).unsqueeze(-1)  # [H, T, 1]

        k_sel = min(self.topk, total_cells)
        run_vals = torch.full(
            (t, k_sel), float("-inf"), dtype=torch.float32, device=x.device
        )
        run_idx = torch.full((t, k_sel), -1, dtype=torch.long, device=x.device)
        chunk_blocks = _indexer_chunk_blocks(
            nb, block_size, t, b, self.heads
        )
        p = pos.view(t, 1, 1)
        req = token_req.unsqueeze(-1)
        req_ids = torch.arange(b, device=x.device)

        # Stream paged context in block chunks and merge running top-k, so the
        # full [T, H, B*S] score tensor and [B, S, D] key gather are never built.
        for block_start in range(0, nb, chunk_blocks):
            block_end = min(nb, block_start + chunk_blocks)
            chunk_nb = block_end - block_start
            chunk_len = chunk_nb * block_size
            blocks = _safe_block_table(
                cache, block_table[:, block_start:block_end]
            )
            if cache.dtype in _FP8_CACHE_DTYPES:
                k_chunk = (
                    cache.view(torch.uint8)[blocks]
                    .view(cache.dtype)
                    .reshape(b, chunk_len, self.head_dim)
                )
            else:
                k_chunk = cache[blocks].reshape(b, chunk_len, self.head_dim)
            k_flat = k_chunk.reshape(b * chunk_len, self.head_dim).float()
            per_head = torch.matmul(q_by_head, k_flat.transpose(0, 1))
            per_head = torch.relu(per_head * self.softmax_scale)
            scores_chunk = (per_head * w_by_head).sum(dim=0)  # [T, B*chunk]
            c_start = block_start * block_size
            ctx_chunk = torch.arange(
                c_start, c_start + chunk_len, device=x.device
            )
            causal = (req & (ctx_chunk.view(1, 1, chunk_len) <= p)).reshape(
                t, b * chunk_len
            )
            scores_chunk = torch.where(
                causal,
                scores_chunk,
                torch.full_like(scores_chunk, float("-inf")),
            )
            global_idx = (req_ids[:, None] * s + ctx_chunk[None, :]).reshape(-1)
            combined_vals = torch.cat((run_vals, scores_chunk), dim=1)
            combined_idx = torch.cat(
                (run_idx, global_idx.unsqueeze(0).expand(t, -1)), dim=1
            )
            # Merge the running top-k with this chunk without sort/argsort so
            # the whole scan lowers to Neuron topk/compare/cumsum/scatter ops.
            # ``combined_idx`` is ascending per row (previous chunks hold only
            # smaller cells, the current chunk appends ascending cells), so
            # breaking threshold ties by column order prefers the lower cell.
            top_vals, _ = torch.topk(
                combined_vals, k_sel, dim=1, sorted=False
            )
            threshold = top_vals.amin(dim=1, keepdim=True)
            greater = combined_vals > threshold
            equal = combined_vals == threshold
            need = k_sel - greater.sum(dim=1, keepdim=True).to(torch.float32)
            equal_rank = torch.cumsum(equal.to(torch.float32), dim=1)
            selected = greater | (equal & (equal_rank <= need))
            rank = torch.cumsum(selected.to(torch.float32), dim=1) - 1
            out_pos = torch.where(
                selected, rank, torch.full_like(rank, float(k_sel))
            ).to(torch.long)
            buf_vals = torch.full(
                (t, k_sel + 1),
                float("-inf"),
                dtype=torch.float32,
                device=x.device,
            )
            buf_idx = torch.full(
                (t, k_sel + 1), -1, dtype=torch.long, device=x.device
            )
            buf_vals.scatter_(1, out_pos, combined_vals)
            buf_idx.scatter_(1, out_pos, combined_idx)
            run_vals = buf_vals[:, :k_sel]
            run_idx = buf_idx[:, :k_sel]
        return run_idx.to(torch.long)

class GlmLoopNeuronMLA(nn.Module):
    def __init__(
        self,
        config: GlmLoopTextConfig,
        layer_index: int,
        *,
        tp_group,
        world_size: int,
        rank: int,
        dtype: torch.dtype,
    ):
        super().__init__()
        self.config = config
        self.layer_index = layer_index
        self.tp_group = tp_group
        self.world_size = world_size
        self.rank = rank
        self.hidden = config.hidden_size
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.qk_nope = config.qk_nope_head_dim
        self.qk_rope = config.qk_rope_head_dim
        self.qk_head = config.qk_head_dim
        self.v_head = config.v_head_dim
        self.scaling = float(config.qk_head_dim**-0.5)
        if config.num_attention_heads % world_size:
            raise ValueError(
                f"TP {world_size} does not divide {config.num_attention_heads} heads"
            )
        if config.hidden_size % world_size:
            raise ValueError(
                f"TP {world_size} does not divide hidden size {config.hidden_size}"
            )
        self.heads = config.num_attention_heads // world_size
        self.cols_per_rank = config.hidden_size // world_size
        if self.hidden >= 32 and self.cols_per_rank % 32:
            raise ValueError(
                f"Column TP shard {self.cols_per_rank} of hidden size "
                f"{self.hidden} is not aligned to the 32-column MXFP8 block"
            )

        qkv_rows = self.q_lora_rank + self.kv_lora_rank + self.qk_rope
        self.qkv_a = _Weight(qkv_rows, self.cols_per_rank, dtype)
        self.q_a_layernorm = RMSNorm(self.q_lora_rank, config.rms_norm_eps, dtype)
        self.q_b_proj = _Weight(self.heads * self.qk_head, self.q_lora_rank, dtype)
        self.kv_a_layernorm = RMSNorm(self.kv_lora_rank, config.rms_norm_eps, dtype)
        self.kv_b_proj = _Weight(
            self.heads * (self.qk_nope + self.v_head), self.kv_lora_rank, dtype
        )
        self.o_proj = _Weight(self.hidden, self.heads * self.v_head, dtype)
        self.indexer: GlmLoopNeuronIndexer | None = (
            GlmLoopNeuronIndexer(
                config,
                dtype,
                tp_group=tp_group,
                world_size=world_size,
                rank=rank,
            )
            if config.has_indexer(layer_index)
            else None
        )

        cpr = self.cols_per_rank
        set_weight_loader(
            self.qkv_a.weight,
            qkv_a_loader(dtype, cols_fn=lambda r: (r * cpr, (r + 1) * cpr)),
        )
        set_weight_loader(self.q_a_layernorm.weight, plain_loader(dtype))
        set_weight_loader(self.kv_a_layernorm.weight, plain_loader(dtype))
        qb_rows = self.heads * self.qk_head
        set_weight_loader(
            self.q_b_proj.weight,
            dequant_loader(dtype, rows_fn=lambda r: (r * qb_rows, (r + 1) * qb_rows)),
        )
        kvb_rows = self.heads * (self.qk_nope + self.v_head)
        set_weight_loader(
            self.kv_b_proj.weight,
            dequant_loader(
                dtype, rows_fn=lambda r: (r * kvb_rows, (r + 1) * kvb_rows)
            ),
        )
        o_cols = self.heads * self.v_head
        set_weight_loader(
            self.o_proj.weight,
            dequant_loader(dtype, cols_fn=lambda r: (r * o_cols, (r + 1) * o_cols)),
        )

    def _absorbed_sparse_attention(
        self,
        q_nope: torch.Tensor,
        q_rot: torch.Tensor,
        bank: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Per-token sparse MLA attention in the absorbed latent form.

        ``q_nope`` is ``[T, H, qk_nope]``; ``q_rot`` ``[T, H, qk_rope]``;
        ``bank`` ``[T, K, kv_lora_rank + qk_rope]``; ``mask`` ``[T, K]``.
        Folds ``kv_b_proj``'s k side into the query and its v side onto the
        output, so the gathered latent rows are never expanded per token
        through ``kv_b_proj``. Uses 3D batched matmuls and a static head loop
        (one matmul at TP64 where each rank holds one head).
        """
        t = q_nope.shape[0]
        # Zero rows masked out for this token: they can be uninitialized cache
        # cells (NaN); probs=0 times NaN would poison the latent output.
        bank = torch.where(mask.unsqueeze(-1), bank, torch.zeros_like(bank))
        latent = bank[..., : self.kv_lora_rank]
        rot = bank[..., self.kv_lora_rank :]
        w = self.kv_b_proj.weight.view(
            self.heads, self.qk_nope + self.v_head, self.kv_lora_rank
        )
        w_kc = w[:, : self.qk_nope, :]
        w_vc = w[:, self.qk_nope :, :]
        q_latent = torch.matmul(
            q_nope.permute(1, 0, 2), w_kc
        ).permute(1, 0, 2)  # [T, H, kv_lora]
        latent_f = latent.float()
        rot_f = rot.float()
        scores = torch.matmul(
            latent_f, q_latent.float().transpose(1, 2)
        ).transpose(1, 2)  # [T, H, K]
        scores = scores + torch.matmul(
            rot_f, q_rot.float().transpose(1, 2)
        ).transpose(1, 2)
        scores = scores * self.scaling
        scores = torch.where(
            mask.unsqueeze(1), scores, torch.full_like(scores, float("-inf"))
        )
        probs = torch.softmax(scores, dim=-1)  # [T, H, K]
        if self.heads == 1:
            latent_out = torch.matmul(probs, latent_f).to(q_nope.dtype)
            attn = torch.matmul(
                latent_out, w_vc[0].to(q_nope.dtype).transpose(0, 1)
            )  # [T, 1, v_head]
        else:
            outs = []
            for h in range(self.heads):
                probs_h = probs[:, h : h + 1, :]
                latent_out_h = torch.matmul(probs_h, latent_f).to(q_nope.dtype)
                outs.append(
                    torch.matmul(
                        latent_out_h, w_vc[h].to(q_nope.dtype).transpose(0, 1)
                    )
                )
            attn = torch.cat(outs, dim=1)
        return attn.reshape(t, self.heads * self.v_head)

    def _absorbed_dense_attention(
        self,
        q_nope: torch.Tensor,
        q_rot: torch.Tensor,
        bank_flat: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Absorbed MLA attention over a shared context bank.

        ``bank_flat`` is ``[K, kv_lora_rank + qk_rope]`` shared by every
        token; ``mask`` is ``[T, K]`` (selected + causal). Used when the dense
        context has fewer cells than ``T * k_sel`` gathered rows (prefill and
        short contexts), with 2D matmuls per head (one head at TP64).
        """
        t = q_nope.shape[0]
        # Null out rows masked for every token (uninitialized/padded cache
        # cells may hold NaN; zero times NaN would poison probs @ latent).
        valid_any = mask.to(torch.float32).sum(dim=0) > 0.0
        bank_flat = torch.where(
            valid_any.unsqueeze(-1), bank_flat, torch.zeros_like(bank_flat)
        )
        latent_f = bank_flat[..., : self.kv_lora_rank].float()
        rot_f = bank_flat[..., self.kv_lora_rank :].float()
        latent_t = latent_f.transpose(0, 1)
        rot_t = rot_f.transpose(0, 1)
        w = self.kv_b_proj.weight.view(
            self.heads, self.qk_nope + self.v_head, self.kv_lora_rank
        )
        w_kc = w[:, : self.qk_nope, :]
        w_vc = w[:, self.qk_nope :, :]
        outs = []
        for h in range(self.heads):
            q_latent_h = torch.matmul(q_nope[:, h, :], w_kc[h])
            scores_h = torch.matmul(q_latent_h.float(), latent_t)
            scores_h = scores_h + torch.matmul(
                q_rot[:, h, :].float(), rot_t
            )
            scores_h = scores_h * self.scaling
            scores_h = torch.where(
                mask, scores_h, torch.full_like(scores_h, float("-inf"))
            )
            probs_h = torch.softmax(scores_h, dim=-1)
            latent_out_h = torch.matmul(probs_h, latent_f).to(q_nope.dtype)
            outs.append(
                torch.matmul(
                    latent_out_h, w_vc[h].to(q_nope.dtype).transpose(0, 1)
                ).unsqueeze(1)
            )
        attn = torch.cat(outs, dim=1)
        return attn.reshape(t, self.heads * self.v_head)

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        meta: dict,
        cache: torch.Tensor,
        prefix_cache: torch.Tensor | None = None,
        prefix_meta: dict | None = None,
        loop_window: int | None = None,
        prev_topk: torch.Tensor | None = None,
        indexer_meta: dict | None = None,
        indexer_cache: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        t = x.shape[0]
        dtype = x.dtype
        if self.world_size > 1:
            c0 = self.rank * self.cols_per_rank
            c1 = c0 + self.cols_per_rank
            partial = F.linear(x[:, c0:c1], self.qkv_a.weight)
            proj = self.tp_group.all_reduce(partial.float()).to(dtype)
        else:
            proj = F.linear(x, self.qkv_a.weight)

        q_in = proj[:, : self.q_lora_rank]
        kv_in = proj[:, self.q_lora_rank :]
        q_resid = self.q_a_layernorm(q_in)
        if prefix_cache is not None:
            if prev_topk is None:
                raise ValueError(
                    "A GLM-5.4 loop repeat pass requires prev_topk from the "
                    "first cycle"
                )
            topk = prev_topk
        elif self.indexer is not None:
            if indexer_meta is None or indexer_cache is None:
                raise ValueError(
                    f"GLM-5.4 layer {self.layer_index} has an indexer but got no "
                    "indexer cache metadata"
                )
            topk = self.indexer(
                x,
                q_resid,
                cos,
                sin,
                positions,
                indexer_meta,
                indexer_cache,
            )
        elif prev_topk is not None:
            topk = prev_topk
        else:
            raise ValueError(
                f"GLM-5.4 layer {self.layer_index} has a shared indexer and "
                "requires prev_topk"
            )
        latent = self.kv_a_layernorm(kv_in[:, : self.kv_lora_rank])
        k_rot = apply_rope(kv_in[:, self.kv_lora_rank :], cos, sin)
        bank = torch.cat((latent, k_rot), dim=-1)

        q = F.linear(q_resid, self.q_b_proj.weight).view(
            t, self.heads, self.qk_head
        )
        q_nope, q_rot = q.split((self.qk_nope, self.qk_rope), dim=-1)
        q_rot = apply_rope(q_rot, cos, sin)

        _write_cache(cache, bank, meta)
        block_table = meta["block_table_tensor"].to(torch.long)
        b, nb = block_table.shape
        block_size = cache.shape[2]
        s_cur = nb * block_size
        token_req = token_request_map(meta, t, cache.shape[0])
        pos = positions.to(torch.int64)
        topk_long = topk.to(torch.long)
        total_cur = b * s_cur

        width = cache.shape[-1]
        p = pos.view(t, 1, 1)
        req = token_req.unsqueeze(-1)
        win = int(
            loop_window
            if loop_window is not None
            else self.config.loop_swa_window
        )
        k_sel = topk_long.shape[1]

        if prefix_cache is not None:
            pmeta = prefix_meta if prefix_meta is not None else meta
            pre_table = pmeta["block_table_tensor"].to(torch.long)
            if pre_table.shape[0] != b:
                raise ValueError(
                    "GLM-5.4 loop repeat prefix and current caches have different "
                    f"batch sizes ({pre_table.shape[0]} vs {b})"
                )
            s_pre = pre_table.shape[1] * prefix_cache.shape[2]
            total_pre = b * s_pre
            if _prefer_sparse_context(t * k_sel + t * win, b * (s_pre + s_cur)):
                bank_pre = _gather_selected_bank(
                    prefix_cache, pre_table, topk_long
                ).to(dtype)
                safe_pre = topk_long.clamp(0, total_pre - 1)
                b_pre = safe_pre // s_pre
                c_pre = safe_pre % s_pre
                req_match_pre = token_req.gather(1, b_pre)
                valid_pre = (topk_long >= 0) & (topk_long < total_pre)
                mask_pre = valid_pre & req_match_pre & (c_pre <= pos.unsqueeze(1))

                req_idx = token_req.to(torch.int64).argmax(dim=1)
                has_req = token_req.any(dim=1)
                bank_win, _, win_valid = _gather_window_bank(
                    cache, block_table, req_idx, pos, win
                )
                mask_win = win_valid & has_req.unsqueeze(1)
                bank = torch.cat((bank_pre, bank_win.to(dtype)), dim=1)
                mask = torch.cat((mask_pre, mask_win), dim=1)
                attn = self._absorbed_sparse_attention(q_nope, q_rot, bank, mask)
            else:
                pre_bank = _gather_cache(prefix_cache, pre_table).reshape(
                    total_pre, width
                ).to(dtype)
                cur_bank = _gather_cache(cache, block_table).reshape(
                    total_cur, width
                ).to(dtype)
                j_pre = torch.arange(s_pre, device=x.device).view(1, 1, s_pre)
                pre_causal = (req & (j_pre <= p)).reshape(t, total_pre)
                mask_pre = (
                    _sparse_context_mask(topk_long, t, total_pre) & pre_causal
                )
                j_cur = torch.arange(s_cur, device=x.device).view(1, 1, s_cur)
                mask_win = (
                    req & (j_cur <= p) & (j_cur >= p + 1 - win)
                ).reshape(t, total_cur)
                bank_flat = torch.cat((pre_bank, cur_bank), dim=0)
                mask_flat = torch.cat((mask_pre, mask_win), dim=1)
                attn = self._absorbed_dense_attention(
                    q_nope, q_rot, bank_flat, mask_flat
                )
        elif _prefer_sparse_context(t * k_sel, total_cur):
            bank = _gather_selected_bank(cache, block_table, topk_long).to(dtype)
            safe = topk_long.clamp(0, total_cur - 1)
            b_idx = safe // s_cur
            c_idx = safe % s_cur
            valid = (topk_long >= 0) & (topk_long < total_cur)
            req_match = token_req.gather(1, b_idx)
            mask = valid & req_match & (c_idx <= pos.unsqueeze(1))
            attn = self._absorbed_sparse_attention(q_nope, q_rot, bank, mask)
        else:
            bank_flat = _gather_cache(cache, block_table).reshape(
                total_cur, width
            ).to(dtype)
            j_cur = torch.arange(s_cur, device=x.device).view(1, 1, s_cur)
            causal = (req & (j_cur <= p)).reshape(t, total_cur)
            mask_flat = _sparse_context_mask(topk_long, t, total_cur) & causal
            attn = self._absorbed_dense_attention(
                q_nope, q_rot, bank_flat, mask_flat
            )
        return F.linear(attn, self.o_proj.weight), topk

class GlmLoopNeuronDecoderLayer(nn.Module):
    def __init__(
        self,
        config: GlmLoopTextConfig,
        layer_index: int,
        *,
        tp_group,
        world_size: int,
        tp_rank: int,
        ep_degree: int,
        ep_rank: int,
        ep_tp_size: int,
        ep_tp_rank: int,
        dtype: torch.dtype,
    ):
        super().__init__()
        self.config = config
        self.layer_index = layer_index
        self.tp_group = tp_group
        self.world_size = world_size
        self.tp_rank = tp_rank
        self.input_layernorm = RMSNorm(
            config.hidden_size, config.rms_norm_eps, dtype
        )
        self.self_attn = GlmLoopNeuronMLA(
            config,
            layer_index,
            tp_group=tp_group,
            world_size=world_size,
            rank=tp_rank,
            dtype=dtype,
        )
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, config.rms_norm_eps, dtype
        )
        set_weight_loader(self.input_layernorm.weight, plain_loader(dtype))
        set_weight_loader(
            self.post_attention_layernorm.weight, plain_loader(dtype)
        )
        if config.is_dense(layer_index):
            self.mlp = GlmLoopNeuronDenseMLP(
                config.hidden_size,
                config.intermediate_size,
                world_size=world_size,
                dtype=dtype,
            )
        else:
            self.mlp = GlmLoopNeuronMoE(
                config,
                tp_group=tp_group,
                world_size=world_size,
                tp_rank=tp_rank,
                ep_degree=ep_degree,
                ep_rank=ep_rank,
                ep_tp_size=ep_tp_size,
                ep_tp_rank=ep_tp_rank,
                dtype=dtype,
            )

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_metadata: dict,
        kv_caches: dict,
        slot: int,
        prefix_slot: int | None = None,
        loop_window: int | None = None,
        prev_topk: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cur_name = _slot_cache_name(slot)
        meta = attn_metadata[cur_name]
        cache = kv_caches[cur_name]
        if prefix_slot is not None:
            p_name = _slot_cache_name(prefix_slot)
            prefix_cache = kv_caches[p_name]
            prefix_meta = attn_metadata.get(p_name, meta)
        else:
            prefix_cache = None
            prefix_meta = None
        if self.self_attn.indexer is not None and prefix_slot is None:
            idx_name = _indexer_cache_name(self.layer_index)
            if idx_name not in kv_caches or idx_name not in attn_metadata:
                raise RuntimeError(
                    f"GLM-5.4 indexer cache for layer {self.layer_index} is not "
                    "initialized. Check that get_kv_spec lists it."
                )
            indexer_meta = attn_metadata[idx_name]
            indexer_cache = kv_caches[idx_name]
        else:
            indexer_meta = None
            indexer_cache = None
        attn_out, topk = self.self_attn(
            self.input_layernorm(x),
            positions,
            cos,
            sin,
            meta,
            cache,
            prefix_cache,
            prefix_meta,
            loop_window,
            prev_topk,
            indexer_meta,
            indexer_cache,
        )
        if self.world_size > 1:
            attn_out = self.tp_group.all_reduce(attn_out.float()).to(x.dtype)
        x = x + attn_out
        mlp_out = self.mlp(self.post_attention_layernorm(x))
        if self.world_size > 1:
            mlp_out = self.tp_group.all_reduce(mlp_out.float())
        x = x + mlp_out.to(x.dtype)
        return x, topk


class GlmLoopNeuronModel(nn.Module):
    def __init__(
        self,
        config: GlmLoopTextConfig,
        *,
        tp_group,
        world_size: int,
        tp_rank: int,
        ep_degree: int,
        ep_rank: int,
        ep_tp_size: int,
        ep_tp_rank: int,
        dtype: torch.dtype,
    ):
        super().__init__()
        self.config = config
        self.layout: GlmLoopLayout = config.layout
        self.tp_group = tp_group
        self.world_size = world_size
        self.dtype = dtype
        self.embed = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=dtype,
            tp_group=tp_group.device_group,
        )
        set_weight_loader(
            self.embed.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=config.vocab_size // world_size,
                num_shards=world_size,
                is_storage_transposed=False,
            ),
        )
        self.layers = nn.ModuleList(
            [
                GlmLoopNeuronDecoderLayer(
                    config,
                    i,
                    tp_group=tp_group,
                    world_size=world_size,
                    tp_rank=tp_rank,
                    ep_degree=ep_degree,
                    ep_rank=ep_rank,
                    ep_tp_size=ep_tp_size,
                    ep_tp_rank=ep_tp_rank,
                    dtype=dtype,
                )
                for i in range(config.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps, dtype)
        set_weight_loader(self.norm.weight, plain_loader(dtype))

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        *,
        attn_metadata: dict,
        kv_caches: dict,
        loop_gates: list,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        c = self.config
        layout = self.layout
        if rank is None:
            rank = getattr(self.tp_group, "rank_in_group_tensor", None)
        hidden = self.embed(input_ids, scatter_tokens=False, rank=rank)
        sections = (c.rope_parameters or {}).get("mrope_section")
        if not sections:
            raise ValueError("GLM-5.4 config lacks rope_parameters.mrope_section")
        cos, sin = build_mrope_cos_sin(
            positions,
            rope_dim=c.qk_rope_head_dim,
            theta=c.rope_theta,
            mrope_section=sections,
            dtype=hidden.dtype,
        )

        topk_carry = None
        loop_topk: list[torch.Tensor] = []
        for phys in range(layout.prelude_layers):
            slot = phys
            hidden, topk_carry = self.layers[phys](
                hidden,
                positions,
                cos,
                sin,
                attn_metadata,
                kv_caches,
                slot=slot,
                prev_topk=topk_carry,
            )

        for cycle in range(layout.cycles):
            cycle_input = hidden
            gate = loop_gates[cycle]
            normed = _loop_gate_rms_norm(cycle_input)
            if gate.weight.dtype != normed.dtype:
                normed = normed.to(gate.weight.dtype)
            beta = torch.sigmoid(
                F.linear(normed, gate.weight, gate.bias)
            ).to(cycle_input.dtype)
            if cycle == 0:
                loop_topk = []
            for offset in range(layout.loop_layers):
                phys = layout.prelude_layers + offset
                slot = layout.prelude_layers + cycle * layout.loop_layers + offset
                if cycle == 0:
                    hidden, selected = self.layers[phys](
                        hidden,
                        positions,
                        cos,
                        sin,
                        attn_metadata,
                        kv_caches,
                        slot=slot,
                        prev_topk=topk_carry,
                    )
                    loop_topk.append(selected)
                    topk_carry = selected
                else:
                    hidden, _ = self.layers[phys](
                        hidden,
                        positions,
                        cos,
                        sin,
                        attn_metadata,
                        kv_caches,
                        slot=slot,
                        prefix_slot=layout.prelude_layers + offset,
                        loop_window=c.loop_swa_window,
                        prev_topk=loop_topk[offset],
                    )
            hidden = cycle_input + beta * (hidden - cycle_input)

        first_coda_phys = layout.prelude_layers + layout.loop_layers
        for offset in range(layout.coda_layers):
            phys = first_coda_phys + offset
            slot = layout.first_coda_slot + offset
            hidden, topk_carry = self.layers[phys](
                hidden,
                positions,
                cos,
                sin,
                attn_metadata,
                kv_caches,
                slot=slot,
                prev_topk=topk_carry,
            )
        return self.norm(hidden)


class GlmLoopForCausalLM(nn.Module):
    """vLLM Neuron model for ``GlmLoopForConditionalGeneration`` (P3)."""

    is_text_generation_model = True
    supports_multimodal = False

    def __init__(
        self,
        config: GlmLoopTextConfig,
        *,
        tp_group=None,
        tp_size: int | None = None,
        tp_rank: int | None = None,
        ep_degree: int | None = None,
        ep_rank: int | None = None,
        ep_tp_size: int | None = None,
        ep_tp_rank: int | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.config = config
        self.dtype = dtype if dtype is not None else config.torch_dtype
        if tp_group is None:
            tp_group, resolved_size, resolved_rank = _tp_info()
        else:
            resolved_size = tp_group.world_size
            resolved_rank = tp_group.rank_in_group
        if tp_size is not None:
            resolved_size = tp_size
        if tp_rank is not None:
            resolved_rank = tp_rank
        self.tp_group = tp_group
        self.world_size = resolved_size
        self.rank = resolved_rank
        if ep_degree is None or ep_rank is None or ep_tp_size is None or ep_tp_rank is None:
            e_deg, e_rank, e_tp_size, e_tp_rank = _ep_info(
                self.world_size, self.rank
            )
            if ep_degree is None:
                ep_degree = e_deg
            if ep_rank is None:
                ep_rank = e_rank
            if ep_tp_size is None:
                ep_tp_size = e_tp_size
            if ep_tp_rank is None:
                ep_tp_rank = e_tp_rank
        self.ep_degree = ep_degree
        if self.world_size > 1 and self.ep_degree != self.world_size:
            raise ValueError(
                "GLM-5.4 Neuron requires --enable-expert-parallel at TP > 1 "
                f"(TP={self.world_size}, EP={self.ep_degree})"
            )

        self.model = GlmLoopNeuronModel(
            config,
            tp_group=tp_group,
            world_size=self.world_size,
            tp_rank=self.rank,
            ep_degree=ep_degree,
            ep_rank=ep_rank,
            ep_tp_size=ep_tp_size,
            ep_tp_rank=ep_tp_rank,
            dtype=self.dtype,
        )
        self._loop_gates = []
        for cycle in range(config.loop_cycles):
            gate = _LoopGate(config.hidden_size, self.dtype)
            set_weight_loader(gate.weight, plain_loader(self.dtype))
            set_weight_loader(gate.bias, plain_loader(self.dtype))
            name = f"loop_region_gate_1_{cycle}"
            setattr(self, name, gate)
            self._loop_gates.append(gate)

        self.on_device_sampling_config = (
            getattr(config.neuron_config, "on_device_sampling_config", None)
            if config.neuron_config is not None
            else None
        )
        self._gather_logits = bool(
            config.neuron_config is not None
            and getattr(config.neuron_config, "max_logprobs", 0) != 0
        )
        self.lm_head = neuron_nn.ColumnParallelLinear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
            dtype=self.dtype,
            gather_output=not self.on_device_sampling_config,
            tp_group=tp_group.device_group,
        )
        set_weight_loader(
            self.lm_head.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=config.vocab_size // self.world_size,
                num_shards=self.world_size,
                is_storage_transposed=False,
            ),
        )
        if self.on_device_sampling_config is not None:
            self.sampler = Sampler(
                self.on_device_sampling_config,
                process_group=tp_group.device_group,
            )
        self.kv_caches: dict[str, torch.Tensor] = {}

    @classmethod
    def from_configs(
        cls, hf_config, neuron_config=None
    ) -> "GlmLoopForCausalLM":
        text_config = GlmLoopTextConfig.from_configs(hf_config, neuron_config)
        return cls(text_config)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
        attn_metadata: dict | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
    ):
        if inputs_embeds is not None:
            raise ValueError(
                "GLM-5.4 Neuron got inputs_embeds; supply input_ids "
                "(text input only)."
            )
        if spec_decode_metadata is not None:
            raise ValueError(
                "GLM-5.4 Neuron got speculative decode metadata; speculative "
                "decoding is not supported."
            )
        if attn_metadata is None:
            raise ValueError("GLM-5.4 Neuron forward requires attn_metadata")
        hidden_states = self.model(
            input_ids,
            positions,
            attn_metadata=attn_metadata,
            kv_caches=self.kv_caches,
            loop_gates=self._loop_gates,
            rank=rank,
        )
        if sampling_positions is not None:
            hidden_states = torch.index_select(
                hidden_states, dim=0, index=sampling_positions
            )
        logits = self.lm_head(hidden_states)
        if self.on_device_sampling_config is None:
            return logits
        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )
        gathered_logits = None
        if self._gather_logits:
            gathered_logits = (
                self.tp_group.all_gather(logits, dim=1)
                if self.world_size > 1
                else logits
            )
        return sampled_tokens, gathered_logits

    # -- KV cache ---------------------------------------------------------

    def get_kv_spec(self) -> KVSpec:
        head_size = self.config.kv_lora_rank + self.config.qk_rope_head_dim
        layers = [
            LayerSpec(
                name=_slot_cache_name(slot),
                num_kv_heads=1,
                head_size=head_size,
                dtype=self.dtype,
                key_only=True,
            )
            for slot in range(self.config.layout.effective_layers)
        ]
        for phys in range(self.config.num_hidden_layers):
            if self.config.has_indexer(phys):
                layers.append(
                    LayerSpec(
                        name=_indexer_cache_name(phys),
                        num_kv_heads=1,
                        head_size=self.config.index_head_dim,
                        dtype=self.dtype,
                        key_only=True,
                    )
                )
        return KVSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]) -> None:
        bound = {}
        names = [
            _slot_cache_name(slot)
            for slot in range(self.config.layout.effective_layers)
        ]
        for phys in range(self.config.num_hidden_layers):
            if self.config.has_indexer(phys):
                names.append(_indexer_cache_name(phys))
        for name in names:
            if name not in kv_caches:
                raise RuntimeError(
                    f"KV cache for {name} is not initialized. Check that "
                    "get_kv_spec lists every cache of the model."
                )
            bound[name] = kv_caches[name][0]
        self.kv_caches = bound

    # -- Weight loading ---------------------------------------------------

    def checkpoint_mappings(self, tensor_names: set[str]) -> dict:
        # Expert scale selection is checkpoint-format dependent.
        for i, layer in enumerate(self.model.layers):
            mlp = layer.mlp
            if isinstance(mlp, GlmLoopNeuronMoE):
                scale_key = (
                    f"model.language_model.layers.{i}.mlp.experts.0."
                    "gate_proj.weight_scale_inv"
                )
                mlp.set_expert_loaders(scale_key in tensor_names)

        mappings: dict = {}
        for name, _ in self.named_parameters():
            if name == "model.embed.weight":
                mappings[name] = "model.language_model.embed_tokens.weight"
            elif name == "lm_head.weight":
                mappings[name] = "lm_head.weight"
            elif name == "model.norm.weight":
                mappings[name] = "model.language_model.norm.weight"
            elif name.startswith("loop_region_gate_1_"):
                mappings[name] = name
            elif name.startswith("model.layers."):
                rest = name[len("model.layers.") :]
                idx_s, leaf = rest.split(".", 1)
                i = int(idx_s)
                prefix = f"model.language_model.layers.{i}."
                if leaf in (
                    "input_layernorm.weight",
                    "post_attention_layernorm.weight",
                    "self_attn.q_a_layernorm.weight",
                    "self_attn.kv_a_layernorm.weight",
                ):
                    mappings[name] = prefix + leaf
                elif leaf == "self_attn.qkv_a.weight":
                    q_base = prefix + "self_attn.q_a_proj.weight"
                    kv_base = prefix + "self_attn.kv_a_proj_with_mqa.weight"
                    q_scale = q_base + "_scale_inv"
                    kv_scale = kv_base + "_scale_inv"
                    has_q = q_scale in tensor_names
                    has_kv = kv_scale in tensor_names
                    if has_q != has_kv:
                        raise RuntimeError(
                            f"Inconsistent MXFP8 scales for {q_base} / {kv_base}"
                        )
                    mappings[name] = (
                        [q_base, q_scale, kv_base, kv_scale]
                        if has_q
                        else [q_base, kv_base]
                    )
                elif leaf in (
                    "self_attn.indexer.wq_b.weight",
                    "self_attn.indexer.wk.weight",
                ):
                    base = prefix + leaf
                    scale = base + "_scale_inv"
                    mappings[name] = [base, scale] if scale in tensor_names else base
                elif leaf in (
                    "self_attn.indexer.k_norm.weight",
                    "self_attn.indexer.k_norm.bias",
                    "self_attn.indexer.weights_proj.weight",
                ):
                    mappings[name] = prefix + leaf
                elif leaf in (
                    "self_attn.q_b_proj.weight",
                    "self_attn.kv_b_proj.weight",
                    "self_attn.o_proj.weight",
                    "mlp.gate_proj.weight",
                    "mlp.up_proj.weight",
                    "mlp.down_proj.weight",
                    "mlp.shared_experts.gate_proj.weight",
                    "mlp.shared_experts.up_proj.weight",
                    "mlp.shared_experts.down_proj.weight",
                ):
                    base = prefix + leaf
                    scale = base + "_scale_inv"
                    mappings[name] = [base, scale] if scale in tensor_names else base
                elif leaf == "mlp.gate.weight":
                    mappings[name] = prefix + "mlp.gate.weight"
                elif leaf == "mlp.gate.e_score_correction_bias":
                    mappings[name] = prefix + "mlp.gate.e_score_correction_bias"
                elif leaf in (
                    "mlp.experts_gate",
                    "mlp.experts_up",
                    "mlp.experts_down",
                ):
                    suffix = {
                        "mlp.experts_gate": "gate_proj",
                        "mlp.experts_up": "up_proj",
                        "mlp.experts_down": "down_proj",
                    }[leaf]
                    mlp = self.model.layers[i].mlp
                    keys: list[str] = []
                    for e in mlp.local_experts:
                        base = f"{prefix}mlp.experts.{e}.{suffix}.weight"
                        scale = base + "_scale_inv"
                        keys.append(base)
                        if scale in tensor_names:
                            keys.append(scale)
                    mappings[name] = keys
                else:
                    raise RuntimeError(
                        f"GLM-5.4 Neuron has no checkpoint mapping for {name}"
                    )
            else:
                raise RuntimeError(
                    f"GLM-5.4 Neuron has no checkpoint mapping for {name}"
                )
        return mappings

    def _set_default_loaders(self) -> None:
        for _, param in self.named_parameters():
            if get_weight_loader(param).transform is not None:
                continue
            if param.dim() == 2 and param.is_floating_point():
                set_weight_loader(param, dequant_loader(param.dtype))
            else:
                set_weight_loader(param, plain_loader(param.dtype))

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        self._set_default_loaders()
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        mappings = self.checkpoint_mappings(checkpoint.get_tensor_names())
        if getattr(neuron_envs, "VLLM_NEURON_CPU_MODE", False):
            result = checkpoint.load_sharded(
                self.rank, self.world_size, self, mappings, device
            )
        else:
            result = checkpoint.load_sharded_pipelined(
                self.rank, self.world_size, self, mappings, device
            )
        state = result.state_dict
        params = dict(self.named_parameters())
        for name, tensor in state.items():
            if tensor.dtype != params[name].dtype:
                state[name] = tensor.to(params[name].dtype)
        missing = sorted(set(params) - set(state))
        if missing:
            raise RuntimeError(
                f"Checkpoint load gave no value for {len(missing)} parameters, "
                f"for example {missing[:5]}. Check the checkpoint and the key mappings."
            )
        self.load_state_dict(state, strict=False, assign=True)

    # -- CPU test helper --------------------------------------------------

    def _load_from_tensor_map(self, tensors: dict[str, torch.Tensor]) -> None:
        """Load a tiny in-memory checkpoint dict (CPU parity tests)."""
        tensor_names = set(tensors)
        mappings = self.checkpoint_mappings(tensor_names)
        params = dict(self.named_parameters())

        class _Slice:
            """Mimic the safetensors slice API (`get_shape`) over a tensor."""

            def __init__(self, tensor: torch.Tensor) -> None:
                self._tensor = tensor

            def get_shape(self):
                return self._tensor.shape

            def __getitem__(self, item):
                return self._tensor[item]

        for name, param in params.items():
            keys = mappings.get(name, name)
            if isinstance(keys, str):
                keys = [keys]
            missing = [k for k in keys if k not in tensors]
            if missing:
                raise KeyError(
                    f"Missing checkpoint tensors for {name}: {missing[:3]}"
                )
            loader = get_weight_loader(param)
            if loader.transform is None:
                value = tensors[keys[0]][:]
            else:
                value = loader.transform(
                    [_Slice(tensors[k]) for k in keys], self.rank
                )
            if tuple(value.shape) != tuple(param.shape):
                raise ValueError(
                    f"{name}: loaded shape {tuple(value.shape)} != parameter "
                    f"shape {tuple(param.shape)}"
                )
            param.data.copy_(value.to(param.dtype))


# P3 aliases used by the helper constructors and tests.
GlmLoopNeuronConfig = GlmLoopTextConfig


__all__ = [
    "GlmLoopForCausalLM",
    "GlmLoopNeuronConfig",
    "GlmLoopNeuronDecoderLayer",
    "GlmLoopNeuronDenseMLP",
    "GlmLoopNeuronMLA",
    "GlmLoopNeuronMoE",
    "GlmLoopNeuronModel",
    "RMSNorm",
    "apply_rope",
    "build_mrope_cos_sin",
    "token_request_map",
]
