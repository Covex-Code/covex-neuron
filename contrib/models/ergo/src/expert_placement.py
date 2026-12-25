# SPDX-License-Identifier: Apache-2.0
"""Offline per-layer hot-expert rank-load-balancing permutation for Amazon Ergo (100% bit-exact).

In Ergo's EP MoE (``TP=EP=64``, 256 experts -> 4 experts per logical core),
the wall-clock latency of busy-expert MoE decode is bounded by the straggler
rank: ``max_{r in 0..63} busy_experts(r)``.

Permuting expert-to-rank ownership at load time (and applying the matching
column permutation to ``router_weight`` and ``router_bias``) is mathematically
bit-exact because routed expert outputs are summed across EP, adds zero HBM or
runtime overhead, and minimizes ``E[max_r busy_experts(r)]`` across ranks.

Supported JSON file formats for ``VLLM_NEURON_ERGO_EXPERT_PERM_PATH``:

1. Per-layer plan (recommended — each MoE layer has distinct hot experts)::

       {"layers": {"1": [p0, ..., p255], "2": [...], ...}}

   or directly ``{"1": [...], "2": [...], ...}``. Unlisted layers keep the
   identity assignment.

2. Shared flat permutation applied to all MoE layers (backward-compatible)::

       [p0, ..., p255]   or   {"perm": [p0, ..., p255]}
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
from typing import Mapping, Sequence

import torch


def expert_perm_path() -> str | None:
    """Return ``VLLM_NEURON_ERGO_EXPERT_PERM_PATH`` if set and non-empty, else ``None``."""
    raw = os.environ.get("VLLM_NEURON_ERGO_EXPERT_PERM_PATH", "").strip()
    return raw or None


def validate_expert_permutation(perm: Sequence[int], num_experts: int) -> list[int]:
    """Validate that ``perm`` is a bijection on ``0..num_experts-1``."""
    p = [int(x) for x in perm]
    if len(p) != num_experts or sorted(p) != list(range(num_experts)):
        raise ValueError(
            f"Expert permutation must be a bijection on 0..{num_experts - 1}, got len={len(p)}"
        )
    return p


def validate_expert_placement(
    placement: Sequence[int],
    num_experts: int,
    num_ranks: int,
) -> list[int]:
    """Validate a 1-to-1 permutation (``len == num_experts``) or DeepSeek-V3 EPLB redundant
    placement (``len == P >= num_experts``, ``P % num_ranks == 0``) mapping every physical
    slot ``s in 0..P-1`` to a logical expert ``0..num_experts-1`` with full coverage."""
    p = [int(x) for x in placement]
    if len(p) < num_experts or len(p) % max(1, num_ranks) != 0:
        raise ValueError(
            f"Expert placement len={len(p)} must be >= {num_experts} and divisible by num_ranks={num_ranks}"
        )
    if min(p) < 0 or max(p) >= num_experts or len(set(p)) != num_experts:
        raise ValueError(
            f"Expert placement must cover every logical expert in 0..{num_experts - 1} at least once"
        )
    return p


def build_replica_lookup(
    placement: Sequence[int],
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build deterministic ``(replica_slots [E, max_rep], replica_counts [E])`` int64 tables.

    For logical expert ``e``, ``replica_slots[e, :replica_counts[e]]`` lists its physical slot IDs
    across EP ranks (remaining entries repeat its first slot so indexing is always in-bounds).
    """
    per_exp: list[list[int]] = [[] for _ in range(num_experts)]
    for phys_slot, orig_e in enumerate(placement):
        per_exp[int(orig_e)].append(phys_slot)
    counts = [len(s) for s in per_exp]
    if min(counts) < 1:
        raise ValueError("Every logical expert must have at least one physical replica")
    max_rep = max(counts)
    slots = [s + [s[0]] * (max_rep - len(s)) for s in per_exp]
    return (
        torch.tensor(slots, dtype=torch.int64, device="cpu"),
        torch.tensor(counts, dtype=torch.int64, device="cpu"),
    )


def invert_permutation(perm: Sequence[int]) -> list[int]:
    """Return ``inv`` such that ``inv[orig_expert] = new_slot``."""
    inv = [0] * len(perm)
    for new_slot, orig_expert in enumerate(perm):
        inv[orig_expert] = new_slot
    return inv


def compute_balanced_expert_permutation(
    coactivation: torch.Tensor,
    num_ranks: int = 64,
) -> list[int]:
    """Assign ``E`` experts evenly across ``num_ranks`` ranks (``E // num_ranks``
    experts per rank) to minimize hot-expert concentration and co-activation
    collisions on any single rank.

    Args:
        coactivation: Either 1D ``[E]`` activation frequencies or 2D ``[E, E]``
            symmetric co-activation count matrix (diagonal = marginal frequency).
        num_ranks: Number of EP ranks (64 for Ergo on ``trn2.48xlarge``).

    Returns:
        ``perm`` of length ``E`` where ``perm[new_slot] = orig_expert_id``, and
        rank ``r`` owns slots ``[r * El : (r + 1) * El]`` (``El = E // num_ranks``).
    """
    if coactivation.dim() == 1:
        E = coactivation.shape[0]
        freq = coactivation.float().tolist()
        coact = None
    elif coactivation.dim() == 2 and coactivation.shape[0] == coactivation.shape[1]:
        E = coactivation.shape[0]
        freq = coactivation.diagonal().float().tolist()
        coact = coactivation.float()
    else:
        raise ValueError(
            f"Expected 1D [E] or 2D [E, E] tensor, got shape {tuple(coactivation.shape)}"
        )

    if E % num_ranks != 0:
        raise ValueError(f"num_experts={E} must be divisible by num_ranks={num_ranks}")
    el = E // num_ranks

    # Order experts from hottest to coldest; place each expert onto the rank
    # (with remaining capacity < el) minimizing (coactivation_with_rank, rank_load).
    order = sorted(range(E), key=lambda e: (-freq[e], e))
    rank_bins: list[list[int]] = [[] for _ in range(num_ranks)]
    rank_load: list[float] = [0.0] * num_ranks

    for e in order:
        best_r = -1
        best_key: tuple[float, float, int] | None = None
        for r in range(num_ranks):
            if len(rank_bins[r]) >= el:
                continue
            co_penalty = (
                sum(float(coact[e, other]) for other in rank_bins[r])
                if coact is not None
                else 0.0
            )
            key = (co_penalty, rank_load[r], len(rank_bins[r]))
            if best_key is None or key < best_key:
                best_key = key
                best_r = r
        rank_bins[best_r].append(e)
        rank_load[best_r] += freq[e]

    perm: list[int] = []
    for r in range(num_ranks):
        perm.extend(rank_bins[r])
    return validate_expert_permutation(perm, E)


def compute_eplb_redundant_placement(
    coactivation: torch.Tensor,
    num_ranks: int = 64,
    extra_slots_per_rank: int = 1,
) -> list[int]:
    """DeepSeek-V3 EPLB lossless redundant hot-expert replication + rank placement.

    1. **D'Hondt greedy replica allocation**: distributes ``num_ranks * extra_slots_per_rank``
       redundant physical slots to the experts maximizing ``freq[e] / replicas[e]``,
       provably minimizing worst-case per-replica load ``max_e (freq[e] / replicas[e])``.
    2. **Distinct-rank co-activation placement**: assigns the ``P = E + num_ranks * extra_slots_per_rank``
       physical replicas across ``num_ranks`` ranks (``El_phys = P // num_ranks`` slots/rank),
       strongly penalizing placing two replicas of the same expert on the same rank while
       balancing co-activation collisions and total rank load.

    With deterministic runtime split ``tok_idx % replicas[e]``, output sums are 100%
    mathematically bit-exact while cutting single-hot-expert straggler latency by ``replicas[e]x``.
    """
    if extra_slots_per_rank <= 0:
        return compute_balanced_expert_permutation(coactivation, num_ranks=num_ranks)
    if coactivation.dim() == 1:
        E = coactivation.shape[0]
        freq = coactivation.float().tolist()
        coact = None
    elif coactivation.dim() == 2 and coactivation.shape[0] == coactivation.shape[1]:
        E = coactivation.shape[0]
        freq = coactivation.diagonal().float().tolist()
        coact = coactivation.float()
    else:
        raise ValueError(
            f"Expected 1D [E] or 2D [E, E] tensor, got shape {tuple(coactivation.shape)}"
        )
    if E % num_ranks != 0:
        raise ValueError(f"num_experts={E} must be divisible by num_ranks={num_ranks}")

    el_phys = E // num_ranks + extra_slots_per_rank
    extra_total = num_ranks * extra_slots_per_rank

    # Step 1: D'Hondt greedy replica allocation
    replicas = [1] * E
    for _ in range(extra_total):
        best_e = max(range(E), key=lambda e: (freq[e] / replicas[e], -e))
        replicas[best_e] += 1

    # Step 2: Place all P = E + extra_total physical replicas onto distinct ranks
    items: list[tuple[float, int, int]] = []
    for e in range(E):
        eff = freq[e] / replicas[e]
        for rep_idx in range(replicas[e]):
            items.append((eff, e, rep_idx))
    items.sort(key=lambda x: (-x[0], x[1], x[2]))

    rank_bins: list[list[int]] = [[] for _ in range(num_ranks)]
    rank_load: list[float] = [0.0] * num_ranks
    for eff, e, _ in items:
        best_r = -1
        best_key: tuple[int, float, float, int] | None = None
        for r in range(num_ranks):
            if len(rank_bins[r]) >= el_phys:
                continue
            dup_penalty = sum(1 for other in rank_bins[r] if other == e)
            co_penalty = (
                sum(float(coact[e, other]) / (replicas[e] * replicas[other]) for other in rank_bins[r])
                if coact is not None
                else 0.0
            )
            key = (dup_penalty, co_penalty, rank_load[r], len(rank_bins[r]))
            if best_key is None or key < best_key:
                best_key = key
                best_r = r
        rank_bins[best_r].append(e)
        rank_load[best_r] += eff

    placement: list[int] = []
    for r in range(num_ranks):
        placement.extend(rank_bins[r])
    return validate_expert_placement(placement, E, num_ranks)


def build_per_layer_permutation_plan(
    layer_coactivations: Mapping[int, torch.Tensor],
    num_ranks: int = 64,
) -> dict[str, dict[str, list[int]]]:
    """Build a serializable per-layer permutation JSON payload from per-layer
    activation frequency vectors or ``[E, E]`` co-activation matrices."""
    layers = {
        str(int(layer_idx)): compute_balanced_expert_permutation(coact, num_ranks=num_ranks)
        for layer_idx, coact in sorted(layer_coactivations.items())
    }
    return {"layers": layers}


def load_expert_permutation(path: str | pathlib.Path, num_experts: int) -> list[int]:
    """Load and validate a single shared expert permutation JSON (list or ``{'perm': list}``)."""
    raw = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        if "perm" not in raw:
            raise ValueError(
                f"Expected 'perm' key in flat permutation file {path}; "
                "use load_layer_expert_permutation for per-layer plans."
            )
        perm = raw["perm"]
    else:
        perm = raw
    return validate_expert_permutation(perm, num_experts)


def load_layer_expert_permutation(
    path: str | pathlib.Path,
    layer_idx: int | None,
    num_experts: int,
) -> list[int] | None:
    """Load and validate the expert permutation for ``layer_idx``.

    Accepts:
    * Per-layer JSON: ``{"layers": {"1": [...], ...}}`` or ``{"1": [...], ...}``.
      Returns ``None`` if ``layer_idx`` is not listed in a per-layer plan (identity).
    * Shared flat JSON: ``[...]`` or ``{"perm": [...]}``, applied to every MoE layer.
    """
    raw = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return validate_expert_permutation(raw, num_experts)
    if not isinstance(raw, dict):
        raise ValueError(f"Unsupported expert permutation JSON root type: {type(raw).__name__}")
    if "layers" in raw:
        layer_map = raw["layers"]
        if not isinstance(layer_map, dict):
            raise ValueError(f"'layers' in {path} must be a dict, got {type(layer_map).__name__}")
        if layer_idx is None:
            raise ValueError(
                f"Per-layer expert permutation file {path} requires a non-None layer_idx"
            )
        entry = layer_map.get(str(layer_idx))
        return None if entry is None else validate_expert_permutation(entry, num_experts)
    if "perm" in raw:
        return validate_expert_permutation(raw["perm"], num_experts)
    # Direct {layer_idx_str: perm_list} mapping
    if raw and all(str(k).isdigit() for k in raw):
        if layer_idx is None:
            raise ValueError(
                f"Per-layer expert permutation file {path} requires a non-None layer_idx"
            )
        entry = raw.get(str(layer_idx))
        return None if entry is None else validate_expert_permutation(entry, num_experts)
    raise ValueError(
        f"Unrecognized expert permutation JSON structure in {path}; expected a list, "
        "{'perm': [...]}, {'layers': {'<idx>': [...]}}, or {'<idx>': [...]}"
    )


def load_layer_expert_placement(
    path: str | pathlib.Path,
    layer_idx: int | None,
    num_experts: int,
    num_ranks: int,
) -> list[int] | None:
    """Load and validate either a 1-to-1 permutation (``len == E``) or an EPLB redundant
    placement (``len == P > E``, ``P % num_ranks == 0``) for ``layer_idx``."""
    raw = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, list):
        entry = raw
    elif not isinstance(raw, dict):
        raise ValueError(f"Unsupported expert placement JSON root type: {type(raw).__name__}")
    elif "layers" in raw:
        layer_map = raw["layers"]
        if not isinstance(layer_map, dict):
            raise ValueError(f"'layers' in {path} must be a dict, got {type(layer_map).__name__}")
        if layer_idx is None:
            raise ValueError(f"Per-layer expert placement file {path} requires a non-None layer_idx")
        entry = layer_map.get(str(layer_idx))
    elif "perm" in raw:
        entry = raw["perm"]
    elif raw and all(str(k).isdigit() for k in raw):
        if layer_idx is None:
            raise ValueError(f"Per-layer expert placement file {path} requires a non-None layer_idx")
        entry = raw.get(str(layer_idx))
    else:
        raise ValueError(
            f"Unrecognized expert placement JSON structure in {path}; expected a list, "
            "{'perm': [...]}, {'layers': {'<idx>': [...]}}, or {'<idx>': [...]}"
        )
    if entry is None:
        return None
    if len(entry) == num_experts:
        return validate_expert_permutation(entry, num_experts)
    return validate_expert_placement(entry, num_experts, num_ranks)


def plan_has_redundant_experts(path: str | pathlib.Path) -> bool:
    """Return True iff the placement JSON contains any layer with redundant expert replicas."""
    p = pathlib.Path(path)
    if not p.is_file():
        return False
    raw = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and raw.get("has_redundant") is True:
        return True
    entries: list[Sequence[int]] = []
    if isinstance(raw, list):
        entries = [raw]
    elif isinstance(raw, dict):
        if "layers" in raw and isinstance(raw["layers"], dict):
            entries = [v for v in raw["layers"].values() if isinstance(v, list)]
        elif "perm" in raw and isinstance(raw["perm"], list):
            entries = [raw["perm"]]
        else:
            entries = [v for v in raw.values() if isinstance(v, list)]
    return any(len(set(e)) < len(e) for e in entries)


def estimate_straggler_max_tokens(
    routed_expert_ids: torch.Tensor,
    num_experts: int,
    num_ranks: int,
    placement: Sequence[int] | None = None,
) -> float:
    """Measure average token-level straggler load ``mean_step(max_r routed_tokens_on_rank_r)``
    over ``[num_steps, T, top_k]`` routed logical expert IDs, using deterministic ``t % c_e``
    replica splitting when ``placement`` contains redundant hot-expert slots."""
    if placement is None:
        placement = list(range(num_experts))
    el_phys = len(placement) // num_ranks
    slots_tbl, counts_tbl = build_replica_lookup(placement, num_experts)
    slots_tbl = slots_tbl.to(routed_expert_ids.device)
    counts_tbl = counts_tbl.to(routed_expert_ids.device)
    steps, T, _ = routed_expert_ids.shape
    tok_idx = torch.arange(T, dtype=torch.int64, device=routed_expert_ids.device).unsqueeze(1)
    total_max = 0.0
    for s in range(steps):
        ids = routed_expert_ids[s].long()
        phys = slots_tbl[ids, torch.remainder(tok_idx, counts_tbl[ids])]
        ranks = phys // el_phys
        counts = torch.bincount(ranks.reshape(-1), minlength=num_ranks)
        total_max += float(counts.max().item())
    return total_max / float(max(1, steps))


def permutation_file_fingerprint(path: str | pathlib.Path) -> str:
    """Short deterministic SHA-256 fingerprint of a permutation JSON file for shard-cache tagging."""
    data = pathlib.Path(path).read_bytes()
    return hashlib.sha256(data).hexdigest()[:12]


def estimate_straggler_max_busy(
    routed_expert_ids: torch.Tensor,
    num_experts: int,
    num_ranks: int,
    perm: Sequence[int] | None = None,
) -> float:
    """Measure average straggler load ``mean_step(max_r busy_experts_on_rank_r)``
    over a trace of routed expert IDs ``[num_steps, T, top_k]``."""
    el = num_experts // num_ranks
    inv = invert_permutation(perm) if perm is not None else list(range(num_experts))
    inv_t = torch.tensor(inv, dtype=torch.long, device=routed_expert_ids.device)
    mapped = inv_t[routed_expert_ids.long()]  # [steps, T, K]
    steps = mapped.shape[0]
    total_max = 0.0
    for s in range(steps):
        active = torch.zeros(num_experts, dtype=torch.bool, device=mapped.device)
        active[mapped[s].reshape(-1)] = True
        per_rank = active.view(num_ranks, el).sum(dim=1)
        total_max += float(per_rank.max().item())
    return total_max / float(max(1, steps))
