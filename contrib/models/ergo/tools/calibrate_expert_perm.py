#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build an offline per-layer 64-rank hot-expert permutation JSON for ``VLLM_NEURON_ERGO_EXPERT_PERM_PATH``.

Supports two lossless (100% mathematically bit-exact) calibration sources:

1. ``--from-stats <file.pt|file.npz>``: empirical per-layer expert routing counts ``[L, E]`` or
   symmetric co-activation matrices ``[L, E, E]`` collected from real serving traffic (recommended).
2. ``--from-checkpoint <dir>``: zero-cost analytical co-activation proxy built directly from the
   checkpoint's ``router_weight`` (cosine similarity between expert columns) and ``router_bias``
   (static expert preference), separating strongly correlated / high-bias experts onto distinct EP ranks.

Output JSON conforms to ``ergo_neuron.expert_placement`` (``{"layers": {"1": [...], ...}}``) and is
validated as a bijection on ``0..E-1`` for every MoE layer.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import sys
from typing import Any

import torch

_SRC = pathlib.Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from expert_placement import (  # noqa: E402
    compute_balanced_expert_permutation,
    compute_eplb_redundant_placement,
    validate_expert_permutation,
    validate_expert_placement,
)


def coactivation_from_router_params(
    router_weight: torch.Tensor,
    router_bias: torch.Tensor | None = None,
    *,
    num_samples: int = 4096,
    top_k: int = 8,
    seed: int = 0,
) -> torch.Tensor:
    """Estimate a symmetric ``[E, E]`` expert co-activation matrix from router parameters alone.

    Uses isotropic Gaussian probes ``z ~ N(0, I_H)`` (normalized to unit RMS like Ergo's
    ``pre_feedforward_layernorm`` output) passed through Ergo's exact router scoring
    ``sigmoid(z @ W) + b`` (``moe.py:route``) and ``topk(top_k)``.
    Separates experts with high static ``router_bias`` and/or aligned ``router_weight`` columns onto
    distinct EP ranks with zero device execution cost.
    """
    w = router_weight.detach().float()
    if w.dim() != 2:
        raise ValueError(f"Expected 2D router_weight, got shape {tuple(w.shape)}")
    # Support both [H, E] and [E, H] checkpoint layouts (Ergo: E=256, H=8192 -> E < H).
    if w.shape[0] < w.shape[1]:
        w = w.t()
    H, E = w.shape
    b = router_bias.detach().float().view(1, E) if router_bias is not None else torch.zeros(1, E)
    g = torch.Generator(device="cpu").manual_seed(seed)
    coact = torch.zeros((E, E), dtype=torch.float64)
    batch = 512
    for start in range(0, num_samples, batch):
        cur = min(batch, num_samples - start)
        x = torch.randn((cur, H), generator=g, dtype=torch.float32)
        x = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-12)
        scores = torch.sigmoid(x @ w) + b
        _, idx = torch.topk(scores, k=min(top_k, E), dim=-1)
        onehot = torch.zeros((cur, E), dtype=torch.float32)
        onehot.scatter_(1, idx, 1.0)
        coact += (onehot.t() @ onehot).double()
    return coact.float()


def build_plan_from_stats(
    stats: dict[int, torch.Tensor],
    num_ranks: int = 64,
    extra_slots_per_rank: int = 0,
    replicate_top_layers: int = 0,
) -> dict[str, Any]:
    """Compute validated per-layer placement dict from ``{layer_idx: [E] or [E, E]}``.

    When ``extra_slots_per_rank > 0``, applies DeepSeek-V3 EPLB redundant hot-expert
    replication (either to all layers when ``replicate_top_layers <= 0``, or only to the
    ``replicate_top_layers`` most skewed layers while keeping 1-to-1 permutation on the rest).
    """
    # Rank layers by baseline skew (max/mean rank load) so selective replication targets
    # the most imbalanced layers first.
    skew_by_layer: dict[int, float] = {}
    for layer_idx, raw_mat in stats.items():
        mat = torch.as_tensor(raw_mat, dtype=torch.float32)
        E = int(mat.shape[0])
        diag = mat.diagonal() if mat.dim() == 2 else mat
        el = E // num_ranks
        orig_loads = [float(diag[r * el : (r + 1) * el].sum()) for r in range(num_ranks)]
        mean_l = sum(orig_loads) / max(num_ranks, 1)
        skew_by_layer[layer_idx] = max(orig_loads) / mean_l if mean_l > 0 else 1.0

    replicated_set: set[int] = set()
    if extra_slots_per_rank > 0:
        if replicate_top_layers > 0:
            top = sorted(skew_by_layer, key=lambda li: (-skew_by_layer[li], li))[:replicate_top_layers]
            replicated_set = set(top)
        else:
            replicated_set = set(stats.keys())

    layers: dict[str, list[int]] = {}
    metrics: dict[str, dict[str, float]] = {}
    for layer_idx in sorted(stats):
        mat = torch.as_tensor(stats[layer_idx], dtype=torch.float32)
        E = int(mat.shape[0])
        diag = mat.diagonal() if mat.dim() == 2 else mat
        el = E // num_ranks
        orig_loads = [float(diag[r * el : (r + 1) * el].sum()) for r in range(num_ranks)]
        mean_l = sum(orig_loads) / max(num_ranks, 1)

        if layer_idx in replicated_set:
            placement = compute_eplb_redundant_placement(
                mat, num_ranks=num_ranks, extra_slots_per_rank=extra_slots_per_rank
            )
            placement = validate_expert_placement(placement, E, num_ranks)
            el_phys = len(placement) // num_ranks
            rep_cnt = [0] * E
            for e in placement:
                rep_cnt[e] += 1
            new_loads = [
                sum(float(diag[e]) / rep_cnt[e] for e in placement[r * el_phys : (r + 1) * el_phys])
                for r in range(num_ranks)
            ]
        else:
            placement = compute_balanced_expert_permutation(mat, num_ranks=num_ranks)
            placement = validate_expert_permutation(placement, E)
            new_loads = [float(diag[placement[r * el : (r + 1) * el]].sum()) for r in range(num_ranks)]

        layers[str(layer_idx)] = placement
        metrics[str(layer_idx)] = {
            "orig_max_over_mean": max(orig_loads) / mean_l if mean_l > 0 else 1.0,
            "new_max_over_mean": max(new_loads) / mean_l if mean_l > 0 else 1.0,
            "el_phys": float(len(placement) // num_ranks),
        }
    return {
        "layers": layers,
        "num_ranks": num_ranks,
        "has_redundant": bool(replicated_set),
        "replicated_layers": sorted(replicated_set),
        "metrics": metrics,
    }


def load_stats_file(path: pathlib.Path) -> dict[int, torch.Tensor]:
    """Load ``{layer_idx: tensor}`` from ``.pt`` or ``.npz``."""
    if path.suffix == ".npz":
        import numpy as np

        data = np.load(path)
        out: dict[int, torch.Tensor] = {}
        for k in data.files:
            m = re.search(r"(\d+)", k)
            if m:
                out[int(m.group(1))] = torch.from_numpy(data[k])
        return out
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(obj, torch.Tensor):
        return {i + 1: obj[i] for i in range(obj.shape[0])}
    if isinstance(obj, dict):
        src = obj.get("layers", obj)
        return {int(k): torch.as_tensor(v) for k, v in src.items() if str(k).isdigit()}
    raise ValueError(f"Unsupported stats file structure in {path}")


def load_router_params_from_checkpoint(ckpt_dir: pathlib.Path) -> dict[int, tuple[torch.Tensor, torch.Tensor | None]]:
    """Read per-layer ``(router_weight, router_bias)`` from a safetensors checkpoint directory."""
    from safetensors import safe_open

    index_path = ckpt_dir / "model.safetensors.index.json"
    if index_path.exists():
        wmap = json.loads(index_path.read_text())["weight_map"]
        files_to_keys: dict[str, list[str]] = {}
        for k, fn in wmap.items():
            if (
                "router" in k
                or "gate_kernel" in k
                or "gate.weight" in k
                or "gate.e_score_correction_bias" in k
            ):
                files_to_keys.setdefault(fn, []).append(k)
    else:
        files_to_keys = {p.name: [] for p in sorted(ckpt_dir.glob("*.safetensors"))}

    weights: dict[int, torch.Tensor] = {}
    biases: dict[int, torch.Tensor] = {}
    for fn, keys in files_to_keys.items():
        with safe_open(str(ckpt_dir / fn), framework="pt", device="cpu") as f:
            scan = keys or list(f.keys())
            for k in scan:
                m = re.search(r"layers\.(\d+)\.", k)
                if not m:
                    continue
                li = int(m.group(1))
                if k.endswith(("gate_kernel", "router.weight", "gate.weight", "router_weight")):
                    weights[li] = f.get_tensor(k)
                elif k.endswith(("router.bias", "router_bias", "e_score_correction_bias")):
                    biases[li] = f.get_tensor(k)
    return {li: (w, biases.get(li)) for li, w in sorted(weights.items())}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--from-stats", type=pathlib.Path, help="Empirical per-layer counts/coactivation (.pt or .npz)")
    src.add_argument("--from-checkpoint", type=pathlib.Path, help="Ergo safetensors checkpoint directory")
    p.add_argument("--out", type=pathlib.Path, required=True, help="Output JSON path for VLLM_NEURON_ERGO_EXPERT_PERM_PATH")
    p.add_argument("--num-ranks", type=int, default=64)
    p.add_argument("--extra-slots-per-rank", type=int, default=0, help="DeepSeek-V3 EPLB redundant hot-expert slots per rank (0 = 1-to-1 permutation, 1 = El 4->5)")
    p.add_argument("--replicate-top-layers", type=int, default=0, help="When --extra-slots-per-rank > 0, replicate only the top-M most skewed layers (0 = all layers)")
    p.add_argument("--num-samples", type=int, default=4096, help="Probe samples for --from-checkpoint")
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    if args.from_stats is not None:
        stats = load_stats_file(args.from_stats)
    else:
        params = load_router_params_from_checkpoint(args.from_checkpoint)
        if not params:
            print(f"ERROR: no MoE router weights found in {args.from_checkpoint}", file=sys.stderr)
            return 2
        stats = {
            li: coactivation_from_router_params(w, b, num_samples=args.num_samples, top_k=args.top_k, seed=args.seed + li)
            for li, (w, b) in params.items()
        }

    plan = build_plan_from_stats(
        stats,
        num_ranks=args.num_ranks,
        extra_slots_per_rank=args.extra_slots_per_rank,
        replicate_top_layers=args.replicate_top_layers,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"layers": plan["layers"]}
    if plan["has_redundant"]:
        payload["has_redundant"] = True
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    orig_max = max(m["orig_max_over_mean"] for m in plan["metrics"].values())
    new_max = max(m["new_max_over_mean"] for m in plan["metrics"].values())
    rep_note = (
        f", EPLB +{args.extra_slots_per_rank}/rank on {len(plan['replicated_layers'])} layers"
        if plan["has_redundant"]
        else ""
    )
    print(
        f"Wrote {len(plan['layers'])} MoE layer placements (ranks={args.num_ranks}{rep_note}) to {args.out}: "
        f"worst-layer max/mean rank load {orig_max:.3f} -> {new_max:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
