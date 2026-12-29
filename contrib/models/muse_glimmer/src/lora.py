# SPDX-License-Identifier: Apache-2.0
"""Runtime helpers for Muse-Glimmer LoRA in vLLM Neuron.

The vLLM Neuron multi-LoRA framework (``vllm_neuron.vllm.lora``) owns slot
allocation, adapter loading and sharding. This module provides the runtime
helper used by Muse-Glimmer's plain-PyTorch attention/MLP code to apply
per-slot A/B weights, with the single-adapter fast path in prefill and
per-token slot selection in decode.
"""

from __future__ import annotations

import torch


def lora_contribution(
    x: torch.Tensor,
    lora_a: torch.Tensor | None,
    lora_b: torch.Tensor | None,
    adapter_ids: torch.Tensor | None,
    *,
    is_prefill: bool,
) -> torch.Tensor | None:
    """Return the LoRA delta for ``x`` from per-slot A/B weights.

    Args:
        x: Activations ``[T, in_features]``.
        lora_a: Per-slot A weights ``[num_slots, in_features, rank]``, or None.
        lora_b: Per-slot B weights ``[num_slots, rank, out_features]``, or None.
        adapter_ids: Slot index per token ``[T]`` (runner-built). May be None
            when LoRA is disabled or during an un-adaptered pass.
        is_prefill: Prefill steps have one request, so all tokens share one
            adapter and the single-slot matmul avoids gathering A per token.

    Returns:
        ``[T, out_features]`` delta, or None when no LoRA weights/ids apply.
    """
    if lora_a is None or lora_b is None or adapter_ids is None:
        return None
    ids = adapter_ids.reshape(-1)
    if is_prefill:
        slot = ids[:1].to(torch.long)
        a = torch.index_select(lora_a, 0, slot).squeeze(0)  # [in, rank]
        b = torch.index_select(lora_b, 0, slot).squeeze(0)  # [rank, out]
        return (x @ a) @ b

    ids = ids.to(torch.long)
    if ids.numel() == 1 and x.shape[0] != 1:
        ids = ids.expand(x.shape[0])
    if ids.numel() != x.shape[0]:
        raise ValueError(
            f"Muse-Glimmer decode LoRA adapter_ids has {ids.numel()} entries, "
            f"expected {x.shape[0]}"
        )
    # A per-token bmm over gathered slot weights makes the Neuron compiler
    # unroll the batch dimension and exceeds its decode graph instruction
    # budget. Compute one dense A projection per slot instead, mask to the
    # token's slot, and finish with one dense B projection over the stacked
    # slot ranks.
    num_slots, in_features, rank = lora_a.shape
    u = torch.stack([x @ lora_a[s] for s in range(num_slots)], dim=1)  # [T,S,r]
    slots = torch.arange(num_slots, device=x.device)
    mask = (ids.unsqueeze(1) == slots.unsqueeze(0)).unsqueeze(-1).to(x.dtype)
    u = (u * mask).reshape(x.shape[0], num_slots * rank)
    b = lora_b.reshape(num_slots * rank, lora_b.shape[2])
    return u @ b
