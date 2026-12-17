# SPDX-License-Identifier: Apache-2.0
"""Runtime helpers for Muse-Glimmer LoRA in vLLM Neuron.

The vLLM Neuron multi-LoRA framework (``vllm_neuron.vllm.lora``) owns slot
allocation, adapter loading and sharding. This module provides the two small
Muse-Glimmer-specific pieces needed by ``model_bf16.py``:

* ``MuseGlimmerHFToVLLM`` maps HF MuseGlimmer PEFT names
  (``model.language_model.layers.N...``) to the vLLM Neuron parameter paths
  (``model.layers.N...``) for the framework's ``hf_to_vllm_mapper`` hook.
* ``lora_contribution`` applies the per-slot A/B weights to activations for
  plain-PyTorch attention/MLP code, using the single-adapter fast path in
  prefill and per-token slot selection in decode.
"""

from __future__ import annotations

import torch


class MuseGlimmerHFToVLLM:
    """Rename HF MuseGlimmer adapter module paths to vLLM Neuron module paths."""

    _PREFIXES = (
        ("model.language_model.", "model."),
        ("language_model.", "model."),
    )

    def get_rename_mapper(self):
        return self

    def map_name(self, name: str) -> str:
        for old, new in self._PREFIXES:
            if name.startswith(old):
                return new + name[len(old):]
        return name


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
    a = torch.index_select(lora_a, 0, ids)  # [T, in, rank]
    b = torch.index_select(lora_b, 0, ids)  # [T, rank, out]
    return torch.bmm(torch.bmm(x.unsqueeze(1), a), b).squeeze(1)
