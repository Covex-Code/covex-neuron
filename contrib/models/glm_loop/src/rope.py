# SPDX-License-Identifier: Apache-2.0
"""Interleaved MRoPE and normalized Hadamard helpers for GLM-5.4 (P1).

GLM-5.4 uses ``rope_interleave=True`` and ``indexer_rope_interleave=True``:
adjacent rotary channel pairs carry a complex number, and the rotated result
is written as ``[real halves..., imag halves...]`` (the layout both reference
implementations use). For text tokens all three MRoPE axes share the same
position id; multimodal positions are ``[3, tokens]`` rows for T/H/W and each
pair takes its axis from ``mrope_section`` (``[8, 12, 12]`` for GLM-5.4).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch


def build_mrope_axis_map(mrope_section: Sequence[int]) -> tuple[int, ...]:
    """Return the T/H/W axis (0/1/2) of every rotary pair.

    Pairs cycle through T, H, W; when a section is exhausted its axis is
    skipped. For GLM-5.4's ``[8, 12, 12]`` this gives 32 axes.
    """
    remaining = [int(s) for s in mrope_section]
    if any(s < 0 for s in remaining):
        raise ValueError(f"mrope_section must be non-negative, got {mrope_section}")
    axes: list[int] = []
    total = sum(remaining)
    for pair in range(total):
        axis = pair % len(remaining)
        while remaining[axis] == 0:
            axis = (axis + 1) % len(remaining)
        remaining[axis] -= 1
        axes.append(axis)
    return tuple(axes)


def build_rope_cos_sin(
    positions: torch.Tensor,
    *,
    rope_dim: int,
    theta: float,
    mrope_section: Sequence[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build ``(cos, sin)`` tables of shape ``[tokens, rope_dim // 2]``.

    Args:
        positions: ``[tokens]`` text positions or ``[3, tokens]`` T/H/W
            positions for multimodal MRoPE.
        rope_dim: Rotary channels per head (GLM-5.4: ``qk_rope_head_dim`` 64).
        theta: RoPE base (GLM-5.4: 8,000,000).
        mrope_section: Pair counts for T/H/W; its sum must equal ``rope_dim // 2``.
    """
    if rope_dim % 2 != 0:
        raise ValueError(f"rope_dim must be even, got {rope_dim}")
    pairs = rope_dim // 2
    if sum(int(s) for s in mrope_section) != pairs:
        raise ValueError(
            f"mrope_section {list(mrope_section)} must sum to rope_dim // 2 "
            f"({pairs})"
        )
    if positions.ndim == 1:
        tokens = positions.shape[0]
        pos = positions
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, rope_dim, 2, dtype=torch.float32, device=positions.device) / rope_dim)
        )
        angles = pos.float()[:, None] * inv_freq[None, :]
    elif positions.ndim == 2 and positions.shape[0] == 3:
        tokens = positions.shape[1]
        axes = torch.tensor(
            build_mrope_axis_map(mrope_section),
            dtype=torch.long,
            device=positions.device,
        )
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, rope_dim, 2, dtype=torch.float32, device=positions.device) / rope_dim)
        )
        # positions[axes] is [pairs, tokens]; transpose to [tokens, pairs].
        angles = positions[axes].transpose(0, 1).float() * inv_freq[None, :]
    else:
        raise ValueError(
            "positions must be [tokens] or [3, tokens], got shape "
            f"{tuple(positions.shape)}"
        )
    if angles.shape != (tokens, pairs):
        raise RuntimeError("internal error building RoPE angles")
    return torch.cos(angles), torch.sin(angles)


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply interleaved MRoPE to ``x`` with token axis first.

    ``x`` is ``[tokens, channels]`` or ``[tokens, heads, channels]`` where
    ``channels == 2 * cos.shape[-1]``. Adjacent channels are treated as the
    real and imaginary parts of a complex number and the output keeps the
    ``[real halves..., imag halves...]`` layout.
    """
    cos = cos.to(x.dtype)
    sin = sin.to(x.dtype)
    if cos.ndim != 2:
        raise ValueError(f"cos/sin must be [tokens, pairs], got {tuple(cos.shape)}")
    if x.shape[0] != cos.shape[0]:
        raise ValueError(
            f"token count mismatch: x has {x.shape[0]}, cos has {cos.shape[0]}"
        )
    if x.shape[-1] != 2 * cos.shape[-1]:
        raise ValueError(
            f"last dim {x.shape[-1]} must be twice cos/sin pairs {cos.shape[-1]}"
        )
    shape = [cos.shape[0]] + [1] * (x.ndim - 2) + [cos.shape[-1]]
    c = cos.reshape(shape)
    s = sin.reshape(shape)
    left = x[..., ::2]
    right = x[..., 1::2]
    return torch.cat((left * c - right * s, right * c + left * s), dim=-1)


def hadamard_transform(x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    """Normalized Walsh-Hadamard transform on the last (power-of-two) axis.

    Uses FP32 butterflies and multiply-normalization by ``1/sqrt(n)``, then
    applies ``scale`` (GLM-5.4 indexer passes ``index_head_dim ** -0.5``).
    The transform is orthogonal, so applying it to both the indexer query and
    key leaves ``q·k`` unchanged in exact arithmetic.
    """
    width = x.shape[-1]
    if width < 1 or width & (width - 1):
        raise ValueError(f"hadamard_transform needs a power-of-two width, got {width}")
    values = x.float()
    stride = 1
    while stride < width:
        left, right = values.reshape(*x.shape[:-1], -1, 2, stride).unbind(-2)
        values = torch.stack((left + right, left - right), dim=-2).reshape_as(x)
        stride *= 2
    return values * (width**-0.5) * scale
