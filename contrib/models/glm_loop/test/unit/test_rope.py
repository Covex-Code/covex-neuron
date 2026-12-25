# SPDX-License-Identifier: Apache-2.0
"""CPU tests for GLM-5.4 interleaved MRoPE and Hadamard helpers."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch


def _local_src():
    name = "contrib_glm_loop_local_src_rope"
    if name not in sys.modules:
        path = Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _local_src()
rope = _local_src.src_module("rope")


def test_mrope_axis_map_for_glm54_sections():
    axes = rope.build_mrope_axis_map([8, 12, 12])
    assert len(axes) == 32
    assert axes[:3] == (0, 1, 2)
    assert axes.count(0) == 8
    assert axes.count(1) == 12
    assert axes.count(2) == 12
    # Independent implementation of the same cycle-and-decrement rule.
    remaining = [8, 12, 12]
    expected = []
    for pair in range(32):
        axis = pair % 3
        while remaining[axis] == 0:
            axis = (axis + 1) % 3
        remaining[axis] -= 1
        expected.append(axis)
    assert axes == tuple(expected)
    with pytest.raises(ValueError, match="non-negative"):
        rope.build_mrope_axis_map([-1, 1, 1])


def test_rope_cos_sin_text_positions():
    positions = torch.arange(5)
    cos, sin = rope.build_rope_cos_sin(
        positions, rope_dim=64, theta=8_000_000.0, mrope_section=[8, 12, 12]
    )
    assert cos.shape == (5, 32) and sin.shape == (5, 32)
    inv_freq = 1.0 / (
        8_000_000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64)
    )
    angles = positions.float()[:, None] * inv_freq[None, :]
    assert torch.allclose(cos, torch.cos(angles), atol=1e-6)
    assert torch.allclose(sin, torch.sin(angles), atol=1e-6)

    # A 3-row T/H/W tensor with identical rows is the same as 1-D positions.
    tiled = positions[None, :].expand(3, -1).contiguous()
    cos3, sin3 = rope.build_rope_cos_sin(
        tiled, rope_dim=64, theta=8_000_000.0, mrope_section=[8, 12, 12]
    )
    assert torch.allclose(cos3, cos, atol=1e-6)
    assert torch.allclose(sin3, sin, atol=1e-6)


def test_rope_cos_sin_mrope_three_axes():
    positions = torch.stack(
        [torch.arange(4), torch.arange(4) + 10, torch.arange(4) + 20]
    )
    sections = [2, 3, 3]
    rope_dim = 16
    cos, sin = rope.build_rope_cos_sin(
        positions, rope_dim=rope_dim, theta=10_000.0, mrope_section=sections
    )
    axes = rope.build_mrope_axis_map(sections)
    inv_freq = 1.0 / (
        10_000.0 ** (torch.arange(0, rope_dim, 2, dtype=torch.float32) / rope_dim)
    )
    for pair, axis in enumerate(axes):
        angles = positions[axis].float() * inv_freq[pair]
        assert torch.allclose(cos[:, pair], torch.cos(angles), atol=1e-6)
        assert torch.allclose(sin[:, pair], torch.sin(angles), atol=1e-6)
    # Different axes give different angles when the axis positions differ.
    assert not torch.allclose(cos[:, 0], cos[:, 1])


def test_rope_cos_sin_rejects_bad_shapes():
    pos = torch.arange(4)
    with pytest.raises(ValueError, match="even"):
        rope.build_rope_cos_sin(pos, rope_dim=7, theta=1e4, mrope_section=[1, 1, 1])
    with pytest.raises(ValueError, match="must sum"):
        rope.build_rope_cos_sin(pos, rope_dim=8, theta=1e4, mrope_section=[1, 1, 1])
    with pytest.raises(ValueError, match="positions must be"):
        rope.build_rope_cos_sin(
            torch.zeros(2, 2, 4), rope_dim=8, theta=1e4, mrope_section=[2, 1, 1]
        )


def test_apply_rope_interleaved_complex_layout_and_norm():
    torch.manual_seed(0)
    x = torch.randn(4, 2, 8)
    positions = torch.arange(4)
    cos, sin = rope.build_rope_cos_sin(
        positions, rope_dim=8, theta=10_000.0, mrope_section=[2, 1, 1]
    )
    out = rope.apply_rope(x, cos, sin)
    assert out.shape == x.shape
    even, odd = x[..., ::2], x[..., 1::2]
    c = cos[:, None, :]
    s = sin[:, None, :]
    expected = torch.cat((even * c - odd * s, odd * c + even * s), dim=-1)
    assert torch.allclose(out, expected, atol=1e-6)
    # Rotation is orthogonal: per-token/head norm is preserved.
    assert torch.allclose(out.norm(dim=-1), x.norm(dim=-1), atol=1e-5)
    # A shared rotation preserves dot products (real/imag halves are a complex layout).
    q, k = torch.randn(4, 3, 8), torch.randn(4, 3, 8)
    q_rot = rope.apply_rope(q, cos, sin)
    k_rot = rope.apply_rope(k, cos, sin)
    assert torch.allclose(
        (q_rot * k_rot).sum(-1), (q * k).sum(-1), atol=1e-4
    )


def test_apply_rope_rejects_shape_mismatches():
    x = torch.randn(4, 2, 8)
    cos, sin = torch.ones(4, 4), torch.zeros(4, 4)
    with pytest.raises(ValueError, match="token count mismatch"):
        rope.apply_rope(x, cos[:3], sin[:3])
    with pytest.raises(ValueError, match="last dim"):
        rope.apply_rope(torch.randn(4, 2, 6), cos, sin)


def _walsh_matrix(n: int) -> torch.Tensor:
    """Recursive normalized Sylvester/Walsh matrix, built independently."""
    if n == 1:
        return torch.ones(1, 1)
    half = _walsh_matrix(n // 2)
    top = torch.cat((half, half), dim=1)
    bottom = torch.cat((half, -half), dim=1)
    return torch.cat((top, bottom), dim=0) / 2**0.5


def test_hadamard_transform_is_normalized_walsh_and_orthogonal():
    torch.manual_seed(1)
    for width in (1, 2, 4, 8, 16):
        x = torch.randn(3, width)
        out = rope.hadamard_transform(x, scale=1.0)
        expected = x @ _walsh_matrix(width).T
        assert torch.allclose(out, expected, atol=1e-5)
        # Orthogonal: H^T H == I.
        h = rope.hadamard_transform(torch.eye(width), scale=1.0)
        assert torch.allclose(h.T @ h, torch.eye(width), atol=1e-5)
        # Scale is applied linearly.
        scaled = rope.hadamard_transform(x, scale=width**-0.5)
        assert torch.allclose(scaled, out * width**-0.5, atol=1e-6)
    with pytest.raises(ValueError, match="power-of-two"):
        rope.hadamard_transform(torch.randn(2, 6))
