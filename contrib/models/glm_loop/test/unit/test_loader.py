# SPDX-License-Identifier: Apache-2.0
"""CPU tests for GLM-5.4 MXFP8 / BF16 weight dequantization."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch


def _local_src():
    name = "contrib_glm_loop_local_src_loader"
    if name not in sys.modules:
        path = Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _local_src()
loader = _local_src.src_module("loader")


def _fp8_bytes(values: torch.Tensor) -> torch.Tensor:
    return values.to(torch.float8_e4m3fn).view(torch.uint8)


def test_dequantize_mxfp8_block_scaling():
    # 2 rows x 40 cols: 2 blocks of 32 columns (last block has 8 columns).
    weight_vals = torch.arange(1, 81, dtype=torch.float32).reshape(2, 40) / 8.0
    raw = _fp8_bytes(weight_vals)
    scale = torch.tensor([[127, 128], [126, 129]], dtype=torch.uint8)
    out = loader.dequantize_mxfp8_weight(raw, scale, block_cols=32)
    factors = torch.tensor(
        [[1.0] * 32 + [2.0] * 8, [0.5] * 32 + [4.0] * 8], dtype=torch.float32
    )
    expected = weight_vals.to(torch.float8_e4m3fn).float() * factors
    assert out.shape == (2, 40)
    assert out.dtype == torch.float32
    assert torch.allclose(out, expected)

    # float8_e4m3fn input works without the uint8 view, and out_dtype is honored.
    fp8 = weight_vals.to(torch.float8_e4m3fn)
    out_bf16 = loader.dequantize_mxfp8_weight(
        fp8, scale, block_cols=32, out_dtype=torch.bfloat16
    )
    assert out_bf16.dtype == torch.bfloat16
    assert torch.allclose(out_bf16.float(), expected, atol=1e-2)


def test_dequantize_mxfp8_validation():
    raw = torch.zeros(2, 40, dtype=torch.uint8)
    with pytest.raises(ValueError, match="scale_inv shape"):
        loader.dequantize_mxfp8_weight(raw, torch.zeros(2, 1, dtype=torch.uint8))
    with pytest.raises(ValueError, match="scale_inv must be uint8"):
        loader.dequantize_mxfp8_weight(raw, torch.zeros(2, 2))
    with pytest.raises(ValueError, match="2-D"):
        loader.dequantize_mxfp8_weight(
            torch.zeros(4, dtype=torch.uint8), torch.zeros(1, 1, dtype=torch.uint8)
        )
    with pytest.raises(ValueError, match="float8_e4m3fn"):
        loader.dequantize_mxfp8_weight(
            torch.zeros(2, 40), torch.zeros(2, 2, dtype=torch.uint8)
        )
    with pytest.raises(ValueError, match="block_cols"):
        loader.dequantize_mxfp8_weight(raw, torch.zeros(2, 2, dtype=torch.uint8), block_cols=0)


def test_dequantize_state_dict_mixed_formats():
    vals = torch.arange(1, 41, dtype=torch.float32).reshape(1, 40)
    raw = _fp8_bytes(vals)
    scale = torch.tensor([[127, 128]], dtype=torch.uint8)
    bf16 = torch.tensor([1.5, 2.5], dtype=torch.bfloat16)
    f32 = torch.tensor([0.25], dtype=torch.float32)
    state = {
        "a.weight": raw,
        "a.weight_scale_inv": scale,
        "b.norm.weight": bf16,
        "c.bias": f32,
    }
    out = loader.dequantize_state_dict(state)
    assert set(out) == {"a.weight", "b.norm.weight", "c.bias"}
    assert out["a.weight"].dtype == torch.float32
    fp8_vals = vals.to(torch.float8_e4m3fn).float()
    expected = torch.cat((fp8_vals[:, :32], fp8_vals[:, 32:] * 2.0), dim=-1)
    assert torch.allclose(out["a.weight"], expected)
    assert torch.equal(out["b.norm.weight"], bf16.float())
    assert torch.equal(out["c.bias"], f32)
    with pytest.raises(ValueError, match="no matching weight"):
        loader.dequantize_state_dict({"only.weight_scale_inv": scale})


def test_mxfp8_round_trip_of_random_weights():
    """Quantize a random matrix to MXFP8 and check dequantized error is small."""
    torch.manual_seed(2)
    w = torch.randn(4, 40, dtype=torch.float32) * 0.5
    block_cols = 32
    padded = torch.zeros(4, 64)
    padded[:, :40] = w
    view = padded.reshape(4, 2, block_cols)
    max_abs = view.abs().amax(-1).clamp_min(1e-12)
    exp = torch.ceil(torch.log2(max_abs / 448.0)).clamp(-120, 120)
    scaled = view / torch.exp2(exp)[:, :, None]
    fp8 = scaled.to(torch.float8_e4m3fn).reshape(4, 64)[:, :40].contiguous()
    raw = fp8.view(torch.uint8)
    scale_exp = (exp + 127).to(torch.uint8)
    deq = loader.dequantize_mxfp8_weight(raw, scale_exp, block_cols=32)
    rel = (deq - w).abs().max() / w.abs().max()
    assert rel < 0.1
