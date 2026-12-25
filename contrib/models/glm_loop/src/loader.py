# SPDX-License-Identifier: Apache-2.0
"""GLM-5.4 MXFP8 / BF16 weight dequantization for the CPU/P1 path.

Released GLM-5.4 linears are ``F8_E4M3`` weights with one ``U8`` UE8M0 scale
per ``[1, block_cols]`` block (``block_cols=32``): the stored scale byte is the
biased exponent ``e + 127`` and each block value is
``float8_value * 2 ** (scale_byte - 127)``. Norms, embeddings, the LM head,
router gates and indexer ``k_norm``/``weights_proj`` stay BF16; the router
correction bias is FP32.

The P1 CPU attention/indexer parity tests use ``dequantize_state_dict`` to turn
a checkpoint-like dict of FP8 weights + scale tensors into full-precision
computation; the Neuron device loader (P3) consumes the same tensors directly.
"""

from __future__ import annotations

import torch


def _float8_values(weight: torch.Tensor) -> torch.Tensor:
    """Return FP32 values for a ``float8_e4m3fn`` weight or its raw ``uint8`` bytes."""
    if weight.dtype == torch.uint8:
        if not hasattr(torch, "float8_e4m3fn"):
            raise RuntimeError("torch.float8_e4m3fn is required to decode MXFP8 bytes")
        values = weight.view(torch.float8_e4m3fn)
    elif getattr(torch, "float8_e4m3fn", None) is not None and weight.dtype == torch.float8_e4m3fn:
        values = weight
    else:
        raise ValueError(
            "MXFP8 weight must be float8_e4m3fn (or raw uint8 bytes), got "
            f"{weight.dtype}"
        )
    return values.float()


def dequantize_mxfp8_weight(
    weight: torch.Tensor,
    scale_inv: torch.Tensor,
    *,
    block_cols: int = 32,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize one MXFP8 2-D weight with its UE8M0 ``*_scale_inv`` tensor.

    Args:
        weight: ``[rows, cols]`` ``F8_E4M3`` (or raw ``uint8`` bytes).
        scale_inv: ``[rows, ceil(cols / block_cols)]`` ``uint8`` scale exponents.
        block_cols: Number of columns sharing one scale (GLM-5.4: 32).
        out_dtype: Output dtype.
    """
    if block_cols < 1:
        raise ValueError(f"block_cols must be positive, got {block_cols}")
    if weight.ndim != 2:
        raise ValueError(f"MXFP8 weight must be 2-D, got shape {tuple(weight.shape)}")
    if scale_inv.ndim != 2:
        raise ValueError(
            f"scale_inv must be 2-D, got shape {tuple(scale_inv.shape)}"
        )
    rows, cols = weight.shape
    expected_blocks = (cols + block_cols - 1) // block_cols
    if tuple(scale_inv.shape) != (rows, expected_blocks):
        raise ValueError(
            f"scale_inv shape {tuple(scale_inv.shape)} does not match weight "
            f"{tuple(weight.shape)} with block_cols={block_cols} "
            f"(expected {(rows, expected_blocks)})"
        )
    values = _float8_values(weight)
    if scale_inv.dtype != torch.uint8:
        raise ValueError(f"scale_inv must be uint8 UE8M0 bytes, got {scale_inv.dtype}")
    exponent = scale_inv.to(torch.int32) - 127
    column_block = torch.arange(cols, device=values.device) // block_cols
    scale = torch.exp2(exponent.float()[:, column_block])
    return (values * scale).to(out_dtype)


def dequantize_state_dict(
    state_dict: dict[str, torch.Tensor],
    *,
    block_cols: int = 32,
    out_dtype: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor]:
    """Convert a checkpoint-like state dict to full-precision weights.

    Every ``<name>_scale_inv`` tensor is paired with ``<name>`` and removed from
    the output; weights without a scale are only cast to ``out_dtype``.
    """
    scales: dict[str, torch.Tensor] = {}
    for name, tensor in state_dict.items():
        if name.endswith("_scale_inv"):
            base = name[: -len("_scale_inv")]
            if base not in state_dict:
                raise ValueError(f"{name} has no matching weight tensor {base}")
            scales[base] = tensor
    out: dict[str, torch.Tensor] = {}
    for name, tensor in state_dict.items():
        if name.endswith("_scale_inv"):
            continue
        scale = scales.get(name)
        if scale is not None:
            out[name] = dequantize_mxfp8_weight(
                tensor, scale, block_cols=block_cols, out_dtype=out_dtype
            )
        else:
            out[name] = tensor.to(out_dtype)
    return out
