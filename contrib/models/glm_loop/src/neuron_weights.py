# SPDX-License-Identifier: Apache-2.0
"""MXFP8 dequantizing weight loaders for the GLM-5.4 Neuron path (P3).

The released GLM-5.4 checkpoint stores most linear weights as ``F8_E4M3``
with one ``U8`` UE8M0 scale per ``[1, 32]`` column block
(``weight * 2 ** (scale - 127)``). These loaders read only the rows/columns a
TP/EP rank owns, dequantize them to float32, slice the exact local range and
cast to the parameter dtype once at load time. The forward pass never
dequantizes.

The transform functions accept either safetensors ``PySafeSlice`` objects or
plain ``torch.Tensor`` values for the same shapes, so the arithmetic can be
unit-tested on CPU without vllm-neuron or a checkpoint.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

FP8_DTYPES = tuple(
    getattr(torch, name)
    for name in ("float8_e4m3fn", "float8_e4m3fnuz")
    if hasattr(torch, name)
)


def scale_to_float(scale: torch.Tensor) -> torch.Tensor:
    """Convert a UE8M0/E8M0 scale tensor to float32."""
    e8m0 = getattr(torch, "float8_e8m0fnu", None)
    if e8m0 is not None and scale.dtype == e8m0:
        return scale.to(torch.float32)
    if scale.dtype in (torch.uint8,):
        exponent = scale.contiguous().to(torch.float32)
        return torch.exp2(exponent - 127.0)
    if scale.dtype == torch.int8:
        exponent = scale.contiguous().view(torch.uint8).to(torch.float32)
        return torch.exp2(exponent - 127.0)
    return scale.to(torch.float32)


def _shape(t) -> list[int]:
    return list(t.shape) if isinstance(t, torch.Tensor) else list(t.get_shape())


def _dtype(t) -> torch.dtype:
    if isinstance(t, torch.Tensor):
        return t.dtype
    # Read one element to get the torch dtype of a safetensors slice.
    return t[tuple(slice(0, 1) for _ in t.get_shape())].dtype


def _bounds(span: tuple[int, int] | None, size: int) -> tuple[int, int]:
    if span is None:
        return 0, size
    start, stop = span
    if not (0 <= start <= stop <= size):
        raise ValueError(
            f"Slice [{start}, {stop}) is outside the dimension of size {size}. "
            "Check the shard arithmetic of the parameter."
        )
    return start, stop


def read_dequantized(
    weight_slice,
    scale_slice=None,
    rows: tuple[int, int] | None = None,
    cols: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Read a 2-D checkpoint weight range and dequantize it to float32.

    ``rows`` and ``cols`` are ranges in the dequantized weight's dimensions.
    For MXFP8 weights, only the covering scale blocks are read.
    """
    shape = _shape(weight_slice)
    if len(shape) != 2:
        raise ValueError(
            f"Weight has shape {shape}. The dequantizer supports 2-D weights only."
        )
    dtype = _dtype(weight_slice)
    r0, r1 = _bounds(rows, shape[0])
    c0, c1 = _bounds(cols, shape[1])

    if scale_slice is None:
        if dtype in FP8_DTYPES:
            raise ValueError(
                f"Weight dtype {dtype} needs a scale, but the mapping gives no "
                "scale key. Add the *_scale_inv key to the parameter mapping."
            )
        return weight_slice[r0:r1, c0:c1].to(torch.float32)

    if dtype not in FP8_DTYPES:
        raise ValueError(
            f"Weight dtype {dtype} has a scale, but it is not FP8. Check the "
            "quantization format of the checkpoint."
        )

    scale_shape = _shape(scale_slice)
    if len(scale_shape) != 2 or scale_shape[0] != shape[0]:
        raise ValueError(
            f"MXFP8 scale shape {scale_shape} does not match weight shape {shape}"
        )
    block_r = shape[0] // scale_shape[0] if scale_shape[0] else 0
    block_c = shape[1] // scale_shape[1] if scale_shape[1] else 0
    if block_r < 1 or block_c < 1:
        raise ValueError(
            f"Invalid MXFP8 block size from weight {shape} and scale {scale_shape}"
        )

    br0, br1 = r0 // block_r, -(-r1 // block_r)
    bc0, bc1 = c0 // block_c, -(-c1 // block_c)
    wr0, wr1 = br0 * block_r, min(br1 * block_r, shape[0])
    wc0, wc1 = bc0 * block_c, min(bc1 * block_c, shape[1])
    w = weight_slice[wr0:wr1, wc0:wc1].to(torch.float32)
    s = scale_to_float(scale_slice[br0:br1, bc0:bc1])
    s = s.repeat_interleave(block_r, dim=0)[: wr1 - wr0]
    s = s.repeat_interleave(block_c, dim=1)[:, : wc1 - wc0]
    return (w * s)[r0 - wr0 : r1 - wr0, c0 - wc0 : c1 - wc0]


class FallbackWeightLoader:
    """Small stand-in for ``vllm_neuron.utils.weight_loader.SafetensorsWeightLoader``."""

    def __init__(self, transform: Callable | None = None) -> None:
        self.transform = transform

    def load(self, slices, rank: int) -> torch.Tensor:
        if self.transform is not None:
            return self.transform(slices, rank).contiguous()
        if len(slices) != 1:
            raise ValueError(
                "FallbackWeightLoader without transform expects one slice, got "
                f"{len(slices)}"
            )
        return slices[0][:].contiguous()


def _make_loader(transform: Callable):
    try:
        from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader

        return SafetensorsWeightLoader(transform)
    except Exception:
        return FallbackWeightLoader(transform)


def dequant_loader(
    dtype: torch.dtype,
    rows_fn: Callable[[int], tuple[int, int]] | None = None,
    cols_fn: Callable[[int], tuple[int, int]] | None = None,
):
    """Loader for a (possibly MXFP8) 2-D weight with optional row/column slice."""

    def transform(slices, rank):
        scale = slices[1] if len(slices) > 1 else None
        rows = rows_fn(rank) if rows_fn is not None else None
        cols = cols_fn(rank) if cols_fn is not None else None
        return read_dequantized(slices[0], scale, rows=rows, cols=cols).to(dtype)

    return _make_loader(transform)


def stacked_dequant_loader(
    dtype: torch.dtype,
    *,
    rows_fn: Callable[[int], tuple[int, int]] | None = None,
    cols_fn: Callable[[int], tuple[int, int]] | None = None,
    with_scale: bool = True,
    transpose_last2: bool = False,
):
    """Loader that stacks several (weight[, scale]) tensors on a new dim 0.

    ``transpose_last2`` stores each expert matrix as its matmul-ready
    transpose (no HBM weight-copy intermediate in the compiled Neuron graph).
    """

    def transform(slices, rank):
        if with_scale and len(slices) % 2:
            raise ValueError(
                f"Stacked loader got {len(slices)} checkpoint keys. Supply "
                "weight and scale keys in pairs."
            )
        rows = rows_fn(rank) if rows_fn is not None else None
        cols = cols_fn(rank) if cols_fn is not None else None
        step = 2 if with_scale else 1
        out = [
            read_dequantized(
                slices[i], slices[i + 1] if with_scale else None, rows=rows, cols=cols
            ).to(dtype)
            for i in range(0, len(slices), step)
        ]
        stacked = torch.stack(out, dim=0)
        if transpose_last2:
            stacked = stacked.transpose(-1, -2).contiguous()
        return stacked

    return _make_loader(transform)


def plain_loader(dtype: torch.dtype, *, cols_fn=None):
    """Loader for an unquantized tensor (optionally column-sharded)."""

    def transform(slices, rank):
        tensor = slices[0]
        if cols_fn is not None:
            c0, c1 = cols_fn(rank)
            tensor = tensor[:, c0:c1]
        return tensor[:].to(dtype)

    return _make_loader(transform)


def qkv_a_loader(
    dtype: torch.dtype,
    *,
    cols_fn: Callable[[int], tuple[int, int]],
):
    """Loader for the combined ``[q_a_proj | kv_a_proj_with_mqa]`` weight.

    The checkpoint slices are either ``[q_weight, kv_weight]`` (BF16
    checkpoint) or ``[q_weight, q_scale, kv_weight, kv_scale]`` (MXFP8), both
    column-sharded by the same input-column range.
    """

    def transform(slices, rank):
        cols = cols_fn(rank)
        if len(slices) == 4:
            q = read_dequantized(slices[0], slices[1], cols=cols)
            kv = read_dequantized(slices[2], slices[3], cols=cols)
        elif len(slices) == 2:
            q = read_dequantized(slices[0], None, cols=cols)
            kv = read_dequantized(slices[1], None, cols=cols)
        else:
            raise ValueError(
                "qkv_a loader expects 2 (BF16) or 4 (MXFP8) checkpoint keys, "
                f"got {len(slices)}"
            )
        return torch.cat((q, kv), dim=0).to(dtype)

    return _make_loader(transform)


__all__ = [
    "FallbackWeightLoader",
    "dequant_loader",
    "plain_loader",
    "qkv_a_loader",
    "read_dequantized",
    "scale_to_float",
    "stacked_dequant_loader",
]
