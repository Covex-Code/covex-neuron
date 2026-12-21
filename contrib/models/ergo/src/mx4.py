# SPDX-License-Identifier: Apache-2.0
"""Native MXFP4 expert weights for the MoE kernels: host-side layout.

The checkpoint stores each routed-expert weight as MXFP4: a 4-bit FP4 e2m1 code
per weight and one UE8M0 exponent ``s`` per 32 inputs (``mxfp4.py``). Here the
experts stay in that format in HBM (4.25 bits per weight); the kernels turn each
tile into BF16 in SBUF (``kernels/mx4_convert.py``), so every weight keeps its
exact value, ``code * 2**(s - 127)``, and no block is set to zero.

Two choices make the conversion cheap; both are made once, at load time.

1. **Byte layout.** A tile row's columns are split into two halves; byte ``c``
   holds column ``c`` (first half, "lo") and column ``c + n/2`` ("hi"), with the
   bits placed so that each code becomes an FP8 e4m3 byte (value ``code * 2**-6``)
   with few Vector Engine steps on 32-bit words (4 bytes at a time):

       code bits:  s e1 e0 m                 (FP4 e2m1, s = sign)
       byte bits:  7   6   5   4   3   2   1   0
                   s2  m2  s1  e12 e02 e11 e01 m1      (1 = lo code, 2 = hi code)

       lo e4m3 = (w << 2) & 0x9C                     -> s1 . . e11 e01 m1 . .
       hi e4m3 = (w & 0x98) | ((w >> 4) & 0x04)      -> s2 . . e12 e02 m2 . .

   e4m3 holds every FP4 value times ``2**-6`` exactly, including 0 and the
   subnormal 0.5, so no case needs a mask.

2. **Block order along the contraction dim.** The per-32 scale depends on the
   output column and on the input block, so it varies along both dims of a
   ``[k, n]`` weight tile. The kernels contract over the partitions, and the
   order of the k rows over partitions is free (the token rows follow the same
   order). Partition ``p`` of every tile in a "super-tile" of 128 blocks takes
   a row of block ``p``: tile ``j`` holds rows ``32 p + j``. Then all 32 tiles of
   the super-tile share one ``[128, n]`` scale tile, built once. With fewer than
   128 blocks (``K < 4096``), each block covers ``R = 128 / G`` partitions:
   see ``row_of``.
"""

from __future__ import annotations

import torch

MX_BLOCK = 32
P = 128
FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
SCALE_MIN, SCALE_MAX = 2, 248  # E8M0 range the BF16 scale tile handles exactly (see kernels/mx4_convert.py)


def codes_from_checkpoint(blocks: torch.Tensor) -> torch.Tensor:
    """Checkpoint ``blocks`` uint8 ``[..., n, k / 2]`` (even input in the low nibble) ->
    codes uint8 ``[..., n, k]`` (values 0..15)."""
    assert blocks.dtype == torch.uint8
    lo, hi = blocks & 0xF, blocks >> 4
    return torch.stack((lo, hi), dim=-1).flatten(-2)


def place(lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    """Two code tensors (uint8 0..15) -> bytes in the layout above."""
    lo, hi = lo.to(torch.uint8), hi.to(torch.uint8)
    return ((lo & 8) << 2) | (lo & 7) | ((hi & 8) << 4) | ((hi & 1) << 6) | ((hi & 6) << 2)


def pack_codes(codes_kn: torch.Tensor, n_shards: int = 1) -> torch.Tensor:
    """Codes ``[..., k, n]`` (contraction dim first, as the kernels read weights) ->
    bytes ``[..., k, n / 2]``. The last dim splits into ``n_shards`` equal parts (one
    per physical core); within each part, column ``c`` pairs with ``c + part / 2``."""
    *lead, k, n = codes_kn.shape
    assert n % (2 * n_shards) == 0, (n, n_shards)
    c = codes_kn.reshape(*lead, k, n_shards, 2, n // n_shards // 2)
    return place(c[..., 0, :], c[..., 1, :]).reshape(*lead, k, n // 2)


def safe_scales(scales: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
    """The checkpoint ``scales`` ``[..., n, k / 32]`` the kernel may use, for ``codes`` ``[..., n, k]``.

    An all-zero block (codes 0 or 8 only) with a finite exponent is 0 whatever the exponent,
    so its exponent is set to 127: one the BF16 scale tile cannot hold must not reach the
    kernel (s = 249 makes ``2**(s - 121)`` infinite and 0 x inf is NaN). Refused: exponent 255
    (NaN in the MX spec: the whole block is NaN) and, in a block with a nonzero code, an
    exponent outside ``[SCALE_MIN, SCALE_MAX]``."""
    n_nan = int((scales == 255).sum())
    assert n_nan == 0, f"{n_nan} MXFP4 blocks have exponent 255 (NaN)"
    nonzero = (codes & 7).reshape(*codes.shape[:-1], -1, MX_BLOCK).amax(-1) > 0
    out = torch.where(nonzero, scales, torch.full_like(scales, 127))
    n = int(((out < SCALE_MIN) | (out > SCALE_MAX)).sum())
    assert n == 0, f"{n} MXFP4 blocks with nonzero codes have an exponent outside [{SCALE_MIN}, {SCALE_MAX}]"
    return out


def scales_t(scales_nk: torch.Tensor) -> torch.Tensor:
    """Checkpoint ``scales`` uint8 ``[..., n, k / 32]`` -> ``[..., k / 32, n]`` (one row per block)."""
    return scales_nk.transpose(-1, -2).contiguous()


def tiling(k: int) -> tuple[int, int, int, int]:
    """For a contraction of ``k`` rows: ``(Gs, R, J, NS)`` = blocks per super-tile, partitions
    per block, tiles per super-tile, super-tiles."""
    G = k // MX_BLOCK
    assert k % MX_BLOCK == 0 and (G % P == 0 or P % G == 0), k
    Gs = min(G, P)
    R = P // Gs
    J = MX_BLOCK // R
    return Gs, R, J, G // Gs


def row_of(k: int, b: int, j: int, p: int) -> int:
    """The weight row (input index) that partition ``p`` of tile ``j`` of super-tile ``b`` holds."""
    Gs, _, J, _ = tiling(k)
    return MX_BLOCK * (Gs * b + p % Gs) + J * (p // Gs) + j


def tile_rows(k: int) -> torch.Tensor:
    """``[NS * J * 128]`` weight rows in kernel order (super-tile, tile, partition)."""
    _, _, J, NS = tiling(k)
    return torch.tensor([row_of(k, b, j, p) for b in range(NS) for j in range(J) for p in range(P)])


def unpack_codes(packed: torch.Tensor) -> torch.Tensor:
    """Inverse of ``pack_codes`` (``n_shards=1``): uint8 ``[..., k, n / 2]`` -> codes
    uint8 ``[..., k, n]`` (values 0..15)."""
    assert packed.dtype == torch.uint8
    lo = ((packed >> 2) & 8) | (packed & 7)
    hi = ((packed >> 4) & 8) | ((packed >> 2) & 6) | ((packed >> 6) & 1)
    return torch.cat((lo, hi), dim=-1)


def pack_expert_codes(blocks: torch.Tensor, n_shards: int = 1) -> torch.Tensor:
    """One expert's checkpoint ``blocks`` uint8 ``[out, in / 2]`` -> packed codes.

    ``n_shards=1`` returns ``[in, out / 2]`` (down weight); ``n_shards > 1`` returns
    ``[n_shards, in, out / (2 * n_shards)]`` (up weight, split across physical cores).
    """
    codes = codes_from_checkpoint(blocks)  # [out, in]
    out_dim, in_dim = codes.shape
    kn = codes.t().contiguous()
    if n_shards == 1:
        return pack_codes(kn)
    assert out_dim % (2 * n_shards) == 0, (out_dim, n_shards)
    return pack_codes(kn.reshape(in_dim, n_shards, out_dim // n_shards).transpose(0, 1).contiguous())


def pack_expert_scales(blocks: torch.Tensor, scales: torch.Tensor, n_shards: int = 1) -> torch.Tensor:
    """One expert's checkpoint ``blocks`` and ``scales`` -> validated E8M0 scales.

    Calls ``safe_scales`` (all-zero blocks get exponent 127; exponent 255 and out-of-range
    nonzero exponents are refused). ``n_shards=1`` returns ``[in / 32, out]``;
    ``n_shards > 1`` returns ``[n_shards, in / 32, out / n_shards]``.
    """
    codes = codes_from_checkpoint(blocks)
    sc = scales_t(safe_scales(scales, codes))  # [in / 32, out]
    if n_shards == 1:
        return sc
    k_blk, out_dim = sc.shape
    assert out_dim % n_shards == 0, (out_dim, n_shards)
    return sc.reshape(k_blk, n_shards, out_dim // n_shards).transpose(0, 1).contiguous()


def dequant_packed_kn(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Exact float32 ``[k, n]`` from one expert's packed codes and validated E8M0 scales.

    Accepts unsharded (``[k, n / 2]``, ``[k / 32, n]``) or core-sharded
    (``[S, k, n / (2 S)]``, ``[S, k / 32, n / S]``) tensors.
    """
    codes = unpack_codes(packed)
    if codes.ndim == 3:
        n_sh, k, nh = codes.shape
        codes = codes.transpose(0, 1).reshape(k, n_sh * nh)
        scales = scales.transpose(0, 1).reshape(scales.shape[1], n_sh * nh)
    lut = torch.tensor(FP4_VALUES, dtype=torch.float32, device=codes.device)
    vals = lut[codes.long()]
    exp = (scales.to(torch.int32) - 127).repeat_interleave(MX_BLOCK, dim=0)
    return vals * torch.exp2(exp.to(torch.float32))


def dequant_kn(codes_nk: torch.Tensor, scales_nk: torch.Tensor) -> torch.Tensor:
    """Exact reference: codes ``[..., n, k]`` and scales ``[..., n, k / 32]`` -> float32
    ``[..., k, n]`` = ``code * 2**(s - 127)`` (the same values as ``mxfp4.mxfp4_dequant_reference``)."""
    lut = torch.tensor(FP4_VALUES, dtype=torch.float32, device=codes_nk.device)
    v = lut[codes_nk.long()]
    e = (scales_nk.to(torch.int32) - 127).repeat_interleave(MX_BLOCK, dim=-1)
    return torch.ldexp(v, e).transpose(-1, -2).contiguous()
