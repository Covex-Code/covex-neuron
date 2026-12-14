# SPDX-License-Identifier: Apache-2.0
"""MXFP4 weight tiles -> BF16 in SBUF, exactly (layout: ``mx4.py``).

Per tile of ``[128, n]`` weights (``n / 2`` code bytes per partition):

    decode   3 Vector Engine instructions on 32-bit words (8 weights per word):
               lo  = (w << 2) & 0x9C9C9C9C
               t   = (w >> 4) & 0x04040404
               hi  = (w & 0x98989898) | t
             -> FP8 e4m3 bytes, value code * 2**-6 (lo: columns [0, n/2), hi: [n/2, n))
    scale    1 elementwise multiply, FP8 x BF16 -> BF16 (Vector or GpSimd Engine):
               w_bf16 = fp8 * 2**(s - 121) = code * 2**(s - 127)

The BF16 scale tile, bits ``(s + 6) << 7``, is built once per super-tile of 128 blocks
and serves all of its tiles. Every product is a power-of-two multiple of an FP4 value,
so it is exact in BF16 for ``2 <= s <= 248`` (``mx4.check_scales``).

Cost per weight, in lane-steps (one 32-bit element per lane per step): decode 3/8 on the
Vector Engine; multiply 1, on the Vector or the GpSimd Engine; scale tile 1/32 (1/16 when
K < 4096).
"""

from __future__ import annotations

import nki.isa as nisa
import nki.language as nl

LO_MASK = 0x9C9C9C9C
HI_KEEP = 0x98989898
HI_M = 0x04040404

_SIZE = {nl.uint8: 1, nl.int8: 1, nl.float8_e4m3: 1, nl.float8_e4m3fn: 1, nl.float8_e5m2: 1,
         nl.uint16: 2, nl.int16: 2, nl.bfloat16: 2, nl.float16: 2,
         nl.uint32: 4, nl.int32: 4, nl.float32: 4}


def _per_part(t) -> int:
    """Elements per partition of an SBUF tile (its own dtype)."""
    n = 1
    for d in t.shape[1:]:
        n *= d
    return n


def _per_part_words(t) -> int:
    nbytes = _per_part(t) * _SIZE[t.dtype]
    assert nbytes % 4 == 0, (t.shape, t.dtype)
    return nbytes // 4


def _words(t, nparts, rows, row_words, width, offset):
    """``[nparts, rows, width]`` 32-bit words of tile ``t``: ``width`` words from word ``offset`` of
    each of ``rows`` rows (``row_words`` apart) on every partition."""
    return t.ap(pattern=[[_per_part_words(t), nparts], [row_words, rows], [1, width]], offset=offset,
                dtype=nl.uint32)


def build_scale(dst, src, nparts: int, n: int):
    """``src`` uint8 E8M0 ``[nparts, n]`` -> ``dst`` BF16 ``[nparts, n]`` holding ``2**(s - 121)``.

    The bits ``(s + 6) * 128`` are computed in float32 (exact) and written through a uint16
    view of ``dst``."""
    d16 = dst.ap(pattern=[[_per_part(dst), nparts], [1, n]], offset=0, dtype=nl.uint16)
    nisa.tensor_scalar(dst=d16, data=src[0:nparts, 0:n], op0=nl.add, operand0=6.0, op1=nl.multiply,
                       operand1=128.0)


def decode(dst8, src, n: int, rows: int = 1, nparts: int = 128):
    """Code bytes -> FP8 e4m3 bytes (``code * 2**-6``), three Vector Engine instructions.

    Args:
        dst8: FP8 tile; row r of ``n`` bytes at byte ``r * n`` of each partition.
        src: code tile (any dtype); row r of ``n / 2`` bytes at byte ``r * n / 2``.
        n: weights per row (a multiple of 16).

    The hi half is built in place: ``t`` goes to its destination first, then the
    third instruction reads it back (same element) and ORs in the kept bits.
    """
    assert n % 16 == 0, n
    nw = n // 8  # code words per row = output words per half row
    s = _words(src, nparts, rows, nw, nw, 0)
    lo = _words(dst8, nparts, rows, 2 * nw, nw, 0)
    hi = _words(dst8, nparts, rows, 2 * nw, nw, nw)
    nisa.tensor_scalar(dst=lo, data=s, op0=nl.left_shift, operand0=2, op1=nl.bitwise_and, operand1=LO_MASK)
    nisa.tensor_scalar(dst=hi, data=s, op0=nl.right_shift, operand0=4, op1=nl.bitwise_and, operand1=HI_M)
    nisa.scalar_tensor_tensor(dst=hi, data=s, op0=nl.bitwise_and, operand0=HI_KEEP, op1=nl.bitwise_or, operand1=hi)


def apply_scale(dst, src8, scale, n: int, rows: int = 1, nparts: int = 128, engine=nisa.engine.vector,
                vector_cols: int | None = None):
    """``dst`` BF16 = ``src8`` FP8 x ``scale`` BF16 ``[nparts, n]``, one instruction per row: the
    ``rows`` rows (tiles of one super-tile) share the scale row.

    ``vector_cols``: split each row, the first ``vector_cols`` columns on the Vector Engine and
    the rest on GpSimd (``engine`` is then ignored)."""
    for r in range(rows):
        if vector_cols is None:
            parts = [(0, n, engine)]
        else:
            parts = [(0, vector_cols, nisa.engine.vector), (vector_cols, n - vector_cols, nisa.engine.gpsimd)]
        for c0, w, eng in parts:
            if w <= 0:
                continue
            nisa.tensor_tensor(dst=_row(dst, nparts, r * n + c0, w), data1=_row(src8, nparts, r * n + c0, w),
                               data2=scale[0:nparts, c0:c0 + w], op=nl.multiply, engine=eng)


def _row(t, nparts, offset, n):
    return t.ap(pattern=[[_per_part(t), nparts], [1, n]], offset=offset)
