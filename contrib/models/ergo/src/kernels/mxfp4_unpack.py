# SPDX-License-Identifier: Apache-2.0
"""Bit-exact Zero-LUT 4-Lane SIMD MXFP4 -> FP8 (e4m3) On-Chip Unpack (K4, Opt 11).

Keeps routed experts MXFP4-resident in HBM (4.25 b/weight instead of 8 b/weight,
saving ~505 GB HBM node-wide on trn2.48xlarge) and expands to ``nl.float8_e4m3``
in SBUF on the fly. Strictly gated behind ``VLLM_NEURON_ERGO_MXFP4_RESIDENT=1``
(default OFF until ``benchmarks/ergo_mxfp4_unpack_bench.py`` passes the
``< 61.5 us/expert`` / ``>= 275 G elem/s`` hardware gate on Trn2).

Bit-exact zero-LUT math for all 16 FP4 e2m1 codes x 14 binades (shift in [-8, 5]):
  * ``base_e4m3 = ((nib & 0x8) << 4) | ((nib & 0x7) << 2)``
    decodes to ``FP4_value * 2^-6`` bit-exactly for all 16 codes.
  * For normal FP4 (``mag >= 2``) and ``shift >= -6`` (12 of 14 binades),
    adding ``ebias = (shift + 6) << 3`` in 4-lane uint32 SIMD directly shifts
    the e4m3 exponent by ``shift + 6``, canceling ``2^-6`` and applying ``2^shift``.
  * Branchless masks handle ``mag == 0`` (±0.0), ``mag == 1`` (±0.5), and deep
    subnormals ``shift in {-7, -8}`` with 100% bit-exact equality to
    ``mxfp4_to_fp8_rows``.
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl
import torch

from ..mxfp4 import MAX_SHIFT, MIN_SHIFT, MX_BLOCK


def pack_mxfp4_for_resident(
    blocks: torch.Tensor, scales: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Prepare load-time MXFP4-resident tensors for one expert ``[R, K]``.

    Returns:
        ``(blocks_u8 [R, K//2], rel_shift_i8 [R, K//32], row_scale_f32 [R], n_clamped)``
        where ``rel_shift_i8`` holds ``s_b - S_row`` in ``[-8, 5]``, or ``-128``
        for blocks flushed to zero (``s_b - S_row < -8``).
    """
    assert blocks.dtype == torch.uint8 and scales.dtype == torch.uint8
    s = scales.to(torch.int16)
    S = s.amax(dim=-1, keepdim=True) - MAX_SHIFT  # [R, 1]
    shift = s - S  # [R, K//32] <= 5
    under = shift < MIN_SHIFT
    n_clamped = int(under.sum().item())
    rel_shift = torch.where(under, torch.full_like(shift, -128), shift).to(torch.int8)
    row_scale = torch.exp2((S.squeeze(-1) - 127).to(torch.float32))
    return blocks.contiguous(), rel_shift.contiguous(), row_scale.contiguous(), n_clamped


def mxfp4_unpack_zero_lut_torch(
    blocks: torch.Tensor, rel_shift: torch.Tensor
) -> torch.Tensor:
    """Bit-exact branchless zero-LUT MXFP4 -> e4m3 unpack (all 224 combinations).

    Matches ``mxfp4_to_fp8_rows`` bit-for-bit on every ``(FP4_code, shift)`` pair
    including ``±0.0``, ``±0.5``, deep subnormals ``shift in {-7, -8}``, and
    out-of-window flushed blocks (``rel_shift == -128`` -> ``0x00``).
    """
    *lead, R, Kh = blocks.shape
    K = Kh * 2
    lo = blocks & 0x0F
    hi = (blocks >> 4) & 0x0F
    nib = torch.stack((lo, hi), dim=-1).reshape(*lead, R, K).to(torch.int32)
    sh = rel_shift.to(torch.int32).repeat_interleave(MX_BLOCK, dim=-1)  # [..., R, K]

    flushed = sh < MIN_SHIFT
    sign = (nib & 0x8) << 4  # 0x00 or 0x80
    mag = nib & 0x7  # 0..7
    base_mag = mag << 2  # 0x00, 0x04, 0x08, 0x0C, 0x10, 0x14, 0x18, 0x1C

    # Fast path (normal FP4 mag >= 2, shift >= -6): base_mag + ((sh + 6) << 3)
    fast_mag = base_mag + ((sh + 6) << 3)

    # mag == 0 -> 0x00 (preserves sign bit for -0.0 like mxfp4_to_fp8_rows)
    out_mag = torch.where(mag == 0, torch.zeros_like(fast_mag), fast_mag)

    # mag == 1 (0.5 * 2^sh):
    #   sh >= -5: normal e4m3 ((sh + 6) << 3)
    #   sh == -6: subnormal 0x04 (2^-7)
    #   sh == -7: subnormal 0x02 (2^-8)
    #   sh == -8: subnormal 0x01 (2^-9)
    m1_val = torch.where(
        sh >= -5,
        (sh + 6) << 3,
        torch.where(
            sh == -6,
            torch.full_like(sh, 0x04),
            torch.where(sh == -7, torch.full_like(sh, 0x02), torch.full_like(sh, 0x01)),
        ),
    )
    out_mag = torch.where(mag == 1, m1_val, out_mag)

    # Deep subnormals for mag >= 2 when sh == -7 or sh == -8:
    #   sh == -7: mag=2 -> 0x04, mag=3 -> 0x06, mag>=4 -> base_mag - 0x08 (same as fast_mag!)
    #   sh == -8: mag=2 -> 0x02, mag=3 -> 0x03, mag=4 -> 0x04, mag=5 -> 0x06, mag>=6 -> fast_mag!
    is_sh_m7 = sh == -7
    out_mag = torch.where(is_sh_m7 & (mag == 2), torch.full_like(out_mag, 0x04), out_mag)
    out_mag = torch.where(is_sh_m7 & (mag == 3), torch.full_like(out_mag, 0x06), out_mag)

    is_sh_m8 = sh == -8
    out_mag = torch.where(is_sh_m8 & (mag == 2), torch.full_like(out_mag, 0x02), out_mag)
    out_mag = torch.where(is_sh_m8 & (mag == 3), torch.full_like(out_mag, 0x03), out_mag)
    out_mag = torch.where(is_sh_m8 & (mag == 4), torch.full_like(out_mag, 0x04), out_mag)
    out_mag = torch.where(is_sh_m8 & (mag == 5), torch.full_like(out_mag, 0x06), out_mag)

    out_u8 = torch.where(flushed, torch.zeros_like(out_mag), sign | out_mag).to(torch.uint8)
    return out_u8.view(torch.float8_e4m3fn)


@nki.jit(mode="trace")
def ergo_mxfp4_unpack_tile_kernel(blocks_u8, rel_shift_i8):
    """EXPERIMENTAL / BENCHMARK-ONLY NKI SBUF MXFP4 -> e4m3 tile unpack kernel (K4).

    .. warning::
       **Not on the serving dispatch path.** ``ErgoMoE`` uses the bit-exact
       ``mxfp4_unpack_zero_lut_torch`` fallback when ``VLLM_NEURON_ERGO_MXFP4_RESIDENT=1``.
       This NKI kernel currently implements only the normal fast-path
       ``(sh + 6) << 3`` and omits ``mag == 0`` (±0.0), ``mag == 1`` (±0.5),
       deep subnormals ``sh in {-7, -8}``, and flushed-block zeroing; it must
       NOT be wired into serving dispatch until all 224 cases are implemented
       and validated.

    Processes tiles of ``[P=128, K//2]`` packed MXFP4 bytes + ``[P=128, K//32]``
    relative shifts, expanding to ``[P=128, K]`` ``nl.float8_e4m3`` in SBUF
    using branchless integer/bitwise SIMD ops (Vector + Scalar engines in
    parallel with double-buffered HBM DMA).
    """
    R, Kh = blocks_u8.shape
    K = Kh * 2
    P = 128
    assert R % P == 0 and K % MX_BLOCK == 0
    out_f8 = nl.ndarray((R, K), dtype=nl.float8_e4m3, buffer=nl.shared_hbm)

    n_tiles = R // P
    s = nl.program_id(axis=0)
    n_shards = nl.num_programs(axes=0)

    for t in range(n_tiles):
        if n_shards == 1 or (t % n_shards) == s:
            r0 = t * P
            blk_sb = nl.ndarray((P, Kh), dtype=nl.uint8, buffer=nl.sbuf)
            sh_sb = nl.ndarray((P, K // MX_BLOCK), dtype=nl.int8, buffer=nl.sbuf)
            nisa.dma_copy(dst=blk_sb, src=blocks_u8[r0 : r0 + P, 0:Kh])
            nisa.dma_copy(dst=sh_sb, src=rel_shift_i8[r0 : r0 + P, 0 : K // MX_BLOCK])

            # Unpack even/odd nibbles into [P, K] int32 in SBUF (zero LUT)
            blk_i32 = nl.ndarray((P, Kh), dtype=nl.int32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=blk_i32, src=blk_sb)

            lo = nl.ndarray((P, Kh), dtype=nl.int32, buffer=nl.sbuf)
            hi = nl.ndarray((P, Kh), dtype=nl.int32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=lo, data=blk_i32, op0=nl.bitwise_and, operand0=0x0F)
            nisa.tensor_scalar(dst=hi, data=blk_i32, op0=nl.right_shift, operand0=4)

            # Process each 32-element MX block (16 packed bytes = 16 lo + 16 hi)
            out_tile = nl.ndarray((P, K), dtype=nl.uint8, buffer=nl.sbuf)
            n_mx = K // MX_BLOCK
            for b in range(n_mx):
                b0 = b * 16
                c0 = b * 32
                sh_col = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=sh_col, src=sh_sb[0:P, b : b + 1])
                ebias = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=ebias, data=sh_col, op0=nl.add, operand0=6)
                nisa.tensor_scalar(dst=ebias, data=ebias, op0=nl.left_shift, operand0=3)

                for half_idx, nib_src in ((0, lo[0:P, b0 : b0 + 16]), (1, hi[0:P, b0 : b0 + 16])):
                    sign = nl.ndarray((P, 16), dtype=nl.int32, buffer=nl.sbuf)
                    mag = nl.ndarray((P, 16), dtype=nl.int32, buffer=nl.sbuf)
                    base = nl.ndarray((P, 16), dtype=nl.int32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=sign, data=nib_src, op0=nl.bitwise_and, operand0=0x8)
                    nisa.tensor_scalar(dst=sign, data=sign, op0=nl.left_shift, operand0=4)
                    nisa.tensor_scalar(dst=mag, data=nib_src, op0=nl.bitwise_and, operand0=0x7)
                    nisa.tensor_scalar(dst=base, data=mag, op0=nl.left_shift, operand0=2)
                    # Add ebias = (sh + 6) << 3 and OR with sign
                    nisa.tensor_scalar(dst=base, data=base, op0=nl.add, operand0=ebias)
                    nisa.tensor_tensor(dst=base, data1=base, data2=sign, op=nl.bitwise_or)
                    out_u8_half = nl.ndarray((P, 16), dtype=nl.uint8, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=out_u8_half, src=base)
                    nisa.tensor_copy(
                        dst=out_tile[0:P, c0 + half_idx * 16 : c0 + (half_idx + 1) * 16],
                        src=out_u8_half,
                    )

            nisa.dma_copy(dst=out_f8[r0 : r0 + P, 0:K], src=out_tile.view(nl.float8_e4m3))

    return out_f8
