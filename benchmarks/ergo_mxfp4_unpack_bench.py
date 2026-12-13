#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Stage 1 Mandatory Hardware/Simulator Gate for Opt 11 (MXFP4-Resident Experts, K4).

1. Verifies 100% bit-exactness of the zero-LUT branchless MXFP4 -> e4m3 unpack
   against ``mxfp4_to_fp8_rows`` across ALL ``16 x 14 = 224`` ``(FP4_code, binade_shift)``
   combinations plus flushed out-of-window blocks.
2. Benchmarks per-expert unpack latency on Trn2 (16.8M weights per physical core
   per expert: up [8192, 2048] + down [2048, 8192]) against the Go/No-Go gate
   of ``< 61.5 us/expert`` (``>= 275 G elem/s``).

Only enable ``VLLM_NEURON_ERGO_MXFP4_RESIDENT=1`` if this gate prints GO!
"""

from __future__ import annotations

import os
import statistics
import sys
import time

import torch

from ergo_neuron.kernels.mxfp4_unpack import (
    mxfp4_unpack_zero_lut_torch,
    pack_mxfp4_for_resident,
)
from ergo_neuron.mxfp4 import MAX_SHIFT, MIN_SHIFT, mxfp4_to_fp8_rows

TARGET_EXPERT_US = 61.5
WEIGHTS_PER_PHYS_CORE_EXPERT = 8192 * 2048 * 2  # up + down half-I = 33.55M / 2 = 16.78M each


def verify_all_224_combinations() -> None:
    """Assert 100% bit-exact equality on all 16 FP4 codes x 14 binades + flush."""
    # Build 15 rows: 14 shifts in [-8, 5] + 1 flushed row (shift = -9)
    # Each row has 32 elements (2 copies of all 16 FP4 nibbles 0..15) + 1 anchor block at scale=127
    n_shifts = MAX_SHIFT - MIN_SHIFT + 2  # 15
    # 64 elements per row = 2 MX blocks of 32: block 0 = test shift, block 1 = anchor (scale 127)
    blocks = torch.zeros((n_shifts, 32), dtype=torch.uint8)
    for row in range(n_shifts):
        for i in range(16):
            lo = i & 0x0F
            hi = i & 0x0F
            blocks[row, i] = lo | (hi << 4)
            blocks[row, 16 + i] = 0x22  # anchor block

    scales = torch.full((n_shifts, 2), 127, dtype=torch.uint8)
    for idx, sh in enumerate(range(MIN_SHIFT - 1, MAX_SHIFT + 1)):
        # S_row = 127 - MAX_SHIFT = 122, so s_0 = 122 + sh gives exact relative shift sh
        scales[idx, 0] = 127 - MAX_SHIFT + sh

    ref_f8, ref_scale, ref_clamped = mxfp4_to_fp8_rows(blocks, scales)
    packed_b, rel_sh, res_scale, res_clamped = pack_mxfp4_for_resident(blocks, scales)
    got_f8 = mxfp4_unpack_zero_lut_torch(packed_b, rel_sh)

    assert ref_clamped == res_clamped == 1, f"clamped mismatch: {ref_clamped} vs {res_clamped}"
    assert torch.equal(ref_scale, res_scale), "row_scale mismatch"
    assert torch.equal(got_f8.view(torch.uint8), ref_f8.view(torch.uint8)), (
        "Bit mismatch between zero-LUT unpack and mxfp4_to_fp8_rows!"
    )
    print("PASS: 100% bit-exact across all 16 x 14 = 224 (FP4_code, shift) pairs + flush.")


def main() -> None:
    verify_all_224_combinations()

    if os.environ.get("RUN_HW_BENCH", "0") != "1":
        print("Set RUN_HW_BENCH=1 on a trn2.48xlarge to run the 61.5 us/expert throughput gate.")
        return

    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from ergo_neuron.kernels.mxfp4_unpack import ergo_mxfp4_unpack_tile_kernel

    R, K = 8192, 4096
    blocks = torch.randint(0, 256, (R, K // 2), dtype=torch.uint8)
    rel_sh = torch.randint(MIN_SHIFT, MAX_SHIFT + 1, (R, K // 32), dtype=torch.int8)

    # Warmup
    for _ in range(5):
        _ = wrap_nki(ergo_mxfp4_unpack_tile_kernel)[2](blocks, rel_sh)

    times_us = []
    for _ in range(50):
        t0 = time.perf_counter()
        _ = wrap_nki(ergo_mxfp4_unpack_tile_kernel)[2](blocks, rel_sh)
        times_us.append((time.perf_counter() - t0) * 1e6)

    med_us = statistics.median(times_us)
    # 1 expert = up (8192x4096) + down (4096x8192) = 2x this call
    expert_us = med_us * 2.0
    gb_elem_s = (R * K * 2) / (expert_us * 1e3)
    verdict = "GO" if expert_us < TARGET_EXPERT_US else "NO-GO"
    print(
        f"MXFP4 K4 Unpack Bench: {expert_us:.2f} us/expert ({gb_elem_s:.1f} G elem/s) "
        f"| Gate < {TARGET_EXPERT_US} us -> {verdict}"
    )
    if verdict != "GO":
        sys.exit(2)


if __name__ == "__main__":
    main()
