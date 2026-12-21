# SPDX-License-Identifier: Apache-2.0
"""Exact representability bounds and minimum-band partitioning for native OCP MXFP4.

Provides provable zero-zeroed-block guarantees for executing native per-32-block MXFP4
weights (FP4 E2M1 codes + UE8M0 block scales) on accelerators whose Tensor Engine natively
supports FP8 (Trn2 legacy E4M3, OCP E4M3FN, or IEEE E5M2) or BF16 rather than native FP4:

* **Tight unified bounds** across all 16 signed E2M1 codes (``0, +/-0.5, ..., +/-6.0``),
  verified by exact rational enumeration:
    - ``legacy_e4m3`` (Trn2, max=240, anchor ``a=5``): ``Delta_e <= 10`` normals-only, ``<= 13`` with subnormals.
    - ``e4m3fn`` (OCP, max=448, anchor ``a=6``): ``Delta_e <= 11`` normals-only, ``<= 14`` with subnormals.
    - ``e5m2`` (IEEE/Trn2, max=57344, anchor ``a=13``): ``Delta_e <= 26`` normals-only, ``<= 28`` with subnormals.
* **Exact minimum-band interval-stabbing partitioning** (``min_scale_bands``): for any
  arbitrary legal UE8M0 exponent vector (including pathological multi-band inputs such as
  ``{0, 20, 40, 60}``), computes the minimum number of shared-scale bands so every nonzero
  block is represented value-exactly with **0 newly zeroed blocks**.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class CarrierProfile:
    """Exact representability parameters of an on-chip FP8 carrier for E2M1 codes."""

    name: str
    anchor: int
    max_span_normal: int
    max_span_subnormal: int
    min_outer_exp: int = 2  # avoids FP32 subnormal outer scale 2^(S - 127)


CARRIERS: dict[str, CarrierProfile] = {
    "legacy_e4m3": CarrierProfile("legacy_e4m3", anchor=5, max_span_normal=10, max_span_subnormal=13),
    "e4m3fn": CarrierProfile("e4m3fn", anchor=6, max_span_normal=11, max_span_subnormal=14),
    "e5m2": CarrierProfile("e5m2", anchor=13, max_span_normal=26, max_span_subnormal=28),
}


def exact_span_bound(fmt: str = "e5m2", allow_subnormals: bool = False) -> int:
    """Tight unified ``Delta_e`` bound over all 16 signed E2M1 codes."""
    prof = CARRIERS[fmt.lower()]
    return prof.max_span_subnormal if allow_subnormals else prof.max_span_normal


def row_exact_e5m2_eligible(
    scales_k_n: torch.Tensor,
    codes_k_n_half: torch.Tensor | None = None,
    allow_subnormals: bool = False,
) -> bool:
    """Return True iff every output column in ``scales_k_n`` (``[..., K/32, N]`` uint8)
    fits in a single exact ``float8_e5m2`` scale band with 0 zeroed blocks.

    When ``allow_subnormals=False`` (default), guarantees every nonzero weight lands in
    the E5M2 normal range (``Delta_e <= 26``), making execution immune to hardware FTZ.
    Also enforces ``e_max - 13 >= 2`` so the FP32 recovery scale ``2^(S_row - 127)`` is
    a normal FP32 power of two.
    """
    bound = exact_span_bound("e5m2", allow_subnormals=allow_subnormals)
    sc = scales_k_n.to(torch.int32)
    if sc.numel() == 0:
        return True
    e_max = sc.amax(dim=-2)
    e_min = sc.amin(dim=-2)
    spread = int((e_max - e_min).max())
    min_emax = int(e_max.min())
    return spread <= bound and (min_emax - CARRIERS["e5m2"].anchor) >= CARRIERS["e5m2"].min_outer_exp


def min_scale_bands(
    block_exponents: list[int] | tuple[int, ...],
    fmt: str = "e5m2",
    allow_subnormals: bool = False,
    nonzero_mask: list[bool] | tuple[bool, ...] | None = None,
) -> list[tuple[int, list[int]]]:
    """Exact minimum-band interval-stabbing partition for arbitrary legal UE8M0 exponents.

    For each nonzero block ``i`` with exponent ``e_i``, a band with outer anchor exponent
    ``S = e_hi - anchor`` covers ``i`` value-exactly iff ``e_i in [e_hi - span, e_hi]``,
    equivalently ``e_hi in [e_i, e_i + span]``. Greedy stabbing at the minimum right
    endpoint ``min(e_i + span)`` (equivalently sorting unique active exponents ascending
    and taking maximal ``[e_lo, e_lo + span]`` windows) yields the provably minimum number
    of bands covering all nonzero blocks with **0 zeroed blocks**.

    Returns:
        List of ``(outer_exp_S, block_indices)`` pairs covering every nonzero block once.
    """
    prof = CARRIERS[fmt.lower()]
    span = prof.max_span_subnormal if allow_subnormals else prof.max_span_normal
    active = [
        (int(e), idx)
        for idx, e in enumerate(block_exponents)
        if nonzero_mask is None or nonzero_mask[idx]
    ]
    if not active:
        return []
    active.sort(key=lambda pair: (pair[0], pair[1]))
    bands: list[tuple[int, list[int]]] = []
    i = 0
    n = len(active)
    while i < n:
        e_lo = active[i][0]
        j = i
        idxs: list[int] = []
        e_hi = e_lo
        while j < n and active[j][0] <= e_lo + span:
            e_hi = active[j][0]
            idxs.append(active[j][1])
            j += 1
        outer_s = max(e_hi - prof.anchor, prof.min_outer_exp)
        bands.append((outer_s, sorted(idxs)))
        i = j
    return bands
