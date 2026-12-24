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
    e_min_normal: int
    e_max_normal: int
    # Minimum subnormal exponent for exact m=1.0 and m=1.5 (m=1.5 needs 1 extra mantissa bit).
    e_min_sub_10: int
    e_min_sub_15: int
    max_mantissa_at_emax: float = 1.5  # legacy_e4m3 caps at 240 (1.875*2^7 -> 6.0 fits at 2^5=192)
    min_outer_exp: int = 2  # avoids FP32 subnormal outer scale 2^(S - 127)


CARRIERS: dict[str, CarrierProfile] = {
    # Trn2 legacy E4M3: bias=7, normal E in [-6, 7] (max 240 = 1.875 * 2^7); subnormal E_min=-9 (m=1.0), -8 (m=1.5).
    "legacy_e4m3": CarrierProfile("legacy_e4m3", 5, 10, 13, -6, 7, -9, -8),
    # OCP E4M3FN: bias=7, normal E in [-6, 8] (448 = 1.75 * 2^8 -> both 4.0 and 6.0 fit at E=8); subnormal -9 / -8.
    "e4m3fn": CarrierProfile("e4m3fn", 6, 11, 14, -6, 8, -9, -8),
    # IEEE / Trn2 E5M2: bias=15, normal E in [-14, 15] (57344 = 1.75 * 2^15); subnormal -16 (m=1.0), -15 (m=1.5).
    "e5m2": CarrierProfile("e5m2", 13, 26, 28, -14, 15, -16, -15),
}

# Unbiased exponent p(code & 7) and whether mantissa is 1.5 (True) vs 1.0 (False) for nonzero E2M1 codes 1..7.
_E2M1_EXP = {1: -1, 2: 0, 3: 0, 4: 1, 5: 1, 6: 2, 7: 2}
_E2M1_HALF = {1: False, 2: False, 3: True, 4: False, 5: True, 6: False, 7: True}


def exact_span_bound(fmt: str = "e5m2", allow_subnormals: bool = False) -> int:
    """Tight unified ``Delta_e`` bound over all 16 signed E2M1 codes."""
    prof = CARRIERS[fmt.lower()]
    return prof.max_span_subnormal if allow_subnormals else prof.max_span_normal


def compute_e5m2_row_exponents(scales_k_n: torch.Tensor) -> torch.Tensor:
    """Compute per-output-column integer anchor exponent ``S_row = max(e_max - 13, 2)`` (uint8).

    Args:
        scales_k_n: uint8 UE8M0 block scales ``[..., K/32, N]``.

    Returns:
        uint8 tensor ``[..., N]`` of exact E5M2 anchor exponents ``S_row``.
    """
    prof = CARRIERS["e5m2"]
    dev = scales_k_n.device
    if dev.type == "meta":
        return torch.empty(
            (*scales_k_n.shape[:-2], scales_k_n.shape[-1]),
            dtype=torch.uint8,
            device=dev,
        )
    # PrivateUse1 (libtorchneuron.so) rejects cross-dtype eager .to() on device tensors:
    # copy uint8 -> CPU first (same dtype), compute in int32 on CPU, then copy uint8 -> dev.
    sc_cpu = scales_k_n.detach().cpu() if dev.type != "cpu" else scales_k_n.detach()
    s_row_cpu = (sc_cpu.to(torch.int32).amax(dim=-2) - prof.anchor).clamp(min=prof.min_outer_exp)
    out_cpu = s_row_cpu.to(torch.uint8).contiguous()
    return out_cpu.to(dev) if dev.type != "cpu" else out_cpu


def codeword_exact_interval(
    block_exp: int,
    nonzero_mag_codes: set[int] | list[int] | tuple[int, ...],
    fmt: str = "e5m2",
    allow_subnormals: bool = False,
) -> tuple[int, int] | None:
    """Exact feasible outer-exponent interval ``[r_lo, r_hi]`` for one MXFP4 block.

    Given UE8M0 block exponent ``e`` and the set of active nonzero magnitude codes
    ``m in {1..7}`` (representing ``{0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}``), an outer
    scale ``2^(r - 127)`` represents every weight in the block value-exactly in ``fmt``
    iff ``r_lo <= r <= r_hi``. Returns ``None`` for an all-zero block (always exact).
    """
    mags = [int(c) & 7 for c in nonzero_mag_codes if (int(c) & 7) != 0]
    if not mags:
        return None
    prof = CARRIERS[fmt.lower()]
    r_lo = prof.min_outer_exp
    r_hi = 254
    for m in mags:
        p = _E2M1_EXP[m]
        e_min = (prof.e_min_sub_15 if _E2M1_HALF[m] else prof.e_min_sub_10) if allow_subnormals else prof.e_min_normal
        r_lo = max(r_lo, int(block_exp) + p - prof.e_max_normal)
        r_hi = min(r_hi, int(block_exp) + p - e_min)
    return (r_lo, r_hi)


def codeword_min_scale_bands(
    block_exponents: list[int] | tuple[int, ...],
    block_mag_codes: list[set[int] | list[int] | tuple[int, ...]],
    fmt: str = "e5m2",
    allow_subnormals: bool = False,
) -> list[tuple[int, list[int]]]:
    """Provably minimum-band interval-stabbing partition using per-block active codewords.

    Generalizes ``min_scale_bands`` to exploit blocks whose active codes are a strict
    subset of ``{0.5..6.0}`` (widening their feasible outer-exponent interval ``[L_i, U_i]``).
    Greedy stabbing at the minimum right endpoint ``min(U_i)`` yields the minimum number of
    shared-scale bands with **0 newly zeroed blocks**.
    """
    intervals: list[tuple[int, int, int]] = []  # (U_i, L_i, idx)
    for idx, (e, mags) in enumerate(zip(block_exponents, block_mag_codes)):
        iv = codeword_exact_interval(e, mags, fmt=fmt, allow_subnormals=allow_subnormals)
        if iv is None:
            continue
        r_lo, r_hi = iv
        if r_lo > r_hi:
            raise ValueError(f"Block {idx} (exp={e}) has no exact outer exponent in {fmt}: [{r_lo}, {r_hi}]")
        intervals.append((r_hi, r_lo, idx))
    if not intervals:
        return []
    intervals.sort(key=lambda t: (t[0], t[1], t[2]))
    bands: list[tuple[int, list[int]]] = []
    remaining = intervals
    while remaining:
        stab = remaining[0][0]
        covered: list[int] = []
        nxt: list[tuple[int, int, int]] = []
        for r_hi, r_lo, idx in remaining:
            if r_lo <= stab <= r_hi:
                covered.append(idx)
            else:
                nxt.append((r_hi, r_lo, idx))
        bands.append((stab, sorted(covered)))
        remaining = nxt
    return bands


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
    if scales_k_n.numel() == 0:
        return True
    # Copy uint8 -> CPU before casting to int32 (libtorchneuron.so rejects cross-dtype device casts).
    sc_src = scales_k_n.detach().cpu() if scales_k_n.device.type != "cpu" else scales_k_n.detach()
    sc = sc_src.to(torch.int32)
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
