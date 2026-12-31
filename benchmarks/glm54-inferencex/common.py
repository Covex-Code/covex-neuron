# SPDX-License-Identifier: Apache-2.0
"""Shared metric helpers for the GLM-5.4 InferenceX harness.

Percentile uses linear interpolation between the closest ranks (numpy's
default), the same semantics as :mod:`benchmarks.agentx.score` restates from
InferenceX. Price bases come from :mod:`benchmarks.prices`.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from prices import DEFAULT_PRICES, tokens_per_usd_millions  # noqa: E402  (shared price bases)


def percentile(data: list[float], p: float) -> float:
    """Linear interpolation between closest ranks (numpy default)."""
    if not data:
        return 0.0
    s = sorted(data)
    k = (len(s) - 1) * (p / 100)
    f = int(k)
    return s[f] if f + 1 >= len(s) else s[f] + (k - f) * (s[f + 1] - s[f])


def stats(values: list[float]) -> dict[str, float]:
    """mean and p50/p90/p99 of a positive sample (returns 0 when empty)."""
    if not values:
        return {"n": 0, "mean": 0.0, "p50": 0.0, "p90": 0.0, "p99": 0.0}
    return {
        "n": len(values),
        "mean": sum(values) / len(values),
        "p50": percentile(values, 50),
        "p90": percentile(values, 90),
        "p99": percentile(values, 99),
    }


def interactivity(itl_ms_stats: dict[str, float]) -> dict[str, float]:
    """Interactivity (tok/s/user) at each ITL statistic = 1000 / ITL(ms)."""
    return {
        k: (1000.0 / v if v > 0 else 0.0)
        for k, v in itl_ms_stats.items()
        if k != "n"
    }


def tokens_per_usd(tok_s_per_chip: float, prices: dict[str, float]) -> dict[str, float]:
    return tokens_per_usd_millions(tok_s_per_chip, prices)


__all__ = [
    "DEFAULT_PRICES",
    "interactivity",
    "percentile",
    "stats",
    "tokens_per_usd",
]
