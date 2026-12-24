# SPDX-License-Identifier: Apache-2.0
"""Unit tests for offline EP=64 hot-expert permutation calibration (tools/calibrate_expert_perm.py)."""

from __future__ import annotations

import json
import pathlib
import sys

import torch

_TOOLS = pathlib.Path(__file__).resolve().parents[2] / "tools"
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))

import calibrate_expert_perm as cal  # noqa: E402
from ergo_neuron.expert_placement import load_layer_expert_permutation  # noqa: E402


def test_coactivation_from_router_params_reduces_skew(tmp_path):
    """Strongly biased/correlated experts get spread across distinct EP ranks."""
    torch.manual_seed(0)
    H, E, ranks = 128, 64, 16
    w = torch.randn(H, E) * 0.1
    # Make experts 0..3 (initially all on rank 0!) heavily biased and correlated.
    b = torch.zeros(E)
    b[:4] = 2.5
    w[:, 1:4] = w[:, 0:1] + 0.01 * torch.randn(H, 3)

    coact = cal.coactivation_from_router_params(w, b, num_samples=512, top_k=4, seed=7)
    assert coact.shape == (E, E)
    assert torch.allclose(coact, coact.t())

    plan = cal.build_plan_from_stats({1: coact}, num_ranks=ranks)
    m = plan["metrics"]["1"]
    assert m["new_max_over_mean"] < m["orig_max_over_mean"]

    # Round-trip through JSON and ergo_neuron.expert_placement.load_layer_expert_permutation
    out_json = tmp_path / "perm.json"
    out_json.write_text(json.dumps({"layers": plan["layers"]}))
    loaded = load_layer_expert_permutation(str(out_json), layer_idx=1, num_experts=E)
    assert loaded == plan["layers"]["1"]
    # The 4 hot experts 0..3 must now sit on 4 distinct ranks.
    hot_ranks = {loaded.index(e) // (E // ranks) for e in range(4)}
    assert len(hot_ranks) == 4


def test_cli_from_stats_pt(tmp_path):
    stats_path = tmp_path / "stats.pt"
    out_path = tmp_path / "out_perm.json"
    # 2 layers x 32 experts, heavily skewed on rank 0
    counts = torch.ones((2, 32), dtype=torch.float32)
    counts[:, :4] = 20.0
    torch.save(counts, stats_path)

    rc = cal.main(["--from-stats", str(stats_path), "--out", str(out_path), "--num-ranks", "8"])
    assert rc == 0
    data = json.loads(out_path.read_text())
    assert set(data["layers"].keys()) == {"1", "2"}
    for lk in ("1", "2"):
        perm = data["layers"][lk]
        assert sorted(perm) == list(range(32))
        assert len({perm.index(e) // 4 for e in range(4)}) == 4
