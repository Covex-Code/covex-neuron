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


def test_cli_from_checkpoint_sharded_ergo_gate_kernel(tmp_path):
    """Real Ergo checkpoint keys (layers.<L>.feed_forward.gate_kernel + router_bias) in sharded safetensors."""
    from safetensors.torch import save_file

    ckpt = tmp_path / "ergo_ckpt"
    ckpt.mkdir()
    H, E, ranks = 64, 32, 8
    g = torch.Generator().manual_seed(11)

    w1 = (torch.randn(H, E, generator=g) * 0.05).bfloat16()
    b1 = torch.zeros(E, dtype=torch.float32)
    b1[:4] = 0.8  # outside-sigmoid additive bias > max sigmoid spread (~0.1), guarantees experts 0..3 are hot
    w2 = (torch.randn(H, E, generator=g) * 0.05).bfloat16()
    b2 = torch.zeros(E, dtype=torch.float32)
    b2[4:8] = 0.8

    s1 = "model-00001-of-00002.safetensors"
    s2 = "model-00002-of-00002.safetensors"
    save_file(
        {
            "layers.1.feed_forward.gate_kernel": w1,
            "layers.1.feed_forward.router_bias": b1,
            "layers.0.feed_forward.up.weight": torch.zeros(8, 8),
        },
        str(ckpt / s1),
    )
    save_file(
        {
            "layers.2.feed_forward.gate_kernel": w2,
            "layers.2.feed_forward.router_bias": b2,
        },
        str(ckpt / s2),
    )
    index = {
        "weight_map": {
            "layers.1.feed_forward.gate_kernel": s1,
            "layers.1.feed_forward.router_bias": s1,
            "layers.0.feed_forward.up.weight": s1,
            "layers.2.feed_forward.gate_kernel": s2,
            "layers.2.feed_forward.router_bias": s2,
        }
    }
    (ckpt / "model.safetensors.index.json").write_text(json.dumps(index))

    out_path = tmp_path / "expert_perm.json"
    rc = cal.main([
        "--from-checkpoint", str(ckpt),
        "--out", str(out_path),
        "--num-ranks", str(ranks),
        "--num-samples", "256",
        "--top-k", "4",
    ])
    assert rc == 0
    data = json.loads(out_path.read_text())
    assert set(data["layers"].keys()) == {"1", "2"}
    p1 = data["layers"]["1"]
    p2 = data["layers"]["2"]
    assert sorted(p1) == list(range(E))
    assert sorted(p2) == list(range(E))
    # Hot experts 0..3 (layer 1) and 4..7 (layer 2) must be split across 4 distinct ranks.
    assert len({p1.index(e) // (E // ranks) for e in range(4)}) == 4
    assert len({p2.index(e) // (E // ranks) for e in range(4, 8)}) == 4


def test_router_bias_is_added_outside_sigmoid():
    """Verify Ergo's exact ``sigmoid(x @ W) + b`` formula (a bias of +1.5 dominates sigmoid's [0,1] range)."""
    torch.manual_seed(3)
    H, E = 64, 16
    w = torch.randn(H, E) * 10.0  # large logits so sigmoid saturates near 0 or 1
    b = torch.zeros(E)
    b[0] = 1.5  # outside sigmoid: 1.5 + sigmoid > 1.5 > 1.0 (beats every other expert 100% of samples!)
    coact = cal.coactivation_from_router_params(w, b, num_samples=128, top_k=1, seed=0)
    # With outside-sigmoid bias +1.5, expert 0 MUST win every single sample (128/128).
    # Under the old buggy sigmoid(x @ w + b), large negative x @ w (~ -10) overwhelmed b=+1.5.
    assert coact[0, 0].item() == 128.0

