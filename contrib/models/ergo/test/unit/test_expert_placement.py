# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Opt #5: offline per-layer hot-expert rank-load-balancing permutation
(``VLLM_NEURON_ERGO_EXPERT_PERM_PATH``)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from ergo_neuron.config import ErgoConfig
from ergo_neuron.expert_placement import (
    build_per_layer_permutation_plan,
    compute_balanced_expert_permutation,
    estimate_straggler_max_busy,
    expert_perm_path,
    invert_permutation,
    load_expert_permutation,
    load_layer_expert_permutation,
    permutation_file_fingerprint,
    validate_expert_permutation,
)
from ergo_neuron.moe import ErgoMoE


class _FakeTP:
    def __init__(self, rank: int, world_size: int):
        self.rank_in_group = rank
        self.world_size = world_size
        self.rank_in_group_tensor = None


class _SliceOnlyWrapper:
    """Mimics safetensors ``PySafeSlice``: supports integer/slice indexing only, refuses list indexing."""

    def __init__(self, tensor: torch.Tensor):
        self._t = tensor

    def __getitem__(self, key):
        if isinstance(key, list):
            raise TypeError("PySafeSlice does not support list indexing")
        if isinstance(key, tuple) and any(isinstance(k, list) for k in key):
            raise TypeError("PySafeSlice does not support list indexing")
        return self._t[key]


def _tiny_cfg(E: int = 8, H: int = 64, I: int = 64) -> ErgoConfig:
    return ErgoConfig(
        hidden_size=H,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=H // 4,
        num_experts=E,
        num_experts_per_tok=2,
        moe_intermediate_size=I,
        shared_intermediate_size=I,
        vocab_size=128,
        max_position_embeddings=256,
    )


# ---------------------------------------------------------------------------
# 1. Default-off & JSON format parsing
# ---------------------------------------------------------------------------


def test_default_off_no_permutation(monkeypatch):
    import ergo_neuron.moe as moe_mod

    monkeypatch.delenv("VLLM_NEURON_ERGO_EXPERT_PERM_PATH", raising=False)
    monkeypatch.setattr(moe_mod, "get_tp_group", lambda: _FakeTP(0, 4))
    assert expert_perm_path() is None
    moe = ErgoMoE(_tiny_cfg(), layer_idx=1)
    assert moe.expert_perm is None


def test_per_layer_and_flat_json_formats(tmp_path: Path):
    p1 = [7, 3, 5, 1, 6, 2, 4, 0]
    p2 = [2, 6, 0, 4, 3, 7, 1, 5]

    # 1. {"layers": {"1": p1, "2": p2}} — partial plan leaves unlisted layer 3 as None
    f_layers = tmp_path / "per_layer.json"
    f_layers.write_text(json.dumps({"layers": {"1": p1, "2": p2}}), encoding="utf-8")
    assert load_layer_expert_permutation(f_layers, 1, 8) == p1
    assert load_layer_expert_permutation(f_layers, 2, 8) == p2
    assert load_layer_expert_permutation(f_layers, 3, 8) is None
    with pytest.raises(ValueError, match="layer_idx"):
        load_layer_expert_permutation(f_layers, None, 8)

    # 2. Direct {"1": p1, "2": p2}
    f_direct = tmp_path / "direct.json"
    f_direct.write_text(json.dumps({"1": p1, "2": p2}), encoding="utf-8")
    assert load_layer_expert_permutation(f_direct, 1, 8) == p1
    assert load_layer_expert_permutation(f_direct, 2, 8) == p2
    assert load_layer_expert_permutation(f_direct, 4, 8) is None

    # 3. Shared flat list and {"perm": ...}
    f_list = tmp_path / "flat.json"
    f_list.write_text(json.dumps(p1), encoding="utf-8")
    assert load_expert_permutation(f_list, 8) == p1
    assert load_layer_expert_permutation(f_list, 5, 8) == p1

    f_dict = tmp_path / "perm_dict.json"
    f_dict.write_text(json.dumps({"perm": p2}), encoding="utf-8")
    assert load_expert_permutation(f_dict, 8) == p2
    assert load_layer_expert_permutation(f_dict, 9, 8) == p2


@pytest.mark.parametrize(
    "bad",
    [
        [0, 1, 2],  # wrong length
        [0, 0, 2, 3, 4, 5, 6, 7],  # duplicate
        [0, 1, 2, 3, 4, 5, 6, 8],  # out of range
    ],
)
def test_invalid_permutation_rejected(bad):
    with pytest.raises(ValueError, match="bijection"):
        validate_expert_permutation(bad, 8)


# ---------------------------------------------------------------------------
# 2. Straggler load reduction & per-layer plan builder
# ---------------------------------------------------------------------------


def test_balanced_permutation_reduces_skewed_straggler_load():
    # Experts 0..7 are hot and frequently co-activated; on identity placement ranks 0..1 hold all 8!
    E, R = 64, 16  # 4 experts per rank
    rng = np.random.default_rng(42)
    steps, T, K = 200, 4, 4
    hot = list(range(8))
    cold = list(range(8, E))
    routed = torch.empty(steps, T, K, dtype=torch.long)
    coact = torch.zeros(E, E, dtype=torch.float32)
    for s in range(steps):
        for t in range(T):
            picks = list(rng.choice(hot, size=3, replace=False)) + list(rng.choice(cold, size=1, replace=False))
            routed[s, t] = torch.tensor(picks, dtype=torch.long)
            for a in picks:
                for b in picks:
                    coact[a, b] += 1.0

    base_max = estimate_straggler_max_busy(routed, E, R, perm=None)
    perm = compute_balanced_expert_permutation(coact, num_ranks=R)
    bal_max = estimate_straggler_max_busy(routed, E, R, perm=perm)
    assert len(perm) == E and invert_permutation(invert_permutation(perm)) == perm
    # Identity clusters all 8 hot experts onto ranks 0 & 1 (~4.0 busy); balanced spreads them to <= 1/rank
    assert base_max > 3.5 and bal_max < base_max - 1.0

    plan = build_per_layer_permutation_plan({1: coact, 2: coact.diagonal()}, num_ranks=R)
    assert set(plan["layers"].keys()) == {"1", "2"}
    assert validate_expert_permutation(plan["layers"]["1"], E) == perm


# ---------------------------------------------------------------------------
# 3. End-to-end multi-rank bit-exactness across FP8 & MXFP4 loaders (PySafeSlice)
# ---------------------------------------------------------------------------


def _run_ep_reference(moes: list[ErgoMoE], x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros(x.shape[0], x.shape[1], dtype=torch.float32)
    for m in moes:
        out = out + m.forward_routed(x)
    return out


@pytest.mark.parametrize("experts_mxfp4", [False, True])
def test_per_layer_permutation_multirank_exact_parity(monkeypatch, tmp_path: Path, experts_mxfp4: bool):
    import ergo_neuron.moe as moe_mod

    monkeypatch.setattr(moe_mod, "_REFERENCE", True)
    monkeypatch.setattr(moe_mod, "_EXPERTS_MXFP4", experts_mxfp4)

    E, W, H, I = 8, 4, 64, 64
    cfg = _tiny_cfg(E=E, H=H, I=I)
    rng = np.random.default_rng(7 if not experts_mxfp4 else 11)

    # Raw safetensors-like checkpoint tensors (slice-only wrapper to catch fancy-indexing bugs!)
    router_w = torch.from_numpy(rng.standard_normal((H, E)).astype(np.float32)).to(torch.bfloat16)
    router_b = torch.from_numpy((0.1 * rng.standard_normal((E,))).astype(np.float32))
    up_blocks = torch.from_numpy(rng.integers(0, 256, (E, I, H // 2), dtype=np.uint8))
    up_scales = torch.from_numpy(rng.integers(116, 125, (E, I, H // 32), dtype=np.uint8))
    dn_blocks = torch.from_numpy(rng.integers(0, 256, (E, H, I // 2), dtype=np.uint8))
    dn_scales = torch.from_numpy(rng.integers(116, 125, (E, H, I // 32), dtype=np.uint8))
    exp_norm = torch.from_numpy((1.0 + 0.1 * rng.standard_normal((E, H))).astype(np.float32))

    # Build a non-trivial per-layer plan where layer 1 and layer 2 get distinct permutations
    perm1 = [5, 2, 7, 0, 4, 1, 6, 3]
    perm2 = [1, 6, 3, 4, 0, 7, 2, 5]
    perm_file = tmp_path / "layer_perms.json"
    perm_file.write_text(json.dumps({"layers": {"1": perm1, "2": perm2}}), encoding="utf-8")

    def build_and_load(layer_idx: int, perm_env: str | None) -> list[ErgoMoE]:
        if perm_env is None:
            monkeypatch.delenv("VLLM_NEURON_ERGO_EXPERT_PERM_PATH", raising=False)
        else:
            monkeypatch.setenv("VLLM_NEURON_ERGO_EXPERT_PERM_PATH", perm_env)
        ranks = []
        for r in range(W):
            monkeypatch.setattr(moe_mod, "get_tp_group", lambda _r=r: _FakeTP(_r, W))
            m = ErgoMoE(cfg, layer_idx=layer_idx)
            # Load router weights using attached SafetensorsWeightLoader if permuted, else direct copy
            if hasattr(m.router_weight, "weight_loader"):
                m.router_weight.data.copy_(m.router_weight.weight_loader.transform([_SliceOnlyWrapper(router_w)], r))
                m.router_bias.data.copy_(m.router_bias.weight_loader.transform([_SliceOnlyWrapper(router_b)], r))
            else:
                m.router_weight.data.copy_(router_w)
                m.router_bias.data.copy_(router_b)

            m.expert_norm.data.copy_(m.expert_norm.weight_loader.transform([_SliceOnlyWrapper(exp_norm)], r))
            if experts_mxfp4:
                m.up_codes.data.copy_(m.up_codes.weight_loader.transform([_SliceOnlyWrapper(up_blocks)], r))
                m.up_sc.data.copy_(
                    m.up_sc.weight_loader.transform([_SliceOnlyWrapper(up_blocks), _SliceOnlyWrapper(up_scales)], r)
                )
                m.dn_codes.data.copy_(m.dn_codes.weight_loader.transform([_SliceOnlyWrapper(dn_blocks)], r))
                m.dn_sc.data.copy_(
                    m.dn_sc.weight_loader.transform([_SliceOnlyWrapper(dn_blocks), _SliceOnlyWrapper(dn_scales)], r)
                )
            else:
                m.up_weight.data.copy_(
                    m.up_weight.weight_loader.transform([_SliceOnlyWrapper(up_blocks), _SliceOnlyWrapper(up_scales)], r)
                )
                m.up_scale.data.copy_(m.up_scale.weight_loader.transform([_SliceOnlyWrapper(up_scales)], r))
                m.down_weight.data.copy_(
                    m.down_weight.weight_loader.transform([_SliceOnlyWrapper(dn_blocks), _SliceOnlyWrapper(dn_scales)], r)
                )
                m.down_scale.data.copy_(m.down_scale.weight_loader.transform([_SliceOnlyWrapper(dn_scales)], r))
            ranks.append(m)
        return ranks

    x = torch.from_numpy(rng.standard_normal((12, H)).astype(np.float32)).to(torch.bfloat16)

    base_l1 = build_and_load(1, None)
    perm_l1 = build_and_load(1, str(perm_file))
    perm_l2 = build_and_load(2, str(perm_file))

    assert perm_l1[0].expert_perm == perm1
    assert perm_l2[0].expert_perm == perm2
    assert perm_l1[0].expert_perm != perm_l2[0].expert_perm

    y_base = _run_ep_reference(base_l1, x)
    y_p1 = _run_ep_reference(perm_l1, x)
    y_p2 = _run_ep_reference(perm_l2, x)

    # Mathematically identical EP sum (up to fp32 associative addition order: <= 1e-5)
    assert torch.allclose(y_p1, y_base, atol=1e-5, rtol=1e-5), float((y_p1 - y_base).abs().max())
    assert torch.allclose(y_p2, y_base, atol=1e-5, rtol=1e-5), float((y_p2 - y_base).abs().max())


# ---------------------------------------------------------------------------
# 4. Shard-cache isolation
# ---------------------------------------------------------------------------


def test_shard_cache_path_includes_permutation_fingerprint(monkeypatch, tmp_path: Path):
    import ergo_neuron.model as model_mod

    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "model.safetensors.index.json").write_text("{}", encoding="utf-8")

    stub = object.__new__(model_mod.ErgoForCausalLM)
    stub.world_size = 64
    stub.rank = 0
    stub.model = type(
        "_M",
        (),
        {
            "layers": [object(), object()],
            "embed_tokens": type("_E", (), {"weight": torch.empty(1, dtype=torch.float32)})(),
        },
    )()

    monkeypatch.setenv("VLLM_NEURON_ERGO_SHARD_CACHE", str(tmp_path / "shards"))
    monkeypatch.delenv("VLLM_NEURON_ERGO_EXPERT_PERM_PATH", raising=False)
    base_path = stub._shard_cache_path(str(ckpt))
    assert base_path is not None and "_perm" not in base_path

    pfile = tmp_path / "p.json"
    pfile.write_text(json.dumps([0, 1, 2, 3]), encoding="utf-8")
    monkeypatch.setenv("VLLM_NEURON_ERGO_EXPERT_PERM_PATH", str(pfile))
    p_path1 = stub._shard_cache_path(str(ckpt))
    fp1 = permutation_file_fingerprint(pfile)
    assert f"_perm{fp1}" in p_path1 and p_path1 != base_path

    pfile.write_text(json.dumps([3, 2, 1, 0]), encoding="utf-8")
    p_path2 = stub._shard_cache_path(str(ckpt))
    assert p_path2 != p_path1
