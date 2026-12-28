# SPDX-License-Identifier: Apache-2.0
"""CPU tests for GLM-5.4 dense MLP, MoE routing and expert dispatch (P2)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F


def _local_src():
    name = "contrib_glm_loop_local_src_moe"
    if name not in sys.modules:
        path = Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _local_src()
utils = _local_src.helper("glm_loop_test_utils")
config_mod = _local_src.src_module("config")
moe_mod = _local_src.src_module("moe")

GlmLoopTextConfig = config_mod.GlmLoopTextConfig
GlmLoopMLP = moe_mod.GlmLoopMLP
GlmLoopMoE = moe_mod.GlmLoopMoE


def tiny_config() -> GlmLoopTextConfig:
    return GlmLoopTextConfig.from_configs(utils.tiny_top_config())


def _make_moe_state(cfg: GlmLoopTextConfig, layer: int = 1) -> dict[str, torch.Tensor]:
    torch.manual_seed(11 + layer)
    p = f"model.language_model.layers.{layer}.mlp."
    h = cfg.hidden_size
    mi = cfg.moe_intermediate_size
    state = {
        p + "gate.weight": torch.randn(cfg.n_routed_experts, h) * 0.1,
        p + "gate.e_score_correction_bias": torch.randn(cfg.n_routed_experts) * 0.05,
    }
    for e in range(cfg.n_routed_experts):
        ep = p + f"experts.{e}."
        state[ep + "gate_proj.weight"] = torch.randn(mi, h) * 0.08
        state[ep + "up_proj.weight"] = torch.randn(mi, h) * 0.08
        state[ep + "down_proj.weight"] = torch.randn(h, mi) * 0.08
    shared = p + "shared_experts."
    si = mi * cfg.n_shared_experts
    state[shared + "gate_proj.weight"] = torch.randn(si, h) * 0.08
    state[shared + "up_proj.weight"] = torch.randn(si, h) * 0.08
    state[shared + "down_proj.weight"] = torch.randn(h, si) * 0.08
    return state


def test_dense_mlp_matches_reference_and_loads_weights():
    torch.manual_seed(10)
    cfg = tiny_config()
    mlp = GlmLoopMLP(cfg.hidden_size, cfg.intermediate_size, dtype=torch.float32)
    p = "model.language_model.layers.0.mlp."
    state = {
        p + "gate_proj.weight": torch.randn(cfg.intermediate_size, cfg.hidden_size),
        p + "up_proj.weight": torch.randn(cfg.intermediate_size, cfg.hidden_size),
        p + "down_proj.weight": torch.randn(cfg.hidden_size, cfg.intermediate_size),
    }
    loaded = mlp.load_weights(state.items(), prefix=p)
    assert loaded == set(state)
    x = torch.randn(3, cfg.hidden_size)
    expected = F.linear(
        F.silu(F.linear(x, state[p + "gate_proj.weight"]))
        * F.linear(x, state[p + "up_proj.weight"]),
        state[p + "down_proj.weight"],
    )
    assert torch.allclose(mlp(x), expected, atol=1e-5)
    with pytest.raises(ValueError, match="Unexpected GLM-5.4 MLP weight"):
        mlp.load_weights([(p + "bias", torch.zeros(1))], prefix=p)
    with pytest.raises(ValueError, match="does not match parameter"):
        mlp.load_weights([(p + "gate_proj.weight", torch.zeros(1, 1))], prefix=p)


def test_moe_init_rejects_grouped_or_unnormalized_routing():
    top = utils.tiny_top_config()
    top["text_config"].update({"n_group": 2})
    with pytest.raises(ValueError, match="single-group normalized"):
        GlmLoopTextConfig.from_configs(top)
    top = utils.tiny_top_config()
    top["text_config"].update({"norm_topk_prob": False})
    with pytest.raises(ValueError, match="single-group normalized"):
        GlmLoopTextConfig.from_configs(top)
    # GlmLoopMoE validates again in case the config is mutated after parsing.
    cfg = tiny_config()
    cfg.n_group = 2
    with pytest.raises(ValueError, match="single-group normalized"):
        GlmLoopMoE(cfg)


def test_moe_route_matches_reference_and_correction_only_selects():
    torch.manual_seed(12)
    cfg = tiny_config()
    state = _make_moe_state(cfg, layer=1)
    p = "model.language_model.layers.1.mlp."
    moe = GlmLoopMoE(cfg, dtype=torch.float32)
    loaded = moe.load_weights(state.items(), prefix=p)
    assert loaded == set(state)

    x = torch.randn(5, cfg.hidden_size)
    indices, weights = moe.route(x)
    scores = torch.sigmoid(x.float() @ state[p + "gate.weight"].float().T)
    selection = scores + state[p + "gate.e_score_correction_bias"].float()
    ref_indices = selection.topk(cfg.num_experts_per_tok, dim=-1).indices
    ref_weights = scores.gather(1, ref_indices)
    ref_weights = ref_weights / ref_weights.sum(-1, keepdim=True)
    ref_weights = ref_weights * cfg.routed_scaling_factor
    assert set(map(tuple, indices.tolist())) == set(map(tuple, ref_indices.tolist()))
    assert torch.allclose(weights, ref_weights, atol=1e-6)

    # A large correction bias changes the selected experts but never the weights
    # computed from the raw sigmoid scores.
    moe.e_score_correction_bias.data = torch.tensor(
        [10.0, 10.0, -10.0, -10.0], dtype=torch.float32
    )
    idx2, w2 = moe.route(x)
    assert set(idx2.flatten().tolist()) == {0, 1}
    scores2 = torch.sigmoid(x.float() @ state[p + "gate.weight"].float().T)
    expected = scores2[:, :2] / scores2[:, :2].sum(-1, keepdim=True) * cfg.routed_scaling_factor
    # Sort each row's two weights to compare unordered top-k columns.
    assert torch.allclose(w2.sort(-1).values, expected.sort(-1).values, atol=1e-6)


def test_moe_forward_matches_explicit_expert_sum():
    torch.manual_seed(13)
    cfg = tiny_config()
    state = _make_moe_state(cfg, layer=1)
    p = "model.language_model.layers.1.mlp."
    moe = GlmLoopMoE(cfg, dtype=torch.float32)
    moe.load_weights(state.items(), prefix=p)

    x = torch.randn(6, cfg.hidden_size)
    out = moe(x)
    assert out.shape == x.shape and out.dtype == x.dtype
    indices, weights = moe.route(x)

    scores = torch.sigmoid(x.float() @ state[p + "gate.weight"].float().T)
    selection = scores + state[p + "gate.e_score_correction_bias"].float()
    ref_idx = selection.topk(cfg.num_experts_per_tok, dim=-1).indices
    ref_w = scores.gather(1, ref_idx)
    ref_w = ref_w / ref_w.sum(-1, keepdim=True) * cfg.routed_scaling_factor

    def expert_out(e: int, xe: torch.Tensor) -> torch.Tensor:
        ep = p + f"experts.{e}."
        return F.linear(
            F.silu(F.linear(xe, state[ep + "gate_proj.weight"]))
            * F.linear(xe, state[ep + "up_proj.weight"]),
            state[ep + "down_proj.weight"],
        )

    ref = torch.zeros_like(x)
    for t in range(x.shape[0]):
        for j in range(cfg.num_experts_per_tok):
            e = int(ref_idx[t, j])
            ref[t] += ref_w[t, j] * expert_out(e, x[t : t + 1])[0]
    sp = p + "shared_experts."
    shared = F.linear(
        F.silu(F.linear(x, state[sp + "gate_proj.weight"]))
        * F.linear(x, state[sp + "up_proj.weight"]),
        state[sp + "down_proj.weight"],
    )
    ref = ref + shared
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)

    # Unselected experts do not contribute: zero expert 2 and confirm identical
    # output when expert 2 is not selected by any token.
    if 2 not in set(ref_idx.flatten().tolist()):
        moe.experts[2].gate_proj.weight.data.zero_()
        assert torch.allclose(moe(x), out, atol=1e-6)


def test_moe_load_weights_rejects_unknown_and_bad_index():
    cfg = tiny_config()
    moe = GlmLoopMoE(cfg, dtype=torch.float32)
    p = "model.language_model.layers.1.mlp."
    with pytest.raises(ValueError, match="expert index"):
        moe.load_weights(
            [(p + "experts.99.gate_proj.weight", torch.zeros(4, 16))], prefix=p
        )
    with pytest.raises(ValueError, match="Unexpected GLM-5.4 MoE weight"):
        moe.load_weights([(p + "unknown.weight", torch.zeros(1))], prefix=p)
    with pytest.raises(ValueError, match="does not match parameter"):
        moe.load_weights([(p + "gate.weight", torch.zeros(1, 1))], prefix=p)
