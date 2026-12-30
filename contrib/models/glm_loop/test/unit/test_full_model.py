# SPDX-License-Identifier: Apache-2.0
"""CPU parity tests for the full tiny GLM-5.4 looped decoder model (P2)."""

from __future__ import annotations

import copy
import importlib.util
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F


def _local_src():
    name = "contrib_glm_loop_local_src_full_model"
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
rope = _local_src.src_module("rope")
weight_index = _local_src.src_module("weight_index")
model_mod = _local_src.src_module("model")
parallel_mod = _local_src.src_module("parallel")

GlmLoopTextConfig = config_mod.GlmLoopTextConfig
GlmLoopForConditionalGeneration = model_mod.GlmLoopForConditionalGeneration
GlmLoopParallelPlan = parallel_mod.GlmLoopParallelPlan


def tiny_config() -> GlmLoopTextConfig:
    return GlmLoopTextConfig.from_configs(utils.tiny_top_config())


def _make_full_state(cfg: GlmLoopTextConfig, seed: int = 31) -> dict[str, torch.Tensor]:
    torch.manual_seed(seed)
    state: dict[str, torch.Tensor] = {}
    for name, spec in weight_index.expected_weight_specs(cfg).items():
        if spec.scale_for is not None:
            continue
        if name.endswith("layernorm.weight") or name.endswith("norm.weight"):
            tensor = torch.ones(spec.shape) + 0.05 * torch.randn(spec.shape)
        elif name.endswith("e_score_correction_bias"):
            tensor = 0.05 * torch.randn(spec.shape)
        elif name.startswith("loop_region_gate_1_"):
            tensor = 0.05 * torch.randn(spec.shape)
            if name.endswith(".bias"):
                tensor = tensor * 0.1
        else:
            tensor = 0.08 * torch.randn(spec.shape)
        state[name] = tensor.float()
    return state


# ---------------------------------------------------------------------------
# Independent brute-force reference for the P2 tiny model
# ---------------------------------------------------------------------------


def _walsh(n: int) -> torch.Tensor:
    if n == 1:
        return torch.ones(1, 1)
    h = _walsh(n // 2)
    return torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0) / math.sqrt(2)


def _ref_rms(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * weight.float()).to(
        x.dtype
    )


def _ref_rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    pairs = x.shape[-1] // 2
    shape = [cos.shape[0]] + [1] * (x.ndim - 2) + [pairs]
    c = cos.reshape(shape).to(x.dtype)
    s = sin.reshape(shape).to(x.dtype)
    even, odd = x[..., ::2], x[..., 1::2]
    return torch.cat((even * c - odd * s, odd * c + even * s), dim=-1)


def _cos_sin(cfg: GlmLoopTextConfig, positions: torch.Tensor):
    return rope.build_rope_cos_sin(
        positions,
        rope_dim=cfg.qk_rope_head_dim,
        theta=cfg.rope_theta,
        mrope_section=cfg.rope_parameters["mrope_section"],
    )


def _ref_sparse_mask(topk: torch.Tensor, tokens: int) -> torch.Tensor:
    mask = torch.zeros(tokens, tokens, dtype=torch.bool)
    for t in range(tokens):
        for idx in topk[t].tolist():
            if 0 <= idx <= t:
                mask[t, idx] = True
    return mask


def _ref_indexer_topk(state, cfg, prefix, x, q_resid, cos, sin, layer_idx):
    heads = cfg.index_n_heads
    dim = cfg.index_head_dim
    rope_dim = cfg.qk_rope_head_dim
    wq_b = state[prefix + "wq_b.weight"].float()
    wk = state[prefix + "wk.weight"].float()
    norm_w = state[prefix + "k_norm.weight"].float()
    norm_b = state[prefix + "k_norm.bias"].float()
    weights_proj = state[prefix + "weights_proj.weight"].float()
    walsh = _walsh(dim)
    tokens = x.shape[0]

    q = (q_resid.float() @ wq_b.T).view(tokens, heads, dim)
    q = torch.cat((_ref_rotate(q[..., :rope_dim], cos, sin), q[..., rope_dim:]), dim=-1)
    q = (q.float() @ walsh.T) * dim**-0.5
    k = F.layer_norm(x.float() @ wk.T, (dim,), norm_w, norm_b, eps=1e-6)
    k = torch.cat((_ref_rotate(k[:, None, :rope_dim], cos, sin), k[:, None, rope_dim:]), dim=-1)
    k = ((k.float() @ walsh.T) * dim**-0.5)[:, 0, :]
    weights = (x.float() @ weights_proj.T) * heads**-0.5

    scores = torch.full((tokens, tokens), float("-inf"))
    for t in range(tokens):
        for s in range(t + 1):
            per_head = torch.einsum("hd,d->h", q[t], k[s]) * dim**-0.5
            scores[t, s] = (weights[t] * per_head.relu()).sum()
    k_top = min(cfg.index_topk, tokens)
    return torch.argsort(scores, dim=-1, descending=True, stable=True)[:, :k_top]


def _ref_expand_bank(kv_b_weight, cfg, bank):
    tokens = bank.shape[0]
    heads = cfg.num_attention_heads
    nope, rope_d, vdim = cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.v_head_dim
    latent_part = bank[:, : cfg.kv_lora_rank]
    rotated_part = bank[:, cfg.kv_lora_rank :]
    projected = (latent_part @ kv_b_weight.T).view(tokens, heads, nope + vdim)
    k_nope, v = projected.split((nope, vdim), dim=-1)
    keys = torch.cat(
        (k_nope, rotated_part[:, None, :].expand(tokens, heads, rope_d)), dim=-1
    )
    return keys, v


def _ref_mla(state, prefix, cfg, layer_idx, x, positions, prev_topk, loop_prefix_kv, save_kv):
    tokens = x.shape[0]
    cos, sin = _cos_sin(cfg, positions)
    q_resid = _ref_rms(
        x.float() @ state[prefix + "q_a_proj.weight"].float().T,
        state[prefix + "q_a_layernorm.weight"],
        cfg.rms_norm_eps,
    )
    if loop_prefix_kv is not None:
        topk = prev_topk
    elif cfg.has_indexer(layer_idx):
        topk = _ref_indexer_topk(
            state, cfg, prefix + "indexer.", x, q_resid, cos, sin, layer_idx
        )
    elif prev_topk is not None:
        topk = prev_topk
    else:
        raise AssertionError("shared layer requires prev_topk")

    heads = cfg.num_attention_heads
    nope, rope_d, vdim = cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.v_head_dim
    q = (q_resid.float() @ state[prefix + "q_b_proj.weight"].float().T).view(
        tokens, heads, nope + rope_d
    )
    q_nope, q_rot = q.split((nope, rope_d), dim=-1)
    q_rot = _ref_rotate(q_rot, cos, sin)

    kv = x.float() @ state[prefix + "kv_a_proj_with_mqa.weight"].float().T
    latent, k_rot = kv.split((cfg.kv_lora_rank, rope_d), dim=-1)
    latent = _ref_rms(
        latent, state[prefix + "kv_a_layernorm.weight"], cfg.rms_norm_eps
    )
    k_rot = _ref_rotate(k_rot[:, None, :], cos, sin)[:, 0, :]
    bank = torch.cat((latent, k_rot), dim=-1)

    kv_b = state[prefix + "kv_b_proj.weight"].float()
    q_full = torch.cat((q_nope, q_rot), dim=-1)
    if loop_prefix_kv is not None:
        prefix_keys, prefix_v = _ref_expand_bank(kv_b, cfg, loop_prefix_kv)
        cur_keys, cur_v = _ref_expand_bank(kv_b, cfg, bank)
        keys = torch.cat((prefix_keys, cur_keys), dim=0)
        values = torch.cat((prefix_v, cur_v), dim=0)
        pos = torch.arange(tokens)
        window = (pos[None, :] >= (pos[:, None] + 1 - cfg.loop_swa_window)) & (
            pos[None, :] <= pos[:, None]
        )
        mask = torch.cat((_ref_sparse_mask(topk, tokens), window), dim=-1)
    else:
        keys, values = _ref_expand_bank(kv_b, cfg, bank)
        mask = _ref_sparse_mask(topk, tokens)
    scores = torch.einsum("thd,shd->ths", q_full.float(), keys.float()) * (nope + rope_d) ** -0.5
    scores = scores.masked_fill(~mask[:, None, :], float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    attn = torch.einsum("ths,shv->thv", probs, values.float())
    out = attn.reshape(tokens, heads * vdim) @ state[prefix + "o_proj.weight"].float().T
    return out, topk, bank


def _ref_mlp(state, prefix, x):
    gate = F.linear(x.float(), state[prefix + "gate_proj.weight"].float())
    up = F.linear(x.float(), state[prefix + "up_proj.weight"].float())
    return F.linear(F.silu(gate) * up, state[prefix + "down_proj.weight"].float())


def _ref_moe(state, prefix, cfg, x):
    tokens = x.shape[0]
    scores = torch.sigmoid(
        F.linear(x.float(), state[prefix + "gate.weight"].float())
    )
    selection = scores + state[prefix + "gate.e_score_correction_bias"].float()
    k = cfg.num_experts_per_tok
    indices = selection.topk(k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(-1, keepdim=True) + 1e-20) * cfg.routed_scaling_factor
    out = torch.zeros(tokens, cfg.hidden_size)
    for t in range(tokens):
        for j in range(k):
            e = int(indices[t, j])
            out[t] += weights[t, j] * _ref_mlp(
                state, prefix + f"experts.{e}.", x[t : t + 1]
            )[0]
    out += _ref_mlp(state, prefix + "shared_experts.", x)
    return out


def _ref_layer(state, layer_idx, cfg, x, positions, prev_topk, loop_prefix_kv=None, save_kv=False):
    prefix = f"model.language_model.layers.{layer_idx}."
    normed = _ref_rms(
        x, state[prefix + "input_layernorm.weight"], cfg.rms_norm_eps
    )
    attn_out, topk, bank = _ref_mla(
        state,
        prefix + "self_attn.",
        cfg,
        layer_idx,
        normed,
        positions,
        prev_topk,
        loop_prefix_kv,
        save_kv,
    )
    x = x + attn_out
    post = _ref_rms(
        x, state[prefix + "post_attention_layernorm.weight"], cfg.rms_norm_eps
    )
    if cfg.is_dense(layer_idx):
        mlp_out = _ref_mlp(state, prefix + "mlp.", post)
    else:
        mlp_out = _ref_moe(state, prefix + "mlp.", cfg, post)
    return x + mlp_out, topk, bank


def _ref_forward(state, cfg, input_ids):
    hidden = state["model.language_model.embed_tokens.weight"][input_ids].float()
    tokens = input_ids.shape[0]
    positions = torch.arange(tokens)
    topk = None
    start = cfg.loop_prelude_layers
    end = start + cfg.loop_layers
    for layer_idx in range(start):
        hidden, topk, _ = _ref_layer(state, layer_idx, cfg, hidden, positions, topk)
    prefix = []
    for cycle in range(cfg.loop_cycles):
        cycle_input = hidden
        gate_w = state[f"loop_region_gate_1_{cycle}.weight"].float()
        gate_b = state[f"loop_region_gate_1_{cycle}.bias"].float()
        eps = torch.finfo(cycle_input.dtype).eps
        normed = cycle_input * torch.rsqrt(
            cycle_input.float().pow(2).mean(-1, keepdim=True) + eps
        )
        beta = torch.sigmoid(normed.float() @ gate_w.T + gate_b)
        if cycle == 0:
            for layer_idx in range(start, end):
                hidden, selected, bank = _ref_layer(
                    state, layer_idx, cfg, hidden, positions, topk, save_kv=True
                )
                prefix.append((selected, bank))
                topk = selected
        else:
            for offset, layer_idx in enumerate(range(start, end)):
                layer_topk, layer_bank = prefix[offset]
                hidden, _, _ = _ref_layer(
                    state,
                    layer_idx,
                    cfg,
                    hidden,
                    positions,
                    layer_topk,
                    loop_prefix_kv=layer_bank,
                )
        hidden = cycle_input + beta * (hidden - cycle_input)
    for layer_idx in range(end, cfg.num_hidden_layers):
        hidden, topk, _ = _ref_layer(state, layer_idx, cfg, hidden, positions, topk)
    hidden = _ref_rms(
        hidden, state["model.language_model.norm.weight"], cfg.rms_norm_eps
    )
    return hidden @ state["lm_head.weight"].float().T


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_tiny_full_model_matches_reference_logits():
    cfg = tiny_config()
    state = _make_full_state(cfg)
    model = GlmLoopForConditionalGeneration(cfg, dtype=torch.float32)
    loaded = model.load_weights(state.items())
    assert loaded == set(state)

    input_ids = torch.tensor([1, 5, 9, 2, 7, 0, 4, 8, 3, 6])
    logits = model(input_ids)
    assert logits.shape == (10, cfg.vocab_size)
    assert torch.isfinite(logits).all()
    ref = _ref_forward(state, cfg, input_ids)
    assert torch.allclose(logits, ref, atol=2e-4, rtol=2e-4)


def test_tiny_model_input_variants_and_mrope_positions():
    cfg = tiny_config()
    state = _make_full_state(cfg, seed=41)
    model = GlmLoopForConditionalGeneration(cfg, dtype=torch.float32)
    model.load_weights(state.items())
    ids = torch.tensor([2, 4, 6, 8, 1, 3])
    logits = model(ids)
    assert torch.allclose(model(ids.unsqueeze(0)), logits, atol=1e-5)
    positions = torch.arange(ids.shape[0])
    assert torch.allclose(model(ids, positions=positions), logits, atol=1e-5)

    mrope = torch.stack(
        (positions * 3 + 1, positions * 5 + 1000, positions * 7 + 100000)
    )
    logits_mrope = model(ids, positions=mrope)
    assert torch.isfinite(logits_mrope).all()
    assert not torch.allclose(logits_mrope, logits, atol=1e-4)

    with pytest.raises(ValueError, match="single sequence"):
        model(torch.zeros(2, 3, dtype=torch.long))
    with pytest.raises(ValueError, match="positions must be"):
        model(ids, positions=torch.arange(3))


def test_native_loop_gate_names_and_ignored_tensors():
    cfg = tiny_config()
    state = _make_full_state(cfg, seed=42)
    ids = torch.tensor([1, 2, 3, 4, 5])
    model1 = GlmLoopForConditionalGeneration(cfg, dtype=torch.float32)
    model1.load_weights(state.items())

    native_state = {}
    for name, tensor in state.items():
        if name.startswith("loop_region_gate_1_"):
            cycle, param = name.removeprefix("loop_region_gate_1_").split(".")
            name = f"model.language_model.loop_damp_gates.{cycle}.{param}"
        native_state[name] = tensor
    model2 = GlmLoopForConditionalGeneration(cfg, dtype=torch.float32)
    loaded = model2.load_weights(native_state.items())
    assert loaded == set(native_state)
    assert torch.allclose(model2(ids), model1(ids), atol=1e-6)

    model2.load_weights(
        [
            ("model.visual.blocks.0.attn.qkv.weight", torch.zeros(1)),
            ("model.language_model.layers.6.eh_proj.weight", torch.zeros(1)),
        ]
    )
    assert model2.ignored_weight_names == {
        "model.visual.blocks.0.attn.qkv.weight",
        "model.language_model.layers.6.eh_proj.weight",
    }
    with pytest.raises(ValueError, match="dequantize_state_dict"):
        model2.load_weights([("lm_head.weight_scale_inv", torch.zeros(1))])
    with pytest.raises(ValueError, match="Unexpected GLM-5.4 model weight"):
        model2.load_weights([("unexpected.weight", torch.zeros(1))])


def test_loop_gates_damp_loop_region_contribution():
    cfg = tiny_config()
    state = _make_full_state(cfg, seed=43)
    ids = torch.tensor([1, 2, 3, 4, 5, 6])
    model_base = GlmLoopForConditionalGeneration(cfg, dtype=torch.float32)
    model_base.load_weights(state.items())
    base_logits = model_base(ids)

    # Perturb only the loop-region MLP weights (physical layers 2 and 3).
    state_mlp = copy.deepcopy(state)
    for layer in (2, 3):
        for name in list(state_mlp):
            if name.startswith(f"model.language_model.layers.{layer}.mlp."):
                state_mlp[name] = state_mlp[name] + 0.2
    model_mlp = GlmLoopForConditionalGeneration(cfg, dtype=torch.float32)
    model_mlp.load_weights(state_mlp.items())
    mlp_logits = model_mlp(ids)
    assert not torch.allclose(mlp_logits, base_logits, atol=1e-4)

    # Drive both loop gates to beta ~= 0 (hidden = entry + 0*(loop_out-entry)):
    # the loop-region MLP perturbation must no longer change the logits.
    state_zero_gate = copy.deepcopy(state_mlp)
    for cycle in range(cfg.loop_cycles):
        state_zero_gate[f"loop_region_gate_1_{cycle}.weight"].zero_()
        state_zero_gate[f"loop_region_gate_1_{cycle}.bias"].fill_(-100.0)
    state_zero_base = copy.deepcopy(state)
    for cycle in range(cfg.loop_cycles):
        state_zero_base[f"loop_region_gate_1_{cycle}.weight"].zero_()
        state_zero_base[f"loop_region_gate_1_{cycle}.bias"].fill_(-100.0)
    m_zero_mlp = GlmLoopForConditionalGeneration(cfg, dtype=torch.float32)
    m_zero_mlp.load_weights(state_zero_gate.items())
    m_zero_base = GlmLoopForConditionalGeneration(cfg, dtype=torch.float32)
    m_zero_base.load_weights(state_zero_base.items())
    assert torch.allclose(m_zero_mlp(ids), m_zero_base(ids), atol=1e-5)

    # Reference parity still holds for the damped case.
    assert torch.allclose(
        m_zero_mlp(ids), _ref_forward(state_zero_gate, cfg, ids), atol=2e-4, rtol=2e-4
    )


def test_parallel_plan_glm54_tp64_ep64():
    cfg = GlmLoopTextConfig.from_configs(utils.glm54_top_config())
    plan = GlmLoopParallelPlan.from_config(
        cfg, tp_size=64, tp_rank=0, ep_size=64, ep_rank=0
    )
    assert plan.attention_heads_per_rank == 1
    assert plan.kv_heads_per_rank == 1
    assert plan.vocab_per_rank == 2420
    assert plan.dense_intermediate_per_rank == 192
    assert plan.moe_intermediate_per_rank == 32
    assert plan.experts_per_rank == 4
    assert plan.expert_range == (0, 4)
    last = GlmLoopParallelPlan.from_config(
        cfg, tp_size=64, tp_rank=63, ep_size=64, ep_rank=63
    )
    assert last.expert_range == (252, 256)
    with pytest.raises(ValueError, match="not divisible by tp_size"):
        GlmLoopParallelPlan.from_config(cfg, tp_size=128)
    with pytest.raises(ValueError, match="n_routed_experts"):
        GlmLoopParallelPlan.from_config(cfg, tp_size=64, ep_size=7)
    with pytest.raises(ValueError, match="Invalid TP rank"):
        GlmLoopParallelPlan.from_config(cfg, tp_size=64, tp_rank=64)
    with pytest.raises(ValueError, match="Invalid EP rank"):
        GlmLoopParallelPlan.from_config(cfg, tp_size=64, ep_size=64, ep_rank=64)
