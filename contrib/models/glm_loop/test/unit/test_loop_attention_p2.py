# SPDX-License-Identifier: Apache-2.0
"""CPU tests for GLM-5.4 loop repeat attention and saved latent KV banks (P2)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch


def _local_src():
    name = "contrib_glm_loop_local_src_loop_attn"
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
attn_mod = _local_src.src_module("attention")

GlmLoopTextConfig = config_mod.GlmLoopTextConfig
GlmLoopMLA = attn_mod.GlmLoopMLA
loop_window_mask = attn_mod.loop_window_mask


def tiny_config() -> GlmLoopTextConfig:
    return GlmLoopTextConfig.from_configs(utils.tiny_top_config())


def _make_state(cfg: GlmLoopTextConfig, layer: int = 0) -> dict[str, torch.Tensor]:
    torch.manual_seed(21)
    h = cfg.hidden_size
    heads = cfg.num_attention_heads
    nope, rope_d, vdim = cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.v_head_dim
    ql, kvl = cfg.q_lora_rank, cfg.kv_lora_rank
    p = f"model.language_model.layers.{layer}.self_attn."
    state = {
        p + "q_a_proj.weight": torch.randn(ql, h) * 0.08,
        p + "q_a_layernorm.weight": torch.ones(ql) + torch.randn(ql) * 0.05,
        p + "q_b_proj.weight": torch.randn(heads * (nope + rope_d), ql) * 0.08,
        p + "kv_a_proj_with_mqa.weight": torch.randn(kvl + rope_d, h) * 0.08,
        p + "kv_a_layernorm.weight": torch.ones(kvl) + torch.randn(kvl) * 0.05,
        p + "kv_b_proj.weight": torch.randn(heads * (nope + vdim), kvl) * 0.08,
        p + "o_proj.weight": torch.randn(h, heads * vdim) * 0.08,
        p + "indexer.wq_b.weight": torch.randn(
            cfg.index_n_heads * cfg.index_head_dim, ql
        )
        * 0.08,
        p + "indexer.wk.weight": torch.randn(cfg.index_head_dim, h) * 0.08,
        p + "indexer.k_norm.weight": torch.ones(cfg.index_head_dim)
        + torch.randn(cfg.index_head_dim) * 0.05,
        p + "indexer.k_norm.bias": torch.randn(cfg.index_head_dim) * 0.05,
        p + "indexer.weights_proj.weight": torch.randn(cfg.index_n_heads, h) * 0.08,
    }
    return state


def test_loop_window_mask_is_causal_and_bounded():
    mask = loop_window_mask(5, 2, torch.device("cpu"))
    assert mask.tolist() == [
        [True, False, False, False, False],
        [True, True, False, False, False],
        [False, True, True, False, False],
        [False, False, True, True, False],
        [False, False, False, True, True],
    ]
    full = loop_window_mask(4, 10, torch.device("cpu"))
    assert full.tolist() == torch.tril(torch.ones(4, 4, dtype=torch.bool)).tolist()
    with pytest.raises(ValueError, match="loop_swa_window"):
        loop_window_mask(3, 0, torch.device("cpu"))


def test_mla_saves_latent_bank_and_repeat_pass_parity():
    torch.manual_seed(22)
    cfg = tiny_config()
    state = _make_state(cfg, layer=0)
    prefix = "model.language_model.layers.0.self_attn."
    mla = GlmLoopMLA(cfg, 0, dtype=torch.float32)
    mla.load_weights(state.items(), prefix=prefix)

    tokens = 6
    positions = torch.arange(tokens)
    x0 = torch.randn(tokens, cfg.hidden_size)
    out0, topk, bank = mla(
        x0, positions, return_topk_indices=True, save_kv=True
    )
    assert out0.shape == (tokens, cfg.hidden_size)
    assert bank.shape == (tokens, cfg.kv_lora_rank + cfg.qk_rope_head_dim)
    out0_only, bank_only = mla(x0, positions, save_kv=True)
    assert torch.allclose(out0_only, out0)
    assert torch.equal(bank_only, bank)

    # Bank = concat(kv_a_layernorm(latent), rotated k_rot), independently checked.
    kv = x0 @ state[prefix + "kv_a_proj_with_mqa.weight"].T
    latent, k_rot = kv.split((cfg.kv_lora_rank, cfg.qk_rope_head_dim), dim=-1)
    eps = cfg.rms_norm_eps
    latent_norm = latent * torch.rsqrt(latent.pow(2).mean(-1, keepdim=True) + eps)
    latent_norm = latent_norm * state[prefix + "kv_a_layernorm.weight"]
    cos, sin = mla.cos_sin(positions)
    even, odd = k_rot[:, ::2], k_rot[:, 1::2]
    k_rotated = torch.cat((even * cos - odd * sin, odd * cos + even * sin), dim=-1)
    assert torch.allclose(bank, torch.cat((latent_norm, k_rotated), dim=-1), atol=1e-5)

    x1 = torch.randn(tokens, cfg.hidden_size)
    prev_topk = torch.zeros(tokens, 1, dtype=torch.long)  # prefix key 0 only
    out_rep = mla(
        x1,
        positions,
        prev_topk_indices=prev_topk,
        loop_prefix_kv=bank,
    )
    out_rep_abs = mla(
        x1,
        positions,
        prev_topk_indices=prev_topk,
        loop_prefix_kv=bank,
        absorbed=True,
    )
    assert torch.allclose(out_rep, out_rep_abs, atol=1e-4, rtol=1e-4)

    # Loop repeat attention reads only the selected prefix keys plus the local
    # current-cycle window. With tiny window=4, query 5 sees current keys 2..5;
    # changing x1[0] affects query 0 (its window includes key 0) but not query 5.
    x1_changed = x1.clone()
    x1_changed[0] += 3.0
    out_changed = mla(
        x1_changed,
        positions,
        prev_topk_indices=prev_topk,
        loop_prefix_kv=bank,
    )
    assert not torch.allclose(out_changed[0], out_rep[0], atol=1e-4)
    assert torch.allclose(out_changed[5], out_rep[5], atol=1e-5)

    # Changing current x1[5] never reaches query 0 (window row 0 = key 0 only).
    x1_late = x1.clone()
    x1_late[5] += 3.0
    out_late = mla(
        x1_late,
        positions,
        prev_topk_indices=prev_topk,
        loop_prefix_kv=bank,
    )
    assert torch.allclose(out_late[0], out_rep[0], atol=1e-5)
    assert not torch.allclose(out_late[5], out_rep[5], atol=1e-4)


def test_mla_repeat_pass_validation():
    cfg = tiny_config()
    state = _make_state(cfg, layer=0)
    prefix = "model.language_model.layers.0.self_attn."
    mla = GlmLoopMLA(cfg, 0, dtype=torch.float32)
    mla.load_weights(state.items(), prefix=prefix)
    x = torch.randn(4, cfg.hidden_size)
    positions = torch.arange(4)
    bank = torch.zeros(4, cfg.kv_lora_rank + cfg.qk_rope_head_dim)
    with pytest.raises(ValueError, match="requires prev_topk_indices"):
        mla(x, positions, loop_prefix_kv=bank)
    with pytest.raises(ValueError, match="loop_prefix_kv must match"):
        mla(
            x,
            positions,
            prev_topk_indices=torch.zeros(4, 1, dtype=torch.long),
            loop_prefix_kv=bank[:2],
        )
