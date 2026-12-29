# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the GLM-5.4 TP/EP rank-local weight sharding plan (P3)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch


def _local_src():
    name = "contrib_glm_loop_local_src_sharding"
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
parallel_mod = _local_src.src_module("parallel")
weight_index = _local_src.src_module("weight_index")
sharding = _local_src.src_module("sharding")

GlmLoopTextConfig = config_mod.GlmLoopTextConfig
GlmLoopParallelPlan = parallel_mod.GlmLoopParallelPlan


def tiny_config() -> GlmLoopTextConfig:
    return GlmLoopTextConfig.from_configs(utils.tiny_top_config())


def test_tiny_bf16_local_specs_row_col_and_expert_partition():
    cfg = tiny_config()
    plan0 = GlmLoopParallelPlan.from_config(cfg, tp_size=2, tp_rank=0, ep_size=2, ep_rank=0)
    plan1 = GlmLoopParallelPlan.from_config(cfg, tp_size=2, tp_rank=1, ep_size=2, ep_rank=1)
    local0 = sharding.local_weight_specs(cfg, plan0, quantization=None)
    local1 = sharding.local_weight_specs(cfg, plan1, quantization=None)
    assert not any(k.endswith("_scale_inv") for k in local0)

    # Vocabulary rows split over TP.
    assert local0["model.language_model.embed_tokens.weight"].shape == (32, 16)
    assert local0["model.language_model.embed_tokens.weight"].start == 0
    assert local1["model.language_model.embed_tokens.weight"].start == 32
    assert local0["lm_head.weight"].shape == (32, 16)

    # Attention heads split over TP; low-rank projections and indexer replicate.
    q_b0 = local0["model.language_model.layers.0.self_attn.q_b_proj.weight"]
    q_b1 = local1["model.language_model.layers.0.self_attn.q_b_proj.weight"]
    assert q_b0.shape == (16, 4) and q_b0.slice_dim == 0 and q_b0.start == 0
    assert q_b1.start == 16
    kv_b0 = local0["model.language_model.layers.0.self_attn.kv_b_proj.weight"]
    assert kv_b0.shape == (2 * (2 + 4), 2) and kv_b0.start == 0
    o0 = local0["model.language_model.layers.0.self_attn.o_proj.weight"]
    o1 = local1["model.language_model.layers.0.self_attn.o_proj.weight"]
    assert o0.shape == (16, 8) and o0.slice_dim == 1 and o0.start == 0
    assert o1.start == 8
    assert local0["model.language_model.layers.0.self_attn.q_a_proj.weight"].replicated
    assert local0["model.language_model.layers.0.self_attn.kv_a_proj_with_mqa.weight"].replicated
    idx_p = "model.language_model.layers.0.self_attn.indexer."
    wk0 = local0[idx_p + "wk.weight"]
    wk1 = local1[idx_p + "wk.weight"]
    assert wk0.shape == (8, 8) and wk0.slice_dim == 1 and wk0.start == 0
    assert wk1.start == 8
    assert local0[idx_p + "weights_proj.weight"].shape == (2, 8)
    assert local0[idx_p + "weights_proj.weight"].slice_dim == 1
    assert local0[idx_p + "wq_b.weight"].shape == (16, 2)
    assert local0[idx_p + "wq_b.weight"].slice_dim == 1
    assert local0[idx_p + "k_norm.weight"].replicated
    assert local0["loop_region_gate_1_0.weight"].replicated
    assert local0["model.language_model.norm.weight"].replicated

    # Dense MLP layer 0: gate/up rows and down columns split over TP.
    gate0 = local0["model.language_model.layers.0.mlp.gate_proj.weight"]
    down0 = local0["model.language_model.layers.0.mlp.down_proj.weight"]
    assert gate0.shape == (4, 16) and gate0.slice_dim == 0
    assert down0.shape == (16, 4) and down0.slice_dim == 1 and down0.start == 0

    # Shared expert: intermediate split over TP.
    shared_gate = local0["model.language_model.layers.1.mlp.shared_experts.gate_proj.weight"]
    shared_down = local0["model.language_model.layers.1.mlp.shared_experts.down_proj.weight"]
    assert shared_gate.shape == (2, 16) and shared_gate.slice_dim == 0
    assert shared_down.shape == (16, 2) and shared_down.slice_dim == 1

    # Routed experts: rank 0 owns experts 0,1; rank 1 owns 2,3.
    assert "model.language_model.layers.1.mlp.experts.0.gate_proj.weight" in local0
    assert "model.language_model.layers.1.mlp.experts.1.gate_proj.weight" in local0
    assert "model.language_model.layers.1.mlp.experts.2.gate_proj.weight" not in local0
    assert "model.language_model.layers.1.mlp.experts.2.gate_proj.weight" in local1
    assert "model.language_model.layers.1.mlp.experts.0.gate_proj.weight" not in local1
    assert local0["model.language_model.layers.1.mlp.experts.0.gate_proj.weight"].shape == (4, 16)
    assert local0["model.language_model.layers.1.mlp.gate.weight"].replicated

    # Slicing a real tensor gives the same layout as the local spec.
    w = torch.randn(32, 4)
    assert torch.equal(torch.cat((q_b0.slice_tensor(w), q_b1.slice_tensor(w)), dim=0), w)
    wo = torch.randn(16, 16)
    assert torch.equal(torch.cat((o0.slice_tensor(wo), o1.slice_tensor(wo)), dim=1), wo)


def test_glm54_tp64_ep64_local_specs_and_memory_fit():
    cfg = GlmLoopTextConfig.from_configs(utils.glm54_top_config())
    plan0 = GlmLoopParallelPlan.from_config(
        cfg, tp_size=64, tp_rank=0, ep_size=64, ep_rank=0
    )
    local0 = sharding.local_weight_specs(cfg, plan0, quantization="mxfp8")
    p = "model.language_model.layers."
    assert local0["model.language_model.embed_tokens.weight"].shape == (2420, 6144)
    assert local0["lm_head.weight"].shape == (2420, 6144)
    assert local0[p + "0.self_attn.q_b_proj.weight"].shape == (256, 2048)
    assert local0[p + "0.self_attn.q_b_proj.weight_scale_inv"].shape == (256, 64)
    assert local0[p + "0.self_attn.kv_b_proj.weight"].shape == (448, 512)
    assert local0[p + "0.self_attn.kv_b_proj.weight_scale_inv"].shape == (448, 16)
    assert local0[p + "0.self_attn.o_proj.weight"].shape == (6144, 256)
    assert local0[p + "0.self_attn.o_proj.weight_scale_inv"].shape == (6144, 8)
    assert local0[p + "0.self_attn.q_a_proj.weight"].replicated
    assert local0[p + "0.self_attn.kv_a_proj_with_mqa.weight"].replicated
    assert local0[p + "6.self_attn.indexer.wq_b.weight"].shape == (4096, 32)
    assert local0[p + "6.self_attn.indexer.wq_b.weight"].slice_dim == 1
    assert local0[p + "6.self_attn.indexer.wq_b.weight_scale_inv"].shape == (4096, 1)
    assert local0[p + "6.self_attn.indexer.wk.weight"].shape == (128, 96)
    assert local0[p + "6.self_attn.indexer.wk.weight"].slice_dim == 1
    assert local0[p + "6.self_attn.indexer.wk.weight_scale_inv"].shape == (128, 3)
    assert local0[p + "6.self_attn.indexer.weights_proj.weight"].shape == (32, 96)
    assert local0[p + "6.self_attn.indexer.weights_proj.weight"].slice_dim == 1
    assert local0[p + "6.self_attn.indexer.k_norm.weight"].replicated

    assert local0[p + "0.mlp.gate_proj.weight"].shape == (192, 6144)
    assert local0[p + "0.mlp.gate_proj.weight_scale_inv"].shape == (192, 192)
    assert local0[p + "0.mlp.down_proj.weight"].shape == (6144, 192)
    assert local0[p + "0.mlp.down_proj.weight_scale_inv"].shape == (6144, 6)
    assert local0[p + "3.mlp.shared_experts.gate_proj.weight"].shape == (32, 6144)
    assert local0[p + "3.mlp.shared_experts.down_proj.weight"].shape == (6144, 32)
    assert local0[p + "3.mlp.shared_experts.down_proj.weight_scale_inv"].shape == (6144, 1)
    assert local0[p + "3.mlp.gate.weight"].replicated

    for e in range(4):
        assert local0[p + f"3.mlp.experts.{e}.gate_proj.weight"].shape == (2048, 6144)
        assert local0[p + f"3.mlp.experts.{e}.gate_proj.weight_scale_inv"].shape == (2048, 192)
        assert local0[p + f"3.mlp.experts.{e}.down_proj.weight"].shape == (6144, 2048)
    assert p + "3.mlp.experts.4.gate_proj.weight" not in local0
    assert p + "3.mlp.experts.255.gate_proj.weight" not in local0

    last = GlmLoopParallelPlan.from_config(
        cfg, tp_size=64, tp_rank=63, ep_size=64, ep_rank=63
    )
    local_last = sharding.local_weight_specs(cfg, last, quantization="mxfp8")
    assert local_last["lm_head.weight"].start == 63 * 2420
    assert local_last[p + "0.self_attn.q_b_proj.weight"].start == 63 * 256
    assert local_last[p + "0.self_attn.o_proj.weight"].start == 63 * 256
    assert local_last[p + "6.self_attn.indexer.wq_b.weight"].start == 63 * 32
    assert local_last[p + "6.self_attn.indexer.wk.weight"].start == 63 * 96
    assert local_last[p + "6.self_attn.indexer.weights_proj.weight"].start == 63 * 96
    assert p + "3.mlp.experts.252.gate_proj.weight" in local_last
    assert p + "3.mlp.experts.255.gate_proj.weight" in local_last
    assert p + "3.mlp.experts.0.gate_proj.weight" not in local_last

    total = sharding.local_weight_bytes(local0)
    # Fits per-core HBM on trn2 (24 GiB logical core) with room for KV/activations.
    assert total < 24 * 1024**3
    assert total == sharding.local_weight_bytes(local_last)


def test_sharding_rejects_unaligned_or_mismatched_plans():
    cfg = GlmLoopTextConfig.from_configs(utils.glm54_top_config())
    plan = GlmLoopParallelPlan.from_config(cfg, tp_size=4, ep_size=2)
    with pytest.raises(ValueError, match="tp_size == ep_size"):
        sharding.local_weight_specs(cfg, plan, quantization="mxfp8")

    # Tiny MXFP8 shards are not aligned to the 32-column scale block.
    tiny = tiny_config()
    plan_tiny = GlmLoopParallelPlan.from_config(tiny, tp_size=2, ep_size=2)
    with pytest.raises(ValueError, match="aligned to the 32-column MXFP8 block|block_cols"):
        sharding.local_weight_specs(tiny, plan_tiny, quantization="mxfp8")
