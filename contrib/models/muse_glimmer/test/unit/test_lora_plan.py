# SPDX-License-Identifier: Apache-2.0
"""Validate Muse-Glimmer LoRA declarations against vLLM Neuron's LoRA plan."""

import pytest
import torch
from torch import nn

pytest.importorskip("vllm")

from vllm.model_executor.models.interfaces import SupportsLoRA  # noqa: E402
from vllm_neuron.utils.weight_loader import (  # noqa: E402
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
)
from vllm_neuron.vllm.lora.model import (  # noqa: E402
    LoRAModelConfig,
    apply_lora_to_model,
    lora_plan,
)
from vllm_neuron.vllm.lora.validation import check_model_supports_lora  # noqa: E402

from muse_glimmer_neuron.model_bf16 import MuseGlimmerForCausalLM  # noqa: E402


class _Attention(nn.Module):
    def __init__(self, hidden, heads, kv_heads, head_dim, world):
        super().__init__()
        q_size = heads // world * head_dim
        kv_size = head_dim if world >= kv_heads else kv_heads // world * head_dim
        replicas = world // kv_heads if world >= kv_heads else 1
        self.qkv_proj_weight = nn.Parameter(
            torch.empty(hidden, q_size + 2 * kv_size, dtype=torch.bfloat16)
        )
        self.gate_proj_weight = nn.Parameter(
            torch.empty(hidden, q_size, dtype=torch.bfloat16)
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(q_size, hidden, dtype=torch.bfloat16)
        )
        set_weight_loader(
            self.qkv_proj_weight,
            fused_qkv_weight_loader(
                q_size=q_size,
                kv_size=kv_size,
                shard_dim=1,
                num_shards=world,
                is_storage_transposed=True,
                num_kv_replicas=replicas,
            ),
        )
        set_weight_loader(
            self.gate_proj_weight,
            sharding_weight_loader(
                shard_dim=1,
                shard_size=q_size,
                num_shards=world,
                is_storage_transposed=True,
            ),
        )
        set_weight_loader(
            self.o_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=q_size,
                num_shards=world,
                is_storage_transposed=True,
            ),
        )


class _MLP(nn.Module):
    def __init__(self, hidden, inter, world):
        super().__init__()
        inter_r = inter // world
        self.gate_proj_weight = nn.Parameter(
            torch.empty(hidden, inter_r, dtype=torch.bfloat16)
        )
        self.up_proj_weight = nn.Parameter(
            torch.empty(hidden, inter_r, dtype=torch.bfloat16)
        )
        self.down_proj_weight = nn.Parameter(
            torch.empty(inter_r, hidden, dtype=torch.bfloat16)
        )
        gate_up = sharding_weight_loader(
            shard_dim=1,
            shard_size=inter_r,
            num_shards=world,
            is_storage_transposed=True,
        )
        set_weight_loader(self.gate_proj_weight, gate_up)
        set_weight_loader(self.up_proj_weight, gate_up)
        set_weight_loader(
            self.down_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=inter_r,
                num_shards=world,
                is_storage_transposed=True,
            ),
        )


class _Layer(nn.Module):
    def __init__(self, hidden, inter, heads, kv_heads, head_dim, world):
        super().__init__()
        self.self_attn = _Attention(hidden, heads, kv_heads, head_dim, world)
        self.mlp = _MLP(hidden, inter, world)


class _Backbone(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.layers = nn.ModuleList([_Layer(**kwargs)])


class _MuseLikeModel(nn.Module, SupportsLoRA):
    packed_modules_mapping = MuseGlimmerForCausalLM.packed_modules_mapping
    hf_to_vllm_mapper = MuseGlimmerForCausalLM.hf_to_vllm_mapper

    def __init__(self, world):
        super().__init__()
        self.model = _Backbone(
            hidden=8,
            inter=8,
            heads=4,
            kv_heads=2,
            head_dim=2,
            world=world,
        )

    def get_lora_layout(self):
        return MuseGlimmerForCausalLM.get_lora_layout(self)


@pytest.mark.parametrize("world", [1, 2, 4])
def test_muse_glimmer_declarations_match_native_lora_plan(world):
    model = _MuseLikeModel(world)
    check_model_supports_lora(model)
    plan = lora_plan(model)

    attn_name = "model.layers.0.self_attn"
    mlp_name = "model.layers.0.mlp"
    assert set(plan) == {attn_name, mlp_name}
    assert [(w.base_weight, w.lora_b, [(p.name, p.lora_a) for p in w.projections])
            for w in plan[attn_name]] == [
        ("qkv_proj_weight", "lora_qkv_B",
         [("q_proj", "lora_q_A"), ("k_proj", "lora_k_A"), ("v_proj", "lora_v_A")]),
        ("gate_proj_weight", "lora_gate_B", [("gate_proj", "lora_gate_A")]),
        ("o_proj_weight", "lora_o_B", [("o_proj", "lora_o_A")]),
    ]
    assert [(w.base_weight, w.lora_b, [(p.name, p.lora_a) for p in w.projections])
            for w in plan[mlp_name]] == [
        ("gate_proj_weight", "lora_gate_B", [("gate_proj", "lora_gate_A")]),
        ("up_proj_weight", "lora_up_B", [("up_proj", "lora_up_A")]),
        ("down_proj_weight", "lora_down_B", [("down_proj", "lora_down_A")]),
    ]

    apply_lora_to_model(
        model,
        LoRAModelConfig(max_loras=2, max_lora_rank=4, dtype=torch.bfloat16),
    )
    names = {name for name, _ in model.named_parameters() if "lora_" in name}
    assert names == {
        f"{attn_name}.lora_{suffix}"
        for suffix in (
            "q_A", "k_A", "v_A", "qkv_B",
            "gate_A", "gate_B", "o_A", "o_B",
        )
    } | {
        f"{mlp_name}.lora_{suffix}"
        for suffix in (
            "gate_A", "gate_B", "up_A", "up_B", "down_A", "down_B",
        )
    }
    # Fused QKV: A is full [slots, in, rank], shared B is sharded output [slots, rank, q+2kv].
    assert model.model.layers[0].self_attn.lora_q_A.shape == (3, 8, 4)
    expected_qkv_out = 8 // world + 2 * (2 if world >= 2 else 4 // world)
    assert model.model.layers[0].self_attn.lora_qkv_B.shape == (
        3, 4, expected_qkv_out
    )
    # Row-parallel o_proj/down_proj shard A on the input dimension; B is full.
    assert model.model.layers[0].self_attn.lora_o_A.shape == (3, 8 // world, 4)
    assert model.model.layers[0].self_attn.lora_o_B.shape == (3, 4, 8)
    assert model.model.layers[0].mlp.lora_down_A.shape == (3, 8 // world, 4)
    assert model.model.layers[0].mlp.lora_down_B.shape == (3, 4, 8)


def test_muse_glimmer_hf_to_vllm_mapper_maps_language_model_prefix():
    rename = MuseGlimmerForCausalLM.hf_to_vllm_mapper.get_rename_mapper()
    assert rename.map_name("model.language_model.layers.0.self_attn.q_proj") == (
        "model.layers.0.self_attn.q_proj"
    )
    assert rename.map_name("model.layers.1.mlp.up_proj") == "model.layers.1.mlp.up_proj"
