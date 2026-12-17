# SPDX-License-Identifier: Apache-2.0
import json
import sys
from pathlib import Path

import pytest
import torch

SRC = Path(__file__).resolve().parents[2] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import lora  # noqa: E402


def _full_adapter(shapes: lora.ModelShapes, rank: int, generator=None):
    h = shapes.hidden_size
    inter = shapes.intermediate_size
    q_full = shapes.num_attention_heads * shapes.head_dim
    kv_full = shapes.num_key_value_heads * shapes.head_dim
    configs = {
        ("self_attn", "q_proj"): ((rank, h), (q_full, rank)),
        ("self_attn", "k_proj"): ((rank, h), (kv_full, rank)),
        ("self_attn", "v_proj"): ((rank, h), (kv_full, rank)),
        ("self_attn", "o_proj"): ((rank, q_full), (h, rank)),
        ("self_attn", "gate_proj"): ((rank, h), (q_full, rank)),
        ("mlp", "gate_proj"): ((rank, h), (inter, rank)),
        ("mlp", "up_proj"): ((rank, h), (inter, rank)),
        ("mlp", "down_proj"): ((rank, inter), (h, rank)),
    }
    tensors = {}
    for layer in range(shapes.num_hidden_layers):
        for (group, target), (a_shape, b_shape) in configs.items():
            for kind, shape in (("A", a_shape), ("B", b_shape)):
                tensors[lora.canonical_key(layer, group, target, kind)] = torch.randn(
                    shape, generator=generator
                )
    return tensors


def _full_delta(full, config, layer, group, target):
    a = full[lora.canonical_key(layer, group, target, "A")]
    b = full[lora.canonical_key(layer, group, target, "B")]
    return config.scale * (a.T @ b.T)  # storage orientation [in, out]


def test_rank_layout_and_buffers_match_full_deltas():
    shapes = lora.ModelShapes(
        hidden_size=8,
        intermediate_size=12,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=2,
        num_hidden_layers=2,
    )
    config = lora.LoRAConfig(rank=2, alpha=4)
    full = _full_adapter(shapes, config.rank, generator=torch.Generator().manual_seed(0))
    scale = config.scale
    q_full = shapes.num_attention_heads * shapes.head_dim
    kv_full = shapes.num_key_value_heads * shapes.head_dim

    for rank in range(2):
        state = lora.build_rank_lora_state(full, shapes, config, rank, world_size=2)
        assert set(state) == set(
            lora.rank_lora_shapes(shapes, config, rank, world_size=2)
        )
        lay = lora.rank_layout(shapes, rank, world_size=2)
        assert lay.q_size == 4 and lay.kv_size == 2
        assert lay.kv_rank == rank
        for layer in range(2):
            q_delta = _full_delta(full, config, layer, "self_attn", "q_proj")
            k_delta = _full_delta(full, config, layer, "self_attn", "k_proj")
            v_delta = _full_delta(full, config, layer, "self_attn", "v_proj")
            expected_qkv = torch.cat(
                [
                    q_delta[:, rank * lay.q_size : (rank + 1) * lay.q_size],
                    k_delta[:, rank * lay.kv_size : (rank + 1) * lay.kv_size],
                    v_delta[:, rank * lay.kv_size : (rank + 1) * lay.kv_size],
                ],
                dim=1,
            )
            got_qkv = scale * (
                state[f"layers.{layer}.self_attn.lora_qkv_A"]
                @ state[f"layers.{layer}.self_attn.lora_qkv_B"]
            )
            torch.testing.assert_close(got_qkv, expected_qkv)

            gate_delta = _full_delta(full, config, layer, "self_attn", "gate_proj")
            got_gate = scale * (
                state[f"layers.{layer}.self_attn.lora_gate_A"]
                @ state[f"layers.{layer}.self_attn.lora_gate_B"]
            )
            torch.testing.assert_close(
                got_gate,
                gate_delta[:, rank * lay.q_size : (rank + 1) * lay.q_size],
            )

            o_delta = _full_delta(full, config, layer, "self_attn", "o_proj")
            got_o = scale * (
                state[f"layers.{layer}.self_attn.lora_o_A"]
                @ state[f"layers.{layer}.self_attn.lora_o_B"]
            )
            torch.testing.assert_close(
                got_o,
                o_delta[rank * lay.q_size : (rank + 1) * lay.q_size, :],
            )

            for target in ("gate_proj", "up_proj"):
                delta = _full_delta(full, config, layer, "mlp", target)
                got = scale * (
                    state[f"layers.{layer}.mlp.lora_{target[:-5]}_A"]
                    @ state[f"layers.{layer}.mlp.lora_{target[:-5]}_B"]
                )
                torch.testing.assert_close(
                    got,
                    delta[:, rank * lay.intermediate_per_rank : (rank + 1) * lay.intermediate_per_rank],
                )

            down_delta = _full_delta(full, config, layer, "mlp", "down_proj")
            got_down = scale * (
                state[f"layers.{layer}.mlp.lora_down_A"]
                @ state[f"layers.{layer}.mlp.lora_down_B"]
            )
            torch.testing.assert_close(
                got_down,
                down_delta[
                    rank * lay.intermediate_per_rank : (rank + 1) * lay.intermediate_per_rank,
                    :,
                ],
            )


def test_kv_head_replication_at_world_size_four():
    shapes = lora.ModelShapes(
        hidden_size=8,
        intermediate_size=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=2,
        num_hidden_layers=1,
    )
    config = lora.LoRAConfig(rank=2, alpha=4)
    lay = lora.rank_layout(shapes, rank=2, world_size=4)
    assert lay.num_q_heads_per_rank == 1
    assert lay.num_kv_heads_per_rank == 1
    assert lay.num_kv_replicas == 2
    assert lay.kv_rank == 1  # rank 2 -> second KV head
    assert lora.rank_layout(shapes, rank=3, world_size=4).kv_rank == 1
    assert lora.rank_layout(shapes, rank=0, world_size=4).kv_rank == 0
    assert lora.rank_layout(shapes, rank=1, world_size=4).kv_rank == 0

    full = _full_adapter(shapes, config.rank, generator=torch.Generator().manual_seed(1))
    state = lora.build_rank_lora_state(full, shapes, config, rank=2, world_size=4)
    k_delta = _full_delta(full, config, 0, "self_attn", "k_proj")
    got_qkv = config.scale * (
        state["layers.0.self_attn.lora_qkv_A"]
        @ state["layers.0.self_attn.lora_qkv_B"]
    )
    # q slice for rank 2 is [4:6], k/v slice for kv head 1 is [2:4] after the q block.
    q_full = shapes.num_attention_heads * shapes.head_dim
    assert q_full == 8
    expected_q = _full_delta(full, config, 0, "self_attn", "q_proj")[:, 4:6]
    expected_k = k_delta[:, 2:4]
    torch.testing.assert_close(got_qkv[:, :2], expected_q)
    torch.testing.assert_close(got_qkv[:, 2:4], expected_k)


def test_peft_loader_canonicalizes_prefixed_keys(tmp_path):
    rank, alpha = 2, 4
    shape_h, shape_inter = 4, 6
    # Build a tiny complete adapter and save just two key styles to verify parsing.
    shapes = lora.ModelShapes(
        hidden_size=shape_h,
        intermediate_size=shape_inter,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=2,
        num_hidden_layers=1,
    )
    full = _full_adapter(shapes, rank, generator=torch.Generator().manual_seed(2))
    weights = {}
    for idx, (key, tensor) in enumerate(sorted(full.items())):
        prefix = "base_model.model.model.language_model." if idx % 2 else "model.language_model."
        if key.startswith("layers."):
            saved_key = prefix + key
            if idx % 3 == 0:
                saved_key = saved_key.replace(".lora_A.weight", ".lora_A.default.weight")
            if idx % 3 == 1:
                saved_key = saved_key.replace(".lora_B.weight", ".lora_B.default.weight")
            weights[saved_key] = tensor
    weights["base_model.model.model.vision_projection.weight"] = torch.zeros(1)
    (tmp_path / "adapter_config.json").write_text(
        json.dumps({"r": rank, "lora_alpha": alpha, "peft_type": "LORA"})
    )
    from safetensors.torch import save_file

    save_file(weights, str(tmp_path / "adapter_model.safetensors"))
    loaded, cfg = lora.load_peft_adapter(tmp_path)
    assert cfg == lora.LoRAConfig(rank=rank, alpha=alpha)
    assert cfg.scale == pytest.approx(2.0)
    assert set(loaded) == set(full)
    for key in full:
        torch.testing.assert_close(loaded[key], full[key])


def test_peft_loader_rejects_unknown_lora_tensor(tmp_path):
    (tmp_path / "adapter_config.json").write_text(
        json.dumps({"r": 2, "lora_alpha": 4})
    )
    from safetensors.torch import save_file

    save_file(
        {"model.language_model.layers.0.self_attn.bogus.lora_A.weight": torch.zeros(2, 2)},
        str(tmp_path / "adapter_model.safetensors"),
    )
    with pytest.raises(ValueError, match="unsupported Muse-Glimmer adapter tensor"):
        lora.load_peft_adapter(tmp_path)


def test_build_rank_state_requires_all_targets_and_shapes():
    shapes = lora.ModelShapes(
        hidden_size=4,
        intermediate_size=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=2,
        num_hidden_layers=1,
    )
    config = lora.LoRAConfig(rank=2, alpha=4)
    full = _full_adapter(shapes, config.rank, generator=torch.Generator().manual_seed(3))
    del full[lora.canonical_key(0, "mlp", "up_proj", "B")]
    with pytest.raises(ValueError, match="missing adapter tensor"):
        lora.build_rank_lora_state(full, shapes, config, 0, 1)
    full = _full_adapter(shapes, config.rank, generator=torch.Generator().manual_seed(3))
    full[lora.canonical_key(0, "self_attn", "q_proj", "A")] = torch.zeros(3, 4)
    with pytest.raises(ValueError, match="has shape"):
        lora.build_rank_lora_state(full, shapes, config, 0, 1)


def test_empty_rank_lora_state_is_zero_with_fixed_shapes():
    shapes = lora.ModelShapes(
        hidden_size=8,
        intermediate_size=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=2,
        num_hidden_layers=1,
    )
    config = lora.LoRAConfig(rank=4, alpha=8)
    state = lora.empty_rank_lora_state(
        shapes, config, rank=1, world_size=2, dtype=torch.float32
    )
    assert set(state) == set(lora.rank_lora_shapes(shapes, config, rank=1, world_size=2))
    assert all(torch.count_nonzero(t) == 0 for t in state.values())
    assert state["layers.0.self_attn.lora_qkv_A"].shape == (8, 12)
