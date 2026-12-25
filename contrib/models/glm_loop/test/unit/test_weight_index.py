# SPDX-License-Identifier: Apache-2.0
"""CPU tests for GLM-5.4 weight index reading, weight plan and CPU loading."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch


def _local_src():
    name = "contrib_glm_loop_local_src_weight"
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
weight_index = _local_src.src_module("weight_index")
model_mod = _local_src.src_module("model")

GlmLoopTextConfig = config_mod.GlmLoopTextConfig
expected_weight_specs = weight_index.expected_weight_specs
quantization_name = weight_index.quantization_name
native_parameter_name = weight_index.native_parameter_name
WeightIndex = weight_index.WeightIndex
read_safetensors_header = weight_index.read_safetensors_header


def tiny_config() -> GlmLoopTextConfig:
    return GlmLoopTextConfig.from_configs(utils.tiny_top_config())


def test_mxfp8_plan_names_and_shapes():
    cfg = tiny_config()
    specs = expected_weight_specs(cfg, quantization="mxfp8")
    p = "model.language_model.layers."
    assert set(specs) >= {"lm_head.weight", "model.language_model.embed_tokens.weight"}
    assert specs["lm_head.weight"].shape == (64, 16)
    assert specs["lm_head.weight"].dtype == "BF16"
    assert specs["loop_region_gate_1_0.weight"].shape == (1, 16)
    assert specs["loop_region_gate_1_1.bias"].shape == (1,)

    # MLA projection shapes and their MXFP8 scales.
    assert specs[p + "0.self_attn.q_a_proj.weight"].shape == (4, 16)
    assert specs[p + "0.self_attn.q_b_proj.weight"].shape == (4 * 8, 4)
    assert specs[p + "0.self_attn.q_b_proj.weight_scale_inv"].shape == (32, 1)
    assert specs[p + "0.self_attn.kv_a_proj_with_mqa.weight"].shape == (2 + 6, 16)
    assert specs[p + "0.self_attn.kv_b_proj.weight"].shape == (4 * (2 + 4), 2)
    assert specs[p + "0.self_attn.o_proj.weight"].shape == (16, 4 * 4)
    assert specs[p + "0.self_attn.o_proj.weight"].dtype == "F8_E4M3"
    assert specs[p + "0.self_attn.o_proj.weight_scale_inv"].dtype == "U8"

    # Dense layer 0.
    assert specs[p + "0.mlp.gate_proj.weight"].shape == (8, 16)
    assert specs[p + "0.mlp.down_proj.weight"].shape == (16, 8)
    assert p + "0.mlp.experts.0.gate_proj.weight" not in specs
    # Sparse layers 1..5: 4 routed experts, 1 shared expert, BF16 router, FP32 bias.
    assert specs[p + "1.mlp.gate.weight"].shape == (4, 16)
    assert specs[p + "1.mlp.gate.weight"].dtype == "BF16"
    assert specs[p + "1.mlp.gate.e_score_correction_bias"].shape == (4,)
    assert specs[p + "1.mlp.gate.e_score_correction_bias"].dtype == "F32"
    for expert in range(4):
        assert specs[p + f"1.mlp.experts.{expert}.gate_proj.weight"].shape == (4, 16)
        assert specs[p + f"1.mlp.experts.{expert}.down_proj.weight"].shape == (16, 4)
        assert specs[p + f"1.mlp.experts.{expert}.up_proj.weight_scale_inv"].shape == (4, 1)
    assert specs[p + "1.mlp.shared_experts.gate_proj.weight"].shape == (4, 16)

    # Indexer weights only on full indexer layers (0, 1, 3 in tiny config).
    assert p + "0.self_attn.indexer.wq_b.weight" in specs
    assert p + "0.self_attn.indexer.wk.weight_scale_inv" in specs
    assert specs[p + "0.self_attn.indexer.weights_proj.weight"].dtype == "BF16"
    assert specs[p + "0.self_attn.indexer.k_norm.bias"].dtype == "BF16"
    assert p + "0.self_attn.indexer.weights_proj.weight_scale_inv" not in specs
    assert p + "2.self_attn.indexer.wk.weight" not in specs
    assert p + "3.self_attn.indexer.wk.weight" in specs
    assert p + "5.self_attn.indexer.wk.weight" not in specs

    # Excluded modules never get a scale tensor.
    assert p + "0.input_layernorm.weight_scale_inv" not in specs
    assert p + "0.self_attn.q_a_layernorm.weight_scale_inv" not in specs
    assert p + "1.mlp.gate.weight_scale_inv" not in specs
    assert "lm_head.weight_scale_inv" not in specs


def test_bf16_plan_has_no_scale_keys():
    cfg = tiny_config()
    specs = expected_weight_specs(cfg, quantization=None)
    assert not any(k.endswith("_scale_inv") for k in specs)
    assert specs["model.language_model.layers.0.self_attn.q_b_proj.weight"].dtype == "BF16"
    assert (
        specs["model.language_model.layers.0.self_attn.indexer.wq_b.weight"].dtype
        == "BF16"
    )
    assert specs["model.language_model.layers.1.mlp.gate.e_score_correction_bias"].dtype == "F32"
    with pytest.raises(ValueError, match="mxfp8 or bf16"):
        expected_weight_specs(cfg, quantization="fp8")


def test_quantization_name_and_native_gate_names():
    assert quantization_name(None) is None
    assert quantization_name({"quant_method": "bf16"}) is None
    assert quantization_name({"quant_method": "mxfp8"}) == "mxfp8"
    with pytest.raises(ValueError, match="quant_method"):
        quantization_name({"quant_method": "fp8"})
    assert (
        native_parameter_name("loop_region_gate_1_0.weight")
        == "model.language_model.loop_damp_gates.0.weight"
    )
    assert (
        native_parameter_name("loop_region_gate_1_1.bias")
        == "model.language_model.loop_damp_gates.1.bias"
    )
    assert native_parameter_name("lm_head.weight") == "lm_head.weight"


def test_full_glm54_plan_matches_released_tensor_count():
    cfg = GlmLoopTextConfig.from_configs(utils.glm54_top_config())
    specs = expected_weight_specs(cfg)
    # 117,064 main-decoder tensors in the released model.safetensors.index.json.
    assert len(specs) == 117064
    assert sum(1 for s in specs.values() if s.scale_for is not None) == 58266
    assert specs["model.language_model.layers.0.self_attn.q_b_proj.weight"].shape == (
        16384,
        2048,
    )
    assert specs[
        "model.language_model.layers.0.self_attn.q_b_proj.weight_scale_inv"
    ].shape == (16384, 64)
    assert specs[
        "model.language_model.layers.3.mlp.experts.255.down_proj.weight"
    ].shape == (6144, 2048)
    assert specs[
        "model.language_model.layers.77.mlp.shared_experts.gate_proj.weight"
    ].shape == (2048, 6144)


def test_tiny_checkpoint_index_headers_and_plan_report(tmp_path):
    from safetensors.torch import save_file

    cfg = tiny_config()
    specs = expected_weight_specs(cfg)
    shard_name = "model-00001-of-00001.safetensors"
    tensors = {name: torch.zeros(spec.shape, dtype=torch.float32) for name, spec in specs.items()}
    save_file(tensors, tmp_path / shard_name)
    index = {
        "metadata": {"total_size": sum(t.numel() * 4 for t in tensors.values())},
        "weight_map": {name: shard_name for name in tensors},
    }
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))

    header = read_safetensors_header(tmp_path / shard_name)
    assert set(header) == set(specs)
    assert tuple(header["lm_head.weight"]["shape"]) == (64, 16)

    idx = WeightIndex.from_pretrained(tmp_path)
    assert len(idx.keys) == len(specs)
    assert idx.shards == {shard_name}
    assert idx.metadata["total_size"] == index["metadata"]["total_size"]
    assert idx.shard_for("lm_head.weight") == shard_name
    report = idx.plan_report(specs, ignore_layer_at_or_above=cfg.num_hidden_layers)
    assert report.ok
    assert report.matched == len(specs)
    assert report.ignored == 0

    # Single-shard directory and direct-file fallbacks.
    single_dir = tmp_path / "single"
    single_dir.mkdir()
    save_file(tensors, single_dir / "model.safetensors")
    assert set(WeightIndex.from_pretrained(single_dir).keys) == set(specs)
    assert set(WeightIndex.from_pretrained(single_dir / "model.safetensors").keys) == set(specs)


def test_plan_report_ignores_vision_and_mtp_and_flags_unexpected():
    specs = expected_weight_specs(tiny_config())
    weight_map = {name: "shard" for name in specs}
    weight_map["model.visual.patch_embed.proj.weight"] = "shard"
    weight_map["model.language_model.layers.6.eh_proj.weight"] = "shard"
    idx = WeightIndex(weight_map)
    report = idx.plan_report(specs, ignore_layer_at_or_above=6)
    assert report.ok
    assert report.ignored == 2
    assert report.matched == len(specs)

    weight_map["unexpected.tensor"] = "shard"
    report = WeightIndex(weight_map).plan_report(specs, ignore_layer_at_or_above=6)
    assert not report.ok
    assert report.unexpected == ["unexpected.tensor"]


def test_model_loads_tiny_checkpoint_on_cpu(tmp_path):
    from safetensors.torch import load_file, save_file

    top = utils.tiny_top_config()
    cfg = tiny_config()
    specs = expected_weight_specs(cfg)
    tensors = {
        name: torch.randn(spec.shape, dtype=torch.float32) for name, spec in specs.items()
    }
    shard = tmp_path / "model.safetensors"
    save_file(tensors, shard)

    model = model_mod.GlmLoopForConditionalGeneration.from_configs(top)
    assert model.quantization == "mxfp8"
    assert set(model.weight_specs) == set(specs)
    assert model.vision_config is not None
    assert model.vision_config.depth == 2

    # Forward is deliberately absent in the P0 skeleton.
    with pytest.raises(NotImplementedError):
        model.forward(torch.zeros(1, dtype=torch.long), torch.zeros(1, dtype=torch.long))
    with pytest.raises(NotImplementedError):
        model.embed_input_ids(torch.tensor([0]))

    loaded = model.load_weights(load_file(shard).items())
    assert loaded == set(specs)
    assert model.ignored_weight_names == set()
    ids = torch.tensor([[1, 2], [3, 4]])
    out = model.embed_input_ids(ids)
    assert torch.equal(out, tensors["model.language_model.embed_tokens.weight"][ids])

    # Unknown tensors (vision/MTP in the real checkpoint) are ignored for P0.
    model.load_weights(
        [
            ("model.visual.patch_embed.proj.weight", torch.zeros(1)),
            ("model.language_model.layers.6.eh_proj.weight", torch.zeros(1)),
        ]
    )
    assert model.ignored_weight_names == {
        "model.visual.patch_embed.proj.weight",
        "model.language_model.layers.6.eh_proj.weight",
    }

    bad = {"lm_head.weight": torch.zeros(64, 15)}
    with pytest.raises(ValueError, match="does not match expected"):
        model.load_weights(bad.items())
