# SPDX-License-Identifier: Apache-2.0
"""CPU tests for GLM-5.4 config parsing, loop layout and HF config registration."""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path

import pytest


def _local_src():
    name = "contrib_glm_loop_local_src_config"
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

GlmLoopHFConfig = config_mod.GlmLoopHFConfig
GlmLoopTextConfig = config_mod.GlmLoopTextConfig
GlmLoopConfig = config_mod.GlmLoopConfig
GlmLoopLayout = config_mod.GlmLoopLayout
register_hf_config = config_mod.register_hf_config


def _without_model_type(cfg: dict) -> dict:
    return {k: v for k, v in cfg.items() if k != "model_type"}


def test_glm54_layout_maps_physical_layers_to_effective_slots():
    layout = GlmLoopLayout(26, 28, 2, 24)
    assert layout.physical_layers == 78
    assert layout.effective_layers == 106
    assert layout.first_loop_end == 54
    assert layout.first_coda_slot == 82
    assert layout.region_boundaries == (26, 54, 82)

    # Prelude slots map one-to-one.
    assert [layout.slot_to_physical(i) for i in range(26)] == list(range(26))
    # Loop region runs physical 26..53 twice.
    assert layout.slot_to_physical(26) == 26
    assert layout.slot_to_physical(53) == 53
    assert layout.slot_to_physical(54) == 26
    assert layout.slot_to_physical(81) == 53
    # Coda slots map physical 54..77.
    assert layout.slot_to_physical(82) == 54
    assert layout.slot_to_physical(105) == 77
    assert layout.physical_to_slots(0) == (0,)
    assert layout.physical_to_slots(26) == (26, 54)
    assert layout.physical_to_slots(53) == (53, 81)
    assert layout.physical_to_slots(54) == (82,)
    assert layout.physical_to_slots(77) == (105,)
    with pytest.raises(IndexError):
        layout.slot_to_physical(106)
    with pytest.raises(IndexError):
        layout.physical_to_slots(78)


def test_index_anchors_share_topk_across_shared_and_repeat_slots():
    cfg = GlmLoopTextConfig.from_configs(utils.glm54_top_config())
    layout = cfg.layout
    anchors = cfg.index_topk_anchors()
    assert len(anchors) == 106
    # First three layers are full, then every fourth layer.
    assert anchors[:4] == (0, 1, 2, 2)
    assert anchors[6] == 6
    # First loop cycle: physical 26..53; full at 26, 30, ... 50.
    assert anchors[26] == 26
    assert anchors[27] == 26
    assert anchors[50] == 50
    assert anchors[53] == 50
    # Second loop cycle reuses the first-pass anchor of the same physical layer.
    assert anchors[54] == anchors[26] == 26
    assert anchors[55] == anchors[27] == 26
    assert anchors[81] == anchors[53] == 50
    # Coda slots: physical 54..77, full at 54, 58, ... 74.
    assert anchors[82] == 82
    assert anchors[86] == 86
    assert anchors[102] == 102
    assert anchors[105] == 102

    pattern = cfg.index_topk_pattern()
    assert len(pattern) == 106
    assert pattern[0] == "F"
    assert pattern[27] == "S"
    assert pattern[54] == "S"  # repeat visit of layer 26 reuses slot 26's top-K
    assert pattern[82] == "F"
    assert pattern.count("F") == 21


def test_glm54_text_config_from_dict():
    top = utils.glm54_top_config()
    cfg = GlmLoopTextConfig.from_configs(top)
    assert cfg.num_hidden_layers == 78
    assert cfg.effective_num_hidden_layers == 106
    assert cfg.loop_prelude_layers == 26
    assert cfg.loop_layers == 28
    assert cfg.loop_cycles == 2
    assert cfg.loop_coda_layers == 24
    assert cfg.head_dim == 256
    assert cfg.rope_theta == 8_000_000.0
    assert cfg.is_dense(0) and cfg.is_dense(2)
    assert cfg.is_sparse(3) and cfg.is_sparse(77)
    assert cfg.has_indexer(0) and cfg.has_indexer(6)
    assert not cfg.has_indexer(3)
    assert cfg.torch_dtype == importlib.import_module("torch").bfloat16


def test_text_config_accepts_json_path_and_nested_config(tmp_path):
    top = utils.glm54_top_config()
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(top))
    from_path = GlmLoopTextConfig.from_configs(str(cfg_path))
    assert from_path.effective_num_hidden_layers == 106

    hf_cfg = GlmLoopHFConfig(**copy.deepcopy(top))
    from_hf = GlmLoopTextConfig.from_configs(hf_cfg)
    assert from_hf.index_topk_pattern() == from_path.index_topk_pattern()


def test_top_level_config_parses_nested_parts_and_parks_quantization():
    top = utils.glm54_top_config()
    cfg = GlmLoopHFConfig(**top)
    assert isinstance(cfg.text_config, config_mod.GlmLoopTextHFConfig)
    assert isinstance(cfg.vision_config, config_mod.GlmLoopVisionHFConfig)
    assert cfg.glm_loop_quantization["quant_method"] == "mxfp8"
    assert getattr(cfg, "quantization_config", None) is None
    cfg.quantization_config = {"quant_method": "mxfp8"}
    assert getattr(cfg, "quantization_config", None) is None
    assert cfg.glm_loop_quantization == {"quant_method": "mxfp8"}
    assert cfg.get_text_config() is cfg.text_config

    wrapped = GlmLoopConfig.from_configs(cfg)
    assert wrapped.text.effective_num_hidden_layers == 106
    assert wrapped.vision is not None and wrapped.vision.depth == 24
    assert wrapped.quantization_config["quant_method"] == "mxfp8"
    assert wrapped.vocab_size == 154880


def test_register_hf_config_makes_auto_config_resolve_glm_loop():
    from transformers import AutoConfig

    register_hf_config()
    register_hf_config()  # idempotent
    cfg = AutoConfig.for_model("glm_loop", **_without_model_type(utils.glm54_top_config()))
    assert isinstance(cfg, GlmLoopHFConfig)
    assert isinstance(cfg.get_text_config(), config_mod.GlmLoopTextHFConfig)
    assert isinstance(AutoConfig.for_model("glm_loop_text"), config_mod.GlmLoopTextHFConfig)
    assert isinstance(
        AutoConfig.for_model("glm_loop_vision"), config_mod.GlmLoopVisionHFConfig
    )


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"loop_prelude_layers": 25}, "must sum to num_hidden_layers"),
        ({"loop_layers": 0}, "loop_layers >= 1"),
        ({"indexer_types": ["shared"] * 78}, "indexer_types must begin with full"),
        ({"layer_types": ["full_attention"] * 78}, "indexed_attention"),
        ({"mlp_layer_types": ["sparse"] * 78}, "first_k_dense_replace"),
        (
            {"rope_parameters": {"mrope_section": [8, 12, 11], "rope_theta": 8000000}},
            "mrope_section",
        ),
        ({"scoring_func": "softmax"}, "float32 sigmoid noaux_tc"),
        ({"hidden_act": "gelu"}, "hidden_act"),
        ({"qk_nope_head_dim": 128}, "qk_nope_head_dim"),
        ({"index_head_dim": 96}, "index_head_dim"),
        ({"attention_bias": True}, "attention_bias=False"),
    ],
)
def test_invalid_configs_are_refused(overrides, match):
    top = utils.glm54_top_config()
    top["text_config"].update(overrides)
    with pytest.raises(ValueError, match=match):
        GlmLoopTextConfig.from_configs(top)
