# SPDX-License-Identifier: Apache-2.0
"""CPU tests for GLM-5.4 plugin registration and factory validation."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch


def _local_src():
    name = "contrib_glm_loop_local_src_registration"
    if name not in sys.modules:
        path = Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_local_src = _local_src()
utils = _local_src.helper("glm_loop_test_utils")
src = _local_src.src_package()
factory = _local_src.src_module("factory")
config_mod = _local_src.src_module("config")
model_mod = _local_src.src_module("model")


def _without_model_type(cfg: dict) -> dict:
    return {k: v for k, v in cfg.items() if k != "model_type"}


def test_plugin_registers_arch_with_injected_vllm_stubs(monkeypatch):
    calls = []

    fake_vllm = types.ModuleType("vllm")

    class FakeModelRegistry:
        @classmethod
        def register_model(cls, arch, impl):
            calls.append((arch, impl))

    fake_vllm.ModelRegistry = FakeModelRegistry

    base_models = [("SomeOtherModel", object)]
    fake_registry = types.ModuleType("vllm_neuron.model.registry")
    fake_registry.get_models = lambda: list(base_models)

    fake_model_pkg = types.ModuleType("vllm_neuron.model")
    fake_model_pkg.registry = fake_registry
    fake_vllm_neuron = types.ModuleType("vllm_neuron")
    fake_vllm_neuron.model = fake_model_pkg

    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm_neuron", fake_vllm_neuron)
    monkeypatch.setitem(sys.modules, "vllm_neuron.model", fake_model_pkg)
    monkeypatch.setitem(sys.modules, "vllm_neuron.model.registry", fake_registry)

    src.register()
    src.register()  # safe to call more than once

    assert (src.ARCH, src.IMPL) in calls
    assert src.ARCH == "GlmLoopForConditionalGeneration"
    assert src.IMPL == "glm_loop_neuron.factory:GlmLoopForConditionalGeneration"
    names = [name for name, _ in fake_registry.get_models()]
    assert names.count(src.ARCH) == 1
    assert names[0] == "SomeOtherModel"


def test_factory_validate_accepts_glm54_and_tiny_configs():
    glm = factory.validate(utils.glm54_top_config())
    assert glm.effective_num_hidden_layers == 106

    tiny = factory.validate(utils.tiny_top_config())
    assert tiny.effective_num_hidden_layers == 8  # 6 physical + (2-1) * 2 loop


def test_supported_tensor_parallel_sizes():
    sizes = factory.supported_tensor_parallel_sizes(utils.glm54_top_config())
    assert sizes == [1, 2, 4, 8, 16, 32, 64]
    glm = factory.validate(utils.glm54_top_config())
    factory.validate_text_parallel(glm, 64)
    with pytest.raises(ValueError, match="--tensor-parallel-size 128"):
        factory.validate_text_parallel(glm, 128)
    tiny = factory.validate(utils.tiny_top_config())
    with pytest.raises(ValueError, match="Supported TP sizes"):
        factory.validate_text_parallel(tiny, 3)


def test_factory_refuses_unsupported_quantization_and_dtype():
    with pytest.raises(ValueError, match="quant_method"):
        factory.validate(utils.tiny_top_config(quantization="fp8"))
    top = utils.tiny_top_config()
    top["text_config"]["dtype"] = "float32"
    with pytest.raises(ValueError, match="bfloat16 activations only"):
        factory.validate(top)


def test_factory_from_configs_builds_p0_skeleton():
    model = factory.GlmLoopForConditionalGeneration.from_configs(
        utils.tiny_top_config()
    )
    assert isinstance(model, model_mod.GlmLoopForConditionalGeneration)
    assert model.config.effective_num_hidden_layers == 8
    assert model.quantization == "mxfp8"
    assert model.vision_config is not None
    with pytest.raises(NotImplementedError, match="P0 skeleton"):
        model(torch.zeros(1, dtype=torch.long), torch.zeros(1, dtype=torch.long))
    with pytest.raises(NotImplementedError):
        model.embed_input_ids(torch.tensor([0]))

    # The factory also satisfies vLLM's ModelRegistry protocol shape.
    assert factory.GlmLoopForConditionalGeneration.is_text_generation_model
    assert not factory.GlmLoopForConditionalGeneration.supports_multimodal


def test_hf_config_registration_is_exposed_from_factory_module():
    from transformers import AutoConfig

    config_mod.register_hf_config()
    cfg = AutoConfig.for_model("glm_loop", **_without_model_type(utils.tiny_top_config()))
    assert isinstance(cfg, config_mod.GlmLoopHFConfig)
