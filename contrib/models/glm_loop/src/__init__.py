# SPDX-License-Identifier: Apache-2.0
"""GLM-5.4 (``GlmLoopForConditionalGeneration``) for vLLM Neuron (contrib model).

Contrib models are not in ``vllm_neuron/model/registry.py``. ``register()`` makes
this one available without changing the plugin:

  1. transformers' ``AutoConfig``: the checkpoint's ``model_type: glm_loop`` (and
     its nested ``glm_loop_text`` / ``glm_loop_vision`` configs).
  2. vLLM's ``ModelRegistry``: the ``GlmLoopForConditionalGeneration`` architecture.
  3. vLLM Neuron's model list (``vllm_neuron.model.registry.get_models``), so the
     platform and runner treat it like a built-in model.

``pip install -e contrib/models/glm_loop`` adds a ``vllm.general_plugins`` entry
point, so vLLM calls ``register()`` in every process (``vllm serve`` and
``LLM(...)``).

Status: P0 skeleton (config, loop layout, weight index/plan, registration).
The forward pass lands in P1/P2; see ``README.md``.
"""

import logging

ARCH = "GlmLoopForConditionalGeneration"
IMPL = "glm_loop_neuron.factory:GlmLoopForConditionalGeneration"


class _DropOverwriteWarning(logging.Filter):
    def filter(self, record):
        return ARCH not in record.getMessage()


def _extend_neuron_model_list() -> None:
    from vllm_neuron.model import registry

    if getattr(registry.get_models, "_glm_loop", False):
        return
    original = registry.get_models

    def get_models():
        from .factory import GlmLoopForConditionalGeneration

        models = [m for m in original() if m[0] != ARCH]
        return models + [(ARCH, GlmLoopForConditionalGeneration)]

    get_models._glm_loop = True  # type: ignore[attr-defined]
    registry.get_models = get_models


def register() -> None:
    """Make GLM-5.4 available to vLLM Neuron. Safe to call more than once."""
    from vllm import ModelRegistry

    from .config import register_hf_config

    register_hf_config()
    log = logging.getLogger("vllm.model_executor.models.registry")
    quiet = _DropOverwriteWarning()
    log.addFilter(quiet)
    try:
        ModelRegistry.register_model(ARCH, IMPL)
    finally:
        log.removeFilter(quiet)
    _extend_neuron_model_list()


__all__ = ["ARCH", "IMPL", "register"]
