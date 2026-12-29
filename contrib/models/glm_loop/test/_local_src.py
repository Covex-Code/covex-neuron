# SPDX-License-Identifier: Apache-2.0
"""Load this contrib model's ``src/`` package by file location.

A contrib model is not part of the ``vllm_neuron`` package, so tests load
``src/`` under a model-unique package name to avoid colliding with other
contrib folders.
"""

from __future__ import annotations

import importlib
import importlib.util
import pathlib
import sys
from types import ModuleType

SRC_PACKAGE_NAME = "contrib_glm_loop_src"
_TEST_DIR = pathlib.Path(__file__).resolve().parent
_SRC_DIR = _TEST_DIR.parent / "src"
_HELPER_PREFIX = "contrib_glm_loop_test_"


def src_package() -> ModuleType:
    """Return the ``src`` package of this contrib model, loading it once."""
    if SRC_PACKAGE_NAME not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            SRC_PACKAGE_NAME,
            _SRC_DIR / "__init__.py",
            submodule_search_locations=[str(_SRC_DIR)],
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[SRC_PACKAGE_NAME] = module
        spec.loader.exec_module(module)
    return sys.modules[SRC_PACKAGE_NAME]


def src_module(name: str) -> ModuleType:
    """Return a module of the ``src`` package, for example ``"config"``."""
    src_package()
    return importlib.import_module(f"{SRC_PACKAGE_NAME}.{name}")


def helper(name: str) -> ModuleType:
    """Return a shared test helper of this ``test/`` directory by file location."""
    module_name = _HELPER_PREFIX + name
    if module_name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            module_name, _TEST_DIR / f"{name}.py"
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
    return sys.modules[module_name]
