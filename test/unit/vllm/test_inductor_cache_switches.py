# SPDX-License-Identifier: Apache-2.0
"""Compile-cache fingerprint coverage for Ergo graph-changing environment switches.

Verifies that ``vllm_neuron.vllm.inductor_cache.build_fingerprint_inputs`` keys
graph-changing Ergo switches (such as ``VLLM_NEURON_ERGO_PREFILL_FP32_ACC`` from
#39 and ``VLLM_NEURON_ERGO_MOE_REFERENCE``) under ``model_switches`` when enabled,
preserves existing default fingerprints when unset or ``"0"``, ignores host-only
paths (``VLLM_NEURON_ERGO_SHARD_CACHE``), and stays in sync with every
``VLLM_NEURON_*`` switch read under ``contrib/models/ergo/src``.

Runs under both ``pytest`` and ``python3 -I test/unit/vllm/test_inductor_cache_switches.py -v``.
"""

from __future__ import annotations

import os
import pathlib
import re
import sys
import tempfile
import unittest
from types import ModuleType, SimpleNamespace
from unittest import mock

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_inductor_cache() -> ModuleType:
    if sys.version_info >= (3, 10):
        try:
            from vllm_neuron.vllm import inductor_cache as mod

            return mod
        except ModuleNotFoundError:
            pass
    # Fallback for bare Python environments without torch / Python < 3.10.
    if "torch" not in sys.modules:
        stub_torch = ModuleType("torch")
        stub_torch.__version__ = "0.0.0-stub"
        stub_torch._dynamo = SimpleNamespace(
            config=SimpleNamespace(caching_precompile=False)
        )
        stub_torch._functorch = SimpleNamespace(
            config=SimpleNamespace(enable_autograd_cache=False)
        )
        sys.modules["torch"] = stub_torch
    for pkg in ("vllm_neuron", "vllm_neuron.utils", "vllm_neuron.vllm"):
        sys.modules.setdefault(pkg, ModuleType(pkg))
    if not hasattr(sys.modules["vllm_neuron"], "envs"):
        sys.modules["vllm_neuron"].envs = SimpleNamespace(
            VLLM_NEURON_CPU_MODE=True,
            VLLM_NEURON_PRECOMPILE_GUARD_FILTER=None,
            VLLM_NEURON_DEBUG_MODE=False,
            VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION=0.3,
            VLLM_NEURON_RESERVED_HEADROOM_GIB=None,
            get_compile_backend_name=lambda: "native",
            get_neuron_torch_compile_cache_dir=lambda: "/tmp/torch_compile",
            is_native_backend=lambda: True,
        )
        sys.modules["vllm_neuron.envs"] = sys.modules["vllm_neuron"].envs
    hw_mod = ModuleType("vllm_neuron.utils.hardware_config")
    hw_mod.get_logical_nc_config = lambda: 2
    sys.modules["vllm_neuron.utils.hardware_config"] = hw_mod

    ic_path = REPO_ROOT / "vllm_neuron" / "vllm" / "inductor_cache.py"
    src = "from __future__ import annotations\n" + ic_path.read_text(encoding="utf-8")
    mod = ModuleType("vllm_neuron.vllm.inductor_cache")
    mod.__file__ = str(ic_path)
    exec(compile(src, str(ic_path), "exec"), mod.__dict__)
    sys.modules["vllm_neuron.vllm.inductor_cache"] = mod
    return mod


ic = _load_inductor_cache()

ERGO_SRC = REPO_ROOT / "contrib" / "models" / "ergo" / "src"
SWITCH_RE = re.compile(r"VLLM_NEURON_[A-Z0-9]+(?:_[A-Z0-9]+)*")

GRAPH_SWITCHES: dict[str, tuple[str, str]] = {
    "VLLM_NEURON_ERGO_FP32_COLLECTIVES": ("0", "1"),
    "VLLM_NEURON_ERGO_PREFILL_FP32_ACC": ("0", "1"),
    "VLLM_NEURON_ERGO_MOE_REFERENCE": ("0", "1"),
}

HOST_ONLY_SWITCHES: set[str] = {
    "VLLM_NEURON_ERGO_SHARD_CACHE",
}


def _scan_ergo_switches(src_root: pathlib.Path) -> dict[str, str]:
    found: dict[str, str] = {}
    for path in sorted(src_root.rglob("*.py")):
        if path.name == "switches.py":
            continue
        for name in SWITCH_RE.findall(path.read_text(encoding="utf-8")):
            found.setdefault(name, path.relative_to(src_root).as_posix())
    return found


class TestInductorCacheModelSwitches(unittest.TestCase):
    def _clean_env_dict(self) -> dict[str, str]:
        return {
            k: v
            for k, v in os.environ.items()
            if not k.startswith("VLLM_NEURON_")
        }

    def _build_inputs(self, extra_env: dict[str, str] | None = None) -> dict[str, object]:
        env = self._clean_env_dict()
        if extra_env:
            env.update(extra_env)
        cfg = SimpleNamespace(compute_hash=lambda: "cfg_hash")
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(ic, "_collect_buckets", return_value={}),
            mock.patch.object(ic, "_kv_cache_sizing", return_value={}),
            mock.patch.object(ic, "_prefix_match_unit", return_value=None),
            mock.patch.object(ic, "_platform_target", return_value="trn2"),
            mock.patch.object(ic, "_compiler_options", return_value={}),
            mock.patch.object(ic, "_versions", return_value={}),
            mock.patch.object(ic, "_neff_cache_dir", return_value=""),
        ):
            return ic.build_fingerprint_inputs(cfg, None)

    def test_unset_switches_omit_model_switches_key(self) -> None:
        inputs = self._build_inputs()
        self.assertNotIn("model_switches", inputs)

    def test_graph_switches_preserve_default_and_change_fingerprint_when_enabled(
        self,
    ) -> None:
        base_inputs = self._build_inputs()
        base_fp = ic.compute_fingerprint(base_inputs)

        for name, (default_val, probe_val) in sorted(GRAPH_SWITCHES.items()):
            with self.subTest(switch=name):
                default_inputs = self._build_inputs({name: default_val})
                self.assertEqual(default_inputs, base_inputs)
                self.assertEqual(ic.compute_fingerprint(default_inputs), base_fp)

                probe_inputs = self._build_inputs({name: probe_val})
                self.assertEqual(probe_inputs.get("model_switches"), {name: probe_val})
                self.assertNotEqual(ic.compute_fingerprint(probe_inputs), base_fp)

    def test_distinct_graph_switches_yield_distinct_fingerprints(self) -> None:
        fp_sa3 = ic.compute_fingerprint(
            self._build_inputs({"VLLM_NEURON_ERGO_PREFILL_FP32_ACC": "1"})
        )
        fp_sa4 = ic.compute_fingerprint(
            self._build_inputs({"VLLM_NEURON_ERGO_FP32_COLLECTIVES": "1"})
        )
        fp_sa4_true = ic.compute_fingerprint(
            self._build_inputs({"VLLM_NEURON_ERGO_FP32_COLLECTIVES": "true"})
        )
        self.assertEqual(fp_sa4, fp_sa4_true)
        fp_ref = ic.compute_fingerprint(
            self._build_inputs({"VLLM_NEURON_ERGO_MOE_REFERENCE": "1"})
        )
        fp_all = ic.compute_fingerprint(
            self._build_inputs(
                {
                    "VLLM_NEURON_ERGO_FP32_COLLECTIVES": "1",
                    "VLLM_NEURON_ERGO_PREFILL_FP32_ACC": "1",
                    "VLLM_NEURON_ERGO_MOE_REFERENCE": "1",
                }
            )
        )
        self.assertEqual(len({fp_sa3, fp_sa4, fp_ref, fp_all}), 4)

    def test_host_only_switch_does_not_change_fingerprint(self) -> None:
        base_fp = ic.compute_fingerprint(self._build_inputs())
        shard_fp = ic.compute_fingerprint(
            self._build_inputs({"VLLM_NEURON_ERGO_SHARD_CACHE": "/tmp/ergo-shards"})
        )
        self.assertEqual(shard_fp, base_fp)

    def test_every_ergo_source_switch_is_classified(self) -> None:
        found = _scan_ergo_switches(ERGO_SRC)
        switches_py = ERGO_SRC / "switches.py"
        registered: set[str] = set()
        if switches_py.is_file():
            ns: dict[str, object] = {}
            exec(compile(switches_py.read_text(encoding="utf-8"), str(switches_py), "exec"), ns)
            registered = set(ns.get("SWITCHES", {}))
        known = set(GRAPH_SWITCHES) | HOST_ONLY_SWITCHES | registered
        unlisted = [
            f"{n} (in {loc})" for n, loc in sorted(found.items()) if n not in known
        ]
        self.assertEqual(
            unlisted,
            [],
            "Classify new VLLM_NEURON_* switches in contrib/models/ergo/src and add "
            "graph-changing switches to inductor_cache._model_graph_switches(): "
            f"{unlisted}",
        )

    def test_planted_missing_switch_is_detected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            (tmp / "dummy.py").write_text(
                'import os\nX = os.environ.get("VLLM_NEURON_ERGO_UNKEYED_FLAG", "0")\n',
                encoding="utf-8",
            )
            found = _scan_ergo_switches(tmp)
            known = set(GRAPH_SWITCHES) | HOST_ONLY_SWITCHES
            self.assertEqual(
                [n for n in found if n not in known],
                ["VLLM_NEURON_ERGO_UNKEYED_FLAG"],
            )

        with mock.patch.object(ic, "_model_graph_switches", return_value={}):
            base_fp = ic.compute_fingerprint(self._build_inputs())
            unkeyed_fp = ic.compute_fingerprint(
                self._build_inputs({"VLLM_NEURON_ERGO_PREFILL_FP32_ACC": "1"})
            )
            self.assertEqual(unkeyed_fp, base_fp)


if __name__ == "__main__":
    unittest.main()
