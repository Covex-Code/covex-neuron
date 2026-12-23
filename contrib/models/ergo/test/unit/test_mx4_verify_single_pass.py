# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for single-pass MXFP4 post-scale verify dispatch (``VLLM_NEURON_ERGO_MXFP4_VERIFY_CHUNK_T``).

Runs both under ``pytest`` and standalone via ``python3 test_mx4_verify_single_pass.py`` without NKI or vLLM.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import inspect
import os
import pathlib
import re
import sys
import types
import unittest
from dataclasses import dataclass
from unittest import mock

import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[5]
ERGO_SRC = REPO_ROOT / "contrib" / "models" / "ergo" / "src"
ERGO_README = REPO_ROOT / "contrib" / "models" / "ergo" / "README.md"


def _ensure_stubs() -> None:
    def _missing(name: str) -> bool:
        try:
            return name not in sys.modules and importlib.util.find_spec(name) is None
        except (ModuleNotFoundError, ValueError):
            return name not in sys.modules

    def _pkg(name: str, search_paths: list[str] | None = None) -> types.ModuleType:
        parts = name.split(".")
        for i in range(1, len(parts) + 1):
            sub = ".".join(parts[:i])
            if sub not in sys.modules:
                paths = list(search_paths) if (i == len(parts) and search_paths is not None) else []
                spec = importlib.machinery.ModuleSpec(sub, loader=None, is_package=True)
                spec.submodule_search_locations = paths
                mod = importlib.util.module_from_spec(spec)
                mod.__path__ = paths
                sys.modules[sub] = mod
                if i > 1:
                    setattr(sys.modules[".".join(parts[: i - 1])], parts[i - 1], mod)
        return sys.modules[name]

    if "ergo_neuron" not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            "ergo_neuron",
            str(ERGO_SRC / "__init__.py"),
            submodule_search_locations=[str(ERGO_SRC)],
        )
        assert spec is not None and spec.loader is not None
        pkg = importlib.util.module_from_spec(spec)
        sys.modules["ergo_neuron"] = pkg
        spec.loader.exec_module(pkg)

    if _missing("vllm"):
        ps = _pkg("vllm.distributed.parallel_state")
        ps.get_tp_group = lambda: None
        ps.get_dcp_group = lambda: None

    if _missing("vllm_neuron"):
        wl = _pkg("vllm_neuron.utils.weight_loader")

        @dataclass
        class _SafetensorsWeightLoader:
            transform: object = None
            spec: object = None

            def load(self, slices, rank):
                return (self.transform(slices, rank) if self.transform else slices[0][:]).contiguous()

        wl.SafetensorsWeightLoader = _SafetensorsWeightLoader
        wl.set_weight_loader = lambda p, loader: setattr(p, "_weight_loader", loader)
        wl.get_weight_loader = lambda p: getattr(p, "_weight_loader", _SafetensorsWeightLoader())
        wl.sharding_weight_loader = lambda **kw: _SafetensorsWeightLoader()
        _pkg("vllm_neuron.model.neuron_config").NeuronConfig = object
        _pkg("vllm_neuron.envs").VLLM_NEURON_CPU_MODE = True
        _pkg("vllm_neuron.utils.hardware_config").get_logical_nc_config = lambda: 2
        _pkg("vllm_neuron.utils.prefill_pack").pack_size = lambda: 1
        ds_mod = _pkg("vllm_neuron.utils.dspark_stack")
        ds_mod.enabled = lambda: False
        ds_mod.ENV = "VLLM_NEURON_DSPARK_STACK"

    if _missing("transformers"):
        _pkg("transformers").PretrainedConfig = type("PretrainedConfig", (), {})

    if _missing("nki"):
        nki_mod = _pkg("nki")
        nki_mod.jit = lambda fn=None, **kw: fn if fn is not None else (lambda f: f)
        nisa_mod = _pkg("nki.isa")
        nisa_mod.engine = types.SimpleNamespace(vector="vector", scalar="scalar", sync="sync", unknown="unknown")
        nki_mod.isa = nisa_mod
        nl_mod = _pkg("nki.language")
        nki_mod.language = nl_mod
        for dt in (
            "uint8",
            "int8",
            "float8_e4m3",
            "float8_e4m3fn",
            "float8_e5m2",
            "uint16",
            "int16",
            "bfloat16",
            "float16",
            "uint32",
            "int32",
            "float32",
        ):
            setattr(nl_mod, dt, dt)


_ensure_stubs()

from ergo_neuron import moe as ergo_moe  # noqa: E402
from ergo_neuron import mx4  # noqa: E402
from ergo_neuron import switches as ergo_switches  # noqa: E402
from ergo_neuron.config import ErgoConfig  # noqa: E402
from ergo_neuron.kernels.moe_tkg_mx_opt import (  # noqa: E402
    SBUF_BUDGET,
    build_decode_chunks_torch,
    pm_sbuf_bytes,
)

# Load inductor_cache module directly so fingerprint contract tests run even without full vLLM install.
_IC_SPEC = importlib.util.spec_from_file_location(
    "vllm_neuron.vllm.inductor_cache",
    str(REPO_ROOT / "vllm_neuron" / "vllm" / "inductor_cache.py"),
)
assert _IC_SPEC is not None and _IC_SPEC.loader is not None
inductor_cache = importlib.util.module_from_spec(_IC_SPEC)
_IC_SPEC.loader.exec_module(inductor_cache)


class _FakeGroup:
    def __init__(self, world_size: int = 1, rank: int = 0):
        self.world_size = world_size
        self.rank_in_group = rank


def _random_mxfp4_blocks_scales(n: int, k: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    blocks = torch.randint(0, 256, (n, k // 2), generator=g, dtype=torch.uint8)
    nb = k // mx4.MX_BLOCK
    sc = (120 + torch.randint(-3, 3, (n, nb), generator=g)).to(torch.uint8)
    far = torch.rand(n, nb, generator=g) < 0.03
    drop = torch.randint(15, 28, (n, nb), generator=g)
    sc = torch.where(far, (sc.int() - drop).clamp(min=mx4.SCALE_MIN), sc.int()).to(torch.uint8)
    return blocks, sc


def _pack_for_layer(bu, su, bd, sd):
    up_c = torch.stack([mx4.pack_expert_codes(bu[e], n_shards=2) for e in range(bu.shape[0])])
    up_s = torch.stack([mx4.pack_expert_scales(bu[e], su[e], n_shards=2) for e in range(bu.shape[0])])
    dn_c = torch.stack([mx4.pack_expert_codes(bd[e], n_shards=1) for e in range(bd.shape[0])])
    dn_s = torch.stack([mx4.pack_expert_scales(bd[e], sd[e], n_shards=1) for e in range(bd.shape[0])])
    return up_c, up_s, dn_c, dn_s


def _simulate_pm_fused_torch(
    x, chunk_exp, chunk_tok, chunk_aff, num_chunks, up_codes, up_sc, dn_codes, dn_sc, expert_norm, eps, **_kw
):
    """Exact algorithmic mirror of ergo_moe_tkg_mx_pm_fused_kernel's chunk loop in FP32."""
    T, H = x.shape
    out = torch.zeros(T, H, dtype=torch.float32)
    n = int(num_chunks.item())
    for c in range(n):
        e = int(chunk_exp[c, 0].item())
        up_w = mx4.dequant_packed_kn(up_codes[e], up_sc[e])
        dn_w = mx4.dequant_packed_kn(dn_codes[e], dn_sc[e])
        toks = chunk_tok[c]
        affs = chunk_aff[c]
        valid = toks >= 0
        # Gather with oob_mode.skip (0.0 for -1)
        xc = torch.zeros(toks.shape[0], H, dtype=x.dtype)
        if valid.any():
            xc[valid] = x[toks[valid].long()]
        h = torch.relu(xc.float() @ up_w).square().to(x.dtype)
        y = h.float() @ dn_w
        y = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + float(eps))
        contrib = y * expert_norm[e].unsqueeze(0) * affs.unsqueeze(1)
        if valid.any():
            idx = toks[valid].long()
            out[idx] = out[idx] + contrib[valid]
    return out


class TestMxfp4VerifySinglePass(unittest.TestCase):
    def test_parse_mxfp4_verify_chunk_t(self) -> None:
        self.assertEqual(ergo_moe._parse_mxfp4_verify_chunk_t(""), 0)
        self.assertEqual(ergo_moe._parse_mxfp4_verify_chunk_t("0"), 0)
        self.assertEqual(ergo_moe._parse_mxfp4_verify_chunk_t(" 4 "), 4)
        for v in (1, 2, 4, 8):
            self.assertEqual(ergo_moe._parse_mxfp4_verify_chunk_t(str(v)), v)
        for bad in ("-1", "3", "6", "16", "true", "abc"):
            with self.assertRaises(ValueError):
                ergo_moe._parse_mxfp4_verify_chunk_t(bad)

    def test_build_decode_chunks_verify_sizes_dropless(self) -> None:
        for T in (64, 65, 96, 128):
            for chunk_t in (4, 8):
                # Empty routing -> 0 active chunks
                ce, ct, ca, nc = build_decode_chunks_torch(torch.zeros(T, 4), chunk_t=chunk_t)
                self.assertEqual(int(nc), 0)
                self.assertEqual(ct.shape[1], chunk_t)

                # Worst-case saturation: all T tokens hit expert 3 -> zero tokens dropped
                comb = torch.zeros(T, 4, dtype=torch.float32)
                comb[:, 3] = torch.linspace(0.1, 1.0, T)
                ce, ct, ca, nc = build_decode_chunks_torch(comb, chunk_t=chunk_t)
                expected_chunks = (T + chunk_t - 1) // chunk_t
                self.assertEqual(int(nc), expected_chunks)
                seen = {}
                for i in range(int(nc)):
                    self.assertEqual(int(ce[i, 0]), 3)
                    for j in range(chunk_t):
                        t = int(ct[i, j])
                        if t >= 0:
                            self.assertNotIn(t, seen)
                            seen[t] = float(ca[i, j])
                        else:
                            self.assertEqual(float(ca[i, j]), 0.0)
                self.assertEqual(set(seen.keys()), set(range(T)))
                for t, w in seen.items():
                    self.assertAlmostEqual(w, float(comb[t, 3]), places=6)

    def _build_layer(self, H=256, I=256, E=4, verify_chunk_t=0):
        cfg = ErgoConfig(
            hidden_size=H,
            num_experts=E,
            moe_intermediate_size=I,
            shared_intermediate_size=I,
            num_experts_per_tok=2,
            rms_norm_eps=1e-6,
        )
        with (
            mock.patch.object(ergo_moe, "get_tp_group", return_value=_FakeGroup(1, 0)),
            mock.patch.object(ergo_moe, "_EXPERTS_MXFP4", True),
            mock.patch.object(ergo_moe, "_MXFP4_POST_SCALE", True),
            mock.patch.object(ergo_moe, "_MXFP4_VERIFY_CHUNK_T", verify_chunk_t),
        ):
            layer = ergo_moe.ErgoMoE(cfg)
        bu, su = zip(*(_random_mxfp4_blocks_scales(I, H, 10 + 2 * e) for e in range(E)))
        bd, sd = zip(*(_random_mxfp4_blocks_scales(H, I, 11 + 2 * e) for e in range(E)))
        up_c, up_s, dn_c, dn_s = _pack_for_layer(torch.stack(bu), torch.stack(su), torch.stack(bd), torch.stack(sd))
        g = torch.Generator().manual_seed(99)
        with torch.no_grad():
            layer.up_codes.copy_(up_c)
            layer.up_sc.copy_(up_s)
            layer.dn_codes.copy_(dn_c)
            layer.dn_sc.copy_(dn_s)
            layer.expert_norm.copy_(0.5 + torch.rand(E, H, generator=g))
            layer.router_weight.copy_(torch.randn(H, E, generator=g, dtype=torch.bfloat16) * 0.1)
            layer.router_bias.zero_()
        return layer

    def test_verify_dispatch_chunked_vs_single_pass_and_parity(self) -> None:
        calls: list[tuple[str, int, int]] = []

        def _fake_wrap_nki(fn):
            fname = getattr(fn, "__name__", str(fn))

            class _Runner:
                def __getitem__(self, _grid):
                    def _call(**kw):
                        calls.append((fname, int(kw["x"].shape[0]), int(kw["chunk_tok"].shape[1])))
                        return _simulate_pm_fused_torch(**kw)

                    return _call

            return _Runner()

        fake_hop = types.ModuleType("libtorch_neuronx_lite.nki.nki_hop")
        fake_hop.wrap_nki = _fake_wrap_nki
        fake_mods = {
            "libtorch_neuronx_lite": types.ModuleType("libtorch_neuronx_lite"),
            "libtorch_neuronx_lite.nki": types.ModuleType("libtorch_neuronx_lite.nki"),
            "libtorch_neuronx_lite.nki.nki_hop": fake_hop,
        }

        layer_off = self._build_layer(verify_chunk_t=0)
        layer_tm4 = self._build_layer(verify_chunk_t=4)
        layer_tm8 = self._build_layer(verify_chunk_t=8)
        # Share identical weights for exact parity comparison
        layer_tm4.load_state_dict(layer_off.state_dict())
        layer_tm8.load_state_dict(layer_off.state_dict())

        g = torch.Generator().manual_seed(123)
        with torch.no_grad():
            for T in (64, 96, 128):
                x = (torch.randn(T, 256, generator=g) * 0.25).bfloat16()
                # Simulate DSpark verify bucket with trailing padding rows
                token_mask = torch.ones(T, dtype=torch.bool)
                token_mask[T - 11 :] = False

                with mock.patch.dict(sys.modules, fake_mods), mock.patch.dict(
                    os.environ, {"VLLM_NEURON_ERGO_MXFP4_ROWS_IMPL": "chunked"}
                ):
                    calls.clear()
                    y_off = layer_off.forward_routed(x, token_mask=token_mask)
                    self.assertEqual(len(calls), T // 32)
                    self.assertTrue(all(t == 32 and tm == 4 for _, t, tm in calls))

                    calls.clear()
                    y_tm4 = layer_tm4.forward_routed(x, token_mask=token_mask)
                    self.assertEqual(calls, [("ergo_moe_tkg_mx_pm_fused_kernel", T, 4)])

                    calls.clear()
                    y_tm8 = layer_tm8.forward_routed(x, token_mask=token_mask)
                    self.assertEqual(calls, [("ergo_moe_tkg_mx_pm_fused_kernel", T, 8)])

                # Compare against exact dense MXFP4 reference
                with mock.patch.object(ergo_moe, "_REFERENCE", True):
                    y_ref = layer_off.forward_routed(x, token_mask=token_mask)

                for y_got in (y_off, y_tm4, y_tm8):
                    self.assertEqual(y_got.shape, (T, 256))
                    self.assertEqual(y_got.dtype, torch.float32)
                    # Padded verify rows must produce exact zeros
                    self.assertTrue(torch.equal(y_got[~token_mask], torch.zeros_like(y_got[~token_mask])))
                    rel = float((y_got - y_ref).abs().max() / y_ref.abs().max())
                    self.assertLess(rel, 1e-5, f"T={T} rel={rel}")

                # Single-pass Tm=4 and Tm=8 must match chunked output identically within float32 add order
                self.assertLess(float((y_tm8 - y_off).abs().max() / y_off.abs().max()), 1e-5)

    def test_verify_chunk_t_boundary_dispatch(self) -> None:
        layer = self._build_layer(verify_chunk_t=8)
        with (
            torch.no_grad(),
            mock.patch.dict(os.environ, {"VLLM_NEURON_ERGO_MXFP4_ROWS_IMPL": "chunked"}),
            mock.patch.object(layer, "_routed_tkg_mx", return_value=torch.zeros(32, 256)) as m_tkg,
            mock.patch.object(layer, "_routed_tkg_mx_pm_fused", return_value=torch.zeros(64, 256)) as m_fused,
            mock.patch.object(layer, "_routed_tkg_mx_chunks", return_value=torch.zeros(64, 256)) as m_chunks,
            mock.patch.object(layer, "_routed_blocksparse_mx", return_value=torch.zeros(256, 256)) as m_prefill,
        ):
            # T <= 32 stays on standard decode path
            layer.forward_routed(torch.randn(32, 256).bfloat16())
            m_tkg.assert_called_once()
            m_fused.assert_not_called()

            # 33 <= T <= 128 uses single-pass pm_fused when both post_scale and verify_chunk_t are set
            layer.forward_routed(torch.randn(64, 256).bfloat16())
            m_fused.assert_called_once()
            self.assertEqual(m_fused.call_args.kwargs.get("chunk_t"), 8)

            # T >= 129 stays on blocksparse prefill
            layer.forward_routed(torch.randn(256, 256).bfloat16())
            m_prefill.assert_called_once()

            # Without MXFP4_POST_SCALE=1, verify_chunk_t falls back to 32-token chunks
            layer.mxfp4_post_scale = False
            layer.forward_routed(torch.randn(64, 256).bfloat16())
            m_chunks.assert_called_once()

    def test_mxfp4_ignores_fp8_compact_and_rows_flags(self) -> None:
        calls: list[str] = []

        def _fake_wrap_nki(fn):
            fname = getattr(fn, "__name__", str(fn))

            class _Runner:
                def __getitem__(self, _grid):
                    def _call(**kw):
                        calls.append(fname)
                        return _simulate_pm_fused_torch(**kw)

                    return _call

            return _Runner()

        fake_hop = types.ModuleType("libtorch_neuronx_lite.nki.nki_hop")
        fake_hop.wrap_nki = _fake_wrap_nki
        fake_mods = {
            "libtorch_neuronx_lite": types.ModuleType("libtorch_neuronx_lite"),
            "libtorch_neuronx_lite.nki": types.ModuleType("libtorch_neuronx_lite.nki"),
            "libtorch_neuronx_lite.nki.nki_hop": fake_hop,
        }
        layer = self._build_layer(verify_chunk_t=8)
        x = torch.randn(64, 256).bfloat16()
        with (
            torch.no_grad(),
            mock.patch.dict(sys.modules, fake_mods),
            mock.patch.object(ergo_moe, "_COMPACT", True),
            mock.patch.object(ergo_moe, "_ROWS_KERNEL", True),
            mock.patch.object(layer, "_routed_reference_mx", side_effect=AssertionError("must not fall back to reference")),
        ):
            y = layer.forward_routed(x)
        self.assertEqual(y.shape, (64, 256))
        self.assertEqual(calls, ["ergo_moe_tkg_mx_pm_fused_kernel"])

    def test_pm_sbuf_budget_production_dims(self) -> None:
        # Production Ergo per-rank dims at TP=64, LNC=2: H=8192, I=4096 (Ih=2048/core), El=4
        for tm in (1, 2, 4, 8):
            used = pm_sbuf_bytes(tm, H=8192, Ih=2048, E=4, nbuf=4, nconv=2, up_g=4, fused=True)
            self.assertLessEqual(used, SBUF_BUDGET, f"Tm={tm}: SBUF {used} > {SBUF_BUDGET}")

    def test_switch_table_readme_and_inductor_cache_sync(self) -> None:
        name = "VLLM_NEURON_ERGO_MXFP4_VERIFY_CHUNK_T"
        self.assertIn(name, ergo_switches.SWITCHES)
        row = ergo_switches.SWITCHES[name]
        self.assertEqual(row.kind, "graph")
        self.assertEqual(row.default, "0")
        self.assertEqual(row.probe, "4")
        self.assertEqual(row.anchor, "settings")

        # Check README row exists under the exact heading named by row.anchor
        readme_text = ERGO_README.read_text(encoding="utf-8")
        pat = re.compile(r"VLLM_NEURON_[A-Z0-9]+(?:_[A-Z0-9]+)*")
        rows: dict[str, str] = {}
        heading, fenced = "", False
        for line in readme_text.splitlines():
            if line.startswith("```"):
                fenced = not fenced
            elif fenced:
                continue
            elif line.startswith("#"):
                heading = re.sub(r"[^\w\- ]", "", line.lstrip("#").strip().lower()).replace(" ", "-")
            else:
                m = re.match(r"^\|\s*`(" + pat.pattern + r")`\s*\|", line)
                if m:
                    rows.setdefault(m.group(1), heading)
        self.assertEqual(rows.get(name), row.anchor)
        self.assertRegex(readme_text, re.compile(r"^\|\s*`" + name + r"`\s*\|\s*`0`\s*\|", re.M))

        # Check the new switch is referenced in contrib/models/ergo/src and registered in switches.py
        found = set()
        for p in ERGO_SRC.rglob("*.py"):
            if p.name != "switches.py":
                found.update(pat.findall(p.read_text(encoding="utf-8")))
        self.assertIn(name, found)
        self.assertIn(name, ergo_switches.SWITCHES)

        # Check every name referenced in inductor_cache._model_graph_switches / build_fingerprint_inputs is a graph row
        key_src = inspect.getsource(inductor_cache._model_graph_switches) + inspect.getsource(
            inductor_cache.build_fingerprint_inputs
        )
        key_names = set(pat.findall(key_src))
        self.assertIn(name, key_names)
        bad = [n for n in sorted(key_names) if n not in ergo_switches.SWITCHES or ergo_switches.SWITCHES[n].kind != "graph"]
        self.assertEqual(bad, [])

        # Live compile-cache fingerprint contract (identical to test_switches_complete.py):
        # unset -> {}, default "0" -> {}, probe "8" -> keyed
        clean_env = {k: v for k, v in os.environ.items() if k not in ergo_switches.SWITCHES}
        with mock.patch.dict(os.environ, clean_env, clear=True):
            self.assertEqual(inductor_cache._model_graph_switches(), {})
            os.environ[name] = "0"
            self.assertEqual(inductor_cache._model_graph_switches(), {})
            for probe_val in ("1", "2", "4", "8"):
                os.environ[name] = probe_val
                self.assertEqual(inductor_cache._model_graph_switches(), {name: probe_val})


if __name__ == "__main__":
    unittest.main()
