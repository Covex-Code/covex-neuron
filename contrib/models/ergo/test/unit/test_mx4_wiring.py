# SPDX-License-Identifier: Apache-2.0
"""Tests for native MXFP4 routed-expert wiring (VLLM_NEURON_ERGO_EXPERTS_MXFP4)
and the self-contained block-sparse prefill kernel (``kernels/moe_cte_mx.py``).

Works both inside a full vLLM/Neuron environment and standalone with
``pytest --noconftest`` (missing ``vllm`` / ``vllm_neuron`` / ``transformers`` /
``nkilib`` modules are stubbed only when absent).
"""

from __future__ import annotations

import importlib.util
import math
import os
import subprocess
import sys
import types
from dataclasses import dataclass

import numpy as np
import pytest
import torch
from torch import nn

from ergo_neuron import mx4
from ergo_neuron.mxfp4 import mxfp4_dequant_reference, mxfp4_to_fp8_rows


def _ensure_ergo_import_stubs():
    """Install minimal stubs for optional host dependencies only when not importable."""

    def _missing(name: str) -> bool:
        try:
            return name not in sys.modules and importlib.util.find_spec(name) is None
        except (ModuleNotFoundError, ValueError):
            return name not in sys.modules

    def _pkg(name: str) -> types.ModuleType:
        parts = name.split(".")
        for i in range(1, len(parts) + 1):
            sub = ".".join(parts[:i])
            if sub not in sys.modules:
                mod = types.ModuleType(sub)
                mod.__path__ = []
                sys.modules[sub] = mod
                if i > 1:
                    setattr(sys.modules[".".join(parts[: i - 1])], parts[i - 1], mod)
        return sys.modules[name]

    if _missing("vllm.distributed.parallel_state"):
        ps = _pkg("vllm.distributed.parallel_state")
        ps.get_tp_group = lambda: None
        ps.get_dcp_group = lambda: None
    if _missing("vllm.model_executor.models.interfaces"):
        _pkg("vllm.model_executor.models.interfaces").SupportsEagle3 = type("SupportsEagle3", (), {})

    if _missing("vllm_neuron.envs"):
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

        nps = _pkg("vllm_neuron.parallel.neuron_parallel_state")
        nps.shard_select = lambda t, dim, group: t.chunk(group.world_size, dim=dim)[group.rank_in_group]

        _pkg("vllm_neuron.envs").VLLM_NEURON_ERGO_FP32_COLLECTIVES = False
        _pkg("vllm_neuron.functional")
        nnn = _pkg("vllm_neuron.nn")
        nnn.ColumnParallelLinear = object
        _pkg("vllm_neuron.nn.embedding").VocabDimShardedEmbedding = object
        _pkg("vllm_neuron.nn.sampler").Sampler = object
        _pkg("vllm_neuron.model.neuron_config").NeuronConfig = object
        kvc = _pkg("vllm_neuron.model.kv_cache")
        kvc.KVSpec = object
        kvc.LayerSpec = object
        kvc.paged_slot_indices = lambda *a, **kw: (None, None)
        _pkg("vllm_neuron.utils.checkpoints").SafetensorsCheckpoint = object
        _pkg("vllm_neuron.utils.dtype_utils").FP8_CLAMP_MAX = 240.0
        _pkg("vllm_neuron.utils.prefill_pack").pack_size = lambda: 1
        _pkg("vllm_neuron.vllm.spec_decode.decorator").async_speculative_decoding = lambda cls: cls
        ad = _pkg("vllm_neuron.functional.attention.attention_decode")
        ad.packed_fp8_viable_for_bucket = lambda *a, **kw: False
        ad.scatter_packed_k = lambda *a, **kw: None

    if _missing("transformers"):
        _pkg("transformers").PretrainedConfig = type("PretrainedConfig", (), {})

    if _missing("nkilib"):
        ct = _pkg("nkilib.core.utils.common_types")
        ct.NormType = types.SimpleNamespace(RMS_NORM="rms_norm")


_ensure_ergo_import_stubs()

from ergo_neuron import model as ergo_model  # noqa: E402
from ergo_neuron import moe as ergo_moe  # noqa: E402
from ergo_neuron.config import ErgoConfig  # noqa: E402


# --------------------------------------------------------------------------- helpers


class _FakeGroup:
    def __init__(self, world_size: int = 1, rank: int = 0):
        self.world_size = world_size
        self.rank_in_group = rank


class _TrackingSlice:
    """Wraps a tensor like ``PySafeSlice`` and records every requested dim-0 slice length."""

    def __init__(self, tensor: torch.Tensor):
        self.tensor = tensor
        self.lens: list[int] = []

    def __getitem__(self, idx):
        out = self.tensor[idx]
        if isinstance(idx, slice):
            self.lens.append(len(range(*idx.indices(self.tensor.shape[0]))))
        else:
            self.lens.append(1)
        return out


def _get_loader(param: nn.Parameter):
    for attr in ("_weight_loader", "weight_loader"):
        if hasattr(param, attr):
            return getattr(param, attr)
    from vllm_neuron.utils.weight_loader import get_weight_loader

    return get_weight_loader(param)


def _to_blocks(codes: torch.Tensor) -> torch.Tensor:
    return (codes[..., 0::2] | (codes[..., 1::2] << 4)).to(torch.uint8)


def _random_mxfp4(n: int, k: int, seed: int = 0, outliers: bool = True, extremes: bool = True):
    g = torch.Generator().manual_seed(seed)
    codes = torch.randint(0, 16, (n, k), generator=g, dtype=torch.uint8)
    nb = k // mx4.MX_BLOCK
    scales = (120 + torch.randint(-3, 3, (n, nb), generator=g)).to(torch.uint8)
    blk = codes.view(n, nb, mx4.MX_BLOCK)
    blk[torch.rand(n, nb, generator=g) < 0.01] = 0
    if outliers:
        far = torch.rand(n, nb, generator=g) < 0.02
        drop = torch.randint(14, 31, (n, nb), generator=g)
        scales = torch.where(far, (scales.int() - drop).clamp(min=mx4.SCALE_MIN), scales.int()).to(torch.uint8)
        if extremes:
            scales[0, 0], scales[1, 0] = mx4.SCALE_MIN, mx4.SCALE_MAX
            blk[2, 0], blk[3, 0] = 0, 8  # +0 and -0
            scales[2, 0], scales[3, 0] = 249, 254
    return codes, scales


def _mx_experts(E: int, H: int, I: int, seed: int = 0, outliers: bool = True):
    up = [_random_mxfp4(I, H, seed=seed + 2 * e, outliers=False) for e in range(E)]
    dn = [_random_mxfp4(H, I, seed=seed + 2 * e + 1, outliers=outliers, extremes=False) for e in range(E)]
    cu, su = (torch.stack(t) for t in zip(*up))
    cd, sd = (torch.stack(t) for t in zip(*dn))
    su = su.clamp(118, 121)
    return cu, su, cd, sd


def _exact_tokens(T: int, H: int, seed: int = 9) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return (torch.randint(-2, 3, (T, H), generator=g).float() / 16).bfloat16()


def _load_mx_moe(
    monkeypatch,
    H: int,
    I: int,
    E: int,
    cu: torch.Tensor,
    su: torch.Tensor,
    cd: torch.Tensor,
    sd: torch.Tensor,
    norm: torch.Tensor,
    tp: int = 1,
    rank: int = 0,
    eps: float = 1e-6,
    device: str = "cpu",
    track: dict | None = None,
) -> ergo_moe.ErgoMoE:
    monkeypatch.setattr(ergo_moe, "get_tp_group", lambda: _FakeGroup(world_size=tp, rank=rank))
    monkeypatch.setattr(ergo_moe, "_EXPERTS_MXFP4", True)
    cfg = ErgoConfig(
        hidden_size=H,
        moe_intermediate_size=I,
        shared_intermediate_size=max(tp * 64, 64),
        num_experts=E,
        num_experts_per_tok=min(2, E),
        rms_norm_eps=eps,
    )
    with torch.device(device):
        mod = ergo_moe.ErgoMoE(cfg)
    raw = {
        "layer.feed_forward.up_proj": _TrackingSlice(_to_blocks(cu)),
        "layer.feed_forward.up_proj_scale": _TrackingSlice(su),
        "layer.feed_forward.down_proj": _TrackingSlice(_to_blocks(cd)),
        "layer.feed_forward.down_proj_scale": _TrackingSlice(sd),
        "layer.feed_forward.expert_output_norm.scale": _TrackingSlice(norm),
    }
    if track is not None:
        track.update(raw)
    mapping = mod.mappings("p", "layer")
    state = {}
    for pname in ("up_codes", "up_sc", "dn_codes", "dn_sc", "expert_norm"):
        keys = mapping[f"p.mlp.{pname}"]
        if isinstance(keys, str):
            keys = [keys]
        loader = _get_loader(getattr(mod, pname))
        state[pname] = loader.load([raw[k] for k in keys], rank)
    mod.load_state_dict(state, strict=False, assign=True)
    return mod


def _reference_moe_f64(
    x: torch.Tensor,
    comb: torch.Tensor,
    cu: torch.Tensor,
    su: torch.Tensor,
    cd: torch.Tensor,
    sd: torch.Tensor,
    norm: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Exact float64 MXFP4 reference with bf16 post-activation ``h`` (matches kernels)."""
    T, H = x.shape
    E = cu.shape[0]
    xd = x.double()
    out = torch.zeros(T, H, dtype=torch.float64)
    for e in range(E):
        if not (comb[:, e] != 0).any():
            continue
        wu = mxfp4_dequant_reference(_to_blocks(cu[e]), su[e]).t().double()
        wd = mxfp4_dequant_reference(_to_blocks(cd[e]), sd[e]).t().double()
        h = torch.relu((xd @ wu).float()).square().bfloat16().double()
        y = h @ wd
        y = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + eps)
        out = out + y * norm[e].double() * comb[:, e : e + 1].double()
    return out


def _build_blockwise_mapping_cpu(comb: torch.Tensor, block_size: int, top_k: int):
    """Pure-torch blockwise mapping matching ``vllm_neuron.functional.build_blockwise_mapping``."""
    T, E = comb.shape
    aff = comb.reshape(-1, 1).float()
    per_exp = [torch.nonzero(comb[:, e] != 0, as_tuple=False).flatten().tolist() for e in range(E)]
    total_local = T * min(top_k, E)
    num_blocks = min(math.ceil((total_local - (E - 1)) / block_size) + E - 1, total_local)
    tok = torch.full((num_blocks, block_size), -1, dtype=torch.int32)
    blk = torch.zeros(num_blocks, dtype=torch.int32)
    cond = torch.zeros(num_blocks, dtype=torch.int32)
    bi = 0
    for e, tids in enumerate(per_exp):
        for off in range(0, len(tids), block_size):
            chunk = tids[off : off + block_size]
            tok[bi, : len(chunk)] = torch.tensor(chunk, dtype=torch.int32)
            blk[bi] = e
            cond[bi] = 1
            bi += 1
    return aff, tok.reshape(-1), blk, cond


# --------------------------------------------------------------------------- CPU tests


def test_env_flag_defaults_and_enables(tmp_path):
    src_pkg = os.path.dirname(os.path.dirname(os.path.abspath(ergo_moe.__file__)))
    code = (
        "import os, sys, types; "
        "from ergo_neuron import moe; "
        "print(int(moe._EXPERTS_MXFP4))"
    )
    stub_dir = str(tmp_path / "ergo_mx4_env_check_stubs")
    os.makedirs(stub_dir, exist_ok=True)
    # Use tiny stub packages only if real vllm is absent (avoid matching the in-process stub).
    vllm_mod = sys.modules.get("vllm")
    has_vllm = vllm_mod is not None and getattr(vllm_mod, "__file__", None) is not None
    try:
        env = dict(os.environ)
        env["PYTHONPATH"] = src_pkg if has_vllm else f"{src_pkg}:{stub_dir}"
        if not has_vllm:
            for rel, body in (
                ("vllm/__init__.py", ""),
                ("vllm/distributed/__init__.py", ""),
                ("vllm/distributed/parallel_state.py", "get_tp_group = lambda: None\n"),
                ("vllm_neuron/__init__.py", ""),
                ("vllm_neuron/parallel/__init__.py", ""),
                ("vllm_neuron/parallel/neuron_parallel_state.py", "shard_select = lambda t, d, g: t\n"),
                ("vllm_neuron/utils/__init__.py", ""),
                (
                    "vllm_neuron/utils/weight_loader.py",
                    "class SafetensorsWeightLoader:\n"
                    "  def __init__(self, transform=None, spec=None): self.transform = transform\n"
                    "set_weight_loader = lambda p, l: None\n"
                    "sharding_weight_loader = lambda **k: SafetensorsWeightLoader()\n",
                ),
                ("vllm_neuron/model/__init__.py", ""),
                ("vllm_neuron/model/neuron_config.py", "class NeuronConfig: pass\n"),
                ("transformers/__init__.py", "class PretrainedConfig: pass\n"),
            ):
                p = os.path.join(stub_dir, rel)
                os.makedirs(os.path.dirname(p), exist_ok=True)
                with open(p, "w") as f:
                    f.write(body)
        env.pop("VLLM_NEURON_ERGO_EXPERTS_MXFP4", None)
        out0 = subprocess.check_output([sys.executable, "-c", code], env=env, text=True)
        assert out0.strip().splitlines()[-1] == "0"
        env["VLLM_NEURON_ERGO_EXPERTS_MXFP4"] = "1"
        out1 = subprocess.check_output([sys.executable, "-c", code], env=env, text=True)
        assert out1.strip().splitlines()[-1] == "1"
    finally:
        import shutil

        shutil.rmtree(stub_dir, ignore_errors=True)


def test_flag_off_vs_on_params_and_mappings(monkeypatch):
    H, I, E, tp = 256, 128, 4, 2
    El = E // tp
    cfg = ErgoConfig(hidden_size=H, moe_intermediate_size=I, shared_intermediate_size=128, num_experts=E)
    monkeypatch.setattr(ergo_moe, "get_tp_group", lambda: _FakeGroup(world_size=tp, rank=0))

    monkeypatch.setattr(ergo_moe, "_EXPERTS_MXFP4", False)
    m_fp8 = ergo_moe.ErgoMoE(cfg)
    assert not m_fp8.experts_mxfp4
    want_fp8 = ergo_moe.fp8_dtype(ergo_moe.expert_fp8_format())
    assert m_fp8.up_weight.dtype == want_fp8 and m_fp8.up_weight.shape == (El, H, I)
    assert m_fp8.up_scale.dtype == torch.float32 and m_fp8.up_scale.shape == (El, I)
    assert m_fp8.down_weight.dtype == want_fp8 and m_fp8.down_weight.shape == (El, I, H)
    assert m_fp8.down_scale.dtype == torch.float32 and m_fp8.down_scale.shape == (El, H)
    assert not hasattr(m_fp8, "up_codes")
    map_fp8 = m_fp8.mappings("p", "c")
    assert map_fp8["p.mlp.up_weight"] == ["c.feed_forward.up_proj", "c.feed_forward.up_proj_scale"]
    assert map_fp8["p.mlp.up_scale"] == "c.feed_forward.up_proj_scale"
    assert map_fp8["p.mlp.down_weight"] == ["c.feed_forward.down_proj", "c.feed_forward.down_proj_scale"]
    assert map_fp8["p.mlp.down_scale"] == "c.feed_forward.down_proj_scale"

    monkeypatch.setattr(ergo_moe, "_EXPERTS_MXFP4", True)
    with torch.device("meta"):
        m_mx = ergo_moe.ErgoMoE(cfg)
    assert m_mx.experts_mxfp4
    assert not hasattr(m_mx, "up_weight") and not hasattr(m_mx, "down_weight")
    assert m_mx.up_codes.dtype == torch.uint8 and m_mx.up_codes.shape == (El, 2, H, I // 4)
    assert m_mx.up_sc.dtype == torch.uint8 and m_mx.up_sc.shape == (El, 2, H // 32, I // 2)
    assert m_mx.dn_codes.dtype == torch.uint8 and m_mx.dn_codes.shape == (El, I, H // 2)
    assert m_mx.dn_sc.dtype == torch.uint8 and m_mx.dn_sc.shape == (El, I // 32, H)
    for p in (m_mx.up_codes, m_mx.up_sc, m_mx.dn_codes, m_mx.dn_sc):
        assert not p.requires_grad
    map_mx = m_mx.mappings("p", "c")
    assert map_mx["p.mlp.up_codes"] == "c.feed_forward.up_proj"
    assert map_mx["p.mlp.up_sc"] == ["c.feed_forward.up_proj", "c.feed_forward.up_proj_scale"]
    assert map_mx["p.mlp.dn_codes"] == "c.feed_forward.down_proj"
    assert map_mx["p.mlp.dn_sc"] == ["c.feed_forward.down_proj", "c.feed_forward.down_proj_scale"]


def test_full_ergo_hbm_savings_on_meta(monkeypatch):
    cfg = ErgoConfig()  # H=8192, I=4096, E=256
    monkeypatch.setattr(ergo_moe, "get_tp_group", lambda: _FakeGroup(world_size=64, rank=0))

    monkeypatch.setattr(ergo_moe, "_EXPERTS_MXFP4", False)
    with torch.device("meta"):
        m_fp8 = ergo_moe.ErgoMoE(cfg)
    monkeypatch.setattr(ergo_moe, "_EXPERTS_MXFP4", True)
    with torch.device("meta"):
        m_mx = ergo_moe.ErgoMoE(cfg)

    fp8_routed = sum(getattr(m_fp8, k).nbytes for k in ("up_weight", "up_scale", "down_weight", "down_scale"))
    mx_routed = sum(getattr(m_mx, k).nbytes for k in ("up_codes", "up_sc", "dn_codes", "dn_sc"))
    saved_gib = 63 * (fp8_routed - mx_routed) / (1024**3)
    assert 7.3 < saved_gib < 7.5, saved_gib


def test_loader_one_expert_at_a_time_far_blocks_and_safe_scales(monkeypatch):
    H, I, E, tp = 256, 128, 4, 2
    cu, su = _random_mxfp4(E * I, H, seed=1, outliers=True, extremes=True)
    cd, sd = _random_mxfp4(E * H, I, seed=2, outliers=True, extremes=True)
    cu, su = cu.view(E, I, H), su.view(E, I, H // 32)
    cd, sd = cd.view(E, H, I), sd.view(E, H, I // 32)
    norm = torch.ones(E, H)

    # Confirm e4m3 FP8 row conversion would drop far blocks in these inputs.
    assert mxfp4_to_fp8_rows(_to_blocks(cd), sd, fmt="e4m3")[2] > 0

    for rank in range(tp):
        track: dict = {}
        mod = _load_mx_moe(monkeypatch, H, I, E, cu, su, cd, sd, norm, tp=tp, rank=rank, device="meta", track=track)
        assert mod.load_stats.get("clamped", 0) == 0
        # Every expert weight/scale slice was read one expert at a time.
        for key in (
            "layer.feed_forward.up_proj",
            "layer.feed_forward.up_proj_scale",
            "layer.feed_forward.down_proj",
            "layer.feed_forward.down_proj_scale",
        ):
            assert all(n == 1 for n in track[key].lens), (key, track[key].lens)
        for p in (mod.up_codes, mod.up_sc, mod.dn_codes, mod.dn_sc):
            assert p.device.type == "cpu" and p.dtype == torch.uint8 and not p.requires_grad
        # Packed tensors round-trip bit-for-bit to mxfp4_dequant_reference (0 zeroed blocks).
        El = E // tp
        for le in range(El):
            ge = rank * El + le
            want_u = mxfp4_dequant_reference(_to_blocks(cu[ge]), su[ge]).t()
            want_d = mxfp4_dequant_reference(_to_blocks(cd[ge]), sd[ge]).t()
            assert torch.equal(mx4.dequant_packed_kn(mod.up_codes[le], mod.up_sc[le]), want_u)
            assert torch.equal(mx4.dequant_packed_kn(mod.dn_codes[le], mod.dn_sc[le]), want_d)

    # safe_scales rejects 255 (even on all-zero block) and out-of-range nonzero exponents via the loader.
    monkeypatch.setattr(ergo_moe, "get_tp_group", lambda: _FakeGroup(world_size=1, rank=0))
    monkeypatch.setattr(ergo_moe, "_EXPERTS_MXFP4", True)
    mod = ergo_moe.ErgoMoE(ErgoConfig(hidden_size=H, moe_intermediate_size=I, shared_intermediate_size=64, num_experts=1))
    sc_loader = _get_loader(mod.up_sc)
    cu1, su1 = _random_mxfp4(I, H, seed=5, outliers=False)
    cu1, su1 = cu1.unsqueeze(0), su1.unsqueeze(0)

    cu_zero = cu1.clone()
    su_nan = su1.clone()
    cu_zero[0, 0, :32] = 0
    su_nan[0, 0, 0] = 255
    with pytest.raises(AssertionError, match="NaN"):
        sc_loader.load([_to_blocks(cu_zero), su_nan], 0)

    cu_nz = cu1.clone()
    su_hi = su1.clone()
    cu_nz[0, 0, 0] = 1
    su_hi[0, 0, 0] = mx4.SCALE_MAX + 1
    with pytest.raises(AssertionError, match="outside"):
        sc_loader.load([_to_blocks(cu_nz), su_hi], 0)

    su_lo = su1.clone()
    su_lo[0, 0, 0] = mx4.SCALE_MIN - 1
    with pytest.raises(AssertionError, match="outside"):
        sc_loader.load([_to_blocks(cu_nz), su_lo], 0)


def test_shard_cache_path_separation(monkeypatch, tmp_path):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text("{}")
    cache = tmp_path / "shards"

    stub = types.SimpleNamespace(
        world_size=64,
        rank=3,
        model=types.SimpleNamespace(
            layers=[None] * 64,
            embed_tokens=types.SimpleNamespace(weight=torch.empty(1, dtype=torch.float32)),
        ),
    )
    fn = ergo_model.ErgoForCausalLM._shard_cache_path
    v = ergo_model._SHARD_LAYOUT
    fmt = ergo_moe.expert_fp8_format()

    monkeypatch.delenv("VLLM_NEURON_ERGO_SHARD_CACHE", raising=False)
    monkeypatch.setattr(ergo_moe, "_EXPERTS_MXFP4", False)
    assert fn(stub, str(ckpt)) is None
    monkeypatch.setattr(ergo_moe, "_EXPERTS_MXFP4", True)
    assert fn(stub, str(ckpt)) is None

    monkeypatch.setenv("VLLM_NEURON_ERGO_SHARD_CACHE", str(cache))
    monkeypatch.setattr(ergo_moe, "_EXPERTS_MXFP4", False)
    p_fp8 = fn(stub, str(ckpt))
    monkeypatch.setattr(ergo_moe, "_EXPERTS_MXFP4", True)
    p_mx4 = fn(stub, str(ckpt))

    fp = ergo_model._checkpoint_fingerprint(str(ckpt))
    assert p_fp8 == os.path.join(str(cache), f"tp64_L64_v{v}_{fmt}_{fp}", "rank03.safetensors")
    assert p_mx4 == os.path.join(str(cache), f"tp64_L64_v{v}_{fmt}_{fp}_mx4", "rank03.safetensors")
    assert os.path.dirname(p_fp8) != os.path.dirname(p_mx4)


def test_partial_shard_cache_forces_collective_load(monkeypatch, tmp_path):
    """A partial shard cache (e.g. rank01 exists after a crash, others missing) MUST NOT
    let rank01 skip the collective SafetensorsCheckpoint.load_sharded_pipelined(), which
    otherwise deadlocks the remaining ranks."""
    from safetensors.torch import save_file

    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text("{}")
    cache = tmp_path / "shards"
    monkeypatch.setenv("VLLM_NEURON_ERGO_SHARD_CACHE", str(cache))

    calls: list[str] = []

    class _FakeCkpt:
        def __init__(self, path, cache_dir):
            pass

        def load_sharded_pipelined(self, rank, world_size, model, mappings, device):
            calls.append(f"collective_r{rank}")
            return types.SimpleNamespace(state_dict={"w": torch.ones(2)})

    monkeypatch.setattr(ergo_model, "SafetensorsCheckpoint", _FakeCkpt)

    def _make_stub(rank: int):
        s = types.SimpleNamespace(
            world_size=4,
            rank=rank,
            model=types.SimpleNamespace(
                layers=[],
                embed_tokens=types.SimpleNamespace(weight=torch.empty(1, dtype=torch.bfloat16)),
                rotary_emb=types.SimpleNamespace(materialize=lambda: None),
            ),
            _mappings=lambda: {},
            _load_kv_cache_scales=lambda device: None,
            load_state_dict=lambda state, strict=False, assign=True: ([], []),
        )
        s._shard_cache_path = types.MethodType(ergo_model.ErgoForCausalLM._shard_cache_path, s)
        s.load_weights = types.MethodType(ergo_model.ErgoForCausalLM.load_weights, s)
        return s

    # Case 1: Only rank 1 exists (partial cache from previous crash) -> rank 1 MUST still enter collective load!
    s1 = _make_stub(1)
    p1 = s1._shard_cache_path(str(ckpt))
    os.makedirs(os.path.dirname(p1), exist_ok=True)
    save_file({"w": torch.zeros(2)}, p1)
    s1.load_weights(str(ckpt), torch.device("cpu"), None)
    assert calls == ["collective_r1"], f"Partial cache skipped collective load: {calls}"

    # Case 2: All 4 ranks exist -> shard cache hit, no collective load!
    calls.clear()
    for r in range(4):
        pr = _make_stub(r)._shard_cache_path(str(ckpt))
        save_file({"w": torch.zeros(2)}, pr)
    s1.load_weights(str(ckpt), torch.device("cpu"), None)
    assert calls == [], f"Complete cache should not invoke collective load: {calls}"


def test_reference_mx_matches_exact_and_dispatch(monkeypatch):
    H, I, E, T = 256, 128, 4, 10
    cu, su, cd, sd = _mx_experts(E, H, I, seed=7, outliers=True)
    # Plant a far block 25 binades below row max in expert 1.
    cu.zero_()
    cu[1, 5, 17] = 3
    su[1, 5, :] = 120
    su[1, 5, 0] = 100
    sd[1, :, 0] -= 25
    assert mxfp4_to_fp8_rows(_to_blocks(cu[1]), su[1], fmt="e4m3")[2] > 0
    assert mxfp4_to_fp8_rows(_to_blocks(cd[1]), sd[1], fmt="e4m3")[2] > 0

    g = torch.Generator().manual_seed(11)
    norm = (0.5 + torch.rand(E, H, generator=g)).float()
    x = torch.zeros(T, H, dtype=torch.bfloat16)
    x[:, 17] = 1.0
    comb = torch.zeros(T, E, dtype=torch.float32)
    comb[:6, 1] = 0.75
    comb[2:5, 3] = 0.25  # expert 3 has zero weights -> contributes 0

    mod = _load_mx_moe(monkeypatch, H, I, E, cu, su, cd, sd, norm, eps=1e-6)
    with torch.no_grad():
        got = mod._routed_reference_mx(x, comb)
    ref = _reference_moe_f64(x, comb, cu, su, cd, sd, norm, eps=1e-6)
    assert got.dtype == torch.float32
    assert float(ref[:6].abs().max()) > 0
    rel = float((got.double() - ref).abs().max() / ref.abs().max())
    print(f"reference_mx_far_block: max_rel={rel:.3e}")
    assert rel < 1e-6, rel
    assert torch.equal(got[6:], torch.zeros(T - 6, H))

    # Dispatch routing check for MXFP4=True across T ranges and _REFERENCE.
    calls: list[str] = []
    monkeypatch.setattr(mod, "_routed_tkg_mx", lambda x_, c_: calls.append("tkg_mx") or torch.zeros_like(x_, dtype=torch.float32))
    monkeypatch.setattr(mod, "_routed_blocksparse_mx", lambda x_, c_: calls.append("cte_mx") or torch.zeros_like(x_, dtype=torch.float32))
    monkeypatch.setattr(mod, "_routed_reference_mx", lambda x_, c_: calls.append("ref_mx") or torch.zeros_like(x_, dtype=torch.float32))
    monkeypatch.setattr(mod, "router_weight", nn.Parameter(torch.zeros(H, E, dtype=torch.bfloat16)))
    monkeypatch.setattr(mod, "shared_up", nn.Parameter(torch.zeros(H, 64, dtype=torch.bfloat16)))
    monkeypatch.setattr(mod, "shared_down", nn.Parameter(torch.zeros(64, H, dtype=torch.bfloat16)))

    mod.materialize_cte_scales()  # must be a safe no-op when experts_mxfp4=True
    monkeypatch.setattr(ergo_moe, "_REFERENCE", False)
    mod(torch.zeros(8, H, dtype=torch.bfloat16))
    mod(torch.zeros(64, H, dtype=torch.bfloat16))
    mod(torch.zeros(129, H, dtype=torch.bfloat16))
    monkeypatch.setattr(ergo_moe, "_REFERENCE", True)
    mod(torch.zeros(8, H, dtype=torch.bfloat16))
    mod(torch.zeros(129, H, dtype=torch.bfloat16))
    assert calls == ["tkg_mx", "tkg_mx", "tkg_mx", "cte_mx", "ref_mx", "ref_mx"]

    # Flag off still dispatches exclusively to the unchanged FP8 paths.
    monkeypatch.setattr(ergo_moe, "_EXPERTS_MXFP4", False)
    cfg = ErgoConfig(hidden_size=H, moe_intermediate_size=I, shared_intermediate_size=64, num_experts=E, num_experts_per_tok=2)
    mod_fp8 = ergo_moe.ErgoMoE(cfg)
    calls_fp8: list[str] = []
    monkeypatch.setattr(mod_fp8, "_routed_tkg", lambda x_, c_: calls_fp8.append("tkg") or torch.zeros_like(x_, dtype=torch.float32))
    monkeypatch.setattr(mod_fp8, "_routed_blocksparse", lambda x_, c_: calls_fp8.append("cte") or torch.zeros_like(x_, dtype=torch.float32))
    monkeypatch.setattr(mod_fp8, "_routed_reference", lambda x_, c_: calls_fp8.append("ref") or torch.zeros_like(x_, dtype=torch.float32))
    monkeypatch.setattr(mod_fp8, "router_weight", nn.Parameter(torch.zeros(H, E, dtype=torch.bfloat16)))
    monkeypatch.setattr(mod_fp8, "shared_up", nn.Parameter(torch.zeros(H, 64, dtype=torch.bfloat16)))
    monkeypatch.setattr(mod_fp8, "shared_down", nn.Parameter(torch.zeros(64, H, dtype=torch.bfloat16)))
    monkeypatch.setattr(ergo_moe, "_REFERENCE", False)
    mod_fp8(torch.zeros(8, H, dtype=torch.bfloat16))
    mod_fp8(torch.zeros(64, H, dtype=torch.bfloat16))
    mod_fp8(torch.zeros(129, H, dtype=torch.bfloat16))
    monkeypatch.setattr(ergo_moe, "_REFERENCE", True)
    mod_fp8(torch.zeros(8, H, dtype=torch.bfloat16))
    expected_fp8 = ["tkg", "tkg", "cte", "ref"] if ergo_moe._TKG_MAX_T >= 64 else ["tkg", "tkg", "tkg", "cte", "ref"]
    assert calls_fp8 == expected_fp8


def test_loader_with_real_safetensors_slices_and_shard_roundtrip(monkeypatch, tmp_path):
    st = pytest.importorskip("safetensors")
    st_torch = pytest.importorskip("safetensors.torch")
    H, I, E, tp, rank = 256, 128, 4, 2, 1
    cu, su, cd, sd = _mx_experts(E, H, I, seed=19, outliers=True)
    ckpt_file = tmp_path / "model.safetensors"
    st_torch.save_file(
        {
            "layer.feed_forward.up_proj": _to_blocks(cu),
            "layer.feed_forward.up_proj_scale": su,
            "layer.feed_forward.down_proj": _to_blocks(cd),
            "layer.feed_forward.down_proj_scale": sd,
        },
        str(ckpt_file),
    )
    monkeypatch.setattr(ergo_moe, "get_tp_group", lambda: _FakeGroup(world_size=tp, rank=rank))
    monkeypatch.setattr(ergo_moe, "_EXPERTS_MXFP4", True)
    cfg = ErgoConfig(hidden_size=H, moe_intermediate_size=I, shared_intermediate_size=128, num_experts=E)
    with torch.device("meta"):
        mod = ergo_moe.ErgoMoE(cfg)
    mapping = mod.mappings("p", "layer")
    state = {}
    with st.safe_open(str(ckpt_file), framework="pt", device="cpu") as f:
        for pname in ("up_codes", "up_sc", "dn_codes", "dn_sc"):
            keys = mapping[f"p.mlp.{pname}"]
            if isinstance(keys, str):
                keys = [keys]
            state[pname] = _get_loader(getattr(mod, pname)).load([f.get_slice(k) for k in keys], rank)
    shard_file = tmp_path / "rank01.safetensors"
    st_torch.save_file({k: v.contiguous() for k, v in state.items()}, str(shard_file))
    reloaded = st_torch.load_file(str(shard_file), device="cpu")
    mod.load_state_dict(reloaded, strict=False, assign=True)
    El = E // tp
    for le in range(El):
        ge = rank * El + le
        assert torch.equal(
            mx4.dequant_packed_kn(mod.up_codes[le], mod.up_sc[le]),
            mxfp4_dequant_reference(_to_blocks(cu[ge]), su[ge]).t(),
        )
        assert torch.equal(
            mx4.dequant_packed_kn(mod.dn_codes[le], mod.dn_sc[le]),
            mxfp4_dequant_reference(_to_blocks(cd[ge]), sd[ge]).t(),
        )


# --------------------------------------------------------------------------- NKI simulator tests

nki = pytest.importorskip("nki")
ml_dtypes = pytest.importorskip("ml_dtypes")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")

from ergo_neuron.kernels.moe_cte_mx import (  # noqa: E402
    SBUF_BUDGET as CTE_SBUF_BUDGET,
    ergo_moe_cte_mx_kernel,
    sbuf_bytes as cte_sbuf_bytes,
)
from ergo_neuron.kernels.moe_tkg_mx import pack_experts  # noqa: E402


def _to_np(t):
    if not isinstance(t, torch.Tensor):
        return t
    if t.dtype == torch.bfloat16:
        return t.detach().cpu().float().numpy().astype(ml_dtypes.bfloat16)
    return t.detach().cpu().numpy()


def _from_np(a) -> torch.Tensor:
    arr = np.asarray(a)
    if arr.dtype == ml_dtypes.bfloat16:
        return torch.from_numpy(arr.astype(np.float32)).bfloat16()
    return torch.from_numpy(arr.copy())


def _patch_wrap_nki_sim(monkeypatch, *, corrupt_out=None):
    """Route ``libtorch_neuronx_lite.nki.nki_hop.wrap_nki(fn)[2]`` to ``nki.simulate(fn)``."""

    def _wrap_nki(fn):
        class _Grid:
            def __getitem__(self, grid):
                assert grid == 2

                def _call(*args, **kwargs):
                    out = nki.simulate(fn)(
                        *(_to_np(a) for a in args),
                        **{k: _to_np(v) for k, v in kwargs.items()},
                    )
                    res = _from_np(out)
                    if corrupt_out is not None:
                        res = corrupt_out(res, kwargs)
                    return res

                return _call

        return _Grid()

    root = types.ModuleType("libtorch_neuronx_lite")
    nki_mod = types.ModuleType("libtorch_neuronx_lite.nki")
    hop_mod = types.ModuleType("libtorch_neuronx_lite.nki.nki_hop")
    hop_mod.wrap_nki = _wrap_nki
    root.nki = nki_mod
    nki_mod.nki_hop = hop_mod
    monkeypatch.setitem(sys.modules, "libtorch_neuronx_lite", root)
    monkeypatch.setitem(sys.modules, "libtorch_neuronx_lite.nki", nki_mod)
    monkeypatch.setitem(sys.modules, "libtorch_neuronx_lite.nki.nki_hop", hop_mod)


def _run_cte_sim(x, aff, packed, norm, tok, blk, cond, B, eps=1e-6) -> np.ndarray:
    uc, us, dc, ds = (a.numpy() for a in packed)
    return np.asarray(
        nki.simulate(ergo_moe_cte_mx_kernel)(
            _to_np(x),
            _to_np(aff),
            uc,
            us,
            dc,
            ds,
            norm.float().numpy(),
            tok.to(torch.int32).numpy(),
            blk.to(torch.int32).numpy(),
            cond.to(torch.int32).numpy(),
            block_size=B,
            eps=eps,
        )
    )


def test_loader_matches_pack_experts_bit_for_bit(monkeypatch):
    H, I, E = 2048, 2048, 4
    cu, su, cd, sd = _mx_experts(E, H, I, seed=13, outliers=True)
    norm = torch.ones(E, H)
    mod = _load_mx_moe(monkeypatch, H, I, E, cu, su, cd, sd, norm)
    uc, us, dc, ds = pack_experts(cu, su, cd, sd)
    assert torch.equal(mod.up_codes, uc)
    assert torch.equal(mod.up_sc, us)
    assert torch.equal(mod.dn_codes, dc)
    assert torch.equal(mod.dn_sc, ds)


@pytest.mark.parametrize("T", [1, 8])
def test_tkg_mx_dispatch_via_ergo_moe(monkeypatch, T):
    H, I, E = 2048, 2048, 4
    cu, su, cd, sd = _mx_experts(E, H, I, seed=21 + T, outliers=True)
    g = torch.Generator().manual_seed(30 + T)
    norm = (0.5 + torch.rand(E, H, generator=g)).float()
    x = _exact_tokens(T, H, seed=40 + T)
    comb = torch.zeros(T, E, dtype=torch.float32)
    comb[:, 1] = 0.625  # busy
    if T > 1:
        comb[1::2, 3] = 0.375  # busy on subset; experts 0 and 2 are idle

    # Inject NaN into idle experts' raw kernel slots to confirm torch.where drops them cleanly.
    def _poison_idle(res, kw):
        active = (comb != 0).any(dim=0)
        res[:, ~active] = float("nan")
        return res

    _patch_wrap_nki_sim(monkeypatch, corrupt_out=_poison_idle)
    mod = _load_mx_moe(monkeypatch, H, I, E, cu, su, cd, sd, norm, eps=1e-6)
    with torch.no_grad():
        got = mod._routed_tkg_mx(x, comb)
    ref = _reference_moe_f64(x, comb, cu, su, cd, sd, norm, eps=1e-6)
    assert got.dtype == torch.float32 and got.shape == (T, H)
    assert torch.isfinite(got).all()
    rel = float((got.double() - ref).abs().max() / ref.abs().max())
    print(f"tkg_mx_dispatch T={T}: max_rel={rel:.3e}")
    assert rel < 1e-5, rel

    # All-idle case: returns finite zeros even when raw output is NaN.
    comb_zero = torch.zeros(T, E, dtype=torch.float32)
    _patch_wrap_nki_sim(monkeypatch, corrupt_out=lambda r, kw: torch.full_like(r, float("nan")))
    assert torch.equal(mod._routed_tkg_mx(x, comb_zero), torch.zeros(T, H))


def test_tkg_mx_dispatch_keeps_far_blocks(monkeypatch):
    T, H, I, E = 4, 2048, 2048, 2
    cu, su, cd, sd = _mx_experts(E, H, I, seed=55, outliers=False)
    cu.zero_()
    x = torch.zeros(T, H)
    for t in range(T):
        k = 32 * (t + 1) + 5
        x[t, k] = 1.0
        for i in (7, I // 2 + 19):
            cu[1, i, k] = 3  # +1.5
            su[1, i, :] = 120
            su[1, i, k // 32] = 100  # 20 binades below row max
            sd[1, :, i // 32] -= 25
    assert mxfp4_to_fp8_rows(_to_blocks(cu[1]), su[1], fmt="e4m3")[2] > 0
    assert mxfp4_to_fp8_rows(_to_blocks(cd[1]), sd[1], fmt="e4m3")[2] > 0
    norm = torch.linspace(0.5, 1.5, H).unsqueeze(0).expand(E, H).clone()
    comb = torch.zeros(T, E)
    comb[:, 1] = 0.5
    _patch_wrap_nki_sim(monkeypatch)
    mod = _load_mx_moe(monkeypatch, H, I, E, cu, su, cd, sd, norm, eps=1e-12)
    with torch.no_grad():
        got = mod._routed_tkg_mx(x.bfloat16(), comb)
    ref = _reference_moe_f64(x.bfloat16(), comb, cu, su, cd, sd, norm, eps=1e-12)
    assert float(ref.abs().max()) > 0
    rel = float((got.double() - ref).abs().max() / ref.abs().max())
    print(f"tkg_mx_far_blocks: max_rel={rel:.3e}")
    assert rel < 1e-5, rel


def test_cte_mx_sbuf_budget():
    full = cte_sbuf_bytes(2048, 8192, 4096, 256, 4)
    print(f"cte_mx full Ergo SBUF/partition: {full} B ({full / 1024:.1f} KiB) / {CTE_SBUF_BUDGET // 1024} KiB")
    assert full <= CTE_SBUF_BUDGET
    assert cte_sbuf_bytes(2048, 8192, 4096, 512, 4) > CTE_SBUF_BUDGET


@pytest.mark.parametrize(
    "T,H,I,B,E,aff_dtype",
    [
        (129, 2048, 2048, 256, 4, torch.float32),   # non-multiple-of-128 T, RU=2, RD=4
        (512, 2048, 2048, 256, 4, torch.bfloat16),  # >1 block for a single expert, bf16 aff
        (260, 4096, 2048, 256, 3, torch.float32),   # RU=1, RD=4
        (129, 8192, 4096, 256, 3, torch.float32),   # full Ergo H=8192, I=4096 (NSU=2, RU=1, RD=2)
    ],
)
def test_cte_mx_matches_reference(T, H, I, B, E, aff_dtype):
    cu, su, cd, sd = _mx_experts(E, H, I, seed=60 + T, outliers=True)
    packed = pack_experts(cu, su, cd, sd)
    g = torch.Generator().manual_seed(70 + T)
    norm = (0.5 + torch.rand(E, H, generator=g)).float()
    x = _exact_tokens(T, H, seed=80 + T)

    comb = torch.zeros(T, E, dtype=torch.float32)
    # Leave expert 2 completely unused (0 blocks).
    # Expert 0 gets > B tokens when T > B (spans two blocks, partial second block).
    comb[0 : T - 10, 0] = 0.5
    # Expert 1 overlaps with expert 0 (tests FP32 cross-block accumulation + core_barrier).
    comb[5 : T - 5 : 2, 1] = 0.25
    # Tokens T-5..T-1 route nowhere (must remain exact 0.0).
    aff, tok, blk, cond = _build_blockwise_mapping_cpu(comb, B, top_k=2)
    assert (tok == -1).any()
    assert (cond == 0).any()

    got = _run_cte_sim(x, aff.to(aff_dtype), packed, norm, tok, blk, cond, B, eps=1e-6)
    ref = _reference_moe_f64(x, comb, cu, su, cd, sd, norm, eps=1e-6).numpy()
    assert got.dtype == np.float32 and got.shape == (T, H)
    rel = float(np.abs(got - ref).max() / np.abs(ref).max())
    print(f"cte_mx T={T} H={H} I={I} B={B} E={E} {aff_dtype}: max_rel={rel:.3e}")
    assert rel < 1e-5, rel
    assert np.array_equal(got[T - 5 :], np.zeros((5, H), dtype=np.float32))


def test_cte_mx_zero_real_blocks():
    T, H, I, B, E = 129, 2048, 2048, 256, 2
    cu, su, cd, sd = _mx_experts(E, H, I, seed=91)
    packed = pack_experts(cu, su, cd, sd)
    norm = torch.ones(E, H)
    x = _exact_tokens(T, H, seed=92)
    comb = torch.zeros(T, E)
    aff, tok, blk, cond = _build_blockwise_mapping_cpu(comb, B, top_k=2)
    assert int(cond.sum()) == 0
    got = _run_cte_sim(x, aff, packed, norm, tok, blk, cond, B)
    assert got.dtype == np.float32 and got.shape == (T, H)
    assert np.array_equal(got, np.zeros((T, H), dtype=np.float32))


def test_cte_mx_far_block_nonzero():
    T, H, I, B, E = 129, 2048, 2048, 256, 2
    cu, su, cd, sd = _mx_experts(E, H, I, seed=101, outliers=False)
    cu.zero_()
    x = torch.zeros(T, H)
    active_tokens = [0, 7, 128]
    for idx, t in enumerate(active_tokens):
        k = 64 * (idx + 1) + 3
        x[t, k] = 1.0
        for i in (11, I // 2 + 23):
            cu[1, i, k] = 5  # +3.0
            su[1, i, :] = 120
            su[1, i, k // 32] = 100  # 20 binades below row max
            sd[1, :, i // 32] -= 20  # 20 binades below row max
    assert mxfp4_to_fp8_rows(_to_blocks(cu[1]), su[1], fmt="e4m3")[2] > 0
    assert mxfp4_to_fp8_rows(_to_blocks(cd[1]), sd[1], fmt="e4m3")[2] > 0

    norm = torch.linspace(0.75, 1.25, H).unsqueeze(0).expand(E, H).clone()
    comb = torch.zeros(T, E)
    for t in active_tokens:
        comb[t, 1] = 0.5
    aff, tok, blk, cond = _build_blockwise_mapping_cpu(comb, B, top_k=2)
    got = _run_cte_sim(x.bfloat16(), aff, pack_experts(cu, su, cd, sd), norm, tok, blk, cond, B, eps=1e-12)
    ref = _reference_moe_f64(x.bfloat16(), comb, cu, su, cd, sd, norm, eps=1e-12).numpy()
    assert float(np.abs(ref[active_tokens]).max()) > 0
    rel = float(np.abs(got - ref).max() / np.abs(ref).max())
    print(f"cte_mx_far_block: max_rel={rel:.3e}")
    assert rel < 1e-5, rel
    assert np.array_equal(got[1], np.zeros(H, dtype=np.float32))


def test_cte_mx_fp32_accumulation_small_second_expert():
    T, H, I, B, E = 129, 2048, 2048, 256, 2
    cu, su, cd, sd = _mx_experts(E, H, I, seed=111, outliers=False)
    packed = pack_experts(cu, su, cd, sd)
    norm = torch.ones(E, H)
    x = _exact_tokens(T, H, seed=112)
    small = 2.0**-12
    comb0 = torch.zeros(T, E)
    comb1 = torch.zeros(T, E)
    for t in (0, 128):
        comb0[t, 0] = 1.0
        comb1[t, 1] = small
    comb_both = comb0 + comb1

    aff0, tok0, blk0, cond0 = _build_blockwise_mapping_cpu(comb0, B, 2)
    aff1, tok1, blk1, cond1 = _build_blockwise_mapping_cpu(comb1, B, 2)
    affb, tokb, blkb, condb = _build_blockwise_mapping_cpu(comb_both, B, 2)
    y0 = _run_cte_sim(x, aff0, packed, norm, tok0, blk0, cond0, B)
    y1 = _run_cte_sim(x, aff1, packed, norm, tok1, blk1, cond1, B)
    yb = _run_cte_sim(x, affb, packed, norm, tokb, blkb, condb, B)

    # Confirm BF16 accumulation wipes out the 2^-12 expert on the active rows (where |y0| >= 0.5).
    y0_act = torch.from_numpy(y0[[0, 128]])
    y1_act = torch.from_numpy(y1[[0, 128]])
    big = y0_act.abs() >= 0.5
    assert bool(big.any())
    bf_changed = ((y0_act[big].bfloat16() + y1_act[big].bfloat16()) != y0_act[big].bfloat16()).float().mean()
    assert float(bf_changed) == 0.0

    # FP32 accumulation in shared_hbm preserves the 2^-12 contribution accurately.
    delta = yb[[0, 128]] - y0[[0, 128]]
    rel = float(np.abs(delta - y1[[0, 128]]).max() / np.abs(y1[[0, 128]]).max())
    print(f"cte_mx_fp32_accum_2e-12: delta_rel={rel:.3e}")
    assert rel < 1e-3, rel


def test_cte_mx_dispatch_via_ergo_moe(monkeypatch):
    T, H, I, E = 129, 2048, 2048, 4
    cu, su, cd, sd = _mx_experts(E, H, I, seed=121, outliers=True)
    norm = torch.ones(E, H) * 1.125
    x = _exact_tokens(T, H, seed=122)
    comb = torch.zeros(T, E)
    comb[::3, 0] = 0.5
    comb[1::4, 3] = 0.5

    _patch_wrap_nki_sim(monkeypatch)
    import vllm_neuron.functional as NF

    monkeypatch.setattr(
        NF,
        "build_blockwise_mapping",
        lambda expert_affinities, num_local_experts, num_experts_per_token, block_size, **kw: (
            _build_blockwise_mapping_cpu(expert_affinities, block_size, num_experts_per_token)
        ),
        raising=False,
    )
    mod = _load_mx_moe(monkeypatch, H, I, E, cu, su, cd, sd, norm, eps=1e-6)
    with torch.no_grad():
        got = mod._routed_blocksparse_mx(x, comb)
    ref = _reference_moe_f64(x, comb, cu, su, cd, sd, norm, eps=1e-6)
    rel = float((got.double() - ref).abs().max() / ref.abs().max())
    print(f"cte_mx_dispatch T={T}: max_rel={rel:.3e}")
    assert rel < 1e-5, rel
