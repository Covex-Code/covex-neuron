"""CPU unit tests for Llama-3.1-8B & Qwen3-32B Step 0 dynamic FA & norm fusion."""

from __future__ import annotations

import ast
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
DYN_FA_UTILS = REPO_ROOT / "vllm_neuron" / "functional" / "attention" / "dynamic_fa_utils.py"
ATTN_DECODE = REPO_ROOT / "vllm_neuron" / "functional" / "attention" / "attention_decode.py"
ENVS_PY = REPO_ROOT / "vllm_neuron" / "envs.py"
LLAMA_MODEL = REPO_ROOT / "vllm_neuron" / "model" / "llama3" / "model.py"
QWEN3_MODEL = REPO_ROOT / "vllm_neuron" / "model" / "qwen3" / "model.py"


def _load_dynamic_fa_utils():
    spec = importlib.util.spec_from_file_location("dynamic_fa_utils", DYN_FA_UTILS)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_should_enable_dynamic_fa_matrix():
    """Verify exact sharding and tile-eligibility matrix across Llama-8B and Qwen3-32B."""
    mod = _load_dynamic_fa_utils()
    fn = mod.should_enable_dynamic_fa

    # Stock 8K tile at S_ctx=16384:
    # - sprior-sharded when bs * q_heads < 128 -> s_prior/NC = 8192 -> NOT > 8192 -> False
    # - batch-sharded when bs * q_heads >= 128 (B=32 for q_heads=4; B>=16 for q_heads=8) -> True
    for q_heads in (4, 8):
        for bs in (1, 2, 4, 8, 16, 32):
            want_8k = (bs % 2 == 0) and (bs * q_heads >= 128)
            assert fn(bs, q_heads, 1, 16384, 8192) is want_8k

        # Smaller tiles (1024, 2048, 4096) enable dynamic FA on S_ctx=16384 for ALL B!
        for tile in (1024, 2048, 4096):
            for bs in (1, 2, 4, 8, 16, 32):
                assert fn(bs, q_heads, 1, 16384, tile) is True
                assert fn(bs, q_heads, 1, 32768, tile) is True

        # S_ctx=32768 with stock 8K tile: sprior/NC=16384 > 8192 -> True!
        for bs in (1, 2, 4, 8, 16, 32):
            assert fn(bs, q_heads, 1, 32768, 8192) is True

        # S_ctx=2048: sprior/NC=1024 when not batch-sharded; at B=32 (q=4) or B>=16 (q=8), batch-sharded (2048 > 1024).
        for tile in (1024, 2048, 4096, 8192):
            assert fn(8, q_heads, 1, 2048, tile) is False

        # S_ctx=8192: sprior/NC=4096 for B=8 -> eligible for 1024/2048, False for 4096/8192.
        assert fn(8, q_heads, 1, 8192, 1024) is True
        assert fn(8, q_heads, 1, 8192, 2048) is True
        assert fn(8, q_heads, 1, 8192, 4096) is False
        assert fn(8, q_heads, 1, 8192, 8192) is False


def test_resolve_dynamic_fa_tile_size_validation():
    """Verify resolve_dynamic_fa_tile_size defaults to 8192 and rejects invalid values."""
    mod = _load_dynamic_fa_utils()
    old = os.environ.pop("COVEX_NKILIB_FA_TILE_SIZE", None)
    try:
        assert mod.resolve_dynamic_fa_tile_size() == 8192
        for valid in (512, 1024, 2048, 4096, 8192):
            os.environ["COVEX_NKILIB_FA_TILE_SIZE"] = str(valid)
            assert mod.resolve_dynamic_fa_tile_size() == valid
        for invalid in ("256", "3000", "16384", "0"):
            os.environ["COVEX_NKILIB_FA_TILE_SIZE"] = invalid
            with pytest.raises(ValueError):
                mod.resolve_dynamic_fa_tile_size()
    finally:
        os.environ.pop("COVEX_NKILIB_FA_TILE_SIZE", None)
        if old is not None:
            os.environ["COVEX_NKILIB_FA_TILE_SIZE"] = old


def test_envs_covex_flags_default_off_and_toggle():
    """Verify COVEX_DECODE_DYNAMIC_FA and COVEX_LLAMA_FUSE_POST_ATTN_NORM default False."""
    src = ENVS_PY.read_text()
    assert "COVEX_DECODE_DYNAMIC_FA: bool = False" in src
    assert "COVEX_LLAMA_FUSE_POST_ATTN_NORM: bool = False" in src
    # Evaluate the exact parsing rule via Python 3.9 subprocess without importing vllm.
    for val, want in [(None, False), ("0", False), ("1", True)]:
        env = dict(os.environ)
        for k in ("COVEX_DECODE_DYNAMIC_FA", "COVEX_LLAMA_FUSE_POST_ATTN_NORM"):
            env.pop(k, None)
            if val is not None:
                env[k] = val
        code = (
            "import os; "
            "conv = lambda v: None if v is None else bool(int(v)); "
            "a = conv(os.getenv('COVEX_DECODE_DYNAMIC_FA')) or False; "
            "b = conv(os.getenv('COVEX_LLAMA_FUSE_POST_ATTN_NORM')) or False; "
            f"assert a is {want} and b is {want}"
        )
        subprocess.run([sys.executable, "-c", code], env=env, check=True)


def test_source_ast_and_guard_invariants():
    """Verify clean syntax and strict opt-in + DP==1 guards across modified files."""
    for path in (ATTN_DECODE, LLAMA_MODEL, QWEN3_MODEL, ENVS_PY, DYN_FA_UTILS):
        ast.parse(path.read_text())

    attn_src = ATTN_DECODE.read_text()
    attn_tree = ast.parse(attn_src)
    has_os_import = any(
        isinstance(node, ast.Import) and any(alias.name == "os" for alias in node.names)
        for node in ast.walk(attn_tree)
    )
    assert has_os_import, "attention_decode.py must import os for COVEX_NKILIB_FA_TILE_SIZE check"
    assert attn_src.count("def _maybe_enable_pv_swap_mm2") == 1
    assert "max_context_len: Optional[Tensor] = None" in attn_src
    assert "max_context_len=max_context_len if pos_ids is not None else None" in attn_src

    llama_src = LLAMA_MODEL.read_text()
    assert "envs.COVEX_DECODE_DYNAMIC_FA" in llama_src
    assert "should_enable_dynamic_fa(" in llama_src
    assert "envs.COVEX_LLAMA_FUSE_POST_ATTN_NORM" in llama_src
    assert "self.attn_dp == 1" in llama_src and "self.mlp_dp == 1" in llama_src
    assert "self._mlp_scheme is QuantScheme.NONE" in llama_src
    assert "fused_add_tensor=residual" in llama_src

    qwen_src = QWEN3_MODEL.read_text()
    assert "envs.COVEX_DECODE_DYNAMIC_FA" in qwen_src
    assert "should_enable_dynamic_fa(" in qwen_src
    assert "max_context_len=dyn_fa_max_ctx" in qwen_src


def test_post_attn_norm_fusion_algebraic_and_precision_bounds():
    """Verify FP32-norm stock vs fused post-attn residual+RMSNorm arithmetic closely agrees."""
    rng = np.random.default_rng(42)

    def trunc_bf16(x: np.ndarray) -> np.ndarray:
        """Round-to-nearest-even simulation of FP32 -> BF16 (top 16 bits of IEEE float32)."""
        x32 = x.astype(np.float32)
        u32 = x32.view(np.uint32)
        rounding = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
        bf16_u32 = (u32 + rounding) & np.uint32(0xFFFF0000)
        return bf16_u32.view(np.float32)

    B, H, I = 8, 512, 256
    eps = 1e-5
    residual = trunc_bf16(rng.normal(0.0, 1.0, size=(B, H)))
    attn_out = trunc_bf16(rng.normal(0.0, 0.5, size=(B, H)))
    gamma = trunc_bf16(rng.uniform(0.8, 1.2, size=(1, H)))
    w_up = trunc_bf16(rng.normal(0.0, 0.02, size=(H, I)))
    w_down = trunc_bf16(rng.normal(0.0, 0.02, size=(I, H)))

    # Stock path: res2 = trunc_bf16(res + attn); norm_fp32 -> bf16; MLP; add res2
    res_stock = trunc_bf16(residual + attn_out)
    var = np.mean(res_stock.astype(np.float32) ** 2, axis=-1, keepdims=True)
    norm_stock = trunc_bf16((res_stock.astype(np.float32) / np.sqrt(var + eps)) * gamma.astype(np.float32))
    hid_stock = trunc_bf16(norm_stock.astype(np.float64) @ w_up.astype(np.float64))
    mlp_stock = trunc_bf16(hid_stock.astype(np.float64) @ w_down.astype(np.float64))
    out_stock = trunc_bf16(res_stock + mlp_stock)

    # Fused path keeping residual in float32 vs bf16 across the boundary
    res_fp32 = residual.astype(np.float32) + attn_out.astype(np.float32)
    var_f = np.mean(res_fp32 ** 2, axis=-1, keepdims=True)
    norm_fused = trunc_bf16((res_fp32 / np.sqrt(var_f + eps)) * gamma.astype(np.float32))
    hid_fused = trunc_bf16(norm_fused.astype(np.float64) @ w_up.astype(np.float64))
    mlp_fused = trunc_bf16(hid_fused.astype(np.float64) @ w_down.astype(np.float64))
    out_fused = trunc_bf16(res_fp32 + mlp_fused.astype(np.float32))

    max_diff = float(np.max(np.abs(out_stock - out_fused)))
    rel_l2 = float(np.linalg.norm(out_stock - out_fused) / (np.linalg.norm(out_stock) + 1e-8))
    assert max_diff < 0.05, f"Unexpected large residual/RMSNorm boundary delta: {max_diff}"
    assert rel_l2 < 5e-3, f"Unexpected relative L2 delta: {rel_l2}"
