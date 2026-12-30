# SPDX-License-Identifier: Apache-2.0
"""CPU parity tests for GLM-5.4 MLA attention and DSA indexer (P1)."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F


def _local_src():
    name = "contrib_glm_loop_local_src_attention"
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
rope = _local_src.src_module("rope")
loader = _local_src.src_module("loader")
attn_mod = _local_src.src_module("attention")

GlmLoopTextConfig = config_mod.GlmLoopTextConfig
GlmLoopMLA = attn_mod.GlmLoopMLA
GlmLoopIndexer = attn_mod.GlmLoopIndexer
sparse_causal_mask = attn_mod.sparse_causal_mask


def tiny_config() -> GlmLoopTextConfig:
    return GlmLoopTextConfig.from_configs(utils.tiny_top_config())


def _walsh(n: int) -> torch.Tensor:
    if n == 1:
        return torch.ones(1, 1)
    h = _walsh(n // 2)
    return torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0) / math.sqrt(2)


def _ref_rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Independent explicit loop over rotary pairs: [real halves..., imag halves...]."""
    rope_dim = x.shape[-1]
    pairs = rope_dim // 2
    out = torch.empty_like(x)
    shape = [cos.shape[0]] + [1] * (x.ndim - 2) + [pairs]
    c = cos.reshape(shape)
    s = sin.reshape(shape)
    for j in range(pairs):
        even = x[..., 2 * j]
        odd = x[..., 2 * j + 1]
        out[..., j] = even * c[..., j] - odd * s[..., j]
        out[..., pairs + j] = odd * c[..., j] + even * s[..., j]
    return out


def _ref_project_indexer(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rope_dim: int,
) -> torch.Tensor:
    head_dim = x.shape[-1]
    rotated = torch.cat(
        (_ref_rotate(x[..., :rope_dim], cos, sin), x[..., rope_dim:]), dim=-1
    )
    walsh = _walsh(head_dim)
    return (rotated.float() @ walsh.T) * (head_dim**-0.5)


def _ref_indexer_scores(
    state: dict[str, torch.Tensor],
    cfg: GlmLoopTextConfig,
    x: torch.Tensor,
    q_resid: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    prefix: str,
) -> torch.Tensor:
    tokens = x.shape[0]
    heads = cfg.index_n_heads
    dim = cfg.index_head_dim
    rope_dim = cfg.qk_rope_head_dim
    wq_b = state[prefix + "wq_b.weight"].float()
    wk = state[prefix + "wk.weight"].float()
    norm_w = state[prefix + "k_norm.weight"].float()
    norm_b = state[prefix + "k_norm.bias"].float()
    weights_proj = state[prefix + "weights_proj.weight"].float()

    q = (q_resid.float() @ wq_b.T).view(tokens, heads, dim)
    q = _ref_project_indexer(q, cos, sin, rope_dim)

    k = x.float() @ wk.T
    k = F.layer_norm(k, (dim,), norm_w, norm_b, eps=1e-6)
    k = _ref_project_indexer(k.unsqueeze(1), cos, sin, rope_dim).squeeze(1)

    weights = (x.float() @ weights_proj.T) * (heads**-0.5)
    scores = torch.empty(tokens, tokens, dtype=torch.float32)
    for t in range(tokens):
        for s in range(t + 1):
            per_head = (q[t] @ k[s]) * (dim**-0.5)  # [heads]
            scores[t, s] = (weights[t] * per_head.relu()).sum()
    future = torch.triu(torch.ones(tokens, tokens, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(future, float("-inf"))
    return scores


def _ref_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * weight.float()).to(
        x.dtype
    )


def _ref_mla_forward(
    state: dict[str, torch.Tensor],
    cfg: GlmLoopTextConfig,
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    topk: torch.Tensor,
    prefix: str,
) -> torch.Tensor:
    tokens = x.shape[0]
    heads = cfg.num_attention_heads
    nope = cfg.qk_nope_head_dim
    rope_dim = cfg.qk_rope_head_dim
    vdim = cfg.v_head_dim
    kvl = cfg.kv_lora_rank

    q_resid = _ref_rms_norm(
        x.float() @ state[prefix + "q_a_proj.weight"].float().T,
        state[prefix + "q_a_layernorm.weight"],
        cfg.rms_norm_eps,
    )
    q = (q_resid.float() @ state[prefix + "q_b_proj.weight"].float().T).view(
        tokens, heads, nope + rope_dim
    )
    q_nope, q_rot = q.split((nope, rope_dim), dim=-1)
    q_rot = _ref_rotate(q_rot, cos, sin)

    kv = x.float() @ state[prefix + "kv_a_proj_with_mqa.weight"].float().T
    latent, k_rot = kv.split((kvl, rope_dim), dim=-1)
    latent = _ref_rms_norm(
        latent, state[prefix + "kv_a_layernorm.weight"], cfg.rms_norm_eps
    )
    k_rot = _ref_rotate(k_rot.unsqueeze(1), cos, sin).squeeze(1)

    kvb = (latent.float() @ state[prefix + "kv_b_proj.weight"].float().T).view(
        tokens, heads, nope + vdim
    )
    k_nope, v = kvb.split((nope, vdim), dim=-1)
    keys = torch.cat((k_nope, k_rot.unsqueeze(1).expand(tokens, heads, rope_dim)), dim=-1)
    q_full = torch.cat((q_nope, q_rot), dim=-1)
    scale = (nope + rope_dim) ** -0.5
    scores = torch.einsum("thd,shd->ths", q_full, keys) * scale
    mask = sparse_causal_mask(topk, tokens)
    scores = scores.masked_fill(~mask[:, None, :], float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    attn = torch.einsum("ths,shv->thv", probs, v)
    return attn.reshape(tokens, heads * vdim) @ state[prefix + "o_proj.weight"].float().T


def _make_attn_state(cfg: GlmLoopTextConfig, layer: int) -> dict[str, torch.Tensor]:
    h = cfg.hidden_size
    heads = cfg.num_attention_heads
    nope = cfg.qk_nope_head_dim
    rope_dim = cfg.qk_rope_head_dim
    vdim = cfg.v_head_dim
    ql = cfg.q_lora_rank
    kvl = cfg.kv_lora_rank
    prefix = f"model.language_model.layers.{layer}.self_attn."

    def lin(out_f, in_f):
        return torch.randn(out_f, in_f) * 0.08

    state = {
        prefix + "q_a_proj.weight": lin(ql, h),
        prefix + "q_a_layernorm.weight": torch.ones(ql) + torch.randn(ql) * 0.05,
        prefix + "q_b_proj.weight": lin(heads * (nope + rope_dim), ql),
        prefix + "kv_a_proj_with_mqa.weight": lin(kvl + rope_dim, h),
        prefix + "kv_a_layernorm.weight": torch.ones(kvl) + torch.randn(kvl) * 0.05,
        prefix + "kv_b_proj.weight": lin(heads * (nope + vdim), kvl),
        prefix + "o_proj.weight": lin(h, heads * vdim),
    }
    if cfg.has_indexer(layer):
        state.update(
            {
                prefix + "indexer.wq_b.weight": lin(
                    cfg.index_n_heads * cfg.index_head_dim, ql
                ),
                prefix + "indexer.wk.weight": lin(cfg.index_head_dim, h),
                prefix + "indexer.k_norm.weight": torch.ones(cfg.index_head_dim)
                + torch.randn(cfg.index_head_dim) * 0.05,
                prefix + "indexer.k_norm.bias": torch.randn(cfg.index_head_dim) * 0.05,
                prefix + "indexer.weights_proj.weight": lin(cfg.index_n_heads, h),
            }
        )
    return state


def _cos_sin(cfg: GlmLoopTextConfig, positions: torch.Tensor):
    sec = cfg.rope_parameters["mrope_section"]
    return rope.build_rope_cos_sin(
        positions,
        rope_dim=cfg.qk_rope_head_dim,
        theta=cfg.rope_theta,
        mrope_section=sec,
    )


def test_sparse_causal_mask_filters_invalid_and_future():
    idx = torch.tensor(
        [[0, 3, -1], [1, 2, 9], [0, 1, 2], [1, -1, -1]], dtype=torch.long
    )
    mask = sparse_causal_mask(idx, 4)
    assert mask.shape == (4, 4)
    assert mask[0].tolist() == [True, False, False, False]  # future 3 masked, -1 ignored
    assert mask[1].tolist() == [False, True, False, False]  # key 2 is future; 9 ignored
    assert mask[2].tolist() == [True, True, True, False]  # causal excludes 3
    assert mask[3].tolist() == [False, True, False, False]
    with pytest.raises(ValueError, match="topk_indices"):
        sparse_causal_mask(torch.zeros(2, 2, dtype=torch.long), 4)
    with pytest.raises(ValueError, match="topk_indices"):
        sparse_causal_mask(torch.zeros(4, 2, dtype=torch.float32), 4)


def test_mla_load_weights_and_shape_checks():
    cfg = tiny_config()
    state = _make_attn_state(cfg, 0)
    prefix = "model.language_model.layers.0.self_attn."
    mla = GlmLoopMLA(cfg, 0, dtype=torch.float32)
    loaded = mla.load_weights(state.items(), prefix=prefix)
    assert loaded == set(state)
    assert torch.equal(mla.q_a_proj.weight, state[prefix + "q_a_proj.weight"])
    assert torch.equal(
        mla.q_a_layernorm.weight, state[prefix + "q_a_layernorm.weight"]
    )
    assert mla.indexer is not None
    assert torch.equal(mla.indexer.wq_b.weight, state[prefix + "indexer.wq_b.weight"])

    # Unknown tensors and wrong shapes are rejected.
    with pytest.raises(ValueError, match="Unexpected GLM-5.4 MLA weight"):
        mla.load_weights([(prefix + "unknown.weight", torch.zeros(1))], prefix=prefix)
    with pytest.raises(ValueError, match="does not match parameter"):
        mla.load_weights([(prefix + "q_a_proj.weight", torch.zeros(1, 1))], prefix=prefix)

    # Shared-indexer layer has no indexer module and refuses indexer weights.
    shared = GlmLoopMLA(cfg, 2, dtype=torch.float32)
    assert shared.indexer is None and shared.is_shared_indexer
    shared_state = _make_attn_state(cfg, 2)
    assert not any(".indexer." in k for k in shared_state)
    shared.load_weights(shared_state.items(), prefix="model.language_model.layers.2.self_attn.")
    with pytest.raises(ValueError, match="shared indexer"):
        shared.load_weights(
            [
                (
                    "model.language_model.layers.2.self_attn.indexer.wk.weight",
                    torch.zeros(cfg.index_head_dim, cfg.hidden_size),
                )
            ],
            prefix="model.language_model.layers.2.self_attn.",
        )


def test_indexer_scores_and_topk_match_reference():
    torch.manual_seed(3)
    cfg = tiny_config()
    state = _make_attn_state(cfg, 0)
    prefix = "model.language_model.layers.0.self_attn."
    indexer = GlmLoopIndexer(cfg, dtype=torch.float32)
    indexer.load_weights(state.items(), prefix=prefix + "indexer.")

    # Use T=12 > index_topk=8 so top-k selection is actually sparse.
    tokens = 12
    x = torch.randn(tokens, cfg.hidden_size)
    q_resid = torch.randn(tokens, cfg.q_lora_rank)
    positions = torch.arange(tokens)
    cos, sin = _cos_sin(cfg, positions)

    scores = indexer.scores(x, q_resid, cos, sin)
    ref_scores = _ref_indexer_scores(
        state, cfg, x, q_resid, cos, sin, prefix + "indexer."
    )
    assert scores.shape == (tokens, tokens)
    assert torch.allclose(scores, ref_scores, atol=1e-4, rtol=1e-4)

    topk = indexer(x, q_resid, cos, sin)
    assert topk.shape == (tokens, cfg.index_topk)
    # Rows with at least index_topk causal keys select exactly the reference top-k.
    for t in range(cfg.index_topk - 1, tokens):
        expected = set(
            torch.argsort(
                ref_scores[t], descending=True, stable=True
            )[: cfg.index_topk].tolist()
        )
        assert set(topk[t].tolist()) == expected
        assert all(0 <= i <= t for i in topk[t].tolist())

    # Without causal masking, the indexer can see future keys.
    scores_nc = indexer.scores(x, q_resid, cos, sin, causal=False)
    assert torch.isfinite(scores_nc).all()


def test_mla_forward_matches_reference_and_absorbed_form():
    torch.manual_seed(4)
    cfg = tiny_config()
    state = _make_attn_state(cfg, 0)
    prefix = "model.language_model.layers.0.self_attn."
    mla = GlmLoopMLA(cfg, 0, dtype=torch.float32)
    mla.load_weights(state.items(), prefix=prefix)

    tokens = 12
    x = torch.randn(tokens, cfg.hidden_size)
    positions = torch.arange(tokens)
    cos, sin = _cos_sin(cfg, positions)

    out, topk = mla(x, positions, return_topk_indices=True)
    assert out.shape == (tokens, cfg.hidden_size)
    assert torch.isfinite(out).all()
    assert topk.shape == (tokens, cfg.index_topk)

    ref = _ref_mla_forward(state, cfg, x, cos, sin, topk, prefix)
    assert torch.allclose(out, ref, atol=1e-4, rtol=1e-4)

    # Absorbed-latent path equals the explicit K/V path for the same selection.
    out_abs = mla(x, positions, absorbed=True)
    assert torch.allclose(out_abs, out, atol=1e-4, rtol=1e-4)

    # A full-indexer layer computes its own selection even when a caller passes
    # a carry from an earlier layer; its output must not change with prev_topk.
    carry = topk.flip(1)
    out_with_carry = mla(x, positions, prev_topk_indices=carry)
    assert torch.allclose(out_with_carry, out, atol=1e-6, rtol=1e-6)

    # Sparse attention: changing a hidden state this query does not select leaves
    # the last query's output unchanged (and causal). Use a shared-indexer layer
    # so the caller-supplied selection is the one the layer attends with.
    shared_layer = 2
    shared_prefix = f"model.language_model.layers.{shared_layer}.self_attn."
    shared = GlmLoopMLA(cfg, shared_layer, dtype=torch.float32)
    shared.load_weights(_make_attn_state(cfg, shared_layer).items(), prefix=shared_prefix)
    out_s, _ = shared(x, positions, prev_topk_indices=topk, return_topk_indices=True)
    query = tokens - 1
    selected = set(topk[query].tolist())
    unselected = [s for s in range(tokens) if s not in selected]
    assert unselected
    s = unselected[0]
    x2 = x.clone()
    x2[s] += 5.0
    out2 = shared(x2, positions, prev_topk_indices=topk)
    assert torch.allclose(out2[query], out_s[query], atol=1e-5, rtol=1e-5)
    assert not torch.allclose(out2[s], out_s[s], atol=1e-4)

    # Changing future tokens never changes an earlier causal query.
    x3 = x.clone()
    x3[1:] += 3.0
    out3 = shared(x3, positions, prev_topk_indices=topk)
    assert torch.allclose(out3[0], out_s[0], atol=1e-5, rtol=1e-5)


def test_shared_layer_reuses_prev_topk_and_single_key_attention():
    torch.manual_seed(5)
    cfg = tiny_config()
    state = _make_attn_state(cfg, 2)
    prefix = "model.language_model.layers.2.self_attn."
    layer = GlmLoopMLA(cfg, 2, dtype=torch.float32)
    layer.load_weights(state.items(), prefix=prefix)
    tokens = 5
    x = torch.randn(tokens, cfg.hidden_size)
    positions = torch.arange(tokens)
    cos, sin = _cos_sin(cfg, positions)

    with pytest.raises(ValueError, match="shared indexer"):
        layer(x, positions)

    topk = torch.zeros(tokens, 1, dtype=torch.long)  # every query attends only key 0
    out = layer(x, positions, prev_topk_indices=topk)
    ref = _ref_mla_forward(state, cfg, x, cos, sin, topk, prefix)
    assert torch.allclose(out, ref, atol=1e-4, rtol=1e-4)
    # With a single selected key the attention output is v[0] for every query.
    assert torch.allclose(out[0], out[1], atol=1e-5)
    assert torch.allclose(out[0], out[-1], atol=1e-5)

    # Loop repeat: same physical layer with an anchor selection from another layer.
    anchor = torch.arange(tokens).unsqueeze(-1).expand(tokens, 2)
    out_repeat = layer(x, positions, prev_topk_indices=anchor)
    ref_repeat = _ref_mla_forward(state, cfg, x, cos, sin, anchor, prefix)
    assert torch.allclose(out_repeat, ref_repeat, atol=1e-4, rtol=1e-4)


def test_mxfp8_state_dict_loads_into_mla_layer():
    torch.manual_seed(6)
    cfg = tiny_config()
    state = _make_attn_state(cfg, 0)
    prefix = "model.language_model.layers.0.self_attn."

    def quantize(w: torch.Tensor, block_cols: int = 32):
        rows, cols = w.shape
        blocks = (cols + block_cols - 1) // block_cols
        padded = torch.zeros(rows, blocks * block_cols)
        padded[:, :cols] = w
        view = padded.reshape(rows, blocks, block_cols)
        max_abs = view.abs().amax(-1).clamp_min(1e-12)
        exp = torch.ceil(torch.log2(max_abs / 448.0)).clamp(-120, 120)
        scaled = view / torch.exp2(exp)[:, :, None]
        fp8 = scaled.to(torch.float8_e4m3fn).reshape(rows, blocks * block_cols)[:, :cols]
        return fp8.contiguous(), (exp + 127).to(torch.uint8)

    raw_state: dict[str, torch.Tensor] = {}
    for name, tensor in state.items():
        if name.endswith("_proj.weight"):
            fp8, scale = quantize(tensor)
            raw_state[name] = fp8
            raw_state[name + "_scale_inv"] = scale
        else:
            raw_state[name] = tensor
    deq = loader.dequantize_state_dict(raw_state, out_dtype=torch.float32)
    assert set(deq) == set(state)
    assert not any(k.endswith("_scale_inv") for k in deq)

    mla = GlmLoopMLA(cfg, 0, dtype=torch.float32)
    loaded = mla.load_weights(deq.items(), prefix=prefix)
    assert loaded == set(deq)
    x = torch.randn(4, cfg.hidden_size)
    out = mla(x, torch.arange(4))
    assert out.shape == (4, cfg.hidden_size)
    assert torch.isfinite(out).all()
