# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the P3/P4 GLM-5.4 Neuron model path (paged MLA + DSA indexer)."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F


def _local_src():
    name = "contrib_glm_loop_local_src_neuron_model"
    if name not in sys.modules:
        path = Path(__file__).resolve().parents[1] / "_local_src.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _unit_helper(name: str):
    full_name = f"contrib_glm_loop_test_unit_{name}"
    if full_name not in sys.modules:
        path = Path(__file__).resolve().parent / f"{name}.py"
        spec = importlib.util.spec_from_file_location(full_name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[full_name] = module
        spec.loader.exec_module(module)
    return sys.modules[full_name]


_local_src = _local_src()
utils = _local_src.helper("glm_loop_test_utils")
config_mod = _local_src.src_module("config")
loader_mod = _local_src.src_module("loader")
model_mod = _local_src.src_module("model")
neuron_weights = _local_src.src_module("neuron_weights")
neuron_model = _local_src.src_module("neuron_model")
factory = _local_src.src_module("factory")
full_tests = _unit_helper("test_full_model")
weight_index = _local_src.src_module("weight_index")

GlmLoopTextConfig = config_mod.GlmLoopTextConfig


def _tiny_cfg() -> GlmLoopTextConfig:
    cfg = GlmLoopTextConfig.from_configs(utils.tiny_top_config())
    cfg.torch_dtype = torch.float32
    return cfg


def _meta_for(tokens: int, block_table: list[list[int]], block_size: int = 4):
    slots = []
    for pos in range(tokens):
        block = block_table[0][pos // block_size]
        slots.append(block * block_size + pos % block_size)
    return {
        "slot_mapping": torch.tensor(slots, dtype=torch.long),
        "block_size": block_size,
        "block_table_tensor": torch.tensor(block_table, dtype=torch.long),
    }


def _make_caches(cfg, num_blocks: int, block_size: int = 4, dtype=torch.float32):
    width = cfg.kv_lora_rank + cfg.qk_rope_head_dim
    names = [neuron_model._slot_cache_name(s) for s in range(cfg.layout.effective_layers)]
    caches = {
        name: [torch.zeros(num_blocks, 1, block_size, width, dtype=dtype)]
        for name in names
    }
    for phys in range(cfg.num_hidden_layers):
        if cfg.has_indexer(phys):
            caches[neuron_model._indexer_cache_name(phys)] = [
                torch.zeros(
                    num_blocks, 1, block_size, cfg.index_head_dim, dtype=dtype
                )
            ]
    return caches


def _metadata(cfg, meta: dict) -> dict:
    out = {
        neuron_model._slot_cache_name(s): dict(meta)
        for s in range(cfg.layout.effective_layers)
    }
    for phys in range(cfg.num_hidden_layers):
        if cfg.has_indexer(phys):
            out[neuron_model._indexer_cache_name(phys)] = dict(meta)
    return out


def _meta_chunk(
    start: int, count: int, block_table: list[list[int]], block_size: int = 4
):
    slots = []
    for pos in range(start, start + count):
        block = block_table[0][pos // block_size]
        slots.append(block * block_size + pos % block_size)
    return {
        "slot_mapping": torch.tensor(slots, dtype=torch.long),
        "block_size": block_size,
        "block_table_tensor": torch.tensor(block_table, dtype=torch.long),
    }


def test_tiny_neuron_model_prefill_matches_p2_reference():
    cfg = _tiny_cfg()
    state = full_tests._make_full_state(cfg, seed=31)
    model = neuron_model.GlmLoopForCausalLM(cfg, dtype=torch.float32)
    model._load_from_tensor_map(state)

    tokens = 6
    ids = torch.tensor([1, 5, 9, 2, 7, 0])
    positions = torch.arange(tokens)
    meta = _meta_for(tokens, [[1, 2]])
    model.bind_kv_cache(_make_caches(cfg, num_blocks=3))
    attn_metadata = _metadata(cfg, meta)
    logits = model(ids, positions, attn_metadata=attn_metadata)

    ref_model = model_mod.GlmLoopForConditionalGeneration(cfg, dtype=torch.float32)
    ref_model.load_weights(state.items())
    ref_logits = ref_model(ids, positions)
    assert logits.shape == (tokens, cfg.vocab_size)
    assert torch.allclose(logits, ref_logits, atol=2e-4, rtol=2e-4)


def test_tiny_neuron_model_paged_decode_matches_full_sequence():
    cfg = _tiny_cfg()
    state = full_tests._make_full_state(cfg, seed=37)
    model = neuron_model.GlmLoopForCausalLM(cfg, dtype=torch.float32)
    model._load_from_tensor_map(state)
    model.bind_kv_cache(_make_caches(cfg, num_blocks=3))

    ids = torch.tensor([3, 1, 4, 1, 5, 9])
    positions = torch.arange(6)
    prefill_meta = _meta_for(4, [[1]])
    prefill_ctx = _metadata(cfg, prefill_meta)
    prefill = model(ids[:4], positions[:4], attn_metadata=prefill_ctx)

    step_logits = []
    for pos in (4, 5):
        slot = (2 if pos >= 4 else 1) * 4 + pos % 4
        meta = {
            "slot_mapping": torch.tensor([slot], dtype=torch.long),
            "block_size": 4,
            "block_table_tensor": torch.tensor([[1, 2]], dtype=torch.long),
        }
        ctx = _metadata(cfg, meta)
        step_logits.append(
            model(
                ids[pos : pos + 1],
                positions[pos : pos + 1],
                attn_metadata=ctx,
            )
        )

    ref_model = model_mod.GlmLoopForConditionalGeneration(cfg, dtype=torch.float32)
    ref_model.load_weights(state.items())
    full = ref_model(ids, positions)
    assert prefill.shape == (4, cfg.vocab_size)
    assert torch.allclose(prefill, full[:4], atol=2e-4, rtol=2e-4)
    assert torch.allclose(step_logits[0], full[4:5], atol=2e-4, rtol=2e-4)
    assert torch.allclose(step_logits[1], full[5:6], atol=2e-4, rtol=2e-4)


def test_mxfp8_read_dequantized_and_qkv_a_loader_slicing():
    torch.manual_seed(11)
    q_w = torch.randn(4, 64).to(torch.float8_e4m3fn)
    q_s = torch.randint(125, 130, (4, 2), dtype=torch.uint8)
    kv_w = torch.randn(3, 64).to(torch.float8_e4m3fn)
    kv_s = torch.randint(125, 130, (3, 2), dtype=torch.uint8)

    full = loader_mod.dequantize_mxfp8_weight(q_w, q_s, block_cols=32)
    got = neuron_weights.read_dequantized(q_w, q_s, rows=(1, 3), cols=(8, 48))
    assert torch.allclose(got, full[1:3, 8:48], atol=1e-5, rtol=1e-5)

    # qkv_a loader combines q_a (rows 4) and kv_a (rows 3), column-sharded.
    loader = neuron_weights.qkv_a_loader(
        torch.float32, cols_fn=lambda r: (r * 32, (r + 1) * 32)
    )
    pair = loader.transform([q_w, q_s, kv_w, kv_s], 1)
    expected_q = loader_mod.dequantize_mxfp8_weight(q_w, q_s)[:, 32:64]
    expected_kv = loader_mod.dequantize_mxfp8_weight(kv_w, kv_s)[:, 32:64]
    assert torch.allclose(pair, torch.cat((expected_q, expected_kv), dim=0), atol=1e-5)


def test_dequant_and_plain_loader_column_slicing():
    torch.manual_seed(13)
    weight = torch.randn(6, 64).to(torch.float8_e4m3fn)
    scale = torch.randint(125, 130, (6, 2), dtype=torch.uint8)
    dequant = neuron_weights.dequant_loader(
        torch.float32, cols_fn=lambda r: (r * 32, (r + 1) * 32)
    )
    got = dequant.transform([weight, scale], 1)
    expected = loader_mod.dequantize_mxfp8_weight(weight, scale)[:, 32:64]
    assert torch.allclose(got, expected, atol=1e-5)

    plain = torch.randn(6, 64)
    plain_loader = neuron_weights.plain_loader(
        torch.float32, cols_fn=lambda r: (r * 16, (r + 1) * 16)
    )
    assert torch.equal(plain_loader.transform([plain], 2), plain[:, 32:48])


def test_factory_dispatches_neuron_runtime_and_validates_engine(monkeypatch):
    neuron_config = types.SimpleNamespace(
        on_device_sampling_config=None, max_logprobs=0
    )
    model = factory.GlmLoopForConditionalGeneration.from_configs(
        utils.tiny_top_config(), neuron_config
    )
    assert isinstance(model, neuron_model.GlmLoopForCausalLM)

    class FakeVllmConfig:
        def __init__(self, **kw):
            self.parallel_config = types.SimpleNamespace(
                data_parallel_size=kw.get("dp", 1),
                pipeline_parallel_size=1,
                decode_context_parallel_size=1,
                tensor_parallel_size=kw.get("tp", 1),
                enable_expert_parallel=kw.get("ep", True),
            )
            self.speculative_config = None
            self.cache_config = types.SimpleNamespace(
                enable_prefix_caching=kw.get("prefix", False)
            )
            self.model_config = types.SimpleNamespace(
                max_model_len=kw.get("max_len", 8)
            )

    monkeypatch.setattr(factory, "_current_vllm_config", lambda: FakeVllmConfig(max_len=4096))
    factory.validate_neuron_engine(utils.tiny_top_config())
    monkeypatch.setattr(factory, "_current_vllm_config", lambda: FakeVllmConfig(prefix=True))
    with pytest.raises(ValueError, match="prefix caching"):
        factory.validate_neuron_engine(utils.tiny_top_config())
    monkeypatch.setattr(factory, "_current_vllm_config", lambda: FakeVllmConfig(tp=2, ep=False))
    with pytest.raises(ValueError, match="--enable-expert-parallel"):
        factory.validate_neuron_engine(utils.tiny_top_config())
    monkeypatch.setattr(factory, "_current_vllm_config", lambda: FakeVllmConfig(tp=2, max_len=8))
    factory.validate_neuron_engine(utils.tiny_top_config())

def _quantize_mxfp8_tiny_state(cfg, state):
    """Convert a tiny BF16/FP32 state dict to the released MXFP8 layout."""
    specs = weight_index.expected_weight_specs(cfg, quantization="mxfp8")
    out = {}
    for name, tensor in state.items():
        spec = specs[name]
        if not spec.quantized:
            out[name] = tensor.to(torch.float32)
            continue
        rows, cols = tensor.shape
        blocks = (cols + 31) // 32
        padded = torch.zeros(rows, blocks * 32, dtype=torch.float32)
        padded[:, :cols] = tensor.float()
        view = padded.view(rows, blocks, 32)
        max_abs = view.abs().amax(-1).clamp_min(1e-12)
        exp = torch.ceil(torch.log2(max_abs / 448.0)).clamp(-120, 120)
        scale = torch.exp2(exp)
        q = (view / scale[:, :, None]).clamp(-448.0, 448.0).reshape(rows, blocks * 32)
        out[name] = q[:, :cols].to(torch.float8_e4m3fn)
        out[name + "_scale_inv"] = (exp.to(torch.int32) + 127).clamp(0, 255).to(torch.uint8)
    return out


def test_tiny_neuron_model_loads_mxfp8_checkpoint_like_layout():
    cfg = _tiny_cfg()
    base_state = full_tests._make_full_state(cfg, seed=53)
    quant_state = _quantize_mxfp8_tiny_state(cfg, base_state)

    model = neuron_model.GlmLoopForCausalLM(cfg, dtype=torch.float32)
    model._load_from_tensor_map(quant_state)
    tokens = 6
    ids = torch.tensor([4, 2, 7, 1, 5, 3])
    positions = torch.arange(tokens)
    meta = _meta_for(tokens, [[1, 2]])
    model.bind_kv_cache(_make_caches(cfg, num_blocks=3))
    attn_metadata = _metadata(cfg, meta)
    logits = model(ids, positions, attn_metadata=attn_metadata)

    ref_state = loader_mod.dequantize_state_dict(quant_state, out_dtype=torch.float32)
    ref_model = model_mod.GlmLoopForConditionalGeneration(cfg, dtype=torch.float32)
    ref_model.load_weights(ref_state.items())
    ref_logits = ref_model(ids, positions)
    assert logits.shape == ref_logits.shape
    assert torch.allclose(logits, ref_logits, atol=3e-4, rtol=3e-4)

def test_tiny_neuron_model_long_context_indexer_sparse_selection():
    cfg = _tiny_cfg()
    assert cfg.index_topk == 8
    state = full_tests._make_full_state(cfg, seed=61)
    ids = torch.tensor([2, 8, 1, 6, 4, 9, 3, 7, 5, 0, 2])
    positions = torch.arange(ids.shape[0])

    ref_model = model_mod.GlmLoopForConditionalGeneration(cfg, dtype=torch.float32)
    ref_model.load_weights(state.items())
    full = ref_model(ids, positions)

    # Long-context paged prefill (11 tokens > index_topk=8).
    model = neuron_model.GlmLoopForCausalLM(cfg, dtype=torch.float32)
    model._load_from_tensor_map(state)
    model.bind_kv_cache(_make_caches(cfg, num_blocks=4))
    meta = _meta_for(11, [[1, 2, 3]])
    logits = model(ids, positions, attn_metadata=_metadata(cfg, meta))
    assert torch.allclose(logits, full, atol=3e-4, rtol=3e-4)

    # Chunked prefill (4 + 6 tokens) then decode token 10 reuses the paged
    # indexer keys and selections.
    chunk_model = neuron_model.GlmLoopForCausalLM(cfg, dtype=torch.float32)
    chunk_model._load_from_tensor_map(state)
    chunk_model.bind_kv_cache(_make_caches(cfg, num_blocks=4))
    m1 = _meta_chunk(0, 4, [[1]])
    out1 = chunk_model(
        ids[:4], positions[:4], attn_metadata=_metadata(cfg, m1)
    )
    assert torch.allclose(out1, full[:4], atol=3e-4, rtol=3e-4)
    m2 = _meta_chunk(4, 6, [[1, 2, 3]])
    out2 = chunk_model(
        ids[4:10], positions[4:10], attn_metadata=_metadata(cfg, m2)
    )
    assert torch.allclose(out2, full[4:10], atol=3e-4, rtol=3e-4)
    m3 = {
        "slot_mapping": torch.tensor([14], dtype=torch.long),
        "block_size": 4,
        "block_table_tensor": torch.tensor([[1, 2, 3]], dtype=torch.long),
    }
    out3 = chunk_model(
        ids[10:11], positions[10:11], attn_metadata=_metadata(cfg, m3)
    )
    assert torch.allclose(out3, full[10:11], atol=3e-4, rtol=3e-4)


def _dense_indexer_scores(idx, x, q_resid, cos, sin, positions, meta, cache):
    """Dense P4 indexer score path, used as the chunked-selection reference."""
    t = x.shape[0]
    q = F.linear(q_resid, idx.wq_b.weight).view(t, idx.heads, idx.head_dim)
    q = neuron_model._rotate_projected(q, cos, sin, idx.rope_dim, idx.head_dim)
    k = F.linear(x, idx.wk.weight)
    k = idx.k_norm(k)
    k = neuron_model._rotate_projected(k, cos, sin, idx.rope_dim, idx.head_dim)
    neuron_model._write_cache(cache, k, meta)
    block_table = meta["block_table_tensor"].to(torch.long)
    k_ctx = neuron_model._gather_cache(cache, block_table)
    b, s, _ = k_ctx.shape
    token_req = neuron_model.token_request_map(meta, t, cache.shape[0])
    pos = positions.to(torch.int64)
    req_pos = torch.where(
        token_req, pos.unsqueeze(1), torch.full_like(pos.unsqueeze(1), -1)
    )
    max_pos = req_pos.amax(dim=0)
    ctx = torch.arange(s, device=x.device)
    valid = ctx.unsqueeze(0) <= max_pos.unsqueeze(1)
    k_ctx = torch.where(valid.unsqueeze(-1), k_ctx, torch.zeros_like(k_ctx))
    k_flat = k_ctx.reshape(b * s, idx.head_dim).float()
    q_by_head = q.float().permute(1, 0, 2)
    per_head = torch.relu(
        torch.matmul(q_by_head, k_flat.transpose(0, 1)) * idx.softmax_scale
    )
    weights = F.linear(x.float(), idx.weights_proj.weight.float()) * (
        idx.heads**-0.5
    )
    scores = (per_head * weights.permute(1, 0).unsqueeze(-1)).sum(dim=0)
    p = pos.view(t, 1, 1)
    req = token_req.unsqueeze(-1)
    j = ctx.view(1, 1, s)
    causal = (req & (j <= p)).reshape(t, b * s)
    scores = torch.where(causal, scores, torch.full_like(scores, float("-inf")))
    return scores, causal


def _selected_mask(topk, total_cells, causal):
    valid = (topk >= 0) & (topk < total_cells)
    safe = torch.where(valid, topk, torch.full_like(topk, total_cells)).long()
    padded = torch.zeros(
        topk.shape[0], total_cells + 1, dtype=torch.bool, device=topk.device
    )
    padded.scatter_(1, safe, True)
    return padded[:, :total_cells] & causal


def test_chunked_indexer_topk_matches_dense_selection(monkeypatch):
    cfg = _tiny_cfg()
    state = full_tests._make_full_state(cfg, seed=67)
    model = neuron_model.GlmLoopForCausalLM(cfg, dtype=torch.float32)
    model._load_from_tensor_map(state)
    idx = next(
        layer.self_attn.indexer
        for layer in model.model.layers
        if layer.self_attn.indexer is not None
    )
    tokens = 20
    torch.manual_seed(5)
    x = torch.randn(tokens, cfg.hidden_size)
    q_resid = torch.randn(tokens, cfg.q_lora_rank)
    positions = torch.arange(tokens)
    cos, sin = neuron_model.build_mrope_cos_sin(
        positions,
        rope_dim=cfg.qk_rope_head_dim,
        theta=cfg.rope_theta,
        mrope_section=cfg.rope_parameters["mrope_section"],
        dtype=torch.float32,
    )
    meta = _meta_for(tokens, [[1, 2, 3, 4, 5]])

    monkeypatch.setattr(neuron_model, "_INDEXER_CHUNK_TOKENS", 8)
    chunked = idx(
        x,
        q_resid,
        cos,
        sin,
        positions,
        meta,
        torch.zeros(6, 1, 4, cfg.index_head_dim),
    )
    dense_scores, causal = _dense_indexer_scores(
        idx,
        x,
        q_resid,
        cos,
        sin,
        positions,
        meta,
        torch.zeros(6, 1, 4, cfg.index_head_dim),
    )
    # Deterministic tie-break reference: equal scores prefer lower cell index.
    order = torch.argsort(dense_scores, dim=-1, descending=True, stable=True)
    dense_topk = order[:, : min(idx.topk, tokens)]
    total_cells = tokens
    assert torch.equal(
        _selected_mask(chunked, total_cells, causal),
        _selected_mask(dense_topk, total_cells, causal),
    )


def test_indexer_chunk_plan_bounds_decode_chunks():
    # 1M-token decode (block_size 32, 32 indexer heads, 1 token): chunk grows
    # to 131072 tokens so the static chunk loop is 8 iterations.
    assert neuron_model._indexer_chunk_blocks(
        32768, 32, 1, 1, 32
    ) == 4096
    # P4-scale 2304-token context keeps the 1024-token chunk (3 chunks).
    assert neuron_model._indexer_chunk_blocks(72, 32, 128, 1, 32) == 32
    # Dense prefill (T=128) stays within the per-chunk score budget.
    assert neuron_model._indexer_chunk_blocks(
        32768, 32, 128, 1, 32
    ) == 128


def test_chunked_indexer_tie_break_matches_dense_reference(monkeypatch):
    cfg = _tiny_cfg()
    state = full_tests._make_full_state(cfg, seed=73)
    model = neuron_model.GlmLoopForCausalLM(cfg, dtype=torch.float32)
    model._load_from_tensor_map(state)
    # Zero every indexer projection so every causal score is an exact 0.0 tie.
    for layer in model.model.layers:
        if layer.self_attn.indexer is not None:
            with torch.no_grad():
                layer.self_attn.indexer.wq_b.weight.zero_()
                layer.self_attn.indexer.wk.weight.zero_()
                layer.self_attn.indexer.weights_proj.weight.zero_()
    idx = next(
        layer.self_attn.indexer
        for layer in model.model.layers
        if layer.self_attn.indexer is not None
    )
    tokens = 20
    torch.manual_seed(7)
    x = torch.randn(tokens, cfg.hidden_size)
    q_resid = torch.randn(tokens, cfg.q_lora_rank)
    positions = torch.arange(tokens)
    cos, sin = neuron_model.build_mrope_cos_sin(
        positions,
        rope_dim=cfg.qk_rope_head_dim,
        theta=cfg.rope_theta,
        mrope_section=cfg.rope_parameters["mrope_section"],
        dtype=torch.float32,
    )
    meta = _meta_for(tokens, [[1, 2, 3, 4, 5]])
    cache = torch.zeros(6, 1, 4, cfg.index_head_dim)
    monkeypatch.setattr(neuron_model, "_INDEXER_CHUNK_TOKENS", 8)
    chunked = idx(x, q_resid, cos, sin, positions, meta, cache)
    dense_scores, causal = _dense_indexer_scores(
        idx, x, q_resid, cos, sin, positions, meta, cache
    )
    order = torch.argsort(dense_scores, dim=-1, descending=True, stable=True)
    dense_topk = order[:, : min(idx.topk, tokens)]
    assert torch.equal(
        _selected_mask(chunked, tokens, causal),
        _selected_mask(dense_topk, tokens, causal),
    )


def test_sparse_context_path_matches_dense_path(monkeypatch):
    cfg = _tiny_cfg()
    state = full_tests._make_full_state(cfg, seed=83)
    tokens = 20
    ids = torch.tensor([2, 8, 1, 6, 4, 9, 3, 7, 5, 0] * 2)
    positions = torch.arange(tokens)
    meta = _meta_for(tokens, [[1, 2, 3, 4, 5]])

    dense_model = neuron_model.GlmLoopForCausalLM(cfg, dtype=torch.float32)
    dense_model._load_from_tensor_map(state)
    dense_model.bind_kv_cache(_make_caches(cfg, num_blocks=6))
    dense = dense_model(ids, positions, attn_metadata=_metadata(cfg, meta))

    monkeypatch.setattr(neuron_model, "_prefer_sparse_context", lambda s, d: True)
    sparse_model = neuron_model.GlmLoopForCausalLM(cfg, dtype=torch.float32)
    sparse_model._load_from_tensor_map(state)
    sparse_model.bind_kv_cache(_make_caches(cfg, num_blocks=6))
    sparse = sparse_model(ids, positions, attn_metadata=_metadata(cfg, meta))
    assert torch.allclose(sparse, dense, atol=3e-4, rtol=3e-4)


def test_padded_block_table_and_nan_cache_rows(monkeypatch):
    cfg = _tiny_cfg()
    state = full_tests._make_full_state(cfg, seed=89)
    tokens = 11
    ids = torch.tensor([2, 8, 1, 6, 4, 9, 3, 7, 5, 0, 2])
    positions = torch.arange(tokens)
    clean_meta = _meta_for(tokens, [[1, 2, 3]])
    padded_meta = _meta_for(tokens, [[1, 2, 3, -1, -1]])

    clean_model = neuron_model.GlmLoopForCausalLM(cfg, dtype=torch.float32)
    clean_model._load_from_tensor_map(state)
    clean_model.bind_kv_cache(_make_caches(cfg, num_blocks=6))
    clean = clean_model(
        ids, positions, attn_metadata=_metadata(cfg, clean_meta)
    )

    def dirty_model():
        model = neuron_model.GlmLoopForCausalLM(cfg, dtype=torch.float32)
        model._load_from_tensor_map(state)
        caches = _make_caches(cfg, num_blocks=6)
        for entries in caches.values():
            entries[0].fill_(float("nan"))
        model.bind_kv_cache(caches)
        return model

    dense = dirty_model()(
        ids, positions, attn_metadata=_metadata(cfg, padded_meta)
    )
    assert torch.isfinite(dense).all()
    assert torch.allclose(dense, clean, atol=3e-4, rtol=3e-4)

    monkeypatch.setattr(neuron_model, "_prefer_sparse_context", lambda s, d: True)
    sparse = dirty_model()(
        ids, positions, attn_metadata=_metadata(cfg, padded_meta)
    )
    assert torch.isfinite(sparse).all()
    assert torch.allclose(sparse, clean, atol=3e-4, rtol=3e-4)


def test_absorbed_sparse_attention_matches_explicit_expansion():
    cfg = _tiny_cfg()
    state = full_tests._make_full_state(cfg, seed=71)
    model = neuron_model.GlmLoopForCausalLM(cfg, dtype=torch.float32)
    model._load_from_tensor_map(state)
    attn = next(
        layer.self_attn
        for layer in model.model.layers
        if layer.self_attn.indexer is not None
    )
    torch.manual_seed(3)
    tokens, k_sel = 5, 7
    q_nope = torch.randn(tokens, attn.heads, attn.qk_nope)
    q_rot = torch.randn(tokens, attn.heads, attn.qk_rope)
    bank = torch.randn(tokens, k_sel, attn.kv_lora_rank + attn.qk_rope)
    mask = torch.rand(tokens, k_sel) > 0.2
    mask[:, 0] = True
    got = attn._absorbed_sparse_attention(q_nope, q_rot, bank, mask)

    latent = bank[..., : attn.kv_lora_rank].reshape(tokens * k_sel, -1)
    rot = bank[..., attn.kv_lora_rank :].reshape(tokens, k_sel, 1, attn.qk_rope)
    proj = F.linear(latent, attn.kv_b_proj.weight).view(
        tokens, k_sel, attn.heads, attn.qk_nope + attn.v_head
    )
    k_nope, v = proj.split((attn.qk_nope, attn.v_head), dim=-1)
    keys = torch.cat(
        (k_nope, rot.expand(tokens, k_sel, attn.heads, attn.qk_rope)), dim=-1
    )
    q_full = torch.cat((q_nope, q_rot), dim=-1)
    scores = (
        torch.einsum("thd,tkhd->thk", q_full.float(), keys.float()) * attn.scaling
    )
    scores = scores.masked_fill(~mask.unsqueeze(1), float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    expected = torch.einsum("thk,tkhv->thv", probs, v.float()).reshape(
        tokens, attn.heads * attn.v_head
    )
    assert torch.allclose(got, expected, atol=1e-5, rtol=1e-5)


def test_long_context_chunked_indexer_and_sparse_attention(monkeypatch):
    cfg = _tiny_cfg()
    assert cfg.index_topk == 8
    state = full_tests._make_full_state(cfg, seed=67)
    tokens = 20
    ids = torch.tensor([2, 8, 1, 6, 4, 9, 3, 7, 5, 0] * 2)
    positions = torch.arange(tokens)
    block_table = [[1, 2, 3, 4, 5]]

    # Force several indexer chunks (2 blocks x 4 tokens = 8 tokens/chunk) and
    # the gathered sparse path (dense would be smaller at T=20).
    monkeypatch.setattr(neuron_model, "_INDEXER_CHUNK_TOKENS", 8)
    monkeypatch.setattr(neuron_model, "_prefer_sparse_context", lambda s, d: True)
    model = neuron_model.GlmLoopForCausalLM(cfg, dtype=torch.float32)
    model._load_from_tensor_map(state)
    model.bind_kv_cache(_make_caches(cfg, num_blocks=6))
    meta = _meta_for(tokens, block_table)
    full = model(ids, positions, attn_metadata=_metadata(cfg, meta))

    # Chunked prefill across 7 + 7 + 5 tokens, then decode token 19. The sparse
    # attention/window path must match the single-shot prefill of the same
    # model across chunk boundaries.
    chunk_model = neuron_model.GlmLoopForCausalLM(cfg, dtype=torch.float32)
    chunk_model._load_from_tensor_map(state)
    chunk_model.bind_kv_cache(_make_caches(cfg, num_blocks=6))
    for start, count in ((0, 7), (7, 7), (14, 5)):
        m = _meta_chunk(start, count, block_table)
        out = chunk_model(
            ids[start : start + count],
            positions[start : start + count],
            attn_metadata=_metadata(cfg, m),
        )
        assert torch.allclose(out, full[start : start + count], atol=3e-4, rtol=3e-4)
    dec_meta = {
        "slot_mapping": torch.tensor([23], dtype=torch.long),
        "block_size": 4,
        "block_table_tensor": torch.tensor(block_table, dtype=torch.long),
    }
    dec = chunk_model(
        ids[19:20], positions[19:20], attn_metadata=_metadata(cfg, dec_meta)
    )
    assert torch.allclose(dec, full[19:20], atol=3e-4, rtol=3e-4)


def test_prefix_cache_restored_suffix_matches_full_prefill():
    cfg = _tiny_cfg()
    assert cfg.index_topk == 8
    state = full_tests._make_full_state(cfg, seed=79)
    tokens = 20
    ids = torch.tensor([2, 8, 1, 6, 4, 9, 3, 7, 5, 0] * 2)
    positions = torch.arange(tokens)
    block_table = [[1, 2, 3, 4, 5]]

    full_model = neuron_model.GlmLoopForCausalLM(cfg, dtype=torch.float32)
    full_model._load_from_tensor_map(state)
    full_model.bind_kv_cache(_make_caches(cfg, num_blocks=6))
    meta = _meta_for(tokens, block_table)
    full = full_model(ids, positions, attn_metadata=_metadata(cfg, meta))

    # Fill the caches for positions 0..10 (the cached prefix), then restore a
    # fresh model (as a prefix-cache hit does) and only prefill the suffix
    # positions 11..19. Cached blocks carry both MLA and indexer keys.
    prefix_model = neuron_model.GlmLoopForCausalLM(cfg, dtype=torch.float32)
    prefix_model._load_from_tensor_map(state)
    prefix_caches = _make_caches(cfg, num_blocks=6)
    prefix_model.bind_kv_cache(prefix_caches)
    prefix_model(
        ids[:11],
        positions[:11],
        attn_metadata=_metadata(cfg, _meta_chunk(0, 11, block_table)),
    )
    restored_caches = {
        name: [cache.clone() for cache in caches]
        for name, caches in prefix_caches.items()
    }
    suffix_model = neuron_model.GlmLoopForCausalLM(cfg, dtype=torch.float32)
    suffix_model._load_from_tensor_map(state)
    suffix_model.bind_kv_cache(restored_caches)
    out = suffix_model(
        ids[11:],
        positions[11:],
        attn_metadata=_metadata(cfg, _meta_chunk(11, 9, block_table)),
    )
    assert torch.allclose(out, full[11:], atol=3e-4, rtol=3e-4)


def test_fp8_kv_cache_path_and_clamp():
    cfg = _tiny_cfg()
    state = full_tests._make_full_state(cfg, seed=61)
    ids = torch.tensor([2, 8, 1, 6, 4, 9, 3, 7, 5, 0, 2])
    positions = torch.arange(ids.shape[0])

    ref_model = model_mod.GlmLoopForConditionalGeneration(cfg, dtype=torch.float32)
    ref_model.load_weights(state.items())
    full = ref_model(ids, positions)

    model = neuron_model.GlmLoopForCausalLM(cfg, dtype=torch.float32)
    model._load_from_tensor_map(state)
    caches = _make_caches(cfg, num_blocks=4, dtype=torch.float8_e4m3fn)
    assert next(iter(caches.values()))[0].dtype == torch.float8_e4m3fn
    model.bind_kv_cache(caches)
    meta = _meta_for(11, [[1, 2, 3]])
    logits = model(ids, positions, attn_metadata=_metadata(cfg, meta))
    assert torch.isfinite(logits).all()
    # Static unit-scale FP8 KV cache: close to the fp32 reference (tiny model).
    diff = (logits - full).abs()
    assert diff.max() < 0.05
    assert diff.mean() < 0.01

    # Writes clamp to the TRN2 e4m3 finite range and round-trip through uint8.
    cache = torch.zeros(2, 1, 4, 4, dtype=torch.float8_e4m3fn)
    meta_one = {
        "slot_mapping": torch.tensor([0], dtype=torch.long),
        "block_size": 4,
        "block_table_tensor": torch.tensor([[0]], dtype=torch.long),
    }
    neuron_model._write_cache(
        cache, torch.tensor([[300.0, -300.0, 1.5, -0.25]]), meta_one
    )
    stored = cache.view(torch.uint8)[0, 0, 0].view(torch.float8_e4m3fn).float()
    assert torch.isfinite(stored).all()
    assert stored.abs().max() <= neuron_model._FP8_CLAMP_MAX
    assert torch.allclose(stored, torch.tensor([[240.0, -240.0, 1.5, -0.25]]), atol=0.2)


def test_sharded_indexer_tp2_matches_full():
    import threading

    cfg = _tiny_cfg()
    assert cfg.has_indexer(0)
    state = full_tests._make_full_state(cfg, seed=71)
    prefix = "model.language_model.layers.0.self_attn.indexer."

    class _Slice:
        def __init__(self, tensor):
            self.tensor = tensor

        def get_shape(self):
            return self.tensor.shape

        def __getitem__(self, item):
            return self.tensor[item]

    def load_indexer(module, rank):
        for name, param in module.named_parameters():
            loader = neuron_model.get_weight_loader(param)
            value = loader.transform([_Slice(state[prefix + name])], rank)
            assert tuple(value.shape) == tuple(param.shape)
            param.data.copy_(value.to(param.dtype))

    tokens = 8
    torch.manual_seed(17)
    x = torch.randn(tokens, cfg.hidden_size)
    q_resid = torch.randn(tokens, cfg.q_lora_rank)
    positions = torch.arange(tokens)
    cos, sin = full_tests._cos_sin(cfg, positions)
    meta = _meta_for(tokens, [[1, 2]])

    ref = neuron_model.GlmLoopNeuronIndexer(
        cfg, torch.float32, tp_group=neuron_model._SingleTPGroup(),
        world_size=1, rank=0,
    )
    load_indexer(ref, 0)
    ref_cache = torch.zeros(3, 1, 4, cfg.index_head_dim)
    expected = ref(x, q_resid, cos, sin, positions, meta, ref_cache)

    sync_lock = threading.Lock()
    barrier = threading.Barrier(2, timeout=10)
    partials = [None, None]

    class _Group:
        def __init__(self, rank):
            self.rank = rank

        def all_reduce(self, tensor):
            with sync_lock:
                partials[self.rank] = tensor.clone()
            barrier.wait()
            out = partials[0] + partials[1]
            barrier.wait()
            return out

    modules = []
    for rank in (0, 1):
        mod = neuron_model.GlmLoopNeuronIndexer(
            cfg, torch.float32, tp_group=_Group(rank),
            world_size=2, rank=rank,
        )
        load_indexer(mod, rank)
        modules.append(mod)

    outputs = [None, None]
    errors = []

    def run(rank):
        try:
            cache = torch.zeros(3, 1, 4, cfg.index_head_dim)
            outputs[rank] = modules[rank](
                x, q_resid, cos, sin, positions, meta, cache
            )
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)
            barrier.abort()

    threads = [threading.Thread(target=run, args=(r,)) for r in (0, 1)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=15)
    assert not errors, errors
    assert torch.equal(outputs[0], expected)
    assert torch.equal(outputs[1], expected)
