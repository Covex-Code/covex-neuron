# SPDX-License-Identifier: Apache-2.0
"""Unit and multi-rank DCP parity tests for:
  - Optimization 2: Grouped-Block Sliding-Window Verify + Fused Single-Pass KV Write
    (``VLLM_NEURON_ERGO_VERIFY_BLOCK_SWA``)
  - Optimization 3: Length-Stratified Multi-Width Global Block Verify + Zero-Padding
    Chunk Skipping (``VLLM_NEURON_ERGO_VERIFY_BLOCK_TIERED``)
  - Compile-cache fingerprint isolation for all Batch 4 switches.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import ergo_neuron.attention as attention_mod
import ergo_neuron.model as ergo_model
import vllm_neuron.vllm.inductor_cache as IC
from ergo_neuron.model import ErgoAttention
from test_dspark_verify_rows import (  # noqa: F401
    BLOCK,
    D,
    H,
    NUM_BLOCKS,
    TABLE,
    _Comm,
    _Group,
    _config,
    _local,
    _metadata,
    _slots,
    _weights,
    per_thread_groups,
)
from vllm_neuron.vllm.spec_decode import dspark_rows
from vllm_neuron.vllm.worker.dspark_rows_runner import DSparkRowsRunnerMixin


class _FakeRunner(DSparkRowsRunnerMixin):
    def __init__(self, k: int, buckets=(1, 2, 4, 8, 16, 32), graphs=(32, 64, 128), dcp_size=8):
        self.speculative_config = SimpleNamespace(method="dspark", num_speculative_tokens=k)
        self._rows_graphs = tuple(graphs)
        self._dcp_size = dcp_size
        self.neuron_config = SimpleNamespace(
            num_seqs_buckets=list(buckets),
            decode_context_length_buckets=[65536, 262144],
        )
        self.vllm_config = SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_seqs=max(buckets)),
            model_config=SimpleNamespace(max_model_len=524288),
        )

    def _build_decode_synthetic_inputs(
        self,
        batch_size,
        context_len,
        *,
        spec_decode_enabled=False,
        ctx_bucket=None,
        device=None,
        compiled_graph_input=False,
        rows_graph=None,
        verify_chunk_widths=None,
    ):
        return verify_chunk_widths

    def _build_warmup_attention_metadata(self, **kw):
        return {}


# ---------------------------------------------------------------------------
# 1. Default-OFF & independent toggle checks
# ---------------------------------------------------------------------------


def test_default_flags_off_and_independent(monkeypatch):
    for name in (
        "VLLM_NEURON_ERGO_VERIFY_BLOCK_ROWS",
        "VLLM_NEURON_ERGO_VERIFY_BLOCK_SWA",
        "VLLM_NEURON_ERGO_VERIFY_BLOCK_TIERED",
    ):
        monkeypatch.delenv(name, raising=False)

    assert attention_mod.verify_block_rows_enabled() is False
    assert attention_mod.verify_block_swa_enabled() is False
    assert attention_mod.verify_block_tiered_enabled() is False

    # Enabling VERIFY_BLOCK_ROWS alone does NOT enable SWA or TIERED
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_BLOCK_ROWS", "1")
    assert attention_mod.verify_block_rows_enabled() is True
    assert attention_mod.verify_block_swa_enabled() is False
    assert attention_mod.verify_block_tiered_enabled() is False

    # Enabling SWA alone does NOT enable TIERED, and vice versa
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_BLOCK_SWA", "1")
    assert attention_mod.verify_block_swa_enabled() is True
    assert attention_mod.verify_block_tiered_enabled() is False

    monkeypatch.delenv("VLLM_NEURON_ERGO_VERIFY_BLOCK_SWA")
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_BLOCK_TIERED", "1")
    assert attention_mod.verify_block_swa_enabled() is False
    assert attention_mod.verify_block_tiered_enabled() is True


# ---------------------------------------------------------------------------
# 2. Optimization 2: Grouped-Block SWA Verify + Single-Pass KV Write Parity
# ---------------------------------------------------------------------------


def _run_swa_block_case(
    priors,
    sizes,
    *,
    padded_reqs,
    graph_rows,
    k,
    window=16,
    share_pad_row=False,
    seed=7,
):
    """Compare grouped-block SWA forward_decode against token-by-token reference."""
    g = torch.Generator().manual_seed(seed + 500)
    n_live = len(priors)
    # Keep s_prior = table_cols * BLOCK divisible by P_MAX (128) with headroom above max_pos + S
    min_slots = max(p + s for p, s in zip(priors, sizes)) + 16
    s_prior_slots = ((min_slots + 127) // 128) * 128
    table_cols = max(TABLE, s_prior_slots // BLOCK)
    table = torch.zeros(padded_reqs, table_cols, dtype=torch.int32)
    for b in range(n_live):
        table[b] = torch.arange(1 + b * table_cols, 1 + (b + 1) * table_cols)
    prior_kv = [
        (
            torch.randn(n, D, generator=g).to(torch.bfloat16),
            torch.randn(n, D, generator=g).to(torch.bfloat16),
        )
        for n in priors
    ]
    xs = [torch.randn(s, H, generator=g).to(torch.bfloat16) for s in sizes]
    drafts = [s - 1 for s in sizes]
    layout = dspark_rows.build_layout(
        drafts, padded_reqs, graph_rows, share_pad_row=share_pad_row
    )
    bl = dspark_rows.build_block_layout(layout, k)

    world = 1
    comm = _Comm(world)
    _local.group = _Group(comm, 0)
    wq, wk, wv, wo, qn, kn = _weights(seed, world)
    cfg = _config(world, window)
    rope = ergo_model.ErgoRotaryEmbedding(cfg)
    rope.materialize()

    def fresh():
        attn = ErgoAttention(cfg, layer_idx=0)
        assert attn.dcp_size == 1 and attn.sliding_window == window
        attn.qkv_proj_weight = torch.nn.Parameter(torch.cat([wq[0], wk, wv], 1).to(torch.bfloat16))
        attn.o_proj_weight = torch.nn.Parameter(wo[0].to(torch.bfloat16))
        attn.q_norm_weight = torch.nn.Parameter(qn.to(torch.bfloat16))
        attn.k_norm_weight = torch.nn.Parameter(kn.to(torch.bfloat16))
        nb = max(NUM_BLOCKS, 1 + n_live * table_cols)
        attn.k_cache = torch.zeros(nb, 1, BLOCK, D, dtype=torch.bfloat16)
        attn.v_cache = torch.zeros(nb, 1, BLOCK, D, dtype=torch.bfloat16)
        for b, n in enumerate(priors):
            kk, vv = prior_kv[b]
            slots = _slots(list(range(n)), [b] * n, table, 0, 1)
            attn._write_kv(kk, vv, slots, BLOCK)
        return attn

    # Reference: token-by-token decode
    ref = fresh()
    ref_rows = [[None] * s for s in sizes]
    for j in range(max(sizes)):
        live = [b for b in range(n_live) if j < sizes[b]]
        pos = [priors[b] + j for b in live]
        cos, sin = rope(torch.tensor(pos), torch.bfloat16)
        sub_table = table[live]
        slots = _slots(pos, list(range(len(live))), sub_table, 0, 1)
        md = _metadata(ref, slots, sub_table)
        out = ref.forward_decode(
            torch.stack([xs[b][j] for b in live]),
            torch.tensor(pos, dtype=torch.int32),
            (cos, sin),
            md,
        )
        for idx, b in enumerate(live):
            ref_rows[b][j] = out[idx]

    # Candidate: flat DSPARK_ROWS step with grouped-block SWA
    cand = fresh()
    write_block_calls = []
    orig_wb = cand._write_block_kv

    def _spy_wb(*a, **kw):
        write_block_calls.append(1)
        return orig_wb(*a, **kw)

    cand._write_block_kv = _spy_wb

    x_flat = torch.zeros(graph_rows, H, dtype=torch.bfloat16)
    pos_flat = torch.zeros(graph_rows, dtype=torch.int32)
    slot_flat = torch.full((graph_rows,), -1, dtype=torch.int64)
    row_to_ref = {}
    r_cursor = 0
    for b in range(n_live):
        for j in range(sizes[b]):
            r = r_cursor
            r_cursor += 1
            p = priors[b] + j
            x_flat[r] = xs[b][j]
            pos_flat[r] = p
            slot_flat[r] = _slots([p], [b], table, 0, 1)[0]
            row_to_ref[r] = ref_rows[b][j]

    cos_f, sin_f = rope(pos_flat.to(torch.long), torch.bfloat16)
    md = _metadata(cand, slot_flat, table)
    layer_md = md[cand.layer_name]
    layer_md["verify_row_req"] = torch.from_numpy(layout.row_req)
    layer_md["verify_block_src"] = torch.from_numpy(bl.block_src)
    layer_md["verify_block_valid"] = torch.from_numpy(bl.block_valid)
    layer_md["verify_block_dst"] = torch.from_numpy(bl.block_dst)
    if bl.num_blocks != padded_reqs:
        layer_md["verify_block_req"] = torch.from_numpy(bl.block_req)

    got = cand.forward_decode(x_flat, pos_flat, (cos_f, sin_f), md)
    max_err = max(
        (got[r].float() - expected.float()).abs().max().item()
        for r, expected in row_to_ref.items()
    )
    return max_err, cand.k_cache, ref.k_cache, cand.v_cache, ref.v_cache, len(write_block_calls), bl


@pytest.mark.parametrize("share_pad_row", [False, True])
def test_swa_single_pass_block_verify_exact_parity(per_thread_groups, monkeypatch, share_pad_row):
    """K=7 < block_s=8 -> single-pass SWA skips _write_block_kv and matches ref."""
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_BLOCK_ROWS", "1")
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_BLOCK_SWA", "1")

    max_err, ck, rk, cv, rv, wb_calls, bl = _run_swa_block_case(
        priors=[3, 19, 25, 11],  # includes wrapped positions > window=16
        sizes=[5, 8, 1, 4],      # ragged anchor+draft counts
        padded_reqs=8,
        graph_rows=32,
        k=7,
        window=16,
        share_pad_row=share_pad_row,
    )
    assert bl.num_blocks == 8
    assert wb_calls == 0, "Single-pass SWA must skip pre-write _write_block_kv"
    assert max_err < 1.5e-2, f"SWA single-pass output mismatch: {max_err}"
    # Live KV blocks (block 0 is the shared null/padding sink block)
    assert torch.equal(ck[1:], rk[1:]), "SWA single-pass live K cache must match reference bit-for-bit"
    assert torch.equal(cv[1:], rv[1:]), "SWA single-pass live V cache must match reference bit-for-bit"


def test_swa_multi_block_k8_falls_back_to_prewrite_and_matches(per_thread_groups, monkeypatch):
    """K=8 >= block_s=8 -> B > orig_B uses pre-write _write_block_kv and matches ref."""
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_BLOCK_ROWS", "1")
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_BLOCK_SWA", "1")

    max_err, ck, rk, cv, rv, wb_calls, bl = _run_swa_block_case(
        priors=[5, 22, 14],
        sizes=[9, 4, 9],         # two 9-token requests split across 2 blocks
        padded_reqs=4,
        graph_rows=32,
        k=8,
        window=16,
    )
    assert bl.num_blocks > 4
    assert wb_calls == 1, "Multi-block SWA (B > orig_B) must use pre-write _write_block_kv"
    assert max_err < 1.5e-2, f"SWA multi-block output mismatch: {max_err}"
    # _write_block_kv runs FP32 RoPE vs attention_decode BF16 RoPE (<= 1 BF16 ULP)
    assert torch.allclose(ck[1:].float(), rk[1:].float(), atol=2e-2, rtol=2e-2)
    assert torch.allclose(cv[1:].float(), rv[1:].float(), atol=2e-2, rtol=2e-2)


# ---------------------------------------------------------------------------
# 3. Optimization 3: Length-Stratified Multi-Width Tiered Global Verify
# ---------------------------------------------------------------------------


def test_tiered_profiles_and_selection_invariants():
    # B <= 8 (1 chunk) or ctx < 131072 has no tiered profiles (stays on uniform path)
    assert dspark_rows.tiered_profiles_for_bucket(1, 262144) == ()
    assert dspark_rows.tiered_profiles_for_bucket(8, 262144) == ()
    assert dspark_rows.tiered_profiles_for_bucket(16, 65536) == ()

    # B=16 (2 chunks), B=24 (3 chunks), B=32 (4 chunks) at 131K, 262K, and 512K
    for nb, n_chunks in ((16, 2), (24, 3), (32, 4)):
        for ctx in (131072, 262144, 524288):
            profs = dspark_rows.tiered_profiles_for_bucket(nb, ctx)
            assert len(profs) >= 2
            assert len(set(profs)) == len(profs), "Profiles must be unique"
            assert profs[-1] == (ctx,) * n_chunks, "Uniform fallback must be last"
            for p in profs:
                assert len(p) == n_chunks
                assert max(p) == ctx
                assert all(w <= ctx for w in p)

    # Tightest profile selection (zero-padding chunk 0 + narrow chunk 1 + full chunk 2)
    profs24 = dspark_rows.tiered_profiles_for_bucket(24, 262144)
    assert dspark_rows.select_tier_profile((0, 40000, 200000), profs24) == (0, 131072, 262144)
    assert dspark_rows.select_tier_profile((0, 0, 180000), profs24) == (0, 131072, 262144)
    assert dspark_rows.select_tier_profile((100000, 120000, 200000), profs24) == (
        131072,
        131072,
        262144,
    )
    assert dspark_rows.select_tier_profile((200000, 210000, 220000), profs24) == (
        262144,
        262144,
        262144,
    )


def test_tiered_layout_sort_bijection_and_cache_stability(monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_BLOCK_ROWS", "1")
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_BLOCK_TIERED", "1")
    monkeypatch.setenv("VLLM_NEURON_SPEC_PREP_CACHE", "1")
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS", "32,64,128")

    # 12 live requests on padded_reqs=16 (4 padding slots -> 0 len!)
    drafts = [4] * 12
    lay = dspark_rows.build_layout(drafts, padded_reqs=16, graph_rows=128)
    # Mix long (200K) first and short (20K) later, plus 4 padding slots (len=0)
    needed_a = [200000, 190000, 20000, 30000, 100000, 25000, 180000, 15000, 90000, 40000, 210000, 50000, 0, 0, 0, 0]
    needed_b = [x + (16 if x > 0 else 0) for x in needed_a]  # same coarse tiers!

    bl_a = dspark_rows.build_block_layout(lay, 7, slot_needed_lens=needed_a)
    bl_b = dspark_rows.build_block_layout(lay, 7, slot_needed_lens=needed_b)
    # Exact bijection: every live token maps to its exact request & position
    flat_valid = bl_a.block_valid.reshape(-1)
    assert int(flat_valid.sum()) == lay.live_rows
    for t in range(lay.live_rows):
        slot = int(bl_a.block_dst[t])
        assert flat_valid[slot] == 1.0
        assert int(bl_a.block_src[slot]) == t
        assert int(bl_a.block_req[slot // bl_a.block_s]) == int(lay.row_req[t])
    # First 4 blocks are the 0-length padding slots; chunk 0 max <= 65536
    assert bl_a.chunk_max_lens[0] <= 65536
    assert bl_a.chunk_max_lens[1] == 210000
    assert np.array_equal(bl_a.block_req, bl_b.block_req)

    # Runner warmup vs runtime metadata key parity across B=8 (no tier) and B=16 (tiered)
    runner = _FakeRunner(k=7)
    for padded_reqs, graph_rows, ctx in ((8, 64, 262144), (16, 128, 262144)):
        warm_lay = dspark_rows.build_layout([0] * padded_reqs, padded_reqs, graph_rows)
        live_lay = dspark_rows.build_layout([4] * (padded_reqs - 2), padded_reqs, graph_rows)
        profs = runner._rows_tiered_profiles(padded_reqs, graph_rows, ctx)
        warm_t = runner._rows_block_tensors(
            warm_lay,
            torch.device("cpu"),
            ctx_bucket=ctx,
            verify_chunk_widths=(profs[0] if profs else None),
        )
        runner._rows_step = live_lay
        live_lens = [10000] * (padded_reqs - 2) + [0, 0]
        live_t = runner._rows_block_tensors_for(
            graph_rows, torch.device("cpu"), group_id=0, ctx_bucket=ctx, slot_needed_lens=live_lens
        )
        assert set(warm_t.keys()) == set(live_t.keys())
        if padded_reqs == 8:
            assert "verify_chunk_widths" not in live_t
            assert "verify_tier_tag" not in live_t
        else:
            assert "verify_chunk_widths" in live_t
            assert "verify_tier_tag" in live_t
            # Distinct tensor shape per tier profile (survives portable guard filter / NEFF keys)
            tag_shapes = {
                runner._rows_block_tensors(
                    warm_lay,
                    torch.device("cpu"),
                    ctx_bucket=ctx,
                    verify_chunk_widths=p,
                )["verify_tier_tag"].shape
                for p in profs
            }
            assert len(tag_shapes) == len(profs)
            # Warmup and runtime emit the exact same verify_tier_tag shape for the same profile
            matched_warm = runner._rows_block_tensors(
                warm_lay,
                torch.device("cpu"),
                ctx_bucket=ctx,
                verify_chunk_widths=live_t["verify_chunk_widths"],
            )
            assert matched_warm["verify_tier_tag"].shape == live_t["verify_tier_tag"].shape
            # Cache hit on small length bump inside the same coarse tier!
            live_lens_2 = [10032] * (padded_reqs - 2) + [0, 0]
            live_t_2 = runner._rows_block_tensors_for(
                graph_rows, torch.device("cpu"), group_id=0, ctx_bucket=ctx, slot_needed_lens=live_lens_2
            )
            assert live_t_2 is live_t

    # Warmup variants include tiered profiles for B>=16 and not for B<=8
    seen_8: list[tuple[int, object]] = []
    seen_16: list[tuple[int, object]] = []
    runner._rows_run_variants(
        8,
        262144,
        262144,
        torch.device("cpu"),
        lambda kw: seen_8.append(kw),
        lambda *a, **kw: None,
    )
    runner._rows_run_variants(
        16,
        262144,
        262144,
        torch.device("cpu"),
        lambda kw: seen_16.append(kw),
        lambda *a, **kw: None,
    )
    assert seen_8 and all(w is None for w in seen_8)
    assert any(w is not None and w[0] == 0 for w in seen_16)


def test_tiered_global_dcp_skips_zero_chunk_and_matches_ref(per_thread_groups, monkeypatch):
    """Multi-rank DCP=4 end-to-end test with 2 chunks: chunk 0 all-padding (width=0, skipped!)
    and chunk 1 narrow-width live requests. Output & KV cache match token-by-token ref."""
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_BLOCK_ROWS", "1")
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_BLOCK_TIERED", "1")

    world = 4
    padded_reqs = 16  # 2 chunks of 8 blocks
    n_live = 6        # 6 live requests + 10 padding slots -> first chunk (8 blocks) is ALL padding!
    graph_rows = 64
    k = 7
    priors = [4, 12, 20, 8, 16, 24]
    sizes = [5, 7, 3, 8, 2, 6]
    table_cols = 8     # 8 * BLOCK(32) = 256 local slots (2 * P_MAX) * DCP(4) = 1024 global tokens
    narrow_width = 512 # 512 global tokens -> 128 local slots (1 * P_MAX) -> 4 blocks (half of 8!)

    g = torch.Generator().manual_seed(909)
    table = torch.zeros(padded_reqs, table_cols, dtype=torch.int32)
    for b in range(n_live):
        table[b] = torch.arange(1 + b * table_cols, 1 + (b + 1) * table_cols)
    prior_kv = [
        (
            torch.randn(n, D, generator=g).to(torch.bfloat16),
            torch.randn(n, D, generator=g).to(torch.bfloat16),
        )
        for n in priors
    ]
    xs = [torch.randn(s, H, generator=g).to(torch.bfloat16) for s in sizes]
    drafts = [s - 1 for s in sizes]
    layout = dspark_rows.build_layout(drafts, padded_reqs, graph_rows)
    # 6 live requests have positive lengths; 10 padding slots have 0 -> sorted first!
    slot_needed = [priors[b] + sizes[b] for b in range(n_live)] + [0] * (padded_reqs - n_live)
    bl = dspark_rows.build_block_layout(layout, k, slot_needed_lens=slot_needed)
    assert bl.chunk_max_lens[0] == 0, "Chunk 0 must hold only 0-length padding blocks"
    assert bl.chunk_max_lens[1] <= narrow_width

    comm, results, errors = _Comm(world), [None] * world, []

    def worker(rank):
        try:
            _local.group = _Group(comm, rank)
            wq, wk, wv, wo, qn, kn = _weights(42, world)
            cfg = _config(world, None)
            rope = ergo_model.ErgoRotaryEmbedding(cfg)
            rope.materialize()

            def fresh():
                attn = ErgoAttention(cfg, layer_idx=3)
                attn.qkv_proj_weight = torch.nn.Parameter(torch.cat([wq[rank], wk, wv], 1).to(torch.bfloat16))
                attn.o_proj_weight = torch.nn.Parameter(wo[rank].to(torch.bfloat16))
                attn.q_norm_weight = torch.nn.Parameter(qn.to(torch.bfloat16))
                attn.k_norm_weight = torch.nn.Parameter(kn.to(torch.bfloat16))
                nb = 1 + n_live * table_cols
                attn.k_cache = torch.zeros(nb, 1, BLOCK, D, dtype=torch.bfloat16)
                attn.v_cache = torch.zeros(nb, 1, BLOCK, D, dtype=torch.bfloat16)
                for b, n in enumerate(priors):
                    kk, vv = prior_kv[b]
                    attn._write_kv(kk, vv, _slots(range(n), [b] * n, table, rank, attn.dcp_size), BLOCK)
                return attn

            # Reference: token-by-token decode
            ref = fresh()
            ref_rows = [[None] * s for s in sizes]
            for j in range(max(sizes)):
                live = [b for b in range(n_live) if j < sizes[b]]
                pos = [priors[b] + j for b in live]
                cos, sin = rope(torch.tensor(pos), torch.bfloat16)
                sub_table = table[live]
                slots = _slots(pos, list(range(len(live))), sub_table, rank, ref.dcp_size)
                md = _metadata(ref, slots, sub_table)
                out = ref.forward_decode(
                    torch.stack([xs[b][j] for b in live]),
                    torch.tensor(pos, dtype=torch.int32),
                    (cos, sin),
                    md,
                )
                for idx, b in enumerate(live):
                    ref_rows[b][j] = out[idx]

            # Candidate: tiered grouped-block verify with chunk_widths=(0, narrow_width)
            cand = fresh()
            seen_table_widths = []
            orig_call = cand._attention_decode_call

            def _spy_call(x, cos_k, sin_k, block_table, *a, **kw):
                seen_table_widths.append(block_table.shape[1])
                return orig_call(x, cos_k, sin_k, block_table, *a, **kw)

            cand._attention_decode_call = _spy_call

            x_flat = torch.zeros(graph_rows, H, dtype=torch.bfloat16)
            pos_flat = torch.zeros(graph_rows, dtype=torch.int32)
            slot_flat = torch.full((graph_rows,), -1, dtype=torch.int64)
            row_to_ref = {}
            r_cursor = 0
            for b in range(n_live):
                for j in range(sizes[b]):
                    r = r_cursor
                    r_cursor += 1
                    p = priors[b] + j
                    x_flat[r] = xs[b][j]
                    pos_flat[r] = p
                    slot_flat[r] = _slots([p], [b], table, rank, cand.dcp_size)[0]
                    row_to_ref[r] = ref_rows[b][j]

            cos_f, sin_f = rope(pos_flat.to(torch.long), torch.bfloat16)
            md = _metadata(cand, slot_flat, table)
            layer_md = md[cand.layer_name]
            layer_md["verify_row_req"] = torch.from_numpy(layout.row_req)
            layer_md["verify_block_src"] = torch.from_numpy(bl.block_src)
            layer_md["verify_block_valid"] = torch.from_numpy(bl.block_valid)
            layer_md["verify_block_dst"] = torch.from_numpy(bl.block_dst)
            layer_md["verify_block_req"] = torch.from_numpy(bl.block_req)
            layer_md["verify_chunk_widths"] = (0, narrow_width)

            got = cand.forward_decode(x_flat, pos_flat, (cos_f, sin_f), md)
            max_err = max(
                (got[r].float() - expected.float()).abs().max().item()
                for r, expected in row_to_ref.items()
            )
            results[rank] = (
                max_err,
                seen_table_widths,
                torch.equal(cand.k_cache[1:], ref.k_cache[1:]),
                torch.equal(cand.v_cache[1:], ref.v_cache[1:]),
            )
        except BaseException as exc:
            errors.append((rank, exc))

    threads = [threading.Thread(target=worker, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors
    for rank, (max_err, widths, k_eq, v_eq) in enumerate(results):
        # Chunk 0 (width=0) was skipped -> ONLY 1 attention call, with narrowed table width=4!
        assert widths == [narrow_width // (world * BLOCK)], f"rank {rank}: {widths}"
        assert max_err < 1.5e-2, f"rank {rank} max_err={max_err}"
        assert k_eq and v_eq, f"rank {rank} KV cache mismatch"


# ---------------------------------------------------------------------------
# 4. Compile-cache fingerprint isolation for Batch 4 switches
# ---------------------------------------------------------------------------


def test_batch4_compile_cache_fingerprints(monkeypatch):
    for attr, value in (
        ("_collect_buckets", {}),
        ("_kv_cache_sizing", {}),
        ("_prefix_match_unit", None),
        ("_platform_target", "trn2"),
        ("_compiler_options", {}),
        ("_versions", {}),
        ("_neff_cache_dir", ""),
    ):
        monkeypatch.setattr(IC, attr, lambda *a, _v=value, **k: _v)

    spec = SimpleNamespace(method="dspark", num_speculative_tokens=7)
    cfg = SimpleNamespace(compute_hash=lambda: "h", speculative_config=spec)

    graph_flags = (
        "VLLM_NEURON_ERGO_VERIFY_BLOCK_SWA",
        "VLLM_NEURON_ERGO_VERIFY_BLOCK_TIERED",
        "VLLM_NEURON_ERGO_FP8_CTE_OPT",
    )
    host_flags = (
        "VLLM_NEURON_INTERLEAVE_ITL_GUARD",
        "VLLM_NEURON_INTERLEAVE_SUBCHUNK_TOKENS",
    )
    for k in graph_flags + host_flags:
        monkeypatch.delenv(k, raising=False)

    base = IC.compute_fingerprint(IC.build_fingerprint_inputs(cfg, None))
    # Each graph flag alters fingerprint ONLY when "1", not when "0"
    for flag in graph_flags:
        monkeypatch.setenv(flag, "0")
        assert IC.compute_fingerprint(IC.build_fingerprint_inputs(cfg, None)) == base
        monkeypatch.setenv(flag, "1")
        assert IC.compute_fingerprint(IC.build_fingerprint_inputs(cfg, None)) != base
        monkeypatch.delenv(flag)
    # Host-only scheduler flags NEVER alter compile-cache fingerprint
    for flag in host_flags:
        monkeypatch.setenv(flag, "1")
        assert IC.compute_fingerprint(IC.build_fingerprint_inputs(cfg, None)) == base
        monkeypatch.delenv(flag)


# ---------------------------------------------------------------------------
# 5. [NCC_EBIR026] regression: power-of-2 <= 128 gather chunking for
#    non-power-of-2 / >128 block_rows gathers (e.g. padded_reqs=24, K=8)
# ---------------------------------------------------------------------------


def test_pow2_gather_chunks_and_safe_index_select(monkeypatch):
    assert attention_mod._pow2_gather_chunks(0) == ()
    assert attention_mod._pow2_gather_chunks(216) == (128, 64, 16, 8)
    assert attention_mod._pow2_gather_chunks(248) == (128, 64, 32, 16, 8)
    assert attention_mod._pow2_gather_chunks(88) == (64, 16, 8)
    assert attention_mod._pow2_gather_chunks(120) == (64, 32, 16, 8)
    assert attention_mod._pow2_gather_chunks(27) == (16, 8, 2, 1)
    assert attention_mod._pow2_gather_chunks(31) == (16, 8, 4, 2, 1)
    assert attention_mod._pow2_gather_chunks(256) == (128, 128)

    for n in (1, 2, 4, 8, 16, 24, 27, 31, 32, 64, 88, 120, 128, 192, 216, 248, 256, 300):
        chunks = attention_mod._pow2_gather_chunks(n)
        assert sum(chunks) == n
        assert all(1 <= c <= 128 and (c & (c - 1)) == 0 for c in chunks)

    g = torch.Generator().manual_seed(123)
    x2d = torch.randn(64, 32, generator=g, dtype=torch.bfloat16)
    x1d = torch.arange(64, dtype=torch.int32)

    seen_lens: list[int] = []
    orig_is = torch.Tensor.index_select

    def _spy_index_select(self, dim, index):
        if dim == 0:
            seen_lens.append(int(index.shape[0]))
        return orig_is(self, dim, index)

    monkeypatch.setattr(torch.Tensor, "index_select", _spy_index_select)

    for n in (32, 64, 128, 216, 248, 256):
        seen_lens.clear()
        idx = torch.randint(0, 64, (n,), generator=g, dtype=torch.int64)
        got2d = attention_mod._safe_index_select_0(x2d, idx)
        got1d = attention_mod._safe_index_select_0(x1d, idx)
        assert torch.equal(got2d, orig_is(x2d, 0, idx))
        assert torch.equal(got1d, orig_is(x1d, 0, idx))
        assert all(1 <= m <= 128 and (m & (m - 1)) == 0 for m in seen_lens), seen_lens
        if n <= 128 and (n & (n - 1)) == 0:
            # Fast path: single unchanged index_select per tensor
            assert seen_lens == [n, n]


@pytest.mark.parametrize("graph_rows,expected_blocks", [(32, 27), (64, 31)])
def test_verify_block_rows_padded24_k8_no_unsafe_gather(
    per_thread_groups, monkeypatch, graph_rows, expected_blocks
):
    """Exact failing Trn2 shape: padded_reqs=24, K=8, share_pad_row=True -> 27/31 blocks
    (216/248 rows). Verifies every dim-0 index_select stays power-of-2 <= 128 and both
    SWA and global DCP outputs match reference."""
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_BLOCK_ROWS", "1")
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_BLOCK_SWA", "1")

    seen_lens: list[int] = []
    orig_is = torch.Tensor.index_select

    def _spy_index_select(self, dim, index):
        if dim == 0:
            seen_lens.append(int(index.shape[0]))
        return orig_is(self, dim, index)

    monkeypatch.setattr(torch.Tensor, "index_select", _spy_index_select)

    # SWA path with padded_reqs=24, K=8, share_pad_row=True.
    # Spy strictly around candidate forward_decode (not the reference token loop).
    priors = [4, 19, 9, 25]
    sizes = [9, 6, 9, 4] if graph_rows == 32 else [9, 9, 9, 9]
    orig_fd = ErgoAttention.forward_decode

    def _spied_fd(self, *args, **kwargs):
        if self.sliding_window is not None and len(args[0]) == graph_rows:
            seen_lens.clear()
        return orig_fd(self, *args, **kwargs)

    monkeypatch.setattr(ErgoAttention, "forward_decode", _spied_fd)
    max_err, ck, rk, cv, rv, wb_calls, bl = _run_swa_block_case(
        priors=priors,
        sizes=sizes,
        padded_reqs=24,
        graph_rows=graph_rows,
        k=8,
        window=16,
        share_pad_row=True,
    )
    assert bl.num_blocks == expected_blocks
    assert bl.block_src.shape[0] == expected_blocks * 8
    assert wb_calls == 1
    assert max_err < 1.5e-2, f"SWA padded24 K=8 mismatch: {max_err}"
    assert torch.allclose(ck[1:].float(), rk[1:].float(), atol=2e-2, rtol=2e-2)
    assert torch.allclose(cv[1:].float(), rv[1:].float(), atol=2e-2, rtol=2e-2)
    # Every dim-0 gather in forward_decode MUST be power-of-2 <= 128
    assert seen_lens, "Expected index_select calls during block_rows decode"
    unsafe = [m for m in seen_lens if m > 128 or (m & (m - 1)) != 0]
    assert not unsafe, f"Found unsafe dim-0 index_select lengths (NCC_EBIR026 risk): {unsafe}"
    # Confirm we actually executed the chunked 216/248-row gather (includes 128 and 64)
    assert 128 in seen_lens and 64 in seen_lens, seen_lens


def test_verify_block_rows_global_dcp_padded24_k8(per_thread_groups, monkeypatch):
    """Multi-rank DCP=4 global block_rows verify at padded_reqs=24, K=8, share_pad_row=True,
    graph_rows=32 (27 blocks = 216 rows -> chunks [8,8,8,2,1]): no unsafe gather & exact parity."""
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_BLOCK_ROWS", "1")
    monkeypatch.delenv("VLLM_NEURON_ERGO_VERIFY_BLOCK_TIERED", raising=False)

    world = 4
    padded_reqs = 24
    graph_rows = 32
    k = 8
    priors = [4, 15, 9, 20]
    sizes = [9, 6, 9, 4]
    n_live = len(priors)
    table_cols = 8  # 8 * 32 = 256 local slots

    g = torch.Generator().manual_seed(777)
    table = torch.zeros(padded_reqs, table_cols, dtype=torch.int32)
    for b in range(n_live):
        table[b] = torch.arange(1 + b * table_cols, 1 + (b + 1) * table_cols)
    prior_kv = [
        (
            torch.randn(n, D, generator=g).to(torch.bfloat16),
            torch.randn(n, D, generator=g).to(torch.bfloat16),
        )
        for n in priors
    ]
    xs = [torch.randn(s, H, generator=g).to(torch.bfloat16) for s in sizes]
    layout = dspark_rows.build_layout([s - 1 for s in sizes], padded_reqs, graph_rows, share_pad_row=True)
    bl = dspark_rows.build_block_layout(layout, k)
    assert bl.num_blocks == 27 and bl.block_src.shape[0] == 216

    comm, results, errors = _Comm(world), [None] * world, []

    def worker(rank):
        try:
            _local.group = _Group(comm, rank)
            wq, wk, wv, wo, qn, kn = _weights(77, world)
            cfg = _config(world, None)
            rope = ergo_model.ErgoRotaryEmbedding(cfg)
            rope.materialize()

            def fresh():
                attn = ErgoAttention(cfg, layer_idx=3)
                attn.qkv_proj_weight = torch.nn.Parameter(torch.cat([wq[rank], wk, wv], 1).to(torch.bfloat16))
                attn.o_proj_weight = torch.nn.Parameter(wo[rank].to(torch.bfloat16))
                attn.q_norm_weight = torch.nn.Parameter(qn.to(torch.bfloat16))
                attn.k_norm_weight = torch.nn.Parameter(kn.to(torch.bfloat16))
                nb = 1 + n_live * table_cols
                attn.k_cache = torch.zeros(nb, 1, BLOCK, D, dtype=torch.bfloat16)
                attn.v_cache = torch.zeros(nb, 1, BLOCK, D, dtype=torch.bfloat16)
                for b, n in enumerate(priors):
                    kk, vv = prior_kv[b]
                    attn._write_kv(kk, vv, _slots(range(n), [b] * n, table, rank, attn.dcp_size), BLOCK)
                return attn

            ref = fresh()
            ref_rows = [[None] * s for s in sizes]
            for j in range(max(sizes)):
                live = [b for b in range(n_live) if j < sizes[b]]
                pos = [priors[b] + j for b in live]
                cos, sin = rope(torch.tensor(pos), torch.bfloat16)
                sub_table = table[live]
                slots = _slots(pos, list(range(len(live))), sub_table, rank, ref.dcp_size)
                out = ref.forward_decode(
                    torch.stack([xs[b][j] for b in live]),
                    torch.tensor(pos, dtype=torch.int32),
                    (cos, sin),
                    _metadata(ref, slots, sub_table),
                )
                for idx, b in enumerate(live):
                    ref_rows[b][j] = out[idx]

            cand = fresh()
            x_flat = torch.zeros(graph_rows, H, dtype=torch.bfloat16)
            pos_flat = torch.zeros(graph_rows, dtype=torch.int32)
            slot_flat = torch.full((graph_rows,), -1, dtype=torch.int64)
            row_to_ref = {}
            r_cursor = 0
            for b in range(n_live):
                for j in range(sizes[b]):
                    r = r_cursor
                    r_cursor += 1
                    p = priors[b] + j
                    x_flat[r] = xs[b][j]
                    pos_flat[r] = p
                    slot_flat[r] = _slots([p], [b], table, rank, cand.dcp_size)[0]
                    row_to_ref[r] = ref_rows[b][j]

            cos_f, sin_f = rope(pos_flat.to(torch.long), torch.bfloat16)
            md = _metadata(cand, slot_flat, table)
            lmd = md[cand.layer_name]
            lmd["verify_row_req"] = torch.from_numpy(layout.row_req)
            lmd["verify_block_src"] = torch.from_numpy(bl.block_src)
            lmd["verify_block_valid"] = torch.from_numpy(bl.block_valid)
            lmd["verify_block_dst"] = torch.from_numpy(bl.block_dst)
            lmd["verify_block_req"] = torch.from_numpy(bl.block_req)

            got = cand.forward_decode(x_flat, pos_flat, (cos_f, sin_f), md)
            max_err = max(
                (got[r].float() - expected.float()).abs().max().item()
                for r, expected in row_to_ref.items()
            )
            results[rank] = (
                max_err,
                torch.equal(cand.k_cache[1:], ref.k_cache[1:]),
                torch.equal(cand.v_cache[1:], ref.v_cache[1:]),
            )
        except BaseException as exc:
            errors.append((rank, exc))

    threads = [threading.Thread(target=worker, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors
    for rank, (max_err, k_eq, v_eq) in enumerate(results):
        assert max_err < 1.5e-2, f"rank {rank} max_err={max_err}"
        assert k_eq and v_eq, f"rank {rank} KV cache mismatch"
