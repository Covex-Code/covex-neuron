# SPDX-License-Identifier: Apache-2.0
"""Unit and cross-feature integration tests for:
- VLLM_NEURON_DSPARK_ROWS_SHARE_PAD=1 (shared tail padding row)
- VLLM_NEURON_DSPARK_CONFIDENCE_ADAPTIVE=1 (DSpark confidence head + CoRe-Draft planner)
- Seamless end-to-end composition with upstream PR #55 (VLLM_NEURON_ERGO_VERIFY_BLOCK_ROWS=1),
  PR #41 (inductor cache switch fingerprinting), and DSpark ring writes.
"""

from __future__ import annotations

import itertools
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.v1.outputs import ModelRunnerOutput

from vllm_neuron import envs
from vllm_neuron.model.qwen3 import dspark_model
from vllm_neuron.vllm import inductor_cache
from vllm_neuron.vllm.spec_decode import dspark_rows
from vllm_neuron.vllm.worker.dspark_rows_runner import DSparkRowsRunnerMixin


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_tiny_dspark_model(
    monkeypatch,
    *,
    confidence_adaptive: bool = False,
    return_logits: bool = False,
    include_conf_weights: bool = True,
    conf_weight_dtype: torch.dtype = torch.float32,
):
    """Build a small single-rank CPU DSparkQwen3ForCausalLM without needing disk safetensors."""
    monkeypatch.setenv("VLLM_NEURON_DSPARK_CONFIDENCE_ADAPTIVE", "1" if confidence_adaptive else "0")
    monkeypatch.setenv("VLLM_NEURON_DSPARK_RING_KERNEL", "0")
    monkeypatch.setenv("VLLM_NEURON_DSPARK_GROUP_RING", "0")

    class _FakeTP:
        world_size = 1
        rank_in_group = 0
        device_group = None

        def all_reduce(self, x):
            return x

    fake_tp = _FakeTP()
    monkeypatch.setattr("vllm.distributed.parallel_state._TP", fake_tp)
    monkeypatch.setattr(dspark_model, "get_tp_group", lambda: fake_tp)
    monkeypatch.setattr("vllm_neuron.model.qwen3.dflash_model.get_tp_group", lambda: fake_tp)
    monkeypatch.setattr("vllm_neuron.model.qwen3.model.get_tp_group", lambda: fake_tp)
    monkeypatch.setattr(dspark_model, "try_get_rank_in_group_tensor", lambda _g: None)

    H, R, V, K = 32, 16, 64, 4
    hf_cfg = {
        "hidden_size": H,
        "unpadded_hidden_size": H,
        "intermediate_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "vocab_size": V,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "max_position_embeddings": 512,
        "torch_dtype": torch.bfloat16,
        "dflash_config": {"target_layer_ids": [0, 1], "block_size": K + 1, "mask_token_id": 0},
        "sliding_window": 64,
        "markov_rank": R,
        "num_speculative_tokens": K,
    }
    nc = SimpleNamespace(
        on_device_sampling_config=None,
        debug_logits_dir="/tmp/dbg" if return_logits else None,
        max_num_seqs=8,
    )
    cfg = dspark_model.DSparkConfig.from_configs(hf_cfg, nc)
    cfg.dspark_ring_slots = 4
    model = dspark_model.DSparkQwen3ForCausalLM(cfg, start_layer_idx=0)
    model.num_speculative_tokens = K

    torch.manual_seed(42)
    sd = {}
    for param_name in model.checkpoint_mappings().keys():
        if param_name.startswith("confidence_head_proj.") and not include_conf_weights:
            continue
        p = dict(model.named_parameters())[param_name]
        dtype = conf_weight_dtype if param_name.startswith("confidence_head_proj.") else torch.bfloat16
        sd[param_name] = torch.randn(p.shape, dtype=dtype) * 0.2

    res = SimpleNamespace(state_dict=sd, unexpected_keys=[])
    model.assign_checkpoint(res, torch.device("cpu"))
    with torch.no_grad():
        model.model.embed_tokens.weight.copy_(torch.randn_like(model.model.embed_tokens.weight) * 0.1)
        model.lm_head.weight.copy_(torch.randn_like(model.lm_head.weight) * 0.1)
    model.model.allocate_ring(torch.device("cpu"))
    return model


class _StubRunner(DSparkRowsRunnerMixin):
    def __init__(self, k=7, graphs="32,64,128", buckets=(1, 2, 4, 8, 16, 24, 32)):
        self.speculative_config = SimpleNamespace(method="dspark", num_speculative_tokens=k)
        self.neuron_config = SimpleNamespace(num_seqs_buckets=list(buckets))
        self._graphs_str = graphs
        self.input_batch = SimpleNamespace(
            block_table=SimpleNamespace(
                block_tables=[SimpleNamespace(slot_mapping=SimpleNamespace(np=np.arange(256, dtype=np.int64)))]
            )
        )


# ---------------------------------------------------------------------------
# 1. Default-OFF invariants
# ---------------------------------------------------------------------------


def test_default_off_flags_and_behavior(monkeypatch):
    for var in (
        "VLLM_NEURON_DSPARK_ROWS_SHARE_PAD",
        "VLLM_NEURON_DSPARK_CONFIDENCE_ADAPTIVE",
        "VLLM_NEURON_DSPARK_CONF_MIN_PROB",
        "VLLM_NEURON_ERGO_VERIFY_BLOCK_ROWS",
    ):
        monkeypatch.delenv(var, raising=False)

    assert not envs.VLLM_NEURON_DSPARK_ROWS_SHARE_PAD
    assert not envs.VLLM_NEURON_DSPARK_CONFIDENCE_ADAPTIVE
    assert envs.VLLM_NEURON_DSPARK_CONF_MIN_PROB == pytest.approx(0.15)
    assert dspark_rows.is_share_pad_enabled() is False
    assert dspark_rows.is_confidence_adaptive_enabled() is False
    assert dspark_rows.confidence_min_prob() == pytest.approx(0.15)

    p = dspark_rows.plan_step([7] * 9, 7, (32, 64, 128), (1, 2, 4, 8, 24))
    assert p is not None
    assert p.graph_rows == 128
    assert p.padded_reqs == 24
    assert p.drafts == (7,) * 9

    lay = dspark_rows.build_layout([2, 0, 1], 4, 12)
    assert lay.share_pad_row is False
    assert lay.target.shape == (8,)
    assert lay.bonus.tolist() == [2, 3, 5, 6]


# ---------------------------------------------------------------------------
# 2. Confidence head inside DSparkQwen3ForCausalLM
# ---------------------------------------------------------------------------


def test_dspark_model_confidence_head_off_returns_two_tuple(monkeypatch):
    model = _make_tiny_dspark_model(monkeypatch, confidence_adaptive=False)
    assert model.confidence_head_proj is None
    B, K, C = 2, 4, 6
    out = model(
        target_positions=torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.long),
        target_hidden_states=torch.randn(C, 64, dtype=torch.bfloat16),
        last_token_indices=torch.tensor([2, 5], dtype=torch.long),
        attn_metadata={},
        raw_sampled_token_ids=torch.tensor([[1, 2, -1, -1, -1], [3, -1, -1, -1, -1]], dtype=torch.int32),
        prev_sampled_token_ids=torch.zeros(B, K + 1, dtype=torch.int32),
        prev_num_draft_tokens=torch.full((B,), K, dtype=torch.int32),
        req_indices_per_token=torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.long),
        cur_num_draft_tokens=torch.tensor([2, 2], dtype=torch.int32),
        ring_slots=torch.tensor([0, 1], dtype=torch.int32),
    )
    assert len(out) == 2
    assert out[0].shape == (B, K + 1)
    assert out[1].shape == (B, K)


@pytest.mark.parametrize("return_logits", [False, True])
def test_dspark_model_confidence_head_matches_reference(monkeypatch, return_logits):
    model = _make_tiny_dspark_model(
        monkeypatch,
        confidence_adaptive=True,
        return_logits=return_logits,
        include_conf_weights=True,
        conf_weight_dtype=torch.float32,
    )
    assert model.confidence_head_proj is not None
    assert model.confidence_head_proj.weight.dtype == torch.bfloat16

    B, K, C = 2, 4, 6
    out = model(
        target_positions=torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.long),
        target_hidden_states=torch.randn(C, 64, dtype=torch.bfloat16),
        last_token_indices=torch.tensor([2, 5], dtype=torch.long),
        attn_metadata={},
        raw_sampled_token_ids=torch.tensor([[5, 6, -1, -1, -1], [7, -1, -1, -1, -1]], dtype=torch.int32),
        prev_sampled_token_ids=torch.zeros(B, K + 1, dtype=torch.int32),
        prev_num_draft_tokens=torch.full((B,), K, dtype=torch.int32),
        req_indices_per_token=torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.long),
        cur_num_draft_tokens=torch.tensor([2, 2], dtype=torch.int32),
        ring_slots=torch.tensor([0, 1], dtype=torch.int32),
    )
    assert len(out) == (4 if return_logits else 3)
    draft_and_bonus, drafts, conf_probs = out[0], out[1], out[-1]
    assert conf_probs.shape == (B, K)
    assert conf_probs.dtype == torch.float16
    assert torch.all((conf_probs > 0.0) & (conf_probs < 1.0))
    assert not torch.allclose(conf_probs, torch.full_like(conf_probs, 0.5))
    assert torch.equal(draft_and_bonus[:, 1:], drafts)


def test_dspark_model_confidence_head_missing_weights_fallback(monkeypatch):
    model = _make_tiny_dspark_model(
        monkeypatch,
        confidence_adaptive=True,
        include_conf_weights=False,
    )
    assert model.confidence_head_proj is not None
    assert model._confidence_head_loaded is False
    assert torch.count_nonzero(model.confidence_head_proj.weight) == 0
    # Neutral ~0.80 prior (NOT 0.50 which hard-caps drafts to <= 2 under min_prob=0.15).
    assert float(model.confidence_head_proj.bias.float().item()) > 1.0

    B, K, C = 2, 4, 6
    out = model(
        target_positions=torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.long),
        target_hidden_states=torch.randn(C, 64, dtype=torch.bfloat16),
        last_token_indices=torch.tensor([2, 5], dtype=torch.long),
        attn_metadata={},
        raw_sampled_token_ids=torch.tensor([[5, 6, -1, -1, -1], [7, -1, -1, -1, -1]], dtype=torch.int32),
        prev_sampled_token_ids=torch.zeros(B, K + 1, dtype=torch.int32),
        prev_num_draft_tokens=torch.full((B,), K, dtype=torch.int32),
        req_indices_per_token=torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.long),
        cur_num_draft_tokens=torch.tensor([2, 2], dtype=torch.int32),
        ring_slots=torch.tensor([0, 1], dtype=torch.int32),
    )
    conf_probs = out[-1]
    assert conf_probs.shape == (B, K)
    assert torch.allclose(conf_probs.float(), torch.full((B, K), 0.80), atol=2e-2)


# ---------------------------------------------------------------------------
# 3. Shared padding row (VLLM_NEURON_DSPARK_ROWS_SHARE_PAD=1)
# ---------------------------------------------------------------------------


def test_share_pad_row_reclaims_padding_budget_at_c24():
    graphs = (32, 64)
    buckets = (1, 2, 4, 8, 24)
    p_off = dspark_rows.plan_step([7] * 9, 7, graphs, buckets, share_pad_row=False)
    p_on = dspark_rows.plan_step([7] * 9, 7, graphs, buckets, share_pad_row=True)
    assert p_off is not None and p_on is not None
    assert p_off.padded_reqs == 24 and p_on.padded_reqs == 24
    assert p_off.graph_rows == 64 and p_on.graph_rows == 64
    assert sum(p_off.drafts) == 40
    assert sum(p_on.drafts) == 54  # +14 reclaimed draft rows
    assert p_on.drafts == (6,) * 9

    p_off16 = dspark_rows.plan_step([7] * 9, 7, graphs, (1, 2, 4, 8, 16, 24, 32), share_pad_row=False)
    p_on16 = dspark_rows.plan_step([7] * 9, 7, graphs, (1, 2, 4, 8, 16, 24, 32), share_pad_row=True)
    assert p_off16 is not None and p_on16 is not None
    assert sum(p_off16.drafts) == 48 and sum(p_on16.drafts) == 54


def test_share_pad_row_static_target_shape_and_draft_source_safety():
    for n in (1, 5, 9, 16, 23, 24):
        free = 64 - n - (1 if n < 24 else 0)
        drafts = [min(7, free // n)] * n
        if sum(drafts) == 0:
            drafts[0] = min(7, free)
        lay = dspark_rows.build_layout(drafts, 24, 64, share_pad_row=True)
        assert lay.target.shape == (63,)
        assert int(lay.cu_sampled.max()) <= 64
        if n < 24:
            assert all(int(lay.bonus[p]) == 63 for p in range(n, 24))
            assert all(int(lay.row_req[r]) == 23 for r in range(lay.live_rows, 64))
        src = lay.draft_source_indices(7)
        assert src.shape == (64,)
        assert int(src.max()) < 24 * 8


def test_share_pad_row_with_dspark_ring_write_no_pollution(monkeypatch):
    model = _make_tiny_dspark_model(monkeypatch, confidence_adaptive=False)
    lay = dspark_rows.build_layout([4, 4], 4, 12, share_pad_row=True)
    assert lay.live_rows == 10
    assert lay.bonus.tolist() == [4, 9, 11, 11]

    positions = torch.tensor([10, 11, 12, 13, 14, 20, 21, 22, 23, 24, 0, 0], dtype=torch.long)
    hidden = torch.randn(12, 64, dtype=torch.bfloat16)
    raw_sampled = torch.tensor(
        [
            [1, 2, 3, -1, -1],
            [4, 5, -1, -1, -1],
            [-1, -1, -1, -1, -1],
            [-1, -1, -1, -1, -1],
        ],
        dtype=torch.int32,
    )
    slots = torch.tensor([0, 1, model.model.scratch_slot, model.model.scratch_slot], dtype=torch.int32)
    model(
        target_positions=positions,
        target_hidden_states=hidden,
        last_token_indices=torch.from_numpy(lay.bonus),
        attn_metadata={},
        raw_sampled_token_ids=raw_sampled,
        prev_sampled_token_ids=torch.zeros(4, 5, dtype=torch.int32),
        prev_num_draft_tokens=torch.full((4,), 4, dtype=torch.int32),
        req_indices_per_token=torch.from_numpy(lay.row_req.astype(np.int64)),
        cur_num_draft_tokens=torch.from_numpy(lay.num_draft.astype(np.int32)),
        ring_slots=slots,
    )
    rp0 = set(model.model.ring_pos[0].tolist())
    rp1 = set(model.model.ring_pos[1].tolist())
    assert 0 not in rp0 and 0 not in rp1
    assert {10, 11, 12}.issubset(rp0)
    assert {20, 21}.issubset(rp1)


# ---------------------------------------------------------------------------
# 4. Confidence-adaptive planner (CoRe-Draft)
# ---------------------------------------------------------------------------


def test_allocate_confidence_rows_matches_bruteforce_optimum():
    rng = np.random.default_rng(123)
    for _ in range(25):
        n = 4
        caps = [int(x) for x in rng.integers(1, 6, size=n)]
        confs = [rng.uniform(0.2, 0.98, size=c).tolist() for c in caps]
        survs = [dspark_rows.survival_probs(c, cf) for c, cf in zip(caps, confs)]
        weights = rng.uniform(1.0, 2.0, size=n).tolist()
        free = int(rng.integers(1, sum(caps) + 1))

        got = dspark_rows.allocate_confidence_rows(caps, survs, free, weights)
        got_val = sum(weights[i] * sum(survs[i][: got[i]]) for i in range(n))

        best_val = -1.0
        for cand in itertools.product(*(range(c + 1) for c in caps)):
            if sum(cand) <= free:
                val = sum(weights[i] * sum(survs[i][: cand[i]]) for i in range(n))
                if val > best_val:
                    best_val = val
        assert got_val == pytest.approx(best_val, abs=1e-9)


def test_confidence_planner_prioritizes_high_conf_and_itl_weight():
    buckets = (1, 2, 4, 8, 16)
    confs = [[0.95] * 7] * 4 + [[0.45] * 7] * 4
    plan = dspark_rows.plan_step_confidence([7] * 8, confs, 7, (32,), buckets, min_prob=0.15)
    assert plan is not None
    assert sum(plan.drafts[:4]) > sum(plan.drafts[4:])
    assert min(plan.drafts[:4]) >= max(plan.drafts[4:])

    eq_confs = [[0.85] * 7] * 8
    plan_w = dspark_rows.plan_step_confidence(
        [7] * 8,
        eq_confs,
        7,
        (32,),
        buckets,
        itl_weights=[1.6, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        min_prob=0.15,
    )
    assert plan_w is not None
    assert plan_w.drafts[0] > plan_w.drafts[7]


def test_confidence_planner_downshifts_graph_and_falls_back_to_plain():
    graphs = (32, 64, 128)
    buckets = (1, 2, 4, 8, 16, 24, 32)
    confs = [[0.95] * 7] * 2 + [[0.30] * 7] * 6
    plan_up = dspark_rows.plan_step([7] * 8, 7, graphs, buckets)
    plan_cf = dspark_rows.plan_step_confidence([7] * 8, confs, 7, graphs, buckets, min_prob=0.15)
    assert plan_up is not None and plan_up.graph_rows == 64
    assert plan_cf is not None and plan_cf.graph_rows == 32
    assert plan_cf.drafts == (7, 7, 1, 1, 1, 1, 1, 1)

    assert (
        dspark_rows.plan_step_confidence([7] * 8, [[0.08] * 7] * 8, 7, graphs, buckets, min_prob=0.15)
        is None
    )

    plan_noisy = dspark_rows.plan_step_confidence(
        [7] * 8,
        confs,
        7,
        graphs,
        buckets,
        graph_costs={32: 0.200, 64: 0.150, 128: 0.100},
        min_prob=0.15,
    )
    assert plan_noisy is not None
    assert plan_noisy.graph_rows == 32


# ---------------------------------------------------------------------------
# 5. Upstream PR #55 (VERIFY_BLOCK_ROWS=1) x SHARE_PAD=1 x CONFIDENCE_ADAPTIVE=1
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("verify_block_rows", [False, True])
@pytest.mark.parametrize("share_pad", [False, True])
def test_full_composition_with_upstream_pr55_verify_block_rows(
    monkeypatch, verify_block_rows, share_pad
):
    """Exhaustively test planner + runner + PR #55 build_block_layout across n=1..24."""
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS", "32,64,128")
    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_BLOCK_ROWS", "1" if verify_block_rows else "0")
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS_SHARE_PAD", "1" if share_pad else "0")
    monkeypatch.setenv("VLLM_NEURON_DSPARK_CONFIDENCE_ADAPTIVE", "1")
    monkeypatch.setenv("VLLM_NEURON_SPEC_PREP_CACHE", "1")

    graphs = (32, 64, 128)
    buckets = (1, 2, 4, 8, 16, 24, 32)
    reachable = set(dspark_rows.reachable_graphs(7, graphs, buckets, 32, share_pad_row=share_pad))
    runner = _StubRunner(k=7, graphs="32,64,128", buckets=buckets)

    rng = np.random.default_rng(777)
    for n in range(1, 25):
        confs = [rng.uniform(0.35, 0.96, size=7).tolist() for _ in range(n)]
        weights = rng.uniform(1.0, 1.5, size=n).tolist()
        plan = dspark_rows.plan_step_confidence(
            [7] * n,
            confs,
            7,
            graphs,
            buckets,
            itl_weights=weights,
            min_prob=0.15,
            share_pad_row=share_pad,
        )
        assert plan is not None
        assert (plan.padded_reqs, plan.graph_rows) in reachable

        actual_tokens = np.array([d + 1 for d in plan.drafts], dtype=np.int64)
        layout = runner._rows_plan_step(
            actual_tokens,
            plan.padded_reqs,
            has_spec_tokens=True,
            padded_or_packed=False,
        )
        assert layout is not None
        assert layout.graph_rows == plan.graph_rows
        expected_target_len = layout.graph_rows - 1 if share_pad else layout.graph_rows - layout.padded_reqs
        assert layout.target.shape == (expected_target_len,)

        # Warmup layout for the exact same (padded_reqs, graph_rows) must match static shapes!
        warmup_layout = dspark_rows.build_layout(
            [0] * plan.padded_reqs, plan.padded_reqs, plan.graph_rows, share_pad_row=share_pad
        )
        assert warmup_layout.target.shape == layout.target.shape

        # Exercise PR #55 grouped-block verify tensors and exact gather->scatter round-trip!
        bt = runner._rows_block_tensors_for(layout.graph_rows, torch.device("cpu"), group_id=0)
        if not verify_block_rows:
            assert bt is None
        else:
            assert bt is not None
            wt = runner._rows_block_tensors(warmup_layout, torch.device("cpu"))
            # Static shape match with warmup (zero recompilation!)
            assert set(bt.keys()) == set(wt.keys())
            for key in bt:
                assert bt[key].shape == wt[key].shape

            # Exact gather -> scatter round-trip on every live row
            src = bt["verify_block_src"]
            valid = bt["verify_block_valid"]
            dst = bt["verify_block_dst"]
            row_ids = torch.arange(layout.graph_rows, dtype=torch.float32)
            gathered = row_ids.index_select(0, src) * valid.reshape(-1)
            scattered = gathered.index_select(0, dst)
            assert torch.equal(scattered[: layout.live_rows], row_ids[: layout.live_rows])
            # Every padding row scatters from a masked zero lane
            if layout.live_rows < layout.graph_rows:
                assert torch.all(scattered[layout.live_rows :] == 0.0)
            # Live valid count equals layout.live_rows exactly
            assert int(valid.sum().item()) == layout.live_rows

        inp = torch.arange(layout.live_rows, dtype=torch.int32)
        pos = torch.arange(layout.live_rows, dtype=torch.long)
        md = runner._rows_spec_metadata(layout, inp)
        assert md.draft_token_ids.shape == (expected_target_len,)
        out_ids, out_pos, _ = runner._rows_pad_inputs(layout, inp, pos, None)
        assert out_ids.shape == (layout.graph_rows,)
        assert out_pos.shape == (layout.graph_rows,)
        assert runner._rows_pad_slot_mapping(layout, 9999) == layout.graph_rows
        assert runner._rows_draft_src_for(layout, torch.device("cpu")).shape == (layout.graph_rows,)
        assert len(runner._rows_spec_device_tensors(layout, torch.device("cpu"))) == 5


def test_pr55_build_block_layout_with_share_pad_k15_multiblock():
    """Verify multi-block-per-request (k=15, block_s=8) works with share_pad_row=True without overflow."""
    # n=3 live reqs inside padded=16 on graph_rows=32 with k=15: each live req takes 9 drafts (10 rows -> 2 blocks)
    # live=30 + 1 shared pad row = 31 <= 32!
    lay = dspark_rows.build_layout([9, 9, 9], padded_reqs=16, graph_rows=32, share_pad_row=True)
    bl = dspark_rows.build_block_layout(lay, k=15)
    assert bl.block_s == 8
    assert bl.num_blocks >= 3 * 2 + 13
    assert int(bl.block_valid.sum()) == 30
    row_ids = np.arange(32, dtype=np.float32)
    gathered = row_ids[bl.block_src] * bl.block_valid.reshape(-1)
    scattered = gathered[bl.block_dst]
    assert np.array_equal(scattered[:30], row_ids[:30])
    assert np.all(scattered[30:] == 0.0)


def test_pr55_ergo_attention_dcp4_exact_parity_with_share_pad_and_confidence(monkeypatch):
    """End-to-end 4-rank DCP numerical equivalence: PR #55 VERIFY_BLOCK_ROWS=1 + SHARE_PAD=1 +
    ragged confidence-adaptive drafts ([6, 4, 2] -> 15 live rows + 1 shared pad row inside
    padded=8, graph_rows=16 — impossible without SHARE_PAD=1!) must match token-by-token decode."""
    import pathlib
    import sys
    import threading

    ergo_unit_dir = str(
        pathlib.Path(__file__).resolve().parents[3] / "contrib/models/ergo/test/unit"
    )
    if ergo_unit_dir not in sys.path:
        sys.path.insert(0, ergo_unit_dir)

    import vllm.distributed.parallel_state as ps
    import ergo_neuron.attention as attention_mod
    import ergo_neuron.model as ergo_model
    from ergo_neuron.model import ErgoAttention
    from test_dspark_verify_rows import (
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
    )

    monkeypatch.setenv("VLLM_NEURON_ERGO_VERIFY_BLOCK_ROWS", "1")
    monkeypatch.setattr(attention_mod, "verify_block_rows_enabled", lambda: True)
    monkeypatch.setattr(ergo_model, "get_tp_group", lambda: _local.group)
    monkeypatch.setattr(attention_mod, "get_tp_group", lambda: _local.group)
    monkeypatch.setattr(ps, "get_dcp_group", lambda: _local.group)

    world = 4
    priors = [9, 17, 5]
    sizes = [7, 5, 3]  # drafts = [6, 4, 2] -> 15 live rows + 1 shared pad = 16 on padded=8!
    drafts = [s - 1 for s in sizes]
    padded_reqs, graph_rows, k = 8, 16, 7

    layout = dspark_rows.build_layout(drafts, padded_reqs, graph_rows, share_pad_row=True)
    assert layout.live_rows == 15
    bl = dspark_rows.build_block_layout(layout, k)
    assert (bl.num_blocks, bl.block_s) == (8, 8)
    assert int(bl.block_valid.sum()) == 15

    g = torch.Generator().manual_seed(2026)
    table = torch.zeros(padded_reqs, TABLE, dtype=torch.int32)
    for b in range(len(priors)):
        table[b] = torch.arange(1 + b * TABLE, 1 + (b + 1) * TABLE)
    prior_kv = [
        (torch.randn(n, D, generator=g).to(torch.bfloat16), torch.randn(n, D, generator=g).to(torch.bfloat16))
        for n in priors
    ]
    xs = [torch.randn(s, H, generator=g).to(torch.bfloat16) for s in sizes]

    comm, results, errors = _Comm(world), [None] * world, []

    def worker(rank):
        try:
            _local.group = _Group(comm, rank)
            wq, wk, wv, wo, qn, kn = _weights(2026, world)
            rope = ergo_model.ErgoRotaryEmbedding(_config(world, None))
            rope.materialize()

            def fresh():
                attn = ErgoAttention(_config(world, None), layer_idx=3)
                attn.qkv_proj_weight = torch.nn.Parameter(torch.cat([wq[rank], wk, wv], 1).to(torch.bfloat16))
                attn.o_proj_weight = torch.nn.Parameter(wo[rank].to(torch.bfloat16))
                attn.q_norm_weight = torch.nn.Parameter(qn.to(torch.bfloat16))
                attn.k_norm_weight = torch.nn.Parameter(kn.to(torch.bfloat16))
                nb = max(NUM_BLOCKS, 1 + len(priors) * TABLE)
                attn.k_cache = torch.zeros(nb, 1, BLOCK, D, dtype=torch.bfloat16)
                attn.v_cache = torch.zeros(nb, 1, BLOCK, D, dtype=torch.bfloat16)
                for b, n in enumerate(priors):
                    kk, vv = prior_kv[b]
                    attn._write_kv(kk, vv, _slots(range(n), [b] * n, table, rank, attn.dcp_size), BLOCK)
                return attn

            # Reference: token-by-token decode
            ref = fresh()
            ref_flat = []
            ref_rows = [[None] * s for s in sizes]
            for j in range(max(sizes)):
                live = [b for b in range(len(priors)) if j < sizes[b]]
                pos = [priors[b] + j for b in live]
                cos, sin = rope(torch.tensor(pos), torch.bfloat16)
                sub_table = table[live]
                slots = _slots(pos, list(range(len(live))), sub_table, rank, ref.dcp_size)
                md = _metadata(ref, slots, sub_table)
                out = ref.forward_decode(
                    torch.stack([xs[b][j] for b in live]), torch.tensor(pos, dtype=torch.int32), (cos, sin), md
                )
                for idx, b in enumerate(live):
                    ref_rows[b][j] = out[idx]
            for b in range(len(priors)):
                ref_flat.extend(ref_rows[b])
            ref_tensor = torch.stack(ref_flat, dim=0)

            # Candidate: PR #55 VERIFY_BLOCK_ROWS=1 + SHARE_PAD=1
            cand = fresh()
            pos_list, flat_x = [], []
            for b in range(len(priors)):
                for j in range(sizes[b]):
                    pos_list.append(priors[b] + j)
                    flat_x.append(xs[b][j])
            pos_list.append(0)  # single shared tail pad row
            flat_x.append(torch.zeros(H, dtype=torch.bfloat16))

            pos_t = torch.tensor(pos_list, dtype=torch.int32)
            x_t = torch.stack(flat_x, dim=0)
            cos, sin = rope(pos_t.long(), torch.bfloat16)
            live_slots = _slots(pos_list[:15], layout.row_req[:15].tolist(), table, rank, cand.dcp_size)
            all_slots = torch.cat([live_slots, torch.zeros(1, dtype=torch.int32)])
            md = _metadata(cand, all_slots, table)
            layer_md = md[f"layers.{cand.layer_idx}.self_attn"]
            layer_md["verify_row_req"] = torch.from_numpy(layout.row_req.astype(np.int64))
            valid_mask = torch.zeros(graph_rows, dtype=torch.bool)
            valid_mask[:15] = True
            layer_md["verify_row_valid_mask"] = valid_mask
            layer_md["verify_block_src"] = torch.from_numpy(bl.block_src)
            layer_md["verify_block_valid"] = torch.from_numpy(bl.block_valid)
            layer_md["verify_block_dst"] = torch.from_numpy(bl.block_dst)

            cand_out = cand.forward_decode(x_t, pos_t, (cos, sin), md)
            results[rank] = (ref_tensor, cand_out[:15], cand_out[15:], ref.k_cache, cand.k_cache, ref.v_cache, cand.v_cache)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, f"DCP worker error: {errors[0]!r}"

    for r in range(world):
        ref_t, cand_live, cand_pad, ref_k, cand_k, ref_v, cand_v = results[r]
        max_err = (ref_t.float() - cand_live.float()).abs().max().item()
        assert max_err < 1.5e-2, f"rank {r}: max_err={max_err}"
        assert torch.all(cand_pad == 0), f"rank {r}: shared pad row output not zeroed"
        # Live KV blocks (1..) must match reference bit-for-bit!
        assert torch.equal(cand_k[1:], ref_k[1:])
        assert torch.equal(cand_v[1:], ref_v[1:])


# ---------------------------------------------------------------------------
# 6. Inductor cache fingerprinting & ModelRunnerOutput pickle IPC
# ---------------------------------------------------------------------------


def test_inductor_cache_fingerprints_all_batch3_and_pr55_flags(monkeypatch):
    all_flags = (
        "VLLM_NEURON_ERGO_VERIFY_BLOCK_ROWS",
        "VLLM_NEURON_DSPARK_RING_LNC2",
        "VLLM_NEURON_DSPARK_RING_EXTRA_SLOTS",
        "VLLM_NEURON_DSPARK_ROWS",
        "VLLM_NEURON_DSPARK_ROWS_SHARE_PAD",
        "VLLM_NEURON_DSPARK_CONFIDENCE_ADAPTIVE",
    )
    for var in all_flags:
        monkeypatch.delenv(var, raising=False)

    fake_vllm_cfg = SimpleNamespace(
        compute_hash=lambda: "abc123",
        cache_config=SimpleNamespace(
            gpu_memory_utilization=0.82,
            block_size=32,
            num_gpu_blocks_override=None,
            kv_cache_memory_bytes=None,
            prefix_match_unit=None,
        ),
        additional_config={},
        speculative_config=SimpleNamespace(method="dspark", num_speculative_tokens=7),
    )
    fake_nc = SimpleNamespace(num_seqs_buckets=[1, 2, 4, 8, 24])

    base_inputs = inductor_cache.build_fingerprint_inputs(fake_vllm_cfg, fake_nc)
    base_fp = inductor_cache.compute_fingerprint(base_inputs)
    base_sw = base_inputs.get("model_switches", {})
    for var in all_flags:
        assert var not in base_sw

    cases = [
        ("VLLM_NEURON_ERGO_VERIFY_BLOCK_ROWS", "1"),
        ("VLLM_NEURON_DSPARK_RING_LNC2", "1"),
        ("VLLM_NEURON_DSPARK_RING_EXTRA_SLOTS", "8"),
        ("VLLM_NEURON_DSPARK_ROWS_SHARE_PAD", "1"),
        ("VLLM_NEURON_DSPARK_CONFIDENCE_ADAPTIVE", "1"),
    ]
    for var, val in cases:
        monkeypatch.setenv(var, val)
        cur_inputs = inductor_cache.build_fingerprint_inputs(fake_vllm_cfg, fake_nc)
        cur_fp = inductor_cache.compute_fingerprint(cur_inputs)
        assert cur_inputs["model_switches"].get(var) == val
        assert cur_fp != base_fp
        monkeypatch.delenv(var, raising=False)


def test_model_runner_output_draft_confidences_pickle_roundtrip():
    mro = ModelRunnerOutput(
        req_ids=["r0", "r1"],
        req_id_to_index={"r0": 0, "r1": 1},
        sampled_token_ids=[[10, 11], [20]],
    )
    mro.draft_confidences = {"r0": [0.9, 0.8, 0.7], "r1": [0.4, 0.2, 0.1]}
    restored = pickle.loads(pickle.dumps(mro))
    assert restored.draft_confidences == mro.draft_confidences


# ---------------------------------------------------------------------------
# 7. Regression tests for silent failure modes (unit mismatch, OOB gather,
#    prefill poisoning / acc_ema death spiral)
# ---------------------------------------------------------------------------


def test_confidence_planner_partial_graph_costs_does_not_lock_on_32():
    """Regression: observing g=32 at 0.17s while g=64/128 are unobserved MUST NOT
    compare 0.17s against unitless 1.32/1.64 and lock the server on g=32 forever."""
    graphs = (32, 64, 128)
    buckets = (1, 2, 4, 8, 16, 24, 32)
    for n in (16, 24):
        plan = dspark_rows.plan_step_confidence(
            [7] * n,
            [None] * n,  # default geometric prior (0.78^j)
            7,
            graphs,
            buckets,
            graph_costs={32: 0.172},  # only g=32 observed so far (in seconds!)
            min_prob=0.15,
            share_pad_row=True,
        )
        assert plan is not None
        assert plan.graph_rows == 128, f"n={n} locked onto smaller graph {plan.graph_rows}"
        assert sum(plan.drafts) / n >= 4.0


def test_share_pad_row_actual_rejection_sampler_no_oob_and_exact_tokens():
    """Regression: under SHARE_PAD=1 with reclaimed rows, cu[pad] + pad exceeds
    graph_rows - 1; rejection_sampler must clamp cleanly without OOB and produce
    exact accepted + bonus tokens for every live request."""
    from vllm_neuron.nn.rejection_sampler import PLACEHOLDER_TOKEN_ID, rejection_sampler

    runner = _StubRunner(k=7, graphs="32,64,128", buckets=(1, 2, 4, 8, 16, 24, 32))
    cases = [
        # (drafts, padded_reqs, graph_rows) -> sum(drafts) + padded_reqs > graph_rows!
        ([2] * 10, 24, 32),   # live=30 + 1 pad = 31 <= 32, cu[-1]+23 = 43 >= 32!
        ([6] * 9, 24, 64),    # live=63 + 1 pad = 64 <= 64, cu[-1]+23 = 77 >= 64!
        ([7] * 15, 24, 128),  # live=120 + 1 pad = 121 <= 128, cu[-1]+23 = 128 >= 128!
    ]
    for drafts, padded_reqs, graph_rows in cases:
        n = len(drafts)
        lay = dspark_rows.build_layout(drafts, padded_reqs, graph_rows, share_pad_row=True)
        assert int(lay.cu_draft[-1]) + (padded_reqs - 1) >= graph_rows

        # Build input_ids for live rows: anchor + distinct draft tokens per request.
        inp = torch.arange(100, 100 + lay.live_rows, dtype=torch.int32)
        md = runner._rows_spec_metadata(lay, inp)

        # Build target_token_ids [graph_rows]:
        # - Even requests accept ALL drafts + bonus token 900+i
        # - Odd requests accept first draft and mismatch on second draft with 800+i
        target_tokens = torch.full((graph_rows,), 777, dtype=torch.int32)
        row = 0
        for i, d in enumerate(drafts):
            for j in range(d):
                draft_tok = int(inp[row + 1 + j].item())
                if i % 2 == 1 and j == 1:
                    target_tokens[row + j] = 800 + i  # reject at position 1
                else:
                    target_tokens[row + j] = draft_tok  # accept
            target_tokens[row + d] = 900 + i  # bonus token
            row += d + 1

        res = rejection_sampler(md, target_tokens)
        assert res.shape == (padded_reqs, 8)
        for i, d in enumerate(drafts):
            row_out = res[i].tolist()
            if i % 2 == 0:
                # All d drafts accepted + bonus token
                assert row_out[d] == 900 + i
                assert all(tok != PLACEHOLDER_TOKEN_ID for tok in row_out[: d + 1])
                assert all(tok == PLACEHOLDER_TOKEN_ID for tok in row_out[d + 1 :])
            else:
                # Position 0 accepted, position 1 replaced by target 800+i, rest -1
                assert row_out[1] == 800 + i
                assert all(tok == PLACEHOLDER_TOKEN_ID for tok in row_out[2:])


def test_scheduler_acc_ema_no_prefill_poison_or_death_spiral(monkeypatch):
    """Regression: prefill steps (sent=0) must not poison _dspark_acc_ema to 0.0,
    and a verify rejection streak must never collapse fallback drafts to 0-1."""
    from vllm_neuron.vllm.core.scheduler import NeuronScheduler

    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS", "32,64,128")
    monkeypatch.setenv("VLLM_NEURON_DSPARK_CONFIDENCE_ADAPTIVE", "1")
    monkeypatch.setenv("VLLM_NEURON_DSPARK_ROWS_SHARE_PAD", "1")

    sched = object.__new__(NeuronScheduler)
    sched._rows_graphs = (32, 64, 128)
    sched.num_seqs_buckets = [1, 2, 4, 8, 16, 24, 32]
    sched.num_spec_tokens = 7
    sched._rows_clock = 0
    sched._rows_cut = []
    sched._rows_graph_time_ema = {(1, 32): 0.11}  # small-batch timing in seconds
    sched._pending_step_rows_graph = {}
    sched._last_planned_rows_graph = None
    sched.rows_stats = {"spec_steps": 0, "plain_steps": 0, "plain_rows": 0}
    sched._clock = lambda: 100.0
    sched._grammar_output_cache = None
    sched._measures_step_times = lambda: False
    sched._is_prefill_request = lambda r: False

    reqs = [
        SimpleNamespace(
            request_id=f"r{i}",
            spec_token_ids=[10 + j for j in range(7)],
            num_output_tokens=1,
        )
        for i in range(16)
    ]
    sched.requests = {r.request_id: r for r in reqs}

    # 1) Prefill output (no scheduled_spec_decode_tokens): must NOT poison _dspark_acc_ema.
    prefill_so = SimpleNamespace(scheduled_spec_decode_tokens={})
    prefill_mro = SimpleNamespace(
        req_ids=[r.request_id for r in reqs],
        sampled_token_ids=[[42] for _ in reqs],
        draft_confidences=None,
    )
    # Invoke the exact confidence-tracking update section via _update_from_output's helper state.
    # Minimal stubs for base super().update_from_output tail:
    sched._ec_locator_by_mm_hash = {}
    sched._pending_kv_send = set()
    sched.max_jump_forward_tokens = 0
    monkeypatch.setattr(
        NeuronScheduler.__mro__[1],
        "update_from_output",
        lambda self, so, mro: SimpleNamespace(),
    )
    sched._update_from_output(prefill_so, prefill_mro)
    assert all(getattr(r, "_dspark_acc_ema", None) is None for r in reqs)

    # 2) Verify step with 0/1 accepted on every request: must NOT death-spiral to 0-1 drafts!
    for _ in range(5):
        ver_so = SimpleNamespace(
            scheduled_spec_decode_tokens={r.request_id: [1] for r in reqs}
        )
        ver_mro = SimpleNamespace(
            req_ids=[r.request_id for r in reqs],
            sampled_token_ids=[[99] for _ in reqs],
            draft_confidences=None,
        )
        sched._update_from_output(ver_so, ver_mro)

    sched.running = list(reqs)
    sched._share_verify_rows()
    drafts_assigned = [len(r.spec_token_ids) for r in reqs]
    # Even after 5 consecutive 0-accept steps, floor >= 0.55 keeps >= 3 drafts eligible per req
    # and (1, 32) timing does not poison bucket 16's graph choice!
    assert min(drafts_assigned) >= 3, f"collapsed drafts: {drafts_assigned}"
    assert sched._last_planned_rows_graph == (16, 64) or sched._last_planned_rows_graph == (16, 128)
