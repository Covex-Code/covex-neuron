# SPDX-License-Identifier: Apache-2.0
"""Packed prefill chunks on the low-HBM segmented DCP path (``VLLM_NEURON_ERGO_PREFILL_SEG_PACK=1``)."""

import os
import types

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")

import pytest
import torch

import ergo_neuron.attention as A
import ergo_neuron.config as C
from test_prefill_flat import D, HID, _attn, run_world
from test_prefill_pack_model import (
    ATOL,
    GBS,
    PRIOR_ROWS,
    ROWS,
    RTOL,
    SLOTS,
    V,
    Geometry,
    _chunk,
    _embeddings,
    _modules,
    _run_chunk,
)


def _seg_cases(world: int) -> dict[str, list[tuple[int, int]]]:
    stride = GBS * world
    return {
        "empty_prior_and_stride_prior": [(0, 40), (stride, 50)],
        "three_requests_aligned_priors": [(stride, 20), (0, 17), (2 * stride, 30)],
        "one_row_request_with_empty_slot": [(stride, 1), (0, 33)],
    }


def _scenario_seg(world, reqs, arm, *, fp8_packed=False):
    geo = Geometry(reqs, world)
    emb = _embeddings(reqs)
    head = (torch.randn(HID, V, generator=torch.Generator().manual_seed(9)) / 16).bfloat16()

    def fn(rank, group):
        sl, gl = _modules(rank, group, geo)
        if fp8_packed:
            g = torch.Generator().manual_seed(17)
            gl.fp8_packed = True
            gl.k_cache = torch.zeros(geo.gpool, 1, GBS // 2, D, 2, dtype=torch.float8_e4m3fn)
            gl.v_cache = torch.zeros(geo.gpool, 1, GBS, D, dtype=torch.float8_e4m3fn)
            # Fill unused blocks with finite non-zero FP8 values (poison)
            gl.k_cache.copy_((torch.randn(geo.gpool, 1, GBS // 2, D, 2, generator=g) * 0.5).to(torch.float8_e4m3fn))
            gl.v_cache.copy_((torch.randn(geo.gpool, 1, GBS, D, generator=g) * 0.5).to(torch.float8_e4m3fn))
            gl.set_kv_cache_scales(1.0, 1.0, torch.device("cpu"))
        for j, (p, _) in enumerate(reqs):
            if p:
                _run_chunk(sl, gl, emb, [(j, 0, p)], max(PRIOR_ROWS, p), SLOTS, geo, rank, head)
        pieces = [(j, p, n) for j, (p, n) in enumerate(reqs)]
        if arm == "packed":
            logits, hidden = _run_chunk(sl, gl, emb, pieces, ROWS, SLOTS, geo, rank, head)
        else:
            outs = [_run_chunk(sl, gl, emb, [pc], ROWS, SLOTS, geo, rank, head) for pc in pieces]
            logits = torch.cat([o[0] for o in outs], 0)
            hidden = torch.cat([o[1] for o in outs], 0)
        return logits, hidden, [t.clone() for t in (sl.k_cache, sl.v_cache, gl.k_cache, gl.v_cache)]

    return run_world(world, fn), geo


@pytest.mark.parametrize("world", [2, 4])
@pytest.mark.parametrize("case_name", [
    "empty_prior_and_stride_prior",
    "three_requests_aligned_priors",
    "one_row_request_with_empty_slot",
])
def test_seg_pack_equals_alone_bf16(world, case_name, monkeypatch):
    monkeypatch.delenv(C.PREFILL_GLOBAL_FLAT_ENV, raising=False)
    monkeypatch.setenv(C.PREFILL_SEG_PACK_ENV, "1")
    reqs = _seg_cases(world)[case_name]
    packed, _ = _scenario_seg(world, reqs, "packed")
    alone, _ = _scenario_seg(world, reqs, "alone")
    for rank in range(world):
        (lp, hp, cp), (la, ha, ca) = packed[rank], alone[rank]
        assert torch.allclose(lp, la, atol=ATOL, rtol=RTOL)
        assert torch.allclose(hp.float(), ha.float(), atol=ATOL, rtol=RTOL)
        for a, b in zip(cp, ca):
            assert torch.allclose(a[1:].float(), b[1:].float(), atol=ATOL, rtol=RTOL)
    assert packed[0][0].abs().max() > 0.1


def test_seg_pack_equals_alone_fp8_gather(monkeypatch):
    monkeypatch.delenv(C.PREFILL_GLOBAL_FLAT_ENV, raising=False)
    monkeypatch.setenv(C.PREFILL_SEG_PACK_ENV, "1")
    monkeypatch.setattr(A, "_FP8_PREFILL_BF16", True)
    monkeypatch.setattr(A, "_FP8_PREFILL_GATHER", True)
    reqs = _seg_cases(2)["three_requests_aligned_priors"]
    packed, _ = _scenario_seg(2, reqs, "packed", fp8_packed=True)
    alone, _ = _scenario_seg(2, reqs, "alone", fp8_packed=True)
    for rank in range(2):
        (lp, hp, cp), (la, ha, ca) = packed[rank], alone[rank]
        assert torch.allclose(lp, la, atol=5e-2, rtol=5e-2)
        assert torch.allclose(hp.float(), ha.float(), atol=5e-2, rtol=5e-2)
        for a, b in zip(cp, ca):
            assert torch.allclose(a[1:].float(), b[1:].float(), atol=5e-2, rtol=5e-2)
    assert packed[0][0].abs().max() > 0.1


def test_seg_pack_fullgraph_compile(monkeypatch):
    """_segmented_packed_prefill_out traces cleanly under torch.compile(fullgraph=True)."""
    monkeypatch.delenv(C.PREFILL_GLOBAL_FLAT_ENV, raising=False)
    monkeypatch.setenv(C.PREFILL_SEG_PACK_ENV, "1")
    reqs = _seg_cases(2)["empty_prior_and_stride_prior"]
    geo = Geometry(reqs, 2)

    class _SingleRankGroup:
        rank_in_group_tensor = torch.tensor(0, dtype=torch.int32)
        ranks = (0,)

        def all_gather(self, x, dim=0):
            return x

        def reduce_scatter(self, x, dim=0):
            return x

    gl = _attn(1, _SingleRankGroup(), False)
    gl.dcp_size = 1
    gl.dcp_group = _SingleRankGroup()
    gl.k_cache = torch.randn(geo.gpool, 1, GBS, D).bfloat16()
    gl.v_cache = torch.randn(geo.gpool, 1, GBS, D).bfloat16()
    g_md, _, _ = _chunk(0, geo, [(0, 0, 40), (1, GBS, 50)], ROWS, SLOTS)
    q = torch.randn(gl.num_heads_per_rank, ROWS, D, dtype=torch.bfloat16)

    eager = gl._segmented_packed_prefill_out(q, g_md, ROWS)
    compiled_fn = torch.compile(
        lambda q_in, bt, ql, pr: gl._segmented_packed_prefill_out(
            q_in,
            {
                "block_table_tensor": bt,
                "prefill_query_lens": ql,
                "prefill_prior_tokens": pr,
                "block_size": GBS,
            },
            ROWS,
        ),
        backend="eager",
        fullgraph=True,
    )
    traced = compiled_fn(
        q, g_md["block_table_tensor"], g_md["prefill_query_lens"], g_md["prefill_prior_tokens"]
    )
    assert torch.allclose(traced.float(), eager.float(), atol=1e-4, rtol=1e-4)
    assert torch.equal(traced[:, :, 90:], torch.zeros_like(traced[:, :, 90:]))


def test_model_and_runner_accept_seg_pack_without_flat(monkeypatch):
    from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

    monkeypatch.setenv("VLLM_NEURON_PREFILL_PACK", "4")
    monkeypatch.delenv(C.PREFILL_GLOBAL_FLAT_ENV, raising=False)
    monkeypatch.setenv(C.PREFILL_SEG_PACK_ENV, "1")

    # Runner check skips FLAT_MAX_KEYS when PREFILL_SEG_PACK=1 and PREFILL_GLOBAL_FLAT=0.
    runner = types.SimpleNamespace(
        _pack=4,
        _dcp_size=8,
        speculative_config=None,
        neuron_config=types.SimpleNamespace(enable_structured_outputs=False),
        supports_mm_inputs=False,
    )
    kv_cfg = types.SimpleNamespace(
        kv_cache_groups=[
            types.SimpleNamespace(kv_cache_spec=types.SimpleNamespace(dcp_sharded=True))
        ]
    )
    # 4 * 2048 * 32 = 262,144 > FLAT_MAX_KEYS (131,072), yet allowed under SEG_PACK=1!
    NeuronModelRunner._check_prefill_pack(runner, kv_cfg, [32], [2048])

    # Without PREFILL_SEG_PACK=1, the same width is refused.
    monkeypatch.delenv(C.PREFILL_SEG_PACK_ENV, raising=False)
    with pytest.raises(RuntimeError, match="131072"):
        NeuronModelRunner._check_prefill_pack(runner, kv_cfg, [32], [2048])
