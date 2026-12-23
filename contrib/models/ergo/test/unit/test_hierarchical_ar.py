# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Opt #7: 2-level hierarchical all-reduce (stride-1 x stride-4)
(``VLLM_NEURON_ERGO_HIERARCHICAL_AR``) and ``initialize_runtime_process_groups``."""

from __future__ import annotations

import pytest
import torch

import ergo_neuron.comm as comm
import ergo_neuron.reduce as reduce_mod
from ergo_neuron.comm import (
    clear_hierarchical_ar_cache,
    get_hierarchical_ar_groups,
    hierarchical_all_reduce,
    hierarchical_ar_enabled,
)


@pytest.fixture(autouse=True)
def _clean_cache():
    clear_hierarchical_ar_cache()
    yield
    clear_hierarchical_ar_cache()


class _FakeGroup:
    """In-memory multi-rank group stub that records collective calls and dtypes."""

    def __init__(self, group_ranks: list[list[int]], rank: int, store: dict[int, torch.Tensor] | None = None):
        self.group_ranks = group_ranks
        self.rank = rank
        self.ranks = next(g for g in group_ranks if rank in g)
        self.world_size = len(self.ranks)
        self.rank_in_group = self.ranks.index(rank)
        self.local_rank = rank
        self.store = store if store is not None else {}
        self.calls: list[tuple[str, torch.dtype, tuple[int, ...]]] = []

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        self.calls.append(("all_reduce", x.dtype, tuple(x.shape)))
        if self.store:
            total = sum(self.store[r].to(x.dtype) for r in self.ranks)
            x.copy_(total)
            return x
        return x * self.world_size

    def reduce_scatter(self, x: torch.Tensor, dim: int = -1) -> torch.Tensor:
        self.calls.append(("reduce_scatter", x.dtype, tuple(x.shape)))
        total = sum(self.store[r].to(x.dtype) for r in self.ranks)
        chunks = total.chunk(self.world_size, dim=dim)
        return chunks[self.rank_in_group].contiguous()

    def all_gather(self, x: torch.Tensor, dim: int = -1) -> torch.Tensor:
        self.calls.append(("all_gather", x.dtype, tuple(x.shape)))
        return torch.cat([self.store[r].to(x.dtype) for r in self.ranks], dim=dim)


# ---------------------------------------------------------------------------
# 1. Default-off behavior
# ---------------------------------------------------------------------------


def test_default_off_uses_flat_all_reduce(monkeypatch):
    monkeypatch.delenv("VLLM_NEURON_ERGO_HIERARCHICAL_AR", raising=False)
    monkeypatch.setattr(reduce_mod, "_MODE", "all")
    assert hierarchical_ar_enabled() is False

    tp = _FakeGroup([list(range(64))], rank=0)
    x = torch.ones(4, 16, dtype=torch.bfloat16)
    out = reduce_mod.all_reduce(tp, x, is_decode=True)
    assert out.dtype == torch.bfloat16
    assert torch.allclose(out.float(), torch.full((4, 16), 64.0))
    assert tp.calls == [("all_reduce", torch.float32, (4, 16))]


def test_initialize_runtime_process_groups_noop_when_off(monkeypatch):
    import ergo_neuron.model as model_mod

    monkeypatch.delenv("VLLM_NEURON_ERGO_HIERARCHICAL_AR", raising=False)
    called = []
    monkeypatch.setattr(comm, "get_hierarchical_ar_groups", lambda *a, **k: called.append(1))
    m = object.__new__(model_mod.ErgoModel)
    torch.nn.Module.__init__(m)
    m.world_size = 64
    m.tp_group = _FakeGroup([list(range(64))], rank=0)
    m.initialize_runtime_process_groups()
    assert called == []


# ---------------------------------------------------------------------------
# 2. Multi-rank exact equivalence (W=8 and W=64) with FP32 & BF16 reduce
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("W", [8, 64])
@pytest.mark.parametrize("reduce_mode,in_dtype", [("all", torch.bfloat16), ("all", torch.float32), ("off", torch.bfloat16)])
def test_hierarchical_all_reduce_exact_multirank(monkeypatch, W, reduce_mode, in_dtype):
    monkeypatch.setenv("VLLM_NEURON_ERGO_HIERARCHICAL_AR", "1")
    monkeypatch.setattr(reduce_mod, "_MODE", reduce_mode)

    g = torch.Generator().manual_seed(100 + W)
    T, H = 8, 64
    per_rank_x = {r: (torch.randn(T, H, generator=g) * 0.25).to(in_dtype) for r in range(W)}
    intra_ranks = [list(range(i, i + 4)) for i in range(0, W, 4)]
    inter_ranks = [list(range(off, W, 4)) for off in range(4)]

    # Verify Trn2 LNC=2 stride legality if helper is present in vllm_neuron
    try:
        from vllm_neuron.parallel.neuron_parallel_state import _trn2_group_shape_is_supported

        assert all(_trn2_group_shape_is_supported(grp, lnc=2) for grp in intra_ranks)
        assert all(_trn2_group_shape_is_supported(grp, lnc=2) for grp in inter_ranks)
    except ImportError:
        pass

    # Simulate all W ranks executing the 3-step hierarchical collective synchronously
    expected_dtype = torch.float32 if (reduce_mode == "all" or in_dtype == torch.float32) else in_dtype
    step0_inputs = {r: per_rank_x[r].to(expected_dtype) for r in range(W)}

    # Step 1: intra reduce_scatter(dim=-1)
    shards_after_rs: dict[int, torch.Tensor] = {}
    for r in range(W):
        intra_g = _FakeGroup(intra_ranks, rank=r, store=step0_inputs)
        shards_after_rs[r] = intra_g.reduce_scatter(step0_inputs[r], dim=-1)

    # Step 2: inter all_reduce on shards
    shards_after_ar: dict[int, torch.Tensor] = {}
    for r in range(W):
        inter_g = _FakeGroup(inter_ranks, rank=r, store=shards_after_rs)
        shards_after_ar[r] = inter_g.all_reduce(shards_after_rs[r].clone())

    # Now run reduce_mod.all_reduce on rank 7 (or rank W-1) backed by those exact stage stores
    test_rank = W - 1
    tp = _FakeGroup([list(range(W))], rank=test_rank, store=step0_inputs)

    class _StageIntra:
        def __init__(self):
            self.calls = []

        def reduce_scatter(self, x, dim=-1):
            self.calls.append(("reduce_scatter", x.dtype, tuple(x.shape)))
            return shards_after_rs[test_rank].clone()

        def all_gather(self, shard, dim=-1):
            self.calls.append(("all_gather", shard.dtype, tuple(shard.shape)))
            grp = next(g_r for g_r in intra_ranks if test_rank in g_r)
            return torch.cat([shards_after_ar[r] for r in grp], dim=dim)

    class _StageInter:
        def __init__(self):
            self.calls = []

        def all_reduce(self, shard):
            self.calls.append(("all_reduce", shard.dtype, tuple(shard.shape)))
            shard.copy_(shards_after_ar[test_rank])
            return shard

    intra_stub = _StageIntra()
    inter_stub = _StageInter()
    comm._HIER_AR_GROUPS[(W, 4, id(tp))] = (intra_stub, inter_stub)

    got = reduce_mod.all_reduce(tp, per_rank_x[test_rank].clone(), is_decode=True)
    assert got.dtype == in_dtype
    # Flat reference sum across all W ranks
    ref = sum(per_rank_x[r].to(expected_dtype) for r in range(W)).to(in_dtype)
    atol = 1e-1 if expected_dtype == torch.bfloat16 else 1e-5
    rtol = 5e-2 if expected_dtype == torch.bfloat16 else 1e-5
    assert torch.allclose(got.float(), ref.float(), atol=atol, rtol=rtol)
    # Verify flat tp.all_reduce was NOT used and inter_group carried 1/4 width in expected_dtype
    assert tp.calls == []
    assert intra_stub.calls == [("reduce_scatter", expected_dtype, (T, H)), ("all_gather", expected_dtype, (T, H // 4))]
    assert inter_stub.calls == [("all_reduce", expected_dtype, (T, H // 4))]


# ---------------------------------------------------------------------------
# 3. Group initialization, compile-time guard, and fallbacks
# ---------------------------------------------------------------------------


def test_group_creation_builds_stride1_and_stride4_and_caches(monkeypatch):
    import vllm_neuron.parallel.neuron_parallel_state as nps

    created = []

    def fake_init_pg(group_ranks, local_rank, backend, group_name, mesh=None, **kw):
        created.append((group_name, group_ranks, mesh))
        return _FakeGroup(group_ranks, rank=local_rank)

    monkeypatch.setattr(nps, "init_model_parallel_group", fake_init_pg)
    tp = _FakeGroup([list(range(16))], rank=5)
    g1, g2 = get_hierarchical_ar_groups(tp, intra_size=4)
    assert g1 is not None and g2 is not None
    assert len(created) == 2
    assert created[0][1] == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]]
    assert created[1][1] == [[0, 4, 8, 12], [1, 5, 9, 13], [2, 6, 10, 14], [3, 7, 11, 15]]
    # Cached on second call
    g1_b, g2_b = get_hierarchical_ar_groups(tp, intra_size=4)
    assert g1_b is g1 and g2_b is g2 and len(created) == 2


def test_compile_guard_and_uninitialized_error(monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_ERGO_HIERARCHICAL_AR", "1")
    tp = _FakeGroup([list(range(16))], rank=0)

    # Calling hierarchical_all_reduce without pre-init must raise clear RuntimeError
    with pytest.raises(RuntimeError, match="initialize_runtime_process_groups"):
        hierarchical_all_reduce(tp, torch.ones(2, 16, dtype=torch.float32))

    # Calling get_hierarchical_ar_groups inside torch.compiler.is_compiling() must raise
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    with pytest.raises(RuntimeError, match="initialize_runtime_process_groups"):
        get_hierarchical_ar_groups(tp)


def test_fallback_to_flat_when_ineligible(monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_ERGO_HIERARCHICAL_AR", "1")
    # W <= 4 falls back cleanly without requiring pre-init
    tp4 = _FakeGroup([list(range(4))], rank=0)
    assert get_hierarchical_ar_groups(tp4) == (None, None)
    out = hierarchical_all_reduce(tp4, torch.ones(2, 16, dtype=torch.float32))
    assert torch.allclose(out, torch.full((2, 16), 4.0))
    assert len(tp4.calls) == 1

    # Non-divisible last dim (H=10 not divisible by 4) falls back cleanly to flat AR
    tp8 = _FakeGroup([list(range(8))], rank=0)
    out2 = hierarchical_all_reduce(tp8, torch.ones(2, 10, dtype=torch.float32))
    assert torch.allclose(out2, torch.full((2, 10), 8.0))
    assert len(tp8.calls) == 1
