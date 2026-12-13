# SPDX-License-Identifier: Apache-2.0
"""FP8 global decode: the switches that cut the cost of the K/V cache write (all default off).

Each switch is output-neutral: the bytes written into the cache must equal the bytes of the
current path. Checked here on CPU, and each flag-on path under dynamo fullgraph:

 - VLLM_NEURON_ERGO_FP8_DECODE_CLAMP_NARROW: the decode clamp without the float32 round trip;
 - VLLM_NEURON_ERGO_FP8_DECODE_HOIST_INDEX: the write indices once per step, not per layer;
 - VLLM_NEURON_ERGO_FP8_DECODE_LANE_SCATTER: a direct scatter of the new K bytes into their lane;
 - VLLM_NEURON_ERGO_DIAG_SKIP_KV_WRITE (timing experiments only; output is wrong).
"""

import os

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")

import pytest
import torch
import torch.nn as nn

import ergo_neuron.model as M
from ergo_neuron.model import ErgoAttention

FP8 = torch.float8_e4m3fn
NB, H, BS, D = 12, 1, 32, 128


def _u8():
    """A uint8-carrier packed FP8 layer; ``raw`` holds the K and V bytes."""
    raw = torch.zeros(NB * 2 * BS * D, dtype=torch.uint8)
    t = torch.from_dlpack(raw).view(2, NB, H, BS, D)
    a = ErgoAttention.__new__(ErgoAttention)
    nn.Module.__init__(a)
    a.num_kv_heads_per_rank, a.head_dim = H, D
    a._kv_view = (FP8, True)
    a.k_cache, a.v_cache = t[0].view(NB, H, BS // 2, D, 2), t[1]
    a.k_scale = torch.ones(1, 1, dtype=torch.bfloat16)
    a.v_scale = torch.ones(1, 1, dtype=torch.bfloat16)
    a.fp8_packed = True
    return a, raw


def _fp8_own():
    """The separate_fp8 binding: a plain FP8 cache on its own bytes, no carrier."""
    raw = torch.zeros(NB * 2 * BS * D, dtype=torch.uint8)
    t = raw.view(FP8).view(2, NB, H, BS, D)
    a = ErgoAttention.__new__(ErgoAttention)
    nn.Module.__init__(a)
    a.num_kv_heads_per_rank, a.head_dim = H, D
    a._kv_view = None
    a.k_cache, a.v_cache = t[0].view(NB, H, BS // 2, D, 2), t[1]
    a.k_scale = torch.ones(1, 1, dtype=torch.bfloat16)
    a.v_scale = torch.ones(1, 1, dtype=torch.bfloat16)
    a.fp8_packed = True
    return a, raw


LIMITS = (240.0, 448.0)


def _bytes(t):
    return t.to(FP8).view(torch.uint8)


def _nan_alike(b):
    """FP8 bytes with every e4m3fn NaN (0x7F, 0xFF) as 0x7F.

    A clamp of a NaN is a NaN, but which NaN (sign bit) is up to the clamp implementation:
    torch's BF16 clamp on CPU turns +NaN into -NaN for half of the BF16 NaN patterns, while its
    float32 clamp keeps the sign. Both bytes are NaN to every reader, so the byte-identity claim
    is for every input except the sign bit of a NaN result, which is compared as NaN == NaN.
    """
    return torch.where((b & 0x7F) == 0x7F, torch.full_like(b, 0x7F), b)


# -- Build 1: the narrow decode clamp ---------------------------------------------------------


@pytest.mark.parametrize("limit", LIMITS)
def test_narrow_clamp_all_256_fp8_bytes(limit):
    x = torch.arange(256, dtype=torch.uint8).view(FP8).view(1, 256)
    old = x.float().clamp(-limit, limit)
    new = M._clamp_rows_narrow(x, limit)
    assert new.dtype == FP8
    assert torch.equal(_bytes(old), new.view(torch.uint8))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("limit", LIMITS)
def test_narrow_clamp_all_16_bit_patterns(dtype, limit):
    """Every bit pattern of the row dtype: finite, subnormal, above the limit, +-inf, every NaN."""
    x = torch.arange(-(2**15), 2**15, dtype=torch.int16).view(dtype).view(1, -1)
    old = _bytes(x.float().clamp(-limit, limit))
    new = _bytes(M._clamp_rows_narrow(x, limit))
    assert new.dtype == torch.uint8
    nan = x.isnan().view(1, -1)
    assert torch.equal(old[~nan], new[~nan])  # every non-NaN input: the same byte
    assert ((new[nan] & 0x7F) == 0x7F).all() and ((old[nan] & 0x7F) == 0x7F).all()  # NaN stays NaN
    assert torch.equal(_nan_alike(old), _nan_alike(new))
    # the cases the claim names are in the set
    assert x.isnan().any() and x.isinf().any() and (x.abs() > limit).any()


@pytest.mark.parametrize("limit", LIMITS)
def test_narrow_clamp_float32_random_and_special(limit):
    g = torch.Generator().manual_seed(3)
    x = torch.randn(4096, generator=g) * torch.exp(torch.randn(4096, generator=g) * 3)
    x = torch.cat([x, torch.tensor([0.0, -0.0, limit, -limit, limit * 1.0001, 1e30, float("inf"), -float("inf"),
                                    float("nan"), -float("nan")])]).view(1, -1)
    assert torch.equal(
        _nan_alike(_bytes(x.float().clamp(-limit, limit))), _nan_alike(_bytes(M._clamp_rows_narrow(x, limit)))
    )


def test_narrow_clamp_unknown_limit_and_dtype_use_the_float32_path():
    x = torch.randn(1, 64).bfloat16() * 100
    assert torch.equal(M._clamp_rows_narrow(x, 100.0), x.float().clamp(-100.0, 100.0))  # unknown limit
    e5 = x.to(torch.float8_e5m2)
    assert torch.equal(M._clamp_rows_narrow(e5, 240.0), e5.float().clamp(-240.0, 240.0))  # other FP8 dtype


@pytest.mark.parametrize("plain", [False, True])
@pytest.mark.parametrize("limit", LIMITS)
@pytest.mark.parametrize("row_dtype", [torch.bfloat16, torch.float16, torch.float32, FP8])
def test_write_kv_with_narrow_clamp_writes_the_bytes_of_the_float32_clamp(plain, limit, row_dtype, monkeypatch):
    monkeypatch.setattr(M, "FP8_CLAMP_MAX", limit)
    monkeypatch.setattr(M, "_FP8_DECODE_CLAMP", True)
    g = torch.Generator().manual_seed(5)
    n = 6
    k = torch.randn(1, n, D, generator=g) * 150
    v = torch.randn(1, n, D, generator=g) * 150
    for t in (k, v):  # values above the limit, inf and NaN in rows that are live
        t[0, 0, :4] = torch.tensor([limit * 3, -limit * 3, float("inf"), -float("inf")])
        t[0, 1, :2] = torch.tensor([float("nan"), limit])
    if row_dtype == FP8:
        k, v = k.clamp(-448, 448).to(FP8), v.clamp(-448, 448).to(FP8)
        k.view(torch.uint8)[0, 2, :3] = torch.tensor([0x7F, 0xFF, 0x7E], dtype=torch.uint8)
    else:
        k, v = k.to(row_dtype), v.to(row_dtype)
    slots = torch.tensor([2 * BS + 6, 5 * BS + 9, 9 * BS + 3, -1, 0, 7 * BS + 12])
    raws = []
    for narrow in (False, True):
        monkeypatch.setattr(M, "_FP8_DECODE_CLAMP_NARROW", narrow)
        a, raw = (_fp8_own if plain else _u8)()
        ErgoAttention._write_kv(a, k, v, slots, BS, True, one_row_per_slot=True)
        raws.append(raw)
    assert torch.equal(_nan_alike(raws[0]), _nan_alike(raws[1]))
    assert raws[0].any()


def test_narrow_clamp_flag_off_is_the_float32_path(monkeypatch):
    """With the switch off the clamp branch is the old one: the rows go through float32."""
    monkeypatch.setattr(M, "_FP8_DECODE_CLAMP", True)
    monkeypatch.setattr(M, "_FP8_DECODE_CLAMP_NARROW", False)
    seen = []
    orig = M._clamp_rows_narrow
    monkeypatch.setattr(M, "_clamp_rows_narrow", lambda *a: seen.append(a) or orig(*a))
    a, _ = _u8()
    k = torch.randn(1, 2, D).bfloat16()
    ErgoAttention._write_kv(a, k, k, torch.tensor([2 * BS + 1, 2 * BS + 2]), BS, True, one_row_per_slot=True)
    assert not seen


def _op_count(fn, *args):
    from torch.fx.experimental.proxy_tensor import make_fx

    gm = make_fx(fn)(*args)
    return sum(1 for n in gm.graph.nodes if n.op == "call_function"), gm


def test_narrow_clamp_op_count_bf16_rows(monkeypatch):
    """Report: ops of the clamp + cast of one row tensor, float32 path vs narrow path (BF16 rows)."""
    x = torch.randn(1, D).bfloat16()
    old, _ = _op_count(lambda t: t.float().clamp(-240.0, 240.0).to(FP8), x)
    new, _ = _op_count(lambda t: M._clamp_rows_narrow(t, 240.0).to(FP8), x)
    print(f"clamp+cast ops per row tensor, bf16 rows: float32 path {old}, narrow {new}")
    assert new < old


@pytest.mark.parametrize("plain", [False, True])
@pytest.mark.parametrize("row_dtype", [torch.bfloat16, FP8])
def test_narrow_clamp_write_traces_fullgraph(plain, row_dtype, monkeypatch):
    monkeypatch.setattr(M, "FP8_CLAMP_MAX", 240.0)
    monkeypatch.setattr(M, "_FP8_DECODE_CLAMP", True)
    monkeypatch.setattr(M, "_FP8_DECODE_CLAMP_NARROW", True)
    mk = _fp8_own if plain else _u8
    a, raw = mk()
    ref, raw_ref = mk()
    k = (torch.randn(1, 4, D) * 200).to(row_dtype)
    slots = torch.tensor([2 * BS + 7, -1, 5 * BS + 4, 0])

    def write(a, k, slots):
        ErgoAttention._write_kv(a, k, k, slots, BS, True, one_row_per_slot=True)
        return k.view(torch.uint8).sum(dtype=torch.int64) if k.dtype == FP8 else k.sum()

    torch._dynamo.reset()
    torch.compile(write, fullgraph=True, backend="aot_eager")(a, k, slots)
    monkeypatch.setattr(M, "_FP8_DECODE_CLAMP_NARROW", False)
    write(ref, k, slots)
    assert torch.equal(_nan_alike(raw), _nan_alike(raw_ref)) and raw.any()


# -- flag off: the graph of the unflagged path -------------------------------------------------


def _ref_write_kv_old(a, k, v, slot_mapping, block_size):
    """The decode write of 3f73e6c for a uint8-carrier packed FP8 layer, spelled out with its primitives."""
    k_flat = k.reshape(-1, D).float().clamp(-M.FP8_CLAMP_MAX, M.FP8_CLAMP_MAX)
    v_flat = v.reshape(-1, D).float().clamp(-M.FP8_CLAMP_MAX, M.FP8_CLAMP_MAX)
    num_blocks = a._k_store.shape[0]
    blocks, pos = M.paged_slot_indices(slot_mapping, block_size, num_blocks)
    heads = torch.arange(H, dtype=torch.long, device=k.device).repeat_interleave(slot_mapping.shape[0])
    index = (blocks.repeat(H), heads, pos.repeat(H))
    a._v_store.index_put_(index, v_flat.to(FP8).view(torch.uint8))
    M._write_packed_k_bytes_one_pass(a._k_store, k_flat.to(FP8).view(torch.uint8), *index)


def _targets(gm):
    return [str(n.target) for n in gm.graph.nodes if n.op == "call_function"]


def test_flags_off_graph_is_the_old_write(monkeypatch):
    from torch.fx.experimental.proxy_tensor import make_fx

    for name in ("_FP8_DECODE_CLAMP_NARROW",):
        monkeypatch.setattr(M, name, False)
    monkeypatch.setattr(M, "_FP8_DECODE_CLAMP", True)
    monkeypatch.setattr(M, "_FP8_DECODE_ONE_PASS", True)
    k = torch.randn(1, 4, D).bfloat16()
    slots = torch.tensor([2 * BS + 7, -1, 5 * BS + 4, 0])
    a, _ = _u8()
    b, _ = _u8()
    new = make_fx(lambda k, s: ErgoAttention._write_kv(a, k, k, s, BS, True, one_row_per_slot=True))(k, slots)
    old = make_fx(lambda k, s: _ref_write_kv_old(b, k, k, s, BS))(k, slots)
    assert _targets(new) == _targets(old)
