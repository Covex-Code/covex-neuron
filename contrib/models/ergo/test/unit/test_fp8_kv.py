# SPDX-License-Identifier: Apache-2.0
"""CPU tests for Ergo's packed FP8 KV cache: the K write and both prefill read paths.

The torch fallbacks run here (no Neuron device). They read the packed cache the
way the kernels do, so a wrong layout or a wrong scale shows up as a mismatch.
"""

import math
import types

import pytest
import torch

import vllm_neuron.functional as NF
from ergo_neuron.model import ErgoAttention
from vllm_neuron.functional.attention.attention_decode import _unswizzle_packed_k
from vllm_neuron.utils.dtype_utils import FP8_CLAMP_MAX

FP8 = torch.float8_e4m3fn
BLOCK = 32
D = 128
NUM_BLOCKS = 12


def _attn(packed: bool, fp8: bool, scale: float = 1.0):
    """The parts of ErgoAttention that _write_kv reads, with empty caches."""
    dtype = FP8 if fp8 else torch.bfloat16
    k_shape = (NUM_BLOCKS, 1, BLOCK // 2, D, 2) if packed else (NUM_BLOCKS, 1, BLOCK, D)
    return types.SimpleNamespace(
        num_kv_heads_per_rank=1,
        head_dim=D,
        k_cache=torch.zeros(k_shape, dtype=dtype),
        v_cache=torch.zeros(NUM_BLOCKS, 1, BLOCK, D, dtype=dtype),
        k_scale=torch.full((1, 1), scale, dtype=torch.bfloat16),
        v_scale=torch.full((1, 1), scale, dtype=torch.bfloat16),
        fp8_packed=packed,
    )


def _write(attn, k, v, slots, prescaled=False):
    ErgoAttention._write_kv(attn, k.unsqueeze(0), v.unsqueeze(0), slots, BLOCK, prescaled)


def _slots(block, start, n):
    return torch.arange(start, start + n) + block * BLOCK


def _bytes(t):
    return t.contiguous().view(torch.uint8)


def test_packed_write_matches_plain_layout():
    """Prefill chunks with odd starts, a block change, padding and single decode tokens."""
    torch.manual_seed(0)
    plain, packed = _attn(packed=False, fp8=True), _attn(packed=True, fp8=True)
    pad = torch.tensor([-1, -1])
    steps = [
        torch.cat([_slots(3, 0, 21), pad]),                 # chunk ends at an odd position
        torch.cat([_slots(3, 21, 11), _slots(5, 0, 9)]),    # starts odd, crosses into block 5
        _slots(5, 9, 1),                                    # decode token, odd position
        _slots(5, 10, 1),                                   # decode token, even position
        torch.cat([pad[:1], _slots(7, 30, 2), pad[:1]]),    # last pair of a block
    ]
    for slots in steps:
        k = torch.randn(slots.shape[0], D, dtype=torch.bfloat16) * 3
        v = torch.randn(slots.shape[0], D, dtype=torch.bfloat16) * 3
        for attn in (plain, packed):
            _write(attn, k, v, slots)
    # Block 0 is the null block (padding and the scratch slot); compare the rest.
    got = _unswizzle_packed_k(packed.k_cache)[1:]
    assert torch.equal(_bytes(got), _bytes(plain.k_cache[1:]))
    assert torch.equal(_bytes(packed.v_cache[1:]), _bytes(plain.v_cache[1:]))
    assert _bytes(got[[3 - 1, 5 - 1, 7 - 1]]).any()  # the written blocks are not all zero


def _fill(attn, k, v, block_ids):
    """Write len(k) tokens into consecutive slots of the given blocks, in two chunks."""
    slots = torch.cat([_slots(b, 0, BLOCK) for b in block_ids])[: k.shape[0]]
    cut = 37  # odd, so the second chunk starts in the middle of a slot pair
    _write(attn, k[:cut], v[:cut], slots[:cut])
    _write(attn, k[cut:], v[cut:], slots[cut:])


def _rel_err(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_sliding_prefill_reads_packed_cache(scale):
    """segmented_attention (sliding-window layers): packed FP8 against BF16 and FP8-rounded BF16."""
    torch.manual_seed(1)
    prior, s_q, n_heads = 64, 64, 2
    tokens = prior + s_q
    block_ids = [2, 4, 6, 9]
    k = torch.randn(tokens, D, dtype=torch.bfloat16)
    v = torch.randn(tokens, D, dtype=torch.bfloat16)
    q = torch.randn(n_heads, s_q, D, dtype=torch.bfloat16)

    bf16 = _attn(packed=False, fp8=False)
    rounded = _attn(packed=False, fp8=False)  # BF16 cache holding the FP8-rounded values
    fp8 = _attn(packed=True, fp8=True, scale=scale)
    _fill(bf16, k, v, block_ids)
    k_r = (k.float() * scale).clamp(-FP8_CLAMP_MAX, FP8_CLAMP_MAX).to(FP8).float() / scale
    v_r = (v.float() * scale).clamp(-FP8_CLAMP_MAX, FP8_CLAMP_MAX).to(FP8).float() / scale
    _fill(rounded, k_r.to(torch.bfloat16), v_r.to(torch.bfloat16), block_ids)
    _fill(fp8, k, v, block_ids)

    table = torch.tensor([block_ids], dtype=torch.int32)
    prior_t = torch.full((n_heads, 1), prior, dtype=torch.int32)
    scaling = 1.0 / math.sqrt(D)

    def run(attn, packed, k_scale_float):
        out = NF.segmented_attention(
            q, k_cache=attn.k_cache, v_cache=attn.v_cache, block_tables=table,
            prior_tokens=prior_t, block_size=BLOCK, kv_segment_size=2048,
            scale=scaling / k_scale_float, sliding_window=512, tp_q=True, tp_out=True,
            fp8_packed=packed,
        )
        return out / k_scale_float if k_scale_float != 1.0 else out  # Ergo divides by v_scale_float

    ref = run(bf16, False, 1.0)
    want = run(rounded, False, 1.0)
    got = run(fp8, True, scale)
    assert _rel_err(got, want) < 2e-2, "packed read differs from the same FP8 values in BF16"
    assert _rel_err(got, ref) < 8e-2, "FP8 KV error against BF16 is larger than expected"


class _OneRankGroup:
    """A DCP group of one rank: the collectives are identities."""

    ranks = (0,)

    def all_gather(self, x, dim=0):
        return x

    def reduce_scatter(self, x, dim=0):
        return x


@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_global_prefill_reads_packed_cache_with_dequant_scales(scale):
    """segmented_attention_cp (global layers): packed FP8 with k/v dequant = 1 / write scale."""
    torch.manual_seed(2)
    prior, s_q, n_heads = 64, 64, 2
    tokens = prior + s_q
    block_ids = [1, 3, 8, 10]
    k = torch.randn(tokens, D, dtype=torch.bfloat16)
    v = torch.randn(tokens, D, dtype=torch.bfloat16)
    q = torch.randn(n_heads, s_q, D, dtype=torch.bfloat16)

    bf16 = _attn(packed=False, fp8=False)
    fp8 = _attn(packed=True, fp8=True, scale=scale)
    _fill(bf16, k, v, block_ids)
    _fill(fp8, k, v, block_ids)
    table = torch.tensor([block_ids], dtype=torch.int32)
    dequant = torch.full((128, 1), 1.0 / scale, dtype=torch.float32)

    def run(attn, packed):
        return NF.segmented_attention_cp(
            q=q, k_cache=attn.k_cache, v_cache=attn.v_cache, block_tables=table,
            prior_tokens=torch.tensor(prior), block_size=BLOCK,
            cp_rank=torch.zeros(1, 1, dtype=torch.int32), cp_world_size=1,
            cp_kv_cache_interleave_size=BLOCK, cp_group=_OneRankGroup(),
            scale=1.0 / math.sqrt(D), tp_q=True, tp_out=True,
            fp8_packed=packed,
            k_scale=dequant if packed else None,
            v_scale=dequant if packed else None,
        )

    ref, got = run(bf16, False), run(fp8, True)
    assert torch.isfinite(got.float()).all()
    assert _rel_err(got, ref) < 8e-2, "packed FP8 DCP prefill differs from BF16 beyond FP8 error"
