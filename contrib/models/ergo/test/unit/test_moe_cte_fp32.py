# SPDX-License-Identifier: Apache-2.0
"""The prefill MoE kernel sums a token's experts in fp32 (SemiAnalysis SA-3), NKI simulator.

Blocks of 256 slots, two per local expert: core 0 owns slots 0-127 of a block, core 1
slots 128-255. With routing weights [1, 2**-12] the second expert's share is below bf16's
precision relative to the first: a bf16 running sum drops it, an fp32 one keeps it."""

import os

import numpy as np
import pytest
import torch

nki = pytest.importorskip("nki")
pytest.importorskip("nkilib")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")  # two programs = the two physical cores

from ergo_neuron.kernels.moe_cte import ergo_moe_cte_kernel

T, H, I, E, B, EPS = 512, 512, 256, 2, 256, 1e-6


def inputs(seed=0):
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(T, H, generator=g) * 0.5).bfloat16()
    up = (torch.randn(E, H, I, generator=g) * 4).clamp(-200, 200).to(torch.float8_e4m3fn)
    dn = (torch.randn(E, I, H, generator=g) * 4).clamp(-200, 200).to(torch.float8_e4m3fn)
    up_s = torch.full((E, I), 2.0**-6) * torch.randint(1, 3, (E, I), generator=g)
    dn_s = torch.full((E, H), 2.0**-8) * torch.randint(1, 3, (E, H), generator=g)
    norm = 1 + 0.1 * torch.randn(E, H, generator=g)
    return x, up, dn, up_s, dn_s, norm


def run(w, x, up, dn, up_s, dn_s, norm, **kw):
    """``w``: ``[T, E]`` routing weights, 0 = not routed. Each expert's routed tokens, in
    shuffled order, fill blocks of ``B`` slots; the last block is padded with -1."""
    perm = torch.randperm(T, generator=torch.Generator().manual_seed(2)).tolist()
    tok, blk = [], []
    for e in range(E):
        ids = [t for t in perm if w[t, e] != 0]
        for i in range(0, len(ids), B):
            tok += ids[i:i + B] + [-1] * (B - len(ids[i:i + B]))
            blk.append(e)
    cond = torch.tensor([1] * len(blk) + [0, 0], dtype=torch.int32)
    out = nki.simulate(ergo_moe_cte_kernel)(
        x, w.reshape(-1, 1).bfloat16(), up, torch.stack([torch.zeros_like(up_s), up_s], 1).float(),
        dn, dn_s.view(E, 1, H).float(), norm.float(), torch.tensor(tok, dtype=torch.int32),
        torch.tensor(blk, dtype=torch.int32), cond, B, 0, EPS, **kw,
    )
    out = out[0] if isinstance(out, (tuple, list)) else out
    return out if torch.is_tensor(out) else torch.as_tensor(np.asarray(out))


def reference(w, x, up, dn, up_s, dn_s, norm):
    """float64, except the bf16 activations, rounded from fp32 sums as the kernel's are."""
    ref = torch.zeros(T, H, dtype=torch.float64)
    for e in range(E):
        h = (x.float() @ up[e].float()).bfloat16().double() * up_s[e].double()
        a = torch.relu(h).square().bfloat16().double()
        y = (a @ dn[e].double()) * dn_s[e].double()
        y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + EPS) * norm[e].double()
        ref += y * w[:, e:e + 1].double()
    return ref


def routed_weights():
    """About 70% of tokens per expert: two blocks each, the second part padding."""
    g = torch.Generator().manual_seed(1)
    w = (torch.rand(T, E, generator=g) + 0.2).bfloat16().float()
    return torch.where(torch.rand(T, E, generator=g) < 0.7, w, torch.zeros(T, E))


def rel_err(out, ref):
    return ((out.double() - ref).norm() / ref.norm()).item()


def test_output_is_fp32_and_matches_reference():
    args, w = inputs(), routed_weights()
    out = run(w, *args)
    assert out.dtype == torch.float32
    rel = rel_err(out, reference(w, *args))
    assert rel < 1e-5, rel  # fp32 sums: ~1e-7; the bf16 sum is ~3e-3


def test_small_second_expert_survives_the_sum():
    args = inputs()
    eps = 2.0**-12  # below bf16's relative precision (2**-9): a bf16 sum loses it
    both = run(torch.tensor([[1.0, eps]]).expand(T, E), *args).double()
    first = run(torch.tensor([[1.0, 0.0]]).expand(T, E), *args).double()
    second = run(torch.tensor([[0.0, 1.0]]).expand(T, E), *args).double()
    want = eps * second
    rel = ((both - first - want).norm() / want.norm()).item()
    assert rel < 1e-2, rel


def test_flag_off_sums_in_bf16_as_before():
    args, w = inputs(), routed_weights()
    out = run(w, *args, fp32_acc=False)
    assert out.dtype == torch.bfloat16
    rel = rel_err(out, reference(w, *args))
    assert rel < 1e-2, rel
