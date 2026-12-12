# SPDX-License-Identifier: Apache-2.0
"""CPU test: the DSpark drafter matches a plain-torch reference of vLLM's qwen3_dspark math.

The reference below is written from vLLM 0.32 ``qwen3_dspark.py`` / ``qwen3_dflash.py``
and the DSpark speculator (``sample_from_anchor``), not from the module under test:
it recomputes every draft from the full token history, with full attention
over the context in the window, a causal query block ``[anchor, mask x (K-1)]``
and greedy sequential Markov sampling. The drafter instead keeps its K/V in a
ring that it fills step by step. Small random weights, one TP rank, FP32.
"""

import types

import pytest
import torch
from safetensors.torch import save_file

import vllm_neuron.nn as neuron_nn
from vllm_neuron.model.qwen3 import dflash_model, dspark_model
from vllm_neuron.model.qwen3 import model as qwen3_model
from vllm_neuron.model.qwen3.dspark_model import (
    DSparkQwen3ForCausalLM,
    dspark_ring_window,
)
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint

V, H, I, L, NH, NKV, HD, NAUX, R = 96, 64, 96, 2, 4, 2, 16, 2, 8
K = 4  # block_size = drafts per step
MASK = 3
EPS = 1e-6
THETA = 10000.0


class _OneRank:
    world_size, rank_in_group, device_group = 1, 0, None
    rank_in_group_tensor = torch.tensor([0], dtype=torch.int32)

    def all_reduce(self, x):
        return x


@pytest.fixture(autouse=True)
def one_rank(monkeypatch):
    for mod in (qwen3_model, dflash_model, dspark_model):
        monkeypatch.setattr(mod, "get_tp_group", lambda: _OneRank())


def _hf_config(window, slots):
    return {
        "architectures": ["DSparkDraftModel"],
        "vocab_size": V, "hidden_size": H, "intermediate_size": I, "num_hidden_layers": L,
        "num_attention_heads": NH, "num_key_value_heads": NKV, "head_dim": HD,
        "rms_norm_eps": EPS, "rope_theta": THETA, "torch_dtype": torch.float32,
        "block_size": K, "sliding_window": 64,
        "dflash_config": {"mask_token_id": MASK, "target_layer_ids": [0, 1], "markov_rank": R},
        "dspark_window": window, "dspark_ring_slots": slots,
    }


def _checkpoint(seed):
    g = torch.Generator().manual_seed(seed)

    def w(*shape, scale=None):
        return torch.randn(*shape, generator=g) * (scale if scale else shape[-1] ** -0.5)

    t = {
        "fc.weight": w(H, NAUX * H),
        "hidden_norm.weight": 1 + 0.1 * w(H, scale=1),
        "norm.weight": 1 + 0.1 * w(H, scale=1),
        "markov_head.markov_w1.weight": w(V, R, scale=1.0),
        "markov_head.markov_w2.weight": w(V, R),
        # Shipped in the checkpoint; this drafter does not load it.
        "confidence_head.proj.weight": w(1, H + R),
        "confidence_head.proj.bias": w(1, scale=1),
    }
    for i in range(L):
        p = f"layers.{i}"
        t[f"{p}.self_attn.q_proj.weight"] = w(NH * HD, H)
        t[f"{p}.self_attn.k_proj.weight"] = w(NKV * HD, H)
        t[f"{p}.self_attn.v_proj.weight"] = w(NKV * HD, H)
        t[f"{p}.self_attn.o_proj.weight"] = w(H, NH * HD)
        t[f"{p}.self_attn.q_norm.weight"] = 1 + 0.1 * w(HD, scale=1)
        t[f"{p}.self_attn.k_norm.weight"] = 1 + 0.1 * w(HD, scale=1)
        t[f"{p}.mlp.gate_proj.weight"] = w(I, H)
        t[f"{p}.mlp.up_proj.weight"] = w(I, H)
        t[f"{p}.mlp.down_proj.weight"] = w(H, I)
        t[f"{p}.input_layernorm.weight"] = 1 + 0.1 * w(H, scale=1)
        t[f"{p}.post_attention_layernorm.weight"] = 1 + 0.1 * w(H, scale=1)
    return {k: v.contiguous() for k, v in t.items()}


def _target(seed):
    g = torch.Generator().manual_seed(seed + 1)
    lm_head = neuron_nn.ColumnParallelLinear(H, V, bias=False, dtype=torch.float32)
    with torch.no_grad():
        lm_head.weight.copy_(torch.randn(V, H, generator=g) * H**-0.5)
    embed = types.SimpleNamespace(weight=torch.nn.Parameter(torch.randn(V, H, generator=g)))
    return types.SimpleNamespace(model=types.SimpleNamespace(embed_tokens=embed), lm_head=lm_head)


def _drafter(tmp_path, ckpt, target, window, slots):
    tmp_path.mkdir(parents=True, exist_ok=True)
    save_file(ckpt, str(tmp_path / "model.safetensors"))
    m = DSparkQwen3ForCausalLM.from_configs(_hf_config(window, slots), start_layer_idx=0)
    result = SafetensorsCheckpoint(str(tmp_path)).load_sharded(
        0, 1, m, m.checkpoint_mappings(), torch.device("cpu"), strict=False
    )
    m.assign_checkpoint(result, torch.device("cpu"))
    m.alias_target_head(target)
    m.model.allocate_ring(torch.device("cpu"))
    m.num_speculative_tokens = K
    m._return_logits = True
    return m


# -- reference ------------------------------------------------------------------


def _rms(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w


def _rope(x, pos):  # x [T, heads, HD]
    inv = 1.0 / THETA ** (torch.arange(0, HD, 2, dtype=torch.float32) / HD)
    f = pos.float()[:, None] * inv[None, :]
    emb = torch.cat([f, f], dim=-1)[:, None, :]
    rot = torch.cat([-x[..., HD // 2 :], x[..., : HD // 2]], dim=-1)
    return x * emb.cos() + rot * emb.sin()


def reference(ck, target, history, anchor, anchor_pos, window):
    """Base logits [K, V] and greedy drafts [K] for one request.

    ``history`` maps each context position (< anchor_pos) to its aux states.
    """
    ctx_pos = torch.tensor(sorted(history), dtype=torch.long)
    ctx = torch.stack([history[int(p)] for p in ctx_pos]) if len(ctx_pos) else torch.zeros(0, NAUX * H)
    ctx = _rms(ctx @ ck["fc.weight"].T, ck["hidden_norm.weight"])
    q_pos = anchor_pos + torch.arange(K)
    emb = target.model.embed_tokens.weight
    x = emb[torch.tensor([anchor] + [MASK] * (K - 1))]
    g = NH // NKV
    for i in range(L):
        p = f"layers.{i}"
        h = _rms(x, ck[f"{p}.input_layernorm.weight"])
        q = _rms((h @ ck[f"{p}.self_attn.q_proj.weight"].T).view(K, NH, HD), ck[f"{p}.self_attn.q_norm.weight"])
        kb = _rms((h @ ck[f"{p}.self_attn.k_proj.weight"].T).view(K, NKV, HD), ck[f"{p}.self_attn.k_norm.weight"])
        vb = (h @ ck[f"{p}.self_attn.v_proj.weight"].T).view(K, NKV, HD)
        kc = _rms((ctx @ ck[f"{p}.self_attn.k_proj.weight"].T).view(-1, NKV, HD), ck[f"{p}.self_attn.k_norm.weight"])
        vc = (ctx @ ck[f"{p}.self_attn.v_proj.weight"].T).view(-1, NKV, HD)
        q, kb, kc = _rope(q, q_pos), _rope(kb, q_pos), _rope(kc, ctx_pos)
        keys, vals = torch.cat([kc, kb]), torch.cat([vc, vb])
        key_pos = torch.cat([ctx_pos, q_pos])
        out = torch.zeros(K, NH, HD)
        for j in range(K):
            see = (key_pos <= q_pos[j]) & (key_pos > q_pos[j] - window)
            for hh in range(NH):
                s = (keys[see, hh // g] @ q[j, hh]) * HD**-0.5
                out[j, hh] = torch.softmax(s, 0) @ vals[see, hh // g]
        x = x + out.reshape(K, NH * HD) @ ck[f"{p}.self_attn.o_proj.weight"].T
        h = _rms(x, ck[f"{p}.post_attention_layernorm.weight"])
        mlp = torch.nn.functional.silu(h @ ck[f"{p}.mlp.gate_proj.weight"].T) * (h @ ck[f"{p}.mlp.up_proj.weight"].T)
        x = x + mlp @ ck[f"{p}.mlp.down_proj.weight"].T
    base = _rms(x, ck["norm.weight"]) @ target.lm_head.weight.T
    drafts, prev = [], anchor
    for i in range(K):
        bias = ck["markov_head.markov_w2.weight"] @ ck["markov_head.markov_w1.weight"][prev]
        prev = int(torch.argmax(base[i] + bias))
        drafts.append(prev)
    return base, drafts


# -- driving the drafter like the runner ----------------------------------------


class _Req:
    def __init__(self, slot, prompt_len, seed, cached=0):
        """``cached`` leading prompt tokens come from the prefix cache: the target
        computes no hidden states for them, so the drafter has no context there."""
        self.slot = slot
        self.g = torch.Generator().manual_seed(seed)
        self.history = {}
        self.rows = [
            (p, torch.randn(NAUX * H, generator=self.g)) for p in range(cached, prompt_len)
        ]
        self.raw = [int(torch.randint(5, V, (1,), generator=self.g))]  # sampled after prefill
        self.anchor_pos = prompt_len

    def verify(self, drafts, accept):
        """Next step's rows: the anchor and K drafts; ``accept`` drafts accepted."""
        anchor = self.raw[-1]
        tokens = [anchor] + drafts
        self.rows = [(self.anchor_pos + j, torch.randn(NAUX * H, generator=self.g)) for j in range(K + 1)]
        bonus = int(torch.randint(5, V, (1,), generator=self.g))
        self.raw = tokens[1 : accept + 1] + [bonus] + [-1] * (K - accept)
        self.verify_accept = accept

    @property
    def anchor(self):
        return [t for t in self.raw if t != -1][-1]


def _step(m, reqs, pad_rows=2, verify=False):
    pos, aux, last = [], [], []
    for r in reqs:
        for p, a in r.rows:
            pos.append(p)
            aux.append(a)
        last.append(len(pos) - 1)
    g = torch.Generator().manual_seed(99)
    for _ in range(pad_rows):  # bucket padding: garbage that must not reach any ring
        pos.append(3)
        aux.append(100 * torch.randn(NAUX * H, generator=g))
    raw = torch.tensor([r.raw for r in reqs], dtype=torch.int32)
    out, drafts, base = m(
        target_positions=torch.tensor(pos),
        target_hidden_states=torch.stack(aux),
        last_token_indices=torch.tensor(last),
        attn_metadata={},
        raw_sampled_token_ids=raw,
        prev_sampled_token_ids=None,
        prev_num_draft_tokens=None,
        req_indices_per_token=None,
        cur_num_draft_tokens=torch.full((len(reqs),), K, dtype=torch.int32) if verify else None,
        ring_slots=torch.tensor([r.slot for r in reqs], dtype=torch.int32),
    )
    # What the target has now really seen: rows up to and including the last accepted.
    for r in reqs:
        n_ctx = len(r.rows) if not verify else r.verify_accept + 1
        for p, a in r.rows[:n_ctx]:
            r.history[p] = a
        if verify:
            r.anchor_pos = r.rows[0][0] + r.verify_accept + 1
    return out, drafts, base


@pytest.mark.parametrize("window", [8, 64])
def test_drafter_matches_reference_across_steps(tmp_path, window):
    ck, target = _checkpoint(0), _target(0)
    m = _drafter(tmp_path, ck, target, window=window, slots=3)
    # Request 0 has a prompt longer than the ring at window 8 (ring = 8 + 4).
    reqs = [_Req(slot=2, prompt_len=20, seed=1), _Req(slot=0, prompt_len=5, seed=2)]
    accepts = [[2, 0], [4, 1], [0, 3]]
    for step in range(len(accepts) + 1):
        verify = step > 0
        out, drafts, base = _step(m, reqs, verify=verify)
        for b, r in enumerate(reqs):
            ref_base, ref_drafts = reference(ck, target, r.history, r.anchor, r.anchor_pos, window)
            torch.testing.assert_close(base[b], ref_base, atol=2e-4, rtol=2e-4)
            assert drafts[b].tolist() == ref_drafts, f"step {step} request {b}"
            assert out[b, 0].item() == r.anchor
        if step < len(accepts):
            for b, (r, a) in enumerate(zip(reqs, accepts[step])):
                r.verify(drafts[b].tolist(), a)


def test_reused_slot_does_not_read_the_previous_request(tmp_path):
    """A request that starts after a prefix-cache hit stores no context for the
    cached positions; the previous owner's rows there must not be read."""
    ck, target = _checkpoint(3), _target(3)
    m = _drafter(tmp_path, ck, target, window=64, slots=1)
    _step(m, [_Req(slot=0, prompt_len=30, seed=4)])
    m.model.free_slot(0)
    fresh = _Req(slot=0, prompt_len=6, seed=5, cached=2)
    _, drafts, base = _step(m, [fresh])
    ref_base, ref_drafts = reference(ck, target, fresh.history, fresh.anchor, 6, 64)
    torch.testing.assert_close(base[0], ref_base, atol=2e-4, rtol=2e-4)
    assert drafts[0].tolist() == ref_drafts


def test_markov_head_changes_the_drafts(tmp_path):
    """Guard against a silently dropped Markov term: zeroing it changes the drafts."""
    ck, target = _checkpoint(6), _target(6)
    ck_flat = dict(ck)
    ck_flat["markov_head.markov_w2.weight"] = torch.zeros_like(ck["markov_head.markov_w2.weight"])
    a = _step(_drafter(tmp_path / "a", ck, target, 64, 1), [_Req(0, 9, seed=7)])[1]
    b = _step(_drafter(tmp_path / "b", ck_flat, target, 64, 1), [_Req(0, 9, seed=7)])[1]
    assert a.tolist() != b.tolist()


def test_checkpoint_with_an_unmapped_tensor_is_refused(tmp_path):
    ck = _checkpoint(8)
    ck["layers.0.self_attn.sinks"] = torch.zeros(NH)
    with pytest.raises(ValueError, match="does not map"):
        _drafter(tmp_path, ck, _target(8), 64, 1)


def test_ring_window_is_the_requested_one_capped_by_the_trained_one():
    cfg = types.SimpleNamespace(sliding_window=32768)
    assert dspark_ring_window(cfg, 4096) == 4096
    assert dspark_ring_window(cfg, None) == 32768
    assert dspark_ring_window(cfg, 65536) == 32768
