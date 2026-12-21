# SPDX-License-Identifier: Apache-2.0
"""CPU tests for Ergo's FP32 TP/EP collective reductions (VLLM_NEURON_ERGO_FP32_COLLECTIVES)."""

import types

import pytest
import torch

import vllm_neuron.envs as envs
import vllm_neuron.functional as NF
from ergo_neuron import reduce as _reduce
from ergo_neuron.model import ErgoAttention, ErgoDecoderLayer


@pytest.fixture(autouse=True)
def _disable_default_fp32_reduce(monkeypatch):
    """Isolate VLLM_NEURON_ERGO_FP32_COLLECTIVES from VLLM_NEURON_ERGO_FP32_REDUCE."""
    monkeypatch.setattr(_reduce, "_MODE", "off")


class _RingTpGroup:
    """Simulates a multi-hop Neuron ring collective that rounds in the input tensor's dtype
    at every hop and returns a new tensor out-of-place (without mutating the caller's buffer).
    """

    def __init__(self, world_size: int = 64, peer_delta: float = 0.002):
        self.world_size = world_size
        self.peer_delta = peer_delta
        self.calls: list[tuple[str, torch.dtype]] = []

    def all_gather(self, x: torch.Tensor, dim: int = 0) -> torch.Tensor:
        self.calls.append(("all_gather", x.dtype))
        return x.repeat(*([self.world_size if i == dim else 1 for i in range(x.ndim)]))

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        self.calls.append(("all_reduce", x.dtype))
        acc = x.clone()
        step = torch.full_like(acc, self.peer_delta)
        for _ in range(self.world_size - 1):
            acc = (acc + step).to(x.dtype)
        return acc

    def reduce_scatter(self, x: torch.Tensor, dim: int = 0) -> torch.Tensor:
        self.calls.append(("reduce_scatter", x.dtype))
        acc = x.clone()
        step = torch.full_like(acc, self.peer_delta)
        for _ in range(self.world_size - 1):
            acc = (acc + step).to(x.dtype)
        return acc.chunk(self.world_size, dim=dim)[0]


def test_env_flag_defaults_off_and_toggles(monkeypatch):
    monkeypatch.delenv("VLLM_NEURON_ERGO_FP32_COLLECTIVES", raising=False)
    assert envs.VLLM_NEURON_ERGO_FP32_COLLECTIVES is False

    monkeypatch.setenv("VLLM_NEURON_ERGO_FP32_COLLECTIVES", "1")
    assert envs.VLLM_NEURON_ERGO_FP32_COLLECTIVES is True

    monkeypatch.setenv("VLLM_NEURON_ERGO_FP32_COLLECTIVES", "true")
    assert envs.VLLM_NEURON_ERGO_FP32_COLLECTIVES is True

    monkeypatch.setenv("VLLM_NEURON_ERGO_FP32_COLLECTIVES", "0")
    assert envs.VLLM_NEURON_ERGO_FP32_COLLECTIVES is False

    monkeypatch.setenv("VLLM_NEURON_ERGO_FP32_COLLECTIVES", "false")
    assert envs.VLLM_NEURON_ERGO_FP32_COLLECTIVES is False


def test_module_init_captures_flag_as_bool(monkeypatch):
    """Reading the flag once in __init__ keeps forward() free of os.getenv() during torch.compile."""
    import types

    import vllm.distributed.parallel_state as vllm_ps
    from ergo_neuron import attention as ergo_attention
    from ergo_neuron import model as ergo_model
    from ergo_neuron.config import ErgoConfig, ErgoHFConfig

    dummy_group = types.SimpleNamespace(world_size=1, rank_in_group=0)
    monkeypatch.setattr(ergo_model, "get_tp_group", lambda: dummy_group)
    monkeypatch.setattr(ergo_attention, "get_tp_group", lambda: dummy_group)
    monkeypatch.setattr(vllm_ps, "get_dcp_group", lambda: dummy_group)

    cfg = ErgoConfig.from_configs(
        ErgoHFConfig(
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            first_dense_intermediate_size=64,
            moe_intermediate_size=32,
            shared_intermediate_size=64,
            num_experts=4,
            num_experts_per_tok=2,
        )
    )
    with torch.device("meta"):
        monkeypatch.delenv("VLLM_NEURON_ERGO_FP32_COLLECTIVES", raising=False)
        layer_off = ErgoDecoderLayer(cfg, layer_idx=0)
        assert layer_off.fp32_collectives is False
        assert layer_off.self_attn.fp32_collectives is False

        monkeypatch.setenv("VLLM_NEURON_ERGO_FP32_COLLECTIVES", "1")
        layer_on = ErgoDecoderLayer(cfg, layer_idx=0)
        assert layer_on.fp32_collectives is True
        assert layer_on.self_attn.fp32_collectives is True


@pytest.mark.parametrize("is_decode", [True, False])
def test_moe_ffn_reduces_in_fp32_and_preserves_sub_ulp_partials(monkeypatch, is_decode):
    """At 1.0, BF16 ULP is 1/128 = 0.0078125, so 63 peer additions of 0.002 each round
    back to 1.0 at every BF16 ring hop (losing +0.126 completely). FP32 preserves the sum.
    """
    H = 16
    tokens_per_rank = 2

    class _StubMoE:
        def __call__(self, x, token_mask=None):
            routed = torch.ones(x.shape[0], H, dtype=torch.float32)
            shared = torch.ones(x.shape[0], H, dtype=torch.bfloat16)
            return routed, shared

        def shared_norm(self, s):
            return torch.zeros_like(s)

    def _run(flag_val: str | None):
        if flag_val is None:
            monkeypatch.delenv("VLLM_NEURON_ERGO_FP32_COLLECTIVES", raising=False)
        else:
            monkeypatch.setenv("VLLM_NEURON_ERGO_FP32_COLLECTIVES", flag_val)
        tp = _RingTpGroup(world_size=64, peer_delta=0.002)
        layer = types.SimpleNamespace(
            world_size=64,
            tp_group=tp,
            fp32_collectives=envs.VLLM_NEURON_ERGO_FP32_COLLECTIVES,
            dense=False,
            dtype=torch.bfloat16,
            mlp=_StubMoE(),
        )
        x = torch.ones(tokens_per_rank, H, dtype=torch.bfloat16)
        out = ErgoDecoderLayer._ffn(layer, x, is_decode=is_decode)
        return out, tp.calls

    out_fp32, calls_fp32 = _run("1")
    expected_op = "all_reduce" if is_decode else "reduce_scatter"
    assert calls_fp32[-1] == (expected_op, torch.float32)
    assert out_fp32.dtype == torch.float32
    torch.testing.assert_close(
        out_fp32,
        torch.full((tokens_per_rank, H), 1.0 + 63 * 0.002, dtype=torch.float32),
        atol=1e-5,
        rtol=1e-5,
    )

    out_bf16, calls_bf16 = _run(None)
    assert calls_bf16[-1] == (expected_op, torch.bfloat16)
    # Under BF16 hop-by-hop rounding, 1.0 + bf16(0.002) == 1.0 at all 63 hops.
    assert torch.all(out_bf16 == 1.0)


@pytest.mark.parametrize("is_decode", [True, False])
def test_dense_ffn_reduces_in_fp32_and_respects_default_off(monkeypatch, is_decode):
    H = 16
    tokens_per_rank = 2

    def _run(flag_val: str | None):
        if flag_val is None:
            monkeypatch.delenv("VLLM_NEURON_ERGO_FP32_COLLECTIVES", raising=False)
        else:
            monkeypatch.setenv("VLLM_NEURON_ERGO_FP32_COLLECTIVES", flag_val)
        tp = _RingTpGroup(world_size=64, peer_delta=0.002)
        layer = types.SimpleNamespace(
            world_size=64,
            tp_group=tp,
            fp32_collectives=envs.VLLM_NEURON_ERGO_FP32_COLLECTIVES,
            dense=True,
            dtype=torch.bfloat16,
            mlp=lambda x: torch.ones(x.shape[0], H, dtype=torch.bfloat16),
        )
        x = torch.ones(tokens_per_rank, H, dtype=torch.bfloat16)
        out = ErgoDecoderLayer._ffn(layer, x, is_decode=is_decode)
        return out, tp.calls

    out_fp32, calls_fp32 = _run("1")
    expected_op = "all_reduce" if is_decode else "reduce_scatter"
    assert calls_fp32[-1] == (expected_op, torch.float32)
    torch.testing.assert_close(
        out_fp32,
        torch.full((tokens_per_rank, H), 1.0 + 63 * 0.002, dtype=torch.float32),
        atol=1e-5,
        rtol=1e-5,
    )

    out_bf16, calls_bf16 = _run(None)
    assert calls_bf16[-1] == (expected_op, torch.bfloat16)
    assert torch.all(out_bf16 == 1.0)


def test_attention_prefill_and_decode_collectives_use_fp32(monkeypatch):
    H, D = 16, 4

    monkeypatch.setattr(
        NF,
        "qkv_proj",
        lambda hidden, **kw: torch.ones(1, hidden.shape[1], 3 * D, dtype=torch.bfloat16),
    )
    monkeypatch.setattr(
        NF,
        "flash_attention",
        lambda q, k, v, **kw: torch.ones(q.shape[1], q.shape[0] * D, dtype=torch.bfloat16),
    )
    monkeypatch.setattr(
        NF,
        "o_proj",
        lambda x, w, b: torch.ones(1, x.shape[1], H, dtype=torch.bfloat16),
    )
    monkeypatch.setattr(
        NF,
        "attention_decode",
        lambda X, **kw: (
            torch.ones(X.shape[0] * X.shape[1], H, dtype=torch.bfloat16),
            torch.zeros(D, X.shape[0], X.shape[1], dtype=torch.bfloat16),
            torch.zeros(X.shape[0], 1, X.shape[1], D, dtype=torch.bfloat16),
        ),
    )

    def _make_attn(tp):
        ns = types.SimpleNamespace(
            layer_name="layers.0.self_attn",
            dtype=torch.bfloat16,
            hidden_size=H,
            head_dim=D,
            num_heads_per_rank=1,
            num_kv_heads_per_rank=1,
            num_kv_groups=1,
            qkv_split=[D, 2 * D],
            eps=1e-6,
            scaling=0.5,
            sliding_window=None,
            dcp_size=1,
            dcp_group=None,
            world_size=64,
            tp_group=tp,
            fp32_collectives=envs.VLLM_NEURON_ERGO_FP32_COLLECTIVES,
            qkv_proj_weight=torch.ones(H, 3 * D, dtype=torch.bfloat16),
            o_proj_weight=torch.ones(D, H, dtype=torch.bfloat16),
            q_norm_weight=torch.ones(D, dtype=torch.bfloat16),
            k_norm_weight=torch.ones(D, dtype=torch.bfloat16),
            k_cache=torch.zeros(4, 1, 8, D, dtype=torch.bfloat16),
            v_cache=torch.zeros(4, 1, 8, D, dtype=torch.bfloat16),
            k_scale=None,
            v_scale=None,
            k_scale_float=1.0,
            v_scale_float=1.0,
            fp8_packed=False,
            _rope=lambda pe: (torch.ones(pe[0].shape[0], D), torch.zeros(pe[0].shape[0], D)),
            _write_kv=lambda *a, **kw: None,
            _decode_write=lambda *a, **kw: None,
        )
        ns._prefill_o_proj = types.MethodType(ErgoAttention._prefill_o_proj, ns)
        ns._attention_decode_call = types.MethodType(ErgoAttention._attention_decode_call, ns)
        return ns

    md = {
        "layers.0.self_attn": {
            "slot_mapping": torch.arange(2),
            "block_size": 8,
            "block_table_tensor": torch.zeros(2, 2, dtype=torch.int32),
        }
    }
    pe = (torch.ones(64, D), torch.zeros(64, D))

    # Flag ON (=1): both prefill reduce_scatter and decode all_reduce run in FP32.
    monkeypatch.setenv("VLLM_NEURON_ERGO_FP32_COLLECTIVES", "1")
    tp_on = _RingTpGroup(world_size=64, peer_delta=0.002)
    attn_on = _make_attn(tp_on)
    pre_on = ErgoAttention.forward_prefill(attn_on, torch.ones(64, H), pe, md)
    dec_on = ErgoAttention.forward_decode(
        attn_on, torch.ones(2, H), torch.zeros(2, dtype=torch.int64), (torch.ones(2, D), torch.zeros(2, D)), md
    )
    assert tp_on.calls == [("reduce_scatter", torch.float32), ("all_reduce", torch.float32)]
    assert pre_on.dtype == torch.float32 and dec_on.dtype == torch.float32
    torch.testing.assert_close(dec_on, torch.full((2, H), 1.0 + 63 * 0.002), atol=1e-5, rtol=1e-5)

    # Default OFF (unset): restores stock BF16 collective inputs.
    monkeypatch.delenv("VLLM_NEURON_ERGO_FP32_COLLECTIVES", raising=False)
    tp_off = _RingTpGroup(world_size=64, peer_delta=0.002)
    attn_off = _make_attn(tp_off)
    pre_off = ErgoAttention.forward_prefill(attn_off, torch.ones(64, H), pe, md)
    dec_off = ErgoAttention.forward_decode(
        attn_off, torch.ones(2, H), torch.zeros(2, dtype=torch.int64), (torch.ones(2, D), torch.zeros(2, D)), md
    )
    assert tp_off.calls == [("reduce_scatter", torch.bfloat16), ("all_reduce", torch.bfloat16)]
    assert pre_off.dtype == torch.bfloat16 and dec_off.dtype == torch.bfloat16
    assert torch.all(dec_off == 1.0)
