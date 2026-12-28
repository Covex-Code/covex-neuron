# SPDX-License-Identifier: Apache-2.0
"""TP/EP sharding plan for GLM-5.4 on Trainium2 (P2).

GLM-5.4's released shapes divide cleanly for one ``trn2.48xlarge``:
TP=64 (64 logical NeuronCores at LNC=2) gives one attention head per rank,
192 dense-MLP channels, 32 MoE intermediate channels, and 2,420 vocab rows;
EP shards the 256 routed experts evenly (4 per rank at EP=64). The P2 plan
validates these divisibilities and exposes the per-rank slices; P3 maps them
onto the Neuron kernels.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import GlmLoopTextConfig


@dataclass(frozen=True)
class GlmLoopParallelPlan:
    tp_size: int
    tp_rank: int
    ep_size: int
    ep_rank: int
    hidden_size: int
    vocab_size: int
    num_attention_heads: int
    num_key_value_heads: int
    intermediate_size: int
    moe_intermediate_size: int
    n_routed_experts: int

    @classmethod
    def from_config(
        cls,
        config: GlmLoopTextConfig,
        *,
        tp_size: int = 1,
        tp_rank: int = 0,
        ep_size: int | None = None,
        ep_rank: int = 0,
    ) -> "GlmLoopParallelPlan":
        if ep_size is None:
            ep_size = tp_size
        if tp_size < 1 or not 0 <= tp_rank < tp_size:
            raise ValueError(
                f"Invalid TP rank {tp_rank} for tp_size={tp_size}"
            )
        if ep_size < 1 or not 0 <= ep_rank < ep_size:
            raise ValueError(
                f"Invalid EP rank {ep_rank} for ep_size={ep_size}"
            )
        divisibility = {
            "hidden_size": config.hidden_size,
            "vocab_size": config.vocab_size,
            "num_attention_heads": config.num_attention_heads,
            "num_key_value_heads": config.num_key_value_heads,
            "intermediate_size": config.intermediate_size,
            "moe_intermediate_size": config.moe_intermediate_size,
        }
        for field, value in divisibility.items():
            if value % tp_size:
                raise ValueError(
                    f"GLM-5.4 {field}={value} is not divisible by tp_size={tp_size}"
                )
        if config.n_routed_experts % ep_size:
            raise ValueError(
                f"GLM-5.4 n_routed_experts={config.n_routed_experts} is not "
                f"divisible by ep_size={ep_size}"
            )
        return cls(
            tp_size=tp_size,
            tp_rank=tp_rank,
            ep_size=ep_size,
            ep_rank=ep_rank,
            hidden_size=config.hidden_size,
            vocab_size=config.vocab_size,
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
            intermediate_size=config.intermediate_size,
            moe_intermediate_size=config.moe_intermediate_size,
            n_routed_experts=config.n_routed_experts,
        )

    @property
    def attention_heads_per_rank(self) -> int:
        return self.num_attention_heads // self.tp_size

    @property
    def kv_heads_per_rank(self) -> int:
        return self.num_key_value_heads // self.tp_size

    @property
    def vocab_per_rank(self) -> int:
        return self.vocab_size // self.tp_size

    @property
    def dense_intermediate_per_rank(self) -> int:
        return self.intermediate_size // self.tp_size

    @property
    def moe_intermediate_per_rank(self) -> int:
        return self.moe_intermediate_size // self.tp_size

    @property
    def experts_per_rank(self) -> int:
        return self.n_routed_experts // self.ep_size

    @property
    def expert_range(self) -> tuple[int, int]:
        start = self.ep_rank * self.experts_per_rank
        return start, start + self.experts_per_rank


__all__ = ["GlmLoopParallelPlan"]
