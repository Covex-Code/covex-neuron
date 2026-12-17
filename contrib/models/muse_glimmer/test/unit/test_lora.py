# SPDX-License-Identifier: Apache-2.0
import sys
from pathlib import Path

import pytest
import torch

SRC = Path(__file__).resolve().parents[2] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from lora import MuseGlimmerHFToVLLM, lora_contribution  # noqa: E402


def test_hf_to_vllm_mapper_renames_nested_language_model_paths():
    mapper = MuseGlimmerHFToVLLM()
    rename = mapper.get_rename_mapper()
    assert rename.map_name("model.language_model.layers.0.self_attn.q_proj") == (
        "model.layers.0.self_attn.q_proj"
    )
    assert rename.map_name("language_model.layers.2.mlp.gate_proj") == (
        "model.layers.2.mlp.gate_proj"
    )
    assert rename.map_name("model.layers.1.mlp.up_proj") == "model.layers.1.mlp.up_proj"


def test_lora_contribution_prefill_uses_single_adapter_fast_path():
    torch.manual_seed(0)
    x = torch.randn(5, 8)
    lora_a = torch.randn(3, 8, 2)
    lora_b = torch.randn(3, 2, 6)
    adapter_ids = torch.tensor([2, 2, 2, 2, 2], dtype=torch.int64)
    out = lora_contribution(x, lora_a, lora_b, adapter_ids, is_prefill=True)
    expected = (x @ lora_a[2]) @ lora_b[2]
    torch.testing.assert_close(out, expected)
    # Prefill uses only the first token's slot, as the runner guarantees one
    # adapter for the whole prefill sequence.
    mixed_ids = torch.tensor([2, 0, 1, 0, 1], dtype=torch.int64)
    torch.testing.assert_close(
        lora_contribution(x, lora_a, lora_b, mixed_ids, is_prefill=True),
        expected,
    )


def test_lora_contribution_decode_selects_slot_per_token():
    torch.manual_seed(1)
    x = torch.randn(4, 8)
    lora_a = torch.randn(3, 8, 2)
    lora_b = torch.randn(3, 2, 6)
    lora_a[0].zero_()
    lora_b[0].zero_()
    ids = torch.tensor([2, 0, 1, 2], dtype=torch.int64)
    out = lora_contribution(x, lora_a, lora_b, ids, is_prefill=False)
    expected = torch.stack(
        [(x[i] @ lora_a[ids[i]]) @ lora_b[ids[i]] for i in range(4)]
    )
    torch.testing.assert_close(out, expected)
    # Slot 0 is the zero base slot; its contribution must be zero.
    assert torch.count_nonzero(out[1]) == 0


def test_lora_contribution_decode_expands_single_adapter_id():
    torch.manual_seed(2)
    x = torch.randn(3, 8)
    lora_a = torch.randn(2, 8, 2)
    lora_b = torch.randn(2, 2, 6)
    out = lora_contribution(
        x, lora_a, lora_b, torch.tensor([1]), is_prefill=False
    )
    expected = (x @ lora_a[1]) @ lora_b[1]
    torch.testing.assert_close(out, expected)


def test_lora_contribution_returns_none_without_weights_or_ids():
    x = torch.randn(2, 4)
    a = torch.randn(2, 4, 1)
    b = torch.randn(2, 1, 3)
    ids = torch.tensor([1, 1])
    assert lora_contribution(x, None, b, ids, is_prefill=False) is None
    assert lora_contribution(x, a, None, ids, is_prefill=False) is None
    assert lora_contribution(x, a, b, None, is_prefill=False) is None


def test_lora_contribution_decode_rejects_mismatched_token_count():
    x = torch.randn(3, 4)
    a = torch.randn(2, 4, 1)
    b = torch.randn(2, 1, 5)
    with pytest.raises(ValueError, match="adapter_ids"):
        lora_contribution(
            x, a, b, torch.tensor([1, 0]), is_prefill=False
        )
