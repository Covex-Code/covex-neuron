# SPDX-License-Identifier: Apache-2.0
"""--kv-cache-dtype-skip-layers: FP8 KV on the global layers, BF16 KV on the sliding-window layers.

The runner gives a skipped (BF16) layer a smaller block, so every layer keeps one page size:
on Ergo per rank, global FP8 32 x 256 B and sliding BF16 16 x 512 B are both 8,192 B.

    VLLM_NEURON_CPU_MODE=1 pytest test/unit/vllm/test_kv_cache_dtype_skip_layers.py
"""

from types import SimpleNamespace

import pytest
import torch
from vllm.v1 import kv_cache_interface as kci
from vllm.v1.core.kv_cache_utils import dcp_world_size_for_kv_cache_spec

from vllm_neuron.model.kv_cache import KVSpec, LayerSpec
from vllm_neuron.utils.dtype_utils import kv_cache_dtype_for_layer
from vllm_neuron.vllm import platform as neuron_platform
from vllm_neuron.vllm.platform import NeuronPlatform
from vllm_neuron.vllm.worker import neuron_model_runner as nmr
from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

FP8 = torch.float8_e4m3fn
BF16 = torch.bfloat16
LAYERS, WINDOW, D = 64, 512, 128
BLOCK, DCP, PAGE = 32, 8, 8192
SKIP_SLIDING = ["sliding_window"]


def cache_config(dtype="fp8_e4m3", skip=(), block_size=BLOCK):
    return SimpleNamespace(
        cache_dtype=dtype, kv_cache_dtype_skip_layers=list(skip), block_size=block_size
    )


# -- the dtype rule ------------------------------------------------------------


@pytest.mark.parametrize(
    "skip, index, window, want",
    [
        (SKIP_SLIDING, 0, WINDOW, "auto"),  # sliding_window token, sliding layer
        (SKIP_SLIDING, 3, None, "fp8_e4m3"),  # a global layer stays FP8
        (["3"], 3, None, "auto"),  # layer index
        (["3"], 4, WINDOW, "fp8_e4m3"),
        (["13"], 3, None, "fp8_e4m3"),  # whole indices, not substrings
        ([], 0, WINDOW, "fp8_e4m3"),  # empty list: every layer quantized
        ([], 3, None, "fp8_e4m3"),
    ],
)
def test_dtype_rule_matches_vllm_attention(skip, index, window, want):
    # vLLM's Attention layer: "auto" if ("sliding_window" in skip and the layer has a window)
    # or str(layer index) in skip, else the cache dtype.
    assert kv_cache_dtype_for_layer(cache_config("fp8_e4m3", skip), index, window) == want


def test_dtype_rule_without_the_field():
    assert kv_cache_dtype_for_layer(SimpleNamespace(cache_dtype="fp8"), 0, WINDOW) == "fp8"


# -- runner specs ---------------------------------------------------------------


def ergo_layers(window=WINDOW, sliding_head_size=D):
    """Ergo per rank: 64 layers, every 4th global, window 512, 1 KV head of 128."""
    return [
        LayerSpec(
            name=f"layers.{i}.self_attn",
            num_kv_heads=1,
            head_size=D if i % 4 == 3 else sliding_head_size,
            dtype=BF16,
            sliding_window_size=None if i % 4 == 3 else window,
        )
        for i in range(LAYERS)
    ]


def make_runner(
    dtype="fp8_e4m3", skip=(), block_size=BLOCK, layers=None, segment_buckets=(2048,)
):
    runner = NeuronModelRunner.__new__(NeuronModelRunner)
    runner.vllm_config = SimpleNamespace(
        cache_config=cache_config(dtype, skip, block_size),
        model_config=SimpleNamespace(dtype=BF16),
        parallel_config=SimpleNamespace(decode_context_parallel_size=DCP),
    )
    kv_spec = KVSpec(layers=layers if layers is not None else ergo_layers())
    runner.model = SimpleNamespace(get_kv_spec=lambda: kv_spec)
    runner.speculative_config = None
    runner.cp_world_size = DCP
    runner.neuron_config = SimpleNamespace(
        kv_segment_size_buckets=list(segment_buckets), fp8_packed_kv=True
    )
    return runner


def split(specs):
    glob = [s for n, s in specs.items() if int(n.split(".")[1]) % 4 == 3]
    sliding = [s for n, s in specs.items() if int(n.split(".")[1]) % 4 != 3]
    assert len(glob) == 16 and len(sliding) == 48
    return glob, sliding


@pytest.mark.parametrize("dtype, want", [("fp8_e4m3", FP8), ("auto", BF16)])
def test_without_skip_every_layer_has_one_dtype_and_the_cache_block(dtype, want):
    glob, sliding = split(make_runner(dtype).get_kv_cache_spec())
    assert all(type(s) is kci.FullAttentionSpec for s in glob)
    assert all(type(s) is kci.SlidingWindowSpec for s in sliding)
    assert {(s.dtype, s.block_size) for s in glob + sliding} == {(want, BLOCK)}


def test_skip_sliding_window_gives_bf16_sliding_layers_block_16(monkeypatch):
    logged = []
    monkeypatch.setattr(nmr.logger, "info", lambda msg, *args: logged.append(msg % args))
    glob, sliding = split(make_runner("fp8_e4m3", SKIP_SLIDING).get_kv_cache_spec())
    for s in glob:
        assert type(s) is kci.FullAttentionSpec
        assert (s.dtype, s.block_size, s.page_size_bytes) == (FP8, BLOCK, PAGE)
        # vLLM 0.29 shards the full-attention groups under DCP.
        assert dcp_world_size_for_kv_cache_spec(s, DCP) == DCP
    for s in sliding:
        assert type(s) is kci.SlidingWindowSpec
        assert (s.dtype, s.block_size, s.page_size_bytes) == (BF16, 16, PAGE)
        # Replicated under DCP (patches/dcp_sliding_window_patch.py).
        assert dcp_world_size_for_kv_cache_spec(s, DCP) == 1
        assert s.sliding_window == WINDOW
    assert logged == [
        "KV: 48 layers bfloat16 b16, 16 layers float8_e4m3fn b32, page 8192 B"
    ]


def test_skip_with_bf16_cache_changes_nothing():
    glob, sliding = split(make_runner("auto", SKIP_SLIDING).get_kv_cache_spec())
    assert {(s.dtype, s.block_size) for s in glob + sliding} == {(BF16, BLOCK)}


def test_skipping_a_global_layer_index_is_refused():
    with pytest.raises(ValueError, match="full-attention layer layers.3.self_attn"):
        make_runner("fp8_e4m3", ["3"]).get_kv_cache_spec()


def test_page_ratio_that_is_not_whole_is_refused():
    # Sliding BF16 head 96: 384 B per token against the FP8 page of 32 x 256 B.
    runner = make_runner("fp8_e4m3", SKIP_SLIDING, layers=ergo_layers(sliding_head_size=96))
    with pytest.raises(ValueError, match="not a whole number"):
        runner.get_kv_cache_spec()


def test_segment_bucket_not_divisible_by_the_derived_block_is_refused():
    runner = make_runner("fp8_e4m3", SKIP_SLIDING, segment_buckets=(1032, 2048))
    with pytest.raises(ValueError, match="kv_segment_size bucket"):
        runner.get_kv_cache_spec()


def test_window_not_divisible_by_the_derived_block_is_refused():
    runner = make_runner("fp8_e4m3", SKIP_SLIDING, layers=ergo_layers(window=520))
    with pytest.raises(ValueError, match="sliding window 520"):
        runner.get_kv_cache_spec()


def test_derived_block_below_16_is_refused():
    with pytest.raises(ValueError, match="below 16"):
        make_runner("fp8_e4m3", SKIP_SLIDING, block_size=16).get_kv_cache_spec()


# -- allocation -------------------------------------------------------------------

G_NAME, S_NAME = "layers.3.self_attn", "layers.0.self_attn"
NUM_BLOCKS = 6


def global_spec(**kwargs):
    return kci.FullAttentionSpec(
        block_size=BLOCK, num_kv_heads=1, head_size=D, dtype=FP8, **kwargs
    )


def sliding_spec(block_size=16, dtype=BF16):
    return kci.SlidingWindowSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=D,
        dtype=dtype,
        sliding_window=WINDOW,
    )


def kv_cache_config(g_spec, s_spec):
    """One layer of each group on one layer-outermost buffer, as vLLM 0.29 lays out equal pages."""
    page = g_spec.page_size_bytes
    tensors = [
        kci.KVCacheTensor(
            size=NUM_BLOCKS * page,
            layers=[name],
            layer_stride=NUM_BLOCKS * page,
            block_stride=page,
        )
        for name in (G_NAME, S_NAME)
    ]
    return kci.KVCacheConfig(
        num_blocks=NUM_BLOCKS,
        kv_cache_tensors=tensors,
        kv_cache_groups=[
            kci.KVCacheGroupSpec([G_NAME], g_spec),
            kci.KVCacheGroupSpec([S_NAME], s_spec),
        ],
    )


def init_runner(monkeypatch):
    runner = make_runner("fp8_e4m3", SKIP_SLIDING)
    runner.max_num_reqs = 1
    runner.max_model_len = 4096
    runner.max_num_batched_tokens = 2048
    runner.device = torch.device("cpu")
    runner.vocab_size = 8
    runner.is_pooling_model = False
    runner._block_table_groups = {}
    runner._swa_groups = {}
    runner._kv_cache_full_tensors = {}
    runner.bound = {}
    runner.model = SimpleNamespace(bind_kv_cache=runner.bound.update)
    # The block tables are not under test.
    monkeypatch.setattr(nmr, "InputBatch", lambda **kwargs: None)
    return runner


def test_mixed_dtype_views_of_one_buffer(monkeypatch):
    runner = init_runner(monkeypatch)
    caches = runner.initialize_kv_cache(kv_cache_config(global_spec(), sliding_spec()))
    assert runner.bound is not None and set(runner.bound) == {G_NAME, S_NAME}
    gk, gv = caches[G_NAME]
    sk, sv = caches[S_NAME]
    nb = NUM_BLOCKS
    assert (gk.shape, gk.dtype) == ((nb, 1, 16, D, 2), FP8)  # packed K
    assert (gv.shape, gv.dtype) == ((nb, 1, BLOCK, D), FP8)
    assert (sk.shape, sk.dtype) == ((nb, 1, 16, D), BF16)
    assert (sv.shape, sv.dtype) == ((nb, 1, 16, D), BF16)
    assert gk.untyped_storage().data_ptr() == sk.untyped_storage().data_ptr()

    # Block 2 of the global group. vLLM gives a block id to one group at a time, so the
    # other group's block 2 shares these bytes; every other block must stay untouched.
    gk[2].view(torch.uint8).fill_(0x38)  # 1.0 in e4m3fn
    gv[2].view(torch.uint8).fill_(0x38)
    for j in range(nb):
        if j != 2:
            assert not sk[j].any() and not sv[j].any()
    assert sk[2].any() and sv[2].any()


def test_padded_page_is_refused(monkeypatch):
    runner = init_runner(monkeypatch)
    padded = global_spec(page_size_padded=2 * PAGE)
    with pytest.raises(ValueError, match="unpadded page size"):
        runner.initialize_kv_cache(kv_cache_config(padded, sliding_spec(BLOCK)))


def test_mixed_page_sizes_are_refused(monkeypatch):
    runner = init_runner(monkeypatch)
    # BF16 sliding at block 32: 16,384 B against the FP8 page of 8,192 B.
    with pytest.raises(ValueError, match="unpadded page size"):
        runner.initialize_kv_cache(kv_cache_config(global_spec(), sliding_spec(BLOCK)))


# -- platform -----------------------------------------------------------------------

validate_platform = NeuronPlatform._validate_kv_cache_dtype_skip_layers


def platform_config(dtype="fp8_e4m3", skip=SKIP_SLIDING, dcp=DCP, backend="mp"):
    return SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype=dtype, kv_cache_dtype_skip_layers=list(skip)),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=dcp, distributed_executor_backend=backend
        ),
    )


def test_platform_refuses_uni_executor_with_dcp():
    with pytest.raises(ValueError, match="'mp' executor"):
        validate_platform(platform_config(backend="uni"))


@pytest.mark.parametrize("backend, dcp", [("mp", DCP), ("uni", 1)])
def test_platform_accepts_mp_or_no_dcp(backend, dcp):
    validate_platform(platform_config(backend=backend, dcp=dcp))


@pytest.mark.parametrize("skip", [["full_attention"], ["sliding_window", "-1"]])
def test_platform_refuses_unknown_skip_entries(skip):
    with pytest.raises(ValueError, match="sliding_window"):
        validate_platform(platform_config(skip=skip))


def test_platform_logs_and_keeps_config_with_bf16_cache(monkeypatch):
    logged = []
    monkeypatch.setattr(
        neuron_platform.logger, "info", lambda msg, *args: logged.append(msg % args)
    )
    config = platform_config(dtype="auto", backend="uni")  # no FP8: uni is not refused either
    validate_platform(config)
    assert len(logged) == 1 and "no effect" in logged[0]
    assert config.cache_config.kv_cache_dtype_skip_layers == SKIP_SLIDING
    assert config.cache_config.cache_dtype == "auto"
