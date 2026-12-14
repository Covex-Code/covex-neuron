# SPDX-License-Identifier: Apache-2.0
"""The async copy mode of ``NeuronCPUOffloadingWorker`` against the CPU stand-in transfer ops.

    pytest test/unit/vllm/test_offloading_async_worker.py
"""

import pytest
import torch
from offloading_async_utils import (  # noqa: F401
    Geometry,
    async_ranks,
    collect,
    load,
    no_device_sync,
    shutdown,
    snapshot,
    stand_in,
    store,
    write_blocks,
)

FP8 = [pytest.param(False, id="bf16"), pytest.param(True, id="fp8-carrier")]


@pytest.fixture(params=FP8)
def geometry(request):
    return Geometry(fp8=request.param)


def test_smoke_store_then_load_is_byte_identical(geometry, stand_in):
    ranks = async_ranks(geometry)
    try:
        rank = ranks[0]
        src, dst = [10, 11, 12, 13, 14, 15], [40, 41, 42, 43, 44, 45]
        write_blocks(rank, src)
        expected = snapshot(rank, src)
        store(rank, 1, [src, [], [], []], range(6))
        assert collect(rank, [1]) == {1: True}
        load(rank, 2, [dst, [], [], []], range(6))
        assert collect(rank, [2]) == {2: True}
        for a, b in zip(src, dst):
            assert torch.equal(rank.page(b), expected[a])
    finally:
        shutdown(ranks)
