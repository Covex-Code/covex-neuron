# SPDX-License-Identifier: Apache-2.0
"""Unit tests for 64-rank synchronized GC and high-watermark lazy CPU KV offload store."""

from __future__ import annotations

import gc
from types import SimpleNamespace

import pytest

from vllm_neuron.vllm.kv_connector.neuron_offloading_connector import (
    NeuronOffloadingConnector,
)


def test_lazy_store_gate_skips_below_watermark_and_resumes_above():
    conn = object.__new__(NeuronOffloadingConnector)
    conn._pool_offsets = None

    calls = {"normal": 0, "partial": 0}

    def fake_store(out):
        calls["normal"] += 1
        return {1: "job"}

    def fake_partial(out):
        calls["partial"] += 1
        return {2: "partial_job"}

    conn.connector_scheduler = SimpleNamespace(
        _build_store_jobs=fake_store,
        _build_partial_tail_store_jobs=fake_partial,
    )
    usage_box = {"val": 0.22}
    conn._kv_cache_manager = SimpleNamespace(usage=lambda: usage_box["val"])
    vllm_cfg = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector_extra_config={"store_min_hbm_usage": 0.50}
        )
    )
    NeuronOffloadingConnector._install_lazy_store_gate(conn, vllm_cfg)

    # Below 50% HBM usage -> both store builders skipped, 0 upstream prepare_store calls.
    assert conn.connector_scheduler._build_store_jobs(None) == {}
    assert conn.connector_scheduler._build_partial_tail_store_jobs(None) == {}
    assert calls == {"normal": 0, "partial": 0}
    assert conn._lazy_store_skipped == 1

    # Above 50% HBM usage -> stores resume seamlessly.
    usage_box["val"] = 0.55
    assert conn.connector_scheduler._build_store_jobs(None) == {1: "job"}
    assert conn.connector_scheduler._build_partial_tail_store_jobs(None) == {2: "partial_job"}
    assert calls == {"normal": 1, "partial": 1}


def test_lazy_store_gate_checks_sliding_pool_under_split_kv():
    conn = object.__new__(NeuronOffloadingConnector)
    conn._pool_offsets = (0, 1000)

    calls = {"normal": 0}
    conn.connector_scheduler = SimpleNamespace(
        _build_store_jobs=lambda out: calls.__setitem__("normal", calls["normal"] + 1) or {1: "j"},
    )
    # Global usage is low (0.20) but sliding pool usage is high (0.60) -> must store!
    conn._kv_cache_manager = SimpleNamespace(
        usage=0.20,
        coordinator=SimpleNamespace(sliding_pool=SimpleNamespace(get_usage=lambda: 0.60)),
    )
    vllm_cfg = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector_extra_config={"store_min_hbm_usage": 0.50}
        )
    )
    NeuronOffloadingConnector._install_lazy_store_gate(conn, vllm_cfg)
    assert conn._hbm_kv_usage() == pytest.approx(0.60)
    assert conn.connector_scheduler._build_store_jobs(None) == {1: "j"}
    assert calls["normal"] == 1


def test_lazy_store_gate_invalid_threshold():
    conn = object.__new__(NeuronOffloadingConnector)
    conn._pool_offsets = None
    conn.connector_scheduler = SimpleNamespace(_build_store_jobs=lambda out: {})
    vllm_cfg = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector_extra_config={"store_min_hbm_usage": 1.5}
        )
    )
    with pytest.raises(ValueError):
        NeuronOffloadingConnector._install_lazy_store_gate(conn, vllm_cfg)


def test_sync_gc_env_and_periodic_collect(monkeypatch):
    from pathlib import Path
    from vllm_neuron import envs
    import vllm_neuron.vllm.worker.neuron_model_runner as nmr

    monkeypatch.delenv("VLLM_NEURON_SYNC_GC_STEPS", raising=False)
    assert envs.VLLM_NEURON_SYNC_GC_STEPS == 0

    monkeypatch.setenv("VLLM_NEURON_SYNC_GC_STEPS", "3")
    assert envs.VLLM_NEURON_SYNC_GC_STEPS == 3

    # Verify runner hook uses gen-0 gc.collect(0), NEVER bare gen-2 gc.collect()
    # (full gen-2 caused +1.15s stop-the-world cluster freezes every 64 steps on 64L TP=64).
    src = Path(nmr.__file__).read_text()
    idx = src.find("self._sync_gc_counter % sync_gc_steps == 0")
    assert idx != -1
    snippet = src[idx : idx + 320]
    code_only = "\n".join(line.split("#", 1)[0] for line in snippet.splitlines())
    assert "gc.collect(0)" in code_only, f"Sync GC hook must use gen-0 gc.collect(0), got:\n{snippet}"
    assert "gc.collect()" not in code_only, f"Bare gen-2 gc.collect() forbidden in sync GC hook:\n{snippet}"

    collected = []
    monkeypatch.setattr(gc, "collect", lambda gen=2: collected.append(gen) or 0)
    sync_gc_steps = envs.VLLM_NEURON_SYNC_GC_STEPS
    counter = 0
    for _ in range(7):
        counter += 1
        if counter % sync_gc_steps == 0:
            gc.collect(0)
    assert collected == [0, 0]
