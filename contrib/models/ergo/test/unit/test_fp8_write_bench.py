# SPDX-License-Identifier: Apache-2.0
"""The decode-write microbench (tools/fp8_write_bench.py) runs on CPU as a dry run."""

import importlib.util
import json
import os

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")

import ergo_neuron.model as M

TOOL = os.path.join(os.path.dirname(__file__), "..", "..", "tools", "fp8_write_bench.py")


def _load():
    spec = importlib.util.spec_from_file_location("fp8_write_bench", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cpu_dry_run_times_every_variant_and_checks_bytes(tmp_path, capsys):
    bench = _load()
    saved = {n: getattr(M, n) for n in bench.FP8_FLAG_NAMES.values()}
    out = tmp_path / "bench.json"
    results = bench.main(
        ["--cpu", "--blocks", "64", "--batch", "1", "4", "--layers", "3", "--iters", "5", "--warmup", "1",
         "--json", str(out)]
    )
    # the module switches are restored
    assert {n: getattr(M, n) for n in bench.FP8_FLAG_NAMES.values()} == saved
    assert len(results) == 2 * len(bench.VARIANTS)
    assert {r["variant"] for r in results} == set(bench.VARIANTS)
    for r in results:
        assert r["iters"] == 5 and r["median_ms"] >= 0
        if r["variant"].startswith("fp8"):
            assert r["bytes_equal_to_fp8_current"] is True
    data = json.loads(out.read_text())
    assert data["meta"]["device_numbers"] is False and data["meta"]["device_numbers_status"] == "to be measured"
    assert len(data["results"]) == len(results)
    table = capsys.readouterr().out
    assert "DRY RUN" in table and "fp8_lane_scatter" in table and "bf16" in table


def test_cpu_dry_run_compiled_under_dynamo_fullgraph_with_the_u8_carrier():
    bench = _load()
    results = bench.main(
        ["--cpu", "--cpu-compile", "--cache", "u8", "--blocks", "64", "--batch", "4", "--layers", "2",
         "--iters", "3", "--warmup", "1", "--variants", "noop", "fp8_current", "fp8_all_three"]
    )
    assert [r["variant"] for r in results] == ["noop", "fp8_current", "fp8_all_three"]
    assert all(r["bytes_equal_to_fp8_current"] for r in results if r["variant"].startswith("fp8"))
