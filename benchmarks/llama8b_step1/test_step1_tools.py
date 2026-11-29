"""Unit tests for Step 1 accuracy contract evaluator and profile analyzer."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

STEP1_DIR = Path(__file__).resolve().parent


def _load(name: str):
    path = STEP1_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _make_live_resp(tokens: list[str], top_logprobs: list[dict[str, float]], finish_reason: str = "stop", text: str | None = None):
    return {
        "choices": [
            {
                "text": "".join(tokens) if text is None else text,
                "finish_reason": finish_reason,
                "logprobs": {
                    "tokens": tokens,
                    "top_logprobs": top_logprobs,
                },
            }
        ]
    }


def test_accuracy_contract_tier1_exact_pass():
    ev = _load("eval_accuracy_contract")
    steps = [
        {"token_id": 10, "top_logits": {"10": 12.0, "20": 9.0}},
        {"token_id": 42, "top_logits": {"42": 5.5, "43": 5.0}},
    ]
    res = ev.evaluate_trace_pairs(steps, steps)
    assert res["verdict"] == "TIER1_EXACT_PASS"
    assert res["flipped_count"] == 0
    assert res["exact_match_rate"] == 1.0


def test_sparse_trace_never_claims_tier2_equiv_pass():
    ev = _load("eval_accuracy_contract")
    stock = [
        {"token_id": 10, "top_logits": {"10": 10.00, "20": 7.00}},
        {"token_id": 7210, "top_logits": {"7210": -2.4075, "3074": -2.4075}},
    ]
    cand_tie_flip = [
        {"token_id": 10, "top_logits": {"10": 10.01, "20": 7.00}},
        {"token_id": 3074, "top_logits": {"3074": -2.4012, "7210": -2.4324}},
    ]
    res_sparse = ev.evaluate_trace_pairs(stock, cand_tie_flip)
    assert res_sparse["verdict"] == "INCONCLUSIVE_REQUIRES_FULL_VOCAB_TIER2"

    # Flipping on margin=3.00 when common_max_abs_diff=0.05 (> 2*0.05) MUST FAIL immediately.
    cand_illegal = [
        {"token_id": 20, "top_logits": {"10": 10.02, "20": 7.05}},
        {"token_id": 7210, "top_logits": {"7210": -2.4075, "3074": -2.4075}},
    ]
    res_fail = ev.evaluate_trace_pairs(stock, cand_illegal)
    assert res_fail["verdict"] == "FAIL"
    assert res_fail["observed_illegal_flips"] == 1


def test_full_vocab_tier2_truncated_topk_counterexample_caught():
    """Reproduce omitted-token counterexample: top-2 sees 0.01 diff, full-vocab sees 99 diff & KL ~0.169."""
    ev = _load("eval_accuracy_contract")
    # Sparse top-2 hides index 2 (-100.0 vs -1.0)
    stock_sparse = [{"token_id": 0, "top_logits": {"0": 0.0, "1": 0.0}}]
    cand_sparse = [{"token_id": 1, "top_logits": {"0": -0.01, "1": 0.0}}]
    sparse_res = ev.evaluate_trace_pairs(stock_sparse, cand_sparse)
    assert sparse_res["verdict"] != "TIER2_EQUIV_PASS"
    assert sparse_res["verdict"] == "INCONCLUSIVE_REQUIRES_FULL_VOCAB_TIER2"

    # Full-vocab [N, 3] detects the omitted-token error=99 and forward KL ~0.169 -> FAIL
    stock_full = np.array([[0.0, 0.0, -100.0]], dtype=np.float64)
    cand_full = np.array([[-0.01, 0.0, -1.0]], dtype=np.float64)
    full_res = ev.evaluate_full_vocab_logits(stock_full, cand_full, [0], [1])
    assert full_res["verdict"] == "FAIL"
    assert full_res["max_abs_logit_diff"] == pytest.approx(99.0)
    assert full_res["mean_kl_forward"] > 0.1


def test_full_vocab_tier2_valid_near_tie_pass_and_illegal_flip_fail():
    ev = _load("eval_accuracy_contract")
    stock_full = np.array(
        [
            [10.00, 7.00, 0.00],
            [-2.4075, -2.4075, -8.00],
        ],
        dtype=np.float64,
    )
    cand_tie_ok = np.array(
        [
            [10.01, 7.00, 0.00],
            [-2.4324, -2.4012, -8.00],
        ],
        dtype=np.float64,
    )
    res_ok = ev.evaluate_full_vocab_logits(stock_full, cand_tie_ok)
    assert res_ok["verdict"] == "TIER2_EQUIV_PASS"
    assert res_ok["max_abs_logit_diff"] <= 0.025
    assert res_ok["mean_kl_forward"] <= 1e-3
    assert res_ok["margin_conditioned_illegal_flips"] == 0
    assert res_ok["excluded_near_tie_positions"] == 1

    # Illegal flip above 2*eps on step 0 (margin=3.0)
    cand_bad = cand_tie_ok.copy()
    res_fail = ev.evaluate_full_vocab_logits(stock_full, cand_bad, [0, 0], [1, 1])
    assert res_fail["verdict"] == "FAIL"
    assert res_fail["margin_conditioned_illegal_flips"] == 1


def test_dense_traces_json_with_vocab_size_and_string_tokens():
    ev = _load("eval_accuracy_contract")
    stock = [{"token_id": "hello", "top_logits": {"hello": -1.0, "world": -1.0}}]
    cand = [{"token_id": "world", "top_logits": {"world": -0.999, "hello": -1.001}}]
    res = ev.evaluate_trace_pairs(stock, cand, vocab_size=2)
    assert res["verdict"] == "TIER2_EQUIV_PASS"
    assert res["flipped_count"] == 1
    assert res["margin_conditioned_illegal_flips"] == 0


def test_live_evaluator_catches_tied_tokens_truncation_and_finish_reason():
    """Regression tests for live false TIER1_EXACT_PASS bugs."""
    ev = _load("eval_accuracy_contract")
    tied_lp = [{"A": -1.0, "B": -1.0}]

    # 1. Tied top_logprobs, different generated tokens -> MUST NOT pass TIER1_EXACT_PASS
    s_tied = [_make_live_resp(["A"], tied_lp, finish_reason="stop")]
    c_tied = [_make_live_resp(["B"], tied_lp, finish_reason="stop")]
    res_tied = ev.evaluate_live_completions(s_tied, c_tied)
    assert res_tied["verdict"] != "TIER1_EXACT_PASS"
    assert res_tied["mismatch_count"] == 1
    assert res_tied["mismatch_details"][0]["first_token_mismatch_step"] == 0

    # 2. Truncated candidate response -> MUST NOT pass TIER1_EXACT_PASS
    lp3 = [{"A": -0.1, "B": -3.0}] * 3
    s_trunc = [_make_live_resp(["A", "B", "C"], lp3, finish_reason="stop")]
    c_trunc = [_make_live_resp(["A", "B"], lp3[:2], finish_reason="stop")]
    res_trunc = ev.evaluate_live_completions(s_trunc, c_trunc)
    assert res_trunc["verdict"] == "FAIL"
    assert res_trunc["mismatch_details"][0]["length_mismatch"] is True

    # 3. finish_reason mismatch with identical tokens -> MUST NOT pass TIER1_EXACT_PASS
    s_fin = [_make_live_resp(["A", "B"], lp3[:2], finish_reason="stop")]
    c_fin = [_make_live_resp(["A", "B"], lp3[:2], finish_reason="length")]
    res_fin = ev.evaluate_live_completions(s_fin, c_fin)
    assert res_fin["verdict"] == "FAIL"
    assert res_fin["mismatch_details"][0]["finish_reason_mismatch"] is True

    # 4. Identical tokens, text, lengths, finish_reason -> TIER1_EXACT_PASS
    res_exact = ev.evaluate_live_completions(s_fin, s_fin)
    assert res_exact["verdict"] == "TIER1_EXACT_PASS"
    assert res_exact["mismatch_count"] == 0


def test_analyze_profile_interval_merge_and_overlap():
    ap = _load("analyze_profile")
    spans = ap.merge_intervals(np.array([[10, 30], [20, 40], [50, 60]], dtype=np.int64))
    assert spans.tolist() == [[10, 40], [50, 60]]
    assert ap.overlap_ns(spans, 15, 55) == 30
    assert ap.overlap_ns(spans, 40, 50) == 0


def test_analyze_profile_synthetic_multi_neff(tmp_path: Path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    ap = _load("analyze_profile")

    pq.write_table(
        pa.table(
            {
                "execution_index": [0, 1, 2],
                "neff_name": ["prefill.neff", "decode.neff", "decode.neff"],
                "execution_start_ts": [0, 200_000_000, 210_000_000],
                "execution_end_ts": [100_000_000, 208_000_000, 218_000_000],
            }
        ),
        tmp_path / "ExecutionInfo.parquet",
    )
    pq.write_table(
        pa.table({"start_ts": [200_000_000, 210_000_000], "end_ts": [205_000_000, 215_000_000]}),
        tmp_path / "DmaPacketAggregated.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "start_ts": [201_000_000, 211_000_000],
                "end_ts": [203_000_000, 213_000_000],
                "engine": ["vector", "vector"],
            }
        ),
        tmp_path / "ActiveTime.parquet",
    )
    pq.write_table(
        pa.table({"start_ts": [204_000_000], "end_ts": [206_000_000]}),
        tmp_path / "CcOp.parquet",
    )
    rep = ap.analyze_session(tmp_path)
    assert rep["unique_neffs"] == 2
    by_name = {g["neff_name"]: g for g in rep["graphs"]}
    assert by_name["prefill.neff"]["executions"] == 1
    assert by_name["prefill.neff"]["median_duration_ms"] == 100.0
    assert by_name["decode.neff"]["executions"] == 2
    assert by_name["decode.neff"]["median_duration_ms"] == 8.0


def _load_runner():
    import sys

    name = "run_step1_on_trn2"
    path = STEP1_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_summarize_bench_windows_handles_real_vllm_schema_without_p90_keys():
    runner = _load_runner()
    # Real `vllm bench serve` output schema has median_*/p99_* and raw ttfts/itls, but NO p90_* keys.
    windows = [
        {
            "output_throughput": 120.0,
            "output_lens": [3, 3, 3, 3],
            "ttfts": [0.10, 0.20, 0.30, 0.40],
            "itls": [[0.010, 0.010], [0.020, 0.020], [0.030, 0.030], [0.040, 0.040]],
            "median_ttft_ms": 250.0,
            "p99_ttft_ms": 397.0,
            "median_tpot_ms": 25.0,
            "p99_tpot_ms": 39.7,
            "median_itl_ms": 20.0,
        },
        {
            "output_throughput": 140.0,
            "output_lens": [3, 3, 3, 3, 3, 3],
            "ttfts": [0.50, 0.60, 0.70, 0.80, 0.90, 1.00],
            "itls": [
                [0.050, 0.050],
                [0.060, 0.060],
                [0.070, 0.070],
                [0.080, 0.080],
                [0.090, 0.090],
                [0.100, 0.100],
            ],
            "median_ttft_ms": 750.0,
            "p99_ttft_ms": 995.0,
            "median_tpot_ms": 75.0,
            "p99_tpot_ms": 99.5,
            "median_itl_ms": 75.0,
        },
    ]
    summary = runner.summarize_bench_windows(windows, concurrency=8)
    assert summary["concurrency"] == 8
    assert summary["median_output_tok_s"] == 130.0
    assert summary["p50_ttft_ms"] == 550.0
    assert summary["p90_ttft_ms"] == 910.0
    assert summary["p99_ttft_ms"] == 991.0
    assert summary["p50_tpot_ms"] == 55.0
    assert summary["p90_tpot_ms"] == 91.0
    assert summary["p99_tpot_ms"] == 99.1
    assert summary["median_itl_ms"] == 55.0
    assert summary["pooled_ttft_samples"] == 10
    assert summary["pooled_tpot_samples"] == 10


def test_run_step1_guards_c32_kv_cap_and_profile_env(tmp_path: Path):
    runner = _load_runner()
    specs = runner.build_wave2_specs(
        stock_py=tmp_path / "stock_py",
        stock_repo=tmp_path / "stock_repo",
        nki_old=tmp_path / "nki_old",
        covex_py=tmp_path / "covex_py",
        covex_repo=tmp_path / "covex_repo",
        nki_fixed=tmp_path / "nki_fixed",
        model_dir=tmp_path / "model",
        out_dir=tmp_path / "out",
    )
    assert [s["name"] for s in specs] == ["stock-c32", "dynfa-t2048-c32", "dynfa-t4096-c32"]
    for spec in specs:
        assert spec["extra_env"]["VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION"] == "0.5"

    clean_env = runner.client_subprocess_env(
        {
            "PATH": "/usr/bin",
            "NEURON_VISIBLE_DEVICES": "0,1",
            "NEURON_RT_VISIBLE_CORES": "0-7",
            "TORCH_DEVICE_BACKEND_AUTOLOAD": "1",
        }
    )
    assert "NEURON_VISIBLE_DEVICES" not in clean_env
    assert "NEURON_RT_VISIBLE_CORES" not in clean_env
    assert clean_env["TORCH_DEVICE_BACKEND_AUTOLOAD"] == "0"
    assert clean_env["PATH"] == "/usr/bin"

    cache_root = tmp_path / "cache_root"
    (cache_root / "nested").mkdir(parents=True)
    neff = cache_root / "nested" / "model.neff"
    neff.write_bytes(b"NEFF")
    saved = runner._preserve_neffs(cache_root, tmp_path / "saved")
    assert list(saved.keys()) == ["nested/model.neff"]
    assert saved["nested/model.neff"].read_bytes() == b"NEFF"


def test_parity_gate_blocks_natural_failure_and_report_never_shows_pass():
    runner = _load_runner()
    rep_fail = {
        "boundary_16": {"verdict": "TIER1_EXACT_PASS"},
        "natural_20": {"verdict": "TIER1_MISMATCH"},
    }
    gate = runner.evaluate_parity_gate(rep_fail, require_natural=True)
    assert gate["passed"] is False
    assert gate["verdict"] == "TIER1_FAIL"
    assert gate["failed_suites"] == ["natural_20"]

    rep_missing_nat = {"boundary_16": {"verdict": "TIER1_EXACT_PASS"}}
    assert runner.evaluate_parity_gate(rep_missing_nat, require_natural=True)["passed"] is False

    rep_pass = {
        "boundary_16": {"verdict": "TIER1_EXACT_PASS"},
        "natural_20": {"verdict": "TIER1_EXACT_PASS"},
    }
    assert runner.evaluate_parity_gate(rep_pass, require_natural=True)["passed"] is True

    summary = {
        "provenance": {
            "stock_vllm_neuron": "e16d424",
            "covex_neuron": "abc1234",
            "nki_old": "726c501",
            "nki_fixed": "34a3336",
        },
        "phase1a": {"gate_passed": True},
        "wave1": {
            "parity": {
                "dynfa-t2048-c8": rep_fail,
                "dynfa-t4096-c8": rep_pass,
                "normfuse-c8": rep_pass,
            },
            "throughput": {
                "stock-c8": {
                    "c8": {"median_output_tok_s": 500.0, "p90_ttft_ms": 100.0, "p90_tpot_ms": 12.0},
                },
                "dynfa-t2048-c8": {
                    "c8": {"median_output_tok_s": 999.0, "p90_ttft_ms": 50.0, "p90_tpot_ms": 6.0},
                },
                "dynfa-t4096-c8": {
                    "c8": {"median_output_tok_s": 600.0, "p90_ttft_ms": 95.0, "p90_tpot_ms": 10.0},
                },
                "normfuse-c8": {
                    "c8": {"median_output_tok_s": 510.0, "p90_ttft_ms": 99.0, "p90_tpot_ms": 11.8},
                },
            },
        },
        "wave2": {"skipped": True},
    }
    report = runner.render_step1_report(summary)
    t2048_c8_line = next(line for line in report.splitlines() if "| W1 / c8 | dynfa-t2048-c8 |" in line)
    assert "INELIGIBLE" in t2048_c8_line
    assert "TIER1_FAIL (natural_20)" in t2048_c8_line
    assert "1.998" not in t2048_c8_line
    assert "| TIER1_EXACT_PASS |" not in t2048_c8_line


def test_stock_profile_gate_requires_prefill_decode_and_all_ranks(tmp_path: Path):
    import json

    runner = _load_runner()
    decode_only = {
        "summary_ranks_exported": list(range(8)),
        "total_executions": 50,
        "graphs": [{"neff_name": "decode.neff", "executions": 50, "median_duration_ms": 11.0}],
    }
    with pytest.raises(RuntimeError, match="INCONCLUSIVE.*both decode and prefill"):
        runner.validate_stock_profile_gate(decode_only)

    missing_ranks = {
        "summary_ranks_exported": [0, 1, 2],
        "total_executions": 58,
        "graphs": [
            {"neff_name": "decode.neff", "executions": 50, "median_duration_ms": 11.0},
            {"neff_name": "prefill_1024.neff", "executions": 8, "median_duration_ms": 95.0},
        ],
    }
    with pytest.raises(RuntimeError, match="summary ranks incomplete"):
        runner.validate_stock_profile_gate(missing_ranks)

    # Unattributed hashed names (two decode buckets, or no explicit prefill attribution) must stay INCONCLUSIVE.
    ambiguous_hashed = {
        "summary_ranks_exported": list(range(8)),
        "total_executions": 56,
        "graphs": [
            {"neff_name": "subgraph_a.neff", "executions": 48, "median_duration_ms": 11.0},
            {"neff_name": "subgraph_b.neff", "executions": 8, "median_duration_ms": 12.0},
        ],
    }
    inc = runner.validate_stock_profile_gate(ambiguous_hashed, strict=False)
    assert inc["passed"] is False
    assert inc["status"] == "INCONCLUSIVE"
    with pytest.raises(RuntimeError, match="INCONCLUSIVE"):
        runner.validate_stock_profile_gate(ambiguous_hashed)

    # Known prefill name without verified 1024-token shape must also remain INCONCLUSIVE.
    unverified_shape = {
        "summary_ranks_exported": list(range(8)),
        "total_executions": 56,
        "graphs": [
            {"neff_name": "decode.neff", "executions": 48, "median_duration_ms": 11.0},
            {"neff_name": "prefill.neff", "executions": 8, "median_duration_ms": 95.0},
        ],
    }
    with pytest.raises(RuntimeError, match="1024-token prefill"):
        runner.validate_stock_profile_gate(unverified_shape)

    # Explicit metadata from compile cache + log must attribute hashed NEFFs accurately.
    cache_dir = tmp_path / "cache"
    (cache_dir / "a").mkdir(parents=True)
    (cache_dir / "b").mkdir(parents=True)
    (cache_dir / "a" / "subgraph_a.neff").write_bytes(b"N")
    (cache_dir / "b" / "subgraph_b.neff").write_bytes(b"N")
    (cache_dir / "b" / "meta.json").write_text(
        json.dumps({"neff_name": "subgraph_b.neff", "workload": "context_encoding", "seq_len": 1024})
    )
    srv_log = tmp_path / "server.log"
    srv_log.write_text("Loaded token_generation model subgraph_a.neff\n")

    meta = runner.discover_neff_metadata(cache_dir, srv_log)
    attributed = {**ambiguous_hashed, "neff_metadata": meta}
    res = runner.validate_stock_profile_gate(attributed)
    assert res["passed"] is True
    assert res["status"] == "PASS"
    assert res["decode_graph"] == "subgraph_a.neff"
    assert res["prefill_graph"] == "subgraph_b.neff"
    assert res["prefill_tokens"] == 1024


def test_flags_off_speed_gate_checks_tolerance():
    runner = _load_runner()
    ok = runner.validate_flags_off_speed({"median_output_tok_s": 560.0}, {"median_output_tok_s": 549.0})
    assert ok["passed"] is True
    assert ok["ratio"] == pytest.approx(549.0 / 560.0, abs=1e-4)

    too_slow = runner.validate_flags_off_speed({"median_output_tok_s": 560.0}, {"median_output_tok_s": 520.0})
    assert too_slow["passed"] is False
    assert too_slow["diff_pct"] < -3.0


def test_validate_bench_window_rejects_incomplete_errors_or_short_outputs():
    runner = _load_runner()

    def _valid():
        return {
            "completed": 4,
            "failed": 0,
            "errors": ["", "", "", ""],
            "input_lens": [1024, 1024, 1024, 1024],
            "output_lens": [256, 256, 256, 256],
            "total_output_tokens": 1024,
            "output_throughput": 550.0,
            "ttfts": [0.1, 0.2, 0.3, 0.4],
            "itls": [[0.01], [0.01], [0.01], [0.01]],
        }

    runner.validate_bench_window(_valid(), expected_num_prompts=4)

    bad_completed = _valid()
    bad_completed["completed"] = 3
    with pytest.raises(RuntimeError, match="completed="):
        runner.validate_bench_window(bad_completed, expected_num_prompts=4)

    bad_failed = _valid()
    bad_failed["failed"] = 1
    with pytest.raises(RuntimeError, match="failed"):
        runner.validate_bench_window(bad_failed, expected_num_prompts=4)

    bad_error = _valid()
    bad_error["errors"][2] = "ReadTimeout"
    with pytest.raises(RuntimeError, match="request errors"):
        runner.validate_bench_window(bad_error, expected_num_prompts=4)

    bad_out_len = _valid()
    bad_out_len["output_lens"][1] = 128
    with pytest.raises(RuntimeError, match="output_lens"):
        runner.validate_bench_window(bad_out_len, expected_num_prompts=4)

    bad_raw = _valid()
    bad_raw.pop("ttfts")
    with pytest.raises(RuntimeError, match="raw ttfts"):
        runner.validate_bench_window(bad_raw, expected_num_prompts=4)


def test_summarize_bench_windows_exact_tpot_and_no_fake_p90_fallback():
    runner = _load_runner()
    # Multi-token streamed chunks: 2 ITL events summing to 0.10s for 11 output tokens -> 0.10 / (11 - 1) = 10 ms/tok.
    chunked_win = [
        {
            "output_throughput": 500.0,
            "output_lens": [11, 11],
            "ttfts": [0.1, 0.2],
            "itls": [[0.05, 0.05], [0.10, 0.10]],
        }
    ]
    res_chunked = runner.summarize_bench_windows(chunked_win, concurrency=2)
    assert res_chunked["p50_tpot_ms"] == 15.0
    assert res_chunked["p90_tpot_ms"] == 19.0
    assert res_chunked["p50_tpot_ms"] != 75.0

    # Explicit request latencies formula: (latency - ttft) / (out_len - 1)
    lat_win = [
        {
            "output_throughput": 500.0,
            "output_lens": [11, 11],
            "ttfts": [0.1, 0.2],
            "latencies": [0.20, 0.40],
        }
    ]
    res_lat = runner.summarize_bench_windows(lat_win, concurrency=2)
    assert res_lat["p50_tpot_ms"] == 15.0
    assert res_lat["p90_tpot_ms"] == 19.0
    assert res_lat["median_itl_ms"] is None

    # Missing raw latency arrays must report None rather than substituting p99_* or median_* for p90_*.
    summary_only_win = [
        {
            "output_throughput": 500.0,
            "median_ttft_ms": 100.0,
            "p99_ttft_ms": 999.0,
            "median_tpot_ms": 10.0,
            "p99_tpot_ms": 99.0,
        }
    ]
    res_missing = runner.summarize_bench_windows(summary_only_win, concurrency=1)
    assert res_missing["p90_ttft_ms"] is None
    assert res_missing["p90_tpot_ms"] is None
    assert res_missing["p50_ttft_ms"] is None
    assert res_missing["p50_tpot_ms"] is None


def test_boundary_stage_fail_fast_terminates_siblings_and_preserves_timeout_logs(tmp_path: Path):
    import os
    import sys
    import time

    runner = _load_runner()
    pid_file = tmp_path / "sibling.pid"
    fail_fast_jobs = [
        {
            "name": "fail_fast",
            "cmd": [sys.executable, "-c", "import sys; print('boom-err', flush=True); sys.exit(2)"],
            "env": dict(os.environ),
            "cwd": str(tmp_path),
            "meta": {"core": 0},
        },
        {
            "name": "slow_sibling",
            "cmd": [
                sys.executable,
                "-c",
                f"import os, pathlib, time; pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid())); time.sleep(30)",
            ],
            "env": dict(os.environ),
            "cwd": str(tmp_path),
            "meta": {"core": 1},
        },
    ]
    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="fail_fast rc=2"):
        runner.run_boundary_stage("test_fail_fast", fail_fast_jobs, tmp_path / "logs1", timeout_s=30.0, poll_interval_s=0.05)
    elapsed = time.monotonic() - t0
    assert elapsed < 3.0
    if pid_file.is_file():
        sib_pid = int(pid_file.read_text().strip())
        with pytest.raises(ProcessLookupError):
            os.kill(sib_pid, 0)

    timeout_jobs = [
        {
            "name": "hang_job",
            "cmd": [sys.executable, "-c", "import time; print('partial-before-timeout', flush=True); time.sleep(10)"],
            "env": dict(os.environ),
            "cwd": str(tmp_path),
            "meta": {"core": 0},
        }
    ]
    logs2 = tmp_path / "logs2"
    with pytest.raises(RuntimeError, match="timed out: hang_job"):
        runner.run_boundary_stage("test_timeout", timeout_jobs, logs2, timeout_s=0.5, poll_interval_s=0.05)
    saved_log = (logs2 / "hang_job.log").read_text()
    assert "partial-before-timeout" in saved_log
    assert "[TIMEOUT after" in saved_log


def test_terminate_process_group_kills_sigterm_ignoring_descendant_after_parent_exits(tmp_path: Path):
    import os
    import subprocess
    import sys
    import time

    runner = _load_runner()
    child_pid_file = tmp_path / "child.pid"
    child_code = (
        "import os, pathlib, signal, time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        f"pathlib.Path({str(child_pid_file)!r}).write_text(str(os.getpid())); "
        "time.sleep(30)"
    )
    parent_code = (
        "import subprocess, sys; "
        f"subprocess.Popen([sys.executable, '-c', {child_code!r}]); "
        "sys.exit(0)"
    )
    parent = subprocess.Popen([sys.executable, "-c", parent_code], start_new_session=True)
    parent.wait(timeout=5)
    assert parent.poll() == 0

    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if child_pid_file.is_file() and child_pid_file.read_text().strip():
            break
        time.sleep(0.02)
    assert child_pid_file.is_file()
    child_pid = int(child_pid_file.read_text().strip())
    # Confirm child survived parent exit before cleanup runs.
    os.kill(child_pid, 0)

    runner._terminate_process_group(parent, grace_s=0.3)

    gone_deadline = time.monotonic() + 2.0
    while time.monotonic() < gone_deadline:
        try:
            os.kill(child_pid, 0)
            time.sleep(0.02)
        except ProcessLookupError:
            break
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid, 0)


def test_bench_windows_isolates_result_subdirs_without_overwriting(tmp_path: Path, monkeypatch):
    import json
    import subprocess

    runner = _load_runner()
    cwd = tmp_path / "stock-c8"
    cwd.mkdir(parents=True)
    dummy_proc = type("DummyProc", (), {"pid": 999999, "poll": lambda self: 0})()
    handle = runner.ServerHandle("stock-c8", dummy_proc, 8010, cwd, cwd / "server.log")

    def _fake_run(cmd, **kwargs):
        res_dir = Path(cmd[cmd.index("--result-dir") + 1])
        fname = cmd[cmd.index("--result-filename") + 1]
        thr = 550.0 if res_dir.name == "flags_off_bench" else 575.0
        n = int(cmd[cmd.index("--num-prompts") + 1])
        payload = {
            "completed": n,
            "failed": 0,
            "errors": [""] * n,
            "input_lens": [1024] * n,
            "output_lens": [256] * n,
            "total_output_tokens": 256 * n,
            "output_throughput": thr,
            "ttfts": [0.2] * n,
            "itls": [[0.01] * 255 for _ in range(n)],
        }
        (res_dir / fname).write_text(json.dumps(payload))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(runner.subprocess, "run", _fake_run)
    fo_res = runner._bench_windows(
        handle=handle,
        py_bin=tmp_path / "python",
        model_dir=tmp_path / "model",
        client_cpus="0-3",
        concurrency=8,
        windows=1,
        result_subdir="flags_off_bench",
    )
    w1_res = runner._bench_windows(
        handle=handle,
        py_bin=tmp_path / "python",
        model_dir=tmp_path / "model",
        client_cpus="0-3",
        concurrency=8,
        windows=1,
        result_subdir="wave1_bench",
    )

    assert fo_res["median_output_tok_s"] == 550.0
    assert w1_res["median_output_tok_s"] == 575.0
    fo_file = cwd / "flags_off_bench" / "c8-w1.json"
    w1_file = cwd / "wave1_bench" / "c8-w1.json"
    assert fo_file.is_file() and w1_file.is_file()
    assert json.loads(fo_file.read_text())["output_throughput"] == 550.0
    assert json.loads(w1_file.read_text())["output_throughput"] == 575.0


def test_clean_neuron_env_isolates_nki_and_native_caches_without_clobbering_cc_flags(tmp_path: Path, monkeypatch):
    import os

    runner = _load_runner()
    monkeypatch.setenv("NEURON_CC_FLAGS", "--model-type=transformer")
    monkeypatch.setenv("TORCH_CACHING_PRECOMPILE", "1")
    monkeypatch.setenv("NKI_ENABLE_TRACE_CACHE", "1")
    monkeypatch.setenv("NKI_TRACE_CACHE_URL", "/global/shared_nki")
    monkeypatch.setenv("TORCH_NEURONX_HLO_CACHE_DIR", "/global/hlo")
    monkeypatch.setenv("TORCH_NEURONX_DEBUG_DIR", "/global/debug")
    monkeypatch.setenv("TORCH_NEURONX_PRESERVE_COMPILATION_ARTIFACTS", "1")
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", "/global/inductor")

    src_a = tmp_path / "src_a"
    src_b = tmp_path / "src_b"
    src_a.mkdir()
    src_b.mkdir()
    cache = tmp_path / "arm_cache"

    env = runner._clean_neuron_env(
        python_path_entries=[src_a, src_b],
        cache_dir=cache,
        cores="0-7",
        extra_env={"NKI_DISABLE_TRACE_CACHE": "1"},
    )

    assert env["NEURON_CC_FLAGS"] == "--model-type=transformer"
    assert "--cache_dir" not in env["NEURON_CC_FLAGS"]
    assert env["NKI_DISABLE_TRACE_CACHE"] == "1"
    assert "NKI_ENABLE_TRACE_CACHE" not in env
    assert "TORCH_NEURONX_PRESERVE_COMPILATION_ARTIFACTS" not in env
    assert env["TORCH_CACHING_PRECOMPILE"] == "0"
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert env["NKI_TRACE_CACHE_URL"] == str(cache / "nki_trace_cache")
    assert env["NKI_TRACE_CACHE_ROOTS"] == f"{src_a.resolve()}{os.pathsep}{src_b.resolve()}"
    assert env["NKI_TRACE_CACHE_VERBOSE"] == "1"
    assert env["NKI_TRACE_CACHE_DEBUG"] == "1"
    assert env["TORCH_NEURONX_HLO_CACHE_DIR"] == str(cache / "hlo")
    assert env["TORCH_NEURONX_NEFF_CACHE_DIR"] == str(cache / "neff")
    assert env["TORCH_NEURONX_NEFF_LOCAL_CACHE_DIR"] == str(cache / "neff_local")
    assert env["TORCH_NEURONX_DEBUG_DIR"] == str(cache / "debug_dir")
    assert env["TORCHINDUCTOR_CACHE_DIR"] == str(cache / "torchinductor")
    assert env["NEURON_COMPILE_CACHE_URL"] == str(cache / "neuron_compile_cache")
    assert env["TMPDIR"] == str(cache / "tmp")
    assert env["XDG_CACHE_HOME"] == str(cache / "xdg_cache")
    assert (cache / "nki_trace_cache").is_dir()
    assert (cache / "hlo").is_dir()
    assert (cache / "neff_local").is_dir()
    assert (cache / "debug_dir").is_dir()


def test_collect_and_verify_distinct_stage_a_artifacts(tmp_path: Path):
    import tarfile

    runner = _load_runner()
    c_old = tmp_path / "old"
    c_fixed = tmp_path / "fixed"
    for root in (c_old, c_fixed):
        (root / "neff").mkdir(parents=True)
        (root / "debug_dir").mkdir(parents=True)
        (root / "hlo").mkdir(parents=True)
        (root / "tmp").mkdir(parents=True)
    (c_old / "tmp" / "ignored.neff").write_bytes(b"TMP")
    (c_old / "tmp" / "ignored.mlir").write_text("ignored")
    (c_old / "debug_dir" / "graph.mlir").write_text("module @old { func @f() {} }")
    (c_old / "hlo" / "prog.hlo").write_text("HloModule old")
    log_old = tmp_path / "old.log"
    log_old.write_text(
        "[trn2-cache-env] {'NKI_DISABLE_TRACE_CACHE': '1'}\n"
        "unrelated stderr line\n"
        "NKI_TRACE_CACHE hit=False miss=True untracked=none\n"
    )

    # Identical NEFF bytes must be rejected to catch cross-process cache collisions.
    (c_old / "neff" / "g.neff").write_bytes(b"SAME_BINARY")
    (c_fixed / "neff" / "g.neff").write_bytes(b"SAME_BINARY")
    old_art = runner.collect_compiled_artifacts(c_old, log_path=log_old)
    fixed_art = runner.collect_compiled_artifacts(c_fixed)
    assert len(old_art["files"]) == 3
    assert set(old_art["ir_files"]) == {"debug_dir/graph.mlir", "hlo/prog.hlo"}
    assert len(old_art["cache_diagnostics"]) == 2
    with pytest.raises(RuntimeError, match="identical NEFF hashes"):
        runner.verify_distinct_stage_a_artifacts(old_art, fixed_art)

    # Subset collision (fixed shares old's NEFF plus an extra) must also be rejected.
    (c_fixed / "neff" / "extra.neff").write_bytes(b"EXTRA_BINARY")
    fixed_subset = runner.collect_compiled_artifacts(c_fixed)
    with pytest.raises(RuntimeError, match="identical NEFF hashes"):
        runner.verify_distinct_stage_a_artifacts(old_art, fixed_subset)

    # IR tarball archives compiler IR/metadata and excludes tmp/ and .neff binaries.
    ir_tar = tmp_path / "old_ir.tar.gz"
    archived = runner.archive_compiler_ir(c_old, ir_tar)
    assert set(archived) == {"debug_dir/graph.mlir", "hlo/prog.hlo"}
    with tarfile.open(ir_tar, "r:gz") as tf:
        assert set(tf.getnames()) == {"debug_dir/graph.mlir", "hlo/prog.hlo"}

    # Distinct NEFF bytes pass cleanly and return structured comparison.
    (c_fixed / "neff" / "g.neff").write_bytes(b"DIFFERENT_BINARY")
    fixed_art2 = runner.collect_compiled_artifacts(c_fixed)
    cmp_res = runner.verify_distinct_stage_a_artifacts(old_art, fixed_art2)
    assert cmp_res["shared_neff_sha256"] == []
    assert len(cmp_res["old_only_neff_sha256"]) == 1
    assert len(cmp_res["fixed_only_neff_sha256"]) == 2


def test_run_boundary_proof_preserves_artifacts_and_ir_on_stage_a_failure(tmp_path: Path, monkeypatch):
    import json
    import shutil
    import tarfile

    runner = _load_runner()
    out_dir = tmp_path / "out"
    covex_repo = tmp_path / "covex"
    nki_old = tmp_path / "nki_old"
    nki_fixed = tmp_path / "nki_fixed"
    for repo in (covex_repo, nki_old, nki_fixed):
        repo.mkdir()
    created_caches: list[Path] = []

    def _fake_stage(stage_name: str, jobs: list[dict], log_dir: Path, **kwargs):
        log_dir.mkdir(parents=True, exist_ok=True)
        if stage_name == "stage0_smoke":
            return [{"name": jobs[0]["name"], "returncode": 0, "passed": True}]
        if stage_name == "stageA_control":
            for idx, job in enumerate(jobs):
                cache_dir = Path(job["meta"]["cache_dir"])
                created_caches.append(cache_dir)
                (cache_dir / "neff").mkdir(parents=True, exist_ok=True)
                (cache_dir / "debug_dir").mkdir(parents=True, exist_ok=True)
                (cache_dir / "neff" / "attn.neff").write_bytes(f"NEFF_{idx}".encode())
                (cache_dir / "debug_dir" / "attn.mlir").write_text(f"module @{job['name']} {{}}")
                (log_dir / f"{job['name']}.log").write_text(
                    f"[trn2-cache-env] {{'NKI_DISABLE_TRACE_CACHE': '1'}}\nNKI_TRACE_CACHE miss job={job['name']}\n"
                )
            raise RuntimeError("Stage A failed")
        raise AssertionError(f"Unexpected stage {stage_name}")

    monkeypatch.setattr(runner, "run_boundary_stage", _fake_stage)
    try:
        with pytest.raises(RuntimeError, match="Stage A failed"):
            runner.run_boundary_proof(
                out_dir=out_dir,
                covex_py=tmp_path / "python",
                covex_repo=covex_repo,
                nki_old=nki_old,
                nki_fixed=nki_fixed,
            )

        log_dir = out_dir / "boundary_logs"
        old_name = "old_726c501_t8192_32k_b8_compare_old"
        fixed_name = "fixed_t8192_32k_b8"
        for name in (old_name, fixed_name):
            art_file = log_dir / f"{name}_artifacts.json"
            ir_file = log_dir / f"{name}_ir.tar.gz"
            assert art_file.is_file()
            assert ir_file.is_file()
            art = json.loads(art_file.read_text())
            assert len(art["neff_sha256"]) == 1
            assert "debug_dir/attn.mlir" in art["ir_files"]
            assert len(art["cache_diagnostics"]) == 2
            with tarfile.open(ir_file, "r:gz") as tf:
                assert "debug_dir/attn.mlir" in tf.getnames()

        cmp_file = log_dir / "stageA_artifact_comparison.json"
        assert cmp_file.is_file()
        cmp_data = json.loads(cmp_file.read_text())
        assert cmp_data["shared_neff_sha256"] == []
        assert len(cmp_data["old_only_neff_sha256"]) == 1
        assert len(cmp_data["fixed_only_neff_sha256"]) == 1
    finally:
        for cache_dir in created_caches:
            shutil.rmtree(cache_dir, ignore_errors=True)


def test_run_boundary_proof_schedules_resize_control_and_32k_b32_matrix(tmp_path: Path, monkeypatch):
    import json
    import shutil

    runner = _load_runner()
    out_dir = tmp_path / "out"
    covex_repo = tmp_path / "covex"
    nki_old = tmp_path / "nki_old"
    nki_old_resize = tmp_path / "nki_old_resize"
    nki_fixed = tmp_path / "nki_fixed"
    for repo in (covex_repo, nki_old, nki_old_resize, nki_fixed):
        repo.mkdir()
    created_caches: list[Path] = []
    stages_seen: dict[str, list[dict]] = {}

    def _fake_stage(stage_name: str, jobs: list[dict], log_dir: Path, **kwargs):
        log_dir.mkdir(parents=True, exist_ok=True)
        stages_seen[stage_name] = jobs
        res = []
        for idx, job in enumerate(jobs):
            cache_dir = Path(job["meta"]["cache_dir"])
            created_caches.append(cache_dir)
            (cache_dir / "neff").mkdir(parents=True, exist_ok=True)
            (cache_dir / "neff" / "attn.neff").write_bytes(f"{stage_name}_{idx}_{job['name']}".encode())
            res.append({"name": job["name"], **job["meta"], "returncode": 0, "passed": True})
        return res

    monkeypatch.setattr(runner, "run_boundary_stage", _fake_stage)
    try:
        out = runner.run_boundary_proof(
            out_dir=out_dir,
            covex_py=tmp_path / "python",
            covex_repo=covex_repo,
            nki_old=nki_old,
            nki_fixed=nki_fixed,
            nki_old_resize=nki_old_resize,
        )
        assert out["all_passed"] is True
        stage_a_jobs = {j["name"]: j for j in stages_seen["stageA_control"]}
        assert set(stage_a_jobs) == {
            "old_726c501_t8192_32k_b8_compare_old",
            "fixed_t8192_32k_b8",
            "old_1a26d68_t2048_16k_b8_compare_old_resize",
            "fixed_t2048_16k_b8",
        }
        assert "--compare-old" in stage_a_jobs["old_726c501_t8192_32k_b8_compare_old"]["cmd"]
        assert "--compare-old-resize" in stage_a_jobs["old_1a26d68_t2048_16k_b8_compare_old_resize"]["cmd"]

        stage_b_jobs = {j["name"]: j for j in stages_seen["stageB_matrix"]}
        assert set(stage_b_jobs) == {
            "fixed_t2048_16k_b32",
            "fixed_t2048_32k_b8",
            "fixed_t2048_32k_b32",
            "fixed_t4096_16k_b8",
            "fixed_t4096_16k_b32",
            "fixed_t4096_32k_b8",
            "fixed_t4096_32k_b32",
        }
        cmp_data = json.loads((out_dir / "boundary_logs" / "stageA_artifact_comparison.json").read_text())
        assert cmp_data["shared_neff_sha256"] == []
        assert cmp_data["resize_control"]["shared_neff_sha256"] == []
        assert len(cmp_data["resize_control"]["old_only_neff_sha256"]) == 1
        assert len(cmp_data["resize_control"]["fixed_only_neff_sha256"]) == 1
    finally:
        for cache_dir in created_caches:
            shutil.rmtree(cache_dir, ignore_errors=True)


def test_runner_provenance_detector_classifies_three_pinned_attention_tkg_sources():
    """Classify the actual 726c501, 1a26d68, and working-tree attention_tkg.py sources via AST."""
    import subprocess

    runner = _load_runner()
    nki_root = STEP1_DIR.parents[2] / "nki-library"
    rel_path = "src/nkilib_src/nkilib/core/attention/attention_tkg.py"
    src_726 = subprocess.check_output(
        ["git", "-C", str(nki_root), "show", f"726c50120dbf03eed3202e541501d851b2ebd156:{rel_path}"],
        text=True,
    )
    src_1a2 = subprocess.check_output(
        ["git", "-C", str(nki_root), "show", f"1a26d689cb071f5b15355db7dbbcfd69e296e8a6:{rel_path}"],
        text=True,
    )
    src_fixed = (nki_root / rel_path).read_text()

    assert runner.inspect_attention_tkg_fixes(src_726) == {"has_add1": False, "has_dynamic_resize_fix": False}
    assert runner.inspect_attention_tkg_fixes(src_1a2) == {"has_add1": True, "has_dynamic_resize_fix": False}
    assert runner.inspect_attention_tkg_fixes(src_fixed) == {"has_add1": True, "has_dynamic_resize_fix": True}

