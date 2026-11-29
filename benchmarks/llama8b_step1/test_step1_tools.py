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
