# SPDX-License-Identifier: Apache-2.0
"""Unit tests for AgentX phase-split scoring and PR benchmark / headline promotion gate."""

from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "benchmarks" / "agentx"))

import score as score_mod  # noqa: E402
import validate_pr_gate as gate_mod  # noqa: E402
from prices import DEFAULT_PRICES  # noqa: E402


def _make_valid_export_lines(
    n_prof: int = 12,
    n_warm_ok: int = 2,
    n_warm_err: int = 3,
    n_prof_err: int = 0,
    duration_s: float = 3605.0,
    itl_ms: float = 50.0,
    ttft_ms: float = 2000.0,
    e2e_ms: float = 40000.0,
    isl: int = 120000,
    osl: int = 600,
) -> str:
    """Create a realistic finalized profile_export.jsonl spanning `duration_s`."""
    rows: list[dict] = []
    for _ in range(n_warm_ok):
        rows.append(
            {
                "metadata": {"benchmark_phase": "warmup"},
                "metrics": {
                    "input_sequence_length": isl,
                    "output_sequence_length": osl,
                },
            }
        )
    for _ in range(n_warm_err):
        rows.append(
            {
                "metadata": {"benchmark_phase": "warmup"},
                "error": {"type": "CancelledError"},
            }
        )
    base_ns = 1_000_000_000
    step_ns = int((duration_s * 1e9) / max(1, n_prof))
    for idx in range(n_prof):
        start_ns = base_ns + idx * step_ns
        end_ns = (
            base_ns + int(duration_s * 1e9)
            if idx == n_prof - 1
            else start_ns + int(e2e_ms * 1e6)
        )
        rows.append(
            {
                "metadata": {
                    "benchmark_phase": "profiling",
                    "request_start_ns": start_ns,
                    "request_end_ns": end_ns,
                },
                "metrics": {
                    "input_sequence_length": isl,
                    "output_sequence_length": osl,
                    "time_to_first_token": ttft_ms,
                    "request_latency": e2e_ms,
                    "inter_token_latency": itl_ms,
                },
            }
        )
    for _ in range(n_prof_err):
        rows.append(
            {
                "metadata": {"benchmark_phase": "profiling"},
                "error": {"type": "InvalidInferenceResultError"},
            }
        )
    return "\n".join(json.dumps(r) for r in rows) + "\n"


def _build_checked_promotion_body(template: str, scored_points: dict[str, dict]) -> str:
    """Populate all 6 C1-C32 rows and all 6 named promotion attestations with evidence."""
    body = template
    for c_low in gate_mod.REQUIRED_CONCS:
        c_up = c_low.upper()
        sc = scored_points[c_low]
        row = (
            f"| {c_up} "
            f"| 10.0 -> {sc['p90_interactivity_tok_s_per_user']} "
            f"| 300.0 -> {sc['total_tok_s_per_chip']} "
            f"| 1.5 -> {sc['output_tok_s_per_chip']} "
            f"| 8.0 -> {sc['ttft_p90_s']} "
            f"| 90.0 -> {sc['e2e_p90_s']} "
            f"| {sc['duration_s']}s / {sc['profiling_requests_ok']} "
            f"| {sc['profiling_requests_error']} / {sc['warmup_requests_error']} |"
        )
        body = body.replace(f"| {c_up} | | | | | | | |", row)

    evidences = [
        "benchmarks/results/2026-12-20-ergo-full.json",
        "contrib/models/ergo/README.md#dspark",
        "contrib/models/ergo/src/mxfp4.py",
        "contrib/models/ergo/src/kernels/moe_cte.py",
        "contrib/models/ergo/src/factory.py",
        "9f7042e49254e1891c7e5f0db9837eb804eca091",
    ]
    idx = 0

    def _fill_box(match: re.Match[str]) -> str:
        nonlocal idx
        line = match.group(0).replace("- [ ]", "- [x]", 1)
        ev = evidences[idx % len(evidences)]
        idx += 1
        return f"{line} {ev}"

    promo_pat = re.compile(
        r"(### Ergo Headline / SemiAnalysis Promotion Gate.*?)(?=\n## Accuracy)",
        re.S,
    )
    body = promo_pat.sub(
        lambda m: re.sub(r"^\s*-\s*\[\s\]\s+.+$", _fill_box, m.group(1), flags=re.M),
        body,
    )
    body = body.replace(
        "Results file & sanitized exports: benchmarks/results/",
        "Results file & sanitized exports: benchmarks/results/2026-12-20-ergo-full.json",
    )
    return body


class TestAgentXScorerAndPRGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.template = (REPO_ROOT / ".github" / "pull_request_template.md").read_text()
        cls.base_readme = (REPO_ROOT / "README.md").read_text()

    def test_01_score_reproduces_all_four_committed_ergo_exports(self) -> None:
        expected = {
            "2026-12-10-ergo-decode-buckets/c1": (160, 1, 0, 11),
            "2026-12-10-ergo-decode-buckets/c4": (195, 1, 18, 26),
            "2026-12-06-ergo-agentx-c24-c32/c24": (136, 0, 19, 32),
            "2026-12-06-ergo-agentx-c24-c32/c32": (100, 0, 20, 47),
        }
        for rel, (p_ok, p_err, w_ok, w_err) in expected.items():
            res = score_mod.score(
                REPO_ROOT / "benchmarks" / "results" / rel,
                16,
                dict(DEFAULT_PRICES),
                strict_finalized=True,
            )
            self.assertEqual(res["profiling_requests_ok"], p_ok, rel)
            self.assertEqual(res["profiling_requests_error"], p_err, rel)
            self.assertEqual(res["warmup_requests_ok"], w_ok, rel)
            self.assertEqual(res["warmup_requests_error"], w_err, rel)
            self.assertEqual(res["unknown_phases"], {}, rel)

    def test_02_score_exposes_unknown_and_missing_phases_while_preserving_legacy(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            rows = [
                {
                    "metadata": {
                        "request_start_ns": 1_000_000_000,
                        "request_end_ns": 11_000_000_000,
                    },
                    "metrics": {
                        "input_sequence_length": 1000,
                        "output_sequence_length": 50,
                        "time_to_first_token": 500,
                        "request_latency": 2000,
                        "inter_token_latency": 40,
                    },
                },
                {
                    "metadata": {"benchmark_phase": "cooldown"},
                    "error": {"type": "CooldownAbort"},
                },
            ]
            (p / "profile_export.jsonl").write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n"
            )
            res = score_mod.score(p, 16, dict(DEFAULT_PRICES))
            # Legacy behavior preserved: missing phase scored as profiling, non-profiling as warmup
            self.assertEqual(res["profiled"], 1)
            self.assertEqual(res["warmup_dropped"], 1)
            # Explicit unknown-phase counters expose both for promotion review
            self.assertEqual(res["unknown_phase_requests_ok"], 1)
            self.assertEqual(res["unknown_phase_requests_error"], 1)
            self.assertEqual(res["unknown_phases"], {"<missing>": 1, "cooldown": 1})

    def test_03_score_strict_finalized_rejects_truncated_last_line(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            content = _make_valid_export_lines(n_prof=3) + '{"half_written": '
            (p / "profile_export.jsonl").write_text(content)
            # Non-strict mode tolerates an active writer's trailing partial line
            res = score_mod.score(p, 16, dict(DEFAULT_PRICES), strict_finalized=False)
            self.assertEqual(res["profiling_requests_ok"], 3)
            # Strict finalized mode rejects it
            with self.assertRaises(SystemExit):
                score_mod.score(p, 16, dict(DEFAULT_PRICES), strict_finalized=True)

    def test_04_empty_template_fails(self) -> None:
        ok, errs, _ = gate_mod.validate_gate(
            REPO_ROOT,
            ["benchmarks/results/2026-12-13-ergo-test.md"],
            self.template,
        )
        self.assertFalse(ok)
        self.assertTrue(any("at least one measured row" in e for e in errs), errs)

    def test_05_internal_c24_only_experiment_passes_with_tradeoff_warning(self) -> None:
        body = self.template.replace(
            "| C1 | | | | | | | |",
            "| C1 | not run (C24 queue experiment) | | | | | | |",
        ).replace(
            "| C24 | | | | | | | |",
            "| C24 | 0.567 -> 5.049 | 244.7 -> 368.4 | 0.880 -> 1.920 | 318.3 -> 1037.1 | 1267 -> 1300 | 3600s / 212 | 0 / 34 |",
        )
        ok, errs, warns = gate_mod.validate_gate(
            REPO_ROOT,
            ["vllm_neuron/vllm/core/scheduler.py", "benchmarks/results/2026-12-13-ergo-c24.md"],
            body,
        )
        self.assertTrue(ok, errs)
        self.assertTrue(any("P90 TTFT s" in w for w in warns), warns)

    def test_06_internal_pr_fails_when_2pct_no_regression_falsely_checked(self) -> None:
        body = self.template.replace(
            "| C8 | | | | | | | |",
            "| C8 | 4.336 -> 5.422 | 716.6 -> 202.6 | 3.349 -> 0.786 | 5.49 -> 280.81 | 213.5 -> 379.6 | 3600s / 40 | 0 / 10 |",
        ).replace(
            "- [ ] At least +3% tok/s or −5% TTFT/ITL, with no reported metric at any tested concurrency worse by more than 2%",
            "- [x] At least +3% tok/s or −5% TTFT/ITL, with no reported metric at any tested concurrency worse by more than 2%",
        )
        ok, errs, _ = gate_mod.validate_gate(
            REPO_ROOT,
            ["contrib/models/ergo/src/model.py", "benchmarks/results/2026-12-13-ergo.md"],
            body,
        )
        self.assertFalse(ok)
        self.assertTrue(any("<= 2% no-regression" in e for e in errs), errs)

    def test_07_incomplete_5_to_7_cell_ergo_row_rejected_not_generic(self) -> None:
        # 5-cell C24 row inside ### Ergo AgentX must NOT fall through into generic_rows
        body = self.template.replace(
            "| C24 | | | | | | | |",
            "| C24 | 5.05 | 368.4 | 1.92 | 285.0 |",
        )
        ok, errs, _ = gate_mod.validate_gate(
            REPO_ROOT,
            ["contrib/models/ergo/src/model.py", "benchmarks/results/2026-12-13-ergo.md"],
            body,
        )
        self.assertFalse(ok)
        self.assertTrue(any("has only 5 column(s)" in e for e in errs), errs)

    def test_08_non_ergo_pr_updating_unrelated_readme_subsection_passes(self) -> None:
        body = self.template.replace(
            "| | | | | |",
            "| P90 tok/s/user | C8 | 41.2 | 48.9 | +18.7% |",
            1,
        )
        head_readme = self.base_readme.replace(
            "## Architecture",
            "### Qwen3-32B\n\n| Model | C8 |\n|---|---|\n| Qwen3-32B | 48.9 |\n\n## Architecture",
        )
        ok, errs, _ = gate_mod.validate_gate(
            REPO_ROOT,
            ["vllm_neuron/model/qwen3/model.py", "benchmarks/results/2026-12-18-qwen3.md", "README.md"],
            body,
            base_readme_text=self.base_readme,
            head_readme_text=head_readme,
        )
        self.assertTrue(ok, errs)

    def test_09_unrelated_readme_logo_edit_with_no_perf_change_passes(self) -> None:
        head_readme = self.base_readme.replace('height="58"', 'height="60"')
        ok, errs, _ = gate_mod.validate_gate(
            REPO_ROOT,
            ["README.md", "docs/assets/covex-logo-light.svg"],
            "## Summary\nLogo tweak.",
            labels={"no-perf-change"},
            base_readme_text=self.base_readme,
            head_readme_text=head_readme,
        )
        self.assertTrue(ok, errs)

    def test_10_chart_only_split_pr_blocked_even_with_no_perf_change(self) -> None:
        # Split-PR loophole: chart-only PR with no-perf-change and no results in diff MUST fail
        ok, errs, _ = gate_mod.validate_gate(
            REPO_ROOT,
            ["docs/assets/ergo-agentx-frontier-light.svg"],
            self.template,
            labels={"no-perf-change"},
        )
        self.assertFalse(ok)

    def test_11_readme_ergo_row_only_split_pr_blocked_even_with_no_perf_change(self) -> None:
        head_readme = self.base_readme.replace("**19.9** (+42%)", "**24.7** (+77%)")
        ok, errs, _ = gate_mod.validate_gate(
            REPO_ROOT,
            ["README.md"],
            self.template,
            labels={"no-perf-change"},
            base_readme_text=self.base_readme,
            head_readme_text=head_readme,
        )
        self.assertFalse(ok)

    def test_12_empty_json_object_exports_with_inflated_summary_fail_rescoring(self) -> None:
        # Codex P1 regression test: `{}` exports claiming 150 profiled requests in summary MUST fail
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            res_dir = root / "benchmarks/results/2026-12-20-ergo-full"
            fake_sc = {
                "duration_s": 3605.0,
                "profiling_requests_ok": 150,
                "profiling_requests_error": 0,
                "warmup_requests_ok": 10,
                "warmup_requests_error": 12,
                "p90_interactivity_tok_s_per_user": 20.0,
                "total_tok_s_per_chip": 1255.0,
                "output_tok_s_per_chip": 6.25,
                "ttft_p90_s": 2.0,
                "e2e_p90_s": 40.0,
            }
            san_recs = {}
            pts = {}
            for c in gate_mod.REQUIRED_CONCS:
                cdir = res_dir / c
                cdir.mkdir(parents=True)
                (cdir / "profile_export.jsonl").write_text("{}\n")
                san_recs[c] = f"2026-12-20-ergo-full/{c}/profile_export.jsonl"
                pts[c] = dict(fake_sc)
            (root / "benchmarks/results/2026-12-20-ergo-full.json").write_text(
                json.dumps(
                    {
                        "model": "Amazon-FMR/Ergo",
                        "checkpoint_revision": "746d7568105afa62f08e88f7632cef007897e1be",
                        "engine": "Covex-Code/covex-neuron@9f7042e",
                        "chips_used": 16,
                        "points": pts,
                        "sanitized_records": san_recs,
                    }
                )
            )
            body = _build_checked_promotion_body(
                self.template, {c: fake_sc for c in gate_mod.REQUIRED_CONCS}
            )
            ok, errs, _ = gate_mod.validate_gate(
                root,
                ["docs/assets/ergo-agentx-frontier-light.svg", "benchmarks/results/2026-12-20-ergo-full.json"],
                body,
            )
            self.assertFalse(ok)
            self.assertTrue(
                any("score.py rejected" in e or "unknown/missing benchmark_phase" in e for e in errs),
                errs,
            )

    def test_13_valid_six_point_curve_passes_and_mutations_fail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            res_dir = root / "benchmarks/results/2026-12-20-ergo-full"
            san_recs: dict[str, str] = {}
            pts: dict[str, dict] = {}
            for idx, c in enumerate(gate_mod.REQUIRED_CONCS):
                cdir = res_dir / c
                cdir.mkdir(parents=True)
                (cdir / "profile_export.jsonl").write_text(
                    _make_valid_export_lines(
                        n_prof=20 + idx * 5,
                        itl_ms=40.0 + idx * 10.0,
                        ttft_ms=1500.0 + idx * 500.0,
                        e2e_ms=30000.0 + idx * 5000.0,
                    )
                )
                sc = score_mod.score(cdir, 16, dict(DEFAULT_PRICES), c, strict_finalized=True)
                san_recs[c] = f"2026-12-20-ergo-full/{c}/profile_export.jsonl"
                pts[c] = sc

            jf = root / "benchmarks/results/2026-12-20-ergo-full.json"
            summary_payload = {
                "model": "Amazon-FMR/Ergo",
                "checkpoint_revision": "746d7568105afa62f08e88f7632cef007897e1be",
                "engine": "Covex-Code/covex-neuron@9f7042e",
                "chips_used": 16,
                "points": pts,
                "sanitized_records": san_recs,
            }
            jf.write_text(json.dumps(summary_payload))

            new_readme_row = (
                "| [Dec 20 DSpark](benchmarks/results/2026-12-20-ergo-full.md) *(unofficial)* | "
                + " | ".join(
                    str(pts[c]["p90_interactivity_tok_s_per_user"])
                    for c in gate_mod.REQUIRED_CONCS
                )
                + " |"
            )
            target_line = "| [Decode buckets 2, 4](benchmarks/results/2026-12-10-ergo-decode-buckets.md) *(preliminary)* | **19.9** (+42%) | **12.8** (+11%) | — | — | — | — |"
            head_readme = self.base_readme.replace(
                target_line, target_line + "\n" + new_readme_row
            )
            body = _build_checked_promotion_body(self.template, pts)

            # A. Genuine 6-point 1h 0-error curve with matching exports, table, README & evidence -> PASS
            ok, errs, _ = gate_mod.validate_gate(
                root,
                ["README.md", "docs/assets/ergo-agentx-frontier-light.svg"],
                body,
                labels={"no-perf-change"},
                base_readme_text=self.base_readme,
                head_readme_text=head_readme,
            )
            self.assertTrue(ok, errs)

            # B. Mismatched README number (claiming 99.9 at C1) -> FAIL
            bad_readme = head_readme.replace(
                str(pts["c1"]["p90_interactivity_tok_s_per_user"]), "99.9", 1
            )
            ok, errs, _ = gate_mod.validate_gate(
                root,
                ["README.md"],
                body,
                base_readme_text=self.base_readme,
                head_readme_text=bad_readme,
            )
            self.assertFalse(ok)
            self.assertTrue(any("README.md new Ergo table row" in e for e in errs), errs)

            # C. Duplicating one attestation while dropping native MXFP4 -> FAIL
            dup_body = re.sub(
                r"^\s*-\s*\[x\].*Native per-32-block.*$",
                "- [x] Allowed KV cache dtypes (`BF16` sliding-window layers) — Evidence: contrib/models/ergo/src/factory.py",
                body,
                flags=re.M,
            )
            ok, errs, _ = gate_mod.validate_gate(
                root,
                ["docs/assets/ergo-agentx-frontier-light.svg"],
                dup_body,
            )
            self.assertFalse(ok)
            self.assertTrue(
                any("native per-32-block MXFP4" in e for e in errs), errs
            )

            # D. Missing supporting evidence link after `Evidence:` -> FAIL
            no_ev_body = body.replace(
                "Evidence: contrib/models/ergo/src/mxfp4.py", "Evidence:   "
            )
            ok, errs, _ = gate_mod.validate_gate(
                root,
                ["docs/assets/ergo-agentx-frontier-light.svg"],
                no_ev_body,
            )
            self.assertFalse(ok)
            self.assertTrue(any("supporting evidence" in e for e in errs), errs)

            # E. Duplicate export path shared across C24 and C32 -> FAIL
            dup_payload = json.loads(jf.read_text())
            dup_payload["sanitized_records"]["c32"] = dup_payload["sanitized_records"]["c24"]
            jf.write_text(json.dumps(dup_payload))
            ok, errs, _ = gate_mod.validate_gate(
                root,
                ["docs/assets/ergo-agentx-frontier-light.svg"],
                body,
            )
            self.assertFalse(ok)
            self.assertTrue(any("duplicate profile_export.jsonl" in e for e in errs), errs)


if __name__ == "__main__":
    unittest.main()
