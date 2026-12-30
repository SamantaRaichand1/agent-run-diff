import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_run_diff.cli import main, render_markdown, render_text
from agent_run_diff.core import (TraceError, diff_summaries, load_baseline,
                                 load_candidate, mann_whitney_p)


def write_run(directory, name, cost, *, errors=0, cases=None):
    events = [{"type": "llm_call", "model": "m", "cost_usd": cost,
               "latency_ms": 100, "input_tokens": 10, "output_tokens": 5}]
    for _ in range(errors):
        events.append({"type": "tool_call", "name": "search",
                       "status": "error"})
    for case_id, passed in (cases or {}).items():
        events.append({"type": "case_result", "case_id": case_id,
                       "passed": passed, "cost_usd": 0.001})
    path = Path(directory, name)
    path.write_text("\n".join(json.dumps(e) for e in events) + "\n")
    return path


def make_dirs(tmp, baseline_costs, candidate_costs, **kw):
    base_dir = Path(tmp, "baseline"); base_dir.mkdir()
    cand_dir = Path(tmp, "candidate"); cand_dir.mkdir()
    for i, cost in enumerate(baseline_costs):
        write_run(base_dir, f"run{i}.jsonl", cost,
                  cases=kw.get("baseline_cases"))
    cand_cases = kw.get("candidate_cases") or [None] * len(candidate_costs)
    cand_errors = kw.get("candidate_errors") or [0] * len(candidate_costs)
    for i, cost in enumerate(candidate_costs):
        write_run(cand_dir, f"run{i}.jsonl", cost, errors=cand_errors[i],
                  cases=cand_cases[i])
    return load_baseline(base_dir), load_candidate(cand_dir)


def gate(baseline, candidate, **kw):
    kw.setdefault("max_cost_increase_pct", 20.0)
    return diff_summaries(baseline.representative, candidate.representative,
                          baseline=baseline, candidate=candidate, **kw)


class TestMannWhitney(unittest.TestCase):
    def test_all_candidate_above_all_baseline_exact(self):
        # 3v3, complete separation: only 1 of C(6,3)=20 splits is this extreme.
        self.assertAlmostEqual(mann_whitney_p([1, 2, 3], [4, 5, 6]), 0.05)

    def test_identical_distributions_not_significant(self):
        self.assertGreater(mann_whitney_p([1, 2, 3, 4], [1, 2, 3, 4]), 0.4)

    def test_empty_side(self):
        self.assertIsNone(mann_whitney_p([], [1]))
        self.assertIsNone(mann_whitney_p([1], []))

    def test_large_sample_normal_approximation(self):
        baseline = list(range(50))
        candidate = list(range(25, 75))
        p = mann_whitney_p(baseline, candidate)
        self.assertLess(p, 0.001)


class TestCandidateDirectory(unittest.TestCase):
    def test_outlier_candidate_run_warns_not_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline, candidate = make_dirs(
                tmp, [0.10, 0.10, 0.10], [0.10, 0.11, 0.50])
            diff = gate(baseline, candidate)
            self.assertEqual(diff.regressions, [])
            self.assertTrue(any("1/3 candidate runs exceeded" in w
                                for w in diff.warnings), diff.warnings)

    def test_median_candidate_over_limit_regresses(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline, candidate = make_dirs(
                tmp, [0.10, 0.10, 0.10], [0.20, 0.21, 0.22])
            diff = gate(baseline, candidate)
            self.assertTrue(any("cost increased" in r
                                and "candidate median of 3 runs" in r
                                for r in diff.regressions), diff.regressions)

    def test_candidate_distribution_in_json_and_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline, candidate = make_dirs(
                tmp, [0.10, 0.11, 0.12], [0.20, 0.21, 0.22])
            diff = gate(baseline, candidate)
            data = diff.to_dict()
            self.assertEqual(data["candidate"]["runs"], 3)
            self.assertAlmostEqual(
                data["candidate"]["metrics"]["cost_usd"]["median"], 0.21)
            self.assertIn("mann_whitney_p", data["significance"]["cost_usd"])
            self.assertIn("candidate: 3 runs", render_text(diff))
            self.assertIn("Candidate: 3 runs", render_markdown(diff))
            self.assertIn("Mann-Whitney p=", render_text(diff))

    def test_alpha_gating_uses_mann_whitney(self):
        # 5v5 complete separation: MW p = 1/C(10,5) ~= 0.004 <= 0.05,
        # while the empirical p floor 1/6 ~= 0.167 could never pass.
        with tempfile.TemporaryDirectory() as tmp:
            baseline, candidate = make_dirs(
                tmp, [0.10] * 5, [0.20] * 5)
            diff = gate(baseline, candidate, significance_alpha=0.05)
            self.assertTrue(any("Mann-Whitney p=" in r
                                for r in diff.regressions), diff.regressions)

    def test_alpha_downgrades_overlapping_distributions(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Candidate median 0.14 is >20% over the baseline median
            # and past its p95, but the distributions overlap heavily.
            baseline, candidate = make_dirs(
                tmp, [0.10] * 9 + [0.13],
                [0.01, 0.03, 0.05, 0.07, 0.13,
                 0.15, 0.17, 0.19, 0.21, 0.23])
            diff = gate(baseline, candidate, significance_alpha=0.05)
            self.assertEqual(diff.regressions, [])
            self.assertTrue(any("not significant at alpha" in w
                                for w in diff.warnings), diff.warnings)

    def test_flaky_errors_warn_median_errors_regress(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline, candidate = make_dirs(
                tmp, [0.10, 0.10, 0.10], [0.10, 0.10, 0.10],
                candidate_errors=[0, 0, 2])
            diff = gate(baseline, candidate)
            self.assertEqual(diff.regressions, [])
            self.assertTrue(any("flaky" in w for w in diff.warnings))
        with tempfile.TemporaryDirectory() as tmp:
            baseline, candidate = make_dirs(
                tmp, [0.10, 0.10, 0.10], [0.10, 0.10, 0.10],
                candidate_errors=[1, 2, 3])
            diff = gate(baseline, candidate)
            self.assertTrue(any("errors increased" in r
                                for r in diff.regressions), diff.regressions)

    def test_case_majority_fail_regresses_minority_warns(self):
        base_cases = {"refund": True}
        with tempfile.TemporaryDirectory() as tmp:
            baseline, candidate = make_dirs(
                tmp, [0.10, 0.10, 0.10], [0.10, 0.10, 0.10],
                baseline_cases=base_cases,
                candidate_cases=[{"refund": False}, {"refund": True},
                                 {"refund": False}])
            diff = gate(baseline, candidate)
            self.assertTrue(any("pass rate dropped 100% -> 33%" in r
                                for r in diff.regressions), diff.regressions)
            row = diff.case_breakdown[0]
            self.assertAlmostEqual(row["after_pass_rate"]["pass_rate"], 1 / 3)
        with tempfile.TemporaryDirectory() as tmp:
            baseline, candidate = make_dirs(
                tmp, [0.10, 0.10, 0.10], [0.10, 0.10, 0.10],
                baseline_cases=base_cases,
                candidate_cases=[{"refund": False}, {"refund": True},
                                 {"refund": True}])
            diff = gate(baseline, candidate)
            self.assertEqual(diff.regressions, [])
            self.assertTrue(any("pass rate dropped" in w and "flaky" in w
                                for w in diff.warnings), diff.warnings)

    def test_case_missing_from_majority_of_candidate_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline, candidate = make_dirs(
                tmp, [0.10, 0.10, 0.10], [0.09, 0.10, 0.11],
                baseline_cases={"refund": True},
                candidate_cases=[{}, {"refund": True}, {}])
            diff = gate(baseline, candidate)
            self.assertTrue(any("missing in 2/3 candidate runs" in r
                                for r in diff.regressions), diff.regressions)

    def test_empty_candidate_directory_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(TraceError):
                load_candidate(tmp)

    def test_cli_candidate_directory_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            base_dir = Path(tmp, "baseline"); base_dir.mkdir()
            cand_dir = Path(tmp, "candidate"); cand_dir.mkdir()
            for i in range(3):
                write_run(base_dir, f"run{i}.jsonl", 0.10)
                write_run(cand_dir, f"run{i}.jsonl", 0.10)
            write_run(cand_dir, "run2.jsonl", 0.90)  # outlier only
            out = io.StringIO()
            with redirect_stdout(out):
                code = main([str(base_dir), str(cand_dir)])
            self.assertEqual(code, 0)
            self.assertIn("candidate: 3 runs", out.getvalue())
            for i in range(3):
                write_run(cand_dir, f"run{i}.jsonl", 0.30)
            with redirect_stdout(io.StringIO()):
                code = main([str(base_dir), str(cand_dir)])
            self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
