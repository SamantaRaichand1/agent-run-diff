import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_run_diff.cli import render_markdown, render_text
from agent_run_diff.core import diff_summaries, load_baseline, load_candidate


def write_run(directory, name, cost, latency):
    events = [
        {"type": "llm_call", "model": "m", "cost_usd": cost,
         "latency_ms": 10, "input_tokens": 10, "output_tokens": 5},
        {"type": "llm_call", "case_id": "alpha", "passed": True,
         "score": 0.9, "cost_usd": 0.001, "latency_ms": latency},
    ]
    Path(directory, name).write_text(
        "\n".join(json.dumps(e) for e in events) + "\n")


def make_sides(tmp, baseline_latencies, candidate_latencies,
               candidate_costs=None):
    base_dir = Path(tmp, "baseline"); base_dir.mkdir()
    cand_dir = Path(tmp, "candidate"); cand_dir.mkdir()
    for i, latency in enumerate(baseline_latencies):
        write_run(base_dir, f"run{i}.jsonl", 0.01, latency)
    costs = candidate_costs or [0.01] * len(candidate_latencies)
    for i, (cost, latency) in enumerate(zip(costs, candidate_latencies)):
        write_run(cand_dir, f"run{i}.jsonl", cost, latency)
    return load_baseline(base_dir), load_candidate(cand_dir)


def gate(baseline, candidate, **kw):
    kw.setdefault("max_latency_increase_pct", 50.0)
    return diff_summaries(baseline.representative,
                          candidate.representative,
                          baseline=baseline, candidate=candidate, **kw)


class TestCaseLatencyDistributions(unittest.TestCase):
    def test_median_latency_regresses_when_representative_did_not(self):
        # Candidate median-cost run is fast (110 ms), but the median
        # candidate latency doubled 100 -> 200 ms.
        with tempfile.TemporaryDirectory() as tmp:
            baseline, candidate = make_sides(
                tmp, [100] * 5, [200, 200, 110, 200, 200],
                candidate_costs=[0.008, 0.009, 0.010, 0.011, 0.012])
            diff = gate(baseline, candidate)
        row = diff.case_breakdown[0]
        self.assertEqual(row["before_latency"]["median"], 100)
        self.assertEqual(row["before_latency"]["p95"], 100)
        self.assertEqual(row["before_latency"]["runs"], 5)
        self.assertEqual(row["after_latency"]["median"], 200)
        self.assertEqual(row["after_latency"]["max"], 200)
        self.assertEqual(row["median_latency_delta_ms"], 100)
        self.assertEqual(row["median_latency_delta_pct"], 100.0)
        self.assertLess(row["latency_mann_whitney_p"], 0.05)
        self.assertTrue(any(
            "median latency increased 100.0% (limit 50.0%): 100 -> 200 ms"
            in r for r in diff.regressions), diff.regressions)
        self.assertFalse(any(r.startswith("latency increased")
                             for r in row["regressions"]))
        self.assertIn("100 (p95 100)", render_text(diff))
        self.assertIn("200 (p95 200)", render_markdown(diff))

    def test_no_duplicate_when_representative_already_regressed(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline, candidate = make_sides(tmp, [100] * 3, [200] * 3)
            diff = gate(baseline, candidate)
        latency_regressions = [r for r in diff.regressions
                               if r.startswith("case alpha:")
                               and "latency increased" in r]
        self.assertEqual(len(latency_regressions), 1, diff.regressions)

    def test_within_baseline_p95_never_regresses(self):
        # Median rises 100 -> 160 (+60% over the limit) but stays at
        # or below the baseline p95 of 200: observed variation.
        with tempfile.TemporaryDirectory() as tmp:
            baseline, candidate = make_sides(
                tmp, [100, 100, 100, 100, 200], [160, 160, 100, 160, 160],
                candidate_costs=[0.008, 0.009, 0.010, 0.011, 0.012])
            diff = gate(baseline, candidate)
        row = diff.case_breakdown[0]
        self.assertEqual(row["before_latency"]["p95"], 200)
        self.assertEqual(row["median_latency_delta_pct"], 60.0)
        self.assertFalse(any("median latency" in r
                             for r in diff.regressions), diff.regressions)

    def test_alpha_downgrades_insignificant_median_increase(self):
        # Overlapping distributions: median rises past the limit and
        # the baseline p95, but the p-value stays large.
        with tempfile.TemporaryDirectory() as tmp:
            baseline, candidate = make_sides(
                tmp, [100, 100, 300], [400, 100, 400],
                candidate_costs=[0.008, 0.009, 0.010])
            diff = gate(baseline, candidate, significance_alpha=0.05)
        self.assertFalse(any("median latency" in r
                             for r in diff.regressions), diff.regressions)
        self.assertTrue(any("median latency increased" in w
                            and "not significant" in w
                            for w in diff.warnings), diff.warnings)

    def test_no_latency_limit_reports_distribution_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline, candidate = make_sides(tmp, [100] * 3, [200] * 3)
            diff = gate(baseline, candidate, max_latency_increase_pct=None)
        row = diff.case_breakdown[0]
        self.assertEqual(row["median_latency_delta_pct"], 100.0)
        self.assertFalse(any("latency" in r for r in diff.regressions),
                         diff.regressions)

    def test_stable_latency_no_regression(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline, candidate = make_sides(
                tmp, [90, 100, 110], [90, 100, 110])
            diff = gate(baseline, candidate)
        row = diff.case_breakdown[0]
        self.assertEqual(row["median_latency_delta_ms"], 0)
        self.assertGreater(row["latency_mann_whitney_p"], 0.4)
        self.assertEqual(diff.regressions, [])

    def test_single_run_sides_have_no_distribution_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_run(tmp, "before.jsonl", 0.01, 100)
            write_run(tmp, "after.jsonl", 0.01, 100)
            baseline = load_baseline(Path(tmp, "before.jsonl"))
            candidate = load_candidate(Path(tmp, "after.jsonl"))
            diff = gate(baseline, candidate)
        self.assertNotIn("before_latency", diff.case_breakdown[0])


if __name__ == "__main__":
    unittest.main()
