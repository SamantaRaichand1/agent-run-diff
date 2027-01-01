import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_run_diff.cli import render_markdown, render_text
from agent_run_diff.core import diff_summaries, load_baseline, load_candidate


def write_run(directory, name, other_cost, case_cost, case_tokens=100):
    events = [
        {"type": "llm_call", "model": "m", "cost_usd": other_cost,
         "latency_ms": 10, "input_tokens": 10, "output_tokens": 5},
        {"type": "llm_call", "case_id": "alpha", "passed": True,
         "score": 0.9, "cost_usd": case_cost, "latency_ms": 100,
         "input_tokens": case_tokens, "output_tokens": 0},
    ]
    Path(directory, name).write_text(
        "\n".join(json.dumps(e) for e in events) + "\n")


def make_sides(tmp, baseline, candidate):
    """baseline/candidate: lists of (other_cost, case_cost[, tokens])."""
    base_dir = Path(tmp, "baseline"); base_dir.mkdir()
    cand_dir = Path(tmp, "candidate"); cand_dir.mkdir()
    for i, spec in enumerate(baseline):
        write_run(base_dir, f"run{i}.jsonl", *spec)
    for i, spec in enumerate(candidate):
        write_run(cand_dir, f"run{i}.jsonl", *spec)
    return load_baseline(base_dir), load_candidate(cand_dir)


def gate(baseline, candidate, **kw):
    kw.setdefault("max_cost_increase_pct", 20.0)
    kw.setdefault("max_token_increase_pct", 20.0)
    kw.setdefault("max_latency_increase_pct", 50.0)
    return diff_summaries(baseline.representative,
                          candidate.representative,
                          baseline=baseline, candidate=candidate, **kw)


class TestCaseCostTokenDistributions(unittest.TestCase):
    def test_median_cost_regresses_when_representative_did_not(self):
        # Candidate median-cost run has the cheap case (0.001), but
        # the median candidate case cost doubled 0.001 -> 0.002.
        with tempfile.TemporaryDirectory() as tmp:
            baseline, candidate = make_sides(
                tmp,
                [(0.010, 0.001)] * 5,
                [(0.001, 0.002), (0.001, 0.002), (0.010, 0.001),
                 (0.020, 0.002), (0.020, 0.002)])
            diff = gate(baseline, candidate)
        row = diff.case_breakdown[0]
        self.assertEqual(row["before_cost"]["median"], 0.001)
        self.assertEqual(row["before_cost"]["p95"], 0.001)
        self.assertEqual(row["before_cost"]["runs"], 5)
        self.assertEqual(row["after_cost"]["median"], 0.002)
        self.assertAlmostEqual(row["median_cost_delta_usd"], 0.001)
        self.assertEqual(row["median_cost_delta_pct"], 100.0)
        self.assertLess(row["cost_mann_whitney_p"], 0.05)
        self.assertTrue(any(
            "median cost increased 100.0% (limit 20.0%): "
            "0.001000 -> 0.002000 USD" in r
            for r in diff.regressions), diff.regressions)
        self.assertFalse(any(r.startswith("cost increased")
                             for r in row["regressions"]))
        self.assertIn("0.001000 (p95 0.001000)", render_text(diff))
        self.assertIn("0.002000 (p95 0.002000)", render_markdown(diff))

    def test_median_tokens_regress_when_representative_did_not(self):
        # Equal costs: representative is the middle run (100 tokens),
        # but the median candidate case tokens doubled 100 -> 200.
        with tempfile.TemporaryDirectory() as tmp:
            baseline, candidate = make_sides(
                tmp,
                [(0.010, 0.001, 100)] * 5,
                [(0.010, 0.001, 200), (0.010, 0.001, 200),
                 (0.010, 0.001, 100), (0.010, 0.001, 200),
                 (0.010, 0.001, 200)])
            diff = gate(baseline, candidate)
        row = diff.case_breakdown[0]
        self.assertEqual(row["before_tokens"]["median"], 100)
        self.assertEqual(row["after_tokens"]["median"], 200)
        self.assertEqual(row["median_token_delta"], 100)
        self.assertEqual(row["median_token_delta_pct"], 100.0)
        self.assertLess(row["token_mann_whitney_p"], 0.05)
        self.assertTrue(any(
            "median tokens increased 100.0% (limit 20.0%): 100 -> 200"
            in r for r in diff.regressions), diff.regressions)
        self.assertFalse(any(r.startswith("tokens increased")
                             for r in row["regressions"]))

    def test_no_duplicate_when_representative_already_regressed(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline, candidate = make_sides(
                tmp, [(0.010, 0.001)] * 3, [(0.010, 0.002)] * 3)
            diff = gate(baseline, candidate)
        cost_regressions = [r for r in diff.regressions
                            if r.startswith("case alpha:")
                            and "cost increased" in r]
        self.assertEqual(len(cost_regressions), 1, diff.regressions)

    def test_within_baseline_p95_never_regresses(self):
        # Median cost rises 0.001 -> 0.0016 (+60%) but stays at or
        # below the baseline p95 of 0.002: observed variation.
        with tempfile.TemporaryDirectory() as tmp:
            baseline, candidate = make_sides(
                tmp,
                [(0.010, 0.001)] * 4 + [(0.010, 0.002)],
                [(0.001, 0.0016), (0.001, 0.0016), (0.010, 0.001),
                 (0.020, 0.0016), (0.020, 0.0016)])
            diff = gate(baseline, candidate)
        row = diff.case_breakdown[0]
        self.assertEqual(row["before_cost"]["p95"], 0.002)
        self.assertAlmostEqual(row["median_cost_delta_pct"], 60.0)
        self.assertFalse(any("median cost" in r
                             for r in diff.regressions), diff.regressions)

    def test_alpha_downgrades_insignificant_median_increase(self):
        # Overlapping token distributions: median rises past the
        # limit and the baseline p95, but the p-value stays large.
        with tempfile.TemporaryDirectory() as tmp:
            baseline, candidate = make_sides(
                tmp,
                [(0.010, 0.001, 100), (0.010, 0.001, 100),
                 (0.010, 0.001, 300)],
                [(0.010, 0.001, 400), (0.010, 0.001, 100),
                 (0.010, 0.001, 400)])
            diff = gate(baseline, candidate, significance_alpha=0.05)
        self.assertFalse(any("median tokens" in r
                             for r in diff.regressions), diff.regressions)
        self.assertTrue(any("median tokens increased" in w
                            and "not significant" in w
                            for w in diff.warnings), diff.warnings)

    def test_no_limits_reports_distributions_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline, candidate = make_sides(
                tmp, [(0.010, 0.001, 100)] * 3,
                [(0.010, 0.002, 200)] * 3)
            diff = gate(baseline, candidate, max_cost_increase_pct=None,
                        max_token_increase_pct=None)
        row = diff.case_breakdown[0]
        self.assertEqual(row["median_cost_delta_pct"], 100.0)
        self.assertEqual(row["median_token_delta_pct"], 100.0)
        self.assertFalse(any("median cost" in r or "median tokens" in r
                             for r in diff.regressions), diff.regressions)

    def test_single_run_sides_have_no_distribution_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_run(tmp, "before.jsonl", 0.010, 0.001)
            write_run(tmp, "after.jsonl", 0.010, 0.001)
            baseline = load_baseline(Path(tmp, "before.jsonl"))
            candidate = load_candidate(Path(tmp, "after.jsonl"))
            diff = gate(baseline, candidate)
        row = diff.case_breakdown[0]
        self.assertNotIn("before_cost", row)
        self.assertNotIn("before_tokens", row)


if __name__ == "__main__":
    unittest.main()
