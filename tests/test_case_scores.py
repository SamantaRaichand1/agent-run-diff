import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_run_diff.cli import render_markdown, render_text
from agent_run_diff.core import diff_summaries, load_baseline, load_candidate


def write_run(directory, name, cost, score):
    events = [
        {"type": "llm_call", "model": "m", "cost_usd": cost,
         "latency_ms": 100, "input_tokens": 10, "output_tokens": 5},
        {"type": "case_result", "case_id": "alpha", "passed": True,
         "score": score, "cost_usd": 0.001},
    ]
    Path(directory, name).write_text(
        "\n".join(json.dumps(e) for e in events) + "\n")


def make_sides(tmp, baseline_scores, candidate_scores,
               candidate_costs=None):
    base_dir = Path(tmp, "baseline"); base_dir.mkdir()
    cand_dir = Path(tmp, "candidate"); cand_dir.mkdir()
    for i, score in enumerate(baseline_scores):
        write_run(base_dir, f"run{i}.jsonl", 0.01, score)
    costs = candidate_costs or [0.01] * len(candidate_scores)
    for i, (cost, score) in enumerate(zip(costs, candidate_scores)):
        write_run(cand_dir, f"run{i}.jsonl", cost, score)
    return load_baseline(base_dir), load_candidate(cand_dir)


def gate(baseline, candidate, **kw):
    return diff_summaries(baseline.representative,
                          candidate.representative,
                          baseline=baseline, candidate=candidate, **kw)


class TestCaseScoreDistributions(unittest.TestCase):
    def test_median_drop_regresses_when_representative_did_not(self):
        # Candidate median-cost run scored 0.95 (no representative drop),
        # but the median candidate score fell 0.9 -> 0.7.
        with tempfile.TemporaryDirectory() as tmp:
            baseline, candidate = make_sides(
                tmp, [0.9] * 5, [0.7, 0.7, 0.95, 0.7, 0.7],
                candidate_costs=[0.008, 0.009, 0.010, 0.011, 0.012])
            diff = gate(baseline, candidate)
        row = diff.case_breakdown[0]
        self.assertEqual(row["before_scores"]["median"], 0.9)
        self.assertEqual(row["before_scores"]["runs"], 5)
        self.assertEqual(row["after_scores"]["median"], 0.7)
        self.assertEqual(row["after_scores"]["max"], 0.95)
        self.assertAlmostEqual(row["median_score_delta"], -0.2)
        self.assertLess(row["score_mann_whitney_p"], 0.05)
        self.assertTrue(any("median score dropped 0.9 -> 0.7" in r
                            for r in diff.regressions), diff.regressions)
        self.assertFalse(any(r.startswith("score dropped")
                             for r in row["regressions"]))
        self.assertIn("score median 0.9 (n=5)", render_text(diff))
        self.assertIn("score median 0.7 (n=5)", render_markdown(diff))

    def test_no_duplicate_when_representative_already_dropped(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline, candidate = make_sides(tmp, [0.9] * 3, [0.7] * 3)
            diff = gate(baseline, candidate)
        score_regressions = [r for r in diff.regressions
                             if "score dropped" in r]
        self.assertEqual(len(score_regressions), 1, diff.regressions)

    def test_alpha_downgrades_insignificant_median_drop(self):
        # Overlapping distributions: median drops, p stays large.
        with tempfile.TemporaryDirectory() as tmp:
            baseline, candidate = make_sides(
                tmp, [0.5, 0.9, 0.9], [0.5, 0.95, 0.5],
                candidate_costs=[0.008, 0.009, 0.010])
            diff = gate(baseline, candidate, significance_alpha=0.05)
        self.assertFalse(any("median score" in r
                             for r in diff.regressions), diff.regressions)
        self.assertTrue(any("median score dropped" in w
                            and "not significant" in w
                            for w in diff.warnings), diff.warnings)

    def test_tolerance_covers_small_median_drop(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline, candidate = make_sides(
                tmp, [0.9] * 3, [0.85, 0.85, 0.95],
                candidate_costs=[0.008, 0.009, 0.010])
            diff = gate(baseline, candidate, score_drop_tolerance=0.1)
        self.assertFalse(any("median score" in r
                             for r in diff.regressions), diff.regressions)

    def test_stable_scores_report_distribution_without_regression(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline, candidate = make_sides(
                tmp, [0.8, 0.9, 1.0], [0.8, 0.9, 1.0])
            diff = gate(baseline, candidate)
        row = diff.case_breakdown[0]
        self.assertEqual(row["median_score_delta"], 0.0)
        self.assertGreater(row["score_mann_whitney_p"], 0.4)
        self.assertEqual(diff.regressions, [])

    def test_single_run_sides_have_no_distribution_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp, "before.jsonl")
            cand = Path(tmp, "after.jsonl")
            write_run(tmp, "before.jsonl", 0.01, 0.9)
            write_run(tmp, "after.jsonl", 0.01, 0.9)
            baseline, candidate = load_baseline(base), load_candidate(cand)
            diff = gate(baseline, candidate)
        self.assertNotIn("before_scores", diff.case_breakdown[0])


if __name__ == "__main__":
    unittest.main()
