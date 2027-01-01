import json
import tempfile
import unittest
from pathlib import Path

from agent_run_diff.cli import render_markdown, render_text
from agent_run_diff.core import (diff_summaries, load_baseline,
                                 load_candidate, summarise)

LIMITS = dict(max_cost_increase_pct=20.0, max_latency_increase_pct=50.0,
              max_token_increase_pct=20.0)


def write_runs(directory, runs):
    directory.mkdir()
    for i, events in enumerate(runs):
        (directory / f"run{i}.jsonl").write_text(
            "\n".join(json.dumps(e) for e in events))


def tool_run(cost, latency=100, tokens=10, errors=0, model="m1"):
    events = [{"type": "tool_call", "name": "search", "model": model,
               "cost_usd": cost, "latency_ms": latency,
               "input_tokens": tokens, "output_tokens": 0}]
    events += [{"type": "tool_call", "name": "search", "model": model,
                "error": "boom"} for _ in range(errors)]
    return events


class TestGroupDistributions(unittest.TestCase):
    def _diff(self, tmp, base_runs, cand_runs, **kwargs):
        base = Path(tmp) / "base"
        cand = Path(tmp) / "cand"
        write_runs(base, base_runs)
        write_runs(cand, cand_runs)
        baseline = load_baseline(base)
        candidate = load_candidate(cand)
        return diff_summaries(baseline.representative,
                              candidate.representative,
                              baseline=baseline, candidate=candidate,
                              **LIMITS, **kwargs)

    def test_tool_and_model_distributions_in_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            diff = self._diff(
                tmp,
                [tool_run(c, latency=100 * (i + 1), errors=i)
                 for i, c in enumerate([0.01, 0.02, 0.03, 0.04, 0.10])],
                [tool_run(c) for c in [0.05, 0.06, 0.07, 0.08, 0.09]])
            data = diff.to_dict()
            for key in ("tool_breakdown", "tool_gate_breakdown",
                        "model_breakdown", "model_gate_breakdown"):
                row = data[key][0]
                self.assertEqual(row["before_cost"]["runs"], 5, key)
                self.assertAlmostEqual(row["before_cost"]["median"], 0.03)
                self.assertAlmostEqual(row["before_cost"]["p95"], 0.10)
                self.assertAlmostEqual(row["after_cost"]["median"], 0.07)
                self.assertAlmostEqual(row["median_cost_delta_usd"], 0.04)
                self.assertAlmostEqual(row["median_cost_delta_pct"],
                                       0.04 / 0.03 * 100)
                self.assertIsNotNone(row["cost_mann_whitney_p"])
                self.assertEqual(row["before_latency"]["median"], 300)
                self.assertEqual(row["before_tokens"]["median"], 10)
                self.assertEqual(row["before_errors"]["median"], 2)
                self.assertEqual(row["median_error_delta"], -2)

    def test_absent_group_counts_as_zero(self):
        # search is missing from 2 of 5 baseline runs: those runs are
        # zero-cost observations for the tool, not skipped.
        with tempfile.TemporaryDirectory() as tmp:
            other = [{"type": "tool_call", "name": "other",
                      "cost_usd": 0.01, "latency_ms": 10}]
            diff = self._diff(
                tmp,
                [tool_run(0.05), tool_run(0.05), tool_run(0.05),
                 other, other],
                [tool_run(0.05)] * 5)
            row = {r["name"]: r
                   for r in diff.to_dict()["tool_breakdown"]}["search"]
            self.assertEqual(row["before_cost"]["runs"], 5)
            self.assertEqual(row["before_cost"]["min"], 0.0)
            self.assertAlmostEqual(row["before_cost"]["median"], 0.05)
            self.assertAlmostEqual(row["before_cost"]["mean"], 0.03)

    def test_single_run_sides_have_no_distributions(self):
        before = summarise(tool_run(0.01))
        after = summarise(tool_run(0.02))
        data = diff_summaries(before, after, **LIMITS).to_dict()
        self.assertNotIn("before_cost", data["tool_breakdown"][0])
        self.assertNotIn("before_cost", data["tool_gate_breakdown"][0])

    def test_one_sided_directory_other_side_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base"
            write_runs(base, [tool_run(c) for c in
                              [0.01, 0.02, 0.03, 0.04, 0.05]])
            baseline = load_baseline(base)
            after_file = Path(tmp) / "after.jsonl"
            after_file.write_text(json.dumps(tool_run(0.03)[0]))
            candidate = load_candidate(after_file)
            diff = diff_summaries(baseline.representative,
                                  candidate.representative,
                                  baseline=baseline, candidate=candidate,
                                  **LIMITS)
            row = diff.to_dict()["tool_breakdown"][0]
            self.assertEqual(row["before_cost"]["runs"], 5)
            self.assertIsNone(row["after_cost"])
            self.assertIsNone(row["cost_mann_whitney_p"])
            self.assertNotIn("median_cost_delta_usd", row)

    def test_distributions_survive_gate_opt_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            diff = self._diff(tmp, [tool_run(0.01)] * 5,
                              [tool_run(0.02)] * 5,
                              per_tool=False, per_model=False)
            data = diff.to_dict()
            self.assertEqual(data["tool_gate_breakdown"], [])
            self.assertEqual(data["tool_breakdown"][0]
                             ["before_cost"]["runs"], 5)
            self.assertEqual(data["model_breakdown"][0]
                             ["after_cost"]["runs"], 5)

    def test_text_and_markdown_show_median_p95(self):
        with tempfile.TemporaryDirectory() as tmp:
            diff = self._diff(
                tmp,
                [tool_run(c) for c in [0.01, 0.02, 0.03, 0.04, 0.10]],
                [tool_run(c) for c in [0.05, 0.06, 0.07, 0.08, 0.09]])
            self.assertIn("0.030000 (p95 0.100000)", render_text(diff))
            self.assertIn("0.070000 (p95 0.090000)",
                          render_markdown(diff))

    def test_median_shift_shows_even_if_representative_same(self):
        # Representative (median-total-cost) runs both have search at
        # 0.01, but its median cost across candidate runs doubled.
        def run(search, other):
            return tool_run(search) + [
                {"type": "tool_call", "name": "other",
                 "cost_usd": other, "latency_ms": 100}]
        with tempfile.TemporaryDirectory() as tmp:
            diff = self._diff(
                tmp,
                [run(0.01, 0.05), run(0.01, 0.01), run(0.01, 0.01),
                 run(0.01, 0.09), run(0.09, 0.09)],
                [run(0.01, 0.05), run(0.02, 0.01), run(0.02, 0.01),
                 run(0.02, 0.09), run(0.09, 0.09)])
            row = {r["name"]: r for r in
                   diff.to_dict()["tool_breakdown"]}["search"]
            self.assertEqual(row["delta"]["cost_usd"], 0.0)
            self.assertAlmostEqual(row["median_cost_delta_usd"], 0.01)
            self.assertIn("per-tool changes:", render_text(diff))
            self.assertIn("Per-tool changes", render_markdown(diff))

if __name__ == "__main__":
    unittest.main()
