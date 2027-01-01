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


def prompt_run(cost, version="v2", latency=100, tokens=10, errors=0):
    events = [{"type": "llm_call", "prompt_name": "support",
               "prompt_version": version, "cost_usd": cost,
               "latency_ms": latency, "input_tokens": tokens,
               "output_tokens": 0}]
    events += [{"type": "llm_call", "prompt_name": "support",
                "prompt_version": version, "error": "boom"}
               for _ in range(errors)]
    return events


class TestPromptDistributions(unittest.TestCase):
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

    def test_distributions_on_breakdown_and_gate_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            diff = self._diff(
                tmp,
                [prompt_run(c, latency=100 * (i + 1), errors=i)
                 for i, c in enumerate([0.01, 0.02, 0.03, 0.04, 0.10])],
                [prompt_run(c, version="v3")
                 for c in [0.05, 0.06, 0.07, 0.08, 0.09]])
            data = diff.to_dict()
            gate = data["prompt_gate_breakdown"][0]
            self.assertEqual(gate["name"], "support")
            self.assertEqual(gate["keys_before"], ["support@v2"])
            self.assertEqual(gate["keys_after"], ["support@v3"])
            self.assertEqual(gate["before_cost"]["runs"], 5)
            self.assertAlmostEqual(gate["before_cost"]["median"], 0.03)
            self.assertAlmostEqual(gate["before_cost"]["p95"], 0.10)
            self.assertAlmostEqual(gate["after_cost"]["median"], 0.07)
            self.assertAlmostEqual(gate["median_cost_delta_usd"], 0.04)
            self.assertIsNotNone(gate["cost_mann_whitney_p"])
            self.assertEqual(gate["before_latency"]["median"], 300)
            self.assertEqual(gate["before_tokens"]["median"], 10)
            self.assertEqual(gate["before_errors"]["median"], 2)
            rows = {r["name"]: r for r in data["prompt_breakdown"]}
            self.assertAlmostEqual(
                rows["support@v2"]["before_cost"]["median"], 0.03)
            # Absent from every candidate run counts as zero, as
            # with tools/models.
            self.assertEqual(rows["support@v2"]["after_cost"]["median"], 0.0)
            self.assertAlmostEqual(
                rows["support@v3"]["after_cost"]["median"], 0.07)

    def test_candidate_median_within_baseline_p95_never_regresses(self):
        # Representative runs read 0.01 -> 0.05 (+400%), but 0.05 is
        # inside the baseline's observed variation (p95 0.10).
        with tempfile.TemporaryDirectory() as tmp:
            diff = self._diff(
                tmp,
                [prompt_run(c) for c in [0.01, 0.01, 0.01, 0.01, 0.10]],
                [prompt_run(0.05, version="v3")] * 5)
            self.assertFalse(any(r.startswith("prompt ")
                                 for r in diff.regressions))
            self.assertEqual(diff.to_dict()["prompts_regressed"], [])

    def test_median_blowup_gates_with_transition(self):
        with tempfile.TemporaryDirectory() as tmp:
            diff = self._diff(
                tmp,
                [prompt_run(0.01)] * 5,
                [prompt_run(c, version="v3")
                 for c in [0.04, 0.05, 0.06, 0.07, 0.08]])
            prompt = [r for r in diff.regressions
                      if r.startswith("prompt support:")]
            self.assertEqual(len(prompt), 1)
            self.assertIn("cost increased 500.0%", prompt[0])
            self.assertIn("(baseline median, p95 0.01)", prompt[0])
            self.assertIn("(support@v2 -> support@v3)", prompt[0])

    def test_significance_downgrades_insignificant_prompt_regression(self):
        # Baseline directory vs one candidate run above its p95:
        # empirical p = 1/6 > alpha, so a warning, not a failure.
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base"
            write_runs(base, [prompt_run(c) for c in
                              [0.01, 0.02, 0.03, 0.04, 0.10]])
            baseline = load_baseline(base)
            after_file = Path(tmp) / "after.jsonl"
            after_file.write_text(json.dumps(
                prompt_run(0.11, version="v3")[0]))
            candidate = load_candidate(after_file)
            diff = diff_summaries(baseline.representative,
                                  candidate.representative,
                                  baseline=baseline, candidate=candidate,
                                  significance_alpha=0.05, **LIMITS)
            self.assertFalse(any(r.startswith("prompt ")
                                 for r in diff.regressions))
            self.assertTrue(any(w.startswith("prompt support:")
                                and "not significant" in w
                                for w in diff.warnings))

    def test_errors_gate_against_baseline_p95(self):
        with tempfile.TemporaryDirectory() as tmp:
            diff = self._diff(
                tmp,
                [prompt_run(0.01, errors=e) for e in [0, 0, 1, 1, 2]],
                [prompt_run(0.01, version="v3", errors=2)] * 5)
            self.assertFalse(any("errors increased" in r
                                 for r in diff.regressions))
        with tempfile.TemporaryDirectory() as tmp:
            diff = self._diff(
                tmp,
                [prompt_run(0.01, errors=e) for e in [0, 0, 1, 1, 2]],
                [prompt_run(0.01, version="v3", errors=3)] * 5)
            self.assertTrue(any(
                "prompt support: errors increased: 2 -> 3 "
                "(baseline p95)" in r for r in diff.regressions))

    def test_single_run_and_opt_out(self):
        before = summarise(prompt_run(0.01))
        after = summarise(prompt_run(0.02, version="v3"))
        data = diff_summaries(before, after, **LIMITS).to_dict()
        self.assertNotIn("before_cost", data["prompt_breakdown"][0])
        self.assertNotIn("before_cost", data["prompt_gate_breakdown"][0])
        self.assertEqual(data["prompt_gate_breakdown"][0]["warnings"], [])
        with tempfile.TemporaryDirectory() as tmp:
            diff = self._diff(tmp, [prompt_run(0.01)] * 5,
                              [prompt_run(0.02, version="v3")] * 5,
                              per_prompt=False)
            data = diff.to_dict()
            self.assertEqual(data["prompt_gate_breakdown"], [])
            self.assertEqual(
                {r["name"]: r for r in data["prompt_breakdown"]}
                ["support@v2"]["before_cost"]["runs"], 5)

    def test_text_and_markdown_show_median_p95(self):
        with tempfile.TemporaryDirectory() as tmp:
            diff = self._diff(
                tmp,
                [prompt_run(c) for c in [0.01, 0.02, 0.03, 0.04, 0.10]],
                [prompt_run(c, version="v3")
                 for c in [0.05, 0.06, 0.07, 0.08, 0.09]])
            self.assertIn("per-prompt changes:", render_text(diff))
            self.assertIn("0.030000 (p95 0.100000)", render_text(diff))
            self.assertIn("0.070000 (p95 0.090000)",
                          render_markdown(diff))


if __name__ == "__main__":
    unittest.main()
