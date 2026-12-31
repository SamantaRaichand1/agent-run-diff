import json
import tempfile
import unittest
from pathlib import Path

from agent_run_diff.cli import main, render_markdown, render_text
from agent_run_diff.core import diff_summaries, load_baseline, summarise


def run(cost, latency=100, tokens=100, errors=0):
    events = [{"type": "llm_call", "model": "m", "input_tokens": tokens,
               "output_tokens": 0, "cost_usd": cost, "latency_ms": latency}]
    events += [{"type": "tool_call", "name": "t", "status": "error"}
               for _ in range(errors)]
    return summarise(events)


def baseline(costs):
    with tempfile.TemporaryDirectory() as d:
        for i, cost in enumerate(costs):
            Path(d, f"run{i:02d}.jsonl").write_text(json.dumps(
                {"type": "llm_call", "model": "m", "input_tokens": 100,
                 "cost_usd": cost, "latency_ms": 100}) + "\n")
        return load_baseline(d)


class SignificanceTests(unittest.TestCase):
    def test_empirical_p_and_z(self):
        base = baseline([0.10] * 9 + [0.20])
        sig = base.significance("cost_usd", 0.30)
        # No baseline run >= 0.30: p = 1/(10+1), the floor for n=10.
        self.assertAlmostEqual(sig["empirical_p"], 1 / 11)
        self.assertEqual(sig["percentile_rank"], 100.0)
        self.assertGreater(sig["z_score"], 0)
        self.assertAlmostEqual(base.stats["cost_usd"]["mean"], 0.11)
        self.assertGreater(base.stats["cost_usd"]["stdev"], 0)

    def test_zero_spread_z_is_none(self):
        base = baseline([0.10, 0.10, 0.10])
        sig = base.significance("cost_usd", 0.10)
        self.assertIsNone(sig["z_score"])
        self.assertAlmostEqual(sig["empirical_p"], 1.0)  # all >= candidate

    def test_significance_reported_without_alpha(self):
        base = baseline([0.10, 0.11, 0.12, 0.13, 0.14])
        diff = diff_summaries(base.representative, run(0.13),
                              max_cost_increase_pct=20, baseline=base)
        self.assertEqual(diff.regressions, [])
        self.assertIn("cost_usd", diff.significance)
        self.assertIn("candidate vs baseline", render_text(diff))
        self.assertIn("Candidate vs baseline", render_markdown(diff))
        self.assertIn("significance", diff.to_dict())

    def test_non_significant_regression_downgraded_to_warning(self):
        # Median 0.12, p95 0.50 (one outlier). Candidate 0.60 is +400%
        # vs median and above p95, but with only 5 baseline runs the
        # smallest possible p is 1/6=0.167 > alpha 0.05.
        base = baseline([0.10, 0.11, 0.12, 0.13, 0.50])
        diff = diff_summaries(base.representative, run(0.60),
                              max_cost_increase_pct=20, baseline=base,
                              significance_alpha=0.05)
        self.assertEqual(diff.regressions, [])
        # Total and per-model warnings, both downgraded.
        self.assertEqual(len(diff.warnings), 2)
        self.assertIn("not significant", diff.warnings[0])
        self.assertIn("WARNINGS:", render_text(diff))
        self.assertIn("### Warnings", render_markdown(diff))
        # Without alpha the same candidate regresses (unchanged default).
        plain = diff_summaries(base.representative, run(0.60),
                               max_cost_increase_pct=20, baseline=base)
        # Total + per-model gate both fire without alpha.
        self.assertEqual(len(plain.regressions), 2)

    def test_significant_regression_still_fails(self):
        # 19 tight baseline runs: candidate above all -> p=1/20=0.05.
        base = baseline([0.10 + i * 0.001 for i in range(19)])
        diff = diff_summaries(base.representative, run(0.50),
                              max_cost_increase_pct=20, baseline=base,
                              significance_alpha=0.05)
        self.assertEqual(len(diff.regressions), 2)
        self.assertIn("empirical p=0.050", diff.regressions[0])
        self.assertIn("empirical p=0.050", diff.regressions[1])
        self.assertEqual(diff.warnings, [])

    def test_errors_never_downgraded(self):
        base = baseline([0.10, 0.11, 0.12])
        diff = diff_summaries(base.representative, run(0.12, errors=1),
                              baseline=base, significance_alpha=0.05)
        self.assertTrue(any("errors" in r for r in diff.regressions))

    def test_single_run_baseline_warns_and_gates_as_before(self):
        base = baseline([0.10])
        diff = diff_summaries(base.representative, run(0.20),
                              max_cost_increase_pct=20, baseline=base,
                              significance_alpha=0.05)
        self.assertEqual(len(diff.regressions), 2)
        self.assertTrue(any("single run" in w for w in diff.warnings))
        self.assertEqual(diff.significance, {})

    def test_invalid_alpha_rejected(self):
        base = baseline([0.10, 0.11])
        with self.assertRaises(ValueError):
            diff_summaries(base.representative, run(0.11), baseline=base,
                           significance_alpha=1.5)
        with tempfile.TemporaryDirectory() as d:
            Path(d, "a.jsonl").write_text('{"cost_usd": 0.1}\n')
            Path(d, "b.jsonl").write_text('{"cost_usd": 0.2}\n')
            with self.assertRaises(SystemExit):  # argparse error, exit 2
                main([str(Path(d, "a.jsonl")), str(Path(d, "b.jsonl")),
                      "--significance-alpha", "2"])

    def test_cli_alpha_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            base_dir = Path(d, "baseline"); base_dir.mkdir()
            for i, cost in enumerate([0.10, 0.11, 0.12, 0.13, 0.50]):
                Path(base_dir, f"run{i}.jsonl").write_text(json.dumps(
                    {"type": "llm_call", "input_tokens": 100,
                     "cost_usd": cost, "latency_ms": 100}) + "\n")
            after = Path(d, "after.jsonl")
            after.write_text(json.dumps(
                {"type": "llm_call", "input_tokens": 100,
                 "cost_usd": 0.60, "latency_ms": 100}) + "\n")
            self.assertEqual(main([str(base_dir), str(after)]), 2)
            self.assertEqual(main([str(base_dir), str(after),
                                   "--significance-alpha", "0.05"]), 0)


if __name__ == "__main__":
    unittest.main()
