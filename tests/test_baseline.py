import json
import tempfile
import unittest
from pathlib import Path

from agent_run_diff.cli import main, render_markdown, render_text
from agent_run_diff.core import TraceError, diff_summaries, load_baseline, summarise


def run(cost, latency=100, tokens=100, errors=0):
    events = [{"type": "llm_call", "model": "m", "input_tokens": tokens,
               "output_tokens": 0, "cost_usd": cost, "latency_ms": latency}]
    events += [{"type": "tool_call", "name": "t", "status": "error"}
               for _ in range(errors)]
    return summarise(events)


def write_run(directory, name, cost, **kw):
    s = run(cost, **kw)
    event = {"type": "llm_call", "model": "m", "input_tokens": s.input_tokens,
             "cost_usd": cost, "latency_ms": kw.get("latency", 100)}
    lines = [json.dumps(event)] + [
        json.dumps({"type": "tool_call", "name": "t", "status": "error"})
        for _ in range(kw.get("errors", 0))]
    Path(directory, name).write_text("\n".join(lines) + "\n")


class BaselineTests(unittest.TestCase):
    def test_directory_median_p95_and_representative(self):
        with tempfile.TemporaryDirectory() as d:
            for i, cost in enumerate([0.10, 0.20, 0.30, 0.40, 1.00]):
                write_run(d, f"run{i}.jsonl", cost)
            Path(d, "notes.txt").write_text("ignored")
            base = load_baseline(d)
        self.assertEqual(base.runs, 5)
        self.assertAlmostEqual(base.stats["cost_usd"]["median"], 0.30)
        self.assertAlmostEqual(base.stats["cost_usd"]["p95"], 1.00)
        self.assertAlmostEqual(base.representative.cost_usd, 0.30)

    def test_empty_directory_is_error(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(TraceError):
                load_baseline(d)

    def test_within_p95_does_not_regress_despite_median_jump(self):
        with tempfile.TemporaryDirectory() as d:
            for i, cost in enumerate([0.10, 0.20, 0.30, 0.40, 1.00]):
                write_run(d, f"run{i}.jsonl", cost)
            base = load_baseline(d)
        # 0.90 is +200% vs median 0.30 but within observed p95 (1.00).
        diff = diff_summaries(base.representative, run(0.90),
                              max_cost_increase_pct=20, baseline=base)
        self.assertEqual(diff.regressions, [])
        # Above p95 and over the limit: regresses, citing the median.
        diff = diff_summaries(base.representative, run(1.50),
                              max_cost_increase_pct=20, baseline=base)
        # Total and the single model both regress (per-model gate).
        self.assertEqual(len(diff.regressions), 2)
        self.assertIn("baseline median", diff.regressions[0])
        self.assertTrue(diff.regressions[1].startswith("model m:"))

    def test_errors_gate_against_p95(self):
        with tempfile.TemporaryDirectory() as d:
            for i, errs in enumerate([0, 0, 1, 1, 2]):
                write_run(d, f"run{i}.jsonl", 0.10, errors=errs)
            base = load_baseline(d)
        ok = diff_summaries(base.representative, run(0.10, errors=2), baseline=base)
        self.assertEqual(ok.regressions, [])
        bad = diff_summaries(base.representative, run(0.10, errors=3), baseline=base)
        self.assertTrue(any("errors" in r for r in bad.regressions))

    def test_single_file_baseline_unchanged(self):
        with tempfile.TemporaryDirectory() as d:
            write_run(d, "before.jsonl", 0.10)
            after = Path(d, "after.jsonl")
            write_run(d, "after.jsonl", 0.20)
            base = load_baseline(Path(d, "before.jsonl"))
            self.assertEqual(base.runs, 1)
            self.assertEqual(main([str(Path(d, "before.jsonl")), str(after)]), 2)

    def test_cli_directory_and_reports(self):
        with tempfile.TemporaryDirectory() as d:
            base_dir = Path(d, "baseline"); base_dir.mkdir()
            for i, cost in enumerate([0.10, 0.20, 0.30]):
                write_run(base_dir, f"run{i}.jsonl", cost)
            write_run(d, "after.jsonl", 0.25)
            self.assertEqual(main([str(base_dir), str(Path(d, "after.jsonl"))]), 0)
            base = load_baseline(base_dir)
            diff = diff_summaries(base.representative, run(0.25), baseline=base)
            self.assertIn("baseline: 3 runs", render_text(diff))
            self.assertIn("Baseline: 3 runs", render_markdown(diff))
            self.assertEqual(diff.to_dict()["baseline"]["runs"], 3)


if __name__ == "__main__":
    unittest.main()
