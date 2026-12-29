import json
import tempfile
import unittest
from pathlib import Path

from agent_run_diff.cli import main, render_markdown, render_text
from agent_run_diff.core import diff_summaries, summarise


def run(case_costs, **kw):
    events = []
    for case, cost in case_costs.items():
        events.append({"type": "llm_call", "case_id": case,
                       "model": "m", "cost_usd": cost,
                       "input_tokens": 100, "output_tokens": 10,
                       "latency_ms": 100})
    return summarise(events)


class PerCaseTest(unittest.TestCase):
    def test_case_regression_hidden_by_total(self):
        # Total cost unchanged, but case "b" tripled.
        diff = diff_summaries(run({"a": 0.09, "b": 0.01}),
                              run({"a": 0.07, "b": 0.03}),
                              max_cost_increase_pct=20.0)
        self.assertEqual(diff.to_dict()["cases_regressed"], ["b"])
        self.assertTrue(any(r.startswith("case b: cost increased")
                            for r in diff.regressions))

    def test_pass_to_fail_and_score_drop(self):
        before = summarise([
            {"case_id": "x", "type": "case_result", "passed": True,
             "score": 0.9},
            {"case_id": "y", "type": "case_result", "status": "passed",
             "score": 1.0},
        ])
        after = summarise([
            {"case_id": "x", "type": "case_result", "passed": False,
             "score": 0.9},
            {"case_id": "y", "type": "case_result", "status": "passed",
             "score": 0.8},
        ])
        diff = diff_summaries(before, after)
        self.assertEqual(sorted(diff.to_dict()["cases_regressed"]),
                         ["x", "y"])
        # Tolerance absorbs y's 0.2 drop.
        diff = diff_summaries(before, after, score_drop_tolerance=0.25)
        self.assertEqual(diff.to_dict()["cases_regressed"], ["x"])

    def test_missing_and_added_cases(self):
        diff = diff_summaries(run({"a": 0.01, "gone": 0.01}),
                              run({"a": 0.01, "new": 0.01}),
                              max_cost_increase_pct=20.0)
        data = diff.to_dict()
        self.assertEqual(data["cases_removed"], ["gone"])
        self.assertEqual(data["cases_added"], ["new"])
        self.assertEqual(data["cases_regressed"], ["gone"])

    def test_new_errors_per_case_and_opt_out(self):
        before = run({"a": 0.01})
        after = summarise([
            {"type": "tool_call", "name": "search", "case_id": "a",
             "status": "error", "error": "timeout", "cost_usd": 0.01,
             "latency_ms": 100, "input_tokens": 100,
             "output_tokens": 10},
        ])
        diff = diff_summaries(before, after, max_cost_increase_pct=20.0)
        self.assertIn("a", diff.to_dict()["cases_regressed"])
        diff = diff_summaries(before, after, max_cost_increase_pct=20.0,
                              per_case=False)
        self.assertEqual(diff.case_breakdown, [])
        self.assertFalse(any(r.startswith("case ")
                             for r in diff.regressions))

    def test_aliases_and_failure_wins(self):
        summary = summarise([
            {"example_id": 7, "type": "llm_call", "cost_usd": 0.01},
            {"test_case": "7", "type": "case_result", "passed": True},
            {"case": "7", "type": "case_result", "success": False},
            {"type": "llm_call", "cost_usd": 0.01},  # untagged: no case
        ])
        self.assertEqual(list(summary.case_stats), ["7"])
        case = summary.case_stats["7"]
        self.assertEqual(case.calls, 3)
        self.assertIs(case.passed, False)

    def test_otel_case_attributes(self):
        summary = summarise([{
            "name": "chat m", "traceId": "t", "spanId": "s",
            "attributes": {
                "gen_ai.operation.name": "chat",
                "gen_ai.request.model": "m",
                "eval.case_id": "case-1",
                "eval.passed": True,
                "eval.score": 0.75,
            },
        }])
        case = summary.case_stats["case-1"]
        self.assertIs(case.passed, True)
        self.assertEqual(case.score, 0.75)

    def test_rendering_and_cli_exit_code(self):
        before = [{"case_id": "a", "type": "llm_call", "cost_usd": 0.01,
                   "latency_ms": 100, "passed": True}]
        after = [{"case_id": "a", "type": "llm_call", "cost_usd": 0.01,
                  "latency_ms": 100, "passed": False}]
        diff = diff_summaries(summarise(before), summarise(after))
        self.assertIn("per-case changes (1 cases, 1 regressed)",
                      render_text(diff))
        self.assertIn("Per-case changes", render_markdown(diff))
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for name, rows in (("before", before), ("after", after)):
                path = Path(tmp) / f"{name}.jsonl"
                path.write_text("\n".join(json.dumps(r) for r in rows))
                paths.append(str(path))
            self.assertEqual(main(paths), 2)
            self.assertEqual(main([*paths, "--no-per-case"]), 0)


if __name__ == "__main__":
    unittest.main()
