import json
import tempfile
import unittest
from pathlib import Path

from agent_run_diff.cli import main, render_html
from agent_run_diff.core import TraceError, diff_summaries, load_trace, summarise

BEFORE = [
    {"type": "llm_call", "model": "m1", "input_tokens": 100,
     "output_tokens": 50, "cost_usd": 0.01, "latency_ms": 500},
    {"type": "tool_call", "name": "search", "latency_ms": 100},
    {"type": "tool_call", "name": "fetch", "latency_ms": 100},
]
AFTER = [
    {"type": "llm_call", "model": "m1", "prompt_tokens": 200,
     "completion_tokens": 100, "cost_usd": 0.03, "duration_ms": 900},
    {"type": "tool_call", "tool": "search", "latency_ms": 100},
    {"type": "tool_call", "tool": "summarise", "latency_ms": 100,
     "status": "error", "error": "boom"},
]


class TestCore(unittest.TestCase):
    def test_summarise_aliases_and_errors(self):
        s = summarise(AFTER)
        self.assertEqual(s.total_tokens, 300)
        self.assertEqual(s.errors, 1)
        self.assertEqual(s.tool_sequence, ["search", "summarise"])
        self.assertEqual(s.by_model["m1"], 1)

    def test_diff_flags_regressions(self):
        diff = diff_summaries(
            summarise(BEFORE), summarise(AFTER),
            max_cost_increase_pct=20, max_token_increase_pct=20,
            max_latency_increase_pct=50,
        )
        joined = " ".join(diff.regressions)
        self.assertIn("cost increased", joined)
        self.assertIn("tokens increased", joined)
        self.assertIn("errors increased", joined)
        data = diff.to_dict()
        self.assertEqual(data["tools_added"], ["summarise"])
        self.assertEqual(data["tools_removed"], ["fetch"])

    def test_no_regression_within_limits(self):
        diff = diff_summaries(
            summarise(BEFORE), summarise(BEFORE), max_cost_increase_pct=0
        )
        self.assertEqual(diff.regressions, [])

    def test_zero_baseline_cost_is_regression(self):
        before = summarise([{"type": "llm_call"}])
        after = summarise([{"type": "llm_call", "cost_usd": 1}])
        diff = diff_summaries(before, after, max_cost_increase_pct=20)
        self.assertTrue(diff.regressions)

    def test_load_trace_reports_line_number(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.jsonl"
            path.write_text('{"type":"x"}\nnot json\n')
            with self.assertRaisesRegex(TraceError, ":2:"):
                load_trace(path)

    def test_cli_exit_codes_and_html_escaping(self):
        with tempfile.TemporaryDirectory() as tmp:
            before, after = Path(tmp) / "b.jsonl", Path(tmp) / "a.jsonl"
            before.write_text("\n".join(json.dumps(e) for e in BEFORE))
            after.write_text("\n".join(json.dumps(e) for e in AFTER))
            self.assertEqual(main([str(before), str(after)]), 2)
            self.assertEqual(main([str(before), str(before)]), 0)
            self.assertEqual(main([str(before), str(Path(tmp) / "missing")]), 1)
        evil = summarise([{"type": "tool_call", "name": "<script>x</script>"}])
        self.assertNotIn("<script>x", render_html(diff_summaries(evil, evil)))


if __name__ == "__main__":
    unittest.main()
