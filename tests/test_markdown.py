import unittest

from agent_run_diff.cli import main, render_markdown
from agent_run_diff.core import diff_summaries, summarise

BEFORE = [
    {"type": "llm_call", "model": "m|1", "input_tokens": 100,
     "output_tokens": 50, "cost_usd": 0.01, "latency_ms": 500},
    {"type": "tool_call", "name": "search", "latency_ms": 100},
]
AFTER = [
    {"type": "llm_call", "model": "m|1", "input_tokens": 200,
     "output_tokens": 100, "cost_usd": 0.03, "latency_ms": 900},
    {"type": "tool_call", "name": "fetch|x", "latency_ms": 100,
     "status": "error", "error": "boom"},
]


class TestMarkdown(unittest.TestCase):
    def _diff(self):
        return diff_summaries(
            summarise(BEFORE), summarise(AFTER),
            max_cost_increase_pct=20, max_token_increase_pct=20,
            max_latency_increase_pct=50)

    def test_markdown_report(self):
        md = render_markdown(self._diff())
        self.assertIn("## Agent run diff: ❌ Regression", md)
        self.assertIn("| Metric | Before | After | Change |", md)
        self.assertIn("| Cost (USD) | 0.010000 | 0.030000 | +200.0% |", md)
        self.assertIn("### Per-tool changes", md)
        self.assertIn("### Per-model changes", md)
        self.assertIn("### Tool sequence diff", md)
        self.assertIn("### Regressions", md)
        self.assertIn("cost increased", md)

    def test_markdown_escapes_pipes(self):
        md = render_markdown(self._diff())
        self.assertIn(r"m\|1", md)
        self.assertIn(r"fetch\|x", md)

    def test_markdown_no_regression(self):
        diff = diff_summaries(summarise(BEFORE), summarise(BEFORE),
                              max_cost_increase_pct=20)
        md = render_markdown(diff)
        self.assertIn("✅ No regression", md)
        self.assertIn("No regressions over the configured limits.", md)

    def test_cli_markdown_exit_code(self):
        import contextlib, io, json, tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            before = Path(tmp) / "before.jsonl"
            after = Path(tmp) / "after.jsonl"
            before.write_text("\n".join(json.dumps(e) for e in BEFORE))
            after.write_text("\n".join(json.dumps(e) for e in AFTER))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = main([str(before), str(after), "--format", "markdown"])
        self.assertEqual(code, 2)
        self.assertIn("Agent run diff", out.getvalue())


if __name__ == "__main__":
    unittest.main()
