import unittest

from agent_run_diff.cli import main, render_html
from agent_run_diff.core import diff_summaries, summarise

BEFORE = [
    {"type": "llm_call", "model": "m<1>", "input_tokens": 100,
     "output_tokens": 50, "cost_usd": 0.01, "latency_ms": 500,
     "case_id": "greet<script>"},
    {"type": "tool_call", "name": "search", "latency_ms": 100},
]
AFTER = [
    {"type": "llm_call", "model": "m<1>", "input_tokens": 200,
     "output_tokens": 100, "cost_usd": 0.03, "latency_ms": 900,
     "case_id": "greet<script>"},
    {"type": "tool_call", "name": "fetch&x", "latency_ms": 100,
     "status": "error", "error": "boom"},
]


class TestHtml(unittest.TestCase):
    def _diff(self):
        return diff_summaries(
            summarise(BEFORE), summarise(AFTER),
            max_cost_increase_pct=20, max_token_increase_pct=20,
            max_latency_increase_pct=50)

    def test_tables_not_preformatted_text(self):
        page = render_html(self._diff())
        self.assertIn("<h1>Agent run diff: Regression</h1>", page)
        self.assertIn("<caption>Summary</caption>", page)
        self.assertIn("<td>Cost (USD)</td><td>0.010000</td>"
                      "<td>0.030000</td><td>+200.0%</td>", page)
        self.assertIn("<h2>Per-tool changes</h2>", page)
        self.assertIn("<h2>Per-model changes</h2>", page)
        self.assertIn("<h2>Tool sequence diff</h2>", page)
        self.assertIn("<h2>Regressions</h2>", page)
        self.assertIn("cost increased", page)
        # Sequence diff is the only preformatted block left.
        self.assertEqual(page.count("<pre>"), 1)

    def test_escapes_trace_text_everywhere(self):
        page = render_html(self._diff())
        self.assertNotIn("<script>", page)
        self.assertIn("greet&lt;script&gt;", page)
        self.assertIn("m&lt;1&gt;", page)
        self.assertIn("fetch&amp;x", page)

    def test_no_regression_and_no_external_assets(self):
        diff = diff_summaries(summarise(BEFORE), summarise(BEFORE),
                              max_cost_increase_pct=20)
        page = render_html(diff)
        self.assertIn("Agent run diff: No regression", page)
        self.assertIn("No regressions over the configured limits.", page)
        self.assertNotIn("http://", page)
        self.assertNotIn("https://", page)
        self.assertNotIn("<script", page)

    def test_cli_html_exit_code(self):
        import contextlib, io, json, tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            before = Path(tmp) / "before.jsonl"
            after = Path(tmp) / "after.jsonl"
            before.write_text("\n".join(json.dumps(e) for e in BEFORE))
            after.write_text("\n".join(json.dumps(e) for e in AFTER))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = main([str(before), str(after), "--format", "html"])
        self.assertEqual(code, 2)
        self.assertIn("<table>", out.getvalue())


if __name__ == "__main__":
    unittest.main()
