import unittest

from agent_run_diff.cli import render_markdown, render_text
from agent_run_diff.core import diff_summaries, summarise

BEFORE = [
    {"type": "llm_call", "model": "m1", "prompt_name": "support",
     "prompt_version": "v2", "input_tokens": 100, "output_tokens": 50,
     "cost_usd": 0.01, "latency_ms": 500},
    {"type": "llm_call", "model": "m1", "prompt_name": "triage",
     "template_version": 3, "cost_usd": 0.01, "latency_ms": 200},
    {"type": "tool_call", "name": "search", "cost_usd": 0.02},
]
AFTER = [
    {"type": "llm_call", "model": "m1", "prompt_name": "support",
     "prompt_version": "v3", "input_tokens": 300, "output_tokens": 50,
     "cost_usd": 0.06, "latency_ms": 900},
    {"type": "llm_call", "model": "m1", "prompt_template": "triage@3",
     "cost_usd": 0.01, "latency_ms": 200},
    {"type": "tool_call", "name": "search", "cost_usd": 0.01},
]


class TestPromptAttribution(unittest.TestCase):
    def test_name_and_version_combine(self):
        s = summarise(BEFORE)
        self.assertEqual(sorted(s.prompt_stats), ["support@v2", "triage@3"])
        self.assertAlmostEqual(s.prompt_stats["support@v2"].cost_usd, 0.01)
        self.assertEqual(s.prompt_stats["support@v2"].total_tokens, 150)

    def test_bare_version_name_and_blank(self):
        s = summarise([
            {"type": "llm_call", "prompt_version": "v9", "cost_usd": 1},
            {"type": "llm_call", "prompt_template": "faq", "cost_usd": 2},
            {"type": "llm_call", "prompt_version": "  ", "cost_usd": 4},
            {"type": "llm_call", "prompt_version": True, "cost_usd": 8},
        ])
        self.assertEqual(sorted(s.prompt_stats), ["faq", "v9"])

    def test_breakdown_shares_and_added_removed(self):
        data = diff_summaries(summarise(BEFORE), summarise(AFTER)).to_dict()
        self.assertEqual(data["prompts_added"], ["support@v3"])
        self.assertEqual(data["prompts_removed"], ["support@v2"])
        rows = {r["name"]: r for r in data["prompt_breakdown"]}
        # Before total 0.04, after total 0.08.
        self.assertAlmostEqual(rows["support@v2"]["cost_share_before_pct"], 25.0)
        self.assertAlmostEqual(rows["support@v2"]["cost_share_after_pct"], 0.0)
        self.assertAlmostEqual(rows["support@v3"]["cost_share_after_pct"], 75.0)
        self.assertIsNone(rows["support@v3"]["before"])
        # Tool/model rows carry shares too.
        tools = {r["name"]: r for r in data["tool_breakdown"]}
        self.assertAlmostEqual(tools["search"]["cost_share_before_pct"], 50.0)
        self.assertAlmostEqual(tools["search"]["cost_share_after_pct"], 12.5)

    def test_share_none_when_total_cost_zero(self):
        data = diff_summaries(
            summarise([{"type": "llm_call", "prompt_version": "v1"}]),
            summarise([{"type": "llm_call", "prompt_version": "v2"}]),
        ).to_dict()
        for row in data["prompt_breakdown"]:
            self.assertIsNone(row["cost_share_before_pct"])
            self.assertIsNone(row["cost_share_after_pct"])

    def test_otel_prompt_attributes(self):
        s = summarise([{
            "name": "chat m1", "traceId": "t", "spanId": "s",
            "attributes": [
                {"key": "gen_ai.operation.name",
                 "value": {"stringValue": "chat"}},
                {"key": "gen_ai.request.model",
                 "value": {"stringValue": "m1"}},
                {"key": "prompt.name", "value": {"stringValue": "support"}},
                {"key": "prompt.version", "value": {"stringValue": "v4"}},
                {"key": "gen_ai.usage.cost_usd",
                 "value": {"doubleValue": 0.05}},
            ],
        }])
        self.assertAlmostEqual(s.prompt_stats["support@v4"].cost_usd, 0.05)

    def test_text_and_markdown_show_prompt_changes(self):
        diff = diff_summaries(summarise(BEFORE), summarise(AFTER))
        text = render_text(diff)
        self.assertIn("per-prompt changes:", text)
        self.assertIn("prompts added: support@v3", text)
        self.assertIn("share 0.0%->75.0%", text)
        md = render_markdown(diff)
        self.assertIn("### Per-prompt changes", md)
        self.assertIn("**Prompts removed:** `support@v2`", md)
        self.assertIn("25.0% → 0.0%", md)

    def test_no_prompt_tags_no_section(self):
        diff = diff_summaries(
            summarise([{"type": "llm_call", "cost_usd": 0.01}]),
            summarise([{"type": "llm_call", "cost_usd": 0.02}]),
        )
        self.assertNotIn("per-prompt", render_text(diff))
        self.assertEqual(diff.to_dict()["prompt_breakdown"], [])


if __name__ == "__main__":
    unittest.main()
