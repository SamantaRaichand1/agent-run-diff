import json
import tempfile
import unittest
from pathlib import Path

from agent_run_diff.cli import render_text
from agent_run_diff.core import diff_summaries, load_trace, summarise

BEFORE = [
    {"type": "llm_call", "model": "m1", "input_tokens": 100,
     "output_tokens": 50, "cost_usd": 0.01, "latency_ms": 500},
    {"type": "tool_call", "name": "search", "latency_ms": 100, "cost_usd": 0.001},
    {"type": "tool_call", "name": "fetch", "latency_ms": 100},
]
AFTER = [
    {"type": "llm_call", "model": "m1", "input_tokens": 200,
     "output_tokens": 100, "cost_usd": 0.03, "latency_ms": 900},
    {"type": "llm_call", "model": "m2", "input_tokens": 10,
     "output_tokens": 5, "cost_usd": 0.002, "latency_ms": 200},
    {"type": "tool_call", "name": "search", "latency_ms": 300, "cost_usd": 0.004},
    {"type": "tool_call", "name": "search", "latency_ms": 100,
     "status": "error", "error": "boom"},
]


class TestBreakdown(unittest.TestCase):
    def test_tool_and_model_stats(self):
        s = summarise(AFTER)
        self.assertEqual(s.tool_stats["search"].calls, 2)
        self.assertEqual(s.tool_stats["search"].errors, 1)
        self.assertEqual(s.tool_stats["search"].avg_latency_ms, 200)
        self.assertEqual(s.model_stats["m1"].total_tokens, 300)
        self.assertAlmostEqual(s.model_stats["m2"].cost_usd, 0.002)

    def test_breakdown_rows_sorted_and_nullable(self):
        data = diff_summaries(summarise(BEFORE), summarise(AFTER)).to_dict()
        tools = {r["name"]: r for r in data["tool_breakdown"]}
        self.assertEqual(tools["search"]["delta"]["calls"], 1)
        self.assertEqual(tools["search"]["delta"]["errors"], 1)
        self.assertIsNone(tools["fetch"]["after"])
        self.assertEqual(tools["fetch"]["delta"]["calls"], -1)
        models = data["model_breakdown"]
        # Biggest absolute cost change first: m1 (+0.02) before m2 (+0.002).
        self.assertEqual([r["name"] for r in models], ["m1", "m2"])
        self.assertIsNone(models[1]["before"])

    def test_text_report_shows_breakdown(self):
        text = render_text(diff_summaries(summarise(BEFORE), summarise(AFTER)))
        self.assertIn("per-tool changes:", text)
        self.assertIn("per-model changes:", text)
        self.assertIn("search", text)


OTLP_DOC = {
    "resourceSpans": [{
        "scopeSpans": [{
            "spans": [
                {
                    "traceId": "abc", "spanId": "1", "name": "chat m1",
                    "startTimeUnixNano": "1000000000",
                    "endTimeUnixNano": "1900000000",
                    "attributes": [
                        {"key": "gen_ai.operation.name",
                         "value": {"stringValue": "chat"}},
                        {"key": "gen_ai.request.model",
                         "value": {"stringValue": "m1"}},
                        {"key": "gen_ai.usage.input_tokens",
                         "value": {"intValue": "200"}},
                        {"key": "gen_ai.usage.output_tokens",
                         "value": {"intValue": 100}},
                        {"key": "gen_ai.usage.cost_usd",
                         "value": {"doubleValue": 0.03}},
                    ],
                    "status": {"code": "STATUS_CODE_OK"},
                },
                {
                    "traceId": "abc", "spanId": "2", "name": "execute_tool search",
                    "startTimeUnixNano": "2000000000",
                    "endTimeUnixNano": "2300000000",
                    "attributes": {
                        "gen_ai.operation.name": "execute_tool",
                        "gen_ai.tool.name": "search",
                        "error.type": "TimeoutError",
                    },
                    "status": {"code": "STATUS_CODE_ERROR"},
                },
            ],
        }],
    }],
}


class TestOtelIngestion(unittest.TestCase):
    def _load(self, text):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.json"
            path.write_text(text)
            return load_trace(path)

    def test_otlp_document(self):
        s = self._load(json.dumps(OTLP_DOC))
        self.assertEqual(s.events, 2)
        self.assertEqual(s.total_tokens, 300)
        self.assertAlmostEqual(s.cost_usd, 0.03)
        self.assertEqual(s.latency_ms, 900 + 300)
        self.assertEqual(s.errors, 1)
        self.assertEqual(s.tool_sequence, ["search"])
        self.assertEqual(s.model_stats["m1"].calls, 1)
        # The LLM span name "chat m1" must not be counted as a tool.
        self.assertNotIn("chat m1", s.by_tool)

    def test_span_jsonl_and_json_array(self):
        span = OTLP_DOC["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
        s = self._load(json.dumps(span) + "\n" + json.dumps(span) + "\n")
        self.assertEqual(s.events, 2)
        self.assertEqual(s.model_stats["m1"].calls, 2)
        s = self._load(json.dumps(BEFORE))
        self.assertEqual(s.events, 3)
        self.assertEqual(s.tool_stats["fetch"].calls, 1)

    def test_plain_jsonl_still_reports_line_numbers(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.jsonl"
            path.write_text('{"type":"x"}\nnot json\n')
            with self.assertRaisesRegex(Exception, ":2:"):
                load_trace(path)


if __name__ == "__main__":
    unittest.main()
