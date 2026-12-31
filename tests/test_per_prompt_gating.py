import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from agent_run_diff.cli import main
from agent_run_diff.core import diff_summaries, summarise

LIMITS = dict(max_cost_increase_pct=20.0, max_latency_increase_pct=50.0,
              max_token_increase_pct=20.0)


def run(prompt_events, other_cost=0.0):
    events = list(prompt_events)
    if other_cost:
        events.append({"type": "tool_call", "name": "search",
                       "cost_usd": other_cost})
    return summarise(events)


class TestPerPromptGating(unittest.TestCase):
    def test_version_bump_cost_blowup_gates_while_total_green(self):
        before = run([{"type": "llm_call", "prompt_name": "support",
                       "prompt_version": "v2", "cost_usd": 0.01,
                       "latency_ms": 500, "input_tokens": 100,
                       "output_tokens": 50}], other_cost=0.09)
        after = run([{"type": "llm_call", "prompt_name": "support",
                      "prompt_version": "v3", "cost_usd": 0.06,
                      "latency_ms": 600, "input_tokens": 110,
                      "output_tokens": 50}], other_cost=0.04)
        diff = diff_summaries(before, after, **LIMITS)
        # Totals identical, so only the per-prompt gate can fail.
        self.assertEqual(len(diff.regressions), 1)
        self.assertIn("prompt support: cost increased 500.0%", diff.regressions[0])
        self.assertIn("(support@v2 -> support@v3)", diff.regressions[0])
        data = diff.to_dict()
        self.assertEqual(data["prompts_regressed"], ["support"])
        row = data["prompt_gate_breakdown"][0]
        self.assertEqual(row["status"], "present")
        self.assertEqual(row["keys_before"], ["support@v2"])
        self.assertEqual(row["keys_after"], ["support@v3"])

    def test_within_limits_and_added_removed_names_do_not_gate(self):
        before = run([
            {"type": "llm_call", "prompt_name": "support",
             "prompt_version": "v2", "cost_usd": 0.10},
            {"type": "llm_call", "prompt_name": "legacy",
             "prompt_version": "v1", "cost_usd": 0.05},
        ])
        after = run([
            {"type": "llm_call", "prompt_name": "support",
             "prompt_version": "v3", "cost_usd": 0.11},
            {"type": "llm_call", "prompt_name": "brand-new",
             "prompt_version": "v1", "cost_usd": 0.50},
        ])
        diff = diff_summaries(before, after, **LIMITS)
        self.assertFalse(any(r.startswith("prompt ")
                             for r in diff.regressions))
        rows = {r["name"]: r for r in diff.prompt_gate_breakdown}
        self.assertEqual(rows["legacy"]["status"], "removed")
        self.assertEqual(rows["brand-new"]["status"], "added")
        self.assertEqual(rows["support"]["regressions"], [])

    def test_version_only_tags_cannot_gate_across_bump(self):
        before = run([{"type": "llm_call", "prompt_version": "v2",
                       "cost_usd": 0.01}])
        after = run([{"type": "llm_call", "prompt_version": "v3",
                      "cost_usd": 0.10}])
        diff = diff_summaries(before, after, **LIMITS)
        self.assertFalse(any(r.startswith("prompt ")
                             for r in diff.regressions))
        rows = {r["name"]: r for r in diff.prompt_gate_breakdown}
        self.assertEqual(rows["v2"]["status"], "removed")
        self.assertEqual(rows["v3"]["status"], "added")

    def test_name_only_tag_gates_against_itself(self):
        before = run([{"type": "llm_call", "prompt_template": "faq",
                       "cost_usd": 0.01, "latency_ms": 100}])
        after = run([{"type": "llm_call", "prompt_template": "faq",
                      "cost_usd": 0.01, "latency_ms": 300}])
        diff = diff_summaries(before, after, **LIMITS)
        self.assertTrue(any("prompt faq: latency increased 200.0%" in r
                            for r in diff.regressions))

    def test_new_errors_gate_unless_allowed(self):
        before = run([{"type": "llm_call", "prompt_name": "support",
                       "prompt_version": "v2", "cost_usd": 0.01}])
        after = run([{"type": "llm_call", "prompt_name": "support",
                      "prompt_version": "v3", "cost_usd": 0.01,
                      "status": "error"}])
        diff = diff_summaries(before, after, **LIMITS)
        self.assertTrue(any("prompt support: errors increased: 0 -> 1" in r
                            for r in diff.regressions))
        allowed = diff_summaries(before, after, allow_new_errors=True,
                                 **LIMITS)
        self.assertFalse(any(r.startswith("prompt ")
                             for r in allowed.regressions))

    def test_multiple_versions_same_name_merge(self):
        # A/B split before, single version after: name total compared.
        before = run([
            {"type": "llm_call", "prompt_name": "support",
             "prompt_version": "v2", "cost_usd": 0.05},
            {"type": "llm_call", "prompt_name": "support",
             "prompt_version": "v3", "cost_usd": 0.05},
        ])
        after = run([{"type": "llm_call", "prompt_name": "support",
                      "prompt_version": "v3", "cost_usd": 0.11}])
        diff = diff_summaries(before, after, **LIMITS)
        self.assertFalse(any(r.startswith("prompt ")
                             for r in diff.regressions))
        row = diff.prompt_gate_breakdown[0]
        self.assertEqual(row["keys_before"], ["support@v2", "support@v3"])
        self.assertAlmostEqual(row["before"]["cost_usd"], 0.10)

    def test_opt_out_and_no_limits(self):
        before = run([{"type": "llm_call", "prompt_name": "support",
                       "prompt_version": "v2", "cost_usd": 0.01}])
        after = run([{"type": "llm_call", "prompt_name": "support",
                      "prompt_version": "v3", "cost_usd": 0.10}])
        off = diff_summaries(before, after, per_prompt=False, **LIMITS)
        self.assertEqual(off.prompt_gate_breakdown, [])
        self.assertFalse(any(r.startswith("prompt ")
                             for r in off.regressions))
        # No limits configured: rows still reported, nothing gated
        # (errors excepted, as with per-case).
        unlimited = diff_summaries(before, after)
        self.assertEqual(unlimited.regressions, [])
        self.assertEqual(len(unlimited.prompt_gate_breakdown), 1)

    def test_cli_exit_codes(self):
        before = [{"type": "llm_call", "prompt_name": "support",
                   "prompt_version": "v2", "cost_usd": 0.01},
                  {"type": "tool_call", "name": "search", "cost_usd": 0.09}]
        after = [{"type": "llm_call", "prompt_name": "support",
                  "prompt_version": "v3", "cost_usd": 0.06},
                 {"type": "tool_call", "name": "search", "cost_usd": 0.04}]
        with tempfile.TemporaryDirectory() as tmp:
            b = Path(tmp, "before.jsonl")
            a = Path(tmp, "after.jsonl")
            b.write_text("\n".join(json.dumps(e) for e in before))
            a.write_text("\n".join(json.dumps(e) for e in after))
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main([str(b), str(a)]), 2)
                self.assertEqual(main([str(b), str(a), "--no-per-prompt"]), 0)


if __name__ == "__main__":
    unittest.main()
