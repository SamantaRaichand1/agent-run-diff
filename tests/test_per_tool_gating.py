import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from agent_run_diff.cli import main
from agent_run_diff.core import diff_summaries, load_baseline, summarise

LIMITS = dict(max_cost_increase_pct=20.0, max_latency_increase_pct=50.0,
              max_token_increase_pct=20.0)


def tool(name, cost, latency=100, errors=0):
    events = [{"type": "tool_call", "name": name, "cost_usd": cost,
               "latency_ms": latency}]
    events += [{"type": "tool_call", "name": name, "error": "boom"}
               for _ in range(errors)]
    return events


class TestPerToolGating(unittest.TestCase):
    def test_tool_blowup_gates_while_total_green(self):
        before = summarise(tool("search", 0.01) + tool("summarise", 0.09))
        after = summarise(tool("search", 0.06) + tool("summarise", 0.04))
        diff = diff_summaries(before, after, **LIMITS)
        # Totals identical, so only the per-tool gate can fail.
        self.assertEqual(len(diff.regressions), 1)
        self.assertIn("tool search: cost increased 500.0%",
                      diff.regressions[0])
        data = diff.to_dict()
        self.assertEqual(data["tools_regressed"], ["search"])
        row = data["tool_gate_breakdown"][0]
        self.assertEqual(row["name"], "search")
        self.assertEqual(row["status"], "present")

    def test_added_removed_tools_do_not_gate(self):
        before = summarise(tool("search", 0.10) + tool("legacy", 0.05))
        after = summarise(tool("search", 0.11) + tool("brand-new", 0.50))
        diff = diff_summaries(before, after, **LIMITS)
        self.assertFalse(any(r.startswith("tool ")
                             for r in diff.regressions))
        statuses = {r["name"]: r["status"]
                    for r in diff.to_dict()["tool_gate_breakdown"]}
        self.assertEqual(statuses["legacy"], "removed")
        self.assertEqual(statuses["brand-new"], "added")

    def test_new_tool_errors_gate_and_allow_flag(self):
        before = summarise(tool("search", 0.10))
        after = summarise(tool("search", 0.10, errors=1))
        diff = diff_summaries(before, after, **LIMITS)
        self.assertTrue(any("tool search: errors increased: 0 -> 1" in r
                            for r in diff.regressions))
        allowed = diff_summaries(before, after, allow_new_errors=True,
                                 **LIMITS)
        self.assertFalse(any(r.startswith("tool ")
                             for r in allowed.regressions))

    def test_no_per_tool_opt_out(self):
        before = summarise(tool("search", 0.01) + tool("summarise", 0.09))
        after = summarise(tool("search", 0.06) + tool("summarise", 0.04))
        diff = diff_summaries(before, after, per_tool=False, **LIMITS)
        self.assertEqual(diff.regressions, [])
        self.assertEqual(diff.to_dict()["tool_gate_breakdown"], [])

    def test_baseline_p95_never_regresses_per_tool(self):
        # Baseline tool errors vary 0..2 (p95 = 2); candidate at 2 is
        # within observed variation even though the representative
        # baseline run had 1.
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base"
            base.mkdir()
            for i, errors in enumerate([0, 1, 1, 2, 2]):
                events = tool("t", 0.01 * (i + 1), errors=errors)
                (base / f"run{i}.jsonl").write_text(
                    "\n".join(json.dumps(e) for e in events))
            after_file = Path(tmp) / "after.jsonl"
            after_file.write_text("\n".join(
                json.dumps(e) for e in tool("t", 0.03, errors=2)))
            baseline = load_baseline(base)
            from agent_run_diff.core import load_candidate
            candidate = load_candidate(after_file)
            diff = diff_summaries(baseline.representative,
                                  candidate.representative,
                                  baseline=baseline, candidate=candidate,
                                  **LIMITS)
            self.assertEqual(diff.regressions, [])

    def test_cli_no_per_tool_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            before = Path(tmp) / "before.jsonl"
            after = Path(tmp) / "after.jsonl"
            before.write_text("\n".join(json.dumps(e) for e in
                                        tool("search", 0.01)
                                        + tool("summarise", 0.09)))
            after.write_text("\n".join(json.dumps(e) for e in
                                       tool("search", 0.06)
                                       + tool("summarise", 0.04)))
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main([str(before), str(after)]), 2)
                self.assertEqual(
                    main([str(before), str(after), "--no-per-tool"]), 0)


if __name__ == "__main__":
    unittest.main()
