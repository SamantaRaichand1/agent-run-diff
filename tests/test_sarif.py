import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from agent_run_diff import __version__
from agent_run_diff.cli import main, render_sarif
from agent_run_diff.core import diff_summaries, summarise

BEFORE = [
    {"case_id": "refund-flow", "passed": True, "cost_usd": 0.01,
     "latency_ms": 500},
    {"case_id": "address-change", "passed": True, "cost_usd": 0.01,
     "latency_ms": 400},
]
AFTER = [
    {"case_id": "refund-flow", "passed": True, "cost_usd": 0.05,
     "latency_ms": 520},
    {"case_id": "address-change", "passed": False, "cost_usd": 0.01,
     "latency_ms": 410},
]


class TestSarif(unittest.TestCase):
    def _diff(self, before=BEFORE, after=AFTER):
        return diff_summaries(summarise(before), summarise(after),
                              max_cost_increase_pct=20,
                              max_latency_increase_pct=50,
                              max_token_increase_pct=20)

    def _run(self, diff):
        log = json.loads(render_sarif(diff, "candidate.jsonl"))
        self.assertEqual(log["version"], "2.1.0")
        self.assertEqual(len(log["runs"]), 1)
        return log["runs"][0]

    def test_sarif_regressions_are_error_results(self):
        run = self._run(self._diff())
        driver = run["tool"]["driver"]
        self.assertEqual(driver["name"], "agent-run-diff")
        self.assertEqual(driver["version"], __version__)
        self.assertEqual({r["id"] for r in driver["rules"]},
                         {"regression", "warning"})
        results = run["results"]
        self.assertTrue(results)
        for result in results:
            self.assertEqual(result["ruleId"], "regression")
            self.assertEqual(result["level"], "error")
            self.assertEqual(result["kind"], "fail")
            location = result["locations"][0]["physicalLocation"]
            self.assertEqual(location["artifactLocation"]["uri"],
                             "candidate.jsonl")
            self.assertEqual(location["region"]["startLine"], 1)
            self.assertIn("agentRunDiffMessage/v1",
                          result["partialFingerprints"])
        messages = [r["message"]["text"] for r in results]
        self.assertTrue(any("address-change" in m for m in messages))
        props = run["invocations"][0]["properties"]
        self.assertEqual(props["regressions"], len(results))
        self.assertIn("cost_usd", props["summary"])

    def test_sarif_clean_run_has_no_results(self):
        # An empty results array is what clears previous code-scanning
        # alerts, so a clean run must still emit a valid log.
        run = self._run(self._diff(after=BEFORE))
        self.assertEqual(run["results"], [])
        self.assertEqual(
            run["invocations"][0]["properties"]["regressions"], 0)

    def test_sarif_warnings_are_warning_results(self):
        diff = self._diff(after=BEFORE)
        diff.warnings.append("case refund-flow: flaky across runs")
        run = self._run(diff)
        self.assertEqual(len(run["results"]), 1)
        result = run["results"][0]
        self.assertEqual(result["ruleId"], "warning")
        self.assertEqual(result["level"], "warning")
        self.assertEqual(result["kind"], "informational")

    def test_sarif_fingerprint_ignores_moving_numbers(self):
        def fingerprint(cost):
            after = [dict(e, cost_usd=cost) for e in AFTER]
            run = self._run(self._diff(after=after))
            cost_results = [r for r in run["results"]
                            if r["message"]["text"].startswith("cost")]
            self.assertEqual(len(cost_results), 1)
            return cost_results[0]["partialFingerprints"][
                "agentRunDiffMessage/v1"]

        # Same regression, different numbers: same alert identity.
        self.assertEqual(fingerprint(0.05), fingerprint(0.09))

    def test_cli_sarif_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            before = Path(tmp) / "before.jsonl"
            after = Path(tmp) / "after.jsonl"
            before.write_text("\n".join(json.dumps(e) for e in BEFORE))
            after.write_text("\n".join(json.dumps(e) for e in AFTER))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = main([str(before), str(after), "--format", "sarif"])
            self.assertEqual(code, 2)
            log = json.loads(out.getvalue())
            uri = log["runs"][0]["results"][0]["locations"][0][
                "physicalLocation"]["artifactLocation"]["uri"]
            self.assertEqual(uri, str(after))

            after.write_text("\n".join(json.dumps(e) for e in BEFORE))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = main([str(before), str(after), "--format", "sarif"])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out.getvalue())["runs"][0]
                             ["results"], [])


if __name__ == "__main__":
    unittest.main()
