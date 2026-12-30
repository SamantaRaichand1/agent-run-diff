import unittest
import xml.etree.ElementTree as ET

from agent_run_diff.cli import main, render_junit
from agent_run_diff.core import diff_summaries, summarise

BEFORE = [
    {"case_id": "refund<flow>", "passed": True, "cost_usd": 0.01,
     "latency_ms": 500},
    {"case_id": "address-change", "passed": True, "cost_usd": 0.01,
     "latency_ms": 400},
]
AFTER = [
    {"case_id": "refund<flow>", "passed": True, "cost_usd": 0.011,
     "latency_ms": 520},
    {"case_id": "address-change", "passed": False, "cost_usd": 0.01,
     "latency_ms": 410},
]


class TestJunit(unittest.TestCase):
    def _diff(self, before=BEFORE, after=AFTER):
        return diff_summaries(summarise(before), summarise(after),
                              max_cost_increase_pct=20,
                              max_latency_increase_pct=50,
                              max_token_increase_pct=20)

    def test_junit_per_case_failure(self):
        root = ET.fromstring(render_junit(self._diff()))
        self.assertEqual(root.tag, "testsuite")
        self.assertEqual(root.get("tests"), "3")  # aggregate + 2 cases
        self.assertEqual(root.get("failures"), "1")
        cases = {c.get("name"): c for c in root.findall("testcase")}
        self.assertIn("aggregate", cases)
        self.assertEqual(cases["aggregate"].findall("failure"), [])
        failed = cases["address-change"].findall("failure")
        self.assertEqual(len(failed), 1)
        self.assertIn("pass", failed[0].get("message"))
        # XML-special characters in case names are escaped, not raw.
        self.assertIn("refund<flow>", cases)

    def test_junit_aggregate_failure_and_no_regression(self):
        expensive = [dict(e, cost_usd=0.05) for e in AFTER]
        root = ET.fromstring(render_junit(self._diff(after=expensive)))
        aggregate = root.find("testcase[@name='aggregate']")
        self.assertTrue(aggregate.findall("failure"))

        root = ET.fromstring(render_junit(self._diff(after=BEFORE)))
        self.assertEqual(root.get("failures"), "0")
        self.assertEqual(root.findall(".//failure"), [])

    def test_cli_junit_exit_code(self):
        import contextlib, io, json, tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            before = Path(tmp) / "before.jsonl"
            after = Path(tmp) / "after.jsonl"
            before.write_text("\n".join(json.dumps(e) for e in BEFORE))
            after.write_text("\n".join(json.dumps(e) for e in AFTER))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = main([str(before), str(after), "--format", "junit"])
        self.assertEqual(code, 2)
        ET.fromstring(out.getvalue())  # well-formed XML


if __name__ == "__main__":
    unittest.main()
