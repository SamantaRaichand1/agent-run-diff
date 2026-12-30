import unittest

from agent_run_diff.cli import MAX_ANNOTATIONS_PER_KIND, main, render_github
from agent_run_diff.core import Diff, diff_summaries, summarise

BEFORE = [
    {"case_id": "refund-flow", "passed": True, "cost_usd": 0.01,
     "latency_ms": 500},
    {"case_id": "address-change", "passed": True, "cost_usd": 0.01,
     "latency_ms": 400},
]
AFTER = [
    {"case_id": "refund-flow", "passed": True, "cost_usd": 0.011,
     "latency_ms": 520},
    {"case_id": "address-change", "passed": False, "cost_usd": 0.01,
     "latency_ms": 410},
]


class TestGithubAnnotations(unittest.TestCase):
    def _diff(self, before=BEFORE, after=AFTER):
        return diff_summaries(summarise(before), summarise(after),
                              max_cost_increase_pct=20,
                              max_latency_increase_pct=50,
                              max_token_increase_pct=20)

    def test_regression_is_error_annotation_with_notice_summary(self):
        lines = render_github(self._diff()).splitlines()
        self.assertTrue(lines[0].startswith(
            "::notice title=agent-run-diff::1 regression(s)"))
        self.assertIn("cost_usd 0.020000->0.021000", lines[0])
        errors = [l for l in lines if l.startswith("::error ")]
        self.assertEqual(len(errors), 1)
        self.assertIn("title=agent-run-diff regression::", errors[0])
        self.assertIn("address-change", errors[0])

    def test_no_regression_notice_only(self):
        lines = render_github(self._diff(after=BEFORE)).splitlines()
        self.assertEqual(len(lines), 1)
        self.assertIn("no regressions", lines[0])

    def test_warnings_are_warning_annotations(self):
        diff = self._diff(after=BEFORE)
        diff.warnings.append("candidate spread is wide")
        lines = render_github(diff).splitlines()
        warnings = [l for l in lines if l.startswith("::warning ")]
        self.assertEqual(len(warnings), 1)
        self.assertIn("candidate spread is wide", warnings[0])

    def test_untrusted_text_cannot_inject_workflow_commands(self):
        evil = "x\n::set-output name=pwned::1\r\n100% ::error::boom"
        diff = Diff(before=summarise(BEFORE), after=summarise(AFTER),
                    regressions=[evil], warnings=[evil])
        out = render_github(diff)
        # Every physical line is one of our own annotations; the
        # injected command never starts a line of its own.
        for line in out.splitlines():
            self.assertRegex(line, r"^::(notice|warning|error) title=")
        self.assertIn("%0A::set-output", out)
        self.assertIn("100%25", out)
        self.assertNotIn("\r", out)

    def test_annotation_cap_summarises_overflow(self):
        many = [f"regression {i}" for i in range(
            MAX_ANNOTATIONS_PER_KIND + 7)]
        diff = Diff(before=summarise(BEFORE), after=summarise(AFTER),
                    regressions=many)
        lines = render_github(diff).splitlines()
        errors = [l for l in lines if l.startswith("::error ")]
        self.assertEqual(len(errors), MAX_ANNOTATIONS_PER_KIND + 1)
        self.assertIn("and 7 more", errors[-1])

    def test_cli_github_exit_code(self):
        import contextlib, io, json, tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            before = Path(tmp) / "before.jsonl"
            after = Path(tmp) / "after.jsonl"
            before.write_text("\n".join(json.dumps(e) for e in BEFORE))
            after.write_text("\n".join(json.dumps(e) for e in AFTER))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = main([str(before), str(after),
                             "--format", "github"])
        self.assertEqual(code, 2)
        self.assertIn("::error ", out.getvalue())


if __name__ == "__main__":
    unittest.main()
