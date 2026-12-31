import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from agent_run_diff.cli import main
from agent_run_diff.core import (
    diff_summaries, load_baseline, load_candidate, summarise)

LIMITS = dict(max_cost_increase_pct=20.0, max_latency_increase_pct=50.0,
              max_token_increase_pct=20.0)


def model(name, cost, latency=100, errors=0):
    events = [{"type": "llm_call", "model": name, "cost_usd": cost,
               "latency_ms": latency}]
    events += [{"type": "llm_call", "model": name, "error": "boom"}
               for _ in range(errors)]
    return events


class TestPerModelGating(unittest.TestCase):
    def test_model_blowup_gates_while_total_green(self):
        before = summarise(model("cheap", 0.01) + model("pricey", 0.09))
        after = summarise(model("cheap", 0.06) + model("pricey", 0.04))
        diff = diff_summaries(before, after, **LIMITS)
        # Totals identical, so only the per-model gate can fail.
        self.assertEqual(len(diff.regressions), 1)
        self.assertIn("model cheap: cost increased 500.0%",
                      diff.regressions[0])
        data = diff.to_dict()
        self.assertEqual(data["models_regressed"], ["cheap"])
        row = data["model_gate_breakdown"][0]
        self.assertEqual(row["name"], "cheap")
        self.assertEqual(row["status"], "present")

    def test_added_removed_models_do_not_gate(self):
        # A deliberate model swap is judged on the totals only.
        before = summarise(model("old", 0.10) + model("kept", 0.05))
        after = summarise(model("kept", 0.055) + model("new", 0.50))
        diff = diff_summaries(before, after, **LIMITS)
        self.assertFalse(any(r.startswith("model ")
                             for r in diff.regressions))
        statuses = {r["name"]: r["status"]
                    for r in diff.to_dict()["model_gate_breakdown"]}
        self.assertEqual(statuses["old"], "removed")
        self.assertEqual(statuses["new"], "added")

    def test_new_model_errors_gate_and_allow_flag(self):
        before = summarise(model("m", 0.10))
        after = summarise(model("m", 0.10, errors=1))
        diff = diff_summaries(before, after, **LIMITS)
        self.assertTrue(any("model m: errors increased: 0 -> 1" in r
                            for r in diff.regressions))
        allowed = diff_summaries(before, after, allow_new_errors=True,
                                 **LIMITS)
        self.assertFalse(any(r.startswith("model ")
                             for r in allowed.regressions))

    def test_no_per_model_opt_out(self):
        before = summarise(model("cheap", 0.01) + model("pricey", 0.09))
        after = summarise(model("cheap", 0.06) + model("pricey", 0.04))
        diff = diff_summaries(before, after, per_model=False, **LIMITS)
        self.assertEqual(diff.regressions, [])
        self.assertEqual(diff.to_dict()["model_gate_breakdown"], [])
        self.assertEqual(diff.to_dict()["models_regressed"], [])

    def test_baseline_p95_never_regresses_per_model(self):
        # Baseline model errors vary 0..2 (p95 = 2); candidate at 2
        # is within observed variation even though the
        # representative baseline run had 1.
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base"
            base.mkdir()
            for i, errors in enumerate([0, 1, 1, 2, 2]):
                events = model("m", 0.01 * (i + 1), errors=errors)
                (base / f"run{i}.jsonl").write_text(
                    "\n".join(json.dumps(e) for e in events))
            after_file = Path(tmp) / "after.jsonl"
            after_file.write_text("\n".join(
                json.dumps(e) for e in model("m", 0.03, errors=2)))
            baseline = load_baseline(base)
            candidate = load_candidate(after_file)
            diff = diff_summaries(baseline.representative,
                                  candidate.representative,
                                  baseline=baseline, candidate=candidate,
                                  **LIMITS)
            self.assertEqual(diff.regressions, [])

    def test_significance_alpha_downgrades_model_metric(self):
        # 5 baseline runs, candidate above all: empirical p floor
        # 1/6 > alpha 0.05, so neither total nor model regresses.
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base"
            base.mkdir()
            for i, cost in enumerate([0.10, 0.11, 0.12, 0.13, 0.50]):
                (base / f"run{i}.jsonl").write_text(
                    "\n".join(json.dumps(e) for e in model("m", cost)))
            after_file = Path(tmp) / "after.jsonl"
            after_file.write_text("\n".join(
                json.dumps(e) for e in model("m", 0.60)))
            baseline = load_baseline(base)
            candidate = load_candidate(after_file)
            diff = diff_summaries(baseline.representative,
                                  candidate.representative,
                                  baseline=baseline, candidate=candidate,
                                  significance_alpha=0.05,
                                  max_cost_increase_pct=20.0)
            self.assertEqual(diff.regressions, [])
            self.assertTrue(any(w.startswith("model m:")
                                and "not significant" in w
                                for w in diff.warnings), diff.warnings)
            row = diff.to_dict()["model_gate_breakdown"][0]
            self.assertEqual(row["regressions"], [])
            self.assertEqual(len(row["warnings"]), 1)

    def test_cli_no_per_model_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            before = Path(tmp) / "before.jsonl"
            after = Path(tmp) / "after.jsonl"
            before.write_text("\n".join(json.dumps(e) for e in
                                        model("cheap", 0.01)
                                        + model("pricey", 0.09)))
            after.write_text("\n".join(json.dumps(e) for e in
                                       model("cheap", 0.06)
                                       + model("pricey", 0.04)))
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main([str(before), str(after)]), 2)
                self.assertEqual(
                    main([str(before), str(after), "--no-per-model"]), 0)


if __name__ == "__main__":
    unittest.main()
