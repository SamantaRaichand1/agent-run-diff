# Changelog

## 0.21.0
- Richer HTML report (roadmap item): `--format html` now renders
  real tables instead of one preformatted text block — summary,
  per-case, per-tool, per-model and per-prompt tables mirroring the
  Markdown report (including `median (p95 …)` for multi-run sides,
  cost share, and the 20-row cap with an overflow note), plus
  baseline/candidate run notes, significance, tools/prompts
  added/removed, the tool-sequence diff, warnings and regressions.
  Still a single self-contained file: no external assets, no
  JavaScript, every trace-derived string escaped, tables scroll
  horizontally on narrow screens, light/dark via
  `prefers-color-scheme`. Exit codes unchanged.

## 0.20.0
- Per-prompt distributions across run directories, completing
  the roadmap: prompt rows now behave like tool/model rows.
  When either side is a directory, `prompt_breakdown`
  (`name@version`) and `prompt_gate_breakdown` (by name,
  versions merged per run) rows gain `before_cost` /
  `after_cost`, `before_latency` / `after_latency`,
  `before_tokens` / `after_tokens` and `before_errors` /
  `after_errors` (runs/median/p95/mean/min/max), median deltas
  and Mann-Whitney p-values; absent prompts count as zero for
  that run, single-run sides get `null`, and distributions are
  reported even with `--no-per-prompt`. Prompt gating is now
  distribution-aware too (previously representative runs only):
  the reference is the prompt name's baseline median, values
  within its p95 never regress, the gated candidate value is
  its median, errors gate against the baseline p95, and
  `--significance-alpha` downgrades insignificant prompt
  regressions to warnings (new `warnings` on gate rows).
  Text/Markdown per-prompt cost and latency show
  `median (p95 …)` for multi-run sides.

## 0.19.0
- Per-tool/per-model distributions across run directories,
  completing the roadmap item the per-case distributions began:
  when either side is a directory, each tool/model row in JSON
  (`tool_breakdown`, `model_breakdown` and the matching gate
  breakdowns) gains `before_cost` / `after_cost`,
  `before_latency` / `after_latency`, `before_tokens` /
  `after_tokens` and `before_errors` / `after_errors`
  (runs/median/p95/mean/min/max), the median deltas
  (`median_cost_delta_usd`, `median_latency_delta_ms`,
  `median_token_delta`, `median_error_delta`, and their `_pct`
  forms), and one-sided Mann-Whitney p-values for an increase —
  the same fields per-case rows carry. Unlike cases, a tool/model
  absent from a run counts as zero for that run (not calling it
  is a zero observation, and that is how the per-group gate
  already reads the runs); a single-run side gets `null`
  distributions rather than invented spread. Distributions are
  reported even with `--no-per-tool` / `--no-per-model`.
  Text/Markdown per-tool and per-model cost and latency now show
  `median (p95 …)` for multi-run sides. Reporting only — gating
  already used these medians/p95s, exit codes unchanged.

## 0.18.0
- Per-case cost/token percentiles across run directories, completing
  the per-case distributions begun with scores and latency: when
  either side is a directory, each case row in JSON gains
  `before_cost` / `after_cost` and `before_tokens` / `after_tokens`
  (runs/median/p95/mean/min/max of the case's totals over the runs
  where it was present — absence is not a zero), the median deltas
  (`median_cost_delta_usd`, `median_token_delta`, and their
  `_pct` forms), and `cost_mann_whitney_p` /
  `token_mann_whitney_p` (one-sided Mann-Whitney U p-values for an
  increase). A **median** cost/token increase beyond
  `--max-cost-increase-pct` / `--max-token-increase-pct` regresses
  the gate even when the representative runs stayed within the
  limit, unless the candidate median is at or below the baseline
  p95, the representative regression is already reported, or —
  with `--significance-alpha` set — the p-value exceeds alpha, in
  which case it is a warning instead. Text/Markdown per-case cost
  shows `median (p95 …)` for multi-run sides, like latency. Exit
  codes unchanged for single-run comparisons.

## 0.17.0
- Per-case latency percentiles across run directories: when either
  side is a directory, each case row in JSON gains `before_latency`
  / `after_latency` (runs/median/p95/mean/min/max of the case's
  total latency over the runs where it was present — absence is not
  a 0 ms latency), `median_latency_delta_ms`,
  `median_latency_delta_pct`, and `latency_mann_whitney_p`
  (one-sided Mann-Whitney U p-value for a latency increase). A
  **median** latency increase beyond `--max-latency-increase-pct`
  regresses the gate even when the representative runs stayed
  within the limit, unless the candidate median is at or below the
  baseline p95 (within observed run-to-run variation), the
  representative latency regression is already reported, or — with
  `--significance-alpha` set — the p-value exceeds alpha, in which
  case it is a warning instead. Text/Markdown per-case latency
  shows `median (p95 …)` for multi-run sides. Case rows are also
  re-sorted regressed-first after median/pass-rate regressions are
  appended. Exit codes unchanged for single-run comparisons.

## 0.16.0
- Per-model gating: each model present on both sides is gated on
  the same cost/latency/token percentage limits and new-errors
  rule as the whole run, so traffic quietly shifting onto a
  pricier/slower model (or one model gaining errors) fails the
  gate (exit 2) even when another model got cheaper and the
  total is green. Added/removed models are reported, never
  gated — a deliberate model swap is judged on the totals.
  Distribution-aware like the totals and per-tool gating: with
  a baseline directory the reference is that model's median
  across baseline runs and values at or below its p95 never
  regress (errors only above the p95 error count); with a
  candidate directory the gated value is that model's candidate
  median. JSON gains `model_gate_breakdown` (regressed first)
  and `models_regressed`. Behaviour change: pass
  `--no-per-model` (Action input `per-model: "false"`) to keep
  the old totals-only behaviour for models. Per-model (and now
  per-tool) metric regressions follow `--significance-alpha`
  like the totals — downgraded to warnings when not significant
  against the baseline runs (Mann-Whitney for candidate
  directories, else empirical rank); new errors are never
  downgraded. Previously per-tool regressions bypassed alpha.

## 0.15.0
- Per-tool gating: each tool present on both sides is gated on the
  same cost/latency/token percentage limits and new-errors rule as
  the whole run, so one tool's blowup fails the gate (exit 2) even
  when another tool got cheaper and the total is green.
  Added/removed tools are reported, never gated. Distribution-
  aware like the totals: with a baseline directory the reference
  is that tool's median across baseline runs and values at or
  below its p95 never regress (errors only above the p95 error
  count); with a candidate directory the gated value is that
  tool's candidate median. JSON gains `tool_gate_breakdown`
  (regressed first) and `tools_regressed`. Behaviour change:
  pass `--no-per-tool` (Action input `per-tool: "false"`) to keep
  the old totals-only behaviour.

## 0.14.0
- Per-prompt gating: each prompt *name* is gated across versions
  (`support@v2` -> `support@v3`) on the same cost/latency/token
  percentage limits and new-errors rule as the whole run (and per
  eval case), comparing the representative runs, so one template's
  spend blowup fails the gate (exit 2) even when the total is
  green. Multiple versions of one name on a side are merged before
  comparing; prompt names present on only one side are reported,
  never gated; version-only tags cannot be matched across a bump
  (tag `prompt_name` to gate). JSON gains `prompt_gate_breakdown`
  (regressed first, with `keys_before`/`keys_after`) and
  `prompts_regressed`. Behaviour change for prompt-tagged traces:
  pass `--no-per-prompt` (Action input `per-prompt: "false"`) to
  keep the old report-only behaviour.

## 0.13.0
- Cost attribution by prompt/template version: tag events with
  `prompt_version` (aliases `template_version`,
  `prompt_template_version`) and optionally `prompt_name` (aliases
  `template_name`, `prompt_template`; OTel `prompt.name` /
  `prompt.version` attributes) and reports gain a per-prompt
  breakdown (`name@version`) plus `prompts_added` /
  `prompts_removed` in JSON. Every breakdown row (tool/model/
  prompt) now carries `cost_share_before_pct` /
  `cost_share_after_pct` — its share of the run's total cost
  (`None` when that side's total is zero) — shown in text and
  Markdown reports. Exit codes unchanged.

## 0.12.0
- Per-case score distributions across runs: when either side is a
  directory, each case row in JSON gains `before_scores` /
  `after_scores` (median/mean/min/max over its scored runs),
  `median_score_delta`, and `score_mann_whitney_p` (one-sided
  Mann-Whitney U p-value for a score drop). A median score drop
  beyond `--score-drop-tolerance` regresses the gate even when the
  representative runs' scores did not drop; with
  `--significance-alpha` set, a median drop whose p-value exceeds
  alpha is a warning instead. Text/Markdown per-case outcomes show
  `score median X (n=…)` for multi-run sides. Exit codes unchanged.

## 0.11.0
- `--format sarif`: SARIF 2.1.0 for code-scanning UIs (e.g. GitHub's
  `upload-sarif`). Regressions become `error` results and warnings
  `warning` ones, each pointing at the candidate trace; a clean run
  emits empty `results`, which clears previous alerts. Message-hash
  `partialFingerprints` (numbers normalised out) keep an alert's
  identity stable while its metrics move. Exit codes unchanged.

## 0.10.0
- `--format github`: GitHub Actions workflow commands. Regressions
  become `::error` annotations and warnings `::warning` ones, so they
  surface in the Actions UI / PR checks tab without opening the step
  log; a `::notice` carries the headline metrics either way. Trace
  text is percent-escaped (`%`, CR, LF; `:`/`,` in titles) so a
  crafted case or tool name cannot inject workflow commands, and
  annotations are capped per kind with an overflow summary. Exit
  codes unchanged.

## 0.9.0
- `--format junit`: JUnit XML for CI test reporters (GitLab, Jenkins,
  Azure DevOps). One testcase for the aggregate gate plus one per eval
  case, so a regressed case appears as a named failing test; warnings
  ride in `system-out` and never fail a testcase. Exit codes unchanged.

## 0.8.0
- Candidate directories: the "after" side may also be a directory of
  runs (`agent-run-diff baseline-runs/ candidate-runs/`). Gating uses
  the candidate **median** per metric (errors included), so one
  unlucky candidate run warns about spread/flakiness instead of
  failing CI; the report's "after" column is the median-cost run and
  JSON gains the full `candidate` distribution. Significance gains a
  Mann-Whitney U two-sample p-value (`mann_whitney_p`, exact for
  small samples) when the candidate is several runs, and
  `--significance-alpha` uses it when available — 5v5 runs can reach
  p=0.004, where the empirical p-value floor needed 19 baseline runs.
  Per-case pass-rates across all runs: a case that always passed in
  the baseline but fails (or is missing) in at least half the
  candidate runs regresses; a minority is a flakiness warning.
  Example directories under `examples/baseline-runs/` and
  `examples/candidate-runs/`. Single-file behaviour is unchanged.

## 0.7.0
- Statistical significance for baseline directories: reports show
  the candidate's empirical rank p-value and z-score per metric
  against the baseline runs (text/Markdown, `significance` in JSON;
  baseline stats gain mean/stdev). `--significance-alpha ALPHA`
  (Action input `significance-alpha`) makes a metric over its limit
  regress only when its p-value is at most ALPHA, downgrading
  non-significant increases to warnings; errors and per-case
  regressions are never downgraded, and a single-run baseline warns
  that significance was ignored. Default behaviour is unchanged.

## 0.6.0
- Per-case diff for eval suites: tag events with `case_id` (aliases
  `case`, `test_case`, `example_id`, `eval_case`; OTel
  `eval.case_id`/`gen_ai.eval.case_id` attributes too) and report the
  outcome on any event of the case (`passed`/`success`, pass/fail
  `status`, numeric `score`). Text/Markdown/HTML/JSON reports gain a
  per-case table (regressed cases first); a case that flips
  pass -> fail, drops in score, gains errors, disappears, or crosses
  the run's cost/latency/token limits regresses the gate even when
  the totals stay green. `--no-per-case` opts out,
  `--score-drop-tolerance` allows small score drops; the GitHub
  Action gains matching `per-case` / `score-drop-tolerance` inputs.

## 0.5.0
- GitHub Action wrapper: use the repo directly as a composite action.
  It runs the diff, writes the Markdown report to the job summary,
  posts/updates it as a single PR comment (marker-based upsert, no
  comment spam on re-runs), and fails the check on regression.
  Inputs mirror the CLI flags; `comment: false` or
  `fail-on-regression: false` opt out of either behaviour.

## 0.4.0
- Baseline directories: pass a directory of past runs instead of one
  baseline file. Gating compares against the baseline median, but a
  value within the observed p95 never regresses, so run-to-run noise
  stops failing CI. Reports show the baseline distribution; JSON
  gains a `baseline` object.

## 0.3.0
- Markdown report format (`--format markdown`) for PR comments:
  verdict heading, metric/breakdown tables, tool sequence diff,
  and regression list, with table-cell escaping.

## 0.2.0
- Per-tool and per-model breakdowns in text/JSON/HTML reports
  (calls, errors, tokens, cost, latency, average latency),
  sorted by absolute cost change.
- OpenTelemetry GenAI span ingestion: OTLP/JSON documents, JSON
  arrays, and JSONL spans; `gen_ai.*` attributes, span-timestamp
  latency, and `STATUS_CODE_ERROR` handling.

## 0.1.0
- Initial release: JSONL trace diff with cost/latency/token/error
  regression gates for CI (exit 0/2/1), text/JSON/HTML reports.
