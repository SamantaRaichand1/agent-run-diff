# agent-run-diff

Compare two LLM/agent runs and fail CI when the new run regresses on
cost, latency, tokens, or errors — without adopting a tracing platform.

Agent changes are usually reviewed by eyeballing one transcript. That
misses the quiet regressions: the extra tool loop, the model that now
burns 3× the tokens, the tool that started erroring. `agent-run-diff`
takes the JSONL trace you already emit, summarises both runs, shows
what changed (including the tool-call sequence diff), and exits
non-zero when a configured limit is crossed.

## Install

```bash
pip install .
# or, without installing:
PYTHONPATH=src python -m agent_run_diff.cli before.jsonl after.jsonl
```

No runtime dependencies; Python 3.10+.

## Trace format

One JSON object per line. Every field is optional; common aliases
(`prompt_tokens`, `duration_ms`, `tool`, …) are accepted and unknown
fields are ignored, so traces from different frameworks compare
without a conversion step.

```json
{"type": "llm_call", "model": "example-model", "input_tokens": 320, "output_tokens": 90, "cost_usd": 0.0021, "latency_ms": 840}
{"type": "tool_call", "name": "search", "latency_ms": 120, "status": "ok"}
{"type": "tool_call", "name": "fetch", "latency_ms": 95, "status": "error", "error": "timeout"}
```

See `examples/before.jsonl` and `examples/after.jsonl`.

OpenTelemetry GenAI spans work too, with no conversion step: pass an
OTLP/JSON document (`{"resourceSpans": [...]}`), a JSON array of
spans/events, or JSONL spans. `gen_ai.*` attributes (model, tool
name, token usage, cost) are mapped automatically, latency comes
from the span timestamps, and `STATUS_CODE_ERROR` spans count as
errors. See `examples/otel.json`.

## Usage

```bash
agent-run-diff examples/before.jsonl examples/after.jsonl
agent-run-diff baseline-runs/ after.jsonl   # directory of past runs
agent-run-diff examples/baseline-runs examples/candidate-runs  # both sides
agent-run-diff before.jsonl after.jsonl --format json
agent-run-diff before.jsonl after.jsonl --format html > report.html
agent-run-diff before.jsonl after.jsonl --format markdown > report.md  # PR comment
agent-run-diff before.jsonl after.jsonl --format junit > report.xml  # CI test reporter
agent-run-diff before.jsonl after.jsonl --format github  # Actions ::error/::warning annotations
agent-run-diff before.jsonl after.jsonl --format sarif > report.sarif  # code-scanning upload
agent-run-diff before.jsonl after.jsonl \
  --max-cost-increase-pct 10 --max-token-increase-pct 10 \
  --max-latency-increase-pct 25
```

Exit codes: `0` no regression, `2` regression over a limit,
`1` usage/parsing error — so it drops straight into a CI step after
your eval harness writes the candidate trace.

Defaults: cost +20%, tokens +20%, latency +50%, and any new error
fails (`--allow-new-errors` to permit). A metric rising from a zero
baseline counts as an infinite increase.

One baseline run is noisy: a lucky-cheap baseline fails every PR, an
unlucky one hides real regressions. Pass a **directory** of past runs
(`.jsonl`/`.json`/`.ndjson`, one run per file) instead and gating
compares the candidate with the baseline **median**, while anything
at or below the observed **p95** counts as normal run-to-run
variation and never regresses (errors gate against the p95 error
count). The report's "before" column is the median-cost run, and the
JSON output includes the full baseline distribution.

With a baseline directory the report also shows how unusual the
candidate is against the baseline runs: an empirical rank p-value
(`(1 + #{baseline >= candidate}) / (n + 1)`, no distributional
assumption) and a z-score per metric, in text/Markdown and under
`significance` in JSON. Add `--significance-alpha 0.05` to require
statistical significance before a metric over its limit fails CI:
a non-significant increase becomes a warning instead of a
regression (errors and per-case regressions always fail). Note the
p-value floor is `1 / (n + 1)`, so alpha 0.05 needs at least 19
baseline runs; with fewer, pick a larger alpha or collect more
baseline runs.

The candidate side can be a directory too — run your eval harness
several times on the PR and gate on the candidate **median**, so one
unlucky run warns about spread/flakiness instead of failing CI
(errors gate on the median error count the same way). With both
sides as directories the report adds a **Mann-Whitney U** two-sample
p-value per metric (exact for small samples), and
`--significance-alpha` uses it when available: 5 baseline vs 5
candidate runs can reach p=0.004, no 19-run floor. Per-case
pass-rates are tracked across all runs — a case that always passed
in the baseline but fails (or disappears) in at least half the
candidate runs regresses the gate; a minority of failures is
reported as flaky. Try the bundled example (one expensive outlier
run and one flaky case, both warnings, exit 0):

```bash
agent-run-diff examples/baseline-runs examples/candidate-runs
```

## GitHub Action

Use the repository directly as a composite action — no install step.
It posts the Markdown diff as a PR comment (updated in place on
re-runs, never duplicated), writes it to the job summary, and fails
the check when a limit is crossed:

```yaml
permissions:
  contents: read
  pull-requests: write   # for the PR comment

steps:
  - uses: actions/checkout@v4
  # ... run your eval harness, writing traces/after.jsonl ...
  - uses: SamantaRaichand1/agent-run-diff@v0.8.0
    with:
      before: traces/baseline/        # file, or directory of past runs
      after: traces/after.jsonl       # file, or directory of candidate runs
      max-cost-increase-pct: "10"     # optional; defaults match the CLI
      # comment: "false"              # skip the PR comment
      # fail-on-regression: "false"   # report only, never fail
```

Outputs: `exit-code` (0/2) and `regressed` (`true`/`false`).

## Development

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

The text, JSON and Markdown reports include per-tool and per-model breakdowns
(calls, cost, latency, errors; biggest cost change first), so a
regression points at the tool or model that caused it. Tag events
with `prompt_version` (aliases `template_version`,
`prompt_template_version`) and optionally `prompt_name` (aliases
`template_name`, `prompt_template`; OTel spans may use
`prompt.name` / `prompt.version` attributes) for a per-prompt
breakdown (`name@version`) with prompts added/removed — a template
change that quietly doubled spend shows up even when the total
gate stays green. Every breakdown row also carries its share of
the run's total cost before and after. Each prompt *name* is also
gated across versions (`support@v2` → `support@v3`) on the same
cost/latency/token limits and new errors as the whole run, so one
template's blowup fails CI even when another prompt got cheaper;
prompt names present on only one side are reported, never gated,
and version-only tags cannot be matched across a bump (tag
`prompt_name` to gate). `--no-per-prompt` turns this off; JSON
gains `prompt_gate_breakdown` and `prompts_regressed`. With run
directories the prompt gate is distribution-aware like the
totals: reference is the prompt name's baseline median (versions
merged per run), values within its p95 never regress, the gated
candidate value is its median, and `--significance-alpha`
downgrades insignificant prompt regressions to warnings; prompt
rows gain the same distribution fields as tool/model rows.
Each tool
present on both sides is gated the same way, so one tool's blowup
(a search tool suddenly called 10×) fails even when another tool
got cheaper and the total is green; added/removed tools are
reported, never gated. With a baseline/candidate directory the
per-tool reference is that tool's median and values within its
observed p95 never regress, exactly as for the totals.
`--no-per-tool` turns this off; JSON gains `tool_gate_breakdown`
and `tools_regressed`. Each model present on both sides is gated
the same way, so traffic quietly shifting onto a pricier/slower
model — or one model gaining errors — fails even when another
model got cheaper and the total is green; added/removed models
are reported, never gated, so a deliberate model swap is judged
on the totals. `--no-per-model` turns this off; JSON gains
`model_gate_breakdown` and `models_regressed`. When either side
is a directory of runs, each tool/model row also carries its
cost/latency/token/error distributions across the runs
(median/p95/mean/min/max, median deltas, Mann-Whitney p-values —
a tool/model absent from a run counts as zero for that run),
and text/Markdown show `median (p95 …)`; this reporting stays
on even with `--no-per-tool` / `--no-per-model`.

## Eval suites: per-case diff

Totals can stay green while one case breaks and another gets
cheaper. Tag every event of a case with `case_id` (aliases `case`,
`test_case`, `example_id`, `eval_case`; OTel spans may use the
`eval.case_id` / `gen_ai.eval.case_id` attributes) and put the
outcome on any event of the case:

```json
{"type": "llm_call", "case_id": "refund-policy", "model": "example-model", "cost_usd": 0.003, "latency_ms": 900}
{"type": "case_result", "case_id": "refund-policy", "passed": true, "score": 1.0}
```

Reports then include a per-case table (regressed cases first), and
a case regresses the gate when it flips pass → fail, its score
drops (`--score-drop-tolerance` allows small drops), it gains
errors, it disappears from the candidate run, or it crosses the
same cost/latency/token limits as the whole run — even if the
totals are within limits. New cases are reported but never fail
the gate. `--no-per-case` turns this off. When either side is a
directory of runs, each case also gets a score distribution
(median/mean/min/max over its scored runs) with a Mann-Whitney
p-value for a score drop, and a **median** score drop beyond the
tolerance regresses even if the representative runs' scores held
up (`--significance-alpha` downgrades an insignificant median
drop to a warning). Each case likewise gets latency, cost and
token distributions (median/p95/mean/min/max over the runs where
it was present) with Mann-Whitney p-values for an increase, and a
**median** increase beyond the matching limit
(`--max-latency-increase-pct`, `--max-cost-increase-pct`,
`--max-token-increase-pct`) regresses even if the representative
runs stayed within the limit — unless the candidate median is at
or below the baseline p95, or `--significance-alpha` downgrades
it to a warning. Text/Markdown per-case cost and latency then
show `median (p95 …)`. Try it:

```bash
agent-run-diff examples/eval-before.jsonl examples/eval-after.jsonl
# totals +14% cost (green), but address-change flipped to FAIL -> exit 2
```

## Roadmap

- Richer HTML report (tables instead of preformatted text)

MIT licensed. Built with AI assistance.
