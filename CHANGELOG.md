# Changelog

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
