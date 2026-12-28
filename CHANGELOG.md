# Changelog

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
