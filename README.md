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

## Usage

```bash
agent-run-diff examples/before.jsonl examples/after.jsonl
agent-run-diff before.jsonl after.jsonl --format json
agent-run-diff before.jsonl after.jsonl --format html > report.html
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

## Development

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## Roadmap

- OpenTelemetry GenAI span ingestion
- Per-tool latency/cost breakdown in the diff
- Baseline as a directory of runs (median/p95 instead of one run)

MIT licensed. Built with AI assistance.
