"""Core parsing, summarising and diffing of agent-run traces.

A trace is JSON Lines: one JSON object per event. Recognised fields
(all optional except that an event should carry a type or a name):

    {"type": "tool_call", "name": "search", "latency_ms": 120,
     "input_tokens": 300, "output_tokens": 80, "cost_usd": 0.002,
     "model": "example-model", "status": "ok"}

Aliases accepted: ``tool``/``tool_name`` for ``name``,
``duration_ms`` for ``latency_ms``, ``prompt_tokens`` /
``completion_tokens`` for input/output tokens, and a truthy
``error`` field (or ``status`` of "error"/"failed") marks failure.
Unknown fields are ignored, so traces from different frameworks can
be compared without a conversion step.

OpenTelemetry GenAI spans are also accepted, either as JSONL span
objects or as a whole OTLP/JSON document
(``{"resourceSpans": [{"scopeSpans": [{"spans": [...]}]}]}``).
Span attributes may be a plain mapping or the OTLP list form
(``[{"key": ..., "value": {"stringValue": ...}}]``). The
``gen_ai.*`` semantic-convention attributes for model, tool name and
token usage are mapped onto the fields above, latency is derived
from ``startTimeUnixNano``/``endTimeUnixNano`` when present, and a
span status of ``STATUS_CODE_ERROR`` counts as an error. A JSON
array of events is accepted too.
"""

from __future__ import annotations

import difflib
import json
import statistics
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

MAX_EVENTS = 1_000_000


class TraceError(ValueError):
    """Raised when a trace file cannot be parsed."""


def _num(event: dict[str, Any], *keys: str) -> float:
    for key in keys:
        value = event.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        # OTLP/JSON encodes 64-bit integers as strings.
        if isinstance(value, str):
            try:
                return float(value)
            except ValueError:
                continue
    return 0.0


def _is_error(event: dict[str, Any]) -> bool:
    if event.get("error"):
        return True
    return str(event.get("status", "")).lower() in {"error", "failed", "failure"}


# ---------------------------------------------------------------------------
# OpenTelemetry GenAI span normalisation
# ---------------------------------------------------------------------------

def _otlp_value(value: Any) -> Any:
    """Unwrap one OTLP attribute value (``{"stringValue": ...}`` etc.)."""
    if not isinstance(value, dict):
        return value
    for key in ("stringValue", "intValue", "doubleValue", "boolValue"):
        if key in value:
            return value[key]
    return None


def _span_attributes(event: dict[str, Any]) -> dict[str, Any]:
    attrs = event.get("attributes")
    if isinstance(attrs, dict):
        return {str(k): _otlp_value(v) for k, v in attrs.items()}
    if isinstance(attrs, list):
        out: dict[str, Any] = {}
        for item in attrs:
            if isinstance(item, dict) and "key" in item:
                out[str(item["key"])] = _otlp_value(item.get("value"))
        return out
    return {}


def _is_span(event: dict[str, Any]) -> bool:
    return "attributes" in event or "startTimeUnixNano" in event or (
        "traceId" in event and "spanId" in event
    )


def normalise_event(event: Any) -> Any:
    """Map an OpenTelemetry span onto the plain event shape.

    Non-span events are returned unchanged.
    """
    if not isinstance(event, dict) or not _is_span(event):
        return event
    attrs = _span_attributes(event)
    out: dict[str, Any] = {}

    tool = attrs.get("gen_ai.tool.name")
    operation = str(attrs.get("gen_ai.operation.name") or "")
    if tool or operation == "execute_tool":
        out["type"] = "tool_call"
        if tool:
            out["name"] = str(tool)
    elif operation or attrs.get("gen_ai.system") or attrs.get("gen_ai.request.model"):
        out["type"] = "llm_call"
    # Span names like "chat gpt-4o" are not tool names; only keep the
    # fallback name for tool spans and untyped spans.
    if "name" not in out and event.get("name") and out.get("type") != "llm_call":
        out["name"] = str(event["name"])

    model = attrs.get("gen_ai.response.model") or attrs.get("gen_ai.request.model")
    if model:
        out["model"] = str(model)
    for dest, keys in (
        ("input_tokens", ("gen_ai.usage.input_tokens", "gen_ai.usage.prompt_tokens")),
        ("output_tokens", ("gen_ai.usage.output_tokens", "gen_ai.usage.completion_tokens")),
        ("cost_usd", ("gen_ai.usage.cost_usd", "gen_ai.usage.cost", "llm.cost_usd")),
    ):
        for key in keys:
            if attrs.get(key) is not None:
                out[dest] = attrs[key]
                break

    start = _num(event, "startTimeUnixNano")
    end = _num(event, "endTimeUnixNano")
    if end > start > 0:
        out["latency_ms"] = (end - start) / 1_000_000.0
    elif attrs.get("gen_ai.client.operation.duration") is not None:
        # Semantic-convention duration is in seconds.
        seconds = _num(attrs, "gen_ai.client.operation.duration")
        if seconds:
            out["latency_ms"] = seconds * 1000.0

    status = event.get("status")
    code = status.get("code") if isinstance(status, dict) else status
    if str(code).upper() in {"STATUS_CODE_ERROR", "2"} or attrs.get("error.type"):
        out["status"] = "error"
        if attrs.get("error.type"):
            out["error"] = str(attrs["error.type"])
    return out


def _extract_spans(document: Any) -> list[Any] | None:
    """Return the span/event list of a whole-document trace, if it is one."""
    if isinstance(document, list):
        return document
    if not isinstance(document, dict):
        return None
    if isinstance(document.get("spans"), list):
        return document["spans"]
    resource_spans = document.get("resourceSpans")
    if isinstance(resource_spans, list):
        spans: list[Any] = []
        for resource in resource_spans:
            if not isinstance(resource, dict):
                continue
            for scope in resource.get("scopeSpans") or resource.get("instrumentationLibrarySpans") or []:
                if isinstance(scope, dict) and isinstance(scope.get("spans"), list):
                    spans.extend(scope["spans"])
        return spans
    return None


# ---------------------------------------------------------------------------
# Summaries, including per-tool / per-model breakdowns
# ---------------------------------------------------------------------------

@dataclass
class GroupStats:
    """Aggregated metrics for one tool or one model within a run."""

    calls: int = 0
    errors: int = 0
    input_tokens: float = 0.0
    output_tokens: float = 0.0
    cost_usd: float = 0.0
    latency_ms: float = 0.0

    @property
    def total_tokens(self) -> float:
        return self.input_tokens + self.output_tokens

    @property
    def avg_latency_ms(self) -> float:
        return self.latency_ms / self.calls if self.calls else 0.0

    def add(self, *, error: bool, input_tokens: float, output_tokens: float,
            cost_usd: float, latency_ms: float) -> None:
        self.calls += 1
        self.errors += 1 if error else 0
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.cost_usd += cost_usd
        self.latency_ms += latency_ms

    def to_dict(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "errors": self.errors,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": self.cost_usd,
            "latency_ms": self.latency_ms,
            "avg_latency_ms": self.avg_latency_ms,
        }


@dataclass
class Summary:
    events: int = 0
    input_tokens: float = 0.0
    output_tokens: float = 0.0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    errors: int = 0
    by_type: Counter = field(default_factory=Counter)
    by_tool: Counter = field(default_factory=Counter)
    by_model: Counter = field(default_factory=Counter)
    tool_stats: dict[str, GroupStats] = field(default_factory=dict)
    model_stats: dict[str, GroupStats] = field(default_factory=dict)
    tool_sequence: list[str] = field(default_factory=list)
    error_names: Counter = field(default_factory=Counter)

    @property
    def total_tokens(self) -> float:
        return self.input_tokens + self.output_tokens

    def to_dict(self) -> dict[str, Any]:
        return {
            "events": self.events,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": self.cost_usd,
            "latency_ms": self.latency_ms,
            "errors": self.errors,
            "by_type": dict(sorted(self.by_type.items())),
            "by_tool": dict(sorted(self.by_tool.items())),
            "by_model": dict(sorted(self.by_model.items())),
            "tool_stats": {k: self.tool_stats[k].to_dict()
                           for k in sorted(self.tool_stats)},
            "model_stats": {k: self.model_stats[k].to_dict()
                            for k in sorted(self.model_stats)},
            "tool_sequence": list(self.tool_sequence),
        }


def summarise(events: Iterable[dict[str, Any]]) -> Summary:
    summary = Summary()
    for raw_event in events:
        summary.events += 1
        if summary.events > MAX_EVENTS:
            raise TraceError(f"trace exceeds {MAX_EVENTS} events")
        event = normalise_event(raw_event)
        if not isinstance(event, dict):
            raise TraceError(f"event {summary.events} is not a JSON object")
        etype = str(event.get("type") or "event")
        name = event.get("name") or event.get("tool") or event.get("tool_name")
        is_tool = bool(name) and (
            "tool" in etype or bool(event.get("tool")) or bool(event.get("tool_name"))
        )
        input_tokens = _num(event, "input_tokens", "prompt_tokens")
        output_tokens = _num(event, "output_tokens", "completion_tokens")
        cost_usd = _num(event, "cost_usd", "cost")
        latency_ms = _num(event, "latency_ms", "duration_ms")
        error = _is_error(event)

        summary.by_type[etype] += 1
        if name:
            summary.by_tool[str(name)] += 1
            if is_tool:
                summary.tool_sequence.append(str(name))
                summary.tool_stats.setdefault(str(name), GroupStats()).add(
                    error=error, input_tokens=input_tokens,
                    output_tokens=output_tokens, cost_usd=cost_usd,
                    latency_ms=latency_ms,
                )
        if event.get("model"):
            model = str(event["model"])
            summary.by_model[model] += 1
            summary.model_stats.setdefault(model, GroupStats()).add(
                error=error, input_tokens=input_tokens,
                output_tokens=output_tokens, cost_usd=cost_usd,
                latency_ms=latency_ms,
            )
        summary.input_tokens += input_tokens
        summary.output_tokens += output_tokens
        summary.cost_usd += cost_usd
        summary.latency_ms += latency_ms
        if error:
            summary.errors += 1
            summary.error_names[str(name or etype)] += 1
    return summary


def load_trace(path: str | Path) -> Summary:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise TraceError(f"cannot read {path}: {exc}") from exc

    stripped = text.strip()
    if stripped.startswith(("{", "[")):
        try:
            document = json.loads(stripped)
        except json.JSONDecodeError:
            document = None
        if document is not None:
            spans = _extract_spans(document)
            if spans is not None:
                return summarise(spans)
            if isinstance(document, dict):
                return summarise([document])

    events: list[dict[str, Any]] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise TraceError(f"{path}:{lineno}: invalid JSON: {exc.msg}") from exc
    return summarise(events)


# ---------------------------------------------------------------------------
# Baseline directories: compare against a distribution, not one lucky run
# ---------------------------------------------------------------------------

BASELINE_SUFFIXES = {".jsonl", ".json", ".ndjson"}
BASELINE_METRICS = ("events", "total_tokens", "cost_usd", "latency_ms", "errors")


def _percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile; ``values`` must be non-empty."""
    ordered = sorted(values)
    rank = max(1, -(-len(ordered) * int(pct) // 100))  # ceil(n*pct/100)
    return ordered[min(rank, len(ordered)) - 1]


@dataclass
class Baseline:
    """Distribution of a metric across several baseline runs.

    ``representative`` is the run whose cost is the (lower) median; it
    supplies the breakdowns and tool sequence for the report, while
    gating uses the median/p95 of each metric so one noisy baseline
    run neither hides nor invents a regression.
    """

    runs: int
    representative: Summary
    stats: dict[str, dict[str, float]]  # metric -> median/p95/min/max

    def to_dict(self) -> dict[str, Any]:
        return {"runs": self.runs, "metrics": self.stats}


def load_baseline(path: str | Path) -> Baseline:
    """Load a baseline trace file, or a directory of baseline runs.

    A directory is scanned (non-recursively, sorted by name) for
    ``.jsonl``/``.json``/``.ndjson`` files; each file is one run.
    """
    root = Path(path)
    if root.is_dir():
        files = sorted(
            p for p in root.iterdir()
            if p.is_file() and p.suffix.lower() in BASELINE_SUFFIXES
        )
        if not files:
            raise TraceError(
                f"no baseline traces ({', '.join(sorted(BASELINE_SUFFIXES))}) "
                f"found in directory {path}"
            )
        summaries = [load_trace(p) for p in files]
    else:
        summaries = [load_trace(root)]

    stats: dict[str, dict[str, float]] = {}
    for metric in BASELINE_METRICS:
        values = [float(getattr(s, metric)) for s in summaries]
        stats[metric] = {
            "median": float(statistics.median(values)),
            "p95": float(_percentile(values, 95)),
            "min": min(values),
            "max": max(values),
        }
    by_cost = sorted(summaries, key=lambda s: s.cost_usd)
    representative = by_cost[(len(by_cost) - 1) // 2]
    return Baseline(runs=len(summaries), representative=representative, stats=stats)


def _pct(before: float, after: float) -> float | None:
    if before == 0:
        return None if after == 0 else float("inf")
    return (after - before) / before * 100.0


def _breakdown(before: dict[str, GroupStats],
               after: dict[str, GroupStats]) -> list[dict[str, Any]]:
    """Per-group before/after/delta rows, biggest cost change first."""
    rows: list[dict[str, Any]] = []
    for name in sorted(set(before) | set(after)):
        b = before.get(name, GroupStats())
        a = after.get(name, GroupStats())
        rows.append({
            "name": name,
            "before": b.to_dict() if name in before else None,
            "after": a.to_dict() if name in after else None,
            "delta": {
                "calls": a.calls - b.calls,
                "errors": a.errors - b.errors,
                "total_tokens": a.total_tokens - b.total_tokens,
                "cost_usd": a.cost_usd - b.cost_usd,
                "latency_ms": a.latency_ms - b.latency_ms,
            },
        })
    rows.sort(key=lambda r: (-abs(r["delta"]["cost_usd"]),
                             -abs(r["delta"]["latency_ms"]),
                             r["name"]))
    return rows


@dataclass
class Diff:
    before: Summary
    after: Summary
    regressions: list[str] = field(default_factory=list)
    baseline: Baseline | None = None

    def to_dict(self) -> dict[str, Any]:
        b, a = self.before, self.after
        return {
            "before": b.to_dict(),
            "after": a.to_dict(),
            "baseline": self.baseline.to_dict() if self.baseline else None,
            "delta": {
                "events": a.events - b.events,
                "total_tokens": a.total_tokens - b.total_tokens,
                "total_tokens_pct": _pct(b.total_tokens, a.total_tokens),
                "cost_usd": a.cost_usd - b.cost_usd,
                "cost_usd_pct": _pct(b.cost_usd, a.cost_usd),
                "latency_ms": a.latency_ms - b.latency_ms,
                "latency_ms_pct": _pct(b.latency_ms, a.latency_ms),
                "errors": a.errors - b.errors,
            },
            "tools_added": sorted(set(a.by_tool) - set(b.by_tool)),
            "tools_removed": sorted(set(b.by_tool) - set(a.by_tool)),
            "tool_breakdown": _breakdown(b.tool_stats, a.tool_stats),
            "model_breakdown": _breakdown(b.model_stats, a.model_stats),
            "sequence_diff": list(
                difflib.unified_diff(
                    b.tool_sequence, a.tool_sequence,
                    fromfile="before", tofile="after", lineterm="",
                )
            ),
            "regressions": list(self.regressions),
        }


def diff_summaries(
    before: Summary,
    after: Summary,
    *,
    max_cost_increase_pct: float | None = None,
    max_latency_increase_pct: float | None = None,
    max_token_increase_pct: float | None = None,
    allow_new_errors: bool = False,
    baseline: Baseline | None = None,
) -> Diff:
    """Gate ``after`` against ``before`` (or a baseline distribution).

    With a multi-run ``baseline``, each metric is compared with the
    baseline median, but a value at or below the baseline p95 is
    within observed run-to-run variation and never regresses; errors
    likewise only regress above the baseline p95 error count.
    """
    diff = Diff(before=before, after=after, baseline=baseline)
    multi = baseline is not None and baseline.runs > 1

    def reference(metric: str, fallback: float) -> tuple[float, float | None]:
        if multi:
            stats = baseline.stats[metric]  # type: ignore[union-attr]
            return stats["median"], stats["p95"]
        return fallback, None

    checks = [
        ("cost", "cost_usd", before.cost_usd, after.cost_usd, max_cost_increase_pct),
        ("latency", "latency_ms", before.latency_ms, after.latency_ms,
         max_latency_increase_pct),
        ("tokens", "total_tokens", before.total_tokens, after.total_tokens,
         max_token_increase_pct),
    ]
    for label, metric, fallback, new, limit in checks:
        if limit is None:
            continue
        old, p95 = reference(metric, fallback)
        if p95 is not None and new <= p95:
            continue
        pct = _pct(old, new)
        if pct is not None and pct > limit:
            shown = "inf" if pct == float("inf") else f"{pct:.1f}"
            suffix = f" (baseline median, p95 {p95:g})" if p95 is not None else ""
            diff.regressions.append(
                f"{label} increased {shown}% (limit {limit:.1f}%): "
                f"{old:g} -> {new:g}{suffix}"
            )
    error_ref, error_p95 = reference("errors", float(before.errors))
    error_limit = error_p95 if error_p95 is not None else error_ref
    if not allow_new_errors and after.errors > error_limit:
        diff.regressions.append(
            f"errors increased: {error_limit:g} -> {after.errors} "
            f"({dict(sorted(after.error_names.items()))})"
            + (" (baseline p95)" if error_p95 is not None else "")
        )
    return diff
