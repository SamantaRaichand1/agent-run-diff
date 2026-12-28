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
"""

from __future__ import annotations

import difflib
import json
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
    return 0.0


def _is_error(event: dict[str, Any]) -> bool:
    if event.get("error"):
        return True
    return str(event.get("status", "")).lower() in {"error", "failed", "failure"}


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
            "tool_sequence": list(self.tool_sequence),
        }


def summarise(events: Iterable[dict[str, Any]]) -> Summary:
    summary = Summary()
    for event in events:
        summary.events += 1
        if summary.events > MAX_EVENTS:
            raise TraceError(f"trace exceeds {MAX_EVENTS} events")
        if not isinstance(event, dict):
            raise TraceError(f"event {summary.events} is not a JSON object")
        etype = str(event.get("type") or "event")
        name = event.get("name") or event.get("tool") or event.get("tool_name")
        summary.by_type[etype] += 1
        if name:
            summary.by_tool[str(name)] += 1
            if "tool" in etype or event.get("tool") or event.get("tool_name"):
                summary.tool_sequence.append(str(name))
        if event.get("model"):
            summary.by_model[str(event["model"])] += 1
        summary.input_tokens += _num(event, "input_tokens", "prompt_tokens")
        summary.output_tokens += _num(event, "output_tokens", "completion_tokens")
        summary.cost_usd += _num(event, "cost_usd", "cost")
        summary.latency_ms += _num(event, "latency_ms", "duration_ms")
        if _is_error(event):
            summary.errors += 1
            summary.error_names[str(name or etype)] += 1
    return summary


def load_trace(path: str | Path) -> Summary:
    events: list[dict[str, Any]] = []
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise TraceError(f"cannot read {path}: {exc}") from exc
    for lineno, line in enumerate(lines, 1):
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise TraceError(f"{path}:{lineno}: invalid JSON: {exc.msg}") from exc
    return summarise(events)


def _pct(before: float, after: float) -> float | None:
    if before == 0:
        return None if after == 0 else float("inf")
    return (after - before) / before * 100.0


@dataclass
class Diff:
    before: Summary
    after: Summary
    regressions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        b, a = self.before, self.after
        return {
            "before": b.to_dict(),
            "after": a.to_dict(),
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
) -> Diff:
    diff = Diff(before=before, after=after)
    checks = [
        ("cost", before.cost_usd, after.cost_usd, max_cost_increase_pct),
        ("latency", before.latency_ms, after.latency_ms, max_latency_increase_pct),
        ("tokens", before.total_tokens, after.total_tokens, max_token_increase_pct),
    ]
    for label, old, new, limit in checks:
        if limit is None:
            continue
        pct = _pct(old, new)
        if pct is not None and pct > limit:
            shown = "inf" if pct == float("inf") else f"{pct:.1f}"
            diff.regressions.append(
                f"{label} increased {shown}% (limit {limit:.1f}%): {old:g} -> {new:g}"
            )
    if not allow_new_errors and after.errors > before.errors:
        diff.regressions.append(
            f"errors increased: {before.errors} -> {after.errors} "
            f"({dict(sorted(after.error_names.items()))})"
        )
    return diff
