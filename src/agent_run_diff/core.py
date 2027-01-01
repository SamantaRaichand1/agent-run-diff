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

Prompt attribution: tag events with ``prompt_version`` (aliases
``template_version``, ``prompt_template_version``) and optionally
``prompt_name`` (aliases ``template_name``, ``prompt_template``);
the diff then breaks cost/tokens/latency/errors down per prompt
version (``name@version`` when both are present), so a template
change that quietly doubled spend is visible even when the total
gate stays green. Every breakdown row (tool/model/prompt) also
carries its share of the run's total cost before and after.
Prompts are also gated by *name* across versions (see
``diff_summaries``): ``support@v2`` -> ``support@v3`` is one prompt
whose cost/latency/token increase must stay within the same limits
as the whole run, so tag ``prompt_name`` — version-only tags cannot
be matched across a version bump and are reported, not gated.

Eval suites: tag every event of a case with ``case_id`` (aliases
``case``, ``test_case``, ``example_id``, ``eval_case``) and, on any
event of the case, its outcome — ``passed``/``success`` boolean,
``status`` of "passed"/"failed", and/or a numeric ``score``. The
diff then reports per case, and a case that flips pass -> fail,
drops in score, gains errors, disappears, or crosses the same
cost/latency/token limits as the whole run counts as a regression
even when the totals stay within limits.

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
import itertools
import json
import math
import statistics
from collections import Counter
from collections.abc import Callable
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

    for key in ("gen_ai.eval.case_id", "eval.case_id", "case.id",
                "test.case.id", "gen_ai.eval.example_id"):
        if attrs.get(key) is not None:
            out["case_id"] = str(attrs[key])
            break
    for dest, keys in (
        ("prompt_name", ("gen_ai.prompt.name", "prompt.name",
                         "prompt.template.name", "llm.prompt_template.name")),
        ("prompt_version", ("gen_ai.prompt.version", "prompt.version",
                            "prompt.template.version",
                            "llm.prompt_template.version")),
    ):
        for key in keys:
            if attrs.get(key) is not None:
                out[dest] = attrs[key]
                break
    for dest, keys in (("passed", ("gen_ai.eval.passed", "eval.passed")),
                       ("score", ("gen_ai.eval.score", "eval.score"))):
        for key in keys:
            if attrs.get(key) is not None:
                out[dest] = attrs[key]
                break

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
class CaseStats(GroupStats):
    """Aggregated metrics plus outcome for one eval case.

    ``calls`` counts the case's events. ``passed`` is False if any
    event of the case reports failure, True if any reports success
    and none failure, else None. ``score`` is the last numeric score
    reported for the case (harnesses usually emit one verdict event).
    """

    passed: bool | None = None
    score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        data["events"] = self.calls
        data["passed"] = self.passed
        data["score"] = self.score
        return data


_PROMPT_NAME_KEYS = ("prompt_name", "template_name", "prompt_template")
_PROMPT_VERSION_KEYS = ("prompt_version", "template_version",
                        "prompt_template_version")


def _prompt_key(event: dict[str, Any]) -> str | None:
    """Attribution key for an event's prompt/template version.

    ``name@version`` when both are tagged, the bare version or name
    when only one is, else ``None`` (event is unattributed). Numeric
    versions are accepted; blank strings are not.
    """
    def pick(keys: tuple[str, ...]) -> str | None:
        for key in keys:
            value = event.get(key)
            if isinstance(value, (str, int, float)) \
                    and not isinstance(value, bool):
                text = str(value).strip()
                if text:
                    return text
        return None

    name = pick(_PROMPT_NAME_KEYS)
    version = pick(_PROMPT_VERSION_KEYS)
    if name and version:
        return name if name.endswith(f"@{version}") else f"{name}@{version}"
    return name or version


_CASE_KEYS = ("case_id", "case", "test_case", "example_id", "eval_case")


def _case_id(event: dict[str, Any]) -> str | None:
    for key in _CASE_KEYS:
        value = event.get(key)
        if isinstance(value, (str, int)) and not isinstance(value, bool):
            text = str(value).strip()
            if text:
                return text
    return None


def _case_outcome(event: dict[str, Any]) -> tuple[bool | None, float | None]:
    passed: bool | None = None
    for key in ("passed", "success"):
        value = event.get(key)
        if isinstance(value, bool):
            passed = value
            break
        if isinstance(value, str) and value.lower() in {"true", "false"}:
            passed = value.lower() == "true"
            break
    if passed is None:
        status = str(event.get("status", "")).lower()
        if status in {"pass", "passed", "success", "succeeded"}:
            passed = True
        elif status in {"fail", "failed", "failure"}:
            passed = False
    score = event.get("score")
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        score = None
    return passed, (float(score) if score is not None else None)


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
    prompt_stats: dict[str, GroupStats] = field(default_factory=dict)
    case_stats: dict[str, CaseStats] = field(default_factory=dict)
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
            "prompt_stats": {k: self.prompt_stats[k].to_dict()
                             for k in sorted(self.prompt_stats)},
            "case_stats": {k: self.case_stats[k].to_dict()
                           for k in sorted(self.case_stats)},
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
        prompt_key = _prompt_key(event)
        if prompt_key is not None:
            summary.prompt_stats.setdefault(prompt_key, GroupStats()).add(
                error=error, input_tokens=input_tokens,
                output_tokens=output_tokens, cost_usd=cost_usd,
                latency_ms=latency_ms,
            )
        case_id = _case_id(event)
        if case_id is not None:
            case = summary.case_stats.setdefault(case_id, CaseStats())
            case.add(error=error, input_tokens=input_tokens,
                     output_tokens=output_tokens, cost_usd=cost_usd,
                     latency_ms=latency_ms)
            passed, score = _case_outcome(event)
            if passed is False:
                case.passed = False
            elif passed is True and case.passed is not False:
                case.passed = True
            if score is not None:
                case.score = score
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
# Run directories: compare distributions, not one lucky/unlucky run.
# Either side (baseline "before", candidate "after") may be a directory
# of runs; gating then uses that side's per-metric median, outlier runs
# warn instead of failing, and two directories get a Mann-Whitney U
# two-sample significance test plus per-case pass-rates.
# ---------------------------------------------------------------------------

BASELINE_SUFFIXES = {".jsonl", ".json", ".ndjson"}
BASELINE_METRICS = ("events", "total_tokens", "cost_usd", "latency_ms", "errors")


def _percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile; ``values`` must be non-empty."""
    ordered = sorted(values)
    rank = max(1, -(-len(ordered) * int(pct) // 100))  # ceil(n*pct/100)
    return ordered[min(rank, len(ordered)) - 1]


def _u_statistic(baseline: list[float], candidate: list[float]) -> float:
    """Mann-Whitney U: pairs where candidate > baseline, ties count half."""
    return sum(
        1.0 if c > b else 0.5 if c == b else 0.0
        for c in candidate for b in baseline
    )


def mann_whitney_p(baseline: list[float], candidate: list[float]) -> float | None:
    """One-sided Mann-Whitney U p-value for candidate > baseline.

    Exact by enumerating every split of the pooled values into
    baseline/candidate groups when there are at most 200,000 splits
    (ties handled by the half-count in U itself); otherwise the
    normal approximation with tie and continuity corrections. No
    distributional assumption either way. ``None`` if either side
    is empty.
    """
    n, m = len(baseline), len(candidate)
    if not n or not m:
        return None
    observed = _u_statistic(baseline, candidate)
    pooled = baseline + candidate
    splits = math.comb(n + m, m)
    if splits <= 200_000:
        # U from the candidate rank sum (average ranks for ties):
        # U = rank_sum - m(m+1)/2, so each split is just a sum.
        order = sorted(range(n + m), key=lambda i: pooled[i])
        ranks = [0.0] * (n + m)
        i = 0
        while i < n + m:
            j = i
            while j + 1 < n + m and pooled[order[j + 1]] == pooled[order[i]]:
                j += 1
            for k in range(i, j + 1):
                ranks[order[k]] = (i + j) / 2.0 + 1.0
            i = j + 1
        offset = m * (m + 1) / 2.0
        extreme = sum(
            1 for idx in itertools.combinations(range(n + m), m)
            if sum(ranks[i] for i in idx) - offset >= observed - 1e-9
        )
        return extreme / splits
    mean_u = n * m / 2.0
    tie_term = sum(t ** 3 - t for t in Counter(pooled).values())
    variance = n * m / 12.0 * ((n + m + 1)
                               - tie_term / ((n + m) * (n + m - 1)))
    if variance <= 0:
        return 1.0 if observed <= mean_u else 0.0
    z = (observed - mean_u - 0.5) / math.sqrt(variance)
    return 0.5 * math.erfc(z / math.sqrt(2.0))


@dataclass
class Baseline:
    """Distribution of a metric across several runs of one side.

    ``representative`` is the run whose cost is the (lower) median; it
    supplies the breakdowns and tool sequence for the report, while
    gating uses the median/p95 of each metric so one noisy run
    neither hides nor invents a regression. ``values`` keeps the raw
    per-run metric values for significance calculations and
    ``summaries`` every run, for per-case pass-rates.
    """

    runs: int
    representative: Summary
    stats: dict[str, dict[str, float]]  # metric -> median/p95/min/max/mean/stdev
    values: dict[str, list[float]] = field(default_factory=dict)
    summaries: list[Summary] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"runs": self.runs, "metrics": self.stats}

    def significance(self, metric: str, candidate: float,
                     candidate_values: list[float] | None = None,
                     ) -> dict[str, Any]:
        """How unusual ``candidate`` is against this baseline metric.

        ``empirical_p`` is the one-sided rank p-value
        ``(1 + #{baseline >= candidate}) / (n + 1)``: the probability,
        under exchangeability with the baseline runs, of a run at
        least this large. It needs no distributional assumption, but
        its floor is ``1 / (n + 1)`` — with 9 baseline runs it can
        never go below 0.1, however extreme the candidate; it is
        ``None`` for a single baseline run. ``z_score`` (against
        mean/sample-stdev) is reported for scale only and is ``None``
        when the baseline has no spread. When the candidate is itself
        several runs, ``mann_whitney_p`` is the proper two-sample
        test of candidate > baseline (see :func:`mann_whitney_p`) and
        ``candidate`` should be the candidate median.
        """
        values = self.values.get(metric, [])
        stats = self.stats[metric]
        n = len(values)
        at_least = sum(1 for v in values if v >= candidate)
        stdev = stats["stdev"]
        result: dict[str, Any] = {
            "runs": n,
            "candidate": candidate,
            "median": stats["median"],
            "p95": stats["p95"],
            "mean": stats["mean"],
            "stdev": stdev,
            "z_score": ((candidate - stats["mean"]) / stdev
                        if stdev > 0 else None),
            "empirical_p": (1 + at_least) / (n + 1) if n > 1 else None,
            "percentile_rank": (100.0 * sum(1 for v in values if v <= candidate) / n
                                if n else None),
        }
        if candidate_values and len(candidate_values) > 1:
            result["candidate_runs"] = len(candidate_values)
            result["candidate_median"] = float(
                statistics.median(candidate_values))
            result["mann_whitney_p"] = mann_whitney_p(values, candidate_values)
        return result


def load_run_set(path: str | Path, label: str = "baseline") -> Baseline:
    """Load a trace file, or a directory of runs, for one side.

    A directory is scanned (non-recursively, sorted by name) for
    ``.jsonl``/``.json``/``.ndjson`` files; each file is one run.
    ``label`` ("baseline"/"candidate") only names the side in errors.
    """
    root = Path(path)
    if root.is_dir():
        files = sorted(
            p for p in root.iterdir()
            if p.is_file() and p.suffix.lower() in BASELINE_SUFFIXES
        )
        if not files:
            raise TraceError(
                f"no {label} traces ({', '.join(sorted(BASELINE_SUFFIXES))}) "
                f"found in directory {path}"
            )
        summaries = [load_trace(p) for p in files]
    else:
        summaries = [load_trace(root)]

    stats: dict[str, dict[str, float]] = {}
    all_values: dict[str, list[float]] = {}
    for metric in BASELINE_METRICS:
        values = [float(getattr(s, metric)) for s in summaries]
        all_values[metric] = values
        stats[metric] = {
            "median": float(statistics.median(values)),
            "p95": float(_percentile(values, 95)),
            "min": min(values),
            "max": max(values),
            "mean": float(statistics.fmean(values)),
            "stdev": float(statistics.stdev(values)) if len(values) > 1 else 0.0,
        }
    by_cost = sorted(summaries, key=lambda s: s.cost_usd)
    representative = by_cost[(len(by_cost) - 1) // 2]
    return Baseline(runs=len(summaries), representative=representative,
                    stats=stats, values=all_values, summaries=summaries)


def load_baseline(path: str | Path) -> Baseline:
    """Load the baseline ("before") trace file or directory of runs."""
    return load_run_set(path, "baseline")


def load_candidate(path: str | Path) -> Baseline:
    """Load the candidate ("after") trace file or directory of runs."""
    return load_run_set(path, "candidate")


def _pct(before: float, after: float) -> float | None:
    if before == 0:
        return None if after == 0 else float("inf")
    return (after - before) / before * 100.0


def _breakdown(before: dict[str, GroupStats],
               after: dict[str, GroupStats],
               before_total_cost: float = 0.0,
               after_total_cost: float = 0.0) -> list[dict[str, Any]]:
    """Per-group before/after/delta rows, biggest cost change first.

    ``cost_share_before_pct`` / ``cost_share_after_pct`` attribute the
    run's total cost to each group (``None`` when that side's total
    cost is zero, so shares are undefined rather than 0%).
    """
    rows: list[dict[str, Any]] = []
    for name in sorted(set(before) | set(after)):
        b = before.get(name, GroupStats())
        a = after.get(name, GroupStats())
        rows.append({
            "name": name,
            "before": b.to_dict() if name in before else None,
            "after": a.to_dict() if name in after else None,
            "cost_share_before_pct": (
                b.cost_usd / before_total_cost * 100.0
                if before_total_cost else None),
            "cost_share_after_pct": (
                a.cost_usd / after_total_cost * 100.0
                if after_total_cost else None),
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


def _case_breakdown(
    before: dict[str, CaseStats],
    after: dict[str, CaseStats],
    *,
    max_cost_increase_pct: float | None,
    max_latency_increase_pct: float | None,
    max_token_increase_pct: float | None,
    allow_new_errors: bool,
    score_drop_tolerance: float,
) -> list[dict[str, Any]]:
    """Per-case before/after rows with that case's regressions.

    Sorted regressed-first, then by absolute cost change, so the
    cases that broke a green total surface at the top.
    """
    rows: list[dict[str, Any]] = []
    for name in sorted(set(before) | set(after)):
        b = before.get(name)
        a = after.get(name)
        problems: list[str] = []
        if b is not None and a is None:
            problems.append("case missing in candidate run")
        elif b is not None and a is not None:
            if b.passed is True and a.passed is False:
                problems.append("passed -> failed")
            if b.score is not None and a.score is not None:
                drop = b.score - a.score
                if drop > score_drop_tolerance:
                    problems.append(
                        f"score dropped {b.score:g} -> {a.score:g}")
            if not allow_new_errors and a.errors > b.errors:
                problems.append(f"errors increased: {b.errors} -> {a.errors}")
            for label, old, new, limit in (
                ("cost", b.cost_usd, a.cost_usd, max_cost_increase_pct),
                ("latency", b.latency_ms, a.latency_ms,
                 max_latency_increase_pct),
                ("tokens", b.total_tokens, a.total_tokens,
                 max_token_increase_pct),
            ):
                if limit is None:
                    continue
                pct = _pct(old, new)
                if pct is not None and pct > limit:
                    shown = "inf" if pct == float("inf") else f"{pct:.1f}"
                    problems.append(
                        f"{label} increased {shown}% "
                        f"(limit {limit:.1f}%): {old:g} -> {new:g}")
        zero = CaseStats()
        bb, aa = b or zero, a or zero
        rows.append({
            "name": name,
            "status": ("removed" if a is None else
                       "added" if b is None else "present"),
            "before": b.to_dict() if b is not None else None,
            "after": a.to_dict() if a is not None else None,
            "delta": {
                "events": aa.calls - bb.calls,
                "errors": aa.errors - bb.errors,
                "total_tokens": aa.total_tokens - bb.total_tokens,
                "cost_usd": aa.cost_usd - bb.cost_usd,
                "latency_ms": aa.latency_ms - bb.latency_ms,
                "score": (a.score - b.score)
                         if b is not None and a is not None
                         and b.score is not None and a.score is not None
                         else None,
            },
            "regressions": problems,
        })
    rows.sort(key=lambda r: (not r["regressions"],
                             -abs(r["delta"]["cost_usd"]),
                             -abs(r["delta"]["latency_ms"]),
                             r["name"]))
    return rows


def _prompt_name_groups(
    stats: dict[str, GroupStats],
) -> dict[str, tuple[GroupStats, list[str]]]:
    """Aggregate ``name@version`` prompt stats by prompt name.

    Returns name -> (merged stats, sorted version keys present).
    A bare key with no ``@`` is its own group, so a name-only tag
    (``faq``) gates against itself, while version-only tags
    (``v2`` -> ``v3``) land in different groups and never gate —
    there is no name to match them by.
    """
    groups: dict[str, tuple[GroupStats, list[str]]] = {}
    for key in sorted(stats):
        name, sep, version = key.rpartition("@")
        if not sep or not name or not version:
            name = key
        merged, keys = groups.setdefault(name, (GroupStats(), []))
        src = stats[key]
        merged.calls += src.calls
        merged.errors += src.errors
        merged.input_tokens += src.input_tokens
        merged.output_tokens += src.output_tokens
        merged.cost_usd += src.cost_usd
        merged.latency_ms += src.latency_ms
        keys.append(key)
    return groups


def _prompt_name_stats(summary: "Summary") -> dict[str, GroupStats]:
    """Prompt stats merged by name for one run (gate-row keys)."""
    return {name: stats for name, (stats, _keys)
            in _prompt_name_groups(summary.prompt_stats).items()}


def _prompt_gate_breakdown(
    before: dict[str, GroupStats],
    after: dict[str, GroupStats],
    *,
    max_cost_increase_pct: float | None,
    max_latency_increase_pct: float | None,
    max_token_increase_pct: float | None,
    allow_new_errors: bool,
    baseline: "Baseline | None" = None,
    candidate: "Baseline | None" = None,
    significance_alpha: float | None = None,
) -> list[dict[str, Any]]:
    """Per-prompt-name before/after rows with that prompt's regressions.

    Gating is by name across versions, so a template bump that
    multiplies one prompt's spend fails even when another prompt
    got cheaper and the total is green. A prompt name present on
    only one side (added/removed/renamed) is reported but never
    regresses. Sorted regressed-first, then by absolute cost change.

    With run directories the gate is distribution-aware exactly
    as for tools/models: the reference is the prompt name's
    median across baseline runs (versions merged per run), a
    candidate value at or below its p95 never regresses, the
    gated candidate value is its median, and
    ``significance_alpha`` downgrades insignificant metric
    regressions to the row's ``warnings`` (new errors never).
    Rows gain the same distribution fields as tool/model rows.
    """
    def values(run_set, name, metric):
        if run_set is None or run_set.runs <= 1:
            return None
        return [float(getattr(
                    _prompt_name_stats(summary).get(name, GroupStats()),
                    metric))
                for summary in run_set.summaries]

    before_groups = _prompt_name_groups(before)
    after_groups = _prompt_name_groups(after)
    rows: list[dict[str, Any]] = []
    for name in sorted(set(before_groups) | set(after_groups)):
        b_entry = before_groups.get(name)
        a_entry = after_groups.get(name)
        b = b_entry[0] if b_entry else None
        a = a_entry[0] if a_entry else None
        keys_before = b_entry[1] if b_entry else []
        keys_after = a_entry[1] if a_entry else []
        problems: list[str] = []
        row_warnings: list[str] = []
        if b is not None and a is not None:
            transition = (
                f" ({', '.join(keys_before)} -> {', '.join(keys_after)})"
                if keys_before != keys_after else "")

            def reference(metric, fallback):
                vals = values(baseline, name, metric)
                if vals is None:
                    return fallback, None
                return float(statistics.median(vals)), float(
                    _percentile(vals, 95))

            def gated(metric, fallback):
                vals = values(candidate, name, metric)
                if vals is None:
                    return fallback
                return float(statistics.median(vals))

            error_ref, error_p95 = reference("errors", float(b.errors))
            error_limit = error_p95 if error_p95 is not None else error_ref
            new_errors = gated("errors", float(a.errors))
            if not allow_new_errors and new_errors > error_limit:
                problems.append(
                    f"errors increased: {error_limit:g} -> {new_errors:g}"
                    + (" (baseline p95)" if error_p95 is not None else "")
                    + transition)
            for label, metric, old_fb, new_fb, limit in (
                ("cost", "cost_usd", b.cost_usd, a.cost_usd,
                 max_cost_increase_pct),
                ("latency", "latency_ms", b.latency_ms, a.latency_ms,
                 max_latency_increase_pct),
                ("tokens", "total_tokens", float(b.total_tokens),
                 float(a.total_tokens), max_token_increase_pct),
            ):
                if limit is None:
                    continue
                old, p95 = reference(metric, old_fb)
                new = gated(metric, new_fb)
                if p95 is not None and new <= p95:
                    continue
                pct = _pct(old, new)
                if pct is not None and pct > limit:
                    shown = "inf" if pct == float("inf") else f"{pct:.1f}"
                    suffix = (f" (baseline median, p95 {p95:g})"
                              if p95 is not None else "")
                    message = (
                        f"{label} increased {shown}% "
                        f"(limit {limit:.1f}%): {old:g} -> {new:g}"
                        f"{suffix}{transition}")
                    p_value = None
                    p_kind = "empirical"
                    if significance_alpha is not None:
                        base_vals = values(baseline, name, metric)
                        cand_vals = values(candidate, name, metric)
                        if base_vals is not None and cand_vals is not None:
                            p_value = mann_whitney_p(base_vals, cand_vals)
                            p_kind = "Mann-Whitney"
                        elif base_vals is not None:
                            p_value = ((1 + sum(1 for v in base_vals
                                                if v >= new))
                                       / (len(base_vals) + 1))
                    if (p_value is not None
                            and p_value > significance_alpha):
                        row_warnings.append(
                            f"{message} — not significant at alpha "
                            f"{significance_alpha:g} ({p_kind} "
                            f"p={p_value:.3f})")
                    else:
                        if p_value is not None:
                            message += (f" ({p_kind} p={p_value:.3f} "
                                        f"<= alpha "
                                        f"{significance_alpha:g})")
                        problems.append(message)
        zero = GroupStats()
        bb, aa = b or zero, a or zero
        rows.append({
            "name": name,
            "status": ("removed" if a is None else
                       "added" if b is None else "present"),
            "keys_before": keys_before,
            "keys_after": keys_after,
            "before": b.to_dict() if b is not None else None,
            "after": a.to_dict() if a is not None else None,
            "delta": {
                "calls": aa.calls - bb.calls,
                "errors": aa.errors - bb.errors,
                "total_tokens": aa.total_tokens - bb.total_tokens,
                "cost_usd": aa.cost_usd - bb.cost_usd,
                "latency_ms": aa.latency_ms - bb.latency_ms,
            },
            "regressions": problems,
            "warnings": row_warnings,
        })
    rows.sort(key=lambda r: (not r["regressions"],
                             -abs(r["delta"]["cost_usd"]),
                             -abs(r["delta"]["latency_ms"]),
                             r["name"]))
    return _attach_group_distributions(
        rows, baseline, candidate, run_stats=_prompt_name_stats)


def _attach_group_distributions(
    rows: list[dict[str, Any]],
    baseline: "Baseline | None",
    candidate: "Baseline | None",
    stats_attr: str | None = None,
    run_stats=None,
) -> list[dict[str, Any]]:
    """Add per-group run distributions to breakdown/gate rows.

    When either side is a directory of runs, each row gains
    ``before_cost``/``after_cost``, ``before_latency``/
    ``after_latency``, ``before_tokens``/``after_tokens`` and
    ``before_errors``/``after_errors`` (runs/median/p95/mean/min/max),
    the median deltas, and one-sided Mann-Whitney p-values for an
    increase — the same fields per-case rows carry, so consumers
    read one shape. Unlike cases, a group absent from a run
    counts as zero for that run: not calling a tool *is* a zero
    cost/latency/token/error observation for it, and that is how
    the per-group gate already reads the runs. A side that is a
    single run gets ``None`` distributions (no invented spread).
    Reporting only — gating already used these medians/p95s.

    Groups are read from ``summary.<stats_attr>``, or from
    ``run_stats(summary)`` when the row key is an aggregation
    (prompt names merged across versions).
    """
    multi = ((baseline is not None and baseline.runs > 1)
             or (candidate is not None and candidate.runs > 1))
    if not multi:
        return rows

    def stats_for(summary):
        if run_stats is not None:
            return run_stats(summary)
        return getattr(summary, stats_attr)

    def run_values(run_set, name, metric):
        if run_set is None or run_set.runs <= 1:
            return []
        return [float(getattr(
                    stats_for(summary).get(name, GroupStats()),
                    metric))
                for summary in run_set.summaries]

    for row in rows:
        for label, metric, stem, delta_field in (
            ("cost", "cost_usd", "cost", "median_cost_delta_usd"),
            ("latency", "latency_ms", "latency",
             "median_latency_delta_ms"),
            ("tokens", "total_tokens", "token", "median_token_delta"),
            ("errors", "errors", "error", "median_error_delta"),
        ):
            b_values = run_values(baseline, row["name"], metric)
            a_values = run_values(candidate, row["name"], metric)
            b_dist = _metric_distribution(b_values)
            a_dist = _metric_distribution(a_values)
            row[f"before_{label}"] = b_dist
            row[f"after_{label}"] = a_dist
            row[f"{stem}_mann_whitney_p"] = mann_whitney_p(
                b_values, a_values)
            if b_dist and a_dist:
                row[delta_field] = a_dist["median"] - b_dist["median"]
                row[f"median_{stem}_delta_pct"] = _pct(
                    b_dist["median"], a_dist["median"])
    return rows


def _group_gate_breakdown(
    before: dict[str, GroupStats],
    after: dict[str, GroupStats],
    stats_attr: str,
    *,
    max_cost_increase_pct: float | None,
    max_latency_increase_pct: float | None,
    max_token_increase_pct: float | None,
    allow_new_errors: bool,
    baseline: "Baseline | None" = None,
    candidate: "Baseline | None" = None,
    significance_alpha: float | None = None,
) -> list[dict[str, Any]]:
    """Per-group (tool/model) before/after rows with regressions.

    A group present on both sides is gated on the same percentage
    limits and new errors as the whole run, so one group's blowup
    (a search tool suddenly called 10x, a model quietly serving
    10x the traffic) fails even when another group got cheaper
    and the total is green. Groups present on only one side
    (added/removed) are reported but never regress — adopting or
    dropping a tool/model is a deliberate change, and its cost
    already counts in the totals. ``stats_attr`` names the
    Summary dict the groups came from (``tool_stats`` /
    ``model_stats``) so multi-run distributions read the same
    grouping.

    With a multi-run baseline the reference is that group's
    median across baseline runs and a value at or below its p95
    never regresses (errors likewise only above the p95 error
    count), exactly as for the totals; with a multi-run candidate
    the gated value is that group's candidate median. A group
    absent from a run counts as zero for that run. Rows still
    show the representative runs' stats. Sorted regressed-first,
    then by absolute cost change.

    With ``significance_alpha`` set, a metric regression whose
    p-value against the baseline runs (Mann-Whitney when the
    candidate is multi-run, else empirical rank) exceeds alpha
    is downgraded to the row's ``warnings`` instead, exactly as
    for the totals — otherwise tagging a model would silently
    bypass the significance gate. New errors are never
    downgraded.
    """
    def values(run_set, name, metric):
        if run_set is None or run_set.runs <= 1:
            return None
        return [float(getattr(getattr(summary, stats_attr).get(name, GroupStats()),
                              metric))
                for summary in run_set.summaries]

    rows: list[dict[str, Any]] = []
    for name in sorted(set(before) | set(after)):
        b = before.get(name)
        a = after.get(name)
        problems: list[str] = []
        row_warnings: list[str] = []
        if b is not None and a is not None:
            def reference(metric, fallback):
                vals = values(baseline, name, metric)
                if vals is None:
                    return fallback, None
                return float(statistics.median(vals)), float(
                    _percentile(vals, 95))

            def gated(metric, fallback):
                vals = values(candidate, name, metric)
                if vals is None:
                    return fallback
                return float(statistics.median(vals))

            error_ref, error_p95 = reference("errors", float(b.errors))
            error_limit = error_p95 if error_p95 is not None else error_ref
            new_errors = gated("errors", float(a.errors))
            if not allow_new_errors and new_errors > error_limit:
                problems.append(
                    f"errors increased: {error_limit:g} -> {new_errors:g}"
                    + (" (baseline p95)" if error_p95 is not None else ""))
            for label, metric, old_fb, new_fb, limit in (
                ("cost", "cost_usd", b.cost_usd, a.cost_usd,
                 max_cost_increase_pct),
                ("latency", "latency_ms", b.latency_ms, a.latency_ms,
                 max_latency_increase_pct),
                ("tokens", "total_tokens", float(b.total_tokens),
                 float(a.total_tokens), max_token_increase_pct),
            ):
                if limit is None:
                    continue
                old, p95 = reference(metric, old_fb)
                new = gated(metric, new_fb)
                if p95 is not None and new <= p95:
                    continue
                pct = _pct(old, new)
                if pct is not None and pct > limit:
                    shown = "inf" if pct == float("inf") else f"{pct:.1f}"
                    suffix = (f" (baseline median, p95 {p95:g})"
                              if p95 is not None else "")
                    message = (
                        f"{label} increased {shown}% "
                        f"(limit {limit:.1f}%): {old:g} -> {new:g}{suffix}")
                    p_value = None
                    p_kind = "empirical"
                    if significance_alpha is not None:
                        base_vals = values(baseline, name, metric)
                        cand_vals = values(candidate, name, metric)
                        if base_vals is not None and cand_vals is not None:
                            p_value = mann_whitney_p(base_vals, cand_vals)
                            p_kind = "Mann-Whitney"
                        elif base_vals is not None:
                            p_value = ((1 + sum(1 for v in base_vals
                                                if v >= new))
                                       / (len(base_vals) + 1))
                    if (p_value is not None
                            and p_value > significance_alpha):
                        row_warnings.append(
                            f"{message} — not significant at alpha "
                            f"{significance_alpha:g} ({p_kind} "
                            f"p={p_value:.3f})")
                    else:
                        if p_value is not None:
                            message += (f" ({p_kind} p={p_value:.3f} "
                                        f"<= alpha "
                                        f"{significance_alpha:g})")
                        problems.append(message)
        zero = GroupStats()
        bb, aa = b or zero, a or zero
        rows.append({
            "name": name,
            "status": ("removed" if a is None else
                       "added" if b is None else "present"),
            "before": b.to_dict() if b is not None else None,
            "after": a.to_dict() if a is not None else None,
            "delta": {
                "calls": aa.calls - bb.calls,
                "errors": aa.errors - bb.errors,
                "total_tokens": aa.total_tokens - bb.total_tokens,
                "cost_usd": aa.cost_usd - bb.cost_usd,
                "latency_ms": aa.latency_ms - bb.latency_ms,
            },
            "regressions": problems,
            "warnings": row_warnings,
        })
    rows.sort(key=lambda r: (not r["regressions"],
                             -abs(r["delta"]["cost_usd"]),
                             -abs(r["delta"]["latency_ms"]),
                             r["name"]))
    return _attach_group_distributions(rows, baseline, candidate,
                                       stats_attr)


def _case_pass_rates(run_set: Baseline | None) -> dict[str, dict[str, Any]]:
    """Per-case presence/pass counts across every run of one side."""
    rates: dict[str, dict[str, Any]] = {}
    if run_set is None:
        return rates
    for summary in run_set.summaries:
        for name, case in summary.case_stats.items():
            row = rates.setdefault(name, {"runs": run_set.runs, "present": 0,
                                          "passed": 0, "failed": 0})
            row["present"] += 1
            if case.passed is True:
                row["passed"] += 1
            elif case.passed is False:
                row["failed"] += 1
    for row in rates.values():
        decided = row["passed"] + row["failed"]
        row["pass_rate"] = row["passed"] / decided if decided else None
    return rates


def _case_scores(run_set: Baseline | None) -> dict[str, list[float]]:
    """Per-case scores across every run of one side, in run order."""
    scores: dict[str, list[float]] = {}
    if run_set is None:
        return scores
    for summary in run_set.summaries:
        for name, case in summary.case_stats.items():
            if case.score is not None:
                scores.setdefault(name, []).append(case.score)
    return scores


def _score_distribution(scores: list[float]) -> dict[str, Any] | None:
    """Median-centred summary of one case's scores; ``None`` if unscored."""
    if not scores:
        return None
    return {
        "runs": len(scores),
        "median": float(statistics.median(scores)),
        "mean": float(statistics.fmean(scores)),
        "min": min(scores),
        "max": max(scores),
    }


def _case_metric_values(
        run_set: Baseline | None,
        value: Callable[[CaseStats], float]) -> dict[str, list[float]]:
    """Per-case metric totals across every run of one side.

    A run where the case is absent contributes nothing (absence is
    gated by the pass-rate/missing logic, not as a zero value).
    """
    values: dict[str, list[float]] = {}
    if run_set is None:
        return values
    for summary in run_set.summaries:
        for name, case in summary.case_stats.items():
            values.setdefault(name, []).append(value(case))
    return values


def _metric_distribution(values: list[float]) -> dict[str, Any] | None:
    """Median/p95 summary of one case's metric; ``None`` if absent."""
    if not values:
        return None
    return {
        "runs": len(values),
        "median": float(statistics.median(values)),
        "p95": float(_percentile(values, 95)),
        "mean": float(statistics.fmean(values)),
        "min": min(values),
        "max": max(values),
    }


@dataclass
class Diff:
    before: Summary
    after: Summary
    regressions: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    baseline: Baseline | None = None
    candidate: Baseline | None = None
    significance: dict[str, dict[str, Any]] = field(default_factory=dict)
    case_breakdown: list[dict[str, Any]] = field(default_factory=list)
    prompt_gate_breakdown: list[dict[str, Any]] = field(default_factory=list)
    tool_gate_breakdown: list[dict[str, Any]] = field(default_factory=list)
    model_gate_breakdown: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        b, a = self.before, self.after
        return {
            "before": b.to_dict(),
            "after": a.to_dict(),
            "baseline": self.baseline.to_dict() if self.baseline else None,
            "candidate": self.candidate.to_dict() if self.candidate else None,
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
            "tool_breakdown": _attach_group_distributions(
                _breakdown(b.tool_stats, a.tool_stats,
                           b.cost_usd, a.cost_usd),
                self.baseline, self.candidate, "tool_stats"),
            "model_breakdown": _attach_group_distributions(
                _breakdown(b.model_stats, a.model_stats,
                           b.cost_usd, a.cost_usd),
                self.baseline, self.candidate, "model_stats"),
            "prompts_added": sorted(set(a.prompt_stats) - set(b.prompt_stats)),
            "prompts_removed": sorted(set(b.prompt_stats) - set(a.prompt_stats)),
            "prompt_breakdown": _attach_group_distributions(
                _breakdown(b.prompt_stats, a.prompt_stats,
                           b.cost_usd, a.cost_usd),
                self.baseline, self.candidate, "prompt_stats"),
            "prompt_gate_breakdown": self.prompt_gate_breakdown,
            "prompts_regressed": [r["name"]
                                  for r in self.prompt_gate_breakdown
                                  if r["regressions"]],
            "tool_gate_breakdown": self.tool_gate_breakdown,
            "tools_regressed": [r["name"]
                                for r in self.tool_gate_breakdown
                                if r["regressions"]],
            "model_gate_breakdown": self.model_gate_breakdown,
            "models_regressed": [r["name"]
                                 for r in self.model_gate_breakdown
                                 if r["regressions"]],
            "case_breakdown": self.case_breakdown,
            "cases_regressed": [r["name"] for r in self.case_breakdown
                                if r["regressions"]],
            "cases_added": sorted(set(a.case_stats) - set(b.case_stats)),
            "cases_removed": sorted(set(b.case_stats) - set(a.case_stats)),
            "sequence_diff": list(
                difflib.unified_diff(
                    b.tool_sequence, a.tool_sequence,
                    fromfile="before", tofile="after", lineterm="",
                )
            ),
            "regressions": list(self.regressions),
            "warnings": list(self.warnings),
            "significance": self.significance,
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
    candidate: Baseline | None = None,
    per_case: bool = True,
    per_prompt: bool = True,
    per_tool: bool = True,
    per_model: bool = True,
    score_drop_tolerance: float = 0.0,
    significance_alpha: float | None = None,
) -> Diff:
    """Gate ``after`` against ``before`` (either may be a distribution).

    With a multi-run ``baseline``, each metric is compared with the
    baseline median, but a value at or below the baseline p95 is
    within observed run-to-run variation and never regresses; errors
    likewise only regress above the baseline p95 error count. With a
    multi-run ``candidate`` the gated value is the candidate median,
    so one unlucky candidate run warns (spread/flakiness) instead of
    failing the gate; errors gate on the candidate median error
    count the same way. ``before``/``after`` should be the two
    sides' representative (median-cost) runs, which supply the
    breakdowns.

    Significance is reported whenever either side is multi-run: the
    empirical rank p-value of the candidate (median) against the
    baseline runs, plus a Mann-Whitney U two-sample p-value when the
    candidate is itself several runs. With ``significance_alpha``
    set, a metric over its percentage limit only regresses when its
    p-value (Mann-Whitney when available, else empirical) is at most
    alpha; otherwise it is downgraded to a warning. Errors and
    per-case regressions are never downgraded. Note the empirical
    p-value floor ``1 / (n + 1)``: alpha 0.05 needs at least 19
    baseline runs to ever be met that way; Mann-Whitney with, say,
    5v5 runs can reach 0.004.

    When either run carries ``case_id`` tags and ``per_case`` is on,
    each case is also gated on its own (pass/fail flip, score drop
    beyond ``score_drop_tolerance``, new errors, disappearance, and
    the same percentage limits), so one regressed case fails the
    gate even when another case got cheaper and the total is green.
    Per-case gating compares the representative runs, and when either
    side is multi-run each case also gets pass-rates across all its
    runs: a case that always passed in the baseline but now fails in
    at least half the candidate runs regresses, a minority of
    failures is a flakiness warning, and a case missing from at
    least half the candidate runs regresses likewise. Each case also
    gets a score distribution per side (median/mean/min/max over its
    scored runs) with a one-sided Mann-Whitney p-value for a score
    drop; a median score drop beyond ``score_drop_tolerance``
    regresses even when the representative runs' scores did not drop
    (unless that drop is already reported), and with
    ``significance_alpha`` set a median drop whose p-value exceeds
    alpha is downgraded to a warning instead. Each case likewise
    gets latency, cost and token distributions per side
    (median/p95/mean/min/max of its totals over the runs where it
    was present) with one-sided Mann-Whitney p-values for an
    increase; a median increase beyond the matching percentage
    limit regresses even when the representative runs stayed
    within the limit, unless the candidate median is at or below
    the baseline p95 (within observed run-to-run variation), the
    representative regression is already reported, or — with
    ``significance_alpha`` set — the p-value exceeds alpha, in
    which case it is a warning instead.

    When either run carries prompt tags and ``per_prompt`` is on,
    each prompt *name* is likewise gated across versions
    (``support@v2`` -> ``support@v3``) on the same percentage
    limits and new errors, comparing the representative runs, so
    one template's spend blowup fails even when the total is
    green. Prompt names present on only one side never regress,
    and version-only tags cannot be matched across a bump (tag
    ``prompt_name`` to gate). Per-prompt regressions are never
    downgraded by ``significance_alpha``.

    With ``per_tool`` on (the default), each tool present on both
    sides is likewise gated on the same limits and new errors
    (distribution-aware like the totals when either side is a
    directory of runs); added/removed tools never
    regress. Per-tool metric regressions follow
    ``significance_alpha`` like the totals (downgraded to
    warnings when not significant; new errors never are). Pass
    ``per_tool=False`` (CLI
    ``--no-per-tool``) when a deliberate per-tool shift should only
    be judged on the totals.

    ``per_model`` (also default on) does the same per model
    present on both sides, so traffic quietly shifting onto a
    pricier/slower model — or one model gaining errors — fails
    even when another model got cheaper and the total is green;
    added/removed models never regress (a deliberate model swap
    is judged on the totals). Per-model metric regressions also
    follow ``significance_alpha``. Pass ``per_model=False`` (CLI
    ``--no-per-model``) to opt out.
    """
    if significance_alpha is not None and not 0.0 < significance_alpha < 1.0:
        raise ValueError("significance_alpha must be between 0 and 1 (exclusive)")
    diff = Diff(before=before, after=after, baseline=baseline,
                candidate=candidate)
    multi = baseline is not None and baseline.runs > 1
    cand_multi = candidate is not None and candidate.runs > 1

    def candidate_value(metric: str) -> float:
        if cand_multi:
            return candidate.stats[metric]["median"]  # type: ignore[union-attr]
        return float(getattr(after, metric))

    if baseline is not None and (multi or cand_multi):
        for metric in ("cost_usd", "latency_ms", "total_tokens", "errors"):
            diff.significance[metric] = baseline.significance(
                metric, candidate_value(metric),
                candidate.values.get(metric) if cand_multi else None)  # type: ignore[union-attr]
    elif significance_alpha is not None:
        diff.warnings.append(
            "significance requested but the baseline is a single run; "
            "pass a directory of baseline or candidate runs — "
            "gating unchanged")

    def reference(metric: str, fallback: float) -> tuple[float, float | None]:
        if multi:
            stats = baseline.stats[metric]  # type: ignore[union-attr]
            return stats["median"], stats["p95"]
        return fallback, None

    checks = [
        ("cost", "cost_usd", before.cost_usd, max_cost_increase_pct),
        ("latency", "latency_ms", before.latency_ms,
         max_latency_increase_pct),
        ("tokens", "total_tokens", before.total_tokens,
         max_token_increase_pct),
    ]
    for label, metric, fallback, limit in checks:
        if limit is None:
            continue
        old, p95 = reference(metric, fallback)
        new = candidate_value(metric)
        # A candidate run only counts as over the limit past both the
        # percentage threshold and the baseline's observed p95.
        threshold = old * (1.0 + limit / 100.0) if old > 0 else 0.0
        if p95 is not None:
            threshold = max(threshold, p95)
        regressed = False
        downgraded = False
        if not (p95 is not None and new <= p95):
            pct = _pct(old, new)
            if pct is not None and pct > limit:
                shown = "inf" if pct == float("inf") else f"{pct:.1f}"
                suffix = (f" (baseline median, p95 {p95:g})"
                          if p95 is not None else "")
                if cand_multi:
                    suffix += (f" (candidate median of "
                               f"{candidate.runs} runs)")  # type: ignore[union-attr]
                message = (f"{label} increased {shown}% (limit {limit:.1f}%): "
                           f"{old:g} -> {new:g}{suffix}")
                sig = diff.significance.get(metric, {})
                p_value = sig.get("mann_whitney_p", sig.get("empirical_p"))
                p_kind = ("Mann-Whitney" if "mann_whitney_p" in sig
                          else "empirical")
                if significance_alpha is not None and p_value is not None:
                    if p_value > significance_alpha:
                        diff.warnings.append(
                            f"{message} — not significant at alpha "
                            f"{significance_alpha:g} ({p_kind} "
                            f"p={p_value:.3f})")
                        downgraded = True
                    else:
                        message += (f" ({p_kind} p={p_value:.3f} <= alpha "
                                    f"{significance_alpha:g})")
                if not downgraded:
                    diff.regressions.append(message)
                    regressed = True
        if cand_multi and not regressed and not downgraded:
            values = candidate.values.get(metric, [])  # type: ignore[union-attr]
            over = [v for v in values if v > threshold]
            if over:
                diff.warnings.append(
                    f"{label}: candidate median {new:g} is within the "
                    f"limit but {len(over)}/{len(values)} candidate runs "
                    f"exceeded {threshold:g} (max {max(values):g}) — "
                    f"spread/flakiness, not gated")
    error_ref, error_p95 = reference("errors", float(before.errors))
    error_limit = error_p95 if error_p95 is not None else error_ref
    new_errors = candidate_value("errors")
    if not allow_new_errors and new_errors > error_limit:
        diff.regressions.append(
            f"errors increased: {error_limit:g} -> {new_errors:g} "
            f"({dict(sorted(after.error_names.items()))})"
            + (" (baseline p95)" if error_p95 is not None else "")
            + (f" (candidate median of {candidate.runs} runs)"  # type: ignore[union-attr]
               if cand_multi else "")
        )
    elif not allow_new_errors and cand_multi:
        values = candidate.values.get("errors", [])  # type: ignore[union-attr]
        over = [v for v in values if v > error_limit]
        if over:
            diff.warnings.append(
                f"errors: candidate median {new_errors:g} is within the "
                f"limit but {len(over)}/{len(values)} candidate runs had "
                f"more than {error_limit:g} errors (max {max(values):g}) "
                f"— flaky, not gated")
    if per_case and (before.case_stats or after.case_stats):
        diff.case_breakdown = _case_breakdown(
            before.case_stats, after.case_stats,
            max_cost_increase_pct=max_cost_increase_pct,
            max_latency_increase_pct=max_latency_increase_pct,
            max_token_increase_pct=max_token_increase_pct,
            allow_new_errors=allow_new_errors,
            score_drop_tolerance=score_drop_tolerance,
        )
        for row in diff.case_breakdown:
            for problem in row["regressions"]:
                diff.regressions.append(f"case {row['name']}: {problem}")
        if multi or cand_multi:
            before_rates = _case_pass_rates(baseline)
            after_rates = _case_pass_rates(candidate)
            before_scores = _case_scores(baseline)
            after_scores = _case_scores(candidate)
            case_metrics = (
                # label, value, limit, unit, delta field, format;
                # distribution fields are before_/after_<label>, the
                # p-value/pct fields use the singular stem below.
                ("latency", lambda c: c.latency_ms,
                 max_latency_increase_pct, " ms",
                 "median_latency_delta_ms", "{:g}"),
                ("cost", lambda c: c.cost_usd,
                 max_cost_increase_pct, " USD",
                 "median_cost_delta_usd", "{:.6f}"),
                ("tokens", lambda c: c.total_tokens,
                 max_token_increase_pct, "",
                 "median_token_delta", "{:g}"),
            )
            before_metric_values = {
                label: _case_metric_values(baseline, value)
                for label, value, *_ in case_metrics}
            after_metric_values = {
                label: _case_metric_values(candidate, value)
                for label, value, *_ in case_metrics}
            for row in diff.case_breakdown:
                name = row["name"]
                b_rate = before_rates.get(name)
                a_rate = after_rates.get(name)
                row["before_pass_rate"] = b_rate
                row["after_pass_rate"] = a_rate
                b_scores = before_scores.get(name, [])
                a_scores = after_scores.get(name, [])
                row["before_scores"] = _score_distribution(b_scores)
                row["after_scores"] = _score_distribution(a_scores)
                # One-sided p for a score *drop*: baseline scores
                # stochastically above candidate scores.
                row["score_mann_whitney_p"] = mann_whitney_p(
                    a_scores, b_scores)
                if row["before_scores"] and row["after_scores"]:
                    median_drop = (row["before_scores"]["median"]
                                   - row["after_scores"]["median"])
                    row["median_score_delta"] = -median_drop
                    already_scored = any(
                        r.startswith("score dropped")
                        for r in row["regressions"])
                    if median_drop > score_drop_tolerance \
                            and not already_scored:
                        p_value = row["score_mann_whitney_p"]
                        message = (
                            f"case {name}: median score dropped "
                            f"{row['before_scores']['median']:g} -> "
                            f"{row['after_scores']['median']:g} "
                            f"({len(b_scores)} baseline vs "
                            f"{len(a_scores)} candidate scored runs"
                            + (f", Mann-Whitney p={p_value:.3f}"
                               if p_value is not None else "")
                            + ")")
                        if significance_alpha is not None \
                                and p_value is not None \
                                and p_value > significance_alpha:
                            diff.warnings.append(
                                f"{message} — not significant at alpha "
                                f"{significance_alpha:g}, not gated")
                        else:
                            diff.regressions.append(message)
                            row["regressions"].append(
                                message.split(": ", 1)[1])
                for label, _value, limit, unit, delta_field, fmt in \
                        case_metrics:
                    stem = "token" if label == "tokens" else label
                    b_values = before_metric_values[label].get(name, [])
                    a_values = after_metric_values[label].get(name, [])
                    b_dist = _metric_distribution(b_values)
                    a_dist = _metric_distribution(a_values)
                    row[f"before_{label}"] = b_dist
                    row[f"after_{label}"] = a_dist
                    # One-sided p for a metric *increase*: candidate
                    # values stochastically above baseline values.
                    p_value = mann_whitney_p(b_values, a_values)
                    row[f"{stem}_mann_whitney_p"] = p_value
                    if not (b_dist and a_dist):
                        continue
                    b_median = b_dist["median"]
                    a_median = a_dist["median"]
                    row[delta_field] = a_median - b_median
                    pct = _pct(b_median, a_median)
                    row[f"median_{stem}_delta_pct"] = pct
                    already = any(
                        r.startswith(f"{label} increased")
                        for r in row["regressions"])
                    if (limit is not None and pct is not None
                            and pct > limit
                            and a_median > b_dist["p95"]
                            and not already):
                        shown = "inf" if pct == float("inf") else f"{pct:.1f}"
                        message = (
                            f"case {name}: median {label} increased "
                            f"{shown}% (limit {limit:.1f}%): "
                            f"{fmt.format(b_median)} -> "
                            f"{fmt.format(a_median)}{unit} "
                            f"({len(b_values)} baseline vs "
                            f"{len(a_values)} candidate runs, baseline "
                            f"p95 {fmt.format(b_dist['p95'])}{unit}"
                            + (f", Mann-Whitney p={p_value:.3f}"
                               if p_value is not None else "")
                            + ")")
                        if significance_alpha is not None \
                                and p_value is not None \
                                and p_value > significance_alpha:
                            diff.warnings.append(
                                f"{message} — not significant at alpha "
                                f"{significance_alpha:g}, not gated")
                        else:
                            diff.regressions.append(message)
                            row["regressions"].append(
                                message.split(": ", 1)[1])
                if not cand_multi or a_rate is None:
                    continue
                already = any("passed -> failed" in r
                              or "missing in candidate" in r
                              for r in row["regressions"])
                if (b_rate is not None and b_rate["present"] == b_rate["runs"]
                        and a_rate["present"] < a_rate["runs"]):
                    missing = a_rate["runs"] - a_rate["present"]
                    message = (f"case {name}: missing in {missing}/"
                               f"{a_rate['runs']} candidate runs")
                    if missing * 2 >= a_rate["runs"] and not already:
                        diff.regressions.append(message)
                        row["regressions"].append(message.split(": ", 1)[1])
                    elif not already:
                        diff.warnings.append(message + " — flaky, not gated")
                if (b_rate is not None and b_rate["pass_rate"] == 1.0
                        and a_rate["pass_rate"] is not None
                        and a_rate["pass_rate"] < 1.0):
                    decided = a_rate["passed"] + a_rate["failed"]
                    message = (f"case {name}: pass rate dropped 100% -> "
                               f"{a_rate['pass_rate'] * 100:.0f}% "
                               f"({a_rate['passed']}/{decided} candidate "
                               f"runs passed)")
                    if a_rate["pass_rate"] <= 0.5 and not already:
                        diff.regressions.append(message)
                        row["regressions"].append(message.split(": ", 1)[1])
                    elif not already:
                        diff.warnings.append(message + " — flaky, not gated")
                    else:
                        diff.warnings.append(message)
            # Median/pass-rate regressions were appended after the
            # initial sort; restore regressed-first ordering.
            diff.case_breakdown.sort(
                key=lambda r: (not r["regressions"],
                               -abs(r["delta"]["cost_usd"]),
                               -abs(r["delta"]["latency_ms"]),
                               r["name"]))
    if per_prompt and (before.prompt_stats or after.prompt_stats):
        diff.prompt_gate_breakdown = _prompt_gate_breakdown(
            before.prompt_stats, after.prompt_stats,
            max_cost_increase_pct=max_cost_increase_pct,
            max_latency_increase_pct=max_latency_increase_pct,
            max_token_increase_pct=max_token_increase_pct,
            allow_new_errors=allow_new_errors,
            baseline=baseline,
            candidate=candidate,
            significance_alpha=significance_alpha,
        )
        for row in diff.prompt_gate_breakdown:
            for problem in row["regressions"]:
                diff.regressions.append(f"prompt {row['name']}: {problem}")
            for warning in row["warnings"]:
                diff.warnings.append(f"prompt {row['name']}: {warning}")
    if per_tool and (before.tool_stats or after.tool_stats):
        diff.tool_gate_breakdown = _group_gate_breakdown(
            before.tool_stats, after.tool_stats, "tool_stats",
            max_cost_increase_pct=max_cost_increase_pct,
            max_latency_increase_pct=max_latency_increase_pct,
            max_token_increase_pct=max_token_increase_pct,
            allow_new_errors=allow_new_errors,
            baseline=baseline,
            candidate=candidate,
            significance_alpha=significance_alpha,
        )
        for row in diff.tool_gate_breakdown:
            for problem in row["regressions"]:
                diff.regressions.append(f"tool {row['name']}: {problem}")
            for warning in row["warnings"]:
                diff.warnings.append(f"tool {row['name']}: {warning}")
    if per_model and (before.model_stats or after.model_stats):
        diff.model_gate_breakdown = _group_gate_breakdown(
            before.model_stats, after.model_stats, "model_stats",
            max_cost_increase_pct=max_cost_increase_pct,
            max_latency_increase_pct=max_latency_increase_pct,
            max_token_increase_pct=max_token_increase_pct,
            allow_new_errors=allow_new_errors,
            baseline=baseline,
            candidate=candidate,
            significance_alpha=significance_alpha,
        )
        for row in diff.model_gate_breakdown:
            for problem in row["regressions"]:
                diff.regressions.append(f"model {row['name']}: {problem}")
            for warning in row["warnings"]:
                diff.warnings.append(f"model {row['name']}: {warning}")
    return diff
