"""Command-line interface: ``agent-run-diff BEFORE.jsonl AFTER.jsonl``.

Exit codes: 0 = no regression, 2 = regression over a configured
limit, 1 = usage or trace-parsing error.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
import xml.etree.ElementTree as ET

from . import __version__
from .core import (Diff, TraceError, diff_summaries, load_baseline,
                   load_candidate)


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "n/a"
    if value == float("inf"):
        return "+inf%"
    return f"{value:+.1f}%"


MAX_BREAKDOWN_ROWS = 20


def _row_changed(row: dict) -> bool:
    """Representative delta, or a median shift across run directories."""
    if any(row["delta"].values()):
        return True
    return any(row.get(field) for field in (
        "median_cost_delta_usd", "median_latency_delta_ms",
        "median_token_delta", "median_error_delta"))

def _breakdown_lines(title: str, rows: list[dict]) -> list[str]:
    """Changed per-tool/per-model rows, biggest cost change first."""
    changed = [r for r in rows if _row_changed(r)]
    if not changed:
        return []
    lines = ["", title,
             f"{'name':<24} {'calls':>9} {'cost_usd':>18} "
             f"{'latency_ms':>18} {'errors':>9}"]
    for row in changed[:MAX_BREAKDOWN_ROWS]:
        b = row["before"] or {"calls": 0, "cost_usd": 0.0,
                              "latency_ms": 0.0, "errors": 0}
        a = row["after"] or {"calls": 0, "cost_usd": 0.0,
                             "latency_ms": 0.0, "errors": 0}
        share_b = row.get("cost_share_before_pct")
        share_a = row.get("cost_share_after_pct")
        share = (f"  share {share_b or 0:.1f}%->{share_a or 0:.1f}%"
                 if share_b is not None or share_a is not None else "")
        lines.append(
            f"{row['name']:<24.24} "
            f"{b['calls']:>4}->{a['calls']:<4} "
            f"{_case_cost(b, row.get('before_cost')):>8}->"
            f"{_case_cost(a, row.get('after_cost')):<9} "
            f"{_case_latency(b, row.get('before_latency')):>8}->"
            f"{_case_latency(a, row.get('after_latency')):<9} "
            f"{b['errors']:>4}->{a['errors']:<4}{share}"
        )
    hidden = len(changed) - MAX_BREAKDOWN_ROWS
    if hidden > 0:
        lines.append(f"… and {hidden} more changed (see --format json)")
    return lines


def _outcome(stats: dict | None, scores: dict | None = None) -> str:
    if stats is None:
        return "-"
    parts = []
    if stats.get("passed") is not None:
        parts.append("pass" if stats["passed"] else "FAIL")
    if scores and scores.get("runs", 0) > 1:
        parts.append(f"score median {scores['median']:g} "
                     f"(n={scores['runs']})")
    elif stats.get("score") is not None:
        parts.append(f"score {stats['score']:g}")
    return " ".join(parts) or "-"


def _case_latency(stats: dict | None, dist: dict | None = None) -> str:
    """Representative latency, or median (p95) for multi-run sides."""
    if dist and dist.get("runs", 0) > 1:
        return f"{dist['median']:g} (p95 {dist['p95']:g})"
    return f"{(stats or {}).get('latency_ms', 0.0):g}"


def _case_cost(stats: dict | None, dist: dict | None = None) -> str:
    """Representative cost, or median (p95) for multi-run sides."""
    if dist and dist.get("runs", 0) > 1:
        return f"{dist['median']:.6f} (p95 {dist['p95']:.6f})"
    return f"{(stats or {}).get('cost_usd', 0.0):.6f}"


def _case_lines(rows: list[dict]) -> list[str]:
    """Regressed/changed per-case rows, regressed first."""
    shown = [r for r in rows
             if r["regressions"] or r["status"] != "present"
             or any(v for v in r["delta"].values() if v)]
    if not rows:
        return []
    lines = ["", f"per-case changes ({len(rows)} cases, "
                 f"{sum(1 for r in rows if r['regressions'])} regressed):",
             f"{'case':<24} {'outcome':>18} {'cost_usd':>18} "
             f"{'latency_ms':>18} {'errors':>9}"]
    for row in shown[:MAX_BREAKDOWN_ROWS]:
        b, a = row["before"], row["after"]
        lines.append(
            f"{row['name']:<24.24} "
            f"{_outcome(b, row.get('before_scores')):>8}->" f"{_outcome(a, row.get('after_scores')):<9} "
            f"{_case_cost(b, row.get('before_cost')):>8}->"
            f"{_case_cost(a, row.get('after_cost')):<9} "
            f"{_case_latency(b, row.get('before_latency')):>8}->"
            f"{_case_latency(a, row.get('after_latency')):<9} "
            f"{(b or {}).get('errors', 0):>4}->{(a or {}).get('errors', 0):<4}"
            + ("  REGRESSED" if row["regressions"] else "")
        )
    hidden = len(shown) - MAX_BREAKDOWN_ROWS
    if hidden > 0:
        lines.append(f"… and {hidden} more changed (see --format json)")
    if not shown:
        lines.append("no per-case changes")
    return lines


def _significance_text(diff: Diff) -> str:
    parts = []
    for label, metric in (("cost", "cost_usd"), ("latency", "latency_ms"),
                          ("tokens", "total_tokens"), ("errors", "errors")):
        sig = diff.significance.get(metric)
        if not sig or (sig["empirical_p"] is None
                       and sig.get("mann_whitney_p") is None):
            continue
        z = f", z={sig['z_score']:+.2f}" if sig["z_score"] is not None else ""
        mw = (f", Mann-Whitney p={sig['mann_whitney_p']:.3f}"
              if sig.get("mann_whitney_p") is not None else "")
        emp = (f"p={sig['empirical_p']:.3f}"
               if sig["empirical_p"] is not None else "p=n/a (single baseline)")
        parts.append(f"{label} {emp}{mw}{z}")
    return "; ".join(parts)


def _run_set_lines(label: str, run_set, column: str) -> list[str]:
    if not run_set or run_set.runs <= 1:
        return []
    m = run_set.stats
    return [
        f"{label}: {run_set.runs} runs "
        f"({column} = median-cost run; gating vs median, p95 = observed variation)",
        f"  cost_usd median {m['cost_usd']['median']:.6f} p95 {m['cost_usd']['p95']:.6f}; "
        f"latency_ms median {m['latency_ms']['median']:g} p95 {m['latency_ms']['p95']:g}; "
        f"tokens median {m['total_tokens']['median']:g} p95 {m['total_tokens']['p95']:g}; "
        f"errors median {m['errors']['median']:g} p95 {m['errors']['p95']:g}",
    ]


def _baseline_lines(diff: Diff) -> list[str]:
    lines = _run_set_lines("baseline", diff.baseline, "before")
    lines += _run_set_lines("candidate", diff.candidate, "after")
    if not lines:
        return []
    significance = _significance_text(diff)
    if significance:
        lines.append(f"  candidate vs baseline (empirical p, z): {significance}")
    lines.append("")
    return lines


def render_text(diff: Diff) -> str:
    data = diff.to_dict()
    b, a, d = data["before"], data["after"], data["delta"]
    rows = [
        ("events", b["events"], a["events"], f"{d['events']:+d}"),
        ("tokens", f"{b['total_tokens']:g}", f"{a['total_tokens']:g}",
         _fmt_pct(d["total_tokens_pct"])),
        ("cost_usd", f"{b['cost_usd']:.6f}", f"{a['cost_usd']:.6f}",
         _fmt_pct(d["cost_usd_pct"])),
        ("latency_ms", f"{b['latency_ms']:g}", f"{a['latency_ms']:g}",
         _fmt_pct(d["latency_ms_pct"])),
        ("errors", b["errors"], a["errors"], f"{d['errors']:+d}"),
    ]
    lines = _baseline_lines(diff)
    lines += [f"{'metric':<12} {'before':>12} {'after':>12} {'change':>10}"]
    lines += [f"{m:<12} {str(x):>12} {str(y):>12} {c:>10}" for m, x, y, c in rows]
    if data["tools_added"]:
        lines.append("tools added: " + ", ".join(data["tools_added"]))
    if data["tools_removed"]:
        lines.append("tools removed: " + ", ".join(data["tools_removed"]))
    lines += _case_lines(data["case_breakdown"])
    if data["prompts_added"]:
        lines.append("prompts added: " + ", ".join(data["prompts_added"]))
    if data["prompts_removed"]:
        lines.append("prompts removed: " + ", ".join(data["prompts_removed"]))
    lines += _breakdown_lines("per-tool changes:", data["tool_breakdown"])
    lines += _breakdown_lines("per-model changes:", data["model_breakdown"])
    lines += _breakdown_lines("per-prompt changes:", data["prompt_breakdown"])
    if data["sequence_diff"]:
        lines += ["", "tool sequence diff:", *data["sequence_diff"]]
    if diff.warnings:
        lines += ["", "WARNINGS:"] + [f"- {w}" for w in diff.warnings]
    if diff.regressions:
        lines += ["", "REGRESSIONS:"] + [f"- {r}" for r in diff.regressions]
    else:
        lines += ["", "No regressions over the configured limits."]
    return "\n".join(lines)


def _md_cell(value: object) -> str:
    """Escape a value for a Markdown table cell."""
    return str(value).replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def _breakdown_table(title: str, rows: list[dict]) -> list[str]:
    changed = [r for r in rows if _row_changed(r)]
    if not changed:
        return []
    lines = ["", f"### {title}", "",
             "| Name | Calls | Cost (USD) | Cost share | Latency (ms) | Errors |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in changed[:MAX_BREAKDOWN_ROWS]:
        b = row["before"] or {"calls": 0, "cost_usd": 0.0,
                              "latency_ms": 0.0, "errors": 0}
        a = row["after"] or {"calls": 0, "cost_usd": 0.0,
                             "latency_ms": 0.0, "errors": 0}
        share_b = row.get("cost_share_before_pct")
        share_a = row.get("cost_share_after_pct")
        share = (f"{share_b or 0:.1f}% → {share_a or 0:.1f}%"
                 if share_b is not None or share_a is not None else "n/a")
        lines.append(
            f"| {_md_cell(row['name'])} | {b['calls']} → {a['calls']} "
            f"| {_case_cost(b, row.get('before_cost'))} → "
            f"{_case_cost(a, row.get('after_cost'))} "
            f"| {share} "
            f"| {_case_latency(b, row.get('before_latency'))} → "
            f"{_case_latency(a, row.get('after_latency'))} "
            f"| {b['errors']} → {a['errors']} |"
        )
    hidden = len(changed) - MAX_BREAKDOWN_ROWS
    if hidden > 0:
        lines += ["", f"_… and {hidden} more changed (see `--format json`)._"]
    return lines


def _case_table(rows: list[dict]) -> list[str]:
    if not rows:
        return []
    shown = [r for r in rows
             if r["regressions"] or r["status"] != "present"
             or any(v for v in r["delta"].values() if v)]
    regressed = sum(1 for r in rows if r["regressions"])
    lines = ["", f"### Per-case changes ({len(rows)} cases, "
                 f"{regressed} regressed)", ""]
    if not shown:
        return lines + ["No per-case changes."]
    lines += ["| Case | Outcome | Cost (USD) | Latency (ms) | Errors | |",
              "| --- | --- | ---: | ---: | ---: | --- |"]
    for row in shown[:MAX_BREAKDOWN_ROWS]:
        b, a = row["before"], row["after"]
        lines.append(
            f"| {_md_cell(row['name'])} "
            f"| {_outcome(b, row.get('before_scores'))} → "
            f"{_outcome(a, row.get('after_scores'))} "
            f"| {_case_cost(b, row.get('before_cost'))} → "
            f"{_case_cost(a, row.get('after_cost'))} "
            f"| {_case_latency(b, row.get('before_latency'))} → "
            f"{_case_latency(a, row.get('after_latency'))} "
            f"| {(b or {}).get('errors', 0)} → {(a or {}).get('errors', 0)} "
            f"| {'❌' if row['regressions'] else ''} |"
        )
    hidden = len(shown) - MAX_BREAKDOWN_ROWS
    if hidden > 0:
        lines += ["", f"_… and {hidden} more changed (see `--format json`)._"]
    return lines


def render_markdown(diff: Diff) -> str:
    """Render a PR-comment-ready Markdown report."""
    data = diff.to_dict()
    b, a, d = data["before"], data["after"], data["delta"]
    verdict = "❌ Regression" if diff.regressions else "✅ No regression"
    lines = [f"## Agent run diff: {verdict}", "",
             "| Metric | Before | After | Change |",
             "| --- | ---: | ---: | ---: |",
             f"| Events | {b['events']} | {a['events']} | {d['events']:+d} |",
             f"| Tokens | {b['total_tokens']:g} | {a['total_tokens']:g} "
             f"| {_fmt_pct(d['total_tokens_pct'])} |",
             f"| Cost (USD) | {b['cost_usd']:.6f} | {a['cost_usd']:.6f} "
             f"| {_fmt_pct(d['cost_usd_pct'])} |",
             f"| Latency (ms) | {b['latency_ms']:g} | {a['latency_ms']:g} "
             f"| {_fmt_pct(d['latency_ms_pct'])} |",
             f"| Errors | {b['errors']} | {a['errors']} | {d['errors']:+d} |"]
    for label, run_set, column in (("Baseline", diff.baseline, "before"),
                                   ("Candidate", diff.candidate, "after")):
        if run_set and run_set.runs > 1:
            m = run_set.stats
            lines += ["", f"_{label}: {run_set.runs} runs; {column} = "
                      f"median-cost run, gating vs median (cost p95 "
                      f"{m['cost_usd']['p95']:.6f}, latency p95 "
                      f"{m['latency_ms']['p95']:g} ms, tokens p95 "
                      f"{m['total_tokens']['p95']:g}, errors p95 "
                      f"{m['errors']['p95']:g})._"]
    if (diff.baseline and diff.baseline.runs > 1) or (
            diff.candidate and diff.candidate.runs > 1):
        significance = _significance_text(diff)
        if significance:
            lines += ["", f"_Candidate vs baseline (empirical p, z): "
                      f"{significance}._"]
    if data["tools_added"]:
        lines += ["", "**Tools added:** "
                  + ", ".join(f"`{_md_cell(t)}`" for t in data["tools_added"])]
    if data["tools_removed"]:
        lines += ["", "**Tools removed:** "
                  + ", ".join(f"`{_md_cell(t)}`" for t in data["tools_removed"])]
    lines += _case_table(data["case_breakdown"])
    if data["prompts_added"]:
        lines += ["", "**Prompts added:** "
                  + ", ".join(f"`{_md_cell(p)}`" for p in data["prompts_added"])]
    if data["prompts_removed"]:
        lines += ["", "**Prompts removed:** "
                  + ", ".join(f"`{_md_cell(p)}`" for p in data["prompts_removed"])]
    lines += _breakdown_table("Per-tool changes", data["tool_breakdown"])
    lines += _breakdown_table("Per-model changes", data["model_breakdown"])
    lines += _breakdown_table("Per-prompt changes", data["prompt_breakdown"])
    if data["sequence_diff"]:
        lines += ["", "### Tool sequence diff", "", "```diff",
                  *data["sequence_diff"], "```"]
    if diff.warnings:
        lines += ["", "### Warnings", ""]
        lines += [f"- {_md_cell(w)}" for w in diff.warnings]
    if diff.regressions:
        lines += ["", "### Regressions", ""]
        lines += [f"- {_md_cell(r)}" for r in diff.regressions]
    else:
        lines += ["", "No regressions over the configured limits."]
    return "\n".join(lines)


def _h(value: object) -> str:
    """Escape a value for HTML text/attribute content (untrusted traces)."""
    return html.escape(str(value), quote=True)


def _html_table(headers: list[str], rows: list[list[str]],
                caption: str = "") -> str:
    head = "".join(f"<th scope=\"col\">{_h(h)}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>"
        for row in rows)
    cap = f"<caption>{_h(caption)}</caption>" if caption else ""
    return (f"<div class=\"wrap\"><table>{cap}<thead><tr>{head}</tr>"
            f"</thead><tbody>{body}</tbody></table></div>")


def _html_breakdown(title: str, rows: list[dict]) -> str:
    changed = [r for r in rows if _row_changed(r)]
    if not changed:
        return ""
    table_rows = []
    for row in changed[:MAX_BREAKDOWN_ROWS]:
        b = row["before"] or {"calls": 0, "cost_usd": 0.0,
                              "latency_ms": 0.0, "errors": 0}
        a = row["after"] or {"calls": 0, "cost_usd": 0.0,
                             "latency_ms": 0.0, "errors": 0}
        share_b, share_a = (row.get("cost_share_before_pct"),
                            row.get("cost_share_after_pct"))
        share = (f"{share_b or 0:.1f}% \u2192 {share_a or 0:.1f}%"
                 if share_b is not None or share_a is not None else "n/a")
        table_rows.append([
            _h(row["name"]), f"{b['calls']} \u2192 {a['calls']}",
            f"{_h(_case_cost(b, row.get('before_cost')))} \u2192 "
            f"{_h(_case_cost(a, row.get('after_cost')))}",
            _h(share),
            f"{_h(_case_latency(b, row.get('before_latency')))} \u2192 "
            f"{_h(_case_latency(a, row.get('after_latency')))}",
            f"{b['errors']} \u2192 {a['errors']}",
        ])
    out = f"<h2>{_h(title)}</h2>" + _html_table(
        ["Name", "Calls", "Cost (USD)", "Cost share", "Latency (ms)",
         "Errors"], table_rows, title)
    hidden = len(changed) - MAX_BREAKDOWN_ROWS
    if hidden > 0:
        out += (f"<p class=\"note\">\u2026 and {hidden} more changed "
                f"(see --format json).</p>")
    return out


def _html_cases(rows: list[dict]) -> str:
    if not rows:
        return ""
    shown = [r for r in rows
             if r["regressions"] or r["status"] != "present"
             or any(v for v in r["delta"].values() if v)]
    regressed = sum(1 for r in rows if r["regressions"])
    title = f"Per-case changes ({len(rows)} cases, {regressed} regressed)"
    if not shown:
        return f"<h2>{_h(title)}</h2><p>No per-case changes.</p>"
    table_rows = []
    for row in shown[:MAX_BREAKDOWN_ROWS]:
        b, a = row["before"], row["after"]
        cls = ' class="bad"' if row["regressions"] else ""
        table_rows.append([
            f"<span{cls}>{_h(row['name'])}</span>",
            f"{_h(_outcome(b, row.get('before_scores')))} \u2192 "
            f"{_h(_outcome(a, row.get('after_scores')))}",
            f"{_h(_case_cost(b, row.get('before_cost')))} \u2192 "
            f"{_h(_case_cost(a, row.get('after_cost')))}",
            f"{_h(_case_latency(b, row.get('before_latency')))} \u2192 "
            f"{_h(_case_latency(a, row.get('after_latency')))}",
            f"{(b or {}).get('errors', 0)} \u2192 "
            f"{(a or {}).get('errors', 0)}",
            "REGRESSED" if row["regressions"] else "",
        ])
    out = f"<h2>{_h(title)}</h2>" + _html_table(
        ["Case", "Outcome", "Cost (USD)", "Latency (ms)", "Errors", ""],
        table_rows, title)
    hidden = len(shown) - MAX_BREAKDOWN_ROWS
    if hidden > 0:
        out += (f"<p class=\"note\">\u2026 and {hidden} more changed "
                f"(see --format json).</p>")
    return out


def render_html(diff: Diff) -> str:
    """Self-contained HTML report: real tables, no external assets/JS.

    Mirrors the Markdown report's sections so an archived HTML file
    carries the same evidence as a PR comment; every trace-derived
    string is escaped, and tables scroll horizontally on narrow
    screens instead of overflowing.
    """
    data = diff.to_dict()
    b, a, d = data["before"], data["after"], data["delta"]
    verdict = "Regression" if diff.regressions else "No regression"
    colour = "#b3261e" if diff.regressions else "#146c2e"
    sections = [_html_table(
        ["Metric", "Before", "After", "Change"],
        [["Events", str(b["events"]), str(a["events"]),
          f"{d['events']:+d}"],
         ["Tokens", f"{b['total_tokens']:g}", f"{a['total_tokens']:g}",
          _h(_fmt_pct(d["total_tokens_pct"]))],
         ["Cost (USD)", f"{b['cost_usd']:.6f}", f"{a['cost_usd']:.6f}",
          _h(_fmt_pct(d["cost_usd_pct"]))],
         ["Latency (ms)", f"{b['latency_ms']:g}",
          f"{a['latency_ms']:g}", _h(_fmt_pct(d["latency_ms_pct"]))],
         ["Errors", str(b["errors"]), str(a["errors"]),
          f"{d['errors']:+d}"]],
        "Summary")]
    for label, run_set, column in (("Baseline", diff.baseline, "before"),
                                   ("Candidate", diff.candidate, "after")):
        if run_set and run_set.runs > 1:
            m = run_set.stats
            sections.append(
                f"<p class=\"note\">{label}: {run_set.runs} runs; "
                f"{column} = median-cost run, gating vs median (cost p95 "
                f"{m['cost_usd']['p95']:.6f}, latency p95 "
                f"{m['latency_ms']['p95']:g} ms, tokens p95 "
                f"{m['total_tokens']['p95']:g}, errors p95 "
                f"{m['errors']['p95']:g}).</p>")
    if (diff.baseline and diff.baseline.runs > 1) or (
            diff.candidate and diff.candidate.runs > 1):
        significance = _significance_text(diff)
        if significance:
            sections.append(
                f"<p class=\"note\">Candidate vs baseline (empirical "
                f"p, z): {_h(significance)}.</p>")
    for label, names in (("Tools added", data["tools_added"]),
                         ("Tools removed", data["tools_removed"])):
        if names:
            sections.append(f"<p><strong>{label}:</strong> " + ", ".join(
                f"<code>{_h(n)}</code>" for n in names) + "</p>")
    sections.append(_html_cases(data["case_breakdown"]))
    for label, names in (("Prompts added", data["prompts_added"]),
                         ("Prompts removed", data["prompts_removed"])):
        if names:
            sections.append(f"<p><strong>{label}:</strong> " + ", ".join(
                f"<code>{_h(n)}</code>" for n in names) + "</p>")
    sections.append(_html_breakdown("Per-tool changes",
                                    data["tool_breakdown"]))
    sections.append(_html_breakdown("Per-model changes",
                                    data["model_breakdown"]))
    sections.append(_html_breakdown("Per-prompt changes",
                                    data["prompt_breakdown"]))
    if data["sequence_diff"]:
        sections.append("<h2>Tool sequence diff</h2><pre>"
                        + _h("\n".join(data["sequence_diff"])) + "</pre>")
    if diff.warnings:
        sections.append("<h2>Warnings</h2><ul>" + "".join(
            f"<li>{_h(w)}</li>" for w in diff.warnings) + "</ul>")
    if diff.regressions:
        sections.append("<h2>Regressions</h2><ul>" + "".join(
            f"<li>{_h(r)}</li>" for r in diff.regressions) + "</ul>")
    else:
        sections.append(
            "<p>No regressions over the configured limits.</p>")
    body = "\n".join(s for s in sections if s)
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Agent run diff \u2014 {verdict}</title>
<style>
body{{font-family:system-ui,sans-serif;margin:2rem auto;max-width:64rem;
padding:0 1rem;line-height:1.45}}
h1{{color:{colour};font-size:1.4rem}} h2{{font-size:1.1rem;margin-top:1.6rem}}
.wrap{{overflow-x:auto}} table{{border-collapse:collapse;min-width:32rem}}
caption{{text-align:left;font-weight:600;padding:.3rem 0}}
th,td{{border:1px solid #8886;padding:.35rem .6rem;text-align:right}}
th:first-child,td:first-child{{text-align:left}}
thead th{{background:#8882}} .bad{{color:#b3261e;font-weight:600}}
.note{{color:#666}} code{{background:#8882;padding:.05rem .3rem;
border-radius:.25rem}}
pre{{background:#111;color:#eee;padding:1rem;border-radius:.5rem;
overflow-x:auto}}
@media (prefers-color-scheme:light){{pre{{background:#f4f4f4;color:#111}}}}
@media (prefers-color-scheme:dark){{.note{{color:#aaa}}}}
</style></head><body>
<h1>Agent run diff: {verdict}</h1>
{body}
</body></html>
"""


_XML_UNSAFE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _xml_text(value: object) -> str:
    """Strip characters XML 1.0 cannot carry (trace text is untrusted)."""
    return _XML_UNSAFE.sub("", str(value))


def render_junit(diff: Diff) -> str:
    """Render JUnit XML for CI test reporters (GitLab, Jenkins, Azure…).

    One testcase for the aggregate gate plus one per eval case, so a
    regressed case shows up as a named failing test in the CI UI.
    Warnings ride in ``system-out``; they never fail a testcase.
    """
    data = diff.to_dict()
    cases = data["case_breakdown"]
    aggregate_failures = [r for r in diff.regressions
                          if not r.startswith("case ")]
    failures = (1 if aggregate_failures else 0) + sum(
        1 for row in cases if row["regressions"])
    suite = ET.Element("testsuite", {
        "name": "agent-run-diff",
        "tests": str(1 + len(cases)),
        "failures": str(failures),
        "errors": "0",
        "skipped": "0",
        "time": f"{data['after']['latency_ms'] / 1000:.3f}",
    })

    def testcase(name: str, classname: str, latency_ms: float,
                 problems: list[str], detail: str) -> None:
        case = ET.SubElement(suite, "testcase", {
            "name": _xml_text(name),
            "classname": classname,
            "time": f"{latency_ms / 1000:.3f}",
        })
        for problem in problems:
            failure = ET.SubElement(case, "failure", {
                "message": _xml_text(problem),
                "type": "regression",
            })
            failure.text = _xml_text(detail)

    b, a, d = data["before"], data["after"], data["delta"]
    testcase(
        "aggregate", "agent-run-diff", a["latency_ms"], aggregate_failures,
        f"events {b['events']}->{a['events']}, "
        f"tokens {b['total_tokens']:g}->{a['total_tokens']:g} "
        f"({_fmt_pct(d['total_tokens_pct'])}), "
        f"cost_usd {b['cost_usd']:.6f}->{a['cost_usd']:.6f} "
        f"({_fmt_pct(d['cost_usd_pct'])}), "
        f"latency_ms {b['latency_ms']:g}->{a['latency_ms']:g} "
        f"({_fmt_pct(d['latency_ms_pct'])}), "
        f"errors {b['errors']}->{a['errors']}")
    for row in cases:
        after = row["after"] or {}
        testcase(
            row["name"], "agent-run-diff.cases",
            after.get("latency_ms", 0.0), row["regressions"],
            f"outcome {_outcome(row['before'])}->{_outcome(row['after'])}, "
            f"cost_usd {(row['before'] or {}).get('cost_usd', 0.0):.6f}"
            f"->{after.get('cost_usd', 0.0):.6f}, "
            f"errors {(row['before'] or {}).get('errors', 0)}"
            f"->{after.get('errors', 0)}")
    if diff.warnings:
        out = ET.SubElement(suite, "system-out")
        out.text = _xml_text("\n".join(f"warning: {w}" for w in diff.warnings))
    ET.indent(suite)
    return ET.tostring(suite, encoding="unicode", xml_declaration=True)


def _gh_data(value: object) -> str:
    """Escape workflow-command data (trace text is untrusted).

    Per GitHub's workflow-command rules, ``%``, CR and LF must be
    percent-escaped or a crafted case/tool name could inject extra
    commands (e.g. ``::set-output``) into the runner log.
    """
    return (str(value).replace("%", "%25")
            .replace("\r", "%0D").replace("\n", "%0A"))


def _gh_property(value: object) -> str:
    """Escape a workflow-command property value (also ``:`` and ``,``)."""
    return _gh_data(value).replace(":", "%3A").replace(",", "%2C")


# GitHub only surfaces a limited number of annotations per step in the
# UI; cap each kind and summarise the overflow in one final annotation.
MAX_ANNOTATIONS_PER_KIND = 50


def _annotations(kind: str, title: str, messages: list[str]) -> list[str]:
    lines = [f"::{kind} title={_gh_property(title)}::{_gh_data(m)}"
             for m in messages[:MAX_ANNOTATIONS_PER_KIND]]
    hidden = len(messages) - MAX_ANNOTATIONS_PER_KIND
    if hidden > 0:
        lines.append(
            f"::{kind} title={_gh_property(title)}::"
            f"… and {hidden} more (see --format json)")
    return lines


def render_github(diff: Diff) -> str:
    """Render GitHub Actions workflow commands (``--format github``).

    Regressions become ``::error`` annotations and warnings
    ``::warning`` ones, so they surface in the Actions UI and on the
    PR checks tab even when nobody opens the step log; a ``::notice``
    carries the headline metrics either way. Exit codes are unchanged,
    so the step still fails on regression.
    """
    data = diff.to_dict()
    b, a, d = data["before"], data["after"], data["delta"]
    summary = (
        f"events {b['events']}->{a['events']}, "
        f"tokens {b['total_tokens']:g}->{a['total_tokens']:g} "
        f"({_fmt_pct(d['total_tokens_pct'])}), "
        f"cost_usd {b['cost_usd']:.6f}->{a['cost_usd']:.6f} "
        f"({_fmt_pct(d['cost_usd_pct'])}), "
        f"latency_ms {b['latency_ms']:g}->{a['latency_ms']:g} "
        f"({_fmt_pct(d['latency_ms_pct'])}), "
        f"errors {b['errors']}->{a['errors']}")
    verdict = (f"{len(diff.regressions)} regression(s) over the "
               f"configured limits" if diff.regressions
               else "no regressions over the configured limits")
    lines = [f"::notice title={_gh_property('agent-run-diff')}::"
             f"{_gh_data(verdict + ': ' + summary)}"]
    lines += _annotations("warning", "agent-run-diff warning",
                          diff.warnings)
    lines += _annotations("error", "agent-run-diff regression",
                          diff.regressions)
    return "\n".join(lines)


def render_sarif(diff: Diff, after: str) -> str:
    """Render SARIF 2.1.0 (``--format sarif``) for code-scanning UIs.

    Regressions become ``error`` results and warnings ``warning`` ones,
    so uploading the file (e.g. GitHub's ``upload-sarif``) tracks agent
    regressions alongside static-analysis alerts, and a clean run's
    empty ``results`` clears the previous ones. A regression has no
    source line, so each result points at the candidate trace itself
    (``after``, line 1) — the artifact that regressed. The message
    hash in ``partialFingerprints`` keeps an alert's identity stable
    across runs while its numbers move. Exit codes are unchanged.
    """
    data = diff.to_dict()
    b, a, d = data["before"], data["after"], data["delta"]

    def result(rule_id: str, level: str, kind: str, message: str) -> dict:
        return {
            "ruleId": rule_id,
            "level": level,
            "kind": kind,
            "message": {"text": message},
            "locations": [{
                "physicalLocation": {
                    "artifactLocation": {"uri": after},
                    "region": {"startLine": 1},
                },
            }],
            "partialFingerprints": {
                "agentRunDiffMessage/v1": hashlib.sha256(
                    re.sub(r"[-+]?\d[\d,]*(?:\.\d+)?", "#", message)
                    .encode("utf-8")).hexdigest(),
            },
        }

    log = {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [{
            "tool": {"driver": {
                "name": "agent-run-diff",
                "version": __version__,
                "semanticVersion": __version__,
                "informationUri":
                    "https://github.com/SamantaRaichand1/agent-run-diff",
                "rules": [
                    {
                        "id": "regression",
                        "name": "AgentRunRegression",
                        "shortDescription": {"text":
                            "Agent run regressed over a configured limit"},
                        "fullDescription": {"text":
                            "Cost, latency, tokens, errors, or an eval "
                            "case crossed the configured regression "
                            "limit versus the baseline run."},
                        "defaultConfiguration": {"level": "error"},
                    },
                    {
                        "id": "warning",
                        "name": "AgentRunWarning",
                        "shortDescription": {"text":
                            "Agent run warning (not gated)"},
                        "fullDescription": {"text":
                            "A change worth seeing that does not fail "
                            "the gate: flaky cases, spread across "
                            "candidate runs, or a metric over its limit "
                            "without statistical significance."},
                        "defaultConfiguration": {"level": "warning"},
                    },
                ],
            }},
            "invocations": [{
                "executionSuccessful": True,
                "properties": {
                    "regressions": len(diff.regressions),
                    "warnings": len(diff.warnings),
                    "summary":
                        f"events {b['events']}->{a['events']}, "
                        f"tokens {b['total_tokens']:g}->{a['total_tokens']:g} "
                        f"({_fmt_pct(d['total_tokens_pct'])}), "
                        f"cost_usd {b['cost_usd']:.6f}->{a['cost_usd']:.6f} "
                        f"({_fmt_pct(d['cost_usd_pct'])}), "
                        f"latency_ms {b['latency_ms']:g}->{a['latency_ms']:g} "
                        f"({_fmt_pct(d['latency_ms_pct'])}), "
                        f"errors {b['errors']}->{a['errors']}",
                },
            }],
            "results":
                [result("regression", "error", "fail", m)
                 for m in diff.regressions]
                + [result("warning", "warning", "informational", m)
                   for m in diff.warnings],
        }],
    }
    return json.dumps(log, indent=2)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="agent-run-diff",
        description="Compare two LLM/agent run traces (JSONL) and gate regressions.",
    )
    parser.add_argument("before", help="baseline trace file, or a directory of baseline runs")
    parser.add_argument("after", help="candidate trace file, or a directory of candidate runs")
    parser.add_argument("--format", choices=["text", "json", "html", "markdown", "junit", "github", "sarif"], default="text")
    parser.add_argument("--max-cost-increase-pct", type=float, default=20.0)
    parser.add_argument("--max-latency-increase-pct", type=float, default=50.0)
    parser.add_argument("--max-token-increase-pct", type=float, default=20.0)
    parser.add_argument("--allow-new-errors", action="store_true")
    parser.add_argument("--no-per-case", action="store_true",
                        help="do not gate/report per eval case (case_id tags)")
    parser.add_argument("--no-per-prompt", action="store_true",
                        help="do not gate per prompt name across versions "
                             "(prompt_name/prompt_version tags)")
    parser.add_argument("--no-per-tool", action="store_true",
                        help="do not gate per tool present on both sides")
    parser.add_argument("--no-per-model", action="store_true",
                        help="do not gate per model present on both sides")
    parser.add_argument("--score-drop-tolerance", type=float, default=0.0,
                        help="allowed per-case score drop before it regresses "
                             "(default 0: any drop)")
    parser.add_argument("--significance-alpha", type=float, default=None,
                        metavar="ALPHA",
                        help="with a baseline and/or candidate directory, a "
                             "metric over its limit only regresses when "
                             "its p-value vs the baseline runs is <= ALPHA "
                             "(Mann-Whitney when both sides are directories; "
                             "empirical p=0.05 needs >=19 baseline runs); "
                             "otherwise it is a warning")
    args = parser.parse_args(argv)
    if (args.significance_alpha is not None
            and not 0.0 < args.significance_alpha < 1.0):
        parser.error("--significance-alpha must be between 0 and 1 (exclusive)")
    try:
        baseline = load_baseline(args.before)
        candidate = load_candidate(args.after)
        diff = diff_summaries(
            baseline.representative,
            candidate.representative,
            baseline=baseline,
            candidate=candidate,
            max_cost_increase_pct=args.max_cost_increase_pct,
            max_latency_increase_pct=args.max_latency_increase_pct,
            max_token_increase_pct=args.max_token_increase_pct,
            allow_new_errors=args.allow_new_errors,
            per_case=not args.no_per_case,
            per_prompt=not args.no_per_prompt,
            per_tool=not args.no_per_tool,
            per_model=not args.no_per_model,
            score_drop_tolerance=args.score_drop_tolerance,
            significance_alpha=args.significance_alpha,
        )
    except TraceError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.format == "json":
        print(json.dumps(diff.to_dict(), indent=2, default=str))
    elif args.format == "html":
        print(render_html(diff))
    elif args.format == "markdown":
        print(render_markdown(diff))
    elif args.format == "junit":
        print(render_junit(diff))
    elif args.format == "github":
        print(render_github(diff))
    elif args.format == "sarif":
        print(render_sarif(diff, args.after))
    else:
        print(render_text(diff))
    return 2 if diff.regressions else 0


if __name__ == "__main__":
    raise SystemExit(main())
