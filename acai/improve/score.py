"""Deterministic run scoring and per-(agent, model) summaries.

Rules, strongest signal first:

1. User feedback decides: 👍 → 1.0, 👎 → 0.0.
2. Run status: ``error`` 0.1, ``limit`` (tool-round cap hit) 0.2,
   ``incomplete`` 0.3, ``unknown`` 0.5.
3. A finished run (``ok``) starts at 0.9 and loses up to 0.6 for its
   tool-error ratio and 0.2 if a test/CI tool reported an error.

``label`` is ``good`` (≥ 0.7), ``bad`` (≤ 0.3) or ``mixed``; a run that
paused on a question to the user (``waiting``) is ``pending`` and left out
of averages.  Every
deduction is listed in ``reasons`` so a reflector (or a person) can see
why a run scored low.  An LLM-judge rubric can be layered on later; these
rules need no model.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from typing import Iterable

from acai.improve.traces import Trace

GOOD, BAD = 0.7, 0.3
_STATUS_SCORE = {"error": 0.1, "limit": 0.2, "incomplete": 0.3, "unknown": 0.5}
_TEST_TOOL = re.compile(r"(^|_)(test|tests|pytest|ci|check|lint)(_|$)")


@dataclass
class Score:
    request_id: str
    value: float
    label: str
    reasons: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


def _label(v: float) -> str:
    return "good" if v >= GOOD else "bad" if v <= BAD else "mixed"


def score_trace(t: Trace) -> Score:
    reasons: list[str] = []
    if t.feedback == 1:
        return Score(t.request_id, 1.0, "good", ["user 👍"])
    if t.feedback == -1:
        reasons.append("user 👎" + (f": {t.feedback_comment}" if t.feedback_comment else ""))
        return Score(t.request_id, 0.0, "bad", reasons)

    if t.status == "waiting":
        return Score(t.request_id, 0.5, "pending", ["waiting for the user's answer"])
    if t.status != "ok":
        value = _STATUS_SCORE.get(t.status, 0.5)
        if t.status == "limit":
            reasons.append(f"hit the tool-round limit ({t.max_iterations_hit})")
        elif t.status == "error":
            reasons.append("run failed: " + (t.errors[0][:200] if t.errors else "error"))
        else:
            reasons.append(f"status {t.status}")
        return Score(t.request_id, value, _label(value), reasons)

    value = 0.9
    if t.tool_calls:
        ratio = t.tool_errors / t.tool_calls
        if ratio:
            value -= 0.6 * ratio
            failing = sorted((n for n, s in t.tools.items() if s.get("errors")),
                             key=lambda n: -t.tools[n]["errors"])
            reasons.append(f"{t.tool_errors}/{t.tool_calls} tool calls failed"
                           + (f" ({', '.join(failing[:3])})" if failing else ""))
    test_fail = [n for n, s in t.tools.items() if _TEST_TOOL.search(n) and s.get("errors")]
    if test_fail:
        value -= 0.2
        reasons.append("test/CI tool errors: " + ", ".join(test_fail))
    value = round(max(0.0, min(1.0, value)), 3)
    return Score(t.request_id, value, _label(value), reasons)


@dataclass
class GroupSummary:
    agent: str
    model: str
    runs: int = 0
    mean_score: float = 0.0
    labels: dict[str, int] = field(default_factory=dict)
    statuses: dict[str, int] = field(default_factory=dict)
    tool_calls: int = 0
    tool_errors: int = 0
    failing_tools: dict[str, int] = field(default_factory=dict)
    feedback: dict[str, int] = field(default_factory=dict)
    worst: list[str] = field(default_factory=list)   # request ids, lowest score first

    def as_dict(self) -> dict:
        return asdict(self)


def summarize(scored: Iterable[tuple[Trace, Score]], *, worst: int = 5) -> list[GroupSummary]:
    """Group by (agent, model); sorted by mean score, worst group first."""
    groups: dict[tuple[str, str], list[tuple[Trace, Score]]] = defaultdict(list)
    for t, s in scored:
        groups[(t.agent or "?", t.model or "?")].append((t, s))
    out = []
    for (agent, model), items in groups.items():
        failing: Counter = Counter()
        for t, _ in items:
            for name, st in t.tools.items():
                if st.get("errors"):
                    failing[name] += int(st["errors"])
        fb = Counter("up" if t.feedback == 1 else "down" for t, _ in items if t.feedback in (1, -1))
        rated = [s.value for _, s in items if s.label != "pending"]
        ranked = sorted((ts for ts in items if ts[1].label != "pending"), key=lambda ts: ts[1].value)
        out.append(GroupSummary(
            agent=agent, model=model, runs=len(items),
            mean_score=round(sum(rated) / len(rated), 3) if rated else 0.0,
            labels=dict(Counter(s.label for _, s in items)),
            statuses=dict(Counter(t.status for t, _ in items)),
            tool_calls=sum(t.tool_calls for t, _ in items),
            tool_errors=sum(t.tool_errors for t, _ in items),
            failing_tools=dict(failing.most_common(5)),
            feedback=dict(fb),
            worst=[t.request_id for t, s in ranked if s.label != "good"][:worst],
        ))
    return sorted(out, key=lambda g: (g.mean_score, -g.runs))


def format_report(summaries: list[GroupSummary], scored: list[tuple[Trace, Score]],
                  *, failures: int = 10) -> str:
    """Markdown report: one row per (agent, model), then the worst runs."""
    if not scored:
        return "No runs found in the audit directory."
    lines = [f"**{len(scored)} runs**, "
             f"{sum(1 for _, s in scored if s.label == 'bad')} bad, "
             f"{sum(1 for t, _ in scored if t.feedback is not None)} rated by the user.",
             "",
             "| agent | model | runs | mean | good/mixed/bad/pending | tool errors | 👍/👎 | failing tools |",
             "|---|---|---:|---:|---|---:|---|---|"]
    for g in summaries:
        lab = g.labels
        tools = ", ".join(f"{n}×{c}" for n, c in g.failing_tools.items()) or "–"
        lines.append(
            f"| {g.agent} | {g.model} | {g.runs} | {g.mean_score:.2f} | "
            f"{lab.get('good', 0)}/{lab.get('mixed', 0)}/{lab.get('bad', 0)}/{lab.get('pending', 0)} | "
            f"{g.tool_errors}/{g.tool_calls} | {g.feedback.get('up', 0)}/{g.feedback.get('down', 0)} | "
            f"{tools} |")
    bad = sorted((ts for ts in scored if ts[1].label in ("bad", "mixed")), key=lambda ts: ts[1].value)
    if bad:
        lines += ["", "**Lowest-scoring runs**", ""]
        for t, s in bad[:failures]:
            ask = (t.user_text or "").strip().replace("\n", " ")[:80]
            lines.append(f"- `{t.request_id}` {s.value:.2f} ({t.agent or '?'}): "
                         f"{'; '.join(s.reasons) or s.label}" + (f" · asked: “{ask}”" if ask else ""))
    return "\n".join(lines)
