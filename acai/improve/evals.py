"""Offline eval suite and the gate that promotes or rejects proposals.

Cases are JSON files (a list, or ``{"cases": [...]}``) in
``acai/improve/evals/`` and ``<workspace>/improve/evals/``::

    {"id": "arith-1", "agent": "*", "message": "What is 12 * 12? Reply with the number.",
     "checks": [{"type": "contains", "value": "144"}]}

``agent`` is an agent name or ``"*"`` (any agent).  Check types:
``contains`` / ``not_contains`` (case-insensitive), ``regex``, ``json``
(the reply parses as JSON), ``max_tool_calls`` (``value``),
``no_tool_errors``, ``no_error``.  A case's score is the share of checks
that pass; it passes when all do.

:func:`gate` compares a candidate run with the baseline: **rejected** if
any case that passed now fails or the mean score drops by more than the
tolerance; **inconclusive** if no case passes on either side (nothing was
measured); otherwise **accepted**.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
from dataclasses import asdict, dataclass, field
from typing import Any, Awaitable, Callable

log = logging.getLogger(__name__)

BUILTIN_EVALS = os.path.join(os.path.dirname(__file__), "evals")


@dataclass
class EvalCase:
    id: str
    message: str
    agent: str = "*"
    checks: list[dict] = field(default_factory=list)


@dataclass
class RunOutput:
    reply: str = ""
    tool_calls: int = 0
    tool_errors: int = 0
    error: str = ""


@dataclass
class CaseResult:
    id: str
    score: float
    passed: bool
    failures: list[str] = field(default_factory=list)
    reply: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


# ── loading ──────────────────────────────────────────────────────────

def load_cases(*dirs: str) -> list[EvalCase]:
    """Cases from ``*.json`` files in *dirs* (later ids override earlier)."""
    by_id: dict[str, EvalCase] = {}
    for d in dirs:
        if not d or not os.path.isdir(d):
            continue
        for name in sorted(os.listdir(d)):
            if not name.endswith(".json"):
                continue
            try:
                with open(os.path.join(d, name), encoding="utf-8") as f:
                    data = json.load(f)
            except (OSError, ValueError):
                log.warning("evals: cannot read %s", name)
                continue
            for c in data.get("cases", []) if isinstance(data, dict) else data:
                if isinstance(c, dict) and c.get("id") and c.get("message"):
                    by_id[str(c["id"])] = EvalCase(
                        id=str(c["id"]), message=str(c["message"]),
                        agent=str(c.get("agent") or "*"),
                        checks=[k for k in c.get("checks") or [] if isinstance(k, dict)])
    return list(by_id.values())


def cases_for(cases: list[EvalCase], agent: str) -> list[EvalCase]:
    return [c for c in cases if c.agent in ("*", agent)]


# ── checking ─────────────────────────────────────────────────────────

def _check(check: dict, out: RunOutput) -> str | None:
    """``None`` when the check passes, else a short failure reason."""
    kind, value = check.get("type"), check.get("value")
    reply = out.reply or ""
    if kind == "contains":
        return None if str(value).lower() in reply.lower() else f"reply lacks {value!r}"
    if kind == "not_contains":
        return None if str(value).lower() not in reply.lower() else f"reply contains {value!r}"
    if kind == "regex":
        try:
            return None if re.search(str(value), reply, re.S) else f"reply does not match /{value}/"
        except re.error as exc:
            return f"bad regex: {exc}"
    if kind == "json":
        text = reply.strip()
        fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
        try:
            json.loads(fence.group(1) if fence else text)
            return None
        except ValueError:
            return "reply is not JSON"
    if kind == "max_tool_calls":
        return None if out.tool_calls <= int(value or 0) else f"{out.tool_calls} tool calls > {value}"
    if kind == "no_tool_errors":
        return None if not out.tool_errors else f"{out.tool_errors} tool errors"
    if kind == "no_error":
        return None if not out.error else f"run error: {out.error[:120]}"
    return f"unknown check {kind!r}"


def evaluate(case: EvalCase, out: RunOutput) -> CaseResult:
    checks = case.checks or [{"type": "no_error"}]
    failures = [r for r in (_check(c, out) for c in checks) if r]
    if out.error and not any(c.get("type") == "no_error" for c in checks):
        failures.append(f"run error: {out.error[:120]}")
    score = round(1 - min(len(failures), len(checks)) / len(checks), 3)
    return CaseResult(case.id, score, not failures, failures, (out.reply or "")[:500])


# ── gate ─────────────────────────────────────────────────────────────

def mean(results: list[CaseResult]) -> float:
    return round(sum(r.score for r in results) / len(results), 3) if results else 0.0


def gate(baseline: list[CaseResult], candidate: list[CaseResult], *,
         tolerance: float = 0.0) -> tuple[str, str]:
    """``(decision, reason)``; decision is accepted / rejected / inconclusive."""
    if not baseline or not candidate:
        return "inconclusive", "no eval cases ran"
    before = {r.id: r for r in baseline}
    regressions = [r.id for r in candidate if r.id in before and before[r.id].passed and not r.passed]
    b, c = mean(baseline), mean(candidate)
    if regressions:
        return "rejected", f"regressed on {', '.join(regressions)} (mean {b:.2f} → {c:.2f})"
    if c < b - tolerance:
        return "rejected", f"mean score dropped {b:.2f} → {c:.2f}"
    if not any(r.passed for r in baseline) and not any(r.passed for r in candidate):
        return "inconclusive", f"no case passes before or after (mean {b:.2f} → {c:.2f})"
    gained = [r.id for r in candidate if r.id in before and r.passed and not before[r.id].passed]
    return "accepted", (f"mean {b:.2f} → {c:.2f}"
                        + (f"; now passes {', '.join(gained)}" if gained else "; no regression"))


# ── running cases through the harness ───────────────────────────────

Runner = Callable[[EvalCase, Any], Awaitable[RunOutput]]


def graph_runner(worker, *, config, tool_registry=None, projects=None,
                 workflow: str = "converse") -> Runner:
    """Run a case as one turn of a built-in workflow on *worker*.

    Each case gets a throwaway chat store and **no audit trail**, so eval
    runs never show up as traces for the improvement loop.  Tools are off
    unless a *tool_registry* is given.
    """
    from acai.orchestrator.chat import ChatStore
    from acai.tasks.dynamic import DynamicGraph

    wf_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "workflows", workflow)
    with open(os.path.join(wf_dir, "definition.json"), encoding="utf-8") as f:
        spec_json = f.read()

    async def run(case: EvalCase, agent_store) -> RunOutput:
        with tempfile.TemporaryDirectory(prefix="acai-eval-") as tmp:
            chat = ChatStore(tmp)
            conv = chat.create(title=f"eval {case.id}")
            chat.append(conv.id, {"role": "user", "content": case.message})
            work = {"message": case.message, "conversation": conv.id,
                    "agent": case.agent if case.agent != "*" else "default",
                    "spec_path": chat._msg_path(conv.id), "stream_id": "",
                    "workflow_spec": json.loads(spec_json), "workflow_dir": wf_dir}
            graph = DynamicGraph.from_work(
                worker, work, agent_store=agent_store, chat=chat, config=config,
                tracker=None, projects=projects, tool_registry=tool_registry)
            out = RunOutput()
            try:
                async for ev in graph.run(work):
                    et, data = ev.get("event_type", ""), ev.get("data") or {}
                    if et == "tool_end" or et.endswith("_tool_end"):
                        out.tool_calls += 1
                        if str(data.get("result_preview", "")).startswith("[Tool error]"):
                            out.tool_errors += 1
                    elif et == "error":
                        out.error = str(data.get("message") or data.get("error") or "error")
            except Exception as exc:  # noqa: BLE001 — a crashing case is a failed case
                out.error = str(exc)
            replies = [m for m in chat.read(conv.id) if m.get("role") == "assistant"]
            out.reply = str(replies[-1].get("content", "")) if replies else ""
            return out

    return run


async def run_suite(runner: Runner, cases: list[EvalCase], agent_store, *,
                    agent: str = "") -> list[CaseResult]:
    results = []
    for case in cases:
        if agent and case.agent == "*":
            case = EvalCase(case.id, case.message, agent, case.checks)
        results.append(evaluate(case, await runner(case, agent_store)))
    return results
