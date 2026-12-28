"""``code_batch``: several tool calls in one turn, run by the harness.

The lython solver runs (2026-12-28) spent ~660 model turns per ticket, most of
them one small call each (read a range, grep, read the next range, edit, build).
Every turn re-sends the context and waits for the model. A batch lets the model
send a script of calls it already knows it wants (read three files, apply the
edits, build) and get every result back in one tool result.

The tool is declared in :mod:`acai.tools.code` (``batch``) so it has a schema,
but :meth:`TaskGraph.execute_tool_call` expands it: each inner call goes through
``execute_tool_call`` itself, so the agent's allow-list, scope checks, sandbox
routing, approval / loop-guard hooks and audit spans apply to it as to a call
the model made directly. Inner calls write no conversation rows of their own:
the batch is one call and one result in the transcript.
"""

from __future__ import annotations

import json
from typing import Any

TOOL_NAME = "code_batch"
MAX_CALLS = 20
PER_CALL_CHARS = 12500   # above ToolOutputHook's 12000: its excerpt + read ref survive
TOTAL_CHARS = 48000

# never inside a batch: the batch itself, and tools that talk to the user or
# start agents (they need their own turn)
_REFUSED_PREFIXES = ("code_batch", "subagent_", "ui_", "interaction_", "session_ask")


def parse_calls(args: dict) -> tuple[list[tuple[str, dict]], str]:
    """``([(tool, args)], error)`` from the batch's arguments."""
    calls = args.get("calls")
    if isinstance(calls, str):
        try:
            calls = json.loads(calls)
        except json.JSONDecodeError as exc:
            return [], f"calls is not valid JSON: {exc}"
    if not isinstance(calls, list) or not calls:
        return [], 'calls must be a non-empty list of {"tool": name, "args": {...}}'
    if len(calls) > MAX_CALLS:
        return [], f"at most {MAX_CALLS} calls per batch (got {len(calls)}): split it"
    out: list[tuple[str, dict]] = []
    for i, c in enumerate(calls, 1):
        if not isinstance(c, dict):
            return [], f"call {i} is not an object"
        name = c.get("tool") or c.get("name") or (c.get("function") or {}).get("name") or ""
        a = c.get("args", c.get("arguments", c.get("parameters", {})))
        if isinstance(a, str):
            try:
                a = json.loads(a) if a.strip() else {}
            except json.JSONDecodeError as exc:
                return [], f"call {i} ({name}): args is not valid JSON: {exc}"
        if not isinstance(name, str) or not name:
            return [], f"call {i} has no tool name"
        if not isinstance(a, dict):
            return [], f"call {i} ({name}): args must be an object"
        if name.startswith(_REFUSED_PREFIXES):
            return [], f"call {i}: {name} cannot run inside a batch"
        out.append((name, a))
    return out, ""


def failed(result: str) -> bool:
    """True when a tool result reports a failure."""
    head = result.lstrip()[:200]
    if head.startswith(("[Tool error]", "[Denied", "[Skipped]", "[Not run]", "Error:")):
        return True
    if head.startswith("{"):
        try:
            data = json.loads(result)
        except (json.JSONDecodeError, ValueError):
            return False
        if isinstance(data, dict):
            if data.get("error"):
                return True
            if data.get("ok") is False or data.get("passed") is False:
                return True
            if isinstance(data.get("returncode"), int) and data["returncode"] != 0:
                return True
    return False


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    keep = limit - 200
    return (text[: keep * 2 // 3] + f"\n… [{len(text) - keep} chars cut: rerun this call alone for all of it] …\n"
            + text[-keep // 3:])


def call_id(parent: str, index: int) -> str:
    return f"{parent or 'batch'}.{index}"


def format_results(calls: list[tuple[str, dict]], results: list[Any], stopped_at: int | None) -> str:
    """One text block: a header line per call, then its result."""
    parts: list[str] = []
    budget = TOTAL_CHARS
    for i, (name, args) in enumerate(calls, 1):
        brief = json.dumps(args, ensure_ascii=False)
        if len(brief) > 160:
            brief = brief[:157] + "..."
        if i <= len(results):
            res = results[i - 1]
            status = "FAILED" if failed(res) else "ok"
            body = _clip(res, min(PER_CALL_CHARS, max(budget, 600)))
            budget -= len(body)
            parts.append(f"=== [{i}/{len(calls)}] {name} {brief} → {status}\n{body}")
        else:
            parts.append(f"=== [{i}/{len(calls)}] {name} {brief} → not run (call {stopped_at} failed)")
    return "\n\n".join(parts)
