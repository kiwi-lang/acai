"""Trace store: audit runs (``<audit_dir>/<request_id>/``) as normalised records.

A run directory holds ``audit.json`` (event timeline + meta), optionally
``outcome.json`` (tallies written since the outcome work, plus user
feedback) and ``payload-*.json`` snapshots.  Older runs have no outcome;
for those a minimal one is derived from the event timeline so they can
still be scored.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Iterator

log = logging.getLogger(__name__)


@dataclass
class Trace:
    request_id: str
    started_at: float = 0.0
    duration_ms: float = 0.0
    status: str = "unknown"          # ok / error / limit / waiting / incomplete / unknown
    agent: str = ""
    graph: str = ""
    model: str = ""
    provider: str = ""
    prompt_hash: str = ""
    conversation: str = ""
    project: str = ""
    tool_calls: int = 0
    tool_errors: int = 0
    tools: dict[str, dict[str, int]] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    max_iterations_hit: int | None = None
    compressed: int = 0
    nodes: list[dict] = field(default_factory=list)
    feedback: int | None = None      # +1 / -1 from the UI
    feedback_comment: str = ""
    user_text: str = ""              # last user message (truncated)
    response_text: str = ""          # saved reply (truncated)
    derived: bool = False            # outcome reconstructed from events
    path: str = ""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _read_json(path: str) -> Any:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _derive_outcome(audit: dict) -> dict:
    """Best-effort outcome for runs recorded before ``outcome.json``."""
    events = audit.get("events") or []
    names = [e.get("event", "") for e in events if isinstance(e, dict)]
    errors = [str(e.get("error", ""))[:500] for e in events
              if isinstance(e, dict) and e.get("event") != "tool.error"
              and (e.get("event") == "error" or str(e.get("event", "")).endswith(".error"))]
    tools: dict[str, dict[str, int]] = {}
    for e in events:
        if isinstance(e, dict) and e.get("event") in ("tool.end", "tool.error"):
            name = str(e.get("tool") or e.get("tool_name") or e.get("name") or "?")
            stats = tools.setdefault(name, {"calls": 0, "errors": 0})
            stats["calls"] += 1
            if e.get("event") == "tool.error" or e.get("is_error") \
                    or str(e.get("result_preview", "")).startswith("[Tool error]"):
                stats["errors"] += 1
    tool_runs = [str(e.get("tool", "")) for e in events
                 if isinstance(e, dict) and e.get("event") == "tool.end"]
    if errors:
        status = "error"
    elif "response.saved" in names:
        status = "ok"
    elif tool_runs and tool_runs[-1].startswith("interaction_"):
        status = "waiting"  # paused on a question to the user
    elif "node.end" in names:
        status = "ok"
    else:
        status = "incomplete"
    return {
        "status": status,
        "tool_calls": sum(t["calls"] for t in tools.values()),
        "tool_errors": sum(t["errors"] for t in tools.values()),
        "tools": tools,
        "errors": errors[:20],
        "meta": audit.get("meta") or {},
    }


def _last_user_text(run_dir: str) -> str:
    """Last user message from the newest ``payload-prepare-*.json``."""
    try:
        names = sorted(n for n in os.listdir(run_dir) if n.startswith("payload-prepare"))
    except OSError:
        return ""
    for name in reversed(names):
        payload = _read_json(os.path.join(run_dir, name))
        msgs = payload.get("messages") if isinstance(payload, dict) else payload
        if isinstance(msgs, list):
            for m in reversed(msgs):
                if isinstance(m, dict) and m.get("role") == "user":
                    content = m.get("content")
                    return (content if isinstance(content, str) else json.dumps(content))[:2000]
    return ""


def load_trace(run_dir: str) -> Trace | None:
    """Load one run directory, or ``None`` if it is not an audit run."""
    audit = _read_json(os.path.join(run_dir, "audit.json"))
    outcome = _read_json(os.path.join(run_dir, "outcome.json"))
    if not isinstance(audit, dict) and not isinstance(outcome, dict):
        return None
    audit = audit if isinstance(audit, dict) else {}
    derived = False
    if not isinstance(outcome, dict):
        outcome = audit.get("outcome") if isinstance(audit.get("outcome"), dict) else None
    if outcome is None:
        outcome = _derive_outcome(audit)
        derived = True
    meta = {**(audit.get("meta") or {}), **(outcome.get("meta") or {})}
    fb = outcome.get("feedback") or {}
    response = _read_json(os.path.join(run_dir, "payload-response.json")) or {}
    rid = str(outcome.get("request_id") or audit.get("request_id") or os.path.basename(run_dir))
    try:
        rating = int(fb["rating"]) if isinstance(fb, dict) and "rating" in fb else None
    except (TypeError, ValueError):
        rating = None
    return Trace(
        request_id=rid,
        started_at=float(audit.get("started_at") or 0.0),
        duration_ms=float(outcome.get("total_duration_ms") or audit.get("total_duration_ms") or 0.0),
        status=str(outcome.get("status") or "unknown"),
        agent=str(meta.get("agent") or ""),
        graph=str(meta.get("graph") or ""),
        model=str(meta.get("model") or ""),
        provider=str(meta.get("provider") or ""),
        prompt_hash=str(meta.get("prompt_hash") or ""),
        conversation=str(meta.get("conversation") or ""),
        project=str(meta.get("project") or ""),
        tool_calls=int(outcome.get("tool_calls") or 0),
        tool_errors=int(outcome.get("tool_errors") or 0),
        tools=dict(outcome.get("tools") or {}),
        errors=[str(e) for e in outcome.get("errors") or []],
        max_iterations_hit=outcome.get("max_iterations_hit"),
        compressed=int(outcome.get("compressed") or 0),
        nodes=list(outcome.get("nodes") or []),
        feedback=rating,
        feedback_comment=str(fb.get("comment", "")) if isinstance(fb, dict) else "",
        user_text=_last_user_text(run_dir),
        response_text=str(response.get("text", ""))[:2000] if isinstance(response, dict) else "",
        derived=derived,
        path=run_dir,
    )


def iter_traces(audit_dir: str, *, since: float | None = None, limit: int | None = None,
                agent: str = "", model: str = "") -> Iterator[Trace]:
    """Runs in *audit_dir*, newest first, optionally filtered."""
    if not audit_dir or not os.path.isdir(audit_dir):
        return
    entries = []
    for name in os.listdir(audit_dir):
        path = os.path.join(audit_dir, name)
        if name == "latest" or os.path.islink(path) or not os.path.isdir(path):
            continue
        try:
            entries.append((os.path.getmtime(path), path))
        except OSError:
            continue
    count = 0
    for mtime, path in sorted(entries, reverse=True):
        if since is not None and mtime < since:
            break
        trace = load_trace(path)
        if trace is None:
            continue
        if agent and trace.agent != agent:
            continue
        if model and trace.model != model:
            continue
        yield trace
        count += 1
        if limit is not None and count >= limit:
            return
