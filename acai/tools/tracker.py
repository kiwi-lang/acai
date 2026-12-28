"""Tracker tools for ACAI agents: file what they find along the way.

An agent working a ticket often runs into a problem the ticket is not about
(a crash, a wrong doc, a missing test).  Fixing it in place widens the
ticket's diff; ignoring it loses it.  :func:`file_ticket` files it as a new
ticket of the same project instead, linked to the ticket being worked.

Project, ticket and role come from the run (the tool context), so the agent
gives only what it found.
"""

from __future__ import annotations

import json
import logging
import re

import requests as http

from acai.orchestrator.context import current_context
from acai.orchestrator.tools import tool

log = logging.getLogger(__name__)

#: tickets one ticket's runs may file (a run that files more is off track)
MAX_PER_TICKET = 3
#: states of tickets that are over: a duplicate there is no duplicate
_CLOSED = {"done", "closed", "wontfix", "cancelled", "canceled", "rejected"}


def _norm(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()


def _similar(a: str, b: str) -> bool:
    a, b = _norm(a), _norm(b)
    if not a or not b:
        return False
    if a == b or (len(a) > 20 and (a in b or b in a)):
        return True
    wa, wb = set(a.split()), set(b.split())
    return len(wa & wb) / max(1, min(len(wa), len(wb))) >= 0.8 and min(len(wa), len(wb)) >= 4


@tool(permissions=("write",), resources=("tracker:create",))
def file_ticket(title: str, description: str, priority: int = 0) -> str:
    """File a new ticket for a problem you found that is NOT part of your ticket.

    Use it instead of fixing an unrelated bug, crash, wrong doc or missing test
    in your change: your diff stays on your ticket, and the problem is not lost.
    It goes to the project's first state (backlog), linked to your ticket. At most
    3 per ticket; an open ticket with the same title is not filed twice.

    Args:
        title: Short summary of the problem (what is wrong, where).
        description: Where it is (file:line), how to see it (command, input, output), and what you expected.
        priority: Higher is more urgent; 0 = normal.
    """
    ctx = current_context()
    extra = (ctx.extra if ctx else {}) or {}
    project = (ctx.project if ctx else "") or ""
    parent = str(extra.get("ticket", "") or "")
    role = str(extra.get("role", "") or "")
    base = str(extra.get("orchestrator_url", "") or "")
    if ctx is not None and ctx.client is not None:
        base = ctx.client.base_url
    if not project or not base:
        return json.dumps({"error": "file_ticket works only in a project run (no project here)"})
    if not title.strip() or len(description.strip()) < 30:
        return json.dumps({"error": "give a title and a description (where it is, how to see it)"})
    url = base.rstrip("/") + "/tracker"
    try:
        board = http.get(f"{url}/projects/{project}/board", timeout=15).json()
        tickets = [(state, t) for state, ts in (board.get("columns") or {}).items()
                   for t in ts]
        for state, t in tickets:
            if state not in _CLOSED and _similar(title, t.get("title", "")):
                return json.dumps({"filed": False, "duplicate": t.get("id"),
                                   "title": t.get("title"), "state": state,
                                   "note": "already tracked: not filed again"})
        if parent:
            mine = [t for _, t in tickets if (t.get("ext") or {}).get("source") == parent]
            if len(mine) >= MAX_PER_TICKET:
                return json.dumps({"error": f"this ticket already filed {len(mine)} tickets "
                                            f"(max {MAX_PER_TICKET}): stay on your ticket"})
        body = description.strip()
        if parent:
            body += f"\n\n_Found while working {parent}" + (f" as {role}" if role else "") + "._"
        author = f"acai/{role}" if role else (ctx.agent if ctx else "") or "acai"
        resp = http.post(f"{url}/projects/{project}/tasks", json={
            "title": title.strip(), "description": body, "priority": int(priority or 0),
            "labels": ["found-by-agent"], "author": author, "source": parent,
        }, timeout=15)
        task = resp.json()
        if resp.status_code >= 400 or not task.get("id"):
            return json.dumps({"error": task.get("error") or f"HTTP {resp.status_code}"})
        if parent:
            http.post(f"{url}/tasks/{parent}/notes", json={
                "body": f"filed {task['id'][:8]}: {title.strip()}", "author": author,
                "role": role, "kind": "comment"}, timeout=15)
        return json.dumps({"filed": True, "id": task["id"], "state": task.get("status", ""),
                           "note": "filed; carry on with your own ticket"})
    except (http.RequestException, ValueError) as exc:
        log.exception("tracker.file_ticket failed")
        return json.dumps({"error": f"tracker unreachable: {exc}"})
