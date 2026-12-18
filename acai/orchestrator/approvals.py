"""Parked runs: questions and approvals waiting for a user who isn't there.

When a run needs an answer (an Approve / Ask User node, a tool approval, an
``ask_user`` tool call) and nobody is connected to give it, or the user
doesn't answer within the input timeout, the run *parks* instead of being
denied:

1. its state is already in the conversation checkpoint (the graph saves it
   before asking);
2. :class:`RunParked` unwinds the run; the route records a pending approval
   here (``<workspace>/approvals/<id>.json``) and the run ends ``waiting``,
   which frees its worker slot;
3. the answer — from the Approvals page, the conversation's input route or
   the user's next chat message — goes into the checkpoint with
   :func:`apply_answer`, and the conversation resumes (in the background
   when nobody is watching).  The graph picks the stored answer up instead of
   asking again (``TaskGraph.preset_answers``).

Runs without a stored conversation (hook graphs, eval replays, ephemeral test
chats and task runs) can't be resumed, so they keep the old behaviour: the
question gets its default and approvals are denied.
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from typing import Any

log = logging.getLogger(__name__)

#: checkpoint key of a paused workflow (``tasks.dynamic.WORKFLOW_RESUME_KEY``)
WORKFLOW_RESUME_KEY = "workflow_resume"
#: preset answer key used when the question's id isn't known
ANY_QUESTION = "*"

PENDING, ANSWERED, RESUMED, FAILED, DISMISSED = (
    "pending", "answered", "resumed", "failed", "dismissed")


class RunParked(BaseException):
    """Unwinds a run that waits for an answer nobody can give now.

    A ``BaseException`` (like ``CancelledError``) so the ``except
    Exception`` blocks between the question and the route (node failure
    handlers, tool error handlers) let it through.
    """

    def __init__(self, conversation: str, request_id: str, ui_element: dict,
                 reason: str = "no user connected"):
        super().__init__(f"run parked on {request_id!r} ({reason})")
        self.conversation = conversation
        self.request_id = request_id
        self.ui_element = dict(ui_element or {})
        self.reason = reason


def can_park(conversation: str) -> bool:
    """Only stored conversations can be resumed later."""
    return bool(conversation) and not conversation.startswith("ephemeral-")


def request_id_of(ui_element: dict, fallback: str = "") -> str:
    """The id a question is known by (the same one ``InputRequest`` uses)."""
    return str(ui_element.get("id") or fallback or ui_element.get("type") or "ask")


# ----------------------------------------------------------------------
# Checkpoint answers
# ----------------------------------------------------------------------

def pending_question(chat: Any, conversation: str) -> dict | None:
    """What the conversation's checkpoint is waiting on, if anything.

    ``{"kind": "workflow", "request_id": ...}`` for a paused workflow node,
    ``{"kind": "approval" | "interaction", ...pending_interaction}`` for a
    tool loop.
    """
    if not conversation or chat is None:
        return None
    cp = chat.load_checkpoint(conversation)
    if not isinstance(cp, dict):
        return None
    state = cp.get(WORKFLOW_RESUME_KEY)
    if isinstance(state, dict):
        return {"kind": "workflow", "request_id": state.get("request_id", ""),
                "node_id": state.get("node_id", "")}
    pending = cp.get("pending_interaction")
    if isinstance(pending, dict):
        return {"kind": pending.get("kind") or "interaction", **pending}
    return None


def apply_answer(chat: Any, conversation: str, answer: str, request_id: str = "") -> bool:
    """Store *answer* in the checkpoint so the resumed run uses it.

    Returns False when the conversation isn't waiting on anything.
    """
    cp = chat.load_checkpoint(conversation) if chat is not None and conversation else None
    if not isinstance(cp, dict):
        return False
    state = cp.get(WORKFLOW_RESUME_KEY)
    if isinstance(state, dict):
        rid = request_id or state.get("request_id") or ANY_QUESTION
        state.setdefault("answers", {})[rid] = answer
    elif isinstance(cp.get("pending_interaction"), dict):
        cp["pending_interaction"]["answer"] = answer
    else:
        return False
    chat.save_checkpoint(conversation, cp)
    return True


def mark_parked(chat: Any, conversation: str, request_id: str) -> None:
    """Note in a paused workflow's state which question it waits on."""
    if chat is None or not conversation:
        return
    cp = chat.load_checkpoint(conversation)
    if isinstance(cp, dict) and isinstance(cp.get(WORKFLOW_RESUME_KEY), dict):
        cp[WORKFLOW_RESUME_KEY]["request_id"] = request_id
        chat.save_checkpoint(conversation, cp)


# ----------------------------------------------------------------------
# Store
# ----------------------------------------------------------------------

class ApprovalStore:
    """Pending and past approvals as JSON files under ``<workspace>/approvals``."""

    def __init__(self, workspace: str):
        self.dir = os.path.join(workspace, "approvals")

    def _path(self, aid: str) -> str:
        safe = "".join(c for c in aid if c.isalnum() or c in "-_")
        return os.path.join(self.dir, f"{safe}.json")

    def _write(self, rec: dict) -> dict:
        os.makedirs(self.dir, exist_ok=True)
        path = self._path(rec["id"])
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False, indent=1)
        os.replace(tmp, path)
        return rec

    def get(self, aid: str) -> dict | None:
        try:
            with open(self._path(aid), encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

    def list(self, status: str | None = None, conversation: str = "") -> list[dict]:
        """Newest first."""
        out = []
        try:
            names = os.listdir(self.dir)
        except OSError:
            return []
        for name in names:
            if not name.endswith(".json"):
                continue
            rec = self.get(name[:-5])
            if not rec:
                continue
            if status and rec.get("status") != status:
                continue
            if conversation and rec.get("conversation") != conversation:
                continue
            out.append(rec)
        out.sort(key=lambda r: r.get("created", 0), reverse=True)
        return out

    def pending_for(self, conversation: str) -> dict | None:
        found = self.list(PENDING, conversation=conversation)
        return found[0] if found else None

    def add(self, parked: RunParked, work: dict, *, route: str = "") -> dict:
        """Record a parked run (one pending record per conversation)."""
        ui = parked.ui_element
        for old in self.list(PENDING, conversation=parked.conversation):
            self.update(old["id"], status=DISMISSED, note="superseded by a newer question")
        spec = work.get("workflow_spec") if isinstance(work.get("workflow_spec"), dict) else {}
        graph = str(work.get("graph") or "")
        if not graph and spec.get("id"):
            graph = f"workflow:{spec['id']}"
        rec = {
            "id": time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6],
            "status": PENDING,
            "created": time.time(),
            "conversation": parked.conversation,
            "request_id": parked.request_id,
            "reason": parked.reason,
            "kind": "approval" if ui.get("type") == "confirm" else "question",
            "message": str(ui.get("message") or ui.get("question") or ""),
            "tool": ui.get("tool", ""),
            "args": ui.get("args"),
            "options": ui.get("options") or [],
            "allow_free_text": bool(ui.get("allow_free_text", ui.get("type") != "confirm")),
            "context": ui.get("context", ""),
            "origin": {
                "route": route,
                "graph": graph or "converse",
                "workflow": spec.get("name", ""),
                "agent": work.get("agent", ""),
                "project": work.get("project", ""),
                "provider": work.get("provider", ""),
                "task_id": work.get("task_id", ""),
            },
            "answer": None,
            "answered_at": None,
            "history": [],
        }
        log.info("run parked  conversation=%s  approval=%s  (%s)",
                 parked.conversation, rec["id"], parked.reason)
        return self._write(rec)

    def update(self, aid: str, note: str = "", **fields) -> dict | None:
        rec = self.get(aid)
        if rec is None:
            return None
        rec.update(fields)
        if "status" in fields or note:
            rec.setdefault("history", []).append(
                {"ts": time.time(), "status": rec.get("status"), "note": note})
        return self._write(rec)
