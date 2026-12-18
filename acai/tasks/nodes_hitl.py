"""Human-in-the-loop and memory nodes.

* **Ask User** — show a question (with options) and wait for the answer.
* **Approve** — ask for a yes/no decision and branch on it (put it in front
  of a *Shell* or *Run Tool Call* node).
* **Notify** — a toast that does not wait.
* **Memory Search** / **Forget** / **Memory Sync** — the memory index as
  nodes (``retrieve_memory`` / ``write_memory`` / ``remember_summary`` live
  in :mod:`acai.tasks.nodes`).

Ask User and Approve *pause* the workflow: the executor saves the workflow
state before they run, so after a disconnect the next turn starts again at
the question (see ``DynamicGraph._save_workflow_resume``).  With nobody
connected (or no answer in time) the run *parks*: it ends ``waiting`` and the
question shows on the Approvals page; answering it resumes the run (see
:mod:`acai.orchestrator.approvals`).  Ask User with a ``default`` and Approve
with ``headless: deny|approve`` answer by themselves instead of parking.
"""

from __future__ import annotations

import asyncio
import json
import logging

from acai.tasks.nodes import Colors, NodeContext, NodeType, Pin, register
from acai.tasks.nodes_agent import as_bool, as_int, as_list, value

log = logging.getLogger(__name__)

HITL_COLOR = "#ed8936"
MEMORY_COLOR = Colors.cyan


def _options(raw) -> list[dict]:
    out = []
    for i, item in enumerate(as_list(raw)):
        if isinstance(item, dict) and item.get("label"):
            out.append({"id": str(item.get("id") or f"opt{i}"), "label": str(item["label"])})
        elif isinstance(item, str):
            out.append({"id": f"opt{i}", "label": item})
    return out


def _headless(ctx: NodeContext) -> bool:
    graph = ctx.graph
    return not (getattr(graph, "input_queue", None) and getattr(graph, "conversation", ""))


@register
class AskUserNode(NodeType):
    """Ask the user a question and wait for the answer."""

    type = "ask_user"
    label = "Ask User"
    accent = HITL_COLOR
    description = "Question with options; waits for the answer"
    category = "Interaction"
    pauses = True
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_question", "question", Colors.green, "left", pin_type="string",
                 optional=False),
        Pin.data("data_options", "options", Colors.amber, "left", pin_type="any"),
        Pin.data("data_allow_free_text", "allow_free_text", Colors.pink, "left", pin_type="bool"),
        Pin.data("data_context", "context", Colors.green, "left", pin_type="any"),
        Pin.data("data_default", "default", Colors.green, "left", pin_type="string"),
        Pin.data("data_answer", "answer", Colors.green, "right", pin_type="string"),
        Pin.data("data_timed_out", "timed_out", Colors.red, "right", pin_type="bool"),
    ]

    async def execute(self, ctx: NodeContext):
        question = str(value(ctx, "question", "") or "")
        default = str(value(ctx, "default", "") or "")
        rid = f"ask-{ctx.node_id}"
        preset = ctx.graph.take_preset_answer(rid)
        if preset is not None:
            yield {"type": "output", "data": {"answer": preset, "timed_out": False}}
            return
        if _headless(ctx) and default:
            yield {"type": "output", "data": {"answer": default, "timed_out": False}}
            return
        context = value(ctx, "context", "")
        if not isinstance(context, str):
            context = json.dumps(context, ensure_ascii=False, default=str)[:2000]
        ui = {
            "type": "ask",
            "id": rid,
            "question": question,
            "options": _options(value(ctx, "options")),
            "allow_free_text": as_bool(value(ctx, "allow_free_text", True), True),
            "select_mode": "single",
            "context": context,
        }
        box: dict = {}
        async for ev in ctx.graph.ask_user(ui, out=box, request_id=ui["id"], park=True):
            yield {"type": "event", "data": ev}
        yield {"type": "output", "data": {"answer": box.get("answer", "") or default,
                                          "timed_out": bool(box.get("timed_out"))}}


@register
class ApproveNode(NodeType):
    """Ask for approval and branch: ``approved`` / ``denied``.

    ``details`` (e.g. a tool call or a command) is shown under the
    message.  ``headless`` decides when no user is connected: ``park``
    (default: wait on the Approvals page), ``deny`` or ``approve``.
    """

    type = "approve"
    label = "Approve"
    accent = HITL_COLOR
    description = "Yes/no approval gate"
    category = "Interaction"
    pauses = True
    pins = [
        Pin.exec_in(),
        Pin.exec("exec_approved", "approved", Colors.green, "right"),
        Pin.exec("exec_denied", "denied", Colors.red, "right"),
        Pin.data("data_message", "message", Colors.green, "left", pin_type="string"),
        Pin.data("data_details", "details", Colors.amber, "left", pin_type="any"),
        Pin.data("data_headless", "headless", Colors.pink, "left", pin_type="string",
                 choices=("park", "deny", "approve")),
        Pin.data("data_approved", "approved", Colors.pink, "right", pin_type="bool"),
        Pin.data("data_comment", "comment", Colors.green, "right", pin_type="string"),
    ]

    async def execute(self, ctx: NodeContext):
        from acai.tasks.graph import is_affirmative

        message = str(value(ctx, "message", "") or "Approve?")
        details = value(ctx, "details", "")
        if details not in ("", None):
            text = details if isinstance(details, str) else json.dumps(
                details, ensure_ascii=False, indent=1, default=str)
            if len(text) > 1500:
                text = text[:1500] + "…"
            message = f"{message}\n\n{text}"
        rid = f"approve-{ctx.node_id}"
        mode = str(value(ctx, "headless", "park") or "park")
        preset = ctx.graph.take_preset_answer(rid)
        if preset is not None:
            comment = preset
            ok = is_affirmative(comment)
        elif _headless(ctx) and mode in ("deny", "approve"):
            ok = mode == "approve"
            comment = "approved (headless)" if ok else "denied (no user connected)"
        else:
            ui = {
                "type": "confirm",
                "id": rid,
                "message": message,
                "options": [{"id": "yes", "label": "Approve"}, {"id": "no", "label": "Deny"}],
            }
            box: dict = {}
            async for ev in ctx.graph.ask_user(ui, out=box, request_id=rid, park=True):
                yield {"type": "event", "data": ev}
            comment = str(box.get("answer", "")) or "denied (no user connected)"
            ok = is_affirmative(comment)
        ctx.graph.audit.record("node.approval", phase="node", node_id=ctx.node_id,
                               approved=ok, comment=comment[:200])
        yield {"type": "output", "data": {
            "approved": ok, "comment": comment,
            "_exec": "exec_approved" if ok else "exec_denied",
        }}


@register
class NotifyNode(NodeType):
    """Show a toast; does not wait."""

    type = "notify"
    label = "Notify"
    accent = HITL_COLOR
    description = "Toast notification"
    category = "Interaction"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_message", "message", Colors.green, "left", pin_type="string",
                 optional=False),
        Pin.data("data_title", "title", Colors.green, "left", pin_type="string"),
        Pin.data("data_level", "level", Colors.green, "left", pin_type="string",
                 choices=("info", "success", "warning", "error")),
    ]

    async def execute(self, ctx: NodeContext):
        level = str(value(ctx, "level", "info"))
        if level not in ("info", "success", "warning", "error"):
            level = "info"
        ui = {"type": "notify", "message": str(value(ctx, "message", "") or ""),
              "level": level, "title": str(value(ctx, "title", "") or "")}
        ev = {"event_type": "interaction", "data": {"ui_element": ui}}
        graph = ctx.graph
        if getattr(graph, "tracker", None) and getattr(graph, "stream_id", ""):
            graph.tracker.push(graph.stream_id, ev)
        yield {"type": "event", "data": ev}
        yield {"type": "output", "data": {}}


# ===================================================================
# Memory
# ===================================================================

def _workspace(ctx: NodeContext) -> str:
    return getattr(getattr(ctx.graph, "config", None), "workspace", "") or ""


@register
class MemorySearchNode(NodeType):
    """Search memory (hybrid keyword + vector) and return the hits.

    ``hits`` is a list of ``{doc_id, title, text, score, kind, source,
    path}``; ``text`` is the hits rendered as context for a prompt.
    """

    type = "memory_search"
    label = "Memory Search"
    accent = MEMORY_COLOR
    description = "Search the memory index"
    category = "Memory"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_query", "query", Colors.green, "left", pin_type="any", optional=False),
        Pin.data("data_mode", "mode", Colors.green, "left", pin_type="string",
                 choices=("hybrid", "fts", "vector")),
        Pin.data("data_limit", "limit", Colors.amber, "left", pin_type="int"),
        Pin.data("data_kind", "kind", Colors.green, "left", pin_type="string"),
        Pin.data("data_hits", "hits", Colors.amber, "right", pin_type="json"),
        Pin.data("data_text", "text", Colors.green, "right", pin_type="string"),
        Pin.data("data_count", "count", Colors.amber, "right", pin_type="int"),
    ]

    async def execute(self, ctx: NodeContext):
        from acai.memory import service as memory

        query = value(ctx, "query", "")
        if isinstance(query, dict):
            query = query.get("content", "")
        query = str(query or "").strip()
        if not query or not memory.enabled():
            yield {"type": "output", "data": {"hits": [], "text": "", "count": 0}}
            return
        workspace = _workspace(ctx)
        project = ctx.work.get("project", "") or ""
        limit = max(1, as_int(value(ctx, "limit", 5), 5))
        mode = str(value(ctx, "mode", "hybrid"))
        if mode not in ("hybrid", "fts", "vector"):
            mode = "hybrid"
        kind = str(value(ctx, "kind", "") or "")

        def _search():
            memory.sync(workspace, project=project)
            idx = memory.workspace_index(workspace)
            where = {"kind": kind} if kind else None
            hits = idx.search(query, limit * 3, mode=mode, where=where)
            return [h for h in hits if h.chunk.project in ("", project)][:limit]

        try:
            hits = await asyncio.to_thread(_search)
        except Exception as exc:  # noqa: BLE001 — a broken index must not end the run
            log.warning("memory search failed: %s", exc)
            yield {"type": "warning", "data": {"node_id": ctx.node_id,
                                               "message": f"Memory search failed: {exc}"}}
            hits = []
        items = [{"doc_id": h.chunk.doc_id, "title": h.chunk.title, "text": h.chunk.text,
                  "score": round(float(h.score), 6), "kind": h.chunk.kind,
                  "source": h.chunk.source, "path": (h.chunk.meta or {}).get("path", "")
                  if isinstance(getattr(h.chunk, "meta", None), dict) else ""}
                 for h in hits]
        yield {"type": "output", "data": {"hits": items, "text": memory.format_context(hits),
                                          "count": len(items)}}


@register
class ForgetMemoryNode(NodeType):
    """Delete a memory note by name (in the current project or global scope)."""

    type = "memory_forget"
    label = "Forget"
    accent = MEMORY_COLOR
    description = "Delete a memory note"
    category = "Memory"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_name", "name", Colors.green, "left", pin_type="string", optional=False),
        Pin.data("data_scope", "scope", Colors.green, "left", pin_type="string"),
        Pin.data("data_deleted", "deleted", Colors.pink, "right", pin_type="bool"),
    ]

    async def execute(self, ctx: NodeContext):
        from acai.memory import service as memory

        name = str(value(ctx, "name", "") or "")
        scope = str(value(ctx, "scope", "") or ctx.work.get("project", "") or "_global")
        deleted = False
        if name:
            deleted = await asyncio.to_thread(memory.delete_note, _workspace(ctx), scope, name)
            if not deleted and scope != "_global":
                deleted = await asyncio.to_thread(memory.delete_note, _workspace(ctx),
                                                  "_global", name)
        yield {"type": "event", "data": {"event_type": "memory_forget", "data": {
            "node_id": ctx.node_id, "name": name, "deleted": deleted}}}
        yield {"type": "output", "data": {"deleted": deleted}}


@register
class MemorySyncNode(NodeType):
    """Re-index the knowledge base, notes and the current project's docs."""

    type = "memory_sync"
    label = "Memory Sync"
    accent = MEMORY_COLOR
    description = "Re-index memory now"
    category = "Memory"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_force", "force", Colors.pink, "left", pin_type="bool"),
        Pin.data("data_report", "report", Colors.amber, "right", pin_type="json"),
    ]

    async def execute(self, ctx: NodeContext):
        from acai.memory import service as memory

        project = ctx.work.get("project", "") or ""
        project_path = ""
        try:
            project_path = ctx.graph._resolve_project_path()
        except Exception:  # noqa: BLE001
            project_path = ""
        report = await asyncio.to_thread(
            memory.sync, _workspace(ctx), project=project, project_path=project_path,
            force=as_bool(value(ctx, "force", True), True))
        yield {"type": "output", "data": {"report": report}}
