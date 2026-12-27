"""Workflow event handlers: prologues and epilogues drawn in the graph.

A workflow may hold, next to its Start node, **Event** nodes (``on_event``).
Each is a second entry point: when its event happens during a run of that
workflow, the chain wired from the Event node runs, with the event's
values on the node's output pins.  A **Hook Return** node in the chain
hands back what to change (new tool args, a rewritten result, retry a
failed node on another provider, …).

Events (:data:`EVENTS`):

=================  =========================================================
``workflow.start``  before the first node
``workflow.end``    after the last node (``ok`` false when the run failed)
``task.start``      before the first node, when the run works on a task
``task.end``        after the last node of a task run (replaces the built-in
                    commit & push: see :func:`has_handlers`)
``tool.before``     before a tool runs: ``allow`` / ``skip`` / ``deny`` /
                    ``ask``, or new ``args``
``tool.after``      after a tool ran: a new ``result`` text
``llm.before``      before a model call: new ``messages`` / ``payload``
``llm.after``       after a model reply: new ``text`` / ``tool_calls``
``node.error``      a node failed after its own retries: ``retry`` (on
                    ``provider`` after ``delay`` s), ``continue`` or ``stop``
=================  =========================================================

An Event node filters with ``tool`` and ``path`` (globs, ``|`` separated;
for tool events), ``node`` (a glob on the failed node's id or type, for
``node.error``) and ``when`` (``ok`` / ``error`` / ``any``, for end
events).  Several handlers of one event run in canvas order; each sees the
values the previous one changed.

Handlers do not fire events themselves (a Tool Call inside a ``tool.after``
handler does not call it again).
"""

from __future__ import annotations

import contextvars
import fnmatch
import logging
from typing import Any

from acai.tasks.hooks import HookContext, LoopHooks, ToolDecision, tool_call_parts

log = logging.getLogger(__name__)

EVENT_COLOR = "#dd6b20"
EVENT_KEY = "_event"

#: event name → (output pins: name → pin type, description)
EVENTS: dict[str, tuple[dict[str, str], str]] = {
    "workflow.start": ({"message": "string"}, "Before the first node"),
    "workflow.end": ({"text": "string", "ok": "bool", "error": "string"},
                     "After the last node"),
    "task.start": ({"task_id": "string", "title": "string", "project": "string",
                    "worktree": "string", "branch": "string"},
                   "Before the first node of a task run"),
    "task.end": ({"task_id": "string", "title": "string", "project": "string",
                  "worktree": "string", "branch": "string", "text": "string",
                  "ok": "bool", "error": "string"},
                 "After a task run (replaces the built-in commit & push)"),
    "tool.before": ({"tool": "string", "args": "json", "path": "string", "call": "json"},
                    "Before a tool runs"),
    "tool.after": ({"tool": "string", "args": "json", "path": "string", "call": "json",
                    "result": "string", "ok": "bool"},
                   "After a tool ran"),
    "llm.before": ({"messages": "message_list", "payload": "json"}, "Before a model call"),
    "llm.after": ({"text": "string", "tool_calls": "json"}, "After a model reply"),
    "node.error": ({"node_id": "string", "node_type": "string", "error": "string",
                    "attempt": "int"},
                   "A node failed after its own retries"),
}

#: actions a Hook Return may give, per event (others are ignored)
ACTIONS = {
    "tool.before": ("allow", "skip", "deny", "ask"),
    "node.error": ("retry", "continue", "stop"),
}

#: set while a handler runs: its own tool calls fire no events
_in_handler: contextvars.ContextVar[bool] = contextvars.ContextVar("acai_in_event_handler",
                                                                  default=False)


def _globs(pattern: Any) -> list[str]:
    return [p.strip() for p in str(pattern or "").split("|") if p.strip()]


def _matches(pattern: Any, *values: str) -> bool:
    pats = _globs(pattern)
    if not pats:
        return True
    return any(fnmatch.fnmatchcase(v, p) for p in pats for v in values if v)


def handler_nodes(spec: Any, event: str) -> list[dict]:
    nodes = spec.nodes if hasattr(spec, "nodes") else (spec or {}).get("nodes", [])
    return [n for n in nodes
            if n.get("type") == "on_event" and (n.get("data") or {}).get("event") == event
            and (n.get("data") or {}).get("enabled", True) is not False]


def has_handlers(spec: Any, event: str) -> bool:
    return bool(handler_nodes(spec, event))


def call_path(args: dict) -> str:
    from acai.tasks.graph import _PATH_ARGS

    for k in _PATH_ARGS:
        if args.get(k):
            return str(args[k])
    return ""


def accepts(node: dict, event: str, payload: dict) -> bool:
    """Whether the Event *node* takes this occurrence (its filters)."""
    d = node.get("data") or {}
    if event.startswith("tool."):
        if not _matches(d.get("tool"), str(payload.get("tool", ""))):
            return False
        if _globs(d.get("path")):
            path = str(payload.get("path", ""))
            if not path or not _matches(d.get("path"), path, path.rsplit("/", 1)[-1]):
                return False
    if event == "node.error" and not _matches(d.get("node"), str(payload.get("node_id", "")),
                                              str(payload.get("node_type", ""))):
        return False
    when = str(d.get("when") or "any")
    if when in ("ok", "error") and "ok" in payload:
        if bool(payload.get("ok")) != (when == "ok"):
            return False
    return True


class Dispatcher:
    """Runs the Event handlers of one workflow run (see :meth:`fire`)."""

    def __init__(self, graph: Any, spec: Any, run: Any, scope: Any):
        self.graph, self.spec, self.run, self.scope = graph, spec, run, scope

    def any_for(self, event: str) -> bool:
        return has_handlers(self.spec, event)

    async def fire(self, event: str, payload: dict) -> tuple[dict, list[dict]]:
        """Run the handlers of *event*; return ``(changes, client events)``.

        *changes* merges the Hook Return values of every handler that ran
        (later ones win); empty when none ran or none returned anything."""
        if _in_handler.get():
            return {}, []
        changes: dict = {}
        events: list[dict] = []
        values = dict(payload)
        for node in handler_nodes(self.spec, event):
            if not accepts(node, event, values):
                continue
            out, evs = await self._run_handler(node, event, values)
            events.extend(evs)
            if out:
                changes.update(out)
                for k in ("args", "result", "messages", "payload", "text", "tool_calls"):
                    if k in out:
                        values[k] = out[k]
                if isinstance(out.get("args"), dict):
                    values["path"] = call_path(out["args"])
        allowed = ACTIONS.get(event)
        if "action" in changes and (allowed is None or changes["action"] not in allowed):
            changes.pop("action")
        return changes, events

    async def _run_handler(self, node: dict, event: str, values: dict) -> tuple[dict, list[dict]]:
        from acai.tasks.dynamic import _Run, _Scope, _Sink
        from acai.tasks.nodes_hooks import HOOK_RETURN_KEY

        run = self.run
        work = {**run.work, EVENT_KEY: {"event": event, **values}}
        work.pop(HOOK_RETURN_KEY, None)
        sub = _Run(spec=run.spec, work=work, max_steps=len(run.spec.nodes) * 4 + 20,
                   unbounded=False, budget_seconds=0.0, budget_tokens=0, t0=run.t0)
        events: list[dict] = [{"event_type": "event_handler", "data": {
            "event": event, "node_id": node["id"]}}]
        self.graph.audit.record("event.handler", phase="event", event_name=event, node_id=node["id"])
        token = _in_handler.set(True)
        try:
            async for ev in self.graph._walk(sub, _Scope(parent=self.scope), node["id"], _Sink(),
                                            foreach_stack=[], branch=f"event:{node['id']}"):
                if ev.get("event_type") in ("token", "reasoning"):
                    continue  # a handler does not write the reply
                events.append(ev)
        except Exception as exc:  # a broken handler never breaks the run
            log.exception("event handler %s (%s) failed", node["id"], event)
            events.append({"event_type": "warning", "data": {
                "message": f"Event handler '{node['id']}' ({event}) failed: {exc}",
                "node_id": node["id"]}})
            return {}, events
        finally:
            _in_handler.reset(token)
        if sub.stop == "error":
            events.append({"event_type": "warning", "data": {
                "message": f"Event handler '{node['id']}' ({event}) stopped on an error",
                "node_id": node["id"]}})
        return dict(work.get(HOOK_RETURN_KEY) or {}), events


class EventHook(LoopHooks):
    """The workflow's tool / llm handlers, seen by the agent loops it runs."""

    name = "workflow_events"

    def __init__(self, dispatcher: Dispatcher):
        super().__init__({})
        self.dispatcher = dispatcher

    async def _fire(self, ctx: HookContext, event: str, payload: dict) -> dict:
        if not self.dispatcher.any_for(event):
            return {}
        changes, events = await self.dispatcher.fire(event, payload)
        ctx.events.extend(events)
        return changes

    async def before_llm_call(self, ctx, payload):
        out = await self._fire(ctx, "llm.before", {"payload": payload,
                                                   "messages": payload.get("messages", [])})
        if isinstance(out.get("payload"), dict):
            return out["payload"]
        if isinstance(out.get("messages"), list):
            return {**payload, "messages": out["messages"]}
        return None

    async def after_llm_call(self, ctx, acc):
        out = await self._fire(ctx, "llm.after", {"text": acc.text, "tool_calls": acc.tool_calls})
        if isinstance(out.get("text"), str):
            acc.text = out["text"]
        if isinstance(out.get("tool_calls"), list):
            acc.tool_calls = out["tool_calls"]

    @staticmethod
    def _tool_payload(call: dict) -> dict:
        tool, args = tool_call_parts(call)
        return {"tool": tool, "args": args, "path": call_path(args), "call": call}

    async def before_tool_execution(self, ctx, call):
        out = await self._fire(ctx, "tool.before", self._tool_payload(call))
        action = out.get("action")
        if action in ("skip", "deny"):
            return ToolDecision(action, result=str(out.get("result", "")))
        if action == "ask":
            return ToolDecision.ask(str(out.get("result", "") or ""))
        if isinstance(out.get("args"), dict):
            return ToolDecision.allow(out["args"])
        return None

    async def after_tool_execution(self, ctx, call, result):
        text = str(result or "")
        ok = not text.startswith(("[Tool error]", "[Error]", "[Denied", "[Skipped]"))
        out = await self._fire(ctx, "tool.after", {**self._tool_payload(call),
                                                   "result": text, "ok": ok})
        return out.get("result") if isinstance(out.get("result"), str) else None

    def preview(self, ctx, call):
        # A tool.before handler may change or refuse the call: no early start.
        tool, args = tool_call_parts(call)
        payload = {"tool": tool, "args": args, "path": call_path(args)}
        if any(accepts(n, "tool.before", payload)
               for n in handler_nodes(self.dispatcher.spec, "tool.before")):
            return "ask"
        return "allow"
