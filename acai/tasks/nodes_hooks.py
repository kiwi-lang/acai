"""Hook workflows: agent-loop callbacks written as blueprints.

An ``agent_loop`` node (or an agent's ``hooks``) can name a workflow for a
hook point (``{"name": "workflow", "config": {"on_before_tool": "my-hook"}}``,
see :class:`acai.tasks.hooks.WorkflowHook`).  That workflow runs as a nested
graph each time the point is reached:

* **Hook Input** gives the values of the hook point: ``payload`` and
  ``messages`` (before_llm), ``text`` / ``tool_calls`` (after_llm),
  ``call``, ``tool`` and ``args`` (before/after_tool), ``result``
  (after_tool).
* **Hook Return** hands back what to change: new ``messages`` / ``payload``,
  new ``result`` text, new ``args``, or an ``action`` (``skip``, ``deny``,
  ``ask``) for a tool call.  Without a Hook Return nothing changes.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

from acai.tasks.nodes import Colors, NodeContext, NodeType, Pin, register
from acai.tasks.nodes_agent import value

log = logging.getLogger(__name__)

HOOK_COLOR = "#d53f8c"
HOOK_INPUTS_KEY = "_hook_inputs"
HOOK_RETURN_KEY = "_hook_return"


@register
class HookInputNode(NodeType):
    """The values of the hook point this workflow runs for."""

    type = "hook_input"
    label = "Hook Input"
    accent = HOOK_COLOR
    description = "Inputs of the agent-loop hook point"
    category = "Hooks"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_point", "point", Colors.green, "right", pin_type="string"),
        Pin.data("data_payload", "payload", Colors.blue, "right", pin_type="json"),
        Pin.data("data_messages", "messages", Colors.blue, "right", pin_type="message_list"),
        Pin.data("data_call", "call", Colors.amber, "right", pin_type="json"),
        Pin.data("data_tool", "tool", Colors.cyan, "right", pin_type="string"),
        Pin.data("data_args", "args", Colors.amber, "right", pin_type="json"),
        Pin.data("data_result", "result", Colors.green, "right", pin_type="string"),
        Pin.data("data_text", "text", Colors.green, "right", pin_type="string"),
        Pin.data("data_tool_calls", "tool_calls", Colors.amber, "right", pin_type="json"),
    ]

    async def execute(self, ctx: NodeContext):
        from acai.tasks.hooks import tool_call_parts

        inputs = dict(ctx.work.get(HOOK_INPUTS_KEY) or {})
        call = inputs.get("call") if isinstance(inputs.get("call"), dict) else {}
        tool, args = tool_call_parts(call) if call else ("", {})
        payload = inputs.get("payload") if isinstance(inputs.get("payload"), dict) else {}
        messages = inputs.get("messages")
        if not isinstance(messages, list):
            messages = payload.get("messages", []) if payload else []
        yield {"type": "output", "data": {
            "point": inputs.get("point", ""), "payload": payload, "messages": messages,
            "call": call, "tool": tool, "args": args,
            "result": inputs.get("result", "") or "", "text": inputs.get("text", "") or "",
            "tool_calls": inputs.get("tool_calls") or [],
        }}


@register
class HookReturnNode(NodeType):
    """What the hook changes (only the wired / filled values are used)."""

    type = "hook_return"
    label = "Hook Return"
    accent = HOOK_COLOR
    description = "Return values of a hook workflow"
    category = "Hooks"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_action", "action", Colors.red, "left", pin_type="string",
                 choices=("", "allow", "skip", "deny", "ask")),
        Pin.data("data_messages", "messages", Colors.blue, "left", pin_type="message_list"),
        Pin.data("data_payload", "payload", Colors.blue, "left", pin_type="json"),
        Pin.data("data_args", "args", Colors.amber, "left", pin_type="json"),
        Pin.data("data_result", "result", Colors.green, "left", pin_type="string"),
        Pin.data("data_text", "text", Colors.green, "left", pin_type="string"),
        Pin.data("data_tool_calls", "tool_calls", Colors.amber, "left", pin_type="json"),
    ]

    async def execute(self, ctx: NodeContext):
        out: dict[str, Any] = {}
        for key in ("action", "messages", "payload", "args", "result", "text", "tool_calls"):
            v = value(ctx, key)
            if v is None or v == "":
                continue
            if key in ("args", "payload", "tool_calls", "messages") and isinstance(v, str):
                try:
                    v = json.loads(v)
                except json.JSONDecodeError:
                    continue
            out[key] = v
        ctx.work[HOOK_RETURN_KEY] = out
        yield {"type": "output", "data": {}}


def _load_workflow_spec(ctx, wf_id: str) -> tuple[dict | None, str]:
    """A workflow spec by id: workspace override first, then the built-ins."""
    graph = ctx.graph
    roots = []
    ws = getattr(getattr(graph, "config", None), "workspace", "")
    if ws:
        roots.append(os.path.join(ws, "workflows"))
    roots.append(os.path.join(os.path.dirname(os.path.dirname(__file__)), "workflows"))
    for root in roots:
        path = os.path.join(root, wf_id, "definition.json")
        if os.path.isfile(path):
            try:
                with open(path, encoding="utf-8") as f:
                    return json.load(f), os.path.dirname(path)
            except (OSError, json.JSONDecodeError) as exc:
                log.warning("hook workflow %s unreadable: %s", wf_id, exc)
                return None, ""
    return None, ""


async def run_hook_workflow(ctx, wf_id: str, point: str, inputs: dict) -> dict:
    """Run hook workflow *wf_id* for *point*; return its Hook Return values.

    The nested graph shares the parent's worker, stores and audit, but
    persists nothing to the conversation.  Its client events are queued on
    the hook context (yielded by the loop).
    """
    from acai.tasks.dynamic import DynamicGraph

    parent = ctx.graph
    spec, wf_dir = _load_workflow_spec(ctx, wf_id)
    if spec is None:
        ctx.emit("warning", {"message": f"hook workflow {wf_id!r} not found"})
        return {}
    child = DynamicGraph(
        parent.worker, agent_store=parent.agent_store, chat=parent.chat,
        config=parent.config, tracker=None, projects=parent.projects,
        tool_registry=parent.tool_registry, audit=parent.audit, stream_id="",
        conversation="", input_queue=None, task_runner=getattr(parent, "task_runner", None),
    )
    child._workflow_dir = wf_dir
    parent_work = getattr(parent, "_last_work", None) or {}
    work = {
        "message": "", "agent": parent_work.get("agent", "default"),
        "project": parent_work.get("project", ""),
        "workflow_spec": spec, "workflow_dir": wf_dir,
        HOOK_INPUTS_KEY: {"point": point, **inputs},
    }
    async for ev in child.run(work):
        etype = ev.get("event_type", "")
        if etype in ("error", "warning", "print", "notification"):
            ctx.events.append(ev)
    parent.usage = {k: parent.usage.get(k, 0) + child.usage.get(k, 0) for k in parent.usage}
    return dict(work.get(HOOK_RETURN_KEY) or {})
