"""Flow nodes: loops, fork/join and sub-workflows.

* **For Each** runs its ``body`` once per item, in order, then ``then``.
* **Parallel** starts every wired ``branch N`` output at the same time and
  continues on ``then`` once all of them reached a dead end (or an Output).
  The nodes a branch ran are visible downstream; reply text streamed by the
  branches is kept in branch order.
* **Parallel For Each** runs its ``body`` for every item at the same time
  (at most ``concurrency`` at once).  Each item sees its own ``item`` /
  ``index``; whatever is wired into ``result`` at the end of an item is
  collected, in item order, on ``results``.

* **Loop Start / Loop End** are a pair around a loop body.  Loop Start
  names the loop's variables (``vars``): their starting values come in on
  ``init_<var>`` and the current values go out on ``<var>`` (with
  ``index``).  Loop End takes the next values on ``next_<var>`` (an
  unwired one keeps its value) and ``continue``: while it is true (and
  under ``max_iterations``) the body runs again with the new values;
  otherwise, or when the flow enters its ``break`` input, the loop ends and
  Loop End gives the final values on ``<var>`` and continues on ``done``.
  No exec edge goes back up: the pair is the loop.

The executor (:mod:`acai.tasks.dynamic`) runs these itself; the node
classes only declare their pins.

* **Call Workflow** runs another workflow as a step: ``message`` and
  ``inputs`` go in (read them with **Workflow Inputs**), the sub-workflow's
  reply comes back on ``output`` and what its **Return** node got on
  ``value`` / ``values``.  The sub-workflow persists nothing to the
  conversation.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

from acai.tasks.nodes import Colors, NodeContext, NodeType, Pin, register

log = logging.getLogger(__name__)

FLOW_COLOR = "#8a8a8a"
WORKFLOW_INPUTS_KEY = "_workflow_inputs"
WORKFLOW_RETURN_KEY = "_workflow_return"
CALL_DEPTH_KEY = "_call_depth"
#: Nested Call Workflow levels before a call is refused (catches recursion).
MAX_CALL_DEPTH = 8


class _ExecutorNode(NodeType):
    """A node the executor runs itself (never through ``execute``)."""

    async def execute(self, ctx: NodeContext):  # pragma: no cover - never called
        raise RuntimeError(f"{self.type} is run by the workflow executor")
        yield  # noqa: B901


@register
class ForEachNode(_ExecutorNode):
    type = "for_each"
    label = "For Each"
    accent = FLOW_COLOR
    category = "Flow"
    description = "Run the body once per item, in order; results collects the result pin"
    pins = [
        Pin.exec_in(),
        Pin.exec("exec_body", "body", Colors.white, "right"),
        Pin.exec("exec_then", "then", Colors.white, "right"),
        Pin.data("data_array", "array", Colors.amber, "left", pin_type="json"),
        Pin.data("data_result", "result", Colors.green, "left", pin_type="any"),
        Pin.data("data_item", "item", Colors.amber, "right", pin_type="any"),
        Pin.data("data_index", "index", Colors.cyan, "right", pin_type="int"),
        Pin.data("data_results", "results", Colors.amber, "right", pin_type="json"),
    ]


def loop_vars(data: dict | None) -> list[str]:
    """Variable names of a Loop Start (``vars``: a list or ``"a, b"``)."""
    raw = (data or {}).get("vars") or []
    if isinstance(raw, str):
        raw = raw.replace(",", " ").split()
    out: list[str] = []
    for v in raw:
        v = str(v).strip()
        if v.isidentifier() and v not in out and v not in ("index", "iterations", "continue"):
            out.append(v)
    return out


def loop_start_of(node_id: str, data: dict | None, spec: dict | None) -> dict | None:
    """The Loop Start node a Loop End belongs to (its ``loop`` setting; the
    only Loop Start of the spec when it is not set)."""
    nodes = (spec or {}).get("nodes") or []
    starts = [n for n in nodes if n.get("type") == "loop_start"]
    want = str((data or {}).get("loop") or "")
    if want:
        return next((n for n in starts if n.get("id") == want), None)
    return starts[0] if len(starts) == 1 else None


#: Pin colors by type (the editor's palette), for pins whose type is deduced.
TYPE_COLORS = {
    "string": "#7fba55", "message": "#5b9bd5", "message_list": "#5b9bd5", "stream": "#5cc6c6",
    "json": "#d4a44c", "bool": "#e06090", "int": "#cc7832", "float": "#cc7832",
    "format": "#c06cdb", "options": "#9f7aea", "any": "#888888",
}
_MAX_DEDUCE_DEPTH = 6


def _pin_type_of(node_id: str, handle: str, spec: dict, depth: int) -> str:
    """Type of pin *handle* on node *node_id* (``any`` when unknown)."""
    from acai.tasks.nodes import get as get_type, node_pins

    node = next((n for n in (spec or {}).get("nodes") or [] if n.get("id") == node_id), None)
    nt = get_type((node or {}).get("type", "")) if node else None
    if nt is None:
        return "any"
    pin = next((p for p in nt.pins if p.id == handle), None)
    if pin is None and depth < _MAX_DEDUCE_DEPTH:
        data = {**(node.get("data") or {}), "_node_id": node_id}
        pin = next((p for p in node_pins(nt, data, spec, _depth=depth + 1) if p.id == handle), None)
    return pin.pin_type if pin else "any"


def loop_var_types(start_id: str, spec: dict | None, depth: int = 0) -> dict[str, str]:
    """Type of each variable of Loop Start *start_id*, deduced from the wiring.

    In order: the pin feeding ``<var> (start)``; else the pin feeding its
    Loop End's ``<var> (next)``; else an input reading the variable (on either
    node).  ``any`` when nothing typed is wired.
    """
    spec = spec or {}
    nodes = spec.get("nodes") or []
    start = next((n for n in nodes if n.get("id") == start_id), None)
    if start is None:
        return {}
    ends = [n["id"] for n in nodes if n.get("type") == "loop_end"
            and (loop_start_of(n["id"], n.get("data") or {}, spec) or {}).get("id") == start_id]
    edges = [e for e in spec.get("edges") or [] if e.get("type", "data") != "exec"]
    out: dict[str, str] = {}
    for v in loop_vars(start.get("data")):
        found = "any"
        feeds = ([(e["source"], e.get("sourceHandle", "")) for e in edges
                  if e.get("target") == start_id and e.get("targetHandle") == f"data_init_{v}"]
                 + [(e["source"], e.get("sourceHandle", "")) for e in edges
                    if e.get("target") in ends and e.get("targetHandle") == f"data_next_{v}"])
        for src, handle in feeds:
            if src == start_id or src in ends:
                continue
            found = _pin_type_of(src, handle, spec, depth)
            if found != "any":
                break
        if found == "any":
            for e in edges:
                if (e.get("source") == start_id or e.get("source") in ends) \
                        and e.get("sourceHandle") == f"data_{v}" \
                        and e.get("target") not in ends and e.get("target") != start_id:
                    found = _pin_type_of(e["target"], e.get("targetHandle", ""), spec, depth)
                    if found != "any":
                        break
        out[v] = found
    return out


def _var_pin(handle: str, label: str, side: str, pin_type: str) -> Pin:
    return Pin.data(handle, label, TYPE_COLORS.get(pin_type, TYPE_COLORS["any"]), side,
                    pin_type=pin_type)


@register
class LoopStartNode(_ExecutorNode):
    type = "loop_start"
    label = "Loop Start"
    accent = FLOW_COLOR
    category = "Flow"
    description = ("Start of a loop: the loop variables' first values go in, the current "
                   "values come out; its Loop End sets the next ones")
    pins = [
        Pin.exec_in(),
        Pin.exec("exec_body", "body", Colors.white, "right"),
        Pin.data("data_index", "index", Colors.cyan, "right", pin_type="int"),
    ]

    @classmethod
    def dynamic_pins(cls, data: dict, spec: dict | None = None, **ctx: Any) -> list[Pin]:
        types = loop_var_types(data.get("_node_id", ""), spec, ctx.get("_depth", 0)) if spec else {}
        pins: list[Pin] = []
        for v in loop_vars(data):
            t = types.get(v, "any")
            pins.append(_var_pin(f"data_init_{v}", f"{v} (start)", "left", t))
            pins.append(_var_pin(f"data_{v}", v, "right", t))
        return pins


@register
class LoopEndNode(_ExecutorNode):
    type = "loop_end"
    label = "Loop End"
    accent = FLOW_COLOR
    category = "Flow"
    description = ("End of a loop: the next values go in; runs the body again while "
                   "continue is true, else gives the final values and goes on to done")
    pins = [
        Pin.exec_in(),
        Pin.exec("exec_break", "break", Colors.white, "left"),
        Pin.exec("exec_out", "done", Colors.white, "right"),
        Pin.data("data_continue", "continue", Colors.green, "left", pin_type="bool"),
        Pin.data("data_iterations", "iterations", Colors.cyan, "right", pin_type="int"),
    ]

    @classmethod
    def dynamic_pins(cls, data: dict, spec: dict | None = None, **ctx: Any) -> list[Pin]:
        start = loop_start_of(data.get("_node_id", ""), data, spec)
        types = loop_var_types(start["id"], spec, ctx.get("_depth", 0)) if start else {}
        pins: list[Pin] = []
        for v in loop_vars((start or {}).get("data")):
            t = types.get(v, "any")
            pins.append(_var_pin(f"data_next_{v}", f"{v} (next)", "left", t))
            pins.append(_var_pin(f"data_{v}", v, "right", t))
        return pins


@register
class ParallelNode(_ExecutorNode):
    type = "parallel"
    label = "Parallel"
    accent = FLOW_COLOR
    category = "Flow"
    description = "Run every branch at the same time; then continues once all finished"
    pins = [
        Pin.exec_in(),
        Pin.exec("exec_then", "then", Colors.white, "right"),
        Pin.data("data_branches", "branches", Colors.cyan, "left", pin_type="int"),
    ]

    @classmethod
    def dynamic_pins(cls, data: dict, spec: dict | None = None, **ctx: Any) -> list[Pin]:
        return [Pin.exec(f"exec_branch_{i}", f"branch {i + 1}", Colors.white, "right")
                for i in range(branch_count(data, spec))]


def branch_count(data: dict, spec: dict | None = None) -> int:
    """Branches of a Parallel node: its ``branches`` setting (default 2), or
    more when the spec wires a higher ``exec_branch_N``."""
    try:
        n = int(data.get("branches") or 2)
    except (TypeError, ValueError):
        n = 2
    node_id = data.get("_node_id", "")
    if spec and node_id:
        for e in spec.get("edges") or []:
            h = str(e.get("sourceHandle", ""))
            if e.get("source") == node_id and h.startswith("exec_branch_"):
                try:
                    n = max(n, int(h.rsplit("_", 1)[-1]) + 1)
                except ValueError:
                    pass
    return max(1, min(n, 16))


@register
class ParallelForEachNode(_ExecutorNode):
    type = "parallel_for_each"
    label = "Parallel For Each"
    accent = FLOW_COLOR
    category = "Flow"
    description = "Run the body for every item at the same time; results in item order"
    pins = [
        Pin.exec_in(),
        Pin.exec("exec_body", "body", Colors.white, "right"),
        Pin.exec("exec_then", "then", Colors.white, "right"),
        Pin.data("data_array", "array", Colors.amber, "left", pin_type="json"),
        Pin.data("data_concurrency", "concurrency", Colors.cyan, "left", pin_type="int"),
        Pin.data("data_result", "result", Colors.green, "left", pin_type="any"),
        Pin.data("data_item", "item", Colors.amber, "right", pin_type="any"),
        Pin.data("data_index", "index", Colors.cyan, "right", pin_type="int"),
        Pin.data("data_results", "results", Colors.amber, "right", pin_type="json"),
    ]


# ------------------------------------------------------------------
# Sub-workflows
# ------------------------------------------------------------------

def workflow_roots(graph: Any) -> list[str]:
    """Where workflow definitions live: the workspace first, then built-ins."""
    roots = []
    ws = getattr(getattr(graph, "config", None), "workspace", "")
    if ws:
        roots.append(os.path.join(ws, "workflows"))
    roots.append(os.path.join(os.path.dirname(os.path.dirname(__file__)), "workflows"))
    return roots


def load_workflow(graph: Any, wf_id: str) -> tuple[dict | None, str]:
    """A workflow spec by id (workspace override first) and its directory."""
    if not wf_id or "/" in wf_id or wf_id.startswith("."):
        return None, ""
    for root in workflow_roots(graph):
        path = os.path.join(root, wf_id, "definition.json")
        if os.path.isfile(path):
            try:
                with open(path, encoding="utf-8") as f:
                    return json.load(f), os.path.dirname(path)
            except (OSError, json.JSONDecodeError) as exc:
                log.warning("workflow %s unreadable: %s", wf_id, exc)
                return None, ""
    return None, ""


#: Events of a called workflow passed on to the caller's client.
_FORWARDED = {"tool_start", "tool_end", "warning", "print", "notification",
              "memory_write", "node_retry", "budget_limit"}


@register
class CallWorkflowNode(NodeType):
    type = "call_workflow"
    label = "Call Workflow"
    accent = FLOW_COLOR
    category = "Flow"
    description = "Run another workflow as one step and get its reply and Return values"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_workflow", "workflow", Colors.purple, "left", pin_type="string",
                 dynamic_choices="workflows"),
        Pin.data("data_message", "message", Colors.amber, "left", pin_type="string"),
        Pin.data("data_inputs", "inputs", Colors.amber, "left", pin_type="json"),
        Pin.data("data_history", "history", Colors.blue, "left", pin_type="message_list"),
        Pin.data("data_stream", "stream", Colors.pink, "left", pin_type="bool"),
        Pin.data("data_output", "output", Colors.green, "right", pin_type="string"),
        Pin.data("data_value", "value", Colors.amber, "right", pin_type="any"),
        Pin.data("data_values", "values", Colors.amber, "right", pin_type="json"),
    ]

    async def execute(self, ctx: NodeContext):
        from acai.tasks.dynamic import DynamicGraph

        wf_id = str(ctx.inputs.get("workflow") or "").strip()
        if not wf_id:
            raise ValueError("Call Workflow: no workflow selected")
        depth = int(ctx.work.get(CALL_DEPTH_KEY) or 0) + 1
        if depth > MAX_CALL_DEPTH:
            raise RecursionError(f"Call Workflow: more than {MAX_CALL_DEPTH} nested calls")
        spec, wf_dir = load_workflow(ctx.graph, wf_id)
        if spec is None:
            raise FileNotFoundError(f"Call Workflow: workflow {wf_id!r} not found")

        inputs = ctx.inputs.get("inputs")
        if isinstance(inputs, str):
            try:
                inputs = json.loads(inputs) if inputs.strip() else {}
            except json.JSONDecodeError:
                inputs = {"value": inputs}
        if not isinstance(inputs, dict):
            inputs = {"value": inputs} if inputs is not None else {}
        message = ctx.inputs.get("message")
        if isinstance(message, dict):
            message = message.get("content", "")
        history = ctx.inputs.get("history")
        stream = str(ctx.inputs.get("stream", "")).lower() in ("1", "true", "yes")

        parent = ctx.graph
        child = DynamicGraph(
            parent.worker, agent_store=parent.agent_store, chat=parent.chat,
            config=parent.config, tracker=None, projects=parent.projects,
            tool_registry=parent.tool_registry, audit=parent.audit, stream_id="",
            conversation="", input_queue=None,
            task_runner=getattr(parent, "task_runner", None),
        )
        child._workflow_dir = wf_dir
        work: dict[str, Any] = {
            "message": str(message or ""),
            "agent": ctx.work.get("agent", "default"),
            "project": ctx.work.get("project", ""),
            "provider": ctx.work.get("provider", "auto"),
            "model": ctx.work.get("model", ""),
            "workflow_spec": spec, "workflow_dir": wf_dir,
            WORKFLOW_INPUTS_KEY: inputs, CALL_DEPTH_KEY: depth,
        }
        if ctx.work.get("provider_override"):
            work["provider_override"] = ctx.work["provider_override"]
        if isinstance(history, list):
            work["history_override"] = history

        error = ""
        async for ev in child.run(work):
            etype = ev.get("event_type", "")
            if etype == "error":
                error = str((ev.get("data") or {}).get("message") or "sub-workflow failed")
            elif stream and etype in ("token", "reasoning"):
                yield {"type": "event", "data": ev}
            elif etype in _FORWARDED:
                yield {"type": "event", "data": {**ev, "subworkflow": wf_id}}
        for k in parent.usage:
            parent.usage[k] = parent.usage.get(k, 0) + child.usage.get(k, 0)
        if error:
            raise RuntimeError(f"workflow {wf_id!r}: {error}")
        ret = dict(work.get(WORKFLOW_RETURN_KEY) or {})
        yield {"type": "output", "data": {
            "output": ret.get("output", getattr(child, "final_text", "")),
            "value": ret.get("value"),
            "values": ret.get("values") or {},
        }}


@register
class WorkflowInputsNode(NodeType):
    type = "workflow_inputs"
    label = "Workflow Inputs"
    accent = FLOW_COLOR
    category = "Flow"
    description = "The inputs a Call Workflow node passed to this workflow"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_inputs", "inputs", Colors.amber, "right", pin_type="json"),
        Pin.data("data_message", "message", Colors.amber, "right", pin_type="string"),
        Pin.data("data_called", "called", Colors.pink, "right", pin_type="bool"),
    ]

    async def execute(self, ctx: NodeContext):
        inputs = ctx.work.get(WORKFLOW_INPUTS_KEY)
        yield {"type": "output", "data": {
            "inputs": dict(inputs) if isinstance(inputs, dict) else {},
            "message": str(ctx.work.get("message", "")),
            "called": isinstance(inputs, dict),
        }}


@register
class WorkflowReturnNode(NodeType):
    type = "workflow_return"
    label = "Return"
    accent = FLOW_COLOR
    category = "Flow"
    description = "Values handed back to the Call Workflow node that ran this workflow"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_value", "value", Colors.amber, "left", pin_type="any"),
        Pin.data("data_values", "values", Colors.amber, "left", pin_type="json"),
        Pin.data("data_output", "output", Colors.green, "left", pin_type="string"),
    ]

    async def execute(self, ctx: NodeContext):
        ret: dict[str, Any] = {}
        if "value" in ctx.inputs:
            ret["value"] = ctx.inputs["value"]
        values = ctx.inputs.get("values")
        if isinstance(values, str):
            try:
                values = json.loads(values)
            except json.JSONDecodeError:
                values = None
        if isinstance(values, dict):
            ret["values"] = values
        if ctx.inputs.get("output") not in (None, ""):
            ret["output"] = str(ctx.inputs["output"])
        ctx.work[WORKFLOW_RETURN_KEY] = ret
        yield {"type": "output", "data": {}}


@register
class InboxNode(NodeType):
    """Messages the user sent while this turn runs (steering).

    The packaged tool loop takes them by itself before each model call; a
    hand-built loop puts this node where it wants to listen."""

    type = "inbox"
    label = "Inbox"
    accent = FLOW_COLOR
    category = "Flow"
    description = "Messages sent into the running turn (steering); branches on whether any came"
    pins = [
        Pin.exec_in(),
        Pin.exec("exec_some", "messages", Colors.white, "right"),
        Pin.exec("exec_none", "none", Colors.white, "right"),
        Pin.data("data_messages", "messages", Colors.blue, "left", pin_type="message_list"),
        Pin.data("data_messages_out", "messages", Colors.blue, "right", pin_type="message_list"),
        Pin.data("data_added", "added", Colors.blue, "right", pin_type="message_list"),
        Pin.data("data_text", "text", Colors.green, "right", pin_type="string"),
        Pin.data("data_count", "count", Colors.cyan, "right", pin_type="int"),
    ]

    async def execute(self, ctx: NodeContext):
        history = ctx.inputs.get("messages")
        history = list(history) if isinstance(history, list) else []
        added: list[dict] = []
        for ev in ctx.graph.take_steering(history, added=added):
            yield {"type": "event", "data": ev}
        yield {"type": "output", "data": {
            "messages_out": history, "added": added, "count": len(added),
            "text": "\n\n".join(str(m.get("content", "")) for m in added),
            "_exec": "exec_some" if added else "exec_none",
        }}


# ---------------------------------------------------------------------------
# Expression: compute a value from the pins
# ---------------------------------------------------------------------------

import ast as _ast  # noqa: E402

#: Functions an Expression may call.
SAFE_FUNCTIONS: dict[str, Any] = {
    "len": len, "str": str, "int": int, "float": float, "bool": bool, "abs": abs,
    "min": min, "max": max, "round": round, "sum": sum, "any": any, "all": all,
    "sorted": sorted, "list": list, "dict": dict, "range": range, "enumerate": enumerate,
    "zip": zip, "isinstance": isinstance, "json_dumps": json.dumps, "json_loads": json.loads,
}
_CONSTANTS = {"True", "False", "None"}


class ExpressionError(ValueError):
    pass


def expression_names(expression: str) -> list[str]:
    """The free names of *expression*, in order: they become its input pins."""
    try:
        tree = _ast.parse(str(expression or ""), mode="eval")
    except SyntaxError:
        return []
    bound: set[str] = set()
    for node in _ast.walk(tree):  # names bound by comprehensions
        if isinstance(node, _ast.comprehension):
            for t in _ast.walk(node.target):
                if isinstance(t, _ast.Name):
                    bound.add(t.id)
    names: list[str] = []
    for node in _ast.walk(tree):
        if (isinstance(node, _ast.Name) and isinstance(node.ctx, _ast.Load)
                and node.id not in SAFE_FUNCTIONS and node.id not in _CONSTANTS
                and node.id not in bound and node.id not in names):
            names.append(node.id)
    return names


def check_expression(expression: str) -> _ast.Expression:
    """Parse *expression*; refuse what could reach outside its values."""
    try:
        tree = _ast.parse(str(expression or ""), mode="eval")
    except SyntaxError as exc:
        raise ExpressionError(f"syntax error: {exc.msg}") from None
    for node in _ast.walk(tree):
        if isinstance(node, _ast.Attribute) and node.attr.startswith("_"):
            raise ExpressionError(f"private attribute {node.attr!r} is not allowed")
        if isinstance(node, _ast.Name) and node.id.startswith("__"):
            raise ExpressionError(f"name {node.id!r} is not allowed")
        if isinstance(node, (_ast.Lambda, _ast.NamedExpr, _ast.Await, _ast.Yield, _ast.YieldFrom)):
            raise ExpressionError(f"{type(node).__name__} is not allowed")
    return tree


def eval_expression(expression: str, values: dict[str, Any]) -> Any:
    tree = check_expression(expression)
    env = {**SAFE_FUNCTIONS, **values}
    return eval(compile(tree, "<expression>", "eval"),  # noqa: S307
                {"__builtins__": {}}, env)


@register
class ExpressionNode(NodeType):
    type = "expression"
    label = "Expression"
    accent = FLOW_COLOR
    category = "Flow"
    description = ("Compute a value with a Python expression; every name in it is an "
                   "input pin (e.g. n + 1, reply[:40], 'DONE' in text)")
    #: no exec pins: computed whenever a pin it feeds is read
    pure = True
    pins = [
        Pin.data("data_value", "value", Colors.green, "right", pin_type="any"),
    ]

    @classmethod
    def dynamic_pins(cls, data: dict, spec: dict | None = None, **ctx: Any) -> list[Pin]:
        return [Pin.data(f"data_{n}", n, Colors.amber, "left", pin_type="any")
                for n in expression_names(data.get("expression", "")) if n != "value"]

    @staticmethod
    def evaluate(data: dict, inputs: dict) -> dict:
        """Outputs of a pure node from its inputs (raises on a bad expression)."""
        expression = str(data.get("expression", "") or "")
        values = {n: inputs.get(n) for n in expression_names(expression)}
        return {"value": eval_expression(expression, values)}

    async def execute(self, ctx: NodeContext):
        expression = str(ctx.data.get("expression", "") or "")
        values = {n: ctx.inputs.get(n) for n in expression_names(expression)}
        try:
            value = eval_expression(expression, values)
        except Exception as exc:
            yield {"type": "event", "data": {"event_type": "error", "data": {
                "message": f"expression {expression!r}: {type(exc).__name__}: {exc}"}}}
            return
        yield {"type": "output", "data": {"value": value}}


# ---------------------------------------------------------------------------
# Variables: set once, read anywhere (no exec pins)
# ---------------------------------------------------------------------------

def variable_name(data: dict | None) -> str:
    return str((data or {}).get("name", "") or "").strip()


def variable_setters(spec: dict | None) -> dict[str, list[str]]:
    """Set Variable node ids per variable name (more than one is an error)."""
    out: dict[str, list[str]] = {}
    for n in (spec or {}).get("nodes") or []:
        if n.get("type") == "set_variable":
            out.setdefault(variable_name(n.get("data")), []).append(n["id"])
    return out


def variable_setter(spec: dict | None, name: str) -> str | None:
    """The Set Variable node of *name*, when there is exactly one."""
    ids = variable_setters(spec).get(name) or []
    return ids[0] if len(ids) == 1 else None


def variable_type(name: str, spec: dict | None, depth: int = 0) -> str:
    """Type of variable *name*: the pin feeding its Set Variable (``any`` if unknown)."""
    setter = variable_setter(spec, name)
    if setter is None or depth >= _MAX_DEDUCE_DEPTH:
        return "any"
    for e in (spec or {}).get("edges") or []:
        if (e.get("target") == setter and e.get("type", "data") != "exec"
                and e.get("targetHandle") == "data_value"):
            return _pin_type_of(e.get("source", ""), e.get("sourceHandle", ""), spec, depth + 1)
    value = ((next((n for n in spec.get("nodes") or [] if n.get("id") == setter), {}) or {})
             .get("data") or {}).get("value")
    return {bool: "bool", int: "int", float: "float", str: "string"}.get(type(value), "any")


VARIABLE_COLOR = "#2b8a8a"


@register
class SetVariableNode(NodeType):
    """Give a value a name, once per workflow: every Get Variable of that name
    reads it.  No exec pins: it is a link drawn as two small nodes, so a value
    needed far away needs no long wire.  Reads see the value the pin feeding
    it has when they run, exactly as a direct link would."""

    type = "set_variable"
    label = "Set Variable"
    accent = VARIABLE_COLOR
    category = "Data"
    description = "Name a value once; Get Variable reads it anywhere"
    pure = True
    pins: list = []

    @classmethod
    def dynamic_pins(cls, data: dict, spec: dict | None = None, **ctx: Any) -> list[Pin]:
        name = variable_name(data)
        t = variable_type(name, spec, ctx.get("_depth", 0)) if spec and name else "any"
        return [_var_pin("data_value", name or "value", "left", t)]

    @staticmethod
    def evaluate(data: dict, inputs: dict) -> dict:
        return {"value": inputs.get("value")}

    async def execute(self, ctx: NodeContext):
        yield {"type": "output", "data": {"value": ctx.inputs.get("value")}}


@register
class GetVariableNode(NodeType):
    """Read a variable named by a Set Variable; as many as needed, anywhere."""

    type = "get_variable"
    label = "Get Variable"
    accent = VARIABLE_COLOR
    category = "Data"
    description = "Read a variable named by its Set Variable"
    pure = True
    pins: list = []

    @classmethod
    def dynamic_pins(cls, data: dict, spec: dict | None = None, **ctx: Any) -> list[Pin]:
        name = variable_name(data)
        t = variable_type(name, spec, ctx.get("_depth", 0)) if spec and name else "any"
        return [_var_pin("data_value", name or "value", "right", t)]

    @staticmethod
    def evaluate(data: dict, inputs: dict) -> dict:  # resolved by the executor
        raise ValueError(f"variable '{variable_name(data)}' read outside a workflow run")

    async def execute(self, ctx: NodeContext):
        yield {"type": "output", "data": {}}
