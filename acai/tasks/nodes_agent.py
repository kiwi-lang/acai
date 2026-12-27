"""Nodes for hand-built agent loops: model options, tool steps, loop guard, shell.

With these a workflow can spell out its own agent loop instead of using the
packaged *Agent + Tools* node::

    Start → … → Agent Call → Accumulate → Has Tool Calls ─no→ Output
                    ▲                          │yes
                    └── Loop Guard ← Run Tool Calls

* **Model options** (*Sampling*, *Grammar*, *LoRA*) build an ``options``
  dict; chain them and wire the result into an agent node's ``options``.
* **Tool steps** run the model's tool calls through
  :meth:`TaskGraph.execute_tool_call`, the same code the packaged loop uses
  (sub-agents, interaction tools, scope checks, truncation, audit).
  *Run Tool Calls* does a whole round in one node; for per-call control use
  *Split Tool Calls* → *For Each* → *Approve Tool Call* → *Run Tool Call* /
  *Tool Result* → *Tool Round Messages*.
* **Loop Guard** caps a loop; **Shell** runs a command in the agent sandbox.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

from acai.tasks.nodes import Colors, NodeContext, NodeType, Pin, register

log = logging.getLogger(__name__)

OPTIONS_COLOR = "#9f7aea"


def value(ctx: NodeContext, key: str, default: Any = None) -> Any:
    """A pin value: wired input, else inline node data, else *default*."""
    v = ctx.inputs.get(key)
    if v is None or v == "":
        v = ctx.data.get(key)
    return default if v is None or v == "" else v


def as_bool(v: Any, default: bool = False) -> bool:
    if v is None or v == "":
        return default
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("true", "1", "yes", "on")


def as_int(v: Any, default: int = 0) -> int:
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return default


def as_list(v: Any) -> list:
    """A list from a list, a JSON array string, or a comma-separated string."""
    if v is None or v == "":
        return []
    if isinstance(v, list):
        return v
    if isinstance(v, str):
        text = v.strip()
        if text.startswith("["):
            try:
                parsed = json.loads(text)
                return parsed if isinstance(parsed, list) else [parsed]
            except json.JSONDecodeError:
                pass
        return [p.strip() for p in text.split(",") if p.strip()]
    return [v]


def options_in(ctx: NodeContext) -> dict:
    opts = ctx.inputs.get("options")
    return dict(opts) if isinstance(opts, dict) else {}


def options_pin_in() -> Pin:
    return Pin.data("data_options", "options", OPTIONS_COLOR, "left", pin_type="options")


def options_pin_out() -> Pin:
    return Pin.data("data_options_out", "options", OPTIONS_COLOR, "right", pin_type="options")


# ===================================================================
# Model options
# ===================================================================

@register
class SamplingOptionsNode(NodeType):
    """Sampling settings for the agent nodes it feeds (temperature, top_p, …).

    Only the values that are set are applied; the rest keep the agent's
    ``model_overrides`` / provider defaults.
    """

    type = "sampling_options"
    label = "Sampling"
    accent = OPTIONS_COLOR
    description = "Temperature, top-p, top-k, max tokens, reasoning effort"
    category = "Model"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        options_pin_in(),
        Pin.data("data_temperature", "temperature", Colors.amber, "left", pin_type="float"),
        Pin.data("data_top_p", "top_p", Colors.amber, "left", pin_type="float"),
        Pin.data("data_top_k", "top_k", Colors.amber, "left", pin_type="int"),
        Pin.data("data_min_p", "min_p", Colors.amber, "left", pin_type="float"),
        Pin.data("data_max_tokens", "max_tokens", Colors.amber, "left", pin_type="int"),
        Pin.data("data_seed", "seed", Colors.amber, "left", pin_type="int"),
        Pin.data("data_repeat_penalty", "repeat_penalty", Colors.amber, "left", pin_type="float"),
        Pin.data("data_reasoning_effort", "reasoning_effort", Colors.purple, "left",
                 pin_type="string", choices=("", "low", "medium", "high")),
        options_pin_out(),
    ]

    KEYS = ("temperature", "top_p", "top_k", "min_p", "max_tokens", "seed",
            "repeat_penalty", "reasoning_effort")

    async def execute(self, ctx: NodeContext):
        from acai.provider.sampling import filter_sampling

        own = filter_sampling({k: value(ctx, k) for k in self.KEYS})
        yield {"type": "output", "data": {"options_out": {**options_in(ctx), **own}}}


def _resolve_file(ctx: NodeContext, path: str) -> str:
    """Resolve a grammar file: absolute, else workflow dir, agent dir, workspace."""
    if os.path.isabs(path):
        return path
    graph = ctx.graph
    for base in (getattr(graph, "_workflow_dir", None), getattr(graph, "_last_agent_dir", None),
                 getattr(getattr(graph, "config", None), "workspace", None)):
        if isinstance(base, str) and base:
            cand = os.path.join(base, path)
            if os.path.isfile(cand):
                return cand
    return path


@register
class GrammarNode(NodeType):
    """Constrain replies to a GBNF grammar (llama.cpp ``grammar``, vLLM ``structured_outputs``).

    A grammar constrains *every* reply, tool calls included: use it with
    agents that only produce text.  Give the grammar inline or as a file
    (relative to the workflow folder, the agent folder or the workspace).
    """

    type = "grammar"
    label = "Grammar"
    accent = OPTIONS_COLOR
    description = "Constrain output to a GBNF grammar"
    category = "Model"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        options_pin_in(),
        Pin.data("data_grammar", "grammar", Colors.green, "left", pin_type="string"),
        Pin.data("data_file", "file", Colors.green, "left", pin_type="string"),
        Pin.data("data_root", "root", Colors.green, "left", pin_type="string"),
        options_pin_out(),
        Pin.data("data_grammar_text", "grammar", Colors.green, "right", pin_type="string"),
    ]

    async def execute(self, ctx: NodeContext):
        text = str(value(ctx, "grammar", "") or "")
        path = str(value(ctx, "file", "") or "")
        if not text and path:
            full = _resolve_file(ctx, path)
            try:
                with open(full, encoding="utf-8") as f:
                    text = f.read()
            except OSError as exc:
                yield {"type": "event", "data": ctx.graph._error_event(
                    f"Grammar file {path!r} could not be read: {exc}")}
                yield {"type": "output", "data": {"_abort": True}}
                return
        opts = options_in(ctx)
        if text:
            opts["grammar"] = text
            root = str(value(ctx, "root", "") or "")
            if root:
                opts["grammar_root"] = root
        else:
            yield {"type": "warning", "data": {"node_id": ctx.node_id,
                                               "message": "Grammar node has no grammar"}}
        yield {"type": "output", "data": {"options_out": opts, "grammar_text": text}}


@register
class LoRANode(NodeType):
    """Use a LoRA adapter of the served base model (weights stay shared).

    The adapter must be loaded by the provider (``loras`` in its config).
    Chain several LoRA nodes to stack adapters on llama.cpp; vLLM serves
    one adapter per request at scale 1.
    """

    type = "lora"
    label = "LoRA"
    accent = OPTIONS_COLOR
    description = "Apply a LoRA adapter (name + scale)"
    category = "Model"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        options_pin_in(),
        Pin.data("data_name", "name", Colors.green, "left", pin_type="string", optional=False),
        Pin.data("data_scale", "scale", Colors.amber, "left", pin_type="float"),
        options_pin_out(),
    ]

    async def execute(self, ctx: NodeContext):
        from acai.provider.sampling import normalize_lora

        opts = options_in(ctx)
        name = str(value(ctx, "name", "") or "")
        if name:
            try:
                scale = float(value(ctx, "scale", 1.0))
            except (TypeError, ValueError):
                scale = 1.0
            loras = normalize_lora(opts.get("lora"))
            loras = [lo for lo in loras if lo["name"] != name] + [{"name": name, "scale": scale}]
            opts["lora"] = loras
        else:
            yield {"type": "warning", "data": {"node_id": ctx.node_id,
                                               "message": "LoRA node has no adapter name"}}
        yield {"type": "output", "data": {"options_out": opts}}


# ===================================================================
# Tool steps
# ===================================================================

def tool_calls_in(ctx: NodeContext) -> list[dict]:
    calls = ctx.inputs.get("tool_calls")
    if isinstance(calls, str):
        try:
            calls = json.loads(calls)
        except json.JSONDecodeError:
            calls = []
    if isinstance(calls, dict):
        calls = [calls]
    return [c for c in (calls or []) if isinstance(c, dict)]


def normalize_call(call: Any, index: int = 0) -> dict:
    """An OpenAI tool call from a call dict or a *Split Tool Calls* item."""
    if not isinstance(call, dict):
        return {}
    if isinstance(call.get("call"), dict):
        return call["call"]
    if "function" in call:
        return call
    name = call.get("name") or call.get("tool") or ""
    args = call.get("args", call.get("arguments", {}))
    return {
        "id": call.get("id") or f"call_{index}",
        "type": "function",
        "function": {"name": name,
                     "arguments": args if isinstance(args, str) else json.dumps(args or {})},
    }


@register
class HasToolCallsNode(NodeType):
    """Branch on whether the model asked for tools (the loop's exit test)."""

    type = "has_tool_calls"
    label = "Has Tool Calls"
    accent = Colors.red
    description = "Branch: tool calls → yes, final answer → no"
    category = "Flow"
    pins = [
        Pin.exec_in(),
        Pin.exec("exec_yes", "yes", Colors.green, "right"),
        Pin.exec("exec_no", "no", Colors.red, "right"),
        Pin.data("data_tool_calls", "tool_calls", Colors.amber, "left", pin_type="json"),
        Pin.data("data_count", "count", Colors.amber, "right", pin_type="int"),
    ]

    async def execute(self, ctx: NodeContext):
        calls = tool_calls_in(ctx)
        yield {"type": "output", "data": {
            "count": len(calls), "_exec": "exec_yes" if calls else "exec_no",
        }}


def assistant_message(text: Any, calls: list[dict]) -> dict:
    msg: dict = {"role": "assistant", "content": (str(text) if text else None)}
    if calls:
        msg["tool_calls"] = calls
    return msg


@register
class AssistantMessageNode(NodeType):
    """Build the assistant message (text + tool calls) to append to the history."""

    type = "assistant_message"
    label = "Assistant Message"
    accent = Colors.blue
    description = "Assistant reply with its tool calls, as a message"
    category = "Data"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_text", "text", Colors.green, "left", pin_type="string"),
        Pin.data("data_tool_calls", "tool_calls", Colors.amber, "left", pin_type="json"),
        Pin.data("data_message", "message", Colors.blue, "right", pin_type="message"),
    ]

    async def execute(self, ctx: NodeContext):
        yield {"type": "output", "data": {
            "message": assistant_message(value(ctx, "text", ""), tool_calls_in(ctx)),
        }}


#: ``approval`` choices: when to ask before a tool runs (see ApprovalHook).
APPROVAL_MODES = ("none", "risky", "execute", "write", "all")


def _approval_hooks(mode: str):
    if not mode or mode == "none":
        return None
    from acai.tasks.hooks import ApprovalHook, HookChain

    return HookChain([ApprovalHook({"mode": mode})])


@register
class RunToolCallsNode(NodeType):
    """Run every tool call of a reply and append the results to the messages.

    ``messages`` (the history the model saw) comes out with the assistant
    message and one ``tool`` message per call appended, ready for the next
    *Agent Call*.  ``approval`` asks the user before risky tools
    (``risky`` = execute/write tools, ``all``, or ``none``).  With
    ``persist`` (default on) the tool rows are saved to the conversation
    and the events reach the chat, as in the packaged loop.
    ``include_assistant`` (default on) appends the assistant message too;
    turn it off when ``messages`` already ends with it.
    """

    type = "run_tool_calls"
    label = "Run Tool Calls"
    accent = Colors.amber
    description = "Execute the model's tool calls"
    category = "Tools"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_tool_calls", "tool_calls", Colors.amber, "left", pin_type="json"),
        Pin.data("data_messages", "messages", Colors.blue, "left", pin_type="message_list"),
        Pin.data("data_text", "text", Colors.green, "left", pin_type="string"),
        Pin.data("data_persist", "persist", Colors.pink, "left", pin_type="bool"),
        Pin.data("data_parallel", "parallel", Colors.pink, "left", pin_type="bool"),
        Pin.data("data_approval", "approval", Colors.pink, "left", pin_type="string",
                 choices=APPROVAL_MODES),
        Pin.data("data_include_assistant", "include_assistant", Colors.pink, "left",
                 pin_type="bool"),
        Pin.data("data_messages_out", "messages", Colors.blue, "right", pin_type="message_list"),
        Pin.data("data_added", "added", Colors.blue, "right", pin_type="message_list"),
        Pin.data("data_results", "results", Colors.amber, "right", pin_type="json"),
        Pin.data("data_errors", "errors", Colors.red, "right", pin_type="int"),
    ]

    async def execute(self, ctx: NodeContext):
        from acai.tasks.graph import ToolCallOutcome
        from acai.tasks.nodes import _tag_node

        calls = tool_calls_in(ctx)
        history = ctx.inputs.get("messages")
        history = [m for m in history if isinstance(m, dict)] if isinstance(history, list) else []
        persist = as_bool(value(ctx, "persist", True), True)
        hooks = _approval_hooks(str(value(ctx, "approval", "none")))
        counter = ctx.work.setdefault("_variables", {})
        round_key = f"_tool_round_{ctx.node_id}"
        tool_round = as_int(counter.get(round_key), 0)
        counter[round_key] = tool_round + 1

        added: list[dict] = []
        # include_assistant off: ``messages`` already ends with the assistant
        # tool-call message (e.g. it was saved to a transcript first).
        if calls and as_bool(value(ctx, "include_assistant", True), True):
            added.append(assistant_message(value(ctx, "text", ""), calls))
        text = value(ctx, "text", "")
        if text and persist and getattr(ctx.graph, "conversation", "") and ctx.graph.chat:
            ctx.graph.chat.append(ctx.graph.conversation, {"role": "assistant", "content": text})

        results: list[dict] = []
        outcomes: list[ToolCallOutcome] = []
        async for ev in ctx.graph.run_tool_round(
            calls, outcomes, tool_round=tool_round, persist=persist, hooks=hooks,
            parallel=as_bool(value(ctx, "parallel", True), True),
        ):
            yield {"type": "event", "data": _tag_node(ev, ctx.node_id)}
        for out in outcomes:
            added.append(out.tool_msg)
            results.append({"tool": out.tool_name, "args": out.args, "result": out.result,
                            "error": out.is_error, "decision": out.decision})

        out = {
            "messages_out": history + added,
            "added": added,
            "results": results,
            "errors": sum(1 for r in results if r["error"]),
        }
        if persist and calls:
            out["_final_reset"] = True  # the text before the tools is saved already
        yield {"type": "output", "data": out}


@register
class SplitToolCallsNode(NodeType):
    """Tool calls as a list of ``{id, name, args, call}`` items, for *For Each*.

    The start of a hand-built tool round (Split → For Each → *Approve Tool
    Call* / *Run Tool Call* → *Tool Round Messages*).  Wire the reply's
    ``text`` too: with ``persist`` (default on) it is saved to the
    conversation before the calls run, as *Run Tool Calls* does, so the
    chat shows it above the tool rows.
    """

    type = "split_tool_calls"
    label = "Split Tool Calls"
    accent = Colors.amber
    description = "One item per tool call (for per-call logic)"
    category = "Tools"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_tool_calls", "tool_calls", Colors.amber, "left", pin_type="json"),
        Pin.data("data_text", "text", Colors.green, "left", pin_type="string"),
        Pin.data("data_persist", "persist", Colors.pink, "left", pin_type="bool"),
        Pin.data("data_calls", "calls", Colors.amber, "right", pin_type="json"),
        Pin.data("data_count", "count", Colors.amber, "right", pin_type="int"),
    ]

    async def execute(self, ctx: NodeContext):
        from acai.tasks.hooks import tool_call_parts

        items = []
        for i, call in enumerate(tool_calls_in(ctx)):
            name, args = tool_call_parts(call)
            items.append({"id": call.get("id") or f"call_{i}", "name": name, "args": args,
                          "call": call})
        out: dict = {"calls": items, "count": len(items)}
        text = value(ctx, "text", "")
        if text and items and as_bool(value(ctx, "persist", True), True) \
                and getattr(ctx.graph, "conversation", "") and ctx.graph.chat:
            ctx.graph.chat.append(ctx.graph.conversation, {"role": "assistant", "content": text})
            out["_final_reset"] = True  # the text before the tools is saved already
        yield {"type": "output", "data": out}


@register
class RunToolCallNode(NodeType):
    """Run one tool call (a call dict or a *Split Tool Calls* item).

    ``approval`` (default ``none``) asks the user first, as in *Run Tool
    Calls*; put an *Approve Tool Call* in front instead to branch on the
    answer.  ``decision`` is ``approved`` / ``denied`` / ``skipped`` when a
    hook decided, else empty.
    """

    type = "run_tool_call"
    label = "Run Tool Call"
    accent = Colors.amber
    description = "Execute one tool call"
    category = "Tools"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_call", "call", Colors.amber, "left", pin_type="any", optional=False),
        Pin.data("data_persist", "persist", Colors.pink, "left", pin_type="bool"),
        Pin.data("data_approval", "approval", Colors.pink, "left", pin_type="string",
                 choices=APPROVAL_MODES),
        Pin.data("data_message", "message", Colors.blue, "right", pin_type="message"),
        Pin.data("data_result", "result", Colors.green, "right", pin_type="string"),
        Pin.data("data_tool", "tool", Colors.cyan, "right", pin_type="string"),
        Pin.data("data_is_error", "is_error", Colors.red, "right", pin_type="bool"),
        Pin.data("data_decision", "decision", Colors.pink, "right", pin_type="string"),
    ]

    async def execute(self, ctx: NodeContext):
        from acai.tasks.graph import ToolCallOutcome
        from acai.tasks.nodes import _tag_node

        call = normalize_call(ctx.inputs.get("call"))
        if not call:
            yield {"type": "warning", "data": {"node_id": ctx.node_id,
                                               "message": "Run Tool Call got no call"}}
            yield {"type": "output", "data": {"message": None, "result": "", "tool": "",
                                              "is_error": True, "decision": ""}}
            return
        out = ToolCallOutcome()
        async for ev in ctx.graph.execute_tool_call(
            call, out=out, persist=as_bool(value(ctx, "persist", True), True),
            hooks=_approval_hooks(str(value(ctx, "approval", "none"))),
        ):
            yield {"type": "event", "data": _tag_node(ev, ctx.node_id)}
        yield {"type": "output", "data": {
            "message": out.tool_msg, "result": out.result, "tool": out.tool_name,
            "is_error": out.is_error, "decision": out.decision or "",
        }}


@register
class ToolResultNode(NodeType):
    """A ``tool`` message answering a call by hand (skip, deny or replace a tool)."""

    type = "tool_result"
    label = "Tool Result"
    accent = Colors.amber
    description = "Answer a tool call without running it"
    category = "Tools"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_call", "call", Colors.amber, "left", pin_type="any", optional=False),
        Pin.data("data_text", "text", Colors.green, "left", pin_type="string"),
        Pin.data("data_message", "message", Colors.blue, "right", pin_type="message"),
    ]

    async def execute(self, ctx: NodeContext):
        call = normalize_call(ctx.inputs.get("call"))
        text = str(value(ctx, "text", "") or "[Skipped]")
        yield {"type": "output", "data": {"message": {
            "role": "tool", "tool_call_id": call.get("id", ""), "content": text,
        }}}


@register
class ApproveToolCallNode(NodeType):
    """Decide whether one tool call runs, and branch: ``run`` / ``skip``.

    The check behind *Run Tool Calls*' ``approval``, as its own node so a
    workflow can choose what happens to each call.  The saved permission
    rules decide first (allow / deny); otherwise ``approval`` says when to
    ask: ``risky`` (default: execute or write tools), ``execute``,
    ``write``, ``all`` or ``none`` (never ask).  The question offers
    *Always allow*, saved as a rule.  ``question`` replaces the default text.
    ``headless`` applies when nobody is connected: ``park`` (default: wait on
    the Approvals page), ``deny`` or ``approve``.

    ``call`` passes the call on: wire it into *Run Tool Call*.  On ``skip``,
    ``message`` is the ``tool`` message answering the call (``[Denied] …``),
    ready for *Tool Round Messages*; with ``persist`` (default on) the
    denied call is saved to the conversation like a call that ran.
    """

    type = "approve_tool_call"
    label = "Approve Tool Call"
    accent = "#ed8936"
    description = "Branch: run / skip one tool call (rules, then ask the user)"
    category = "Tools"
    pauses = True
    pins = [
        Pin.exec_in(),
        Pin.exec("exec_run", "run", Colors.green, "right"),
        Pin.exec("exec_skip", "skip", Colors.red, "right"),
        Pin.data("data_call", "call", Colors.amber, "left", pin_type="any", optional=False),
        Pin.data("data_approval", "approval", Colors.pink, "left", pin_type="string",
                 choices=APPROVAL_MODES),
        Pin.data("data_question", "question", Colors.green, "left", pin_type="string"),
        Pin.data("data_headless", "headless", Colors.pink, "left", pin_type="string",
                 choices=("park", "deny", "approve")),
        Pin.data("data_persist", "persist", Colors.pink, "left", pin_type="bool"),
        Pin.data("data_call_out", "call", Colors.amber, "right", pin_type="json"),
        Pin.data("data_approved", "approved", Colors.pink, "right", pin_type="bool"),
        Pin.data("data_decision", "decision", Colors.pink, "right", pin_type="string"),
        Pin.data("data_message", "message", Colors.blue, "right", pin_type="message"),
    ]

    async def execute(self, ctx: NodeContext):  # noqa: C901
        from acai.orchestrator.permissions import answer_kind
        from acai.tasks.graph import approval_element, is_affirmative
        from acai.tasks.hooks import ApprovalHook, HookContext, tool_call_parts

        graph = ctx.graph
        call = normalize_call(ctx.inputs.get("call"))
        name, args = tool_call_parts(call) if call else ("", {})
        call_id = str(call.get("id", "")) if call else ""
        mode = str(value(ctx, "approval", "risky") or "risky")
        conversation = getattr(graph, "conversation", "") or ""

        decision, reason = "allowed", ""
        if not name:
            decision, reason = "denied", "[Tool error] no tool call to approve"
            yield {"type": "warning", "data": {"node_id": ctx.node_id,
                                               "message": "Approve Tool Call got no call"}}
        elif mode != "none":
            hook = ApprovalHook({"mode": mode})
            d = await hook.before_tool_execution(
                HookContext(graph=graph, conversation=conversation), call)
            if d is not None and d.action in ("skip", "deny"):
                decision = "denied"
                reason = d.result or f"[Denied] {name} was not run"
            elif d is not None and d.action == "ask":
                rid = f"approve-{ctx.node_id}-{call_id or name}"
                headless = str(value(ctx, "headless", "park") or "park")
                no_user = not (getattr(graph, "input_queue", None) and conversation)
                preset = graph.take_preset_answer(rid)
                if preset is not None:
                    answer = preset
                elif no_user and headless in ("deny", "approve"):
                    answer = "yes" if headless == "approve" else "no user connected"
                else:
                    ui = approval_element(name, args, call_id,
                                          str(value(ctx, "question", "") or d.question),
                                          d.options)
                    ui["id"] = rid
                    box: dict = {}
                    async for ev in graph.ask_user(ui, out=box, request_id=rid, park=True):
                        yield {"type": "event", "data": ev}
                    answer = box.get("answer", "")
                    if callable(d.remember):
                        try:
                            d.remember(answer)
                        except Exception:  # noqa: BLE001 - saving a rule must not fail the call
                            log.exception("could not save the permission rule")
                if is_affirmative(answer) or answer_kind(answer) == "always":
                    decision = "approved"
                else:
                    decision = "denied"
                    reason = f"[Denied by user] {answer}".rstrip()

        ok = decision != "denied"
        graph.audit.record("tool.approved" if ok else "tool.denied", phase="node",
                           node_id=ctx.node_id, tool=name, decision=decision)
        message = None
        if not ok:
            message = {"role": "tool", "tool_call_id": call_id, "content": reason}
            if name and conversation and as_bool(value(ctx, "persist", True), True) \
                    and getattr(graph, "chat", None):
                graph.chat.append(conversation, {
                    "role": "tool_call", "name": name,
                    "content": json.dumps({"tool": name, "args": args}, ensure_ascii=False)})
                graph.chat.append(conversation, {"role": "tool_result", "content": reason,
                                                 "name": name})
        yield {"type": "output", "data": {
            "call_out": call, "approved": ok, "decision": decision, "message": message,
            "_exec": "exec_run" if ok else "exec_skip",
        }}


def tool_messages_in(raw: Any) -> list[dict]:
    """``tool`` messages from a list of messages, *Run Tool Call* outputs
    (``{"message": …}``) or nested lists; anything else is dropped."""
    out: list[dict] = []
    for item in raw if isinstance(raw, list) else [raw]:
        if isinstance(item, list):
            out.extend(tool_messages_in(item))
        elif isinstance(item, dict):
            msg = item.get("message") if isinstance(item.get("message"), dict) else item
            if msg.get("role") == "tool":
                out.append(msg)
    return out


@register
class ToolRoundMessagesNode(NodeType):
    """Append a tool round to the messages: the assistant message, then one
    ``tool`` message per call, in call order.

    The end of a hand-built tool round: ``results`` takes the ``tool``
    messages the round made (from *Run Tool Call*, *Approve Tool Call*'s
    ``skip`` message or *Tool Result*, e.g. collected by *For Each*).  A call
    left without an answer gets ``missing`` (default ``[Skipped] <tool> was not
    run``), or with ``drop_missing`` is taken out of the assistant message, so
    the history always pairs every call with one answer.  Answers to calls
    that are not in ``tool_calls`` are dropped.  ``include_assistant``
    (default on) as in *Run Tool Calls*.
    """

    type = "tool_round_messages"
    label = "Tool Round Messages"
    accent = Colors.blue
    description = "Messages + assistant call + tool answers → next messages"
    category = "Tools"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_messages", "messages", Colors.blue, "left", pin_type="message_list"),
        Pin.data("data_text", "text", Colors.green, "left", pin_type="string"),
        Pin.data("data_tool_calls", "tool_calls", Colors.amber, "left", pin_type="json"),
        Pin.data("data_results", "results", Colors.blue, "left", pin_type="any"),
        Pin.data("data_missing", "missing", Colors.green, "left", pin_type="string"),
        Pin.data("data_drop_missing", "drop_missing", Colors.pink, "left", pin_type="bool"),
        Pin.data("data_include_assistant", "include_assistant", Colors.pink, "left",
                 pin_type="bool"),
        Pin.data("data_messages_out", "messages", Colors.blue, "right", pin_type="message_list"),
        Pin.data("data_added", "added", Colors.blue, "right", pin_type="message_list"),
        Pin.data("data_missing_count", "missing_count", Colors.red, "right", pin_type="int"),
    ]

    async def execute(self, ctx: NodeContext):
        from acai.tasks.hooks import tool_call_parts

        history = ctx.inputs.get("messages")
        history = [m for m in history if isinstance(m, dict)] if isinstance(history, list) else []
        calls = [dict(c, id=c.get("id") or f"call_{i}")
                 for i, c in enumerate(tool_calls_in(ctx))]
        answers: dict[str, dict] = {}
        for msg in tool_messages_in(ctx.inputs.get("results")):
            cid = str(msg.get("tool_call_id") or "")
            answers.setdefault(cid, msg)  # the first answer to a call wins

        drop = as_bool(value(ctx, "drop_missing", False))
        template = str(value(ctx, "missing", "") or "[Skipped] {tool} was not run")
        kept: list[dict] = []
        tool_msgs: list[dict] = []
        missing = 0
        for call in calls:
            msg = answers.get(call["id"])
            if msg is None:
                missing += 1
                if drop:
                    continue
                name, _ = tool_call_parts(call)
                msg = {"role": "tool", "tool_call_id": call["id"],
                       "content": template.replace("{tool}", name or "the tool")}
            kept.append(call)
            tool_msgs.append(msg)

        added: list[dict] = []
        text = value(ctx, "text", "")
        if as_bool(value(ctx, "include_assistant", True), True) and (kept or text):
            added.append(assistant_message(text, kept))
        added.extend(tool_msgs)
        yield {"type": "output", "data": {
            "messages_out": history + added, "added": added, "missing_count": missing,
        }}


@register
class LoopGuardNode(NodeType):
    """Count passes through a loop; leave by ``exhausted`` after ``max`` passes.

    Emits the same ``tool_limit`` event as the packaged agent loop, so the
    chat shows that the cap was hit.  ``max`` 0 never stops (use a budget on
    the Start node instead).
    """

    type = "loop_guard"
    label = "Loop Guard"
    accent = Colors.red
    description = "Cap the number of loop iterations"
    category = "Flow"
    pins = [
        Pin.exec_in(),
        Pin.exec("exec_continue", "continue", Colors.green, "right"),
        Pin.exec("exec_exhausted", "exhausted", Colors.red, "right"),
        Pin.data("data_max", "max", Colors.amber, "left", pin_type="int"),
        Pin.data("data_count", "count", Colors.amber, "right", pin_type="int"),
    ]

    async def execute(self, ctx: NodeContext):
        limit = as_int(value(ctx, "max", 20), 20)
        store = ctx.work.setdefault("_variables", {})
        key = f"_loop_{ctx.data.get('name') or ctx.node_id}"
        count = as_int(store.get(key), 0) + 1
        store[key] = count
        if limit and count > limit:
            yield {"type": "event", "data": {"event_type": "tool_limit", "data": {
                "max_iterations": limit, "node_id": ctx.node_id,
                "conversation": getattr(ctx.graph, "conversation", ""),
            }}}
            yield {"type": "output", "data": {"count": count, "_exec": "exec_exhausted"}}
            return
        yield {"type": "output", "data": {"count": count, "_exec": "exec_continue"}}


# ===================================================================
# Shell
# ===================================================================

@register
class ShellNode(NodeType):
    """Run a shell command or script in the agent sandbox.

    Runs through the worker like an agent's ``shell_run`` /
    ``shell_run_script`` tool, so sandboxing, project scoping and audit
    apply.  The workflow author places this node, so the agent's tool
    list does not restrict it; put an *Approve* node in front for a
    human check.
    """

    type = "shell"
    label = "Shell"
    accent = "#4a5568"
    description = "Run a command / script in the sandbox"
    category = "Tools"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_command", "command", Colors.green, "left", pin_type="string"),
        Pin.data("data_script", "script", Colors.green, "left", pin_type="string"),
        Pin.data("data_interpreter", "interpreter", Colors.green, "left", pin_type="string",
                 choices=("bash", "sh", "python3")),
        Pin.data("data_cwd", "cwd", Colors.green, "left", pin_type="string"),
        Pin.data("data_timeout", "timeout", Colors.amber, "left", pin_type="int"),
        Pin.data("data_stdout", "stdout", Colors.green, "right", pin_type="string"),
        Pin.data("data_stderr", "stderr", Colors.red, "right", pin_type="string"),
        Pin.data("data_exit_code", "exit_code", Colors.amber, "right", pin_type="int"),
        Pin.data("data_result", "result", Colors.green, "right", pin_type="string"),
    ]

    async def execute(self, ctx: NodeContext):
        command = str(value(ctx, "command", "") or "")
        script = str(value(ctx, "script", "") or "")
        timeout = as_int(value(ctx, "timeout", 300), 300)
        args: dict = {"timeout": timeout}
        cwd = value(ctx, "cwd", "")
        if cwd:
            args["cwd"] = str(cwd)
        if script:
            tool = "shell_run_script"
            args.update(script=script, interpreter=str(value(ctx, "interpreter", "bash")))
        elif command:
            tool = "shell_run"
            args["command"] = command
        else:
            yield {"type": "warning", "data": {"node_id": ctx.node_id,
                                               "message": "Shell node has no command or script"}}
            yield {"type": "output", "data": {"stdout": "", "stderr": "", "exit_code": -1,
                                              "result": ""}}
            return

        start = {"event_type": "tool_start", "data": {
            "conversation": getattr(ctx.graph, "conversation", ""), "tool_name": tool,
            "args": args, "node_id": ctx.node_id}}
        yield {"type": "event", "data": start}
        raw = await ctx.graph.dispatch_tool(tool, args, enforce_agent_tools=False,
                                            sandbox=as_bool(ctx.data.get("sandbox", True), True))
        stdout, stderr, code = parse_shell_result(raw)
        yield {"type": "event", "data": {"event_type": "tool_end", "data": {
            "conversation": getattr(ctx.graph, "conversation", ""), "tool_name": tool,
            "result_preview": raw[:2000], "node_id": ctx.node_id}}}
        yield {"type": "output", "data": {"stdout": stdout, "stderr": stderr, "exit_code": code,
                                          "result": raw}}


def parse_shell_result(raw: str) -> tuple[str, str, int]:
    """``(stdout, stderr, exit_code)`` from a shell tool result (JSON or text)."""
    if raw.startswith("[Tool error]"):
        return "", raw, -1
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return raw, "", 0
    if not isinstance(data, dict):
        return raw, "", 0
    if data.get("error") == "timeout":
        return data.get("stdout", "") or "", f"timeout after {data.get('timeout')} s", 124
    code = data.get("returncode", data.get("exit_code", 0))
    return (data.get("stdout", data.get("output", "")) or "", data.get("stderr", "") or "",
            as_int(code, 0))
