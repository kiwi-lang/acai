"""Plain model calls for workflows: *Template* → *LLM Call* → *Accumulate*.

These rebuild what *Agent Call* does from parts a workflow can see and change:

* **Template** renders a Jinja template; every variable it reads is an input
  pin.  ``text`` is the result, ``message`` the same text as a chat message.
* **LLM Call** sends text (and/or a message list) straight to the model and
  returns the token ``stream``, like *Agent Call*, but with no agent
  definition: no agent template, tools or model routing unless wired in.

So ``Template(system) + Template(prompt) → LLM Call → Accumulate`` is an
Agent Call whose every step is in the graph.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from acai.tasks.nodes import Colors, NodeContext, NodeType, Pin, _options_pin, register
from acai.tasks.nodes_agent import options_in, value

log = logging.getLogger(__name__)

TEMPLATE_COLOR = "#c49a6c"

#: Names a template may use without an input pin (Jinja's own).
_JINJA_GLOBALS = {"range", "dict", "lipsum", "cycler", "joiner", "namespace", "loop", "true",
                  "false", "none", "True", "False", "None"}
_NAME_RE = re.compile(r"[A-Za-z_]\w*")
_BLOCK_RE = re.compile(r"\{\{([\s\S]*?)\}\}|\{%([\s\S]*?)%\}")
_STRING_RE = re.compile(r"\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'")
#: A pin id holds the name: keep the names a pin id can hold.
_RESERVED = {"text", "message", "role", "template"}


def _env():
    from jinja2.sandbox import SandboxedEnvironment

    env = SandboxedEnvironment(keep_trailing_newline=True)
    env.filters["transcript"] = transcript
    env.filters["json"] = lambda v: json.dumps(v, ensure_ascii=False, default=str)
    return env


def transcript(messages: Any) -> str:
    """A message list as ``role: content`` lines (what *Agent Call* sends as context)."""
    if isinstance(messages, str):
        return messages
    if not isinstance(messages, list):
        return "" if messages is None else str(messages)
    return "\n".join(f"{m.get('role', 'user')}: {m.get('content', '') or ''}"
                     for m in messages if isinstance(m, dict))


def template_names(source: str, *, reserved: bool = False) -> list[str]:
    """Variables *source* reads, in the order they first appear: its input pins.

    Names the template sets itself (``{% set %}``, loop targets) and Jinja's
    globals are left out; a template that does not parse has none.
    """
    from jinja2 import TemplateSyntaxError, meta

    source = str(source or "")
    try:
        free = meta.find_undeclared_variables(_env().parse(source))
    except TemplateSyntaxError:
        return []
    free -= _JINJA_GLOBALS
    ordered: list[str] = []
    code = " ".join(_STRING_RE.sub('""', b[0] or b[1]) for b in _BLOCK_RE.findall(source))
    for m in _NAME_RE.finditer(code):  # in order, outside text and string literals
        name = m.group(0)
        if name in free and name not in ordered:
            ordered.append(name)
    return [n for n in ordered if (n in _RESERVED) == reserved]


def render_template(source: str, values: dict) -> str:
    """Render *source* (sandboxed Jinja) with *values*; a missing value is empty."""
    return _env().from_string(str(source or "")).render(**values)


@register
class TemplateNode(NodeType):
    """Build text from a Jinja template; each variable it reads is an input pin.

    ``{{ name }}`` inserts a value, ``{% for m in history %}…{% endfor %}``
    loops, ``{{ history | transcript }}`` writes a message list as
    ``role: content`` lines, ``{{ data | json }}`` as JSON.  ``message`` is
    the text as a chat message with ``role`` (default ``user``), ready for
    *Append* or an LLM call's ``messages``.  ``text``, ``message``, ``role``
    and ``template`` are the node's own pins: they cannot be variables.
    """

    type = "template"
    label = "Template"
    accent = TEMPLATE_COLOR
    description = "Jinja text from inputs (the text fed to a model)"
    category = "Data"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_role", "role", Colors.pink, "left", pin_type="string",
                 choices=("user", "system", "assistant")),
        Pin.data("data_text", "text", Colors.green, "right", pin_type="string"),
        Pin.data("data_message", "message", Colors.blue, "right", pin_type="message"),
    ]

    @classmethod
    def dynamic_pins(cls, data: dict, spec: dict | None = None, **ctx: Any) -> list[Pin]:
        return [Pin.data(f"data_{n}", n, Colors.white, "left", pin_type="any")
                for n in template_names(data.get("template", ""))]

    async def execute(self, ctx: NodeContext):
        from jinja2 import TemplateError

        source = str(ctx.data.get("template", "") or "")
        values = {n: ctx.inputs.get(n, ctx.data.get(n)) for n in template_names(source)}
        values = {k: ("" if v is None else v) for k, v in values.items()}
        try:
            text = render_template(source, values)
        except TemplateError as exc:
            raise ValueError(f"Template: {exc}") from exc
        clash = template_names(source, reserved=True)
        if clash:
            yield {"type": "warning", "data": {"node_id": ctx.node_id, "message": (
                f"Template: {', '.join(clash)} cannot be a variable (a pin of the node); "
                "rename it")}}
        role = str(value(ctx, "role", "user") or "user")
        yield {"type": "output", "data": {"text": text,
                                          "message": {"role": role, "content": text}}}


def _messages(raw: Any) -> list[dict]:
    if isinstance(raw, dict):
        raw = [raw]
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return [{"role": "user", "content": raw}] if raw.strip() else []
    return [m for m in (raw or []) if isinstance(m, dict)] if isinstance(raw, list) else []


@register
class LLMCallNode(NodeType):
    """Send text to the model and return the token stream (wire it to *Accumulate*).

    The model sees ``system`` (if any), then ``messages`` (a history; its own
    system messages are kept when ``system`` is empty), then ``prompt`` as a
    user turn.  Nothing else is added: no agent template, tools or routing.
    ``tools`` (OpenAI tool definitions), ``provider`` / ``model`` (a model
    alone uses the active provider),
    ``options`` (Sampling / Grammar / LoRA) and ``format`` (a JSON schema the
    reply must follow) are passed when wired or set.  ``messages_sent`` is
    the list the model got, to append the reply to.
    """

    type = "llm_call"
    label = "LLM Call"
    accent = Colors.blue
    description = "Text → streamed response (no agent)"
    category = "Agent"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_prompt", "prompt", Colors.green, "left", pin_type="string"),
        Pin.data("data_system", "system", Colors.green, "left", pin_type="string"),
        Pin.data("data_messages", "messages", Colors.blue, "left", pin_type="message_list"),
        Pin.data("data_tools", "tools", Colors.amber, "left", pin_type="json"),
        Pin.data("data_provider", "provider", Colors.cyan, "left", pin_type="string"),
        Pin.data("data_model", "model", Colors.cyan, "left", pin_type="string"),
        Pin.data("data_stream_mode", "stream_mode", Colors.amber, "left", pin_type="string",
                 choices=("token", "reasoning", "silent")),
        Pin.data("data_format", "format", "#c06cdb", "left", pin_type="format"),
        _options_pin(),
        Pin.data("data_stream", "stream", Colors.green, "right", pin_type="stream"),
        Pin.data("data_payload", "payload", Colors.blue, "right", pin_type="json"),
        Pin.data("data_messages_sent", "messages_sent", Colors.blue, "right",
                 pin_type="message_list"),
    ]

    @staticmethod
    def build_payload(ctx: NodeContext) -> dict:
        from acai.provider.sampling import merge_sampling

        system = str(value(ctx, "system", "") or "")
        history = _messages(ctx.inputs.get("messages"))
        if system:
            history = [m for m in history if m.get("role") != "system"]
        messages = ([{"role": "system", "content": system}] if system else []) + history
        prompt = value(ctx, "prompt", "")
        if prompt not in ("", None):
            messages.append({"role": "user", "content": str(prompt)})

        payload: dict = {
            "task_id": ctx.work.get("task_id", ""),
            "kind": "llm_complete",
            "messages": messages,
            "conversation": getattr(ctx.graph, "conversation", "") or "",
            "agent": "",
        }
        tools = value(ctx, "tools")
        if isinstance(tools, str):
            try:
                tools = json.loads(tools)
            except json.JSONDecodeError:
                tools = None
        if isinstance(tools, dict):
            tools = [tools]
        if isinstance(tools, list) and tools:
            payload["tools"] = tools
        provider = str(value(ctx, "provider", "") or "")
        model = str(value(ctx, "model", "") or "")
        if model and not provider:  # the worker reads a model only with its provider
            cfg = getattr(ctx.graph, "config", None)
            try:
                provider = cfg.active_provider().name if cfg is not None else ""
            except Exception:  # noqa: BLE001 - no provider configured: model ignored
                provider = ""
        if provider:
            payload["provider"] = {"name": provider, "model": model}
        sampling = merge_sampling(None, options_in(ctx) or None)
        if sampling:
            payload["sampling"] = sampling
        fmt = ctx.inputs.get("format")
        if isinstance(fmt, dict) and fmt:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": fmt.get("title", "structured_output"),
                                "strict": True, "schema": fmt},
            }
        return payload

    async def execute(self, ctx: NodeContext):
        payload = self.build_payload(ctx)
        if not payload["messages"]:
            yield {"type": "warning", "data": {"node_id": ctx.node_id,
                                               "message": "LLM Call has nothing to send"}}
        stream_mode = str(value(ctx, "stream_mode", "token") or "token")
        yield {"type": "output", "data": {
            "stream": ctx.graph.dispatch(payload, stream_mode=stream_mode),
            "payload": payload,
            "messages_sent": list(payload["messages"]),
        }}
