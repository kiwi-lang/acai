"""Node type registry for DynamicGraph workflows.

Each node type is a subclass of :class:`NodeType`.  Register custom
nodes with the :func:`register` decorator or call it manually.

Built-in types
--------------
start, agent, agent_call, accumulate, stream_transform,
for_each, tool_loop, tool, append, reasoning_message, print,
condition, output, fetch_conversation, background_agent,
set_variable, get_variable

Creating a custom node
----------------------
::

    from acai.tasks.nodes import NodeType, Pin, NodeContext, register

    @register
    class MyNode(NodeType):
        type = "my_node"
        label = "My Node"
        accent = "#c45555"
        description = "Does something cool"
        pins = [
            Pin.exec_in(),
            Pin.exec_out(),
            Pin.data("data_input", "input", Colors.green, "left",
                     pin_type="string"),
            Pin.data("data_output", "output", Colors.green, "right",
                     pin_type="stream[string]"),
            Pin.data("data_mode", "mode", Colors.amber, "left",
                     pin_type="string", choices=("fast", "balanced", "quality")),
            Pin.data("data_enabled", "enabled", Colors.green, "left",
                     pin_type="bool"),
        ]

        async def execute(self, ctx: NodeContext):
            value = ctx.inputs.get("input", "")
            # yield events to stream to the user
            yield {"type": "event", "data": {"event_type": "token", "data": {"token": "hi"}}}
            # yield output to populate downstream data pins
            yield {"type": "output", "data": {"output": do_something(value)}}
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from acai.tasks.dynamic import DynamicGraph

log = logging.getLogger(__name__)

_VAR_RE = re.compile(r"\{\{(\w+)\}\}")


def substitute(template: str, variables: dict[str, str]) -> str:
    """Replace ``{{name}}`` placeholders with values from *variables*."""
    def _repl(m: re.Match) -> str:
        return variables.get(m.group(1), m.group(0))
    return _VAR_RE.sub(_repl, template)


# ===================================================================
# Colors (must stay in sync with the frontend C palette)
# ===================================================================

class Colors:
    white  = "#ccc"      # noqa: E221
    green  = "#7fba55"   # noqa: E221
    blue   = "#5b9bd5"   # noqa: E221
    amber  = "#d4a44c"   # noqa: E221
    cyan   = "#5cc6c6"   # noqa: E221
    red    = "#c45555"   # noqa: E221
    purple = "#9b7ed0"   # noqa: E221
    pink   = "#e06090"   # noqa: E221


# ===================================================================
# PinDef
# ===================================================================

@dataclass(frozen=True, slots=True)
class Pin:
    id: str
    label: str
    color: str
    side: str          # "left" | "right"
    kind: str          # "exec" | "data"
    pin_type: str = "string"   # "string" | "bool" | "int" | "float" | "json"
                               # | "stream" | "stream[string]" | "stream[json]"
                               # | "message" | "message_list" | "format" | "any"
    choices: tuple[str, ...] = ()
    dynamic_choices: str = ""   # "agents" | "conversations" — frontend fetches list
    optional: bool = True

    def to_dict(self) -> dict:
        d: dict = {
            "id": self.id, "label": self.label, "color": self.color,
            "side": self.side, "kind": self.kind, "pin_type": self.pin_type,
            "optional": self.optional,
        }
        if self.choices:
            d["choices"] = list(self.choices)
        if self.dynamic_choices:
            d["dynamic_choices"] = self.dynamic_choices
        return d

    # Convenience constructors
    @staticmethod
    def exec_in() -> Pin:
        return Pin("exec_in", "", Colors.white, "left", "exec")

    @staticmethod
    def exec_out() -> Pin:
        return Pin("exec_out", "", Colors.white, "right", "exec")

    @staticmethod
    def exec(id: str, label: str, color: str, side: str) -> Pin:
        return Pin(id, label, color, side, "exec")

    @staticmethod
    def data(
        id: str,
        label: str,
        color: str,
        side: str,
        pin_type: str = "string",
        choices: tuple[str, ...] | list[str] = (),
        dynamic_choices: str = "",
        optional: bool = True,
    ) -> Pin:
        return Pin(
            id, label, color, side, "data",
            pin_type=pin_type,
            choices=tuple(choices),
            dynamic_choices=dynamic_choices,
            optional=optional,
        )


# ===================================================================
# Pin-type compatibility
# ===================================================================

def pin_types_compatible(source_type: str, target_type: str) -> bool:
    """Check whether two pin types are compatible for a data edge."""
    if source_type == "any" or target_type == "any":
        return True
    return source_type == target_type


# ===================================================================
# NodeContext — passed to every node's execute method
# ===================================================================

@dataclass
class NodeContext:
    graph: DynamicGraph
    node_id: str
    data: dict                 # per-node config from the spec
    inputs: dict[str, Any]     # resolved data-pin inputs
    work: dict                 # top-level work dict

    @property
    def agent_name(self) -> str:
        """Agent name selected in the chat input."""
        return self.work.get("agent", "default")

    @property
    def provider(self) -> str:
        """Provider name selected in the chat input (``"auto"`` if default)."""
        return self.work.get("provider", "auto")

    @property
    def model(self) -> str:
        """Resolved model identifier for the active provider."""
        return self.work.get("model", "")

    @property
    def enable_thinking(self) -> bool | None:
        """Thinking toggle state from the chat input (``None`` if unset)."""
        return self.work.get("enable_thinking")


# ===================================================================
# NodeType — base class
# ===================================================================

class NodeType:
    """Base class for all graph node types.

    Subclass attributes:

    * ``type``        — unique string identifier (e.g. ``"agent"``).
    * ``label``       — human-readable name.
    * ``accent``      — hex color for the node header.
    * ``description`` — short tooltip text.
    * ``category``    — grouping label for palette/menus (default ``"General"``).
    * ``pins``        — list of :class:`Pin` definitions.

    The ``execute`` method is an **async generator** that yields
    tagged event dicts:

    * ``{"type": "event", "data": ...}`` — forwarded to the user
      as-is (SSE tokens, tool progress, etc.).
    * ``{"type": "output", "data": {pin: value, ...}}`` — consumed
      by ``DynamicGraph`` to populate downstream data pins.
    """

    type: str = ""
    label: str = ""
    accent: str = "#888"
    description: str = ""
    category: str = "General"
    pins: list[Pin] = []

    @classmethod
    def dynamic_pins(
        cls,
        data: dict,
        spec: dict | None = None,
        **ctx: Any,
    ) -> list[Pin]:
        """Return extra pins that depend on node configuration.

        Override in subclasses whose pins change based on the node's
        ``data`` (e.g. a selected tool, a connected schema).  The
        type checker and frontend call this to resolve pin types for
        handles that aren't in the static ``pins`` list.

        Parameters
        ----------
        data:
            The node's ``data`` dict from the workflow spec.
        spec:
            The full workflow spec (nodes + edges) — needed when
            dynamic pins depend on other nodes in the graph.
        **ctx:
            Extra context, e.g. ``tool_defs`` for tool registries.
        """
        return []

    async def execute(self, ctx: NodeContext):
        """Async generator yielding ``{"type": ..., "data": ...}`` dicts."""
        yield {"type": "output", "data": {}}
        return  # noqa: B901

    def to_dict(self) -> dict:
        return {
            "type": self.type,
            "label": self.label,
            "accent": self.accent,
            "description": self.description,
            "category": self.category,
            "pins": [p.to_dict() for p in self.pins],
        }


#: Settings any node accepts, applied by the executor (``tasks/dynamic.py``):
#: ``on_error`` stop | continue | branch (``branch`` adds an ``error`` exec
#: output and ``error`` data output), ``retries`` and ``retry_delay``
#: (seconds, doubled each retry), ``fallback_providers`` (tried in order
#: after the retries), ``provider`` / ``provider_model`` (run this node on
#: another provider, e.g. a small model for a side task).
RUN_SETTINGS = ("on_error", "retries", "retry_delay", "fallback_providers",
                "provider", "provider_model")


def settings_pins(data: dict | None) -> list[Pin]:
    """Pins the node settings add (see :data:`RUN_SETTINGS`)."""
    on_error = str((data or {}).get("on_error") or "")
    pins: list[Pin] = []
    if on_error == "branch":
        pins.append(Pin.exec("exec_error", "error", Colors.red, "right"))
    if on_error in ("branch", "continue"):
        pins.append(Pin.data("data_error", "error", Colors.red, "right", pin_type="string"))
    return pins


def node_pins(nt: "NodeType", data: dict | None, spec: dict | None = None,
              **ctx: Any) -> list[Pin]:
    """Static, dynamic and settings pins of a node."""
    data = dict(data or {})
    return list(nt.pins) + list(nt.dynamic_pins(data, spec, **ctx)) + settings_pins(data)


# ===================================================================
# Registry
# ===================================================================

_REGISTRY: dict[str, NodeType] = {}


def register(cls: type[NodeType]) -> type[NodeType]:
    """Class decorator — register a node type."""
    inst = cls()
    if not inst.type:
        raise ValueError(f"{cls.__name__}.type must be a non-empty string")
    _REGISTRY[inst.type] = inst
    return cls


def get(type_name: str) -> NodeType | None:
    """Look up a registered node type by its string id."""
    return _REGISTRY.get(type_name)


#: Node types that were renamed: ``old → current``.  Saved graphs that still
#: use an old name are rewritten on load by :func:`migrate_spec`.
NODE_TYPE_ALIASES: dict[str, str] = {
    "agent": "simple_agent",  # pre-2026-05 graphs (context in, response out)
}


def migrate_spec(spec: dict) -> list[str]:
    """Rewrite renamed node types in a workflow spec, in place.

    Returns a human-readable list of what changed (empty when nothing did).
    """
    changes: list[str] = []
    for node in spec.get("nodes") or []:
        if not isinstance(node, dict):
            continue
        old = node.get("type", "")
        new = NODE_TYPE_ALIASES.get(old)
        if new and old not in _REGISTRY:
            node["type"] = new
            changes.append(f"{node.get('id', '?')}: {old} → {new}")
    return changes


def all_types() -> list[NodeType]:
    """Return all registered node types (ordered by registration)."""
    return list(_REGISTRY.values())


def describe_registry() -> str:
    """Generate a markdown description of all registered node types.

    Used to dynamically populate agent system prompts (e.g. graph_builder)
    so they always reflect the current node definitions.
    """
    pin_types_seen: set[str] = set()
    categories: dict[str, list[NodeType]] = {}
    for nt in _REGISTRY.values():
        categories.setdefault(nt.category, []).append(nt)
        for p in nt.pins:
            if p.kind == "data":
                pin_types_seen.add(p.pin_type)

    lines: list[str] = ["## Available Node Types\n"]

    for cat, nodes in categories.items():
        lines.append(f"### {cat} Nodes\n")
        for nt in nodes:
            lines.append(f"**{nt.type}** — {nt.description}")

            inputs = [p for p in nt.pins if p.side == "left"]
            outputs = [p for p in nt.pins if p.side == "right"]

            if inputs:
                parts = []
                for p in inputs:
                    req = ", required" if not p.optional else ""
                    if p.kind == "exec":
                        parts.append(f"`{p.id}`")
                    else:
                        parts.append(f"`{p.id}` ({p.pin_type}{req})")
                lines.append(f"- Inputs: {', '.join(parts)}")

            if outputs:
                parts = []
                for p in outputs:
                    if p.kind == "exec":
                        parts.append(f"`{p.id}`")
                    else:
                        parts.append(f"`{p.id}` ({p.pin_type})")
                lines.append(f"- Outputs: {', '.join(parts)}")

            lines.append("")

    lines.append("## Pin Type System\n")
    sorted_types = sorted(pin_types_seen)
    lines.append(f"Pin types: {', '.join(f'`{t}`' for t in sorted_types)}.")
    lines.append("- `format` carries a structured output format — distinct from `json`.")
    lines.append("- `any` is compatible with all types.")
    lines.append("- Otherwise, source and target pin types must match exactly.")
    lines.append("- Data pin IDs always start with `data_` (e.g. `data_context`).")
    lines.append("- Exec pin IDs always start with `exec_` (e.g. `exec_in`, `exec_out`).")

    return "\n".join(lines)


# ===================================================================
# Helpers
# ===================================================================

_AGENT_NODE_KEYS = frozenset({
    "label", "agent", "prompt_template", "stream_mode",
    "preview_message", "expression", "tool", "args", "args_json",
    "target_mode", "mode", "conversation_id", "debug",
    "options", "hooks", "approval",
})


def _options_input(ctx: "NodeContext") -> dict | None:
    """The ``options`` (sampling / grammar / LoRA) wired into an agent node."""
    opts = ctx.inputs.get("options")
    if opts is None:
        opts = ctx.data.get("options")
    if isinstance(opts, str) and opts.strip():
        try:
            opts = json.loads(opts)
        except json.JSONDecodeError:
            return None
    return opts if isinstance(opts, dict) and opts else None


def _options_pin() -> "Pin":
    return Pin.data("data_options", "options", "#9f7aea", "left", pin_type="options")


def _extra_context(ctx: NodeContext) -> dict[str, Any] | None:
    """Collect extra template variables from node data and wired inputs.

    Any key in ``ctx.data`` or ``ctx.inputs`` that is not a well-known
    node configuration key is treated as an extra Jinja2 template variable.
    """
    extra: dict[str, Any] = {}
    for key, value in ctx.data.items():
        if key.startswith("_") or key in _AGENT_NODE_KEYS:
            continue
        extra[key] = value
    for key, value in ctx.inputs.items():
        if key.startswith("_") or key in _AGENT_NODE_KEYS:
            continue
        if key in ("agent", "context", "stream_mode", "phase", "format", "force_format"):
            continue
        extra[key] = value
    return extra or None


# ===================================================================
# Built-in node types
# ===================================================================

def _templated_turn(ctx: NodeContext, context: list, agent_work: dict) -> list[dict]:
    """The messages an agent node sends for a *context* message list.

    Without a ``prompt_template`` the context is sent as is.  A template that
    holds ``{{context}}`` already carries the transcript: it is sent as one
    user turn.  Any other template is an instruction about the conversation:
    it is asked after it.  (Before 2026-12-18 a template was dropped
    whenever a context list was wired.)
    """
    template = str(ctx.data.get("prompt_template") or "")
    if not template:
        return list(context)
    turn = {"role": "user", "content": agent_work.get("message", "")}
    if "{{context}}" in template.replace(" ", ""):
        return [turn]
    return list(context) + [turn]


@register
class StartNode(NodeType):
    type = "start"
    label = "Start"
    accent = Colors.green
    category = "Flow"
    pins = [
        Pin.exec_out(),
        Pin.data("data_conversation", "conversation", Colors.blue, "right",
                 pin_type="message_list"),
        Pin.data("data_history", "history", Colors.blue, "right",
                 pin_type="message_list"),
        Pin.data("data_message", "message", Colors.amber, "right",
                 pin_type="message"),
        Pin.data("data_agent", "agent", Colors.purple, "right",
                 pin_type="string"),
        Pin.data("data_model", "model", Colors.cyan, "right",
                 pin_type="string"),
    ]
    description = ("Entry point. conversation = everything stored, including this turn's "
                   "message; history = the turns before it (append message to rebuild).")

    async def execute(self, ctx: NodeContext):
        msg_text = (ctx.work.get("message", "")
                    or ctx.data.get("preview_message", ""))
        message: dict = {"role": "user", "content": msg_text}

        conversation: list = []
        conv_id = getattr(ctx.graph, "conversation", "")
        if conv_id and hasattr(ctx.graph, "chat"):
            conversation = list(ctx.graph.chat.read(conv_id))
        elif isinstance(ctx.work.get("history_override"), list):
            # A workflow run by Call Workflow with a history wired in.
            conversation = list(ctx.work["history_override"]) + (
                [message] if msg_text else [])

        # The route stores the user's message before the graph runs.
        history = conversation
        if (conversation and conversation[-1].get("role") == "user"
                and conversation[-1].get("content") == msg_text):
            history = conversation[:-1]

        yield {"type": "output", "data": {
            "message": message,
            "conversation": conversation,
            "history": history,
            "agent": ctx.agent_name,
            "model": ctx.model,
        }}


@register
class AgentCallNode(NodeType):
    """Pure LLM agent call — prepare, dispatch, return the stream.

    Calls ``prepare()`` then ``dispatch()``.  Token events are pushed
    to the user in real time by ``dispatch()`` via the tracker.

    Returns a bundled dict on the ``stream`` pin so downstream nodes
    (AccForward, ToolLoop, etc.) can inspect or transform the result.

    When a ``format`` is connected, the schema is always passed to the
    template as ``extra_context["response_format_schema"]``.  If
    ``force_format`` is enabled, the schema is also set as the API-level
    ``response_format`` constraint (structured output).
    """

    type = "agent_call"
    label = "Agent Call"
    accent = Colors.blue
    description = "LLM call"
    category = "Agent"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_agent", "agent", Colors.cyan, "left", pin_type="string",
                 dynamic_choices="agents"),
        Pin.data("data_context", "context", Colors.blue, "left",
                 pin_type="message_list"),
        Pin.data("data_stream_mode", "stream_mode", Colors.amber, "left",
                 pin_type="string",
                 choices=("token", "reasoning", "silent")),
        Pin.data("data_format", "format", "#c06cdb", "left",
                 pin_type="format"),
        Pin.data("data_force_format", "force_format", "#c06cdb", "left",
                 pin_type="bool"),
        _options_pin(),
        Pin.data("data_stream", "stream", Colors.green, "right",
                 pin_type="stream"),
        Pin.data("data_payload", "payload", Colors.blue, "right",
                 pin_type="json"),
    ]

    async def execute(self, ctx: NodeContext):
        agent_name = (ctx.inputs.get("agent", "") or ctx.data.get("agent", "default"))
        stream_mode = (ctx.inputs.get("stream_mode", "") or ctx.data.get("stream_mode", "token"))
        context = ctx.inputs.get("context", [])

        agent_work = dict(ctx.work)

        if isinstance(context, list):
            context_str = "\n".join(
                f"{m.get('role', 'user')}: {m.get('content', '')}"
                for m in context if isinstance(m, dict)
            ) if context else ""
        else:
            context_str = str(context)

        agent_work["message"] = context_str

        if ctx.data.get("prompt_template"):
            variables = {"context": context_str, "input": context_str,
                         "message": ctx.work.get("message", "")}
            agent_work["message"] = substitute(
                ctx.data["prompt_template"], variables,
            )

        # Template variables set by earlier nodes (e.g. Load Transcript's
        # transcript_path), then this node's own extras.
        extra = {**(ctx.work.get("extra_context") or {}), **(_extra_context(ctx) or {})}
        fmt = ctx.inputs.get("format")
        if fmt and isinstance(fmt, dict):
            extra["response_format_schema"] = fmt

        prepare_kwargs: dict[str, Any] = {}
        if extra:
            prepare_kwargs["extra_context"] = extra
        log.info("AgentCallNode[%s] agent=%s inputs=%s extra=%s",
                 ctx.node_id, agent_name, list(ctx.inputs.keys()),
                 list(extra.keys()) if extra else None)
        if _options_input(ctx):
            prepare_kwargs["options"] = _options_input(ctx)
        payload = ctx.graph.prepare(agent_name, agent_work, **prepare_kwargs)

        if isinstance(context, list) and context:
            prepared = payload.get("messages", [])
            system_msgs = [m for m in prepared if m.get("role") == "system"]
            payload["messages"] = system_msgs + _templated_turn(ctx, context, agent_work)

        force_format = ctx.inputs.get("force_format", ctx.data.get("force_format", False))
        if fmt and isinstance(fmt, dict) and force_format:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": fmt.get("title", "structured_output"),
                    "strict": True,
                    "schema": fmt,
                },
            }

        yield {
            "type": "output",
            "data": {
                "stream": ctx.graph.dispatch(payload, stream_mode=stream_mode),
                "payload": payload,
            },
        }


@register
class AccumulateNode(NodeType):
    """Consume a token stream, forward events to the user, and accumulate.

    Each event from the stream is yielded through to the user while
    the full text and reasoning are accumulated for downstream pins.
    """

    type = "accumulate"
    label = "Accumulate"
    accent = Colors.green
    description = "Stream to response"
    category = "Agent"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_stream", "stream", Colors.green, "left",
                 pin_type="stream", optional=False),
        Pin.data("data_event_mode", "event_mode", Colors.purple, "left",
                 pin_type="string"),
        Pin.data("data_response", "response", Colors.amber, "right",
                 pin_type="message"),
        Pin.data("data_text", "text", Colors.green, "right",
                 pin_type="string"),
        Pin.data("data_reasoning", "reasoning", Colors.purple, "right",
                 pin_type="string"),
        Pin.data("data_tool_calls", "tool_calls", Colors.amber, "right",
                 pin_type="json"),
    ]

    async def execute(self, ctx: NodeContext):
        from acai.tasks.graph import Acc

        stream = ctx.inputs.get("stream")
        if stream is None:
            yield {"type": "output", "data": {
                "response": {"role": "assistant", "content": ""},
                "text": "",
                "reasoning": "",
                "tool_calls": [],
            }}
            return

        event_mode = (ctx.inputs.get("event_mode")
                      or ctx.data.get("event_mode", ""))

        acc = Acc(stream)
        async for event in acc:
            if event_mode == "silent":
                continue
            if event_mode and event.get("event_type") in ("token", "reasoning"):
                event = {**event, "event_type": event_mode}
            yield {"type": "event", "data": event}

        yield {"type": "output", "data": {
            "response": {"role": "assistant", "content": acc.text},
            "text": acc.text,
            "reasoning": acc.reasoning,
            "tool_calls": acc.tool_calls,
        }}


@register
class TTSAccumulateNode(NodeType):
    """Accumulate tokens, forward text events, and emit audio at sentence boundaries.

    Behaves like ``AccumulateNode`` but also synthesizes text into base64
    PCM audio chunks (via ``TTSService``) emitted as ``audio`` SSE events.
    """

    type = "tts_accumulate"
    label = "TTS Accumulate"
    accent = Colors.green
    description = "Stream to response + TTS audio"
    category = "Agent"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_stream", "stream", Colors.green, "left",
                 pin_type="stream", optional=False),
        Pin.data("data_event_mode", "event_mode", Colors.purple, "left",
                 pin_type="string"),
        Pin.data("data_response", "response", Colors.amber, "right",
                 pin_type="message"),
        Pin.data("data_text", "text", Colors.green, "right",
                 pin_type="string"),
        Pin.data("data_reasoning", "reasoning", Colors.purple, "right",
                 pin_type="string"),
        Pin.data("data_tool_calls", "tool_calls", Colors.amber, "right",
                 pin_type="json"),
    ]

    _DEFAULT_SENTENCE_END = r"[.!?]\s"
    _DEFAULT_CLAUSE_BREAK = r"[,;:\n\u2014]\s"
    _DEFAULT_MIN_CLAUSE_LEN = 40

    async def execute(self, ctx: NodeContext):
        from acai.tasks.graph import Acc

        stream = ctx.inputs.get("stream")
        if stream is None:
            yield {"type": "output", "data": {
                "response": {"role": "assistant", "content": ""},
                "text": "", "reasoning": "", "tool_calls": [],
            }}
            return

        tts_svc = ctx.data.get("_tts_service")
        if tts_svc is None:
            try:
                cfg = ctx.graph.config
                from acai.orchestrator.tts import TTSService
                tts_svc = TTSService(cfg.tts, workspace=cfg.workspace)
                log.info("TTSAccumulateNode: created TTSService (enabled=%s, voice=%s)",
                         tts_svc.enabled, cfg.tts.voice)
            except Exception:
                log.warning("TTSAccumulateNode: TTS service unavailable, falling back to plain accumulate",
                            exc_info=True)
                tts_svc = None

        if tts_svc and not tts_svc.enabled:
            log.info("TTSAccumulateNode: TTS is disabled in config, audio will not be generated")

        tts_cfg = getattr(ctx.graph.config, "tts", None)
        sentence_end_re = re.compile(
            getattr(tts_cfg, "sentence_end", None) or self._DEFAULT_SENTENCE_END)
        clause_break_re = re.compile(
            getattr(tts_cfg, "clause_break", None) or self._DEFAULT_CLAUSE_BREAK)
        min_clause_len = getattr(tts_cfg, "min_clause_len", None) or self._DEFAULT_MIN_CLAUSE_LEN
        log.info("TTSAccumulateNode: sentence_end=%s  clause_break=%s  min_clause=%d",
                 sentence_end_re.pattern, clause_break_re.pattern, min_clause_len)

        event_mode = (ctx.inputs.get("event_mode")
                      or ctx.data.get("event_mode", ""))

        import asyncio

        acc = Acc(stream)
        sentence_buf = ""
        audio_chunks_sent = 0
        loop = asyncio.get_event_loop()

        # Queue of futures so synthesis runs in a thread while
        # we keep consuming tokens without blocking.
        pending_audio: list[asyncio.Future] = []

        def _synth(text: str) -> dict | None:
            try:
                pcm = tts_svc.synthesize_pcm(text)  # type: ignore[union-attr]
                return {
                    "type": "event",
                    "data": {
                        "event_type": "audio",
                        "data": tts_svc.audio_event(pcm),  # type: ignore[union-attr]
                    },
                }
            except Exception:
                log.warning("TTS synthesis failed for chunk", exc_info=True)
                return None

        async def _flush_audio():
            """Yield any completed audio futures in order."""
            nonlocal audio_chunks_sent
            while pending_audio and pending_audio[0].done():
                fut = pending_audio.pop(0)
                result = fut.result()
                if result:
                    audio_chunks_sent += 1
                    yield result

        async for event in acc:
            if event_mode == "silent":
                continue
            if event_mode and event.get("event_type") in ("token", "reasoning"):
                event = {**event, "event_type": event_mode}
            yield {"type": "event", "data": event}

            if tts_svc and tts_svc.enabled and event.get("event_type") == "token":
                sentence_buf += event.get("data", {}).get("token", "")

                if sentence_end_re.search(sentence_buf):
                    # Full sentence — split and speak all complete ones
                    sentences = tts_svc.split_sentences(sentence_buf)
                    to_speak = sentences[:-1] if len(sentences) > 1 else sentences
                    sentence_buf = sentences[-1] if len(sentences) > 1 else ""
                    for s in to_speak:
                        pending_audio.append(loop.run_in_executor(None, _synth, s))
                elif (len(sentence_buf) >= min_clause_len
                      and clause_break_re.search(sentence_buf)):
                    # Long clause — split at the last clause break
                    m = None
                    for m in clause_break_re.finditer(sentence_buf):
                        pass
                    if m:
                        split_at = m.end()
                        to_speak = sentence_buf[:split_at].strip()
                        sentence_buf = sentence_buf[split_at:]
                        if to_speak:
                            pending_audio.append(loop.run_in_executor(None, _synth, to_speak))

            # Drain completed audio without blocking token consumption
            async for audio_evt in _flush_audio():
                yield audio_evt

        # Flush remaining text
        if tts_svc and tts_svc.enabled and sentence_buf.strip():
            pending_audio.append(loop.run_in_executor(None, _synth, sentence_buf.strip()))

        # Await all remaining audio futures in order
        for fut in pending_audio:
            try:
                result = await fut
                if result:
                    audio_chunks_sent += 1
                    yield result
            except Exception:
                log.warning("TTS synthesis failed for queued chunk", exc_info=True)

        log.info("TTSAccumulateNode: done, sent %d audio chunks", audio_chunks_sent)

        yield {"type": "output", "data": {
            "response": {"role": "assistant", "content": acc.text},
            "text": acc.text,
            "reasoning": acc.reasoning,
            "tool_calls": acc.tool_calls,
        }}


@register
class SimpleAgentNode(NodeType):
    """Agent call + accumulate in a single node.

    Equivalent to wiring ``agent_call.data_stream → accumulate.data_stream``
    but collapsed into one canvas node for simpler workflows.

    When a ``format`` is connected, the schema is always passed to the
    template as ``extra_context["response_format_schema"]``.  If
    ``force_format`` is enabled, the schema is also set as the API-level
    ``response_format`` constraint (structured output).
    """

    type = "simple_agent"
    label = "Simple Agent"
    accent = Colors.blue
    description = "Agent call + accumulate (combined)"
    category = "Agent"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_agent", "agent", Colors.cyan, "left", pin_type="string",
                 dynamic_choices="agents"),
        Pin.data("data_context", "context", Colors.blue, "left",
                 pin_type="message_list"),
        Pin.data("data_stream_mode", "stream_mode", Colors.amber, "left",
                 pin_type="string",
                 choices=("token", "reasoning", "silent")),
        Pin.data("data_format", "format", "#c06cdb", "left",
                 pin_type="format"),
        Pin.data("data_force_format", "force_format", "#c06cdb", "left",
                 pin_type="bool"),
        _options_pin(),
        Pin.data("data_response", "response", Colors.amber, "right",
                 pin_type="message"),
        Pin.data("data_text", "text", Colors.green, "right",
                 pin_type="string"),
        Pin.data("data_reasoning", "reasoning", Colors.purple, "right",
                 pin_type="string"),
        Pin.data("data_tool_calls", "tool_calls", Colors.amber, "right",
                 pin_type="json"),
        Pin.data("data_payload", "payload", Colors.blue, "right",
                 pin_type="json"),
    ]

    async def execute(self, ctx: NodeContext):
        from acai.tasks.graph import Acc

        agent_name = (ctx.inputs.get("agent", "") or ctx.data.get("agent", "default"))
        stream_mode = (ctx.inputs.get("stream_mode", "") or ctx.data.get("stream_mode", "token"))
        context = ctx.inputs.get("context", [])

        agent_work = dict(ctx.work)

        if isinstance(context, list):
            context_str = "\n".join(
                f"{m.get('role', 'user')}: {m.get('content', '')}"
                for m in context if isinstance(m, dict)
            ) if context else ""
        else:
            context_str = str(context)

        agent_work["message"] = context_str

        if ctx.data.get("prompt_template"):
            variables = {"context": context_str, "input": context_str,
                         "message": ctx.work.get("message", "")}
            agent_work["message"] = substitute(
                ctx.data["prompt_template"], variables,
            )

        extra = _extra_context(ctx) or {}
        fmt = ctx.inputs.get("format")
        if fmt and isinstance(fmt, dict):
            extra["response_format_schema"] = fmt

        prepare_kwargs: dict[str, Any] = {}
        if extra:
            prepare_kwargs["extra_context"] = extra
        log.info("SimpleAgentNode[%s] agent=%s inputs=%s extra=%s",
                 ctx.node_id, agent_name, list(ctx.inputs.keys()),
                 list(extra.keys()) if extra else None)
        if _options_input(ctx):
            prepare_kwargs["options"] = _options_input(ctx)
        payload = ctx.graph.prepare(agent_name, agent_work, **prepare_kwargs)

        if isinstance(context, list) and context:
            prepared = payload.get("messages", [])
            system_msgs = [m for m in prepared if m.get("role") == "system"]
            payload["messages"] = system_msgs + _templated_turn(ctx, context, agent_work)

        force_format = ctx.inputs.get("force_format", ctx.data.get("force_format", False))
        if fmt and isinstance(fmt, dict) and force_format:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": fmt.get("title", "structured_output"),
                    "strict": True,
                    "schema": fmt,
                },
            }

        stream = ctx.graph.dispatch(payload, stream_mode=stream_mode)

        acc = Acc(stream)
        failed = False
        async for event in acc:
            if event.get("event_type") == "error":
                failed = True
                yield {"type": "event", "data": event}
                continue
            if stream_mode == "silent":
                continue
            yield {"type": "event", "data": event}

        if failed and _truthy(ctx.data.get("abort_on_error", True)):
            # The error was already reported; stop the workflow like the
            # Python graphs do instead of feeding an empty reply downstream.
            yield {"type": "output", "data": {"_abort": True}}
            return

        yield {"type": "output", "data": {
            "response": {"role": "assistant", "content": acc.text},
            "text": acc.text,
            "reasoning": acc.reasoning,
            "tool_calls": acc.tool_calls,
            "payload": payload,
        }}


@register
class StreamTransformNode(NodeType):
    """Relabel stream event modes (e.g. token -> reasoning).

    Takes the bundled stream dict from :class:`AgentCallNode` (or a
    plain token list) and rewrites the ``mode`` field of every event
    to the value configured in ``node.data.target_mode``.  Useful when
    you want the agent to dispatch in default ``"token"`` mode but
    display the result as ``"reasoning"`` (or vice-versa) without
    changing the agent node itself.
    """

    type = "stream_transform"
    label = "Stream Transform"
    accent = Colors.purple
    description = "Relabel stream mode"
    category = "Agent"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_stream", "stream", Colors.green, "left",
                 pin_type="stream", optional=False),
        Pin.data("data_stream_out", "stream_out", Colors.green, "right",
                 pin_type="stream"),
    ]

    async def execute(self, ctx: NodeContext):
        stream = ctx.inputs.get("stream")
        target_mode = ctx.data.get("target_mode", "reasoning")

        async def transformed():
            if stream is None:
                return
            async for event in stream:
                if event.get("event_type") in ("token", "reasoning"):
                    yield {**event, "event_type": target_mode}
                else:
                    yield event

        yield {"type": "output", "data": {"stream_out": transformed()}}


def _max_iterations(ctx: "NodeContext", agent_name: str = "") -> int:
    """Tool-round cap for a node: node data > agent definition > default."""
    from acai.tasks.graph import _MAX_TOOL_ROUNDS

    raw = ctx.data.get("max_iterations")
    try:
        if raw not in (None, ""):
            return max(1, int(raw))
    except (TypeError, ValueError):
        pass
    if agent_name:
        try:
            agent_def = ctx.graph.agent(agent_name)
        except Exception:
            agent_def = None
        value = getattr(agent_def, "max_iterations", None)
        if isinstance(value, int) and value > 0:
            return value
    value = getattr(ctx.graph, "_agent_max_iterations", None)
    return value if isinstance(value, int) and value > 0 else _MAX_TOOL_ROUNDS


def _loop_hooks(ctx: "NodeContext"):
    """Hooks for an agent_loop node: the agent's own + the node's ``hooks`` / ``approval``.

    Returns ``None`` when the node adds nothing (the loop then uses the
    agent's hooks, set by ``prepare``).
    """
    from acai.tasks.hooks import HookChain, LoopHooks, build_chain

    specs = ctx.inputs.get("hooks")
    if specs is None:
        specs = ctx.data.get("hooks")
    if isinstance(specs, str):
        try:
            specs = json.loads(specs) if specs.strip() else []
        except json.JSONDecodeError:
            specs = [s.strip() for s in specs.split(",") if s.strip()]
    if isinstance(specs, (dict, str)):
        specs = [specs]
    specs = list(specs or [])
    approval = ctx.inputs.get("approval") or ctx.data.get("approval") or ""
    if approval and approval != "none":
        specs.append({"name": "approval", "config": {"mode": approval}})
    if not specs:
        return None
    own = getattr(ctx.graph, "_agent_hooks", None)
    chain = build_chain(specs)
    if isinstance(own, LoopHooks):
        return HookChain([own, *chain.hooks])
    return chain


def _truthy(value: Any) -> bool:
    return value is True or str(value).lower() in ("true", "1", "yes", "on")


def _tag_node(event: dict, node_id: str) -> dict:
    """Attach the node id to tool events so the editor can highlight the node."""
    etype = str(event.get("event_type", ""))
    data = event.get("data")
    if etype.startswith("tool_") and isinstance(data, dict) and "node_id" not in data:
        return {**event, "data": {**data, "node_id": node_id}}
    return event


@register
class ToolFollowUpLoopNode(NodeType):
    """Dispatch tool calls and re-call the agent until no tools remain.

    Receives the initial ``response`` message, ``tool_calls``, and
    the original ``payload`` from an upstream :class:`AccumulateNode`.
    If there are tool calls, dispatches them, appends results to the
    conversation, and re-calls the LLM in a loop.  If there are no
    tool calls, passes the response through unchanged.
    """

    type = "tool_followup_loop"
    label = "Tool Follow-Up"
    accent = Colors.amber
    description = "Execute tools & re-call LLM"
    category = "Agent"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_response_in", "response", Colors.blue, "left",
                 pin_type="message"),
        Pin.data("data_tool_calls", "tool_calls", Colors.amber, "left",
                 pin_type="json"),
        Pin.data("data_payload", "payload", Colors.blue, "left",
                 pin_type="json", optional=False),
        Pin.data("data_event_mode", "event_mode", Colors.purple, "left",
                 pin_type="string"),
        Pin.data("data_follow_up", "follow_up", Colors.pink, "left",
                 pin_type="bool"),
        Pin.data("data_response", "response", Colors.amber, "right",
                 pin_type="message"),
        Pin.data("data_messages", "messages", Colors.blue, "right",
                 pin_type="message_list"),
    ]

    async def execute(self, ctx: NodeContext):
        from acai.tasks.graph import CompletedAcc, ToolLoopResult

        response = ctx.inputs.get("response", {"role": "assistant", "content": ""})
        tool_calls = ctx.inputs.get("tool_calls", [])
        payload = ctx.inputs.get("payload", {})
        event_mode = (ctx.inputs.get("event_mode")
                      or ctx.data.get("event_mode", ""))
        follow_up = _truthy(ctx.inputs.get("follow_up", ctx.data.get("follow_up", True)))
        persist = _truthy(ctx.data.get("persist", False))

        if not tool_calls:
            yield {"type": "output", "data": {
                "response": response,
                "messages": [],
            }}
            return

        text = response.get("content", "") if isinstance(response, dict) else ""
        payload = dict(payload, messages=list(payload.get("messages", [])))
        result = ToolLoopResult()
        async for event in ctx.graph.tool_loop(
            payload,
            result=result,
            max_iterations=_max_iterations(ctx),
            initial_acc=CompletedAcc(text=text or "", tool_calls=list(tool_calls)),
            persist=persist,
            follow_up=follow_up,
            token_event_type=event_mode,
        ):
            yield {"type": "event", "data": _tag_node(event, ctx.node_id)}

        if follow_up:
            final_response = {"role": "assistant", "content": result.text}
        else:
            final_response = response

        yield {"type": "output", "data": {
            "response": final_response,
            "messages": list(result.added) + [final_response],
        }}


@register
class BackgroundAgentNode(NodeType):
    """All-in-one background agent: prepare → dispatch → tool loop.

    Emits phase-scoped events (``{phase}_start``, ``{phase}_token``,
    ``{phase}_tool_start/end``, ``{phase}_end``) so the frontend
    groups everything inside the agent's own collapsible bubble.

    When a ``format`` is connected, the schema is always passed to the
    template as ``extra_context["response_format_schema"]``.  If
    ``force_format`` is enabled, the schema is also set as the API-level
    ``response_format`` constraint (structured output).
    """

    type = "background_agent"
    label = "Background Agent"
    accent = "#667eea"
    description = "Silent agent with tools"
    category = "Agent"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_agent", "agent", Colors.cyan, "left", pin_type="string",
                 dynamic_choices="agents"),
        Pin.data("data_context", "context", Colors.blue, "left",
                 pin_type="message_list"),
        Pin.data("data_phase", "phase", Colors.purple, "left",
                 pin_type="string"),
        Pin.data("data_format", "format", "#c06cdb", "left",
                 pin_type="format"),
        Pin.data("data_force_format", "force_format", "#c06cdb", "left",
                 pin_type="bool"),
        _options_pin(),
        Pin.data("data_response", "response", Colors.amber, "right",
                 pin_type="message"),
        Pin.data("data_text", "text", Colors.green, "right",
                 pin_type="string"),
    ]

    async def execute(self, ctx: NodeContext):  # noqa: C901
        from acai.tasks.graph import Acc, ToolLoopResult

        agent_name = (ctx.inputs.get("agent", "")
                      or ctx.data.get("agent", "default"))
        phase = (ctx.inputs.get("phase", "")
                 or ctx.data.get("phase", "")
                 or ctx.data.get("label", agent_name)).lower().replace(" ", "_")
        context = ctx.inputs.get("context", [])

        agent_work = dict(ctx.work)
        if isinstance(context, list):
            context_str = "\n".join(
                f"{m.get('role', 'user')}: {m.get('content', '')}"
                for m in context if isinstance(m, dict)
            ) if context else ""
        else:
            context_str = str(context)
        agent_work["message"] = context_str

        extra = _extra_context(ctx) or {}
        fmt = ctx.inputs.get("format")
        if fmt and isinstance(fmt, dict):
            extra["response_format_schema"] = fmt

        prepare_kwargs: dict[str, Any] = {}
        if extra:
            prepare_kwargs["extra_context"] = extra

        if _options_input(ctx):
            prepare_kwargs["options"] = _options_input(ctx)
        payload = ctx.graph.prepare(agent_name, agent_work, **prepare_kwargs)

        if isinstance(context, list) and context:
            prepared = payload.get("messages", [])
            system_msgs = [m for m in prepared if m.get("role") == "system"]
            payload["messages"] = system_msgs + _templated_turn(ctx, context, agent_work)

        force_format = ctx.inputs.get("force_format", ctx.data.get("force_format", False))
        if fmt and isinstance(fmt, dict) and force_format:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": fmt.get("title", "structured_output"),
                    "strict": True,
                    "schema": fmt,
                },
            }

        yield {"type": "event", "data": {
            "event_type": f"{phase}_start",
            "data": {"agent": agent_name},
        }}

        acc = Acc(ctx.graph.dispatch(payload))
        async for event in acc:
            if event.get("event_type") in ("token", "reasoning"):
                yield {"type": "event", "data": {
                    **event, "event_type": f"{phase}_token",
                }}
            else:
                yield {"type": "event", "data": event}

        result = ToolLoopResult()
        async for event in ctx.graph.tool_loop(
            payload,
            result=result,
            max_iterations=_max_iterations(ctx, agent_name),
            initial_acc=acc,
            persist=False,
            event_prefix=phase,
            silent_followups=True,
        ):
            yield {"type": "event", "data": event}
        acc = result.acc or acc

        yield {"type": "event", "data": {
            "event_type": f"{phase}_end",
            "data": {"status": "done", "text_length": len(acc.text)},
        }}
        yield {"type": "output", "data": {
            "response": {"role": "assistant", "content": acc.text},
            "text": acc.text,
        }}


@register
class AppendNode(NodeType):
    type = "append"
    label = "Append"
    accent = Colors.purple
    description = "Append item to array"
    category = "Data"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_a", "array", Colors.blue, "left",
                 pin_type="message_list"),
        Pin.data("data_b", "item", Colors.amber, "left", pin_type="any"),
        Pin.data("data_role", "role", Colors.amber, "left", pin_type="string",
                 choices=("assistant", "user", "system")),
        Pin.data("data_result", "result", Colors.blue, "right",
                 pin_type="message_list"),
    ]

    async def execute(self, ctx: NodeContext):
        a = ctx.inputs.get("a", [])
        b = ctx.inputs.get("b", {})
        if not isinstance(a, list):
            a = [a] if a else []
        result = list(a)
        if isinstance(b, dict):
            result.append(b)
        elif isinstance(b, list):
            result.extend(b)
        elif b:
            role = str(ctx.inputs.get("role") or "assistant")
            result.append({"role": role if role in ("assistant", "user", "system") else "assistant",
                           "content": str(b)})
        yield {"type": "output", "data": {"result": result}}


@register
class ExtendNode(NodeType):
    type = "extend"
    label = "Extend"
    accent = Colors.purple
    description = "Merge two message lists"
    category = "Data"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_a", "first", Colors.blue, "left",
                 pin_type="message_list"),
        Pin.data("data_b", "second", Colors.amber, "left",
                 pin_type="message_list"),
        Pin.data("data_result", "result", Colors.blue, "right",
                 pin_type="message_list"),
    ]

    async def execute(self, ctx: NodeContext):
        a = ctx.inputs.get("a", [])
        b = ctx.inputs.get("b", [])
        if not isinstance(a, list):
            a = [a] if a else []
        if not isinstance(b, list):
            b = [b] if b else []
        yield {"type": "output", "data": {"result": list(a) + list(b)}}


@register
class ReasoningMessageNode(NodeType):
    """Wrap a reasoning string into a system message.

    Takes the accumulated reasoning text (e.g. from an AccumulateNode)
    and outputs a single message dict that can be appended to a
    conversation via the Append node before passing to an AgentCall.
    """

    type = "reasoning_message"
    label = "Reasoning Message"
    accent = Colors.purple
    description = "Wrap reasoning into a system message"
    category = "Data"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_reasoning", "reasoning", Colors.purple, "left",
                 pin_type="string", optional=False),
        Pin.data("data_message", "message", Colors.blue, "right",
                 pin_type="message"),
    ]

    async def execute(self, ctx: NodeContext):
        reasoning = ctx.inputs.get("reasoning", "")
        if reasoning:
            message: dict | None = {
                "role": "system",
                "content": (
                    "## Prior Reasoning\n"
                    "The following analysis was produced about this task. "
                    "Use it to inform your response.\n\n"
                    + reasoning
                ),
            }
        else:
            message = None
        yield {"type": "output", "data": {"message": message}}


@register
class ContentNode(NodeType):
    """Extract the content string from a message dict."""

    type = "content"
    label = "Content"
    accent = Colors.green
    description = "Extract content from a message"
    category = "Data"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_message", "message", Colors.blue, "left",
                 pin_type="message", optional=False),
        Pin.data("data_content", "content", Colors.green, "right",
                 pin_type="string"),
    ]

    async def execute(self, ctx: NodeContext):
        msg = ctx.inputs.get("message", {})
        content = msg.get("content", "") if isinstance(msg, dict) else str(msg)
        yield {"type": "output", "data": {"content": content}}


@register
class RoleNode(NodeType):
    """Extract the role string from a message dict."""

    type = "role"
    label = "Role"
    accent = Colors.amber
    description = "Extract role from a message"
    category = "Data"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_message", "message", Colors.blue, "left",
                 pin_type="message", optional=False),
        Pin.data("data_role", "role", Colors.amber, "right",
                 pin_type="string"),
    ]

    async def execute(self, ctx: NodeContext):
        msg = ctx.inputs.get("message", {})
        role = msg.get("role", "") if isinstance(msg, dict) else ""
        yield {"type": "output", "data": {"role": role}}


@register
class ConditionNode(NodeType):
    type = "condition"
    label = "Condition"
    accent = Colors.red
    description = "Branch on expression"
    category = "Flow"
    pins = [
        Pin.exec_in(),
        Pin.exec("exec_true", "true", Colors.green, "right"),
        Pin.exec("exec_false", "false", Colors.red, "right"),
        Pin.data("data_value", "value", Colors.green, "left", pin_type="any",
                 optional=False),
    ]

    async def execute(self, ctx: NodeContext):
        value = ctx.inputs.get("value", "")
        if isinstance(value, (list, dict)):
            input_for_eval = json.dumps(value, ensure_ascii=False)
        else:
            input_for_eval = str(value)
        expression = ctx.data.get("expression", "True")
        try:
            result = bool(eval(  # noqa: S307
                expression,
                {"__builtins__": {}},
                {"input": input_for_eval, "value": value, "len": len},
            ))
        except Exception:
            result = True
        yield {"type": "output", "data": {"_condition": result, "value": value}}


@register
class OutputNode(NodeType):
    type = "output"
    label = "Output"
    accent = Colors.cyan
    description = "Final response"
    category = "Flow"
    pins = [
        Pin.exec_in(),
        # Optional: when an agent node already saved the reply (persist) the
        # output only marks the end of the graph.
        Pin.data("data_response", "stream", Colors.green, "left",
                 pin_type="any"),
    ]

    async def execute(self, ctx: NodeContext):
        stream = ctx.inputs.get("stream", [])

        if hasattr(stream, "__aiter__"):
            async for event in stream:
                yield {"type": "event", "data": event}
    
        elif isinstance(stream, (list, tuple)):
            for event in stream:
                yield {"type": "event", "data": event}

        yield {"type": "output", "data": {}}


@register
class PrintNode(NodeType):
    """Debug node — JSON-dump the input value and send it to the user."""

    type = "print"
    label = "Print"
    accent = Colors.cyan
    description = "Display value"
    category = "Debug"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_value", "value", Colors.green, "left", pin_type="any"),
    ]

    async def execute(self, ctx: NodeContext):
        value = ctx.inputs.get("value", None)
        try:
            text = json.dumps(value, indent=2, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            text = str(value)
        yield {"type": "event", "data": {
            "event_type": "print",
            "data": {"node_id": ctx.node_id,
                     "label": ctx.data.get("label", "Print"),
                     "text": text},
        }}
        yield {"type": "output", "data": {}}


@register
class AgentLoopNode(NodeType):
    """Agent with the full tool loop — the core of a conversation turn.

    ``prepare`` (agent template + history + project context) → dispatch →
    tool calls → re-dispatch until the agent answers, using the same
    implementation as the Python graphs (:meth:`TaskGraph.tool_loop`):
    iteration cap, checkpoints, sub-agents, interaction tools, context
    budget and audit spans.

    Any extra wired input (e.g. ``knowledge_context`` from
    *Retrieve Memory*) is passed to the agent template.  With ``persist``
    (default on) tool rows and the final answer are saved to the
    conversation.  ``history`` (e.g. from *Compress Context*) replaces the
    stored conversation as the history the agent sees.
    """

    type = "agent_loop"
    label = "Agent + Tools"
    accent = "#2b6cb0"
    description = "Agent turn with the full tool loop"
    category = "Agent"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_agent", "agent", Colors.cyan, "left", pin_type="string",
                 dynamic_choices="agents"),
        Pin.data("data_knowledge_context", "knowledge_context", Colors.blue, "left",
                 pin_type="string"),
        Pin.data("data_max_iterations", "max_iterations", Colors.amber, "left",
                 pin_type="string"),
        Pin.data("data_persist", "persist", Colors.pink, "left", pin_type="bool"),
        Pin.data("data_system_message", "system_message", Colors.purple, "left",
                 pin_type="message"),
        Pin.data("data_history", "history", Colors.blue, "left",
                 pin_type="message_list"),
        _options_pin(),
        Pin.data("data_approval", "approval", Colors.pink, "left", pin_type="string",
                 choices=("", "none", "risky", "execute", "write", "all")),
        Pin.data("data_hooks", "hooks", "#d53f8c", "left", pin_type="json"),
        Pin.data("data_response", "response", Colors.amber, "right",
                 pin_type="message"),
        Pin.data("data_text", "text", Colors.green, "right", pin_type="string"),
        Pin.data("data_reasoning", "reasoning", Colors.purple, "right",
                 pin_type="string"),
        Pin.data("data_messages", "messages", Colors.blue, "right",
                 pin_type="message_list"),
    ]

    async def execute(self, ctx: NodeContext):
        import traceback as _tb

        from acai.tasks.graph import ToolLoopResult

        agent_name = (ctx.inputs.get("agent", "")
                      or ctx.data.get("agent", "")
                      or ctx.work.get("agent", "default"))
        persist = _truthy(ctx.inputs.get("persist", ctx.data.get("persist", True)))

        extra = {k: v for k, v in (_extra_context(ctx) or {}).items()
                 if k not in ("persist", "max_iterations", "system_message", "history")}
        if not extra.get("knowledge_context"):
            extra.pop("knowledge_context", None)
        prep_kwargs: dict[str, Any] = {"extra_context": extra} if extra else {}
        if _options_input(ctx):
            prep_kwargs["options"] = _options_input(ctx)
        history = ctx.inputs.get("history")
        if isinstance(history, list):
            prep_kwargs["messages"] = history
        try:
            payload = ctx.graph.prepare(agent_name, ctx.work, **prep_kwargs)
        except Exception as exc:
            log.exception("agent_loop prepare error")
            yield {"type": "event", "data": ctx.graph._error_event(
                f"Failed to prepare agent '{agent_name}': {exc}",
                _tb.format_exc(),
            )}
            yield {"type": "output", "data": {"_abort": True}}
            return

        # Extra system message(s) (e.g. *Reasoning Message*) go right after
        # the agent's own system prompt.
        sys_in = ctx.inputs.get("system_message")
        sys_msgs = [m for m in (sys_in if isinstance(sys_in, list) else [sys_in])
                    if isinstance(m, dict) and m.get("content")]
        if sys_msgs:
            msgs = payload.setdefault("messages", [])
            pos = 1 if msgs and msgs[0].get("role") == "system" else 0
            msgs[pos:pos] = sys_msgs

        cap = ctx.inputs.get("max_iterations")
        if cap not in (None, ""):
            ctx = NodeContext(graph=ctx.graph, node_id=ctx.node_id,
                              data={**ctx.data, "max_iterations": cap},
                              inputs=ctx.inputs, work=ctx.work)

        result = ToolLoopResult()
        async for event in ctx.graph.tool_loop(
            payload, result=result,
            max_iterations=_max_iterations(ctx, agent_name),
            persist=persist,
            hooks=_loop_hooks(ctx),
        ):
            yield {"type": "event", "data": _tag_node(event, ctx.node_id)}

        if result.error:
            yield {"type": "output", "data": {"_abort": True}}
            return

        acc = result.acc
        text = acc.text if acc is not None else ""
        reasoning = getattr(acc, "reasoning", "") if acc is not None else ""
        out = {
            "response": {"role": "assistant", "content": text},
            "text": text,
            "reasoning": reasoning,
            "messages": list(result.added) + [{"role": "assistant", "content": text}],
        }
        if persist:
            # Save now (like the Python graphs) so later nodes — e.g. a
            # scribe — see the answer in the conversation history.
            if acc is not None:
                ctx.graph._save_response(acc)
            out["_final_text"] = text
            out["_final_reasoning"] = reasoning
            out["_final_saved"] = acc is not None
        yield {"type": "output", "data": out}


@register
class CompressContextNode(NodeType):
    """Summarise old conversation turns when nearing the context window.

    * ``conversation`` wired: compresses that message list and returns it on
      ``context``.  Nothing is saved unless ``persist`` is on; turn it on when
      the input is this run's stored conversation or its start (*Start*
      ``history``/``conversation``) so the summary is kept and not recomputed
      on every turn.  Stored messages after the input are kept.
    * Not wired: compresses the stored conversation of this run and saves the
      result (the default harness behaviour), and returns it on ``context``.

    The oldest turns become one summary message; the system prompt and the
    last ``keep_recent`` messages stay as they are.  Tool rows are folded into
    text.  Config: ``threshold`` (share of the context window, default 0.6),
    ``keep_recent`` (6), ``force`` (compress whenever there is enough history).
    No-op under budget: ``context`` is then the (folded) input.
    """

    type = "compress_context"
    label = "Compress Context"
    accent = Colors.purple
    description = "Summarise a conversation near the context limit"
    category = "Memory"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_conversation", "conversation", Colors.blue, "left",
                 pin_type="message_list"),
        Pin.data("data_context", "context", Colors.blue, "right",
                 pin_type="message_list"),
        Pin.data("data_compressed", "compressed", Colors.pink, "right",
                 pin_type="bool"),
        Pin.data("data_summary", "summary", Colors.green, "right",
                 pin_type="string"),
    ]

    async def execute(self, ctx: NodeContext):
        from acai.memory.service import summary_of
        from acai.orchestrator.agent_store import fold_tool_history

        force = ctx.data.get("force") in (True, "true", "1", 1)
        threshold = 0.0 if force else _num(ctx.data.get("threshold"), 0.60)
        keep_recent = max(0, _num(ctx.data.get("keep_recent"), 6, int))
        graph = ctx.graph
        given = ctx.inputs.get("conversation")

        if given is not None:  # wired
            msgs = [m for m in (given if isinstance(given, list) else [given]) if isinstance(m, dict)]
            try:
                context, did = await graph.compress_message_list(
                    msgs, threshold=threshold, keep_recent=keep_recent)
            except Exception as exc:
                log.exception("compress_context failed")
                yield {"type": "warning", "data": {
                    "node_id": ctx.node_id, "message": f"Compress Context: {exc}; passing input through"}}
                context, did = fold_tool_history(msgs), False
            conv = getattr(graph, "conversation", "") or ctx.work.get("conversation", "")
            persisted = False
            if did and _truthy(ctx.data.get("persist", False)) and conv and getattr(graph, "chat", None):
                # The input must be the start of the stored conversation (e.g.
                # Start.history); stored messages after it (this turn's
                # message) are kept after the summary.
                try:
                    stored = graph.chat.read(conv)
                    if [(m.get("role"), m.get("content")) for m in stored[:len(msgs)]] == \
                            [(m.get("role"), m.get("content")) for m in msgs]:
                        graph.chat.write(conv, list(context) + list(stored[len(msgs):]))
                        persisted = True
                    else:
                        yield {"type": "warning", "data": {"node_id": ctx.node_id, "message":
                               "Compress Context: input is not the stored conversation; not saved"}}
                except Exception:
                    log.exception("compress_context: cannot save conversation %s", conv)
            if did:
                ev = {"event_type": "context_compressed", "data": {
                    "node_id": ctx.node_id, "conversation": conv if persisted else "",
                    "persisted": persisted,
                    "original_messages": len(msgs), "compressed_messages": len(context)}}
                if persisted:
                    graph.audit.record("context.compressed", phase="prepare",
                                       original=len(msgs), compressed=len(context))
                yield {"type": "event", "data": ev}
            yield {"type": "output", "data": {"context": context, "compressed": did,
                                              "summary": summary_of(context) if did else ""}}
            return

        ev = await graph._try_compress_conversation(
            ctx.work, threshold=threshold, keep_recent=keep_recent)
        if ev:
            yield {"type": "event", "data": ev}
        conv = getattr(graph, "conversation", "") or ctx.work.get("conversation", "")
        stored = graph.chat.read(conv) if conv and getattr(graph, "chat", None) else []
        yield {"type": "output", "data": {"context": fold_tool_history(stored),
                                          "compressed": bool(ev),
                                          "summary": summary_of(stored) if ev else ""}}


@register
class RetrieveMemoryNode(NodeType):
    """Hybrid (FTS + vector) search over the knowledge store.

    Queries with the wired ``query`` or, by default, the latest user
    message of the conversation.  Outputs a ``knowledge_context`` string
    ready to wire into an agent's template.
    """

    type = "retrieve_memory"
    label = "Retrieve Memory"
    accent = Colors.cyan
    description = "Search knowledge for the current turn"
    category = "Memory"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_query", "query", Colors.green, "left", pin_type="string"),
        Pin.data("data_limit", "limit", Colors.amber, "left", pin_type="string"),
        Pin.data("data_knowledge_context", "knowledge_context", Colors.blue,
                 "right", pin_type="string"),
    ]

    async def execute(self, ctx: NodeContext):
        from acai.tasks.converse import _auto_knowledge_context

        try:
            limit = int(ctx.inputs.get("limit") or ctx.data.get("limit") or 5)
        except (TypeError, ValueError):
            limit = 5
        query = ctx.inputs.get("query") or ctx.data.get("query") or ""
        if query:
            messages = [{"role": "user", "content": str(query)}]
        else:
            graph = ctx.graph
            conv = getattr(graph, "conversation", "")
            messages = graph.chat.read(conv) if conv and graph.chat else []
        context = ""
        if messages:
            graph = ctx.graph
            workspace = getattr(graph.config, "workspace", "")
            project = ctx.work.get("project", "")
            projects = getattr(graph, "projects", None)
            proj = projects.get(project) if project and projects else None
            context = _auto_knowledge_context(
                workspace, messages, limit=limit, project=project,
                project_path=getattr(proj, "path", "") or "",
            ) if workspace else ""
        yield {"type": "output", "data": {"knowledge_context": context}}


@register
class WriteMemoryNode(NodeType):
    """Store a note in memory unless a near-duplicate already exists.

    Writes ``memory/notes/<project|_global>/<name>.md`` and indexes it
    (see :func:`acai.memory.service.remember`).  ``status`` is ``stored``
    or ``duplicate`` (then ``duplicate_of`` names the existing entry), so a
    blueprint can branch on it.
    """

    type = "write_memory"
    label = "Write Memory"
    accent = Colors.cyan
    description = "Save a deduplicated note to memory"
    category = "Memory"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_text", "text", Colors.green, "left", pin_type="string",
                 optional=False),
        Pin.data("data_name", "name", Colors.amber, "left", pin_type="string"),
        Pin.data("data_title", "title", Colors.amber, "left", pin_type="string"),
        Pin.data("data_status", "status", Colors.pink, "right", pin_type="string"),
        Pin.data("data_doc_id", "doc_id", Colors.cyan, "right", pin_type="string"),
        Pin.data("data_duplicate_of", "duplicate_of", Colors.cyan, "right",
                 pin_type="string"),
    ]

    async def execute(self, ctx: NodeContext):
        import asyncio

        from acai.memory import service as memory

        text = ctx.inputs.get("text", ctx.data.get("text", ""))
        if isinstance(text, dict):  # a message
            text = text.get("content", "")
        text = str(text or "").strip()
        if not text:
            yield {"type": "warning", "data": {"node_id": ctx.node_id,
                                                "message": "Write Memory: empty text, nothing stored"}}
            yield {"type": "output", "data": {"status": "empty", "doc_id": "", "duplicate_of": ""}}
            return
        workspace = getattr(ctx.graph.config, "workspace", "")
        res = await asyncio.to_thread(
            memory.remember, workspace, text,
            str(ctx.inputs.get("name") or ctx.data.get("name") or ""),
            project=ctx.work.get("project", "") or "",
            title=str(ctx.inputs.get("title") or ctx.data.get("title") or ""),
        )
        yield {"type": "event", "data": {"event_type": "memory_write", "data": {
            "node_id": ctx.node_id, **{k: res.get(k) for k in ("status", "doc_id", "duplicate_of", "score")},
        }}}
        yield {"type": "output", "data": {
            "status": res.get("status", ""), "doc_id": res.get("doc_id", ""),
            "duplicate_of": res.get("duplicate_of", ""),
        }}


@register
class RememberSummaryNode(NodeType):
    """Index a conversation's compaction summary in memory.

    Wire *Compress Context* ``summary`` into it: when the conversation was
    just compressed, the summary becomes a ``summary`` document of memory
    (one per conversation, replaced as it grows; file under
    ``memory/summaries/``), so later conversations can find what was
    discussed.  An empty ``summary`` (no compression this turn) does nothing.
    Config: ``enabled`` (default on).
    """

    type = "remember_summary"
    label = "Remember Summary"
    accent = Colors.cyan
    description = "Save a conversation summary to memory"
    category = "Memory"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_summary", "summary", Colors.green, "left", pin_type="string"),
        Pin.data("data_doc_id", "doc_id", Colors.cyan, "right", pin_type="string"),
    ]

    async def execute(self, ctx: NodeContext):
        import asyncio

        from acai.memory import service as memory

        summary = str(ctx.inputs.get("summary") or ctx.data.get("summary") or "").strip()
        graph = ctx.graph
        conv = getattr(graph, "conversation", "") or ctx.work.get("conversation", "")
        if not summary or not conv or not _truthy(ctx.data.get("enabled", True)) or not memory.enabled():
            yield {"type": "output", "data": {"doc_id": ""}}
            return
        title = ""
        chat = getattr(graph, "chat", None)
        if chat is not None:
            try:
                title = (chat.get_meta(conv) or {}).get("title", "") or ""
            except Exception:  # noqa: BLE001 — a title is optional
                title = ""
        workspace = getattr(graph.config, "workspace", "")
        try:
            res = await asyncio.to_thread(memory.remember_summary, workspace, conv, summary,
                                          project=ctx.work.get("project", "") or "", title=title)
        except Exception as exc:
            log.exception("remember_summary failed")
            yield {"type": "warning", "data": {"node_id": ctx.node_id,
                                                "message": f"Remember Summary: {exc}"}}
            yield {"type": "output", "data": {"doc_id": ""}}
            return
        doc_id = (res or {}).get("doc_id", "")
        if doc_id:
            yield {"type": "event", "data": {"event_type": "memory_write", "data": {
                "node_id": ctx.node_id, "status": "summary", "doc_id": doc_id}}}
        yield {"type": "output", "data": {"doc_id": doc_id}}


def _num(value, default, cast=float):
    try:
        return cast(value)
    except (TypeError, ValueError):
        return default


@register
class LoadTracesNode(NodeType):
    """Load recent audit runs as normalised traces (see :mod:`acai.improve.traces`).

    Config: ``days`` (0 = all), ``limit`` (default 200), ``agent`` / ``model``
    filters (also settable through the pins), ``audit_dir`` (defaults to the
    orchestrator's audit directory).
    """

    type = "load_traces"
    label = "Load Traces"
    accent = Colors.purple
    description = "Load recent runs from the audit trail"
    category = "Improve"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_agent", "agent", Colors.amber, "left", pin_type="string"),
        Pin.data("data_model", "model", Colors.amber, "left", pin_type="string"),
        Pin.data("data_traces", "traces", Colors.green, "right", pin_type="json"),
        Pin.data("data_count", "count", Colors.pink, "right", pin_type="any"),
    ]

    async def execute(self, ctx: NodeContext):
        import asyncio
        import time

        from acai.improve import iter_traces

        audit_cfg = getattr(getattr(ctx.graph, "config", None), "audit", None)
        audit_dir = str(ctx.data.get("audit_dir") or getattr(audit_cfg, "dir", "") or "")
        days = _num(ctx.data.get("days"), 0.0)
        limit = _num(ctx.data.get("limit"), 200, int)
        agent = str(ctx.inputs.get("agent") or ctx.data.get("agent") or "")
        model = str(ctx.inputs.get("model") or ctx.data.get("model") or "")
        since = time.time() - days * 86400 if days > 0 else None

        def load():
            return [t.as_dict() for t in iter_traces(audit_dir, since=since, limit=limit,
                                                     agent=agent, model=model)]

        traces = await asyncio.to_thread(load)
        if not traces:
            yield {"type": "warning", "data": {
                "node_id": ctx.node_id, "message": f"Load Traces: no runs in {audit_dir or '(unset)'}"}}
        yield {"type": "output", "data": {"traces": traces, "count": len(traces)}}


@register
class ScoreTracesNode(NodeType):
    """Score traces with deterministic rules and summarise per (agent, model).

    ``failures`` lists the non-good runs (trace + score), worst first, for a
    reflector agent.  ``report`` is markdown; with ``reply`` (default on) it
    becomes the run's reply.
    """

    type = "score_traces"
    label = "Score Traces"
    accent = Colors.purple
    description = "Score runs and summarise per agent/model"
    category = "Improve"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_traces", "traces", Colors.green, "left", pin_type="json",
                 optional=False),
        Pin.data("data_summary", "summary", Colors.green, "right", pin_type="json"),
        Pin.data("data_failures", "failures", Colors.green, "right", pin_type="json"),
        Pin.data("data_report", "report", Colors.green, "right", pin_type="string"),
    ]

    async def execute(self, ctx: NodeContext):
        from dataclasses import fields

        from acai.improve import Trace, format_report, score_trace, summarize

        names = {f.name for f in fields(Trace)}
        traces = []
        for d in ctx.inputs.get("traces") or []:
            if isinstance(d, Trace):
                traces.append(d)
            elif isinstance(d, dict) and d.get("request_id"):
                traces.append(Trace(**{k: v for k, v in d.items() if k in names}))
        scored = [(t, score_trace(t)) for t in traces]
        groups = summarize(scored)
        report = format_report(groups, scored)
        failures = [{"trace": t.as_dict(), "score": s.as_dict()}
                    for t, s in sorted(scored, key=lambda ts: ts[1].value)
                    if s.label in ("bad", "mixed")]
        yield {"type": "event", "data": {"event_type": "improve_scores", "data": {
            "node_id": ctx.node_id, "runs": len(scored),
            "groups": [g.as_dict() for g in groups]}}}
        out = {"summary": [g.as_dict() for g in groups], "failures": failures, "report": report}
        if ctx.data.get("reply", True):
            yield {"type": "event", "data": {"event_type": "token", "data": {"token": report}}}
            out["_final_text"] = report
            out["_final_reasoning"] = ""
        yield {"type": "output", "data": out}


@register
class FormatFailuresNode(NodeType):
    """Turn scored failures into a digest message for a reflector agent.

    Config: ``max_runs`` (default 10), ``max_chars`` per field (400).
    """

    type = "format_failures"
    label = "Format Failures"
    accent = Colors.purple
    description = "Digest low-scoring runs for reflection"
    category = "Improve"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_failures", "failures", Colors.green, "left", pin_type="json",
                 optional=False),
        Pin.data("data_summary", "summary", Colors.green, "left", pin_type="json"),
        Pin.data("data_context", "context", Colors.blue, "right", pin_type="message_list"),
        Pin.data("data_digest", "digest", Colors.green, "right", pin_type="string"),
    ]

    async def execute(self, ctx: NodeContext):
        from acai.improve.reflect import failure_digest

        failures = [f for f in ctx.inputs.get("failures") or [] if isinstance(f, dict)]
        digest = failure_digest(
            failures, ctx.inputs.get("summary") or [],
            max_runs=_num(ctx.data.get("max_runs"), 10, int),
            max_chars=_num(ctx.data.get("max_chars"), 400, int),
        )
        yield {"type": "output", "data": {
            "digest": digest, "context": [{"role": "user", "content": digest}]}}


@register
class SaveReflectionNode(NodeType):
    """Validate a reflector reply; save lessons to memory and queue proposals.

    Lessons go through :func:`acai.memory.service.remember` (deduplicated,
    retrieved like any memory).  Proposals are stored as ``pending`` under
    ``workspace/improve/proposals/`` and never applied here.  Items that
    cite no run from ``failures`` are dropped.  The run's reply becomes
    ``report`` plus a reflection summary.
    """

    type = "save_reflection"
    label = "Save Reflection"
    accent = Colors.purple
    description = "Store lessons in memory, queue override proposals"
    category = "Improve"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_reply", "reply", Colors.blue, "left", pin_type="message",
                 optional=False),
        Pin.data("data_failures", "failures", Colors.green, "left", pin_type="json"),
        Pin.data("data_report", "report", Colors.green, "left", pin_type="string"),
        Pin.data("data_lessons", "lessons", Colors.green, "right", pin_type="json"),
        Pin.data("data_proposals", "proposals", Colors.green, "right", pin_type="json"),
    ]

    async def execute(self, ctx: NodeContext):
        import asyncio

        from acai.improve.proposals import ProposalStore
        from acai.improve.reflect import lesson_note, parse_reflection
        from acai.memory import service as memory

        reply = ctx.inputs.get("reply", "")
        text = reply.get("content", "") if isinstance(reply, dict) else str(reply or "")
        known = {str((f.get("trace") or {}).get("request_id"))
                 for f in ctx.inputs.get("failures") or [] if isinstance(f, dict)}
        lessons, proposals, warnings = parse_reflection(text, known)
        for w in warnings:
            yield {"type": "warning", "data": {"node_id": ctx.node_id, "message": f"Save Reflection: {w}"}}

        workspace = getattr(ctx.graph.config, "workspace", "")
        saved_lessons = []
        for lesson in lessons:
            name, title, body = lesson_note(lesson)
            res = await asyncio.to_thread(memory.remember, workspace, body, name, title=title)
            saved_lessons.append({**lesson, "status": res.get("status", ""),
                                  "doc_id": res.get("doc_id", ""),
                                  "duplicate_of": res.get("duplicate_of", "")})
        store = ProposalStore(workspace)
        source = getattr(getattr(ctx.graph, "audit", None), "request_id", "") or ""
        saved_props = []
        for prop in proposals:
            p, created = await asyncio.to_thread(store.add, prop, source=source)
            saved_props.append({"id": p["id"], "created": created, **prop})

        yield {"type": "event", "data": {"event_type": "improve_reflection", "data": {
            "node_id": ctx.node_id,
            "lessons": [{k: x[k] for k in ("name", "status", "doc_id")} for x in saved_lessons],
            "proposals": [{"id": p["id"], "created": p["created"]} for p in saved_props],
            "warnings": warnings}}}

        lines = ["", "", "**Reflection**", ""]
        if not saved_lessons and not saved_props:
            lines.append("No clear pattern; nothing stored.")
        for x in saved_lessons:
            state = {"stored": "saved", "duplicate": f"already known ({x['duplicate_of']})"}.get(
                x["status"], x["status"])
            lines.append(f"- lesson **{x['title'] or x['name']}**: {state}")
        for p in saved_props:
            lines.append(f"- proposal `{p['id']}` for {p['agent']} ({p['kind']}): "
                         + ("queued for the eval gate" if p["created"] else "already pending"))
        summary = "\n".join(lines)
        report = str(ctx.inputs.get("report") or "")
        yield {"type": "event", "data": {"event_type": "token", "data": {"token": summary}}}
        yield {"type": "output", "data": {
            "lessons": saved_lessons, "proposals": saved_props,
            "_final_text": report + summary, "_final_reasoning": "",
        }}


@register
class EvalGateNode(NodeType):
    """Test pending proposals on the offline eval suite before they can be applied.

    For each pending proposal (up to ``max_proposals``) the eval cases for its
    agent run twice through the ``converse`` workflow on this run's worker:
    once with the current agent, once with the candidate (a private agent
    store; live conversations never see it).  Eval runs have no audit trail,
    and tools are off unless ``use_tools`` is set.

    Decisions (see :func:`acai.improve.evals.gate`): **accepted** (no case
    regressed, mean score held), **rejected**, or **inconclusive** (nothing
    passed either way; the proposal stays pending).  Nothing is applied
    unless ``auto_apply`` is ``model_overrides``, and then only for accepted
    ``model_overrides`` proposals; prompt changes always wait for a person
    (``POST /improve/proposals/{id}/apply``).

    Config: ``max_proposals`` (3), ``tolerance`` (0.0), ``auto_apply``
    (``off``), ``use_tools`` (off), ``evals_dir`` (extra case directory).
    """

    type = "eval_gate"
    label = "Eval Gate"
    accent = Colors.purple
    description = "Test pending proposals on the eval suite"
    category = "Improve"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_results", "results", Colors.green, "right", pin_type="json"),
    ]

    async def execute(self, ctx: NodeContext):  # noqa: C901
        import asyncio
        import os
        import tempfile

        from acai.improve import evals
        from acai.improve.candidate import CandidateError, apply_proposal, candidate_store
        from acai.improve.proposals import ProposalStore

        graph = ctx.graph
        workspace = getattr(graph.config, "workspace", "")
        store = ProposalStore(workspace)
        pending = store.list("pending")[:max(0, _num(ctx.data.get("max_proposals"), 3, int))]
        if not pending:
            text = "\n\n**Eval gate**: no pending proposals."
            yield {"type": "event", "data": {"event_type": "token", "data": {"token": text}}}
            yield {"type": "output", "data": {"results": [], "_final_append": text}}
            return

        cases = evals.load_cases(evals.BUILTIN_EVALS, os.path.join(workspace, "improve", "evals"),
                                 str(ctx.data.get("evals_dir") or ""))
        runner = evals.graph_runner(
            graph.worker, config=graph.config, projects=getattr(graph, "projects", None),
            tool_registry=graph.tool_registry if _truthy(ctx.data.get("use_tools", False)) else None)
        tolerance = _num(ctx.data.get("tolerance"), 0.0)
        auto_apply = str(ctx.data.get("auto_apply") or "off")
        base = graph.agent_store
        baselines: dict[str, list] = {}
        results, lines = [], ["", "", "**Eval gate**", ""]

        for p in pending:
            agent = p.get("agent", "")
            agent_cases = evals.cases_for(cases, agent)
            yield {"type": "event", "data": {"event_type": "improve_gate_start", "data": {
                "node_id": ctx.node_id, "proposal": p["id"], "cases": len(agent_cases)}}}
            try:
                if agent not in baselines:
                    baselines[agent] = await evals.run_suite(runner, agent_cases, base, agent=agent)
                with tempfile.TemporaryDirectory(prefix="acai-candidate-") as tmp:
                    cstore = await asyncio.to_thread(candidate_store, base, p, tmp)
                    cand = await evals.run_suite(runner, agent_cases, cstore, agent=agent)
            except CandidateError as exc:
                store.set_status(p["id"], "rejected", note=str(exc))
                results.append({"id": p["id"], "decision": "rejected", "reason": str(exc)})
                lines.append(f"- `{p['id']}`: rejected ({exc})")
                continue
            decision, reason = evals.gate(baselines[agent], cand, tolerance=tolerance)
            record = {"decision": decision, "reason": reason,
                      "baseline": evals.mean(baselines[agent]), "candidate": evals.mean(cand),
                      "cases": {"baseline": [r.as_dict() for r in baselines[agent]],
                                "candidate": [r.as_dict() for r in cand]}}
            store.update(p["id"], eval=record)
            status = {"accepted": "accepted", "rejected": "rejected"}.get(decision, "pending")
            if status != "pending":
                store.set_status(p["id"], status, note=reason)
            if (decision == "accepted" and auto_apply == "model_overrides"
                    and p.get("kind") == "model_overrides"):
                await asyncio.to_thread(apply_proposal, base, p)
                store.set_status(p["id"], "applied", note=reason)
                status = "applied"
            results.append({"id": p["id"], "decision": decision, "status": status, "reason": reason})
            yield {"type": "event", "data": {"event_type": "improve_gate", "data": {
                "node_id": ctx.node_id, "proposal": p["id"], "decision": decision,
                "status": status, "reason": reason}}}
            lines.append(f"- `{p['id']}` ({p.get('kind')} for {agent}): **{decision}**, {reason}"
                         + (" (applied)" if status == "applied" else ""))

        text = "\n".join(lines)
        yield {"type": "event", "data": {"event_type": "token", "data": {"token": text}}}
        yield {"type": "output", "data": {"results": results, "_final_append": text}}


@register
class LoadKnowledgeNode(NodeType):
    """Load knowledge documents by path and build a knowledge_context string.

    Accepts a list of document paths (``subject/subsubject/title``)
    and reads each from the knowledge store.  Outputs a formatted
    markdown string suitable for injection into an agent template.
    """

    type = "load_knowledge"
    label = "Load Knowledge"
    accent = Colors.cyan
    description = "Load knowledge files by path"
    category = "Data"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_paths", "paths", Colors.green, "left", pin_type="json",
                 optional=False),
        Pin.data("data_knowledge_context", "knowledge_context", Colors.blue,
                 "right", pin_type="string"),
    ]

    async def execute(self, ctx: NodeContext):
        import os
        from acai.knowledge import KnowledgeStore

        raw_paths = ctx.inputs.get("paths", [])
        paths = raw_paths
        parse_error = ""

        if isinstance(paths, str):
            try:
                paths = json.loads(paths)
            except (json.JSONDecodeError, TypeError):
                if paths.strip():
                    paths = [p.strip() for p in paths.split(",") if p.strip()]
                else:
                    parse_error = "LoadKnowledge received empty string for paths input."
                    paths = []

        if not isinstance(paths, list):
            parse_error = (
                f"LoadKnowledge received non-list paths input "
                f"(type={type(raw_paths).__name__}): {str(raw_paths)[:200]}"
            )
            paths = []

        if parse_error:
            log.warning(parse_error)
            yield {"type": "warning", "data": {"message": parse_error}}

        knowledge_dir = os.path.join(ctx.graph.config.workspace, "knowledge")
        store = KnowledgeStore(knowledge_dir)

        parts: list[str] = []
        missing: list[str] = []
        for doc_path in paths[:10]:
            try:
                doc = store.get_by_path(str(doc_path))
            except Exception as exc:
                log.warning("LoadKnowledge: error reading '%s': %s",
                            doc_path, exc)
                missing.append(str(doc_path))
                continue
            if doc and doc.content:
                parts.append(f"### {doc.subject}/{doc.subsubject}/{doc.title}\n\n{doc.content}")
            else:
                missing.append(str(doc_path))

        if missing:
            msg = f"LoadKnowledge: {len(missing)} path(s) not found or empty: {missing}"
            log.warning(msg)
            yield {"type": "warning", "data": {"message": msg}}

        knowledge_context = "\n\n---\n\n".join(parts) if parts else ""
        log.info("load_knowledge: loaded %d/%d docs, %d chars",
                 len(parts), len(paths), len(knowledge_context))

        yield {"type": "output", "data": {
            "knowledge_context": knowledge_context,
        }}


@register
class SetVariableNode(NodeType):
    """Store a value under a named key for retrieval by Get Variable nodes.

    Variables are scoped to the current workflow execution and persist
    across all subsequent nodes.  Writing to the same name overwrites
    the previous value.
    """

    type = "set_variable"
    label = "Set Variable"
    accent = Colors.amber
    description = "Store a named variable"
    category = "Data"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_name", "name", Colors.amber, "left",
                 pin_type="string", optional=False),
        Pin.data("data_value", "value", Colors.green, "left",
                 pin_type="any", optional=False),
    ]

    async def execute(self, ctx: NodeContext):
        name = ctx.inputs.get("name", "") or ctx.data.get("name", "")
        value = ctx.inputs.get("value")

        if not name:
            log.warning("SetVariable: empty name, skipping")
            yield {"type": "output", "data": {}}
            return

        store = ctx.work.setdefault("_variables", {})
        store[name] = value

        yield {"type": "event", "data": {
            "event_type": "variable_set",
            "data": {"node_id": ctx.node_id, "name": name,
                     "preview": str(value)[:200]},
        }}
        yield {"type": "output", "data": {}}


@register
class GetVariableNode(NodeType):
    """Retrieve a previously stored variable by name.

    If the variable has not been set, outputs ``None`` (or a fallback
    default if one is wired into the ``default`` pin).
    """

    type = "get_variable"
    label = "Get Variable"
    accent = Colors.amber
    description = "Read a named variable"
    category = "Data"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_name", "name", Colors.amber, "left",
                 pin_type="string", optional=False),
        Pin.data("data_default", "default", Colors.green, "left",
                 pin_type="any"),
        Pin.data("data_value", "value", Colors.green, "right",
                 pin_type="any"),
    ]

    async def execute(self, ctx: NodeContext):
        name = ctx.inputs.get("name", "") or ctx.data.get("name", "")
        default = ctx.inputs.get("default")

        store = ctx.work.get("_variables", {})
        value = store.get(name, default)

        yield {"type": "output", "data": {"value": value}}


@register
class FetchConversationNode(NodeType):
    """Load a conversation by ID — or from the test chat when debugging.

    * **debug = false** (default): reads the conversation specified by
      ``conversation_id`` from ``ChatStore``.
    * **debug = true**: uses the message history accumulated in the
      workflow builder's *Test Chat* panel (passed via
      ``work["test_conversation"]`` at run time).

    Wire the ``conversation`` output into any node that expects a
    ``message_list`` (e.g. ``AgentCall.context``, ``Append.array``).
    """

    type = "fetch_conversation"
    label = "Fetch Conversation"
    accent = Colors.cyan
    description = "Load conversation history"
    category = "Data"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_conversation_id", "conversation_id", Colors.cyan,
                 "left", pin_type="string", dynamic_choices="conversations"),
        Pin.data("data_debug", "debug", Colors.amber, "left",
                 pin_type="bool"),
        Pin.data("data_conversation", "conversation", Colors.blue, "right",
                 pin_type="message_list"),
    ]

    async def execute(self, ctx: NodeContext):
        debug = ctx.inputs.get("debug", ctx.data.get("debug", False))
        if isinstance(debug, str):
            debug = debug.lower() in ("true", "1", "yes")

        if debug:
            conversation = ctx.work.get("test_conversation", [])
            if isinstance(conversation, str):
                conversation = conversation.strip()
                if conversation.startswith("["):
                    try:
                        conversation = json.loads(conversation)
                    except json.JSONDecodeError:
                        conversation = []
                else:
                    conversation = []
        else:
            conv_id = (
                ctx.inputs.get("conversation_id", "")
                or ctx.data.get("conversation_id", "")
            )
            conversation = []
            if conv_id and hasattr(ctx.graph, "chat"):
                conversation = list(ctx.graph.chat.read(conv_id))

        yield {"type": "output", "data": {"conversation": conversation}}


@register
class SkillCallNode(NodeType):
    """Call a registered tool/skill by name.

    The user selects a tool from a dropdown.  The frontend dynamically
    generates input pins for each of the tool's parameters and an output
    pin for the result.  At execution time, all wired parameter inputs
    are collected and the tool is dispatched through the worker.
    """

    type = "skill_call"
    label = "Skill Call"
    accent = "#e06090"
    description = "Call a tool or skill"
    category = "Agent"
    _JSON_TO_PIN = {
        "string": "string", "integer": "int", "number": "float",
        "boolean": "bool", "object": "json", "array": "json",
    }

    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_tool", "tool", "#e06090", "left",
                 pin_type="string", dynamic_choices="tools"),
        Pin.data("data_result", "result", Colors.green, "right",
                 pin_type="string"),
    ]

    @classmethod
    def dynamic_pins(cls, data: dict, spec: dict | None = None, **ctx: Any) -> list[Pin]:
        tool_defs: list[dict] = ctx.get("tool_defs", [])
        tool_name = data.get("tool", "")
        if not tool_name or not tool_defs:
            return []
        for td in tool_defs:
            if td.get("function", {}).get("name") != tool_name:
                continue
            props = td["function"].get("parameters", {}).get("properties", {})
            required = set(td["function"].get("parameters", {}).get("required", []))
            pins: list[Pin] = []
            for name, schema in props.items():
                jtype = schema.get("type", "string")
                pins.append(Pin.data(
                    f"data_{name}", name, Colors.green, "left",
                    pin_type=cls._JSON_TO_PIN.get(jtype, "string"),
                    optional=name not in required,
                ))
            return pins
        return []

    async def execute(self, ctx: NodeContext):
        tool_name = ctx.inputs.get("tool", "") or ctx.data.get("tool", "")
        if not tool_name:
            log.warning("SkillCall: no tool selected")
            yield {"type": "output", "data": {"result": ""}}
            return

        _SKIP = {p.id.removeprefix("data_") for p in self.pins
                 if p.kind == "data"}
        args: dict[str, Any] = {}
        for key, value in ctx.inputs.items():
            if key in _SKIP:
                continue
            args[key] = value

        yield {"type": "event", "data": {
            "event_type": "tool_start",
            "data": {"node_id": ctx.node_id, "tool_name": tool_name, "args": args},
        }}

        try:
            result_text = await ctx.graph.dispatch_tool(tool_name, args)
        except Exception as exc:
            log.exception("SkillCall dispatch error: %s", tool_name)
            result_text = f"[Tool error] {type(exc).__name__}: {exc}"

        yield {"type": "event", "data": {
            "event_type": "tool_end",
            "data": {"node_id": ctx.node_id, "tool_name": tool_name,
                     "result_preview": result_text[:2000]},
        }}

        yield {"type": "output", "data": {"result": result_text}}


@register
class ToolCallNode(SkillCallNode):
    """Alias for SkillCallNode so users can find it as 'Tool Call'."""

    type = "tool_call"
    label = "Tool Call"
    description = "Call a tool"


def _extract_json_text(text: str) -> str:
    """Extract JSON from text, stripping ```json fences if present."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
    if text.endswith("```"):
        text = text.rsplit("```", 1)[0]
    return text.strip()


_FIELD_TYPE_MAP = {
    "str": {"type": "string"},
    "string": {"type": "string"},
    "int": {"type": "integer"},
    "integer": {"type": "integer"},
    "float": {"type": "number"},
    "number": {"type": "number"},
    "bool": {"type": "boolean"},
    "boolean": {"type": "boolean"},
    "str[]": {"type": "array", "items": {"type": "string"}},
    "string[]": {"type": "array", "items": {"type": "string"}},
    "int[]": {"type": "array", "items": {"type": "integer"}},
    "integer[]": {"type": "array", "items": {"type": "integer"}},
    "float[]": {"type": "array", "items": {"type": "number"}},
    "number[]": {"type": "array", "items": {"type": "number"}},
    "bool[]": {"type": "array", "items": {"type": "boolean"}},
    "boolean[]": {"type": "array", "items": {"type": "boolean"}},
}


def _fields_to_schema(fields: list[dict]) -> dict:
    """Build an OpenAI-compatible JSON schema from a list of {name, type} dicts."""
    properties: dict = {}
    required: list[str] = []
    for f in fields:
        name = f.get("name", "").strip()
        ftype = f.get("type", "str").strip().lower()
        if not name:
            continue
        properties[name] = _FIELD_TYPE_MAP.get(ftype, {"type": "string"})
        required.append(name)
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


@register
class ReplyTypeNode(NodeType):
    """Define the expected output format for an agent reply.

    The user adds fields (name + type) in the property panel.  At
    execution time a JSON schema is built from those fields and output
    on the ``format`` pin so it can be wired into an AgentCall or
    ReadReply node.
    """

    type = "reply_type"
    label = "Reply Type"
    accent = "#c06cdb"
    description = "Define structured output format"
    category = "Data"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_format", "format", "#c06cdb", "right",
                 pin_type="format"),
    ]

    async def execute(self, ctx: NodeContext):
        fields_raw = ctx.data.get("fields", "[]")
        try:
            fields = json.loads(fields_raw) if isinstance(fields_raw, str) else fields_raw
        except (json.JSONDecodeError, TypeError):
            log.warning("ReplyType: invalid fields data: %.200s", fields_raw)
            fields = []
        schema = _fields_to_schema(fields)
        yield {"type": "output", "data": {"format": schema}}


@register
class ReadReplyNode(NodeType):
    """Parse an agent response according to a Reply Type format.

    Extracts JSON from the response content (handles ````` fences),
    parses it, and exposes each field from the format as a separate
    output pin (dynamically added by the frontend).  Also outputs the
    full parsed dict and raw JSON string.
    """

    type = "read_reply"
    label = "Read Reply"
    accent = "#c06cdb"
    description = "Parse structured agent reply"
    category = "Data"
    _FIELD_TO_PIN = {
        "str": "string", "string": "string",
        "int": "int", "integer": "int",
        "float": "float", "number": "float",
        "bool": "bool", "boolean": "bool",
        "str[]": "json", "string[]": "json",
        "int[]": "json", "integer[]": "json",
        "float[]": "json", "number[]": "json",
        "bool[]": "json", "boolean[]": "json",
    }

    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_reply", "reply", Colors.blue, "left",
                 pin_type="message", optional=False),
        Pin.data("data_reply_type", "reply_type", "#c06cdb", "left",
                 pin_type="format", optional=False),
    ]

    @classmethod
    def dynamic_pins(cls, data: dict, spec: dict | None = None, **ctx: Any) -> list[Pin]:
        if spec is None:
            return []
        node_id = data.get("_node_id", "")
        nodes_by_id = {n["id"]: n for n in spec.get("nodes", [])}
        for edge in spec.get("edges", []):
            if edge.get("target") != node_id:
                continue
            src = nodes_by_id.get(edge.get("source", ""))
            if not src or src.get("type") != "reply_type":
                continue
            try:
                fields = json.loads(
                    src.get("data", {}).get("fields", "[]"))
            except (json.JSONDecodeError, TypeError):
                fields = []
            pins: list[Pin] = []
            for f in fields:
                name = f.get("name", "")
                if not name:
                    continue
                ftype = f.get("type", "str")
                pins.append(Pin.data(
                    f"data_{name}", name, "#c06cdb", "right",
                    pin_type=cls._FIELD_TO_PIN.get(ftype, "string"),
                ))
            return pins
        return []

    async def execute(self, ctx: NodeContext):
        reply = ctx.inputs.get("reply", {})
        content = reply.get("content", "") if isinstance(reply, dict) else str(reply)

        raw_json = _extract_json_text(content)
        try:
            parsed = json.loads(raw_json)
        except (json.JSONDecodeError, TypeError):
            log.warning("ReadReply: could not parse JSON from response: %.200s", raw_json)
            msg = (f"Reply is not valid JSON: {str(raw_json)[:200]}" if str(raw_json).strip()
                   else "Reply was empty — no structured fields extracted.")
            yield {"type": "warning", "data": {"node_id": ctx.node_id, "message": msg}}
            parsed = {}

        out: dict[str, Any] = {}
        if isinstance(parsed, dict):
            for key, value in parsed.items():
                out[key] = value
        yield {"type": "output", "data": out}


# ===================================================================
# More node families (registered on import)
# ===================================================================

from acai.tasks import nodes_agent, nodes_context, nodes_hitl, nodes_hooks  # noqa: E402,F401
from acai.tasks import nodes_flow  # noqa: E402,F401
