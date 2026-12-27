"""Context-engineering nodes: shape the message list between agent calls.

* **Trim Context**, **Fold Tool History**, **Filter Messages**,
  **Insert System**, **Count Tokens** — message list in, message list out.
* **Editable transcript** (the Freehand harness, arXiv 2612.02442): the
  working history lives in a ``transcript.json`` file the agent can rewrite
  with its shell.  **Load Transcript** opens it, **Save Transcript** writes
  the current messages, **Sync Transcript** adopts the agent's edits after
  a tool round (validated, reverted when malformed) and **Status Footer**
  appends the one-line turn / context / tokens / time footer.

The transcript file sits under the project folder (or the workspace), which
the sandbox mounts at the same absolute path, so the agent's shell and the
harness see the same file.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from typing import Any

from acai.tasks.nodes import Colors, NodeContext, NodeType, Pin, register
from acai.tasks.nodes_agent import as_bool, as_int, as_list, value

log = logging.getLogger(__name__)

CONTEXT_COLOR = "#38b2ac"
VALID_ROLES = ("system", "user", "assistant", "tool")


def messages_in(ctx: NodeContext, key: str = "messages") -> list[dict]:
    msgs = ctx.inputs.get(key)
    if isinstance(msgs, dict):
        return [msgs]
    return [m for m in msgs if isinstance(m, dict)] if isinstance(msgs, list) else []


def estimate_tokens(messages: list[dict]) -> int:
    from acai.tasks.graph import _estimate_tokens

    return _estimate_tokens(messages)


def _msg_pins(out_label: str = "messages") -> list[Pin]:
    return [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_messages", "messages", Colors.blue, "left", pin_type="message_list",
                 optional=False),
        Pin.data("data_messages_out", out_label, Colors.blue, "right", pin_type="message_list"),
    ]


# ===================================================================
# Message-list transforms
# ===================================================================

def trim_messages(messages: list[dict], *, max_tokens: int = 0, keep_last: int = 0,
                  marker: str = "") -> tuple[list[dict], int]:
    """Drop the oldest non-system messages; return ``(messages, dropped)``.

    ``keep_last`` keeps at most that many non-system messages;
    ``max_tokens`` then drops more until the estimate fits.  A cut never
    leaves a ``tool`` message without the assistant call before it, and
    never drops the latest user message: in a long tool loop it is the
    task being worked on, and a model that loses it starts over (it may
    then come on top of ``keep_last``).
    """
    system = [m for m in messages if m.get("role") == "system"]
    rest = [m for m in messages if m.get("role") != "system"]
    before = len(rest)
    request = next((m for m in reversed(rest) if m.get("role") == "user"), None)

    def kept(tail: list[dict]) -> list[dict]:
        while tail and tail[0].get("role") == "tool":
            tail = tail[1:]
        if request is not None and not any(m is request for m in tail):
            tail = [request] + tail
        return tail

    if keep_last > 0 and len(rest) > keep_last:
        rest = rest[-keep_last:]
    rest = kept(rest)
    if max_tokens > 0:
        while estimate_tokens(system + rest) > max_tokens:
            body = rest[1:] if rest and rest[0] is request else rest
            if not body or (len(body) == 1 and body[0] is request):
                break
            rest = kept(body[1:])
    dropped = before - len(rest)
    if dropped and marker:
        system = system + [{"role": "system", "content": marker}]
    return system + rest, dropped


@register
class TrimContextNode(NodeType):
    """Keep the context small: last N messages and/or a token budget."""

    type = "trim_context"
    label = "Trim Context"
    accent = CONTEXT_COLOR
    description = "Drop old messages (keep last N / fit a token budget)"
    category = "Context"
    pins = _msg_pins() + [
        Pin.data("data_max_tokens", "max_tokens", Colors.amber, "left", pin_type="int"),
        Pin.data("data_keep_last", "keep_last", Colors.amber, "left", pin_type="int"),
        Pin.data("data_marker", "marker", Colors.green, "left", pin_type="string"),
        Pin.data("data_dropped", "dropped", Colors.amber, "right", pin_type="int"),
    ]

    async def execute(self, ctx: NodeContext):
        msgs, dropped = trim_messages(
            messages_in(ctx),
            max_tokens=as_int(value(ctx, "max_tokens", 0)),
            keep_last=as_int(value(ctx, "keep_last", 0)),
            marker=str(value(ctx, "marker", "") or ""),
        )
        yield {"type": "output", "data": {"messages_out": msgs, "dropped": dropped}}


@register
class FoldToolHistoryNode(NodeType):
    """Turn stored tool rows into ``<tool_history>`` text (older turns: signatures only)."""

    type = "fold_tool_history"
    label = "Fold Tool History"
    accent = CONTEXT_COLOR
    description = "Stored tool calls/results → compact text"
    category = "Context"
    pins = _msg_pins() + [
        Pin.data("data_full_turns", "full_turns", Colors.amber, "left", pin_type="int"),
        Pin.data("data_max_result_chars", "max_result_chars", Colors.amber, "left",
                 pin_type="int"),
    ]

    async def execute(self, ctx: NodeContext):
        from acai.orchestrator.agent_store import fold_tool_history

        kwargs = {}
        if value(ctx, "full_turns") is not None:
            kwargs["full_turns"] = as_int(value(ctx, "full_turns"), 3)
        if value(ctx, "max_result_chars") is not None:
            kwargs["max_result_chars"] = as_int(value(ctx, "max_result_chars"), 1500)
        yield {"type": "output", "data": {
            "messages_out": fold_tool_history(messages_in(ctx), **kwargs)}}


def _content_text(m: dict) -> str:
    c = m.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return " ".join(p.get("text", "") for p in c if isinstance(p, dict))
    return ""


@register
class FilterMessagesNode(NodeType):
    """Keep or drop messages by role, or by an expression on each message.

    ``expression`` is evaluated per message with ``m`` (the message),
    ``role``, ``content`` (its text), ``i`` (index) and ``len``; messages
    for which it is true are kept.
    """

    type = "filter_messages"
    label = "Filter Messages"
    accent = CONTEXT_COLOR
    description = "Keep/drop messages by role or expression"
    category = "Context"
    pins = _msg_pins() + [
        Pin.data("data_keep_roles", "keep_roles", Colors.green, "left", pin_type="string"),
        Pin.data("data_drop_roles", "drop_roles", Colors.green, "left", pin_type="string"),
        Pin.data("data_expression", "expression", Colors.green, "left", pin_type="string"),
        Pin.data("data_dropped", "dropped", Colors.amber, "right", pin_type="int"),
    ]

    async def execute(self, ctx: NodeContext):
        msgs = messages_in(ctx)
        keep = {str(r) for r in as_list(value(ctx, "keep_roles"))}
        drop = {str(r) for r in as_list(value(ctx, "drop_roles"))}
        expr = str(value(ctx, "expression", "") or "")
        out = []
        for i, m in enumerate(msgs):
            role = m.get("role", "")
            if keep and role not in keep:
                continue
            if role in drop:
                continue
            if expr:
                try:
                    ok = bool(eval(  # noqa: S307 — same sandboxed eval as Condition
                        expr, {"__builtins__": {}},
                        {"m": m, "role": role, "content": _content_text(m), "i": i,
                         "len": len},
                    ))
                except Exception as exc:  # noqa: BLE001 — a bad expression keeps the message
                    log.debug("filter expression failed on message %d: %s", i, exc)
                    ok = True
                if not ok:
                    continue
            out.append(m)
        yield {"type": "output", "data": {"messages_out": out, "dropped": len(msgs) - len(out)}}


@register
class InsertSystemNode(NodeType):
    """Insert a message (system by default) after the system prompt, at the start or the end."""

    type = "insert_system"
    label = "Insert Message"
    accent = CONTEXT_COLOR
    description = "Add a system/user note to the context"
    category = "Context"
    pins = _msg_pins() + [
        Pin.data("data_text", "text", Colors.green, "left", pin_type="string"),
        Pin.data("data_message", "message", Colors.blue, "left", pin_type="message"),
        Pin.data("data_role", "role", Colors.green, "left", pin_type="string",
                 choices=("system", "user", "assistant")),
        Pin.data("data_position", "position", Colors.green, "left", pin_type="string",
                 choices=("after_system", "start", "end")),
    ]

    async def execute(self, ctx: NodeContext):
        from acai.orchestrator.agent_store import _insert_after_system

        msgs = messages_in(ctx)
        msg = ctx.inputs.get("message")
        if not isinstance(msg, dict):
            text = value(ctx, "text", "")
            msg = ({"role": str(value(ctx, "role", "system")), "content": str(text)}
                   if text else None)
        if msg is None:
            yield {"type": "output", "data": {"messages_out": msgs}}
            return
        position = str(value(ctx, "position", "after_system"))
        if position == "start":
            out = [msg] + msgs
        elif position == "end":
            out = msgs + [msg]
        else:
            out = _insert_after_system(msgs, msg)
        yield {"type": "output", "data": {"messages_out": out}}


@register
class CountTokensNode(NodeType):
    """Estimate the token count of a message list (for Condition / budgets)."""

    type = "count_tokens"
    label = "Count Tokens"
    accent = CONTEXT_COLOR
    description = "Estimated tokens of a message list"
    category = "Context"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_messages", "messages", Colors.blue, "left", pin_type="message_list",
                 optional=False),
        Pin.data("data_tokens", "tokens", Colors.amber, "right", pin_type="int"),
        Pin.data("data_count", "count", Colors.amber, "right", pin_type="int"),
    ]

    async def execute(self, ctx: NodeContext):
        msgs = messages_in(ctx)
        yield {"type": "output", "data": {"tokens": estimate_tokens(msgs), "count": len(msgs)}}


# ===================================================================
# Editable transcript (Freehand)
# ===================================================================

def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _hash_key(path: str) -> str:
    return f"_transcript_hash:{path}"


def _saved_key(path: str) -> str:
    return f"_transcript_saved:{path}"


def default_transcript_path(ctx: NodeContext) -> str:
    """``<project or workspace>/.freehand/<conversation>/transcript.json``."""
    graph = ctx.graph
    base = ""
    try:
        base = graph._resolve_project_path() if getattr(graph, "_last_work", None) else ""
    except Exception:  # noqa: BLE001 — fall back to the workspace
        base = ""
    if not base:
        project = (ctx.work or {}).get("project", "")
        projects = getattr(graph, "projects", None)
        if project and projects is not None:
            proj = projects.get(project)
            base = getattr(proj, "path", "") or ""
    if not base:
        base = getattr(getattr(graph, "config", None), "workspace", "") or os.getcwd()
    session = getattr(graph, "conversation", "") or ctx.work.get("conversation", "") or "session"
    return os.path.join(base, ".freehand", session, "transcript.json")


def transcript_path(ctx: NodeContext) -> str:
    path = str(value(ctx, "path", "") or "")
    if not path:
        path = default_transcript_path(ctx)
    elif not os.path.isabs(path):
        path = os.path.join(os.path.dirname(default_transcript_path(ctx)), path)
    return os.path.abspath(path)


def write_transcript(ctx: NodeContext, path: str, messages: list[dict]) -> str:
    """Write *messages* as JSON and remember the file's hash; return the hash."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data = json.dumps(messages, ensure_ascii=False, indent=1).encode("utf-8")
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)
    digest = _digest(data)
    store = ctx.work.setdefault("_variables", {})
    store[_hash_key(path)] = digest
    store[_saved_key(path)] = messages
    return digest


def unwrap_items(data: Any) -> Any:
    """Accept ``{"items": [...]}`` as well as a bare list (Freehand writes both)."""
    if isinstance(data, dict) and isinstance(data.get("items"), list):
        return data["items"]
    return data


def validate_transcript(messages: Any) -> str:
    """Return ``""`` when *messages* is a usable chat transcript, else the reason."""
    if not isinstance(messages, list):
        return "the transcript must be a JSON array of messages"
    call_ids: set[str] = set()
    for i, m in enumerate(messages):
        if not isinstance(m, dict):
            return f"message {i} is not an object"
        role = m.get("role")
        if role not in VALID_ROLES:
            return f"message {i} has an unknown role {role!r}"
        content = m.get("content")
        if content is not None and not isinstance(content, (str, list)):
            return f"message {i} content must be a string, a list of blocks or null"
        if isinstance(content, list):
            for j, block in enumerate(content):
                if not isinstance(block, dict) or "type" not in block:
                    return f"message {i} block {j} must be an object with a type"
                if block["type"] == "text" and not isinstance(block.get("text"), str):
                    return f"message {i} block {j} text must be a string"
                if block["type"] == "image_url":
                    url = block.get("image_url")
                    url = url.get("url") if isinstance(url, dict) else url
                    if not isinstance(url, str) or not url:
                        return f"message {i} block {j} image_url needs a url"
        if role == "assistant":
            for tc in m.get("tool_calls") or []:
                if not isinstance(tc, dict) or not tc.get("id"):
                    return f"message {i} has a tool call without an id"
                call_ids.add(str(tc["id"]))
        if role == "tool":
            tcid = m.get("tool_call_id")
            if not tcid or str(tcid) not in call_ids:
                return f"message {i} answers an unknown tool call {tcid!r}"
    return ""


@register
class LoadTranscriptNode(NodeType):
    """Open the editable transcript (create it from the history the first time).

    The file keeps the agent's working context across turns: when it
    exists, its messages are used and this turn's ``message`` is appended;
    otherwise ``history`` + ``message`` seed it.
    """

    type = "load_transcript"
    label = "Load Transcript"
    accent = CONTEXT_COLOR
    description = "Open/create the agent-editable transcript.json"
    category = "Context"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_history", "history", Colors.blue, "left", pin_type="message_list"),
        Pin.data("data_message", "message", Colors.amber, "left", pin_type="message"),
        Pin.data("data_path", "path", Colors.green, "left", pin_type="string"),
        Pin.data("data_messages_out", "messages", Colors.blue, "right",
                 pin_type="message_list"),
        Pin.data("data_path_out", "path", Colors.green, "right", pin_type="string"),
        Pin.data("data_existed", "existed", Colors.pink, "right", pin_type="bool"),
    ]

    async def execute(self, ctx: NodeContext):
        path = transcript_path(ctx)
        msg = ctx.inputs.get("message")
        messages: list[dict] | None = None
        existed = os.path.isfile(path)
        if existed:
            try:
                with open(path, encoding="utf-8") as f:
                    loaded = unwrap_items(json.load(f))
                problem = validate_transcript(loaded)
            except (OSError, json.JSONDecodeError) as exc:
                loaded, problem = None, str(exc)
            if problem:
                yield {"type": "warning", "data": {
                    "node_id": ctx.node_id,
                    "message": f"transcript.json was unusable ({problem}); starting over"}}
            else:
                messages = [m for m in loaded if m.get("role") != "system"]
        if messages is None:
            messages = [m for m in messages_in(ctx, "history")
                        if m.get("role") in ("user", "assistant") and m.get("content")]
        if isinstance(msg, dict) and msg.get("content"):
            if not (messages and messages[-1].get("role") == "user"
                    and messages[-1].get("content") == msg.get("content")):
                messages.append({"role": "user", "content": msg["content"]})
        write_transcript(ctx, path, messages)
        # agent templates can mention the file ({{ transcript_path }})
        ctx.work.setdefault("extra_context", {})["transcript_path"] = path
        yield {"type": "output", "data": {"messages_out": messages, "path_out": path,
                                          "existed": existed}}


@register
class SaveTranscriptNode(NodeType):
    """Write the working messages to the transcript file (before tools run)."""

    type = "save_transcript"
    label = "Save Transcript"
    accent = CONTEXT_COLOR
    description = "Write messages to transcript.json"
    category = "Context"
    pins = _msg_pins() + [
        Pin.data("data_path", "path", Colors.green, "left", pin_type="string"),
        Pin.data("data_path_out", "path", Colors.green, "right", pin_type="string"),
    ]

    async def execute(self, ctx: NodeContext):
        path = transcript_path(ctx)
        msgs = [m for m in messages_in(ctx) if m.get("role") != "system"]
        write_transcript(ctx, path, msgs)
        yield {"type": "output", "data": {"messages_out": msgs, "path_out": path}}


@register
class SyncTranscriptNode(NodeType):
    """Adopt the agent's edits to the transcript after a tool round.

    ``messages`` is the harness's view (the saved transcript plus the new
    tool results, ``added``).  If the file changed since *Save Transcript*,
    the edited messages are validated: valid → they replace the saved part
    and the new tool results are appended; malformed → the file is restored
    and the last tool result says why the edit was rejected.
    """

    type = "sync_transcript"
    label = "Sync Transcript"
    accent = CONTEXT_COLOR
    description = "Adopt (or revert) the agent's transcript.json edits"
    category = "Context"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_messages", "messages", Colors.blue, "left", pin_type="message_list",
                 optional=False),
        Pin.data("data_added", "added", Colors.blue, "left", pin_type="message_list"),
        Pin.data("data_path", "path", Colors.green, "left", pin_type="string"),
        Pin.data("data_messages_out", "messages", Colors.blue, "right",
                 pin_type="message_list"),
        Pin.data("data_edited", "edited", Colors.pink, "right", pin_type="bool"),
        Pin.data("data_error", "error", Colors.red, "right", pin_type="string"),
    ]

    async def execute(self, ctx: NodeContext):
        path = transcript_path(ctx)
        msgs = messages_in(ctx)
        added = [m for m in messages_in(ctx, "added") if m.get("role") == "tool"]
        store = ctx.work.setdefault("_variables", {})
        saved_hash = store.get(_hash_key(path))
        saved = store.get(_saved_key(path))
        try:
            with open(path, "rb") as f:
                raw = f.read()
        except OSError:
            raw = None

        if raw is None or saved_hash is None or _digest(raw) == saved_hash:
            if raw is None and saved is not None:
                # the agent deleted the file: put it back
                write_transcript(ctx, path, saved)
            yield {"type": "output", "data": {"messages_out": msgs, "edited": False, "error": ""}}
            return

        problem = ""
        try:
            edited = unwrap_items(json.loads(raw.decode("utf-8")))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            edited, problem = None, f"invalid JSON: {exc}"
        if not problem:
            edited = [m for m in edited if not (isinstance(m, dict) and m.get("role") == "system")] \
                if isinstance(edited, list) else edited
            # The current tool call must stay last so its results can follow it.
            if isinstance(edited, list) and isinstance(saved, list) and saved:
                current = saved[-1]
                if current.get("role") == "assistant" and current.get("tool_calls"):
                    ids = [tc.get("id") for tc in current["tool_calls"]]
                    if not (edited and isinstance(edited[-1], dict)
                            and [tc.get("id") for tc in edited[-1].get("tool_calls") or []] == ids):
                        edited = [m for m in edited
                                  if not (isinstance(m, dict) and m.get("tool_calls")
                                          and [tc.get("id") for tc in m["tool_calls"]] == ids)]
                        edited.append(current)
            problem = validate_transcript(edited)
            if not problem:
                problem = validate_transcript(edited + added)

        if problem:
            if saved is not None:
                write_transcript(ctx, path, saved)
            note = f"\n[transcript.json edit rejected and reverted: {problem}]"
            out = [dict(m) for m in msgs]
            for m in reversed(out):
                if m.get("role") == "tool":
                    m["content"] = f"{m.get('content') or ''}{note}"
                    break
            else:
                out.append({"role": "user", "content": note.strip()})
            yield {"type": "event", "data": {"event_type": "transcript_rejected", "data": {
                "node_id": ctx.node_id, "path": path, "reason": problem}}}
            yield {"type": "output", "data": {"messages_out": out, "edited": False,
                                              "error": problem}}
            return

        result = edited + added
        store[_hash_key(path)] = _digest(raw)
        store[_saved_key(path)] = edited
        yield {"type": "event", "data": {"event_type": "transcript_edited", "data": {
            "node_id": ctx.node_id, "path": path, "messages": len(result),
            "before": len(msgs)}}}
        yield {"type": "output", "data": {"messages_out": result, "edited": True, "error": ""}}


def format_footer(turn: int, context_tokens: int, usage: dict, elapsed: float) -> str:
    """Freehand's status line: turn, context size, tokens in/out, cost, elapsed minutes."""
    tin = int(usage.get("input_tokens", 0))
    tout = int(usage.get("output_tokens", 0))
    cost = float(usage.get("cost_usd", 0.0))
    return (f"[harness] turn {turn} | context {context_tokens:,} tokens | total in {tin:,} "
            f"out {tout:,} | ${cost:.2f} | {elapsed / 60:.1f} min elapsed")


@register
class StatusFooterNode(NodeType):
    """Append ``[harness] turn N | context T tokens | total in I out O | $C | M min elapsed``.

    The line goes at the end of the last tool result (Freehand's footer).
    """

    type = "status_footer"
    label = "Status Footer"
    accent = CONTEXT_COLOR
    description = "Turn / context / tokens / cost / time footer"
    category = "Context"
    pins = _msg_pins() + [
        Pin.data("data_footer", "footer", Colors.green, "right", pin_type="string"),
        Pin.data("data_turn", "turn", Colors.amber, "right", pin_type="int"),
    ]

    async def execute(self, ctx: NodeContext):
        msgs = [dict(m) for m in messages_in(ctx)]
        store = ctx.work.setdefault("_variables", {})
        key = f"_footer_turn_{ctx.node_id}"
        turn = as_int(store.get(key), 0) + 1
        store[key] = turn
        started = ctx.work.get("_started_at")
        elapsed = time.monotonic() - started if isinstance(started, (int, float)) else 0.0
        footer = format_footer(turn, estimate_tokens(msgs),
                               getattr(ctx.graph, "usage", None) or {}, elapsed)
        for m in reversed(msgs):
            if m.get("role") == "tool":
                content = m.get("content")
                if isinstance(content, list):
                    m["content"] = content + [{"type": "text", "text": footer}]
                else:
                    m["content"] = f"{content or ''}\n{footer}"
                break
        else:
            msgs.append({"role": "user", "content": footer})
        yield {"type": "output", "data": {"messages_out": msgs, "footer": footer, "turn": turn}}


__all__ = [
    "trim_messages", "validate_transcript", "format_footer", "transcript_path",
    "write_transcript", "as_bool",
]


# ===================================================================
# Curation: a model (or any agent) inspects the context and edits it
# ===================================================================
#
# Render Transcript gives the numbered view, Edit Messages applies an edit
# list to the messages, Curate Context does both around one model call.
# The edit list (``edits``) is JSON:
#
#   {"drop": [3, 4],                                  # by number
#    "replace": [{"id": 5, "content": "shorter"}],    # new text, same role
#    "summarize": [{"from": 1, "to": 8, "summary": "…"}],  # range → one message
#    "insert": [{"after": 2, "role": "user", "content": "…"}],  # after: -1 = start
#    "messages": [{"role": "…", "content": "…"}, …],  # rewrite everything
#    "note": "why"}
#
# Numbers are those of the rendered transcript (0-based, the input order).
# Protected messages (``protect``: system / first / last_user / last) are never
# dropped, replaced or summarized away.  A tool result is removed with the
# assistant message that called it and the other way round, so the list
# stays valid for every provider.

CURATE_SCHEMA = {
    "type": "object",
    "properties": {
        "drop": {"type": "array", "items": {"type": "integer"}},
        "replace": {"type": "array", "items": {"type": "object", "properties": {
            "id": {"type": "integer"}, "content": {"type": "string"}},
            "required": ["id", "content"]}},
        "summarize": {"type": "array", "items": {"type": "object", "properties": {
            "from": {"type": "integer"}, "to": {"type": "integer"},
            "summary": {"type": "string"}}, "required": ["from", "to", "summary"]}},
        "insert": {"type": "array", "items": {"type": "object", "properties": {
            "after": {"type": "integer"}, "role": {"type": "string"},
            "content": {"type": "string"}}, "required": ["after", "content"]}},
        "messages": {"type": "array", "items": {"type": "object", "properties": {
            "role": {"type": "string"}, "content": {"type": "string"}},
            "required": ["role", "content"]}},
        "note": {"type": "string"},
    },
}

CURATE_PROMPT = """You manage the context (message history) of another AI agent.
Below is its transcript, one numbered message per block. Apply the instructions,
then answer with ONLY a JSON object of edits (omit what you do not use):

{"drop": [n, ...],
 "replace": [{"id": n, "content": "new text"}],
 "summarize": [{"from": a, "to": b, "summary": "one message replacing a..b"}],
 "insert": [{"after": n, "role": "user|assistant|system", "content": "..."}],
 "messages": [{"role": "...", "content": "..."}],
 "note": "one line on what you changed"}

"messages" rewrites the whole history and replaces everything else; use it only
when asked to rewrite. Messages marked [protected] must stay as they are.
Answer {} to change nothing. Keep facts, decisions, open tasks, file paths,
errors still unresolved and the user's requests; drop chatter, dead ends and
superseded output.

Instructions: {instructions}

Transcript:
{transcript}"""

PROTECT_CHOICES = ("system", "first", "last_user", "last")


def _protected(messages: list[dict], protect: Any) -> set[int]:
    kinds = {str(p).strip() for p in as_list(protect)} if protect not in (None, "") else \
        {"system", "last_user"}
    out: set[int] = set()
    if "system" in kinds:
        out |= {i for i, m in enumerate(messages) if m.get("role") == "system"}
    if "first" in kinds and messages:
        out.add(0)
    if "last" in kinds and messages:
        out.add(len(messages) - 1)
    if "last_user" in kinds:
        last = next((i for i in range(len(messages) - 1, -1, -1)
                     if messages[i].get("role") == "user"), None)
        if last is not None:
            out.add(last)
    return out


def render_transcript(messages: list[dict], *, max_chars: int = 2000,
                      protected: set[int] | None = None) -> str:
    """The numbered view of *messages* a curator works on."""
    protected = protected or set()
    blocks = []
    for i, m in enumerate(messages):
        role = m.get("role", "?")
        text = _content_text(m)
        calls = m.get("tool_calls") or []
        if calls:
            names = ", ".join(str((c.get("function") or {}).get("name", "?")) for c in calls
                              if isinstance(c, dict))
            text = (text + "\n" if text else "") + f"(calls tools: {names})"
        if role == "tool" and m.get("name"):
            role = f"tool {m['name']}"
        if max_chars > 0 and len(text) > max_chars:
            half = max_chars // 2
            text = f"{text[:half]}\n…[{len(text) - max_chars} chars cut]…\n{text[-half:]}"
        mark = " [protected]" if i in protected else ""
        blocks.append(f"[{i}] {role}{mark}:\n{text}")
    return "\n\n".join(blocks)


def _tool_groups(messages: list[dict]) -> list[set[int]]:
    """Index groups that must stay or go together: an assistant tool-call
    message and the tool results answering it."""
    groups: list[set[int]] = []
    owner: dict[str, set[int]] = {}
    for i, m in enumerate(messages):
        if m.get("role") == "assistant" and m.get("tool_calls"):
            g = {i}
            groups.append(g)
            for c in m.get("tool_calls") or []:
                if isinstance(c, dict) and c.get("id"):
                    owner[str(c["id"])] = g
        elif m.get("role") == "tool" and str(m.get("tool_call_id", "")) in owner:
            owner[str(m["tool_call_id"])].add(i)
    return groups


def parse_edits(raw: Any) -> dict | None:
    """An edit list from a dict, or from model text (fences, prose and the
    usual JSON slips are repaired); None when there is none."""
    from acai.tasks.hooks import parse_tool_args

    if isinstance(raw, dict):
        return raw
    if isinstance(raw, list):
        return {"messages": raw}
    if not isinstance(raw, str) or not raw.strip():
        return None
    edits, status = parse_tool_args(raw)
    return edits if status != "invalid" else None


def apply_edits(messages: list[dict], edits: dict, *,
                protect: Any = None) -> tuple[list[dict], dict]:
    """Apply *edits* to *messages* → ``(messages, report)``.

    Bad numbers and edits to protected messages are skipped (listed in
    ``report["skipped"]``); the input list is never modified."""
    msgs = [dict(m) for m in messages]
    n = len(msgs)
    keep_safe = _protected(msgs, protect)
    report: dict = {"dropped": 0, "replaced": 0, "summarized": 0, "inserted": 0,
                    "rewritten": False, "skipped": [], "note": str(edits.get("note") or "")}

    def idx(v: Any) -> int | None:
        try:
            i = int(v)
        except (TypeError, ValueError):
            return None
        return i if 0 <= i < n else None

    rewrite = edits.get("messages")
    if isinstance(rewrite, list) and rewrite:
        new = []
        for m in rewrite:
            if isinstance(m, dict) and m.get("role") in VALID_ROLES and m.get("role") != "tool" \
                    and isinstance(m.get("content"), str):
                new.append({"role": m["role"], "content": m["content"]})
        if not new:
            report["skipped"].append("rewrite: no valid messages")
            return msgs, report
        # Protected messages survive a rewrite, in their original order.
        kept = [msgs[i] for i in sorted(keep_safe)
                if not any(k.get("role") == msgs[i].get("role")
                           and k.get("content") == msgs[i].get("content") for k in new)]
        system = [m for m in kept if m.get("role") == "system"]
        tail = [m for m in kept if m.get("role") != "system"]
        out = system + [m for m in new if not (m["role"] == "system" and system)] + tail
        report["rewritten"] = True
        return out, report

    gone: set[int] = set()
    content: dict[int, str] = {}
    before: dict[int, list[dict]] = {}   # messages inserted before index i (n = at the end)
    after_: dict[int, list[dict]] = {}

    for v in edits.get("drop") or []:
        i = idx(v)
        if i is None or i in keep_safe:
            report["skipped"].append(f"drop {v}")
            continue
        gone.add(i)
    for r in edits.get("replace") or []:
        i = idx((r or {}).get("id")) if isinstance(r, dict) else None
        if i is None or i in keep_safe or not isinstance(r.get("content"), str):
            report["skipped"].append(f"replace {r}")
            continue
        content[i] = r["content"]
    for s in edits.get("summarize") or []:
        a = idx((s or {}).get("from")) if isinstance(s, dict) else None
        b = idx((s or {}).get("to")) if isinstance(s, dict) else None
        if a is None or b is None or a > b or not str(s.get("summary") or "").strip():
            report["skipped"].append(f"summarize {s}")
            continue
        span = [i for i in range(a, b + 1) if i not in keep_safe]
        if not span:
            report["skipped"].append(f"summarize {a}..{b}: all protected")
            continue
        gone.update(span)
        before.setdefault(span[0], []).append({
            "role": "user", "content": f"[Summary of earlier messages]\n{s['summary'].strip()}"})
        report["summarized"] += 1
    for ins in edits.get("insert") or []:
        if not isinstance(ins, dict) or not isinstance(ins.get("content"), str):
            report["skipped"].append(f"insert {ins}")
            continue
        role = ins.get("role") if ins.get("role") in ("system", "user", "assistant") else "user"
        try:
            at = int(ins.get("after", n - 1))
        except (TypeError, ValueError):
            at = n - 1
        msg = {"role": role, "content": ins["content"]}
        if at < 0:
            before.setdefault(0 if n else n, []).append(msg)
        else:
            after_.setdefault(min(at, n - 1) if n else -1, []).append(msg)
        report["inserted"] += 1

    # Keep tool calls and their results together: a group goes as a whole
    # (unless one of its members is protected, then it all stays).
    for g in _tool_groups(msgs):
        if g & gone:
            if g & keep_safe:
                gone -= g
                report["skipped"].append(f"drop {sorted(g)}: tool call/result pair is protected")
            else:
                gone |= g
    # A tool message whose call is gone or unknown cannot stay alone.
    known = {str(c.get("id")) for i, m in enumerate(msgs) if i not in gone
             for c in (m.get("tool_calls") or []) if isinstance(c, dict)}
    for i, m in enumerate(msgs):
        if m.get("role") == "tool" and i not in gone and str(m.get("tool_call_id", "")) not in known:
            if m.get("tool_call_id"):
                gone.add(i)

    out: list[dict] = []
    out.extend(after_.get(-1, []))
    for i, m in enumerate(msgs):
        out.extend(before.get(i, []))
        if i not in gone:
            if i in content:
                m = {**m, "content": content[i]}
                report["replaced"] += 1
            out.append(m)
        out.extend(after_.get(i, []))
    out.extend(before.get(n, []))
    report["dropped"] = len(gone)  # summarized messages included
    return out, report


_PROTECT_PIN = Pin.data("data_protect", "protect", Colors.green, "left", pin_type="string")


@register
class RenderTranscriptNode(NodeType):
    """Messages → the numbered text a curator (any agent) reads.  Pair with
    **Edit Messages**, which takes edits by these numbers."""

    type = "render_transcript"
    label = "Render Transcript"
    accent = CONTEXT_COLOR
    description = "Messages → numbered transcript text for an agent to inspect"
    category = "Context"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_messages", "messages", Colors.blue, "left", pin_type="message_list",
                 optional=False),
        Pin.data("data_max_chars", "max_chars", Colors.amber, "left", pin_type="int"),
        _PROTECT_PIN,
        Pin.data("data_text", "text", Colors.green, "right", pin_type="string"),
        Pin.data("data_count", "count", Colors.cyan, "right", pin_type="int"),
        Pin.data("data_tokens", "tokens", Colors.cyan, "right", pin_type="int"),
    ]

    async def execute(self, ctx: NodeContext):
        msgs = messages_in(ctx)
        text = render_transcript(msgs, max_chars=as_int(value(ctx, "max_chars", 2000), 2000),
                                 protected=_protected(msgs, value(ctx, "protect")))
        yield {"type": "output", "data": {"text": text, "count": len(msgs),
                                          "tokens": estimate_tokens(msgs)}}


@register
class EditMessagesNode(NodeType):
    """Apply an edit list (drop / replace / summarize / insert / rewrite) to
    messages by their transcript numbers.  ``edits`` may be the JSON text an
    agent wrote; unreadable edits leave the messages as they are."""

    type = "edit_messages"
    label = "Edit Messages"
    accent = CONTEXT_COLOR
    description = "Apply drop / replace / summarize / insert / rewrite edits"
    category = "Context"
    pins = _msg_pins() + [
        Pin.data("data_edits", "edits", Colors.amber, "left", pin_type="json"),
        _PROTECT_PIN,
        Pin.data("data_report", "report", Colors.amber, "right", pin_type="json"),
        Pin.data("data_changed", "changed", Colors.red, "right", pin_type="bool"),
    ]

    async def execute(self, ctx: NodeContext):
        msgs = messages_in(ctx)
        edits = parse_edits(ctx.inputs.get("edits", ctx.data.get("edits")))
        if edits is None:
            yield {"type": "warning", "data": {"node_id": ctx.node_id,
                                               "message": "Edit Messages: no readable edits"}}
            yield {"type": "output", "data": {"messages_out": msgs, "report": {},
                                              "changed": False}}
            return
        out, report = apply_edits(msgs, edits, protect=value(ctx, "protect"))
        yield {"type": "output", "data": {"messages_out": out, "report": report,
                                          "changed": out != msgs}}


@register
class CurateContextNode(NodeType):
    """A model reads the numbered transcript and edits it under your
    ``instructions``: drop, shorten, summarize ranges, insert notes, or
    (``mode`` rewrite) write the whole history anew.

    Runs silently (nothing reaches the reply).  Uses ``provider`` /
    ``model`` when set, else the node's run-settings provider, else the
    active one.  A failed call or unreadable answer passes the messages
    through with a warning.  ``min_tokens`` skips the call while the context
    is small."""

    type = "curate_context"
    label = "Curate Context"
    accent = CONTEXT_COLOR
    description = "An LLM inspects the context and drops / rewrites / summarizes messages"
    category = "Context"
    pins = _msg_pins() + [
        Pin.data("data_instructions", "instructions", Colors.green, "left", pin_type="string"),
        Pin.data("data_mode", "mode", Colors.green, "left", pin_type="string",
                 choices=("edit", "rewrite")),
        Pin.data("data_min_tokens", "min_tokens", Colors.amber, "left", pin_type="int"),
        Pin.data("data_max_chars", "max_chars", Colors.amber, "left", pin_type="int"),
        _PROTECT_PIN,
        Pin.data("data_provider", "provider", Colors.cyan, "left", pin_type="string"),
        Pin.data("data_model", "model", Colors.cyan, "left", pin_type="string"),
        Pin.data("data_report", "report", Colors.amber, "right", pin_type="json"),
        Pin.data("data_changed", "changed", Colors.red, "right", pin_type="bool"),
        Pin.data("data_note", "note", Colors.green, "right", pin_type="string"),
    ]

    async def execute(self, ctx: NodeContext):
        msgs = messages_in(ctx)
        passthrough = {"messages_out": msgs, "report": {}, "changed": False, "note": ""}
        if not msgs:
            yield {"type": "output", "data": passthrough}
            return
        tokens = estimate_tokens(msgs)
        if tokens < as_int(value(ctx, "min_tokens", 0)):
            yield {"type": "output", "data": {**passthrough, "note": "under min_tokens"}}
            return
        protect = value(ctx, "protect")
        mode = str(value(ctx, "mode", "edit") or "edit")
        instructions = str(value(ctx, "instructions", "") or "").strip() or (
            "Remove what is no longer needed to continue the task.")
        if mode == "rewrite":
            instructions += ("\nRewrite the whole history as a short list of messages in "
                             "\"messages\" (roles user / assistant / system).")
        prompt = CURATE_PROMPT.replace("{instructions}", instructions).replace(
            "{transcript}", render_transcript(
                msgs, max_chars=as_int(value(ctx, "max_chars", 2000), 2000),
                protected=_protected(msgs, protect)))
        payload: dict = {
            "task_id": ctx.work.get("task_id", ""), "kind": "llm_complete",
            "messages": [{"role": "user", "content": prompt}],
            "conversation": getattr(ctx.graph, "conversation", "") or "", "agent": "",
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "context_edits", "strict": False, "schema": CURATE_SCHEMA}},
        }
        provider = str(value(ctx, "provider", "") or "")
        model = str(value(ctx, "model", "") or "")
        override = ctx.work.get("provider_override") if isinstance(
            ctx.work.get("provider_override"), dict) else None
        if provider or model:
            if not provider:
                try:
                    provider = ctx.graph.config.active_provider().name
                except Exception:  # noqa: BLE001
                    provider = ""
            if provider:
                payload["provider"] = {"name": provider, "model": model}
        elif override:
            payload["provider"] = dict(override)

        from acai.tasks.graph import Acc

        try:
            acc = Acc(ctx.graph.dispatch(payload, stream_mode="silent"))
            async for ev in acc:
                if ev.get("event_type") == "error":
                    raise RuntimeError((ev.get("data") or {}).get("message", "model error"))
        except Exception as exc:  # noqa: BLE001 — curation never breaks the run
            yield {"type": "warning", "data": {"node_id": ctx.node_id,
                                               "message": f"Curate Context: {exc}; unchanged"}}
            yield {"type": "output", "data": passthrough}
            return
        edits = parse_edits(acc.text)
        if edits is None:
            yield {"type": "warning", "data": {"node_id": ctx.node_id, "message":
                   "Curate Context: the model's answer was not an edit list; unchanged"}}
            yield {"type": "output", "data": {**passthrough, "report": {"raw": acc.text[:2000]}}}
            return
        if mode != "rewrite":
            edits.pop("messages", None)
        out, report = apply_edits(msgs, edits, protect=protect)
        report["tokens_before"], report["tokens_after"] = tokens, estimate_tokens(out)
        ctx.graph.audit.record("context.curated", phase="node", node_id=ctx.node_id,
                               before=len(msgs), after=len(out),
                               tokens_before=tokens, tokens_after=report["tokens_after"])
        yield {"type": "event", "data": {"event_type": "context_curated", "data": {
            "node_id": ctx.node_id, "before": len(msgs), "after": len(out),
            "tokens_before": tokens, "tokens_after": report["tokens_after"],
            "note": report.get("note", "")}}}
        yield {"type": "output", "data": {"messages_out": out, "report": report,
                                          "changed": out != msgs, "note": report.get("note", "")}}
