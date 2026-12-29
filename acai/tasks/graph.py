"""Task graph — composable multi-agent pipeline.

``TaskGraph`` is the base class for all agent execution graphs.
Subclasses implement ``run()`` to define the agent flow:

* ``prepare(agent_name, work)`` — render an agent's Jinja2 template
  into an LLM-ready payload.
* ``dispatch(payload)`` — stream the payload to a worker, yielding
  SSE event dicts as they arrive.
* ``_run_with_tools(payload)`` — dispatch + tool-call follow-up loop.
* ``run(work)`` — execute the full graph (subclasses must override).

``Acc`` wraps any async event stream, passing each event through
while accumulating text, reasoning, and tool-call results internally.

Concrete subclasses live in ``acai/tasks/``:

* ``ConverseGraph`` — single agent + tool loop (default conversation).
* ``ThinkGraph``    — thinker agent → reply agent + tool loop.

Usage in a FastAPI endpoint::

    async with lb.acquire() as worker:
        graph = ConverseGraph.from_work(worker, work,
            agent_store=store, chat=chat, config=cfg, ...)
        async for event in graph.run(work):
            yield sse_format(event)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import traceback as _tb
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, TYPE_CHECKING

from acai.orchestrator.permissions import answer_kind
from acai.tasks import batch as _batch
from acai.tasks import parallel as _parallel
from acai.tasks.hooks import (HookChain, HookContext, LoopGuardHook, LoopHooks, ToolDecision, build_chain,
                              tool_call_args, tool_call_parts)
from acai.utils.audit import AuditTrail, NullAuditTrail

if TYPE_CHECKING:
    from acai.orchestrator.agent_store import AgentDef, AgentStore
    from acai.orchestrator.chat import ChatStore
    from acai.orchestrator.config import AcaiConfig
    from acai.orchestrator.load_balancer import WorkerInfo
    from acai.orchestrator.projects import ProjectStore
    from acai.orchestrator.stream import StreamTracker

log = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Context limit enforcement
# ------------------------------------------------------------------

# Leave headroom for output tokens + model overhead + chat template
_HARD_LIMIT_RATIO = 0.85
_TRUNCATION_MARKER = "[Earlier messages were truncated to fit the context window]"

# Tool-loop safety limits
_MAX_TOOL_ROUNDS = 20
#: continuation turns asked when a final reply is cut by the output-token limit
_MAX_CONTINUATIONS = 3
_CONTINUE_PROMPT = (
    "Your last reply was cut off: it hit the output-token limit (your thinking "
    "counts toward it). Continue exactly where it stopped, without repeating what "
    "you already wrote and without long deliberation; finish the reply."
)


def _rounds_left_note(max_iterations: int, done: int) -> str:
    """The note sent once when *done* tool rounds leave few before the cap
    (3, or 2 under a cap of 10); empty otherwise or for small caps."""
    if not max_iterations or max_iterations < 6:
        return ""
    warn_at = 3 if max_iterations >= 10 else 2
    if max_iterations - done != warn_at:
        return ""
    return (f"[harness] {warn_at} tool rounds left before this run stops. Stop "
            "exploring: use them only for what your answer cannot do without, "
            "then give your final answer in full.")
#: follow-ups asked when a ticket run's reply stops mid-work (no tool call, no final report)
_MAX_NUDGES = 2
_NUDGE_PROMPT = (
    "Your last reply ended your turn without a tool call, but it does not read like your "
    "final report. If there is more to do, continue now with the next tool call. If the "
    "work is done, reply with the final report: what you changed, what you tested, and the "
    "`STATE: <state>` line."
)
_STATE_LINE_RE = re.compile(r"^\s*\**STATE\**\s*:\s*\S+", re.MULTILINE | re.IGNORECASE)


def unfinished_reply(text: str) -> bool:
    """A final reply of a ticket run that reads like the middle of the work.

    It names no ``STATE:`` and is short or announces a next step ("Rebuild and
    check:"). A real final report is a summary of a few paragraphs.
    """
    body = (text or "").strip()
    if _STATE_LINE_RE.search(body):
        return False
    if not body:
        return True
    return body.endswith(":") or len(body) < 300
def with_loop_guard(hooks: "LoopHooks | None") -> "LoopHooks | None":
    """*hooks* plus a default :class:`LoopGuardHook`, unless one is there or it is turned off."""
    members = list(hooks.hooks) if isinstance(hooks, HookChain) else ([hooks] if hooks else [])
    for h in members:
        if isinstance(h, LoopGuardHook):
            return hooks if h.config.get("enabled", True) is not False else (
                HookChain([m for m in members if m is not h]) or None)
    return HookChain([LoopGuardHook(), *members])


_MAX_TOOL_RESULT_CHARS = 50_000
#: Read-only tool calls of one round run at most this many at a time.
PARALLEL_TOOL_LIMIT = 8

#: argument names that name the file or folder a tool reads
_PATH_ARGS = ("path", "file", "file_path", "notebook_path", "worktree_path")
#: namespaces whose tools touch files (a read without a path reads the workspace)
_FILE_NAMESPACES = ("filesystem_", "search_", "code_", "project_", "git_",
                    "python_code_", "notebook_", "make_")


_EXEC_KINDS = ("run", "build")


def _batch_clash(kind: str, paths: list[str], other: str, other_paths: list[str]) -> bool:
    """Whether a call of *kind* may not join a batch holding one of *other*:
    writes and commands never share a batch (an edit then a build keeps its
    order), two builds neither, and a write not with a call on its file."""
    if kind in _EXEC_KINDS or other in _EXEC_KINDS:
        return "write" in (kind, other) or (kind == other == "build")
    return (kind == "write" or other == "write") and _paths_overlap(paths, other_paths)


def _paths_overlap(a: list[str], b: list[str]) -> bool:
    """True when a path of *a* is, holds or sits in a path of *b*.  ``*``
    overlaps everything; a relative path is matched against the end of an
    absolute one (tools resolve it in the workspace)."""
    def parts(p: str) -> list[str]:
        return [x for x in os.path.normpath(p).split(os.sep) if x not in ("", ".")]

    for x in a:
        for y in b:
            if x == "*" or y == "*":
                return True
            px, py = parts(x), parts(y)
            if not px or not py:
                return True  # the workspace itself
            if os.path.isabs(x) == os.path.isabs(y):
                n = min(len(px), len(py))
                if px[:n] == py[:n]:
                    return True
            else:
                rel, ab = (px, py) if not os.path.isabs(x) else (py, px)
                for i in range(len(ab)):  # rel's start sits somewhere in ab
                    tail = ab[i:]
                    n = min(len(rel), len(tail))
                    if tail[:n] == rel[:n] and (len(tail) <= len(rel) or n == len(rel)):
                        return True
    return False
_TOOL_RESULT_TRUNCATION_MSG = "\n...[truncated — result exceeded 50 KB]"

# Context budget warning threshold (emit event when usage exceeds this)
_CONTEXT_WARNING_RATIO = 0.70


def _estimate_tokens(messages: list[dict]) -> int:
    """Estimate token count using the model tokenizer (with char fallback).

    Prefers the accurate tokenizer from ``acai.utils.tokens`` when available.
    Falls back to conservative char/3.2 ratio otherwise.
    """
    try:
        from acai.utils.tokens import count_messages_tokens
        return count_messages_tokens(messages)
    except Exception:
        # Fallback: conservative char/3.2 (not 4, which underestimates code)
        total = 0
        for m in messages:
            c = m.get("content")
            if isinstance(c, str):
                total += len(c)
            elif isinstance(c, list):
                total += sum(len(p.get("text", "")) for p in c if isinstance(p, dict))
            for tc in m.get("tool_calls", []):
                fn = tc.get("function", {})
                total += len(fn.get("name", "")) + len(fn.get("arguments", ""))
        return int(total / 3.2)


_OVERFLOW_RE = re.compile(r"maximum context length is (\d+) tokens.*?(?:contains|requested) (\d+)",
                          re.S | re.I)


def context_overflow(event: dict) -> tuple[int, int] | None:
    """``(context_window, prompt_tokens)`` of an error event that says the
    prompt did not fit the model (vLLM / OpenAI wording), else None."""
    data = event.get("data") if isinstance(event, dict) else None
    text = data.get("message") or data.get("error") or "" if isinstance(data, dict) else str(data or "")
    m = _OVERFLOW_RE.search(str(text))
    return (int(m.group(1)), int(m.group(2))) if m else None


#: bounds of the real/estimated token ratio learned from the server's counts
_SCALE_MIN, _SCALE_MAX = 1.0, 3.0


def _shrink_largest(messages: list[dict], available: int) -> tuple[list[dict], bool]:
    """Last resort when few messages are too large (a folded ``<tool_history>``,
    a huge tool result): cut the middle out of the largest text contents until
    the estimate fits.  The first system message and the last message are kept
    whole while anything else can shrink."""
    est = _estimate_tokens(messages)
    if est <= available or available <= 0:
        return messages, False
    out = [dict(m) for m in messages]
    first_sys = 0 if out and out[0].get("role") == "system" else -1

    def size(i):
        c = out[i].get("content")
        return len(c) if isinstance(c, str) else 0

    changed = False
    for _ in range(40):
        if est <= available:
            break
        idx = [i for i in range(len(out)) if i not in (first_sys, len(out) - 1) and size(i) > 2000]
        if not idx:
            idx = [i for i in range(len(out)) if size(i) > 2000]
        if not idx:
            break
        i = max(idx, key=size)
        text = out[i]["content"]
        # chars to drop: the overshoot at ~3 chars a token, at least half the text
        cut = max(len(text) // 2, int((est - available) * 3.5))
        cut = min(cut, len(text) - 1000)
        keep = (len(text) - cut) // 2
        out[i]["content"] = (text[:keep] + f"\n...[{cut} chars cut to fit the context]...\n"
                             + text[len(text) - keep:])
        changed = True
        est = _estimate_tokens(out)
    if not changed:
        return messages, False
    log.warning("Context shrunk by cutting large messages: now ~%d tokens (budget %d)",
                est, available)
    return out, True


def enforce_context_limit(
    messages: list[dict],
    context_window: int,
    max_tokens: int,
    *,
    keep_recent: int = 10,
    scale: float = 1.0,
) -> tuple[list[dict], bool]:
    """Truncate messages to fit within the context budget.

    Returns ``(messages, was_truncated)``.  Keeps the system message(s)
    at the start and the last *keep_recent* messages.  Drops the middle
    and inserts a truncation marker.  *scale* is how many real prompt
    tokens one estimated token turned out to be (the tool definitions the
    worker adds, the chat template, the tokenizer): the budget shrinks by it.
    """
    if not messages or context_window <= 0:
        return messages, False

    available = int((context_window - max_tokens) * _HARD_LIMIT_RATIO / max(scale, 1.0))
    estimated = _estimate_tokens(messages)

    if estimated <= available:
        return messages, False

    # Identify system messages at the start (there may be more than one)
    system_end = 0
    for i, m in enumerate(messages):
        if m.get("role") == "system":
            system_end = i + 1
        else:
            break

    system_msgs = messages[:system_end]
    non_system = messages[system_end:]

    if len(non_system) <= keep_recent:
        return _shrink_largest(messages, available)

    recent = non_system[-keep_recent:]
    system_tokens = _estimate_tokens(system_msgs)
    recent_tokens = _estimate_tokens(recent)

    if system_tokens + recent_tokens >= available:
        # Even recent messages are too large — progressively trim
        while len(recent) > 2 and _estimate_tokens(system_msgs) + _estimate_tokens(recent) >= available:
            recent = recent[1:]

    truncated = system_msgs + [
        {"role": "system", "content": _TRUNCATION_MARKER},
    ] + recent
    truncated, _ = _shrink_largest(truncated, available)

    log.warning(
        "Context hard-truncated: ~%d tokens -> ~%d tokens "
        "(%d messages dropped, kept %d system + %d recent)",
        estimated, _estimate_tokens(truncated),
        len(non_system) - len(recent),
        len(system_msgs), len(recent),
    )
    return truncated, True


# ------------------------------------------------------------------
# Acc — pass-through stream accumulator
# ------------------------------------------------------------------


@dataclass
class CompletedAcc:
    """An already-finished response (e.g. from an upstream accumulate node).

    Quacks like a consumed :class:`Acc` for :meth:`TaskGraph.tool_loop`.
    """

    text: str = ""
    tool_calls: list = field(default_factory=list)
    reasoning: str = ""
    truncated: bool = False

@dataclass
class ToolCallOutcome:
    """Outcome of :meth:`TaskGraph.execute_tool_call` (filled in place)."""

    tool_name: str = ""
    args: dict = field(default_factory=dict)
    call_id: str = ""
    result: str = ""
    tool_msg: dict = field(default_factory=dict)
    #: "" (no hook decided), approved, denied, skipped
    decision: str = ""

    @property
    def is_error(self) -> bool:
        return self.result.startswith(("[Tool error]", "[Denied", "[Sub-agent error]"))


_AFFIRMATIVE = {"yes", "y", "approve", "approved", "allow", "allowed", "ok", "okay",
                "confirm", "confirmed", "true", "1", "go", "run"}


def is_affirmative(answer: Any) -> bool:
    """True when a user's answer to a confirm prompt means yes."""
    return str(answer or "").strip().lower().rstrip(".!") in _AFFIRMATIVE


def approval_element(tool_name: str, tool_args: dict, call_id: str = "",
                     question: str = "", options: list | None = None) -> dict:
    """The ``confirm`` widget asking the user to approve one tool call."""
    if not question:
        preview = json.dumps(tool_args, ensure_ascii=False)
        if len(preview) > 600:
            preview = preview[:600] + "…"
        question = f"Allow `{tool_name}` to run?\n\n{preview}"
    return {
        "type": "confirm",
        "id": f"approve-{call_id or tool_name}",
        "message": question,
        "tool": tool_name,
        "args": tool_args,
        "options": list(options) if options else [{"id": "yes", "label": "Approve"},
                                                  {"id": "no", "label": "Deny"}],
    }


def _unanswered_calls(messages: list[dict]) -> list[tuple[str, str]]:
    """``(id, name)`` of the last assistant message's tool calls without a result."""
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if m.get("role") == "assistant" and m.get("tool_calls"):
            answered = {r.get("tool_call_id") for r in messages[i + 1:] if r.get("role") == "tool"}
            return [(c.get("id", ""), (c.get("function") or {}).get("name", ""))
                    for c in m["tool_calls"] if c.get("id") and c.get("id") not in answered]
    return []


@dataclass
class ToolLoopResult:
    """Outcome of :meth:`TaskGraph.tool_loop` (filled in place)."""

    acc: "Acc | None" = None
    messages: list = field(default_factory=list)   # full message list after the loop
    added: list = field(default_factory=list)      # assistant tool_calls + tool messages appended
    rounds: int = 0
    limit_hit: bool = False
    error: bool = False
    #: the final reply was still cut by the output-token limit after the
    #: continuation turns (_MAX_CONTINUATIONS)
    truncated: bool = False

    @property
    def text(self) -> str:
        return self.acc.text if self.acc is not None else ""

_TEXT_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.S)
_XML_FUNC_RE = re.compile(r"<function=([\w.\-]+)>\s*(.*?)\s*(?:</function>|$)", re.S)
_XML_PARAM_RE = re.compile(r"<parameter=([\w.\-]+)>\n?(.*?)\n?</parameter>", re.S)


def _xml_value(raw: str):
    v = raw.strip("\n")
    t = v.strip()
    if t[:1] in "[{" or t in ("true", "false", "null") or re.fullmatch(r"-?\d+(\.\d+)?", t):
        try:
            return json.loads(t)
        except ValueError:
            pass
    return v


def recover_text_tool_calls(text: str) -> tuple[list[dict], str]:
    """Tool calls written in a reply's text (``<tool_call>`` blocks, in the
    Qwen XML form ``<function=name><parameter=p>v</parameter></function>`` or
    the Hermes JSON form ``{"name": ..., "arguments": {...}}``).  Returns the
    OpenAI-style calls and the text without them."""
    calls: list[dict] = []
    for i, m in enumerate(_TEXT_CALL_RE.finditer(text or "")):
        body = m.group(1)
        name, args = "", None
        fm = _XML_FUNC_RE.search(body)
        if fm:
            name = fm.group(1)
            args = {pm.group(1): _xml_value(pm.group(2))
                    for pm in _XML_PARAM_RE.finditer(fm.group(2))}
        else:
            try:
                obj = json.loads(body)
            except ValueError:
                obj = None
            if isinstance(obj, dict) and obj.get("name"):
                name = str(obj["name"])
                args = obj.get("arguments") or obj.get("parameters") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except ValueError:
                        args = {}
        if not name or not isinstance(args, dict):
            continue
        calls.append({"id": f"call_text_{i}", "type": "function",
                      "function": {"name": name, "arguments": json.dumps(args)}})
    if not calls:
        return [], text
    return calls, _TEXT_CALL_RE.sub("", text).strip()


class Acc:
    """Accumulate a stream of token/reasoning events so we can use the results.

    Wraps an async iterable of SSE event dicts.  Each event is yielded
    through unchanged while the text, reasoning, and tool-call fields
    are accumulated internally.

    Usage::

        acc = Acc(graph.dispatch(payload))
        async for event in acc:
            yield event        # forward to client

        # after iteration, accumulated results are available:
        print(acc.text)
        print(acc.reasoning)
        print(acc.tool_calls)
    """

    def __init__(self, stream: AsyncIterator[dict], on_tool_call: Any = None):
        self._stream = stream
        self.text: str = ""
        self.reasoning: str = ""
        self.tool_calls: list[dict] = []
        #: the reply was cut by the output-token limit (``truncated`` event)
        self.truncated: bool = False
        self._tc_buf: dict[int, dict] = {}
        #: called with each tool call once it is complete, while the model
        #: still writes the rest of its reply (TaskGraph.start_early)
        self._on_tool_call = on_tool_call
        self._announced: set[int] = set()

    async def __aiter__(self) -> AsyncIterator[dict]:
        async for event in self._stream:
            self._accumulate(event)
            yield event
        if not self.tool_calls and "<tool_call>" in self.text:
            # the model wrote its tool calls as text and the server's parser
            # missed them (Qwen4, lython 5a7009/1b8a3b 2026-12-28): the run
            # ended on a reply that was only calls.  Run them instead.
            calls, rest = recover_text_tool_calls(self.text)
            if calls:
                log.warning("recovered %d tool call(s) written as text", len(calls))
                self.tool_calls, self.text = calls, rest

    def _announce_before(self, idx: int) -> None:
        """Calls are streamed in index order: a new index completes the earlier ones."""
        if self._on_tool_call is None:
            return
        for i in sorted(self._tc_buf):
            if i < idx and i not in self._announced:
                self._announced.add(i)
                try:
                    self._on_tool_call(self._tc_buf[i])
                except Exception:  # an early start is only an optimization
                    log.exception("early tool start failed")

    def _accumulate(self, event: dict) -> None:
        etype = event.get("event_type", "")
        data = event.get("data", {})

        if etype == "token":
            self.text += data.get("token", "")

        elif etype == "reasoning":
            self.reasoning += data.get("token", "")

        elif etype == "truncated":
            self.truncated = True

        elif etype == "tool_call_delta":
            idx = data.get("index", 0)
            if idx not in self._tc_buf:
                self._announce_before(idx)
                self._tc_buf[idx] = {
                    "id": data.get("id", ""),
                    "type": "function",
                    "function": {"name": "", "arguments": ""},
                }
            entry = self._tc_buf[idx]
            if data.get("id"):
                entry["id"] = data["id"]
            if data.get("name"):
                entry["function"]["name"] = data["name"]
            if data.get("arguments"):
                entry["function"]["arguments"] += data["arguments"]
            self.tool_calls = [
                self._tc_buf[i] for i in sorted(self._tc_buf)
            ]


# ------------------------------------------------------------------
# TaskProxy — lightweight stand-in for a queue Task
# ------------------------------------------------------------------

@dataclass
class _TaskProxy:
    """Minimal task-like object accepted by ``resolve_task``."""
    id: str = ""
    kind: str = "converse"
    title: str = ""
    description: str = ""
    priority: int = 0
    project: str = ""
    agent: str = "default"
    gpu: int = 0
    parent_task: str = ""
    root_task: str = ""
    worktree: str = ""
    spec: str = ""
    spec_path: str = ""
    conversation: str = ""
    enable_thinking: bool | None = None
    prior_work: list = field(default_factory=list)


# ------------------------------------------------------------------
# TaskGraph
# ------------------------------------------------------------------

class TaskGraph:
    """Base class for multi-agent pipelines bound to a worker.

    Subclass and implement ``run()`` to define the agent flow.
    Use ``prepare()`` / ``dispatch()`` / ``_run_with_tools()`` as
    building blocks.  See ``acai.tasks`` for concrete implementations.
    """

    def __init__(
        self,
        worker: WorkerInfo,
        *,
        agent_store: AgentStore,
        chat: ChatStore,
        config: AcaiConfig,
        tracker: StreamTracker | None = None,
        projects: ProjectStore | None = None,
        tool_registry: Any = None,
        audit: AuditTrail | NullAuditTrail | None = None,
        stream_id: str = "",
        conversation: str = "",
        input_queue: Any = None,
        task_runner: Any = None,
    ):
        self.worker = worker
        self.agent_store = agent_store
        self.chat = chat
        self.config = config
        self.tracker = tracker
        self.projects = projects
        self.tool_registry = tool_registry
        self.audit = audit or NullAuditTrail()
        self.stream_id = stream_id
        self.conversation = conversation
        self.input_queue = input_queue
        self.task_runner = task_runner
        self._ui_elements: list[dict] = []  # legacy — kept for done event compatibility
        self._allowed_tools: set[str] | None = None
        self._last_work: dict | None = None
        self._agent_uses_sandbox: bool = False
        self._agent_scope: str = "global"
        self._scope_context: dict = {}
        self._workflow_dir: str | None = None
        self._last_agent_dir: str | None = None
        #: Hooks of the last prepared agent (``AgentDef.hooks``), used by tool_loop.
        self._agent_hooks: LoopHooks | None = None
        #: tools started while the model still streams: call id -> (name, args, task)
        self._early: dict[str, tuple[str, str, asyncio.Task]] = {}
        #: (hooks, hook context) consulted before an early start; None: no early starts
        self._early_hooks: tuple | None = None
        #: the running workflow's Event handlers (:mod:`acai.tasks.events`) and
        #: their tool / llm hook, added to every agent loop and tool call
        self._events: Any = None
        self._event_hook: LoopHooks | None = None
        self._git_result: dict | None = None
        #: Token / cost totals of this graph's LLM calls (for status footers, budgets).
        self.usage: dict = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
        #: Answers given while the run was parked, by question id (``"*"``: the
        #: next question); :meth:`ask_user` uses them instead of asking.
        self.preset_answers: dict[str, str] = {}
        #: ``(request_id, ui_element)`` while waiting on a question the run can
        #: park on: a client that disconnects then leaves it on the Approvals page.
        self.waiting_on: tuple[str, dict] | None = None

    @classmethod
    def from_work(
        cls,
        worker: WorkerInfo,
        work: dict,
        **kwargs,
    ) -> TaskGraph:
        """Create a TaskGraph from a worker and a work dict."""
        kwargs.setdefault("conversation", work.get("conversation", ""))
        kwargs.setdefault("stream_id", work.get("stream_id", ""))
        instance = cls(worker, **kwargs)
        if work.get("workflow_dir"):
            instance._workflow_dir = work["workflow_dir"]
        return instance

    # ------------------------------------------------------------------
    # Agent helpers
    # ------------------------------------------------------------------

    def agent(self, name: str) -> AgentDef | None:
        """Fetch an agent definition by name.

        When ``_workflow_dir`` is set, agents bundled inside the
        workflow's ``agents/`` directory take precedence over globally
        registered agents.
        """
        if self._workflow_dir:
            import os
            wf_agent_dir = os.path.join(self._workflow_dir, "agents", name)
            if os.path.isfile(os.path.join(wf_agent_dir, "definition.json")):
                local = self.agent_store._load_from(wf_agent_dir, builtin=False)
                if local is not None:
                    self._last_agent_dir = wf_agent_dir
                    return local
        self._last_agent_dir = None
        return self.agent_store.get(name)

    def _resolve_tools(self, agent_def: AgentDef) -> tuple[list[dict] | None, str]:
        """Resolve MCP tool schemas and a human-readable summary."""
        if not agent_def.tools or self.tool_registry is None:
            return None, ""

        allowed_perms = set(agent_def.tool_permissions) if agent_def.tool_permissions else None
        allowed_res = set(agent_def.resource_permissions) if agent_def.resource_permissions else None
        tool_defs = self.tool_registry.mcp_definitions(
            namespaces=agent_def.tools,
            allowed_permissions=allowed_perms,
            allowed_resources=allowed_res,
        )
        # An entry may also name one tool exactly (e.g. "shell_bash").
        have = {td.get("function", {}).get("name") for td in tool_defs}
        wanted = set(agent_def.tools) - have
        if wanted:
            tool_defs = list(tool_defs) + [
                td for td in self.tool_registry.mcp_definitions(
                    namespaces=None, allowed_permissions=allowed_perms,
                    allowed_resources=allowed_res,
                )
                if td.get("function", {}).get("name") in wanted
            ]
        # tools the run must not have (a tracker branch role: ACAI does git itself)
        excluded = set((getattr(self, "_last_work", None) or {}).get("exclude_tools") or ())
        if excluded:
            tool_defs = [td for td in tool_defs
                         if td.get("function", {}).get("name") not in excluded]
        if not tool_defs:
            self._allowed_tools = set()
            self.audit.offer(agent_def.name, ())
            return None, ""

        self._allowed_tools = {
            td["function"]["name"]
            for td in tool_defs
            if "function" in td and "name" in td["function"]
        }
        self.audit.offer(agent_def.name, self._allowed_tools)

        lines: list[str] = []
        for td in tool_defs:
            fn = td.get("function", {})
            params = fn.get("parameters", {}).get("properties", {})
            lines.append(f"- **{fn.get('name', '')}**: {fn.get('description', '')}")
            for k, v in params.items():
                lines.append(f"  - {k}: {v.get('description', v.get('type', ''))}")

        return tool_defs, "\n".join(lines)

    # ------------------------------------------------------------------
    # Model routing
    # ------------------------------------------------------------------

    def _route_model(self, agent_def: AgentDef, work: dict):
        """Use ModelRouter to pick a model from the agent's model set.

        Returns ``(ProviderConfig, ModelConfig, ModelSetEntry)`` or ``None``.
        """
        from acai.provider.router import ModelRouter

        set_name = work.get("model_set") or agent_def.model_set or ""
        complexity = work.get("complexity") or agent_def.complexity or "medium"

        model_set = (
            self.config.get_model_set(set_name) if set_name
            else self.config.default_model_set()
        )
        if model_set is None:
            return None

        remaining_budget = None
        if self.conversation:
            meta = self.chat.get_meta(self.conversation)
            if meta:
                budget = float(meta.get("budget", 0))
                if budget > 0:
                    remaining_budget = max(0.0, budget - float(meta.get("spent", 0)))

        router = ModelRouter(self.config.providers)
        return router.select(model_set, complexity=complexity, remaining_budget=remaining_budget)

    def _record_usage(self, payload: dict, done_data: dict, token_count: int) -> None:
        """Add one finished LLM call to :attr:`usage`."""
        try:
            inp = int(done_data.get("input_tokens") or done_data.get("prompt_tokens") or 0)
        except (TypeError, ValueError):
            inp = 0
        try:
            out = int(done_data.get("output_tokens") or 0) or token_count
        except (TypeError, ValueError):
            out = token_count
        self.usage["calls"] += 1
        est = _estimate_tokens(payload.get("messages", []))
        self.usage["input_tokens"] += inp or est
        if inp and est > 2000:
            # how far off the estimate is (tool definitions, template, tokenizer):
            # the next trims use it; a small prompt says little about a big one
            self._token_scale = min(_SCALE_MAX, max(_SCALE_MIN, inp / est))
        self.usage["output_tokens"] += out
        try:
            self._record_llm_health(payload, done_data, inp or est, out)
        except Exception:
            log.debug("run health llm call failed", exc_info=True)

    def _record_llm_health(self, payload: dict, done_data: dict, prompt: int, out: int) -> None:
        """The Run health page's context / cache numbers of one LLM call: the
        prompt size, what the server's prefix cache served (when it says) and
        how much of the prompt was the previous call's prompt of the same agent
        (a cache could have served it: a low share means the prompt changed
        upstream, a high share with few cached tokens means the cache lost it)."""
        import hashlib
        msgs = payload.get("messages") or []
        keys, sizes = [], []
        for m in msgs:
            text = json.dumps(m, sort_keys=True, default=str)
            keys.append(hashlib.blake2b(text.encode("utf-8", "replace"), digest_size=8).digest())
            sizes.append(len(text))
        tools_key = hashlib.blake2b(json.dumps(payload.get("tools") or [], sort_keys=True,
                                               default=str).encode("utf-8", "replace"),
                                    digest_size=8).digest()
        prev = getattr(self, "_llm_prompts", None)
        if prev is None:
            prev = self._llm_prompts = {}
        agent = str(payload.get("agent") or "")
        before = prev.get(agent)
        shared = 0
        if before and before[0] == tools_key:
            for a, b in zip(before[1], keys):
                if a != b:
                    break
                shared += 1
        prev[agent] = (tools_key, keys)
        total = sum(sizes) or 1
        reused = int(prompt * sum(sizes[:shared]) / total) if shared else 0
        cached = done_data.get("cached_tokens")
        cached = int(cached) if isinstance(cached, (int, float)) else None
        self.audit.llm_call(agent, prompt=int(prompt), cached=cached, reused=reused,
                            output=int(out))

    def _record_cost(self, payload: dict, done_data: dict) -> None:
        """Record the cost of a completed LLM call against the session budget."""
        entry_info = payload.get("_routed_entry")
        if not entry_info:
            return

        output_tokens = done_data.get("output_tokens", 0)
        input_tokens = _estimate_tokens(payload.get("messages", []))

        price_input = entry_info.get("price_input", 0.0)
        price_output = entry_info.get("price_output", 0.0)
        cost = (
            (input_tokens * price_input) / 1_000_000
            + (output_tokens * price_output) / 1_000_000
        )
        if cost > 0:
            self.usage["cost_usd"] += cost
        if cost > 0 and self.conversation:
            self.chat.record_spend(self.conversation, cost)
            self.audit.record(
                "dispatch.cost", phase="dispatch",
                cost_usd=round(cost, 8),
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                provider=entry_info.get("provider", ""),
                model=entry_info.get("model", ""),
            )

    # ------------------------------------------------------------------
    # prepare — render an agent template into an LLM payload
    # ------------------------------------------------------------------

    def prepare(self, agent_name: str, work: dict, **kwargs) -> dict:
        """Prepare work using an agent — render its Jinja2 template.

        Returns a hydrated payload dict ready for ``dispatch()``.

        Extra keyword arguments:

        * ``extra_context`` — dict of additional variables passed to the
          Jinja2 template via :func:`hydrate_task`.
        * ``messages`` — conversation history to render instead of the stored
          conversation (e.g. the output of a *Compress Context* node).
        """
        from acai.orchestrator.agent_store import fold_tool_history, hydrate_task, resolve_task

        with self.audit.span("prepare", phase="prepare", agent=agent_name):
            self._last_work = work
            agent_def = self.agent(agent_name) or self.agent("default")
            tool_defs, tools_desc = self._resolve_tools(agent_def)

            self._agent_uses_sandbox = bool(
                agent_def and agent_def.uses_sandbox
            )
            # a task run may raise the agent's cap (workflow role max_iterations)
            self._agent_max_iterations = (
                int((work or {}).get("max_iterations") or 0)
                or getattr(agent_def, "max_iterations", 0) or _MAX_TOOL_ROUNDS
            )

            self._agent_scope = (agent_def.scope if agent_def else "global") or "global"
            self._scope_context = self._build_scope_context(work, kwargs)

            task_proxy = _TaskProxy(
                id=work.get("task_id", ""),
                kind=work.get("kind", "converse"),
                title=work.get("title", ""),
                description=work.get("description", ""),
                worktree=work.get("worktree", ""),
                project=work.get("project", ""),
                agent=agent_name,
                spec_path=work.get("spec_path", ""),
                conversation=self.conversation,
                enable_thinking=work.get("enable_thinking"),
                prior_work=work.get("prior_work", []),
            )
            resolved = resolve_task(task_proxy, self.config, self.chat, self.projects)
            if kwargs.get("messages") is not None:
                resolved["messages"] = fold_tool_history(
                    [m for m in kwargs["messages"] if isinstance(m, dict)])

            extra_context = kwargs.get("extra_context") or work.get("extra_context")

            wf_template_src = None
            if self._last_agent_dir:
                import os
                tpl_path = os.path.join(self._last_agent_dir, agent_def.system_template)
                if os.path.isfile(tpl_path):
                    with open(tpl_path) as _f:
                        wf_template_src = _f.read()
            self._last_template_src = wf_template_src

            messages = hydrate_task(
                agent_def,
                self.agent_store,
                resolved,
                tools_description=tools_desc,
                extra_context=extra_context,
                template_src=wf_template_src,
            )

            # -- Enforce context limit to prevent OOM -----------------
            active_prov = self.config.active_provider()
            ctx_window = active_prov.context_window or 128000
            max_out = active_prov.max_tokens or 4096
            messages, was_truncated = enforce_context_limit(
                messages, ctx_window, max_out,
            )
            if was_truncated:
                self.audit.record(
                    "context.truncated", phase="prepare",
                    context_window=ctx_window,
                    estimated_tokens=_estimate_tokens(messages),
                )

            # Store context budget info for downstream use
            self._context_window = ctx_window
            self._max_output_tokens = max_out
            # ---------------------------------------------------------

            provider_info = work.get("provider_override")

            # -- Model routing via model sets --------------------------
            routed_entry = None
            if not provider_info and agent_def and self.config.model_sets:
                routed_entry = self._route_model(agent_def, work)
                if routed_entry is not None:
                    prov_cfg, model_cfg, entry = routed_entry
                    provider_info = {"name": prov_cfg.name, "model": model_cfg.slug}
                    routed_entry = entry
            # ---------------------------------------------------------

            if agent_def:
                override_name = (
                    provider_info.get("name")
                    if isinstance(provider_info, dict) else None
                )
                effective_provider = (
                    override_name
                    or work.get("provider")
                    or self.config.active_provider().name
                )
                if not agent_def.is_provider_allowed(effective_provider):
                    raise ValueError(
                        f"Agent '{agent_name}' is not allowed to run on "
                        f"provider '{effective_provider}'"
                    )

            payload: dict = {
                "task_id": work.get("task_id", ""),
                "kind": "llm_complete",
                "messages": messages,
                "conversation": self.conversation,
                "agent": agent_name,
            }
            if tool_defs:
                payload["tools"] = tool_defs
            if agent_def:
                payload["compressor"] = agent_def.compressor

            if provider_info:
                payload["provider"] = provider_info

            if routed_entry is not None:
                payload["_routed_entry"] = {
                    "provider": routed_entry.provider,
                    "model": routed_entry.model,
                    "price_input": routed_entry.price_input,
                    "price_output": routed_entry.price_output,
                }

            if task_proxy.enable_thinking is not None:
                payload["enable_thinking"] = task_proxy.enable_thinking

            # Model options (sampling / grammar / LoRA): agent model_overrides,
            # then options passed by the caller (workflow option nodes).
            from acai.provider.sampling import merge_sampling

            sampling = merge_sampling(
                agent_def.model_overrides if agent_def else None,
                kwargs.get("options"),
            )
            if sampling:
                payload["sampling"] = sampling
                if sampling.get("grammar") and tool_defs:
                    self.audit.record("options.grammar_with_tools", phase="prepare",
                                      agent=agent_name)
                    log.warning("agent %s has a grammar and tools: the grammar may "
                                "block tool calls", agent_name)

            hook_specs = list(getattr(agent_def, "hooks", None) or []) if agent_def else []
            if agent_def and agent_def.approval_required and not any(
                    (h == "approval" or (isinstance(h, dict) and h.get("name") == "approval"))
                    for h in hook_specs):
                hook_specs.append("approval")
            self._agent_hooks = build_chain(hook_specs) if hook_specs else None

            self._record_run_meta(agent_name, agent_def, messages, provider_info, work)

        return payload

    def _record_run_meta(self, agent_name, agent_def, messages, provider_info, work) -> None:
        """Attach provider/model/prompt-version metadata to the audit trail.

        Lets the self-improvement loop group traces by (model, agent,
        prompt version).  Never raises.
        """
        try:
            import hashlib

            prov = self.config.active_provider()
            prov_name = getattr(prov, "name", "")
            model = ""
            if isinstance(provider_info, dict):
                prov_name = provider_info.get("name") or prov_name
                model = provider_info.get("model") or ""
            if not model:
                models = getattr(prov, "models", None) or []
                if models:
                    model = getattr(models[0], "slug", "") or getattr(models[0], "name", "")
            # Version = agent definition + template source (not the rendered
            # prompt, which varies with retrieved context).
            try:
                from dataclasses import asdict
                tpl = getattr(self, "_last_template_src", None)  # workflow-local agent
                if tpl is None:
                    tpl = self.agent_store.read_template(agent_def.name) if agent_def else ""
                system_text = json.dumps(asdict(agent_def), sort_keys=True, default=str) + (tpl or "")
            except Exception:
                system_text = "\n".join(
                    str(m.get("content", "")) for m in messages
                    if isinstance(m, dict) and m.get("role") == "system"
                )
            self.audit.set_meta(
                agent=agent_name,
                provider=prov_name,
                model=model,
                project=work.get("project", ""),
                graph=type(self).__name__,
                prompt_hash=hashlib.sha1(system_text.encode()).hexdigest()[:12],
                max_iterations=getattr(self, "_agent_max_iterations", None),
            )
        except Exception:
            log.debug("could not record run metadata", exc_info=True)

    # ------------------------------------------------------------------
    # dispatch — stream a payload through the worker
    # ------------------------------------------------------------------

    async def dispatch(
        self,
        payload: dict,
        *,
        stream_mode: str = "token",
    ) -> AsyncIterator[dict]:
        """Send a payload to the worker and yield SSE event dicts.

        Each yielded dict has ``event_type`` and ``data`` keys.
        The terminal ``done`` event from the worker is consumed but
        **not** yielded — use ``run()`` for graph-level completion.
        """
        import time as _time
        import aiohttp
        from acai.orchestrator.iterator import AsyncSSEIterator

        url = f"{self.worker.url}/llm/complete"

        self.audit.save_payload(f"prepare-{payload.get('agent', 'unknown')}", payload)

        _dispatch_t0 = _time.monotonic()
        _first_token_t: float | None = None
        _last_token_t: float | None = None
        _token_count = 0

        async with self.audit.aspan(
            "dispatch", phase="dispatch",
            worker=self.worker.url, stream_mode=stream_mode,
            agent=payload.get("agent", ""),
        ):
            try:
                async for event in AsyncSSEIterator(url, json=payload):
                    etype = event.event
                    try:
                        edata = event.json()
                    except (json.JSONDecodeError, ValueError):
                        edata = {}

                    if etype in ("token", "reasoning"):
                        _token_count += 1
                        now = _time.monotonic()
                        if _first_token_t is None:
                            _first_token_t = now
                        _last_token_t = now

                    if etype == "done":
                        try:
                            _end = _time.monotonic()
                            _ft = _first_token_t if _first_token_t is not None else _end
                            self.audit.llm_time(str(payload.get("agent", "")),
                                                first_token=_ft - _dispatch_t0,
                                                generating=_end - _ft)
                        except Exception:
                            log.debug("run health llm time failed", exc_info=True)
                        if _token_count > 0:
                            ttft = round((_first_token_t - _dispatch_t0) * 1000, 2)
                            gen = round((_last_token_t - _dispatch_t0) * 1000, 2)
                            itl = round(
                                gen / max(_token_count - 1, 1), 2,
                            )
                            self.audit.record(
                                "dispatch.tokens", phase="dispatch",
                                ttft_ms=ttft,
                                token_count=_token_count,
                                itl_ms=itl,
                                generation_ms=gen,
                            )
                        self._record_usage(payload, edata, _token_count)
                        self._record_cost(payload, edata)
                        if edata.get("finish_reason") == "length":
                            # cut by the output-token limit: the reply is
                            # incomplete (the tool loop asks to continue)
                            ev = {"event_type": "truncated", "data": {
                                "finish_reason": "length",
                                "max_tokens": payload.get("max_tokens"),
                            }}
                            self.audit.record("dispatch.truncated", phase="dispatch",
                                              agent=payload.get("agent", ""))
                            if self.tracker and self.stream_id and stream_mode != "silent":
                                self.tracker.push(self.stream_id, ev)
                            yield ev
                        return

                    if etype == "token" and stream_mode == "reasoning":
                        ev = {"event_type": "reasoning", "data": edata}
                    else:
                        ev = {"event_type": etype, "data": edata}

                    if self.tracker and self.stream_id and stream_mode != "silent":
                        self.tracker.push(self.stream_id, ev)

                    yield ev

                    if etype == "error":
                        return

            except aiohttp.ClientError as exc:
                log.error("dispatch worker error: %s", exc)
                ev = {"event_type": "error", "data": {
                    "message": f"Worker connection error: {exc}",
                    "traceback": _tb.format_exc(),
                }}
                if self.tracker and self.stream_id:
                    self.tracker.push(self.stream_id, ev)
                yield ev
            except Exception as exc:
                log.exception("dispatch error")
                ev = {"event_type": "error", "data": {
                    "message": f"{type(exc).__name__}: {exc}",
                    "traceback": _tb.format_exc(),
                }}
                if self.tracker and self.stream_id:
                    self.tracker.push(self.stream_id, ev)
                yield ev

    # ------------------------------------------------------------------
    # dispatch_tool — single tool call via the worker
    # ------------------------------------------------------------------

    def _resolve_tool_name(self, name: str) -> str:
        """Try to fix common LLM tool-name mistakes against the allowed set."""
        if self._allowed_tools is None or name in self._allowed_tools:
            return name
        # Bare function name without namespace (e.g. "read_file" -> "filesystem_read_file")
        for allowed in self._allowed_tools:
            if allowed.endswith(f"_{name}"):
                log.info("resolved tool alias %s -> %s", name, allowed)
                return allowed
        # Wrong namespace prefix — match on full function part after first underscore
        # (e.g. "filesystem_search_grep" -> "search_grep" where func="search_grep")
        if "_" in name:
            func_part = name.split("_", 1)[1]
            for allowed in self._allowed_tools:
                if "_" in allowed and allowed.split("_", 1)[1] == func_part:
                    log.info("resolved tool alias %s -> %s", name, allowed)
                    return allowed
        # Singular/plural mismatch (e.g. "task_create" -> "tasks_create")
        for allowed in self._allowed_tools:
            a_parts = allowed.split("_", 1)
            n_parts = name.split("_", 1)
            if len(a_parts) == 2 and len(n_parts) == 2 and a_parts[1] == n_parts[1]:
                if a_parts[0].rstrip("s") == n_parts[0].rstrip("s"):
                    log.info("resolved tool alias %s -> %s", name, allowed)
                    return allowed
        # Case, dots and dashes (e.g. "Filesystem.read-file").  No fuzzy spelling
        # match: it could turn a forbidden tool into a different, allowed one.
        norm = {re.sub(r"[^a-z0-9]+", "_", a.lower()): a for a in self._allowed_tools}
        key = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
        if key in norm:
            log.info("resolved tool alias %s -> %s", name, norm[key])
            return norm[key]
        return name

    async def dispatch_tool(self, tool_name: str, args: dict, *,
                            enforce_agent_tools: bool = True,
                            sandbox: bool | None = None) -> str:
        """Dispatch a tool call to the worker and return the result text.

        The worker handles sandbox proxying internally — the
        orchestrator always sends every tool call to the same worker
        endpoint.  Sandbox configuration is passed inside the
        ``context`` dict so the worker can start a sandbox lazily.

        The ``project_path`` is included in context so the sandbox
        proxy can scope each sandbox to a single project.

        ``enforce_agent_tools=False`` skips the agent's tool allow-list (for
        tools a workflow author placed explicitly, e.g. the *Shell* node);
        ``sandbox`` overrides the agent's sandbox flag.
        """
        from acai.tasks import tool_output

        if tool_name == tool_output.TOOL_NAME:
            # saved long results (ToolOutputHook): answered here, never by a worker
            return tool_output.read(self.config.workspace, args.get("id", ""),
                                    args.get("offset", 0), args.get("limit", 8000))

        if enforce_agent_tools:
            tool_name = self._resolve_tool_name(tool_name)

        if (enforce_agent_tools and self._allowed_tools is not None
                and tool_name not in self._allowed_tools):
            log.warning("blocked disallowed tool call: %s", tool_name)
            return (
                f"[Tool error] Tool '{tool_name}' is not permitted for this agent. "
                "Check the agent's tool namespaces and permissions."
            )

        scope_err = self._check_scope(tool_name, args)
        if scope_err:
            return scope_err

        from acai.orchestrator import mcp_client

        mcp = mcp_client.clients()
        if mcp is not None and mcp.handles(tool_name):
            # tools of external MCP servers run here (see orchestrator/mcp_client.py)
            return await mcp.call(tool_name, args)

        from acai.orchestrator.dispatcher import dispatch_tool

        base_url = self.worker.url.rsplit("/worker", 1)[0]
        ctx: dict = {
            "conversation": self.conversation,
            "orchestrator_url": self.config.worker.orchestrator_url,
            "workspace": self.config.workspace,
        }
        if self._last_work and self._last_work.get("project"):
            ctx["project"] = self._last_work["project"]
            overrides = self._project_sandbox(self._last_work["project"])
            if overrides:
                ctx["sandbox"] = overrides
        ticket = (self._last_work or {}).get("ticket") or {}
        if ticket.get("id"):
            # the ticket this run works (tracker_file_ticket links what it files to it)
            ctx["ticket"], ctx["role"] = ticket["id"], ticket.get("role", "")
        if self._agent_uses_sandbox if sandbox is None else sandbox:
            ctx["uses_sandbox"] = True

        project_path = self._resolve_project_path()
        if project_path:
            ctx["project_path"] = project_path

        result = await dispatch_tool(base_url, tool_name, args, context=ctx)
        if result.error:
            return f"[Tool error] {result.error}"
        return result.text or ""

    def _project_sandbox(self, name: str) -> dict:
        """The project's sandbox overrides (``Project.sandbox``), or ``{}``."""
        projects = getattr(self, "projects", None)
        if projects is None or not name:
            return {}
        try:
            proj = projects.get(name)
        except Exception:  # noqa: BLE001 - a broken definition must not fail the tool call
            log.warning("could not read project %s", name, exc_info=True)
            return {}
        sb = getattr(proj, "sandbox", None) if proj is not None else None
        out = dict(sb) if isinstance(sb, dict) else {}
        if proj is not None and getattr(proj, "clang_format", False):
            # the file tools in the sandbox format what they write (acai.tools._lib.tidy)
            binary = self._clang_format_bin()
            if binary:
                out["env"] = {**(out.get("env") or {}), "ACAI_CLANG_FORMAT": binary}
            else:
                log.warning("project %s formats with clang-format, but no clang-format binary "
                            "is in %s/tools/bin or on PATH", name, self.config.workspace)
        return out

    def _clang_format_bin(self) -> str:
        """clang-format for the sandbox: ``<workspace>/tools/bin/clang-format`` (the
        tools directory is mounted at the same path), else the one on PATH."""
        import shutil
        cand = os.path.join(self.config.workspace or "", "tools", "bin", "clang-format")
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
        return shutil.which("clang-format") or ""

    def _resolve_project_path(self) -> str:
        """Resolve the working directory path from the work dict.

        Prefers ``worktree`` (task clone / worktree) so the sandbox
        mounts the right directory.  Falls back to the project's
        canonical path.
        """
        if self._last_work is None:
            return ""
        wt = self._last_work.get("worktree", "")
        if wt:
            return wt
        project_name = self._last_work.get("project", "")
        if not project_name:
            return ""
        if self.projects is not None:
            proj = self.projects.get(project_name)
            if proj is not None and proj.path:
                return proj.path
        return ""

    def _build_scope_context(self, work: dict, kwargs: dict) -> dict:
        """Extract scope-binding identifiers from the work context.

        When the agent has ``scope="project"``, this dict is used by
        ``dispatch_tool`` to validate that tool arguments stay within
        the current execution boundary.
        """
        import os

        ctx: dict = {}

        wf_dir = work.get("workflow_dir", "")
        if wf_dir:
            ctx["workflow_id"] = os.path.basename(wf_dir)

        extra = kwargs.get("extra_context") or work.get("extra_context") or {}
        if isinstance(extra, dict) and "workflow_id" in extra:
            ctx["workflow_id"] = extra["workflow_id"]

        if "workflow_id" in work:
            ctx["workflow_id"] = work["workflow_id"]

        project = work.get("project", "")
        if project:
            ctx["project"] = project

        return ctx

    def _check_scope(self, tool_name: str, args: dict) -> str:
        """Validate tool arguments against the agent's scope context.

        Returns an error string if the call is blocked, empty string
        otherwise.
        """
        if self._agent_scope != "project" or not self._scope_context:
            return ""
        if self.tool_registry is None:
            return ""
        td = self.tool_registry.get(tool_name)
        if td is None or not td.scope_key:
            return ""

        expected = self._scope_context.get(td.scope_key)
        if not expected:
            return ""

        actual = args.get(td.scope_key)
        if actual and actual != expected:
            log.warning(
                "scope violation: %s expected %s=%s, got %s",
                tool_name, td.scope_key, expected, actual,
            )
            return (
                f"[Scope error] Tool '{tool_name}' is scoped to the current project. "
                f"Expected {td.scope_key}='{expected}', got '{actual}'."
            )
        return ""

    # ------------------------------------------------------------------
    # Helpers shared by all graph subclasses
    # ------------------------------------------------------------------

    def _error_event(self, message: str, tb: str = "") -> dict:
        """Build an error event dict and push it to the tracker."""
        ev = {"event_type": "error", "data": {
            "message": message,
            **({"traceback": tb} if tb else {}),
        }}
        if self.tracker and self.stream_id:
            self.tracker.push(self.stream_id, ev)
        return ev

    async def _finalize_git(self, work: dict, *, message: str = "",
                            push: bool = True) -> dict | None:
        """Auto-commit (and push, unless *push* is false) when the task has a
        worktree.  *message* replaces the default ``<title>\n\nTask: <id>``.

        Returns a summary dict on success, ``None`` when skipped.
        Errors are logged but never propagated — git failures must
        not break the agent response stream.
        """
        import subprocess

        wt = work.get("worktree", "") if work else ""
        if not wt:
            return None
        if not message and (work or {}).get("ticket"):
            # a tracker ticket run: the server commits once the run is over,
            # with the agent's summary as the message (acai.tracker.branchwork)
            return None

        try:
            status = subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=wt, capture_output=True, text=True, timeout=15,
            )
            if status.returncode != 0 or not status.stdout.strip():
                return None

            subprocess.run(
                ["git", "add", "-A"],
                cwd=wt, capture_output=True, text=True, check=True, timeout=15,
            )

            title = work.get("title", "agent work")
            task_id = work.get("task_id", "")
            msg = message or (f"{title}\n\nTask: {task_id}" if task_id else title)

            commit = subprocess.run(
                ["git", "commit", "-m", msg],
                cwd=wt, capture_output=True, text=True, timeout=30,
            )
            if commit.returncode != 0:
                if "nothing to commit" in (commit.stdout + commit.stderr):
                    return None
                log.warning("git commit failed: %s", commit.stderr.strip())
                return None

            branch = subprocess.run(
                ["git", "branch", "--show-current"],
                cwd=wt, capture_output=True, text=True, timeout=5,
            )
            branch_name = branch.stdout.strip()
            head = subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=wt, capture_output=True, text=True, timeout=5,
            ).stdout.strip()

            pushed = False
            if push:
                pushed_run = subprocess.run(
                    ["git", "push", "-u", "origin", branch_name],
                    cwd=wt, capture_output=True, text=True, timeout=60,
                )
                pushed = pushed_run.returncode == 0
                if not pushed:
                    log.warning("git push failed: %s", pushed_run.stderr.strip())

            result = {
                "committed": True,
                "branch": branch_name,
                "commit": head,
                "pushed": pushed,
            }
            self.audit.record("git.finalize", phase="finalize", **result)
            return result

        except Exception:
            log.exception("_finalize_git failed for worktree %s", wt)
            return None

    def _done_event(self, git_result: dict | None = None) -> dict:
        """Build a done event and push it to the tracker."""
        data: dict = {}
        if git_result:
            data["git"] = git_result
        if self._ui_elements:
            data["ui_elements"] = self._ui_elements
            self._ui_elements = []
        ev: dict = {"event_type": "done", "data": data}
        if self.tracker and self.stream_id:
            self.tracker.push(self.stream_id, ev)
        return ev

    def _save_response(self, acc: Acc) -> None:
        """Persist the final assistant response to chat."""
        if acc.text and self.conversation:
            msg: dict = {"role": "assistant", "content": acc.text}
            if acc.reasoning:
                msg["reasoning"] = acc.reasoning
            if getattr(self.audit, "request_id", ""):
                msg["audit_id"] = self.audit.request_id  # for UI feedback
            try:
                self.chat.append(self.conversation, msg)
            except Exception:
                log.exception("Failed to save response to chat %s", self.conversation)

        self.audit.record(
            "response.saved", phase="response",
            text_length=len(acc.text),
            reasoning_length=len(acc.reasoning),
        )
        self.audit.save_payload("response", {
            "text": acc.text,
            "reasoning": acc.reasoning,
        })

    # ------------------------------------------------------------------
    # Checkpoint resume
    # ------------------------------------------------------------------

    def _has_checkpoint(self) -> bool:
        """Return True if a pending checkpoint exists for this conversation."""
        if not self.conversation or not self.chat:
            return False
        return self.chat.load_checkpoint(self.conversation) is not None

    async def _resume_from_checkpoint(self, work: dict | None = None) -> AsyncIterator[dict]:
        """Resume the tool loop from a checkpoint, handling pending interactions.

        Yields SSE events.  After iteration, ``self._last_acc`` is set.
        If there's a pending_interaction, re-emits the widget, waits for
        the user's answer, appends the tool_result, then continues the loop.

        *work* is the run's work dict: ``prepare()`` is skipped on resume, and
        without it the tool calls lost the task clone (``project_path``) and
        ran in the workspace instead (lython 0522a526, 2026-12-28).
        """
        if not self.conversation or not self.chat:
            return
        if work is not None and self._last_work is None:
            self._last_work = work
            agent_def = self.agent(work.get("agent") or "default") or self.agent("default")
            # prepare() sets this too: without it a resumed run's tools ran on the host, outside
            # any sandbox and its memory cap (builds took the Spark to 108 GiB, 2026-12-29)
            self._agent_uses_sandbox = bool(agent_def and agent_def.uses_sandbox)
            if not getattr(self, "_agent_max_iterations", None):
                self._agent_max_iterations = (
                    int(work.get("max_iterations") or 0)
                    or getattr(agent_def, "max_iterations", 0) or _MAX_TOOL_ROUNDS)
            if not getattr(self, "_scope_context", None):
                try:
                    self._scope_context = self._build_scope_context(work, {})
                except Exception:
                    log.exception("resume: scope context")
        cp = self.chat.load_checkpoint(self.conversation)
        if not cp or not isinstance(cp, dict) or "payload" not in cp:
            return

        log.info(
            "Resuming tool loop from checkpoint (round %d) for %s",
            cp.get("tool_round", 0), self.conversation,
        )

        payload = cp["payload"]
        pending = cp.get("pending_interaction")

        from acai.orchestrator.approvals import can_park

        answered = isinstance(pending, dict) and "answer" in pending
        if pending and (self.input_queue or answered or can_park(self.conversation)):
            tool_name = pending["tool_name"]
            tool_args = pending["tool_args"]
            call_id = pending.get("call_id", "")

            ui_element = pending.get("ui_element")
            if not isinstance(ui_element, dict):
                # Reconstruct the UI element from saved tool_args (no need to re-call the tool)
                try:
                    options_raw = tool_args.get("options", "[]")
                    parsed_options = (json.loads(options_raw) if isinstance(options_raw, str)
                                      else options_raw)
                except (json.JSONDecodeError, TypeError):
                    parsed_options = []

                ui_element = {
                    "type": "ask",
                    "question": tool_args.get("question", ""),
                    "options": parsed_options,
                    "allow_free_text": tool_args.get("allow_free_text", True),
                    "select_mode": tool_args.get("select_mode", "single"),
                    "context": tool_args.get("context", ""),
                }
                if tool_args.get("question_id"):
                    ui_element["id"] = tool_args["question_id"]

            if answered:
                # Answered while parked (Approvals page, input route, chat).
                result_text = str(pending.get("answer") or "")
            else:
                # Re-emit the widget and block until the user answers
                box: dict = {}
                async for ev in self.ask_user(ui_element, out=box, request_id=tool_name,
                                              park=True):
                    yield ev
                result_text = box.get("answer", "")

            if pending.get("kind") == "approval":
                kind = answer_kind(result_text)
                if kind:
                    self._remember_answer(tool_name, tool_args, kind)
                if is_affirmative(result_text) or kind == "always":
                    try:
                        result_text = await self.dispatch_tool(tool_name, tool_args)
                    except Exception as exc:  # noqa: BLE001 — reported to the model
                        result_text = f"[Tool error] {type(exc).__name__}: {exc}"
                    if len(result_text) > _MAX_TOOL_RESULT_CHARS:
                        result_text = (result_text[:_MAX_TOOL_RESULT_CHARS]
                                       + _TOOL_RESULT_TRUNCATION_MSG)
                else:
                    result_text = f"[Denied by user] {result_text}".rstrip()

            # Persist the tool_result now that we have the answer
            self.chat.append(self.conversation, {
                "role": "tool_result",
                "content": result_text,
                "name": tool_name,
            })

            # Append to payload messages so the LLM sees the complete round
            payload["messages"].append({
                "role": "tool",
                "tool_call_id": call_id,
                "content": result_text,
            })

            end_ev = {
                "event_type": "tool_end",
                "data": {
                    "conversation": self.conversation,
                    "tool_name": tool_name,
                    "result_preview": result_text[:2000],
                },
            }
            if self.tracker and self.stream_id:
                self.tracker.push(self.stream_id, end_ev)
            yield end_ev

            # Calls of the same round after the one that waited never ran:
            # give each a result so the round is complete for the model.
            for missing_id, missing_name in _unanswered_calls(payload["messages"]):
                note = ("[Not run] The run paused for approval before this call; "
                        "call it again if it is still needed.")
                self.chat.append(self.conversation, {
                    "role": "tool_result", "content": note, "name": missing_name})
                payload["messages"].append(
                    {"role": "tool", "tool_call_id": missing_id, "content": note})

        # Continue the tool loop with the (now-complete) payload
        async for event in self._run_with_tools(payload):
            yield event

    # ------------------------------------------------------------------
    # Interaction tool handling (UI element collection)
    # ------------------------------------------------------------------

    def _is_interaction_tool(self, tool_name: str) -> bool:
        """Check if a tool is an interaction tool (produces UI elements)."""
        from acai.tools.interaction import INTERACTION_TOOLS
        return tool_name in INTERACTION_TOOLS

    # ------------------------------------------------------------------
    # Sub-agent tool handling
    # ------------------------------------------------------------------

    def _is_subagent_tool(self, tool_name: str) -> bool:
        """Check if a tool is a subagent tool handled orchestrator-side."""
        from acai.tools.subagent import SUBAGENT_TOOLS
        return tool_name in SUBAGENT_TOOLS or tool_name in (
            "subagent_spawn_agent_async",
            "subagent_await_task",
            "subagent_check_task",
            "subagent_run_task",
        )

    async def _handle_subagent_tool(
        self, tool_name: str, args: dict, emit: list[dict],
    ) -> str:
        """Handle a subagent tool call. Returns the tool result text."""
        short_name = tool_name.replace("subagent_", "")

        if not self.task_runner:
            return json.dumps({"error": "Task runner not configured"})

        if short_name == "spawn_agent":
            return await self._spawn_agent_blocking(args, emit)
        elif short_name == "spawn_agent_async":
            return await self._spawn_agent_async(args, emit)
        elif short_name == "await_task":
            return await self._await_task(args)
        elif short_name == "check_task":
            return self._check_task(args)
        elif short_name == "run_task":
            return await self._run_background_task(args, emit)
        else:
            return json.dumps({"error": f"Unknown subagent tool: {tool_name}"})

    async def _spawn_agent_blocking(self, args: dict, emit: list[dict]) -> str:
        """Run a sub-agent inline and return its response."""
        agent_name = args.get("agent", "")
        message = args.get("message", "")
        context_text = args.get("context", "")
        max_iter = args.get("max_iterations", 10)

        if not agent_name or not message:
            return json.dumps({"error": "Both 'agent' and 'message' are required"})

        full_message = f"{context_text}\n\n{message}".strip() if context_text else message

        # Emit subagent_start event
        start_ev = {
            "event_type": "subagent_start",
            "data": {
                "agent": agent_name,
                "message_preview": full_message[:200],
                "conversation": self.conversation,
                "blocking": True,
            },
        }
        if self.tracker and self.stream_id:
            self.tracker.push(self.stream_id, start_ev)
        emit.append(start_ev)

        # Run a nested graph using the same infrastructure
        try:
            result = await self._run_nested_agent(
                agent_name, full_message, max_iterations=max_iter,
            )
        except Exception as exc:
            log.exception("Blocking sub-agent %s failed", agent_name)
            result = f"[Sub-agent error] {type(exc).__name__}: {exc}"

        # Emit subagent_complete
        complete_ev = {
            "event_type": "subagent_complete",
            "data": {
                "agent": agent_name,
                "result_preview": result[:500] if result else "",
                "conversation": self.conversation,
                "success": not result.startswith("[Sub-agent error]"),
            },
        }
        if self.tracker and self.stream_id:
            self.tracker.push(self.stream_id, complete_ev)
        emit.append(complete_ev)

        return result

    async def _spawn_agent_async(self, args: dict, emit: list[dict]) -> str:
        """Start a sub-agent in background, return task_id."""
        agent_name = args.get("agent", "")
        message = args.get("message", "")
        context_text = args.get("context", "")
        max_iter = args.get("max_iterations", 10)

        if not agent_name or not message:
            return json.dumps({"error": "Both 'agent' and 'message' are required"})

        full_message = f"{context_text}\n\n{message}".strip() if context_text else message

        async def _graph_factory(*, agent_name, message, conversation, **kw):
            return await self._run_nested_agent(
                agent_name, message, max_iterations=max_iter,
            )

        task_id = await self.task_runner.run_subagent_async(
            agent_name=agent_name,
            message=full_message,
            graph_factory=_graph_factory,
            parent_conversation=self.conversation,
        )

        start_ev = {
            "event_type": "subagent_start",
            "data": {
                "agent": agent_name,
                "task_id": task_id,
                "conversation": self.conversation,
                "blocking": False,
            },
        }
        if self.tracker and self.stream_id:
            self.tracker.push(self.stream_id, start_ev)
        emit.append(start_ev)

        return json.dumps({"task_id": task_id, "status": "running"})

    async def _await_task(self, args: dict) -> str:
        """Wait for a task to complete."""
        task_id = args.get("task_id", "")
        timeout = args.get("timeout", 300.0)

        if not task_id:
            return json.dumps({"error": "'task_id' is required"})

        try:
            task = await self.task_runner.wait_for_task(task_id, timeout=timeout)
            return json.dumps({
                "status": task.status.value,
                "result": task.result,
                "error": task.error,
            })
        except KeyError:
            return json.dumps({"error": f"Task {task_id!r} not found"})
        except TimeoutError:
            return json.dumps({"error": "Task did not complete in time", "timed_out": True})

    def _check_task(self, args: dict) -> str:
        """Non-blocking task status check."""
        task_id = args.get("task_id", "")
        if not task_id:
            return json.dumps({"error": "'task_id' is required"})

        task = self.task_runner.get_task(task_id)
        if task is None:
            return json.dumps({"error": f"Task {task_id!r} not found"})

        return json.dumps({
            "task_id": task_id,
            "status": task.status.value,
            "result": task.result if task.status.value == "completed" else "",
            "error": task.error if task.status.value == "failed" else "",
            "progress": task.progress,
        })

    async def _run_background_task(self, args: dict, emit: list[dict]) -> str:
        """Start a registered background task."""
        name = args.get("name", "")
        try:
            params = json.loads(args.get("params", "{}"))
        except (json.JSONDecodeError, TypeError):
            params = {}

        if not name:
            return json.dumps({"error": "'name' is required"})

        try:
            task_id = await self.task_runner.run_background(name, **params)
        except KeyError as exc:
            return json.dumps({"error": str(exc)})

        ev = {
            "event_type": "task_status",
            "data": {
                "task_id": task_id,
                "name": name,
                "status": "running",
                "conversation": self.conversation,
            },
        }
        if self.tracker and self.stream_id:
            self.tracker.push(self.stream_id, ev)
        emit.append(ev)

        return json.dumps({"task_id": task_id, "status": "running"})

    async def _run_nested_agent(
        self, agent_name: str, message: str, *, max_iterations: int = 10,
    ) -> str:
        """Run a nested agent graph and return its final text."""
        agent_def = self.agent(agent_name)
        if agent_def is None:
            return f"[Sub-agent error] Agent '{agent_name}' not found"

        from acai.orchestrator.agent_store import hydrate_task

        # Build a minimal work dict for the sub-agent
        work: dict = {
            "conversation": "",
            "messages": [{"role": "user", "content": message}],
            "agent": agent_name,
            "project": (self._last_work or {}).get("project", ""),
        }

        payload = self.prepare(agent_name, work)
        if not payload:
            return "[Sub-agent error] Failed to prepare payload"

        # Run the sub-agent's tool loop silently (no SSE forwarding)
        acc = Acc(self.dispatch(payload, stream_mode="silent"))
        async for _ in acc:
            pass

        _tool_round = 0
        while acc.tool_calls and _tool_round < max_iterations:
            followup = list(payload["messages"])
            followup.append({
                "role": "assistant",
                "content": acc.text or None,
                "tool_calls": acc.tool_calls,
            })

            for call in acc.tool_calls:
                fn = call.get("function", {})
                tool_name = fn.get("name", "")
                try:
                    tool_args = json.loads(fn.get("arguments", "{}"))
                except (json.JSONDecodeError, TypeError):
                    tool_args = {}

                if not tool_name:
                    result_text = "[Tool error] Empty function name"
                else:
                    try:
                        result_text = await self.dispatch_tool(tool_name, tool_args)
                    except Exception as exc:
                        result_text = f"[Tool error] {type(exc).__name__}: {exc}"

                if len(result_text) > _MAX_TOOL_RESULT_CHARS:
                    result_text = result_text[:_MAX_TOOL_RESULT_CHARS] + _TOOL_RESULT_TRUNCATION_MSG

                followup.append({
                    "role": "tool",
                    "tool_call_id": call.get("id", ""),
                    "content": result_text,
                })

            payload = {**payload, "messages": followup}
            _tool_round += 1
            acc = Acc(self.dispatch(payload, stream_mode="silent"))
            async for _ in acc:
                pass

        return acc.text or ""

    async def _run_with_tools(self, payload: dict, *, max_iterations: int | None = None) -> AsyncIterator[dict]:
        """Dispatch a payload and handle the tool-call follow-up loop.

        Yields SSE event dicts.  After iteration the final ``Acc`` is
        available as ``self._last_acc`` for callers that need the text.
        Does NOT yield ``done`` — the caller decides when the graph ends.

        Thin wrapper over :meth:`tool_loop` (the single tool-loop
        implementation shared with the blueprint nodes).
        """
        result = ToolLoopResult()
        async for event in self.tool_loop(payload, result=result, max_iterations=max_iterations):
            yield event
        self._last_acc = result.acc

    async def tool_loop(
        self,
        payload: dict,
        *,
        result: "ToolLoopResult",
        max_iterations: int | None = None,
        initial_acc: "Acc | None" = None,
        persist: bool = True,
        follow_up: bool = True,
        event_prefix: str = "",
        token_event_type: str = "",
        silent_followups: bool = False,
        hooks: LoopHooks | None = None,
        parallel_tools: bool | None = True,
    ) -> AsyncIterator[dict]:
        """The tool-call loop: dispatch → run tools → re-dispatch, until done.

        Used by the Python graphs (via :meth:`_run_with_tools`) and by the
        ``agent_loop`` / ``tool_followup_loop`` / ``background_agent``
        blueprint nodes, so every path gets the same limits, checkpoints,
        sub-agent and interaction handling, context budgeting and audit
        spans.  Single tool calls run through :meth:`execute_tool_call`,
        which the hand-built-loop nodes (*Run Tool Calls*) use as well.

        Parameters
        ----------
        result:
            Filled in place: final ``acc``, full ``messages``, the ``added``
            assistant/tool messages, ``rounds`` and ``limit_hit``.
        max_iterations:
            Tool-round cap; defaults to the agent's ``max_iterations``.
        initial_acc:
            An already-consumed first response (nodes receive one from an
            upstream accumulate node).  When ``None`` the payload is
            dispatched first.
        persist:
            Write tool rows / checkpoints to the conversation and push
            events to the stream tracker.
        follow_up:
            When ``False`` the first round of tools runs and the loop stops
            without re-calling the LLM.
        event_prefix:
            Prefix for ``tool_start`` / ``tool_end`` / ``tool_limit``
            (``"planner"`` → ``planner_tool_start``).
        token_event_type:
            Rename follow-up ``token`` / ``reasoning`` events.
        silent_followups:
            Drop follow-up stream events (errors are still yielded).
        hooks:
            Loop callbacks (:mod:`acai.tasks.hooks`).  Defaults to the hooks
            of the last prepared agent (``AgentDef.hooks``).
        """
        if hooks is None:
            hooks = getattr(self, "_agent_hooks", None)
        if not isinstance(hooks, LoopHooks):
            hooks = None
        hooks = self._with_events(with_loop_guard(hooks))
        hctx = HookContext(graph=self, agent=str(payload.get("agent", "")),
                           conversation=self.conversation)
        if hooks:
            new_payload = await hooks.before_agent_loop(hctx, payload)
            for ev in self._drain_hook_events(hctx, persist):
                yield ev
            if isinstance(new_payload, dict):
                payload = new_payload

        saved_early = self._early_hooks
        self._early_hooks = (hooks or HookChain(), hctx) if parallel_tools is not False else None
        try:
            async for event in self._tool_loop_impl(
                payload, result=result, max_iterations=max_iterations,
                initial_acc=initial_acc, persist=persist, follow_up=follow_up,
                event_prefix=event_prefix, token_event_type=token_event_type,
                silent_followups=silent_followups, hooks=hooks, hctx=hctx,
                parallel_tools=parallel_tools,
            ):
                yield event
        finally:
            self._early_hooks = saved_early
            self.cancel_early()

        if hooks:
            await hooks.after_agent_loop(hctx, result)
            for ev in self._drain_hook_events(hctx, persist):
                yield ev

    def _with_events(self, hooks: LoopHooks | None) -> LoopHooks | None:
        """*hooks* plus the running workflow's tool / llm Event handlers (once)."""
        eh = getattr(self, "_event_hook", None)
        if eh is None:
            return hooks
        if hooks is None:
            return HookChain([eh])
        members = list(hooks.hooks) if isinstance(hooks, HookChain) else [hooks]
        if eh in members:
            return hooks
        return HookChain([*members, eh])

    def _drain_hook_events(self, hctx: HookContext, persist: bool = True) -> list[dict]:
        """Take the events hooks queued on *hctx* (pushed to the tracker when persisting)."""
        events, hctx.events = list(hctx.events), []
        if persist and self.tracker and self.stream_id:
            for ev in events:
                self.tracker.push(self.stream_id, ev)
        return events

    async def _hooked_llm_call(
        self, payload: dict, hooks: LoopHooks | None, hctx: HookContext | None, persist: bool,
        emitted: list[dict],
    ) -> dict:
        """Run ``before_llm_call``; return the payload to send (events go to *emitted*)."""
        if not hooks or hctx is None:
            return payload
        new_payload = await hooks.before_llm_call(hctx, payload)
        emitted.extend(self._drain_hook_events(hctx, persist))
        return new_payload if isinstance(new_payload, dict) else payload

    def _is_ticket_run(self) -> bool:
        """This loop works a tracker ticket (``work["ticket"]``, fresh or resumed run)."""
        return bool((getattr(self, "_last_work", None) or {}).get("ticket"))

    async def _tool_loop_impl(  # noqa: C901
        self,
        payload: dict,
        *,
        result: "ToolLoopResult",
        max_iterations: int | None,
        initial_acc: "Acc | None",
        persist: bool,
        follow_up: bool,
        event_prefix: str,
        token_event_type: str,
        silent_followups: bool,
        hooks: LoopHooks | None,
        hctx: HookContext,
        parallel_tools: bool | None = True,
    ) -> AsyncIterator[dict]:
        if max_iterations is None:
            max_iterations = getattr(self, "_agent_max_iterations", _MAX_TOOL_ROUNDS)
        conversation = self.conversation if persist else ""

        def _name(base: str) -> str:
            return f"{event_prefix}_{base}" if event_prefix else base

        def _push(ev: dict) -> None:
            if persist and self.tracker and self.stream_id:
                self.tracker.push(self.stream_id, ev)

        _tool_round = 0
        serial_nudge = _parallel.SerialRunNudge()
        if initial_acc is not None:
            acc = initial_acc
        else:
            pre: list[dict] = []
            payload = await self._hooked_llm_call(payload, hooks, hctx, persist, pre)
            for ev in pre:
                yield ev
            acc = Acc(self.dispatch(payload), on_tool_call=self.start_early)
            async for event in acc:
                yield event
                if event.get("event_type") == "error":
                    result.acc = acc
                    result.messages = list(payload.get("messages", []))
                    result.error = True
                    return
            if hooks:
                await hooks.after_llm_call(hctx, acc)
                for ev in self._drain_hook_events(hctx, persist):
                    yield ev
        result.acc = acc
        result.messages = list(payload.get("messages", []))
        continuations = 0
        nudges = 0
        carried = ""   # text of the cut replies the continuations extend

        def _follow_up_prompt() -> tuple[str, str] | None:
            """Why a reply without tool calls is not the end of the turn: ``(kind, prompt)``."""
            if acc.tool_calls or not follow_up:
                return None
            if getattr(acc, "truncated", False):
                return ("cut", _CONTINUE_PROMPT) if continuations < _MAX_CONTINUATIONS else None
            if nudges < _MAX_NUDGES and not result.limit_hit and self._is_ticket_run() \
                    and unfinished_reply(acc.text):
                return ("nudge", _NUDGE_PROMPT)
            return None

        while acc.tool_calls or _follow_up_prompt():
            if not acc.tool_calls:
                kind, prompt = _follow_up_prompt()
                if kind == "cut":
                    # the reply was cut by the output-token limit: keep it and
                    # ask for the rest (no tool round is spent)
                    continuations += 1
                    log.warning("reply cut by the output-token limit, continuation %d/%d",
                                continuations, _MAX_CONTINUATIONS)
                    carried += acc.text
                    message = (f"reply cut by the output-token limit: asking to continue "
                               f"({continuations}/{_MAX_CONTINUATIONS})")
                else:
                    # a ticket run stopped mid-work ("Rebuild and check:" with no tool
                    # call, lython 80f219 2026-12-28): that is not its final report
                    nudges += 1
                    log.warning("reply stopped without a tool call or a final report, nudge %d/%d",
                                nudges, _MAX_NUDGES)
                    message = (f"the reply stopped without a tool call or a final report: "
                               f"asking to go on ({nudges}/{_MAX_NUDGES})")
                followup = list(payload["messages"])
                cont = [{"role": "assistant", "content": acc.text or ""},
                        {"role": "user", "content": prompt}]
                followup.extend(cont)
                result.added.extend(cont)
                info = {"event_type": "info", "data": {"message": message}}
                _push(info)
                if not silent_followups:
                    yield info
                payload = {**payload, "messages": followup}
                result.messages = list(followup)
                acc = Acc(self.dispatch(payload), on_tool_call=self.start_early)
                async for event in acc:
                    etype = event.get("event_type")
                    if etype == "error":
                        yield event
                        result.acc = acc
                        result.error = True
                        return
                    if silent_followups:
                        continue
                    if token_event_type and etype in ("token", "reasoning"):
                        event = {**event, "event_type": token_event_type}
                    yield event
                if hooks:
                    await hooks.after_llm_call(hctx, acc)
                    for ev in self._drain_hook_events(hctx, persist):
                        yield ev
                result.acc = acc
                if acc.tool_calls:
                    # it went back to work: the cut text stays in the history
                    carried = ""
                continue

            looping = (hctx.state.get("loop_guard") or {}).get("stop", "")
            if _tool_round >= max_iterations or looping:
                if looping:
                    log.warning("tool loop stopped by the loop guard: %s", looping)
                    self.audit.record("turn.loop_stop", phase="tool", reason=looping,
                                      round=_tool_round)
                else:
                    log.warning("tool loop hit max_iterations=%d, stopping", max_iterations)
                result.limit_hit = True
                # cleared before the events: a caller that stops at the error
                # closes this generator there, and a checkpoint left behind made
                # the role's wrap-up turn resume the tool loop instead
                if conversation and self.chat:
                    self.chat.clear_checkpoint(conversation)
                yield {"event_type": _name("tool_limit"), "data": {
                    "max_iterations": max_iterations,
                    "conversation": self.conversation,
                }}
                if persist:
                    yield self._error_event(
                        f"Tool loop stopped: {looping}" if looping else
                        f"Tool loop exceeded maximum iterations ({max_iterations})"
                    )
                break

            followup = list(payload["messages"])
            assistant_msg = {
                "role": "assistant",
                "content": acc.text or None,
                "tool_calls": acc.tool_calls,
            }
            followup.append(assistant_msg)
            result.added.append(assistant_msg)

            # Persist intermediate assistant text so it's not lost
            if acc.text and conversation:
                self.chat.append(conversation, {
                    "role": "assistant",
                    "content": acc.text,
                })

            # Save checkpoint at start of tool round (before executing tools)
            # so we can resume even if a tool crashes in round 0.
            if conversation and self.chat:
                self.chat.save_checkpoint(conversation, {
                    "tool_round": _tool_round,
                    "payload": {**payload, "messages": followup},
                })
                # a restart is waiting: stop here, the next run resumes from this
                # checkpoint and runs these tool calls (acai/tasks/interrupt.py)
                from acai.tasks import interrupt
                if interrupt.requested() and self._is_ticket_run():
                    self.audit.record("run.interrupted", phase="tool", round=_tool_round)
                    raise interrupt.RunInterrupted(conversation, _tool_round)

            hctx.tool_round = _tool_round
            round_now, base_payload = _tool_round, payload

            def _checkpoint(_r=round_now, _p=base_payload, _f=followup) -> dict:
                return {"tool_round": _r, "payload": {**_p, "messages": _f}}

            outcomes: list[ToolCallOutcome] = []
            async for ev in self.run_tool_round(
                acc.tool_calls, outcomes, tool_round=_tool_round, persist=persist,
                event_prefix=event_prefix, hooks=hooks, hook_ctx=hctx,
                checkpoint=_checkpoint, parallel=parallel_tools,
                on_done=lambda o, _f=followup, _a=result.added: (
                    _f.append(o.tool_msg), _a.append(o.tool_msg)),
            ):
                yield ev

            if not follow_up:
                result.messages = followup
                result.rounds = _tool_round + 1
                break

            # Messages the user sent while the tools ran (steering).
            for ev in self.take_steering(followup, persist=persist,
                                         added=result.added):
                yield ev

            # Rounds that each ran one test command: say once or twice that
            # independent commands sent together run at the same time.
            nudge = serial_nudge.after_round([tool_call_parts(c) for c in acc.tool_calls])
            if nudge:
                msg = {"role": "user", "content": nudge}
                followup.append(msg)
                result.added.append(msg)
                self.audit.record("turn.serial_nudge", phase="tool")

            # A few rounds before the cap, say so once: an agent that keeps
            # exploring until the cap ends with no answer at all.
            note = _rounds_left_note(max_iterations, _tool_round + 1)
            if note:
                msg = {"role": "user", "content": note}
                followup.append(msg)
                result.added.append(msg)
                self.audit.record("turn.rounds_left", phase="tool",
                                  left=max_iterations - _tool_round - 1)

            followup_payload = dict(payload)
            # Enforce context limit on the growing followup messages
            ctx_window = getattr(self, "_context_window", None)
            max_out = getattr(self, "_max_output_tokens", None)
            if not ctx_window or not max_out:
                active_prov = self.config.active_provider()
                ctx_window = active_prov.context_window or 128000
                max_out = active_prov.max_tokens or 4096

            # Check budget before truncation
            estimated = _estimate_tokens(followup)
            available = int((ctx_window - max_out) * _HARD_LIMIT_RATIO)
            usage_ratio = estimated / available if available > 0 else 1.0

            if usage_ratio >= _CONTEXT_WARNING_RATIO:
                budget_ev = {
                    "event_type": "context_budget",
                    "data": {
                        "estimated_tokens": estimated,
                        "available_tokens": available,
                        "context_window": ctx_window,
                        "usage_percent": round(usage_ratio * 100, 1),
                        "tool_round": _tool_round,
                    },
                }
                _push(budget_ev)
                if persist:
                    yield budget_ev

            followup, was_truncated = enforce_context_limit(
                followup, ctx_window, max_out, keep_recent=12,
                scale=getattr(self, "_token_scale", 1.0),
            )
            if was_truncated:
                log.warning(
                    "Tool loop round %d: context truncated (%d -> %d tokens)",
                    _tool_round, estimated, _estimate_tokens(followup),
                )
            followup_payload["messages"] = followup
            _tool_round += 1
            hctx.tool_round = _tool_round
            pre = []
            followup_payload = await self._hooked_llm_call(
                followup_payload, hooks, hctx, persist, pre)
            for ev in pre:
                yield ev
            payload = followup_payload

            # Checkpoint: save state so the loop can resume after a crash
            if conversation and self.chat:
                self.chat.save_checkpoint(conversation, {
                    "tool_round": _tool_round,
                    "payload": followup_payload,
                })

            result.messages = list(followup_payload.get("messages", followup))
            result.rounds = _tool_round
            # a prompt the model refuses as too long (the estimate was off):
            # learn the real size from the error, trim to fit, send again
            for _overflow_try in range(3):
                acc = Acc(self.dispatch(followup_payload), on_tool_call=self.start_early)
                retry = False
                async for event in acc:
                    etype = event.get("event_type")
                    if etype == "error":
                        over = context_overflow(event) if _overflow_try < 2 else None
                        if over:
                            window, real = over
                            msgs = followup_payload.get("messages", [])
                            est = max(1, _estimate_tokens(msgs))
                            self._token_scale = min(_SCALE_MAX, max(
                                getattr(self, "_token_scale", 1.0), real / est * 1.05))
                            trimmed, _ = enforce_context_limit(
                                msgs, min(window, ctx_window), max_out, keep_recent=12,
                                scale=self._token_scale)
                            log.warning("Tool loop round %d: prompt of %d tokens over the %d "
                                        "window, trimmed (%d -> %d messages, scale %.2f), retrying",
                                        _tool_round, real, window, len(msgs), len(trimmed),
                                        self._token_scale)
                            self.audit.record("context.overflow_retry", phase="tool",
                                              prompt_tokens=real, context_window=window,
                                              scale=round(self._token_scale, 3),
                                              messages_before=len(msgs), messages_after=len(trimmed))
                            followup_payload = {**followup_payload, "messages": trimmed}
                            payload = followup_payload
                            result.messages = list(trimmed)
                            retry = True
                            break
                        yield event
                        result.acc = acc
                        result.error = True
                        if conversation and self.chat:
                            self.chat.clear_checkpoint(conversation)
                        return
                    if silent_followups:
                        continue
                    if token_event_type and etype in ("token", "reasoning"):
                        event = {**event, "event_type": token_event_type}
                    yield event
                if not retry:
                    break
            if hooks:
                await hooks.after_llm_call(hctx, acc)
                for ev in self._drain_hook_events(hctx, persist):
                    yield ev
            result.acc = acc

        if carried and not acc.tool_calls:
            acc.text = carried + acc.text
        if (getattr(acc, "truncated", False) and not acc.tool_calls and follow_up
                and not result.limit_hit):
            result.truncated = True
            log.warning("reply still cut by the output-token limit after %d continuations",
                        continuations)
            if persist:
                yield self._error_event(
                    f"Reply cut by the output-token limit (still incomplete after "
                    f"{continuations} continuation turns)")

        # Tool loop finished normally — clear checkpoint
        if conversation and self.chat:
            self.chat.clear_checkpoint(conversation)
        result.acc = acc

    # ------------------------------------------------------------------
    # Steering: messages sent while the turn runs
    # ------------------------------------------------------------------

    def take_steering(self, messages: list[dict], *, persist: bool = True,
                      added: list[dict] | None = None) -> list[dict]:
        """Append the messages steered into this conversation (see
        :mod:`acai.orchestrator.inbox`; queued ones wait for the turn to
        end) to *messages* as user turns; return
        their ``steered`` events.  Only the conversation's own loop
        (*persist*) takes them."""
        if not (persist and self.conversation):
            return []
        from acai.orchestrator import inbox

        events = []
        for item in inbox.drain(self.conversation, kind="steer"):
            text = str(item.get("text", ""))
            msg = {"role": "user", "content": text}
            messages.append(msg)
            if added is not None:
                added.append(msg)
            if self.chat:
                self.chat.append(self.conversation, {**msg, "steered": True})
            self.audit.record("turn.steered", phase="tool", chars=len(text))
            ev = {"event_type": "steered", "data": {"conversation": self.conversation,
                                                    "message": text}}
            if self.tracker and self.stream_id:
                self.tracker.push(self.stream_id, ev)
            events.append(ev)
        return events

    # ------------------------------------------------------------------
    # One round of tool calls (read-only calls run in parallel)
    # ------------------------------------------------------------------

    def parallel_safe(self, call: dict) -> bool:
        """True for a call that may run next to others: a registered tool
        explicitly marked read-only (``@tool(permissions=("read",))``), not an
        interaction or sub-agent tool."""
        name, _ = tool_call_parts(call)
        if not name or self._is_interaction_tool(name) or self._is_subagent_tool(name):
            return False
        reg = getattr(self, "tool_registry", None)
        td = reg.get(name) if reg is not None and hasattr(reg, "get") else None
        if td is None or not getattr(td.fn, "_tool_meta", None):
            return False
        return tuple(td.permissions) == ("read",)

    async def run_tool_round(
        self,
        calls: list[dict],
        outcomes: list[ToolCallOutcome],
        *,
        parallel: bool | None = True,
        on_done: Any = None,
        **kwargs: Any,
    ) -> AsyncIterator[dict]:
        """Run a round of tool calls, filling *outcomes* in call order.

        Consecutive parallel-safe calls (:meth:`parallel_safe`) run at the
        same time (at most :data:`PARALLEL_TOOL_LIMIT`); their events are
        interleaved as they happen and carry ``call_id``.  Anything else runs
        alone, in order.  *on_done(outcome)* is called in call order once a
        call (or its batch) finished.  *kwargs* go to :meth:`execute_tool_call`.
        """
        kwargs["hooks"] = self._with_events(kwargs.get("hooks"))
        batches = (self.plan_tool_batches(calls, kwargs.get("hooks"), kwargs.get("hook_ctx"))
                   if parallel is not False else [[c] for c in calls])
        try:
            async for ev in self._run_batches(batches, outcomes, on_done, kwargs):
                yield ev
        finally:
            for c in calls:  # started early but not used (skipped, denied, args changed)
                cid = c.get("id", "") if isinstance(c, dict) else ""
                if cid in self._early:
                    self._early.pop(cid)[2].cancel()

    async def _run_batches(self, batches: list, outcomes: list, on_done: Any,
                           kwargs: dict) -> AsyncIterator[dict]:
        for batch in batches:
            outs = [ToolCallOutcome() for _ in batch]
            if len(batch) == 1:
                async for ev in self.execute_tool_call(batch[0], out=outs[0], **kwargs):
                    yield ev
            else:
                async for ev in self._parallel_calls(batch, outs, kwargs):
                    yield ev
            for o in outs:
                outcomes.append(o)
                if on_done is not None:
                    on_done(o)

    # -- grouping: which calls may run together ----------------------------
    def _tool_def(self, name: str) -> Any:
        reg = getattr(self, "tool_registry", None)
        try:
            td = reg.get(name) if reg is not None and hasattr(reg, "get") else None
        except Exception:  # noqa: BLE001 - registries differ
            return None
        return td if td is not None and getattr(td.fn, "_tool_meta", None) else None

    def file_targets(self, call: dict) -> tuple[str, list[str]]:
        """``(kind, paths)``: kind ``read`` (read-only tool), ``write`` (a write
        tool aimed at a file), ``run`` / ``build`` (a command that changes no
        file, see :func:`acai.tasks.parallel.exec_kind`) or ``""`` (anything
        else: runs alone)."""
        if self.parallel_safe(call):
            name, args = tool_call_parts(call)
            paths = [str(args[k]) for k in _PATH_ARGS if args.get(k)]
            if not paths and args.get("cwd"):
                paths = [os.path.join(str(args["cwd"]), str(args.get("subpath") or ""))]
            if not paths and name.startswith(_FILE_NAMESPACES):
                paths = ["*"]  # a default folder: may read any file
            return "read", paths
        name, args = tool_call_parts(call)
        if not name or self._is_interaction_tool(name) or self._is_subagent_tool(name):
            return "", []
        td = self._tool_def(name)
        ek = _parallel.exec_kind(name, args) if td is not None else ""
        if ek:  # a command that changes no file: runs next to other commands and reads
            return ek, []
        perms = set(getattr(td, "permissions", ()) or ()) if td is not None else set()
        paths = [str(args[k]) for k in ("path", "notebook_path") if args.get(k)]
        if td is None or "execute" in perms or "write" not in perms or len(paths) != 1:
            return "", []
        return "write", paths

    def plan_tool_batches(self, calls: list[dict], hooks: Any = None,
                          hook_ctx: Any = None) -> list[list[dict]]:
        """Split a round into batches run one after the other; the calls of a
        batch run at the same time.  A batch holds read-only calls and writes
        aimed at one file each, as long as no write shares a file (or a folder
        above it) with another call of the batch; or read-only calls and
        commands that change no file (at most
        :data:`~acai.tasks.parallel.EXEC_PARALLEL_LIMIT`, one of them a build).
        Anything else, and any call a hook would ask the user about, runs
        alone, in its place."""
        batches: list[list[dict]] = []
        cur: list[tuple[dict, str, list[str]]] = []

        def flush() -> None:
            if cur:
                batches.append([c for c, _, _ in cur])
                cur.clear()

        for call in calls:
            kind, paths = self.file_targets(call)
            if kind and isinstance(hooks, LoopHooks) \
                    and hooks.preview(hook_ctx or self._hook_ctx(), call) == "ask":
                kind = ""
            if not kind:
                flush()
                batches.append([call])
                continue
            clash = any(_batch_clash(kind, paths, k, p) for _, k, p in cur)
            if kind in _EXEC_KINDS and \
                    sum(k in _EXEC_KINDS for _, k, _ in cur) >= _parallel.EXEC_PARALLEL_LIMIT:
                clash = True
            if clash or len(cur) >= PARALLEL_TOOL_LIMIT:
                flush()
            cur.append((call, kind, paths))
        flush()
        return batches

    # -- early start: a tool begins while the model still streams ----------
    def _hook_ctx(self) -> HookContext:
        return HookContext(graph=self, conversation=getattr(self, "conversation", "") or "")

    def start_early(self, call: dict) -> None:
        """Start a read-only *call* now (the model is still writing its reply);
        :meth:`execute_tool_call` uses the result when it reaches the call
        with the same name and arguments.  Only when the loop's hooks would
        let it run without asking (:meth:`LoopHooks.preview`)."""
        if self._early_hooks is None or not isinstance(call, dict):
            return
        call_id = call.get("id") or ""
        if not call_id or call_id in self._early or len(self._early) >= PARALLEL_TOOL_LIMIT:
            return
        if not self.parallel_safe(call):
            return
        name, args, status = tool_call_args(call)
        if status == "invalid":
            return
        hooks, hctx = self._early_hooks
        if isinstance(hooks, LoopHooks) and hooks.preview(hctx or self._hook_ctx(), call) != "allow":
            return
        try:
            task = asyncio.get_running_loop().create_task(self.dispatch_tool(name, args))
        except RuntimeError:
            return
        task.add_done_callback(lambda t: t.cancelled() or t.exception())  # no "never retrieved"
        self._early[call_id] = (name, json.dumps(args, sort_keys=True, default=str), task)
        self.audit.record("tool.early_start", phase="tool", tool=name)

    def _take_early(self, call_id: str, name: str, args: dict) -> "asyncio.Task | None":
        entry = self._early.pop(call_id, None) if call_id else None
        if entry is None:
            return None
        e_name, e_args, task = entry
        if e_name != name or e_args != json.dumps(args, sort_keys=True, default=str):
            task.cancel()  # a hook changed the call: run it as it is now
            return None
        return task

    def cancel_early(self) -> None:
        for _, _, task in self._early.values():
            task.cancel()
        self._early.clear()

    async def _parallel_calls(self, batch: list[dict], outs: list[ToolCallOutcome],
                              kwargs: dict) -> AsyncIterator[dict]:
        queue: asyncio.Queue = asyncio.Queue()
        done = object()
        stopped: list[BaseException] = []
        sem = asyncio.Semaphore(PARALLEL_TOOL_LIMIT)
        self.audit.record("tool.parallel", phase="tool", calls=len(batch))

        async def one(call: dict, out: ToolCallOutcome) -> None:
            try:
                async with sem:
                    async for ev in self.execute_tool_call(call, out=out, **kwargs):
                        await queue.put(ev)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # execute_tool_call reports tool errors itself
                log.exception("parallel tool call failed")
                name, args = tool_call_parts(call)
                out.tool_name, out.args = name, args
                out.call_id = call.get("id", "") if isinstance(call, dict) else ""
                out.result = f"[Tool error] {type(exc).__name__}: {exc}"
                out.tool_msg = {"role": "tool", "tool_call_id": out.call_id,
                                "content": out.result}
            except BaseException as exc:  # RunParked: re-raised after the batch
                stopped.append(exc)
            finally:
                await queue.put(done)

        tasks = [asyncio.create_task(one(c, o)) for c, o in zip(batch, outs)]
        remaining = len(tasks)
        try:
            while remaining:
                ev = await queue.get()
                if ev is done:
                    remaining -= 1
                    continue
                yield ev
        finally:
            for t in tasks:
                if not t.done():
                    t.cancel()
        if stopped:
            raise stopped[0]

    # ------------------------------------------------------------------
    # One tool call (shared by tool_loop and the Run Tool Call(s) nodes)
    # ------------------------------------------------------------------

    async def execute_tool_call(  # noqa: C901
        self,
        call: dict,
        *,
        out: ToolCallOutcome,
        tool_round: int = 0,
        persist: bool = True,
        event_prefix: str = "",
        hooks: LoopHooks | None = None,
        hook_ctx: HookContext | None = None,
        checkpoint: Any = None,
    ) -> AsyncIterator[dict]:
        """Run one OpenAI-style tool call and yield its events.

        Handles empty names, sub-agent tools (orchestrator side), regular
        tools (worker / sandbox, scope checks), interaction tools (show the
        widget and wait for the user), result truncation, audit spans,
        ``before_tool_execution`` / ``after_tool_execution`` hooks
        (including approval prompts) and, with *persist*, the
        ``tool_call`` / ``tool_result`` rows of the conversation.

        *out* is filled in place: ``tool_msg`` is the ``role: tool`` message
        to append to the model's messages.  *checkpoint* is a callable
        returning the tool-loop checkpoint to save before blocking on the
        user (so a disconnect can resume).
        """
        conversation = self.conversation if persist else ""
        hooks = self._with_events(hooks)

        def _name(base: str) -> str:
            return f"{event_prefix}_{base}" if event_prefix else base

        def _push(ev: dict) -> None:
            if persist and self.tracker and self.stream_id:
                self.tracker.push(self.stream_id, ev)

        tool_name, tool_args, args_status = tool_call_args(call)
        call_id = call.get("id", "") if isinstance(call, dict) else ""
        out.tool_name, out.args, out.call_id = tool_name, tool_args, call_id

        start_ev = {
            "event_type": _name("tool_start"),
            "data": {
                "conversation": self.conversation,
                "tool_name": tool_name,
                "args": tool_args,
                "call_id": call_id,
            },
        }
        if args_status != "ok":
            start_ev["data"]["args_status"] = args_status
            self.audit.record("tool.args_" + args_status, phase="tool", tool=tool_name)
        _push(start_ev)
        yield start_ev

        result_text: str | None = None
        if args_status == "invalid":
            raw = str((call.get("function") or {}).get("arguments", ""))[:300]
            result_text = ("[Tool error] The arguments are not valid JSON, so the tool was not run. "
                           f"Received: {raw!r}. Send the call again with a JSON object.")
        call_row_written = False
        hctx = hook_ctx
        if hooks and tool_name and result_text is None:
            if hctx is None:
                hctx = HookContext(graph=self, conversation=self.conversation)
            hctx.tool_round = tool_round
            decision = await hooks.before_tool_execution(hctx, call)
            for ev in self._drain_hook_events(hctx, persist):
                yield ev
            if isinstance(decision, ToolDecision):
                if decision.action == "allow" and decision.args is not None:
                    tool_args = out.args = dict(decision.args)
                elif decision.action in ("skip", "deny"):
                    result_text = decision.result or f"[Skipped] {tool_name} was not run"
                    out.decision = "skipped" if decision.action == "skip" else "denied"
                elif decision.action == "ask":
                    from acai.orchestrator.approvals import can_park

                    # Without a user the run parks (resumed once someone
                    # answers on the Approvals page) when it can be resumed.
                    parkable = checkpoint is not None and can_park(conversation)
                    if not (self.input_queue and self.conversation) and not parkable:
                        result_text = ("[Denied] This tool needs approval and no user "
                                       "is connected to approve it.")
                        out.decision = "denied"
                    else:
                        ui_element = approval_element(tool_name, tool_args, call_id,
                                                      decision.question, decision.options)
                        if conversation:
                            self.chat.append(conversation, {
                                "role": "tool_call",
                                "content": json.dumps({"tool": tool_name, "args": tool_args},
                                                      ensure_ascii=False),
                                "name": tool_name,
                            })
                            call_row_written = True
                            if checkpoint is not None:
                                cp = checkpoint()
                                cp["pending_interaction"] = {
                                    "kind": "approval",
                                    "tool_name": tool_name,
                                    "tool_args": tool_args,
                                    "call_id": call_id,
                                    "ui_element": ui_element,
                                }
                                self.chat.save_checkpoint(conversation, cp)
                        box: dict = {}
                        async for ev in self.ask_user(ui_element, out=box, park=parkable):
                            yield ev
                        answer = box.get("answer", "")
                        if callable(decision.remember):
                            try:
                                decision.remember(answer)
                            except Exception:  # noqa: BLE001 - saving a rule must not fail the call
                                log.exception("could not save the permission rule")
                        if is_affirmative(answer) or answer_kind(answer) == "always":
                            out.decision = "approved"
                            self.audit.record("tool.approved", phase="tool", tool=tool_name)
                        else:
                            out.decision = "denied"
                            result_text = f"[Denied by user] {answer}".rstrip()
                            self.audit.record("tool.denied", phase="tool", tool=tool_name,
                                              answer=str(answer)[:200])

        is_interaction = False
        if result_text is None:
            if not tool_name:
                result_text = "[Tool error] Tool call has an empty function name"
            elif tool_name == _batch.TOOL_NAME and (
                    self._allowed_tools is None or tool_name in self._allowed_tools):
                box: dict = {}
                async for ev in self._run_batch(tool_args, call_id, box, tool_round=tool_round,
                                                event_prefix=event_prefix, hooks=hooks,
                                                hook_ctx=hctx):
                    yield ev
                result_text = box.get("result", "")
            elif self._is_subagent_tool(tool_name):
                # Sub-agent tools are handled orchestrator-side
                subagent_events: list[dict] = []
                async with self.audit.aspan(
                    "tool", phase="subagent",
                    tool=tool_name, args=tool_args,
                    tool_round=tool_round,
                ):
                    try:
                        result_text = await self._handle_subagent_tool(
                            tool_name, tool_args, subagent_events,
                        )
                    except Exception as exc:
                        log.exception("subagent tool error: %s", tool_name)
                        result_text = f"[Tool error] {type(exc).__name__}: {exc}"
                for sev in subagent_events:
                    yield sev
            else:
                async with self.audit.aspan(
                    "tool", phase="tool",
                    tool=tool_name, args=tool_args,
                    tool_round=tool_round,
                ):
                    try:
                        early = self._take_early(call_id, tool_name, tool_args)
                        if early is not None:
                            self.audit.record("tool.early_used", phase="tool", tool=tool_name)
                            result_text = await early
                        else:
                            result_text = await self.dispatch_tool(tool_name, tool_args)
                    except Exception as exc:
                        log.exception("tool dispatch error: %s", tool_name)
                        result_text = f"[Tool error] {type(exc).__name__}: {exc}"

            if len(result_text) > _MAX_TOOL_RESULT_CHARS:
                result_text = result_text[:_MAX_TOOL_RESULT_CHARS] + _TOOL_RESULT_TRUNCATION_MSG

            is_interaction = bool(tool_name) and self._is_interaction_tool(tool_name)

        # Interaction tools execute on the user's browser — emit
        # the UI widget, then block until the user answers.
        if is_interaction and self.input_queue and conversation:
            ui_element = None
            try:
                parsed = json.loads(result_text)
                if isinstance(parsed, dict) and "ui_element" in parsed:
                    ui_element = parsed["ui_element"]
            except (json.JSONDecodeError, TypeError):
                pass

            if ui_element:
                # Persist tool_call NOW (before blocking) so refresh shows the question
                if not call_row_written:
                    self.chat.append(conversation, {
                        "role": "tool_call",
                        "content": json.dumps(
                            {"tool": tool_name, "args": tool_args},
                            ensure_ascii=False,
                        ),
                        "name": tool_name,
                    })
                    call_row_written = True

                # Save checkpoint before blocking so a crash can resume
                if checkpoint is not None:
                    cp = checkpoint()
                    cp["pending_interaction"] = {
                        "tool_name": tool_name,
                        "tool_args": tool_args,
                        "call_id": call_id,
                    }
                    self.chat.save_checkpoint(conversation, cp)

                from acai.orchestrator.approvals import can_park

                box = {}
                async for ev in self.ask_user(
                        ui_element, out=box, request_id=tool_name,
                        park=checkpoint is not None and can_park(conversation)):
                    yield ev
                result_text = box.get("answer", "")

        if hooks and tool_name and hctx is not None:
            new_result = await hooks.after_tool_execution(hctx, call, result_text)
            for ev in self._drain_hook_events(hctx, persist):
                yield ev
            if isinstance(new_result, str):
                result_text = new_result

        out.result = result_text
        out.tool_msg = {
            "role": "tool",
            "tool_call_id": call_id,
            "content": result_text,
        }

        if conversation:
            if not call_row_written:
                self.chat.append(conversation, {
                    "role": "tool_call",
                    "content": json.dumps(
                        {"tool": tool_name, "args": tool_args},
                        ensure_ascii=False,
                    ),
                    "name": tool_name,
                })
            self.chat.append(conversation, {
                "role": "tool_result",
                "content": result_text,
                "name": tool_name,
            })

        end_ev = {
            "event_type": _name("tool_end"),
            "data": {
                "conversation": self.conversation,
                "tool_name": tool_name,
                "result_preview": result_text[:2000],
                "result_chars": len(result_text),
                "call_id": call_id,
            },
        }
        resolve = getattr(self, "_resolve_tool_name", None)
        resolved = resolve(tool_name) if tool_name and resolve else tool_name
        if resolved != tool_name:  # the model used an alias (tool statistics)
            end_ev["data"]["resolved"] = resolved
        _push(end_ev)
        yield end_ev

    async def _run_batch(self, args: dict, parent_id: str, box: dict, **kwargs: Any) -> AsyncIterator[dict]:
        """Run the calls of a ``code_batch`` one after the other (see :mod:`acai.tasks.batch`).

        Each goes through :meth:`execute_tool_call` (allow-list, hooks, sandbox,
        audit) without conversation rows; *box* gets ``result``.
        """
        calls, err = _batch.parse_calls(args if isinstance(args, dict) else {})
        if err:
            box["result"] = f"[Tool error] {err}"
            return
        stop = args.get("stop_on_error", True) not in (False, "false", "False", 0)
        results: list[str] = []
        stopped_at = None
        self.audit.record("tool.batch", phase="tool", calls=len(calls))
        for i, (name, a) in enumerate(calls, 1):
            out = ToolCallOutcome()
            inner = {"id": _batch.call_id(parent_id, i), "type": "function",
                     "function": {"name": name, "arguments": json.dumps(a)}}
            async for ev in self.execute_tool_call(inner, out=out, persist=False, **kwargs):
                if isinstance(ev, dict) and isinstance(ev.get("data"), dict):
                    ev["data"]["batch"] = parent_id
                yield ev
            res = out.result if isinstance(out.result, str) else str(out.result or "")
            results.append(res)
            if stop and _batch.failed(res) and i < len(calls):
                stopped_at = i
                break
        box["result"] = _batch.format_results(calls, results, stopped_at)

    # ------------------------------------------------------------------
    # Human in the loop
    # ------------------------------------------------------------------

    def _remember_answer(self, tool_name: str, tool_args: dict, kind: str) -> None:
        """Save the rule an "always" / "never" answer given while parked means."""
        from acai.orchestrator.permissions import PermissionStore, remembered_rules

        ws = getattr(self.config, "workspace", "") if self.config else ""
        if not ws:
            return
        work = getattr(self, "_last_work", None) or {}
        store = PermissionStore(ws)
        for rule in remembered_rules(tool_name, tool_args,
                                     "allow" if kind == "always" else "deny",
                                     project=str(work.get("project", "") or "")):
            store.add(rule)

    def take_preset_answer(self, request_id: str) -> str | None:
        """Pop the answer given to *request_id* while the run was parked."""
        from acai.orchestrator.approvals import ANY_QUESTION

        for key in (request_id, ANY_QUESTION):
            if key in self.preset_answers:
                return self.preset_answers.pop(key)
        return None

    def _park(self, ui_element: dict, request_id: str, reason: str):
        """Stop the run until someone answers (see :mod:`acai.orchestrator.approvals`).

        The caller saved the run's state in the checkpoint before asking.
        """
        from acai.orchestrator.approvals import RunParked, mark_parked

        mark_parked(self.chat, self.conversation, request_id)
        if self.tracker and self.stream_id:
            self.tracker.push(self.stream_id, {
                "event_type": "waiting_for_input",
                "data": {"conversation": self.conversation, "parked": True},
            })
        raise RunParked(self.conversation, request_id, ui_element, reason)

    async def ask_user(self, ui_element: dict, *, out: dict,
                       request_id: str = "", park: bool = False) -> AsyncIterator[dict]:
        """Show *ui_element* to the user and wait for the answer.

        Yields the ``interaction`` (widget) and ``waiting_for_input``
        events; ``out["answer"]`` holds the answer text afterwards.

        An answer given while the run was parked (``preset_answers``) is
        used without asking.  With *park* (the caller saved the run's state
        in the conversation checkpoint) a run with nobody connected, or
        whose user doesn't answer in time, raises
        :class:`~acai.orchestrator.approvals.RunParked`.  Otherwise a
        headless run gets ``""`` and a timeout ``"[No response — timed out]"``.
        """
        from acai.orchestrator.approvals import can_park, request_id_of

        rid = request_id_of(ui_element, request_id)
        preset = self.take_preset_answer(rid)
        if preset is not None:
            out["answer"] = preset
            out["timed_out"] = False
            ev = {"event_type": "interaction_answered",
                  "data": {"conversation": self.conversation, "request_id": rid,
                           "answer": preset[:500]}}
            if self.tracker and self.stream_id:
                self.tracker.push(self.stream_id, ev)
            yield ev
            return
        parkable = park and self.chat is not None and can_park(self.conversation)
        if not self.input_queue or not self.conversation:
            if parkable:
                self._park(ui_element, rid, "no user connected")
            out["answer"] = ""
            out["timed_out"] = False
            return

        def _push(ev: dict) -> None:
            if self.tracker and self.stream_id:
                self.tracker.push(self.stream_id, ev)

        # Emit SSE so the frontend renders the widget
        interaction_ev = {
            "event_type": "interaction",
            "data": {"ui_element": ui_element},
        }
        _push(interaction_ev)
        yield interaction_ev

        # Tell frontend we're waiting on the user, not processing
        wait_ev = {
            "event_type": "waiting_for_input",
            "data": {"conversation": self.conversation},
        }
        _push(wait_ev)
        yield wait_ev

        from acai.orchestrator.input_queue import InputRequest
        request = InputRequest(
            conversation_id=self.conversation,
            request_id=rid,
            question=ui_element.get("question", ui_element.get("message", "")),
            options=ui_element.get("options", []),
        )
        if parkable:
            self.waiting_on = (rid, ui_element)
        try:
            response = await self.input_queue.wait_for_input(self.conversation, request)
            self.waiting_on = None
            out["answer"] = response.get("text", "")
            out["timed_out"] = False
        except TimeoutError:
            self.waiting_on = None
            if parkable:
                self._park(ui_element, rid, "no answer within the input timeout")
            out["answer"] = "[No response — timed out]"
            out["timed_out"] = True

    # ------------------------------------------------------------------
    # Context compression
    # ------------------------------------------------------------------

    async def compress_message_list(
        self, messages: list[dict], *, threshold: float = 0.60, keep_recent: int = 6,
    ) -> tuple[list[dict], bool]:
        """Summarise old turns of *messages* when they exceed *threshold* of the
        active provider's context window → ``(messages, compressed)``.

        Tool rows are folded into text first (as for prompts), so the summary
        keeps what the agent learned from its tools.  Pure: nothing is
        persisted.  The LLM call runs in a thread so the event loop keeps
        streaming.  ``threshold=0`` compresses whenever there is more than
        *keep_recent* + 2 messages.
        """
        import asyncio

        from acai.orchestrator.agent_store import (
            compress_messages, fold_tool_history, needs_compression,
        )
        from acai.provider import create_llm

        eligible = fold_tool_history(list(messages or []))
        if not eligible:
            return eligible, False
        active_prov = self.config.active_provider()
        ctx_window = active_prov.context_window or 128000
        if not needs_compression(eligible, ctx_window, threshold=threshold, keep_recent=keep_recent):
            return eligible, False
        llm = create_llm(active_prov)
        return await asyncio.to_thread(
            compress_messages, eligible, ctx_window, llm,
            threshold=threshold, keep_recent=keep_recent,
        )

    def _remember_summary(self, conv: str, messages: list[dict], work: dict) -> None:
        """Index the new compaction summary in memory (the Python graphs' twin of the
        ``remember_summary`` node).  Never fails the turn."""
        from acai.memory import service as memory

        try:
            summary = memory.summary_of(messages)
            if not summary or not memory.enabled():
                return
            title = (self.chat.get_meta(conv) or {}).get("title", "") if self.chat else ""
            memory.remember_summary(getattr(self.config, "workspace", ""), conv, summary,
                                    project=work.get("project", "") or "", title=title or "")
        except Exception:
            log.exception("could not index the summary of %s", conv)

    async def _try_compress_conversation(self, work: dict, *, threshold: float = 0.60,
                                         keep_recent: int = 6) -> dict | None:
        """Compress the stored conversation if it's approaching the context limit.

        Uses :meth:`compress_message_list`, then replaces the conversation on
        disk so subsequent reads get the compressed version.  Returns a
        ``context_compressed`` event dict if compression occurred, or ``None``.
        """
        conv = self.conversation or work.get("conversation", "")
        if not conv:
            return None
        messages = self.chat.read(conv)
        if not messages:
            return None

        try:
            compressed, did_compress = await self.compress_message_list(
                messages, threshold=threshold, keep_recent=keep_recent)
        except Exception:
            log.exception("Compression failed for conversation %s", conv)
            return None
        if not did_compress:
            return None
        log.info("Compressed conversation %s: %d → %d messages", conv, len(messages), len(compressed))

        try:
            self.chat.write(conv, compressed)
        except Exception:
            log.exception("Failed to persist compressed conversation %s", conv)
            return None

        self._remember_summary(conv, compressed, work)

        ev = {
            "event_type": "context_compressed",
            "data": {
                "conversation": conv,
                "original_messages": len(messages),
                "compressed_messages": len(compressed),
            },
        }
        if self.tracker and self.stream_id:
            self.tracker.push(self.stream_id, ev)

        self.audit.record(
            "context.compressed", phase="prepare",
            original=len(messages), compressed=len(compressed),
        )
        return ev

    # ------------------------------------------------------------------
    # run — abstract, subclasses must override
    # ------------------------------------------------------------------

    async def run(self, work: dict) -> AsyncIterator[dict]:
        """Execute the task graph.  Yields SSE event dicts.

        Subclasses must override this method.
        """
        raise NotImplementedError("Subclass TaskGraph and implement run()")
        yield  # type: ignore[misc]  # pragma: no cover
