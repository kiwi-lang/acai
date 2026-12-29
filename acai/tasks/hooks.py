"""Agent-loop callbacks (hooks) for :meth:`TaskGraph.tool_loop`.

A hook sees the agent loop at fixed points and may change what happens:

* ``before_agent_loop(ctx, payload)`` / ``after_agent_loop(ctx, result)``
* ``before_llm_call(ctx, payload)`` — return a new payload to change the
  messages, tools or options sent to the model (context engineering).
* ``after_llm_call(ctx, acc)`` — inspect or edit the reply (``acc.text``,
  ``acc.tool_calls``).
* ``before_tool_execution(ctx, call)`` — return a :class:`ToolDecision`:
  run the tool (``allow``), skip it with a given result (``skip``), or ask
  the user first (``ask``; a refusal becomes ``[Denied by user] …``).
* ``after_tool_execution(ctx, call, result)`` — return a new result text
  (e.g. to redact or to recover from an error).

Every method is optional (the base class does nothing).  Hooks may append
client events to ``ctx.events``; the loop yields them right after the call.

In a hand-built workflow loop the same points are simply nodes wired
between the steps; hooks exist for the packaged ``agent_loop`` /
``tool_followup_loop`` nodes and the Python graphs, which run the loop
internally.  Hooks are named in ``AgentDef.hooks`` or in an ``agent_loop``
node's ``hooks`` config, as a name or ``{"name": ..., "config": {...}}``.
Plugins add their own with :func:`register_hook`.
"""

from __future__ import annotations

import fnmatch
import json
import re
import logging
from dataclasses import dataclass, field
from typing import Any, Callable

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class HookContext:
    """What a hook knows about the loop it runs in."""

    graph: Any
    agent: str = ""
    conversation: str = ""
    tool_round: int = 0
    #: Free-form state shared by all hooks for the duration of one loop.
    state: dict = field(default_factory=dict)
    #: Client events a hook wants to emit; drained by the loop.
    events: list = field(default_factory=list)

    def emit(self, event_type: str, data: dict | None = None) -> None:
        self.events.append({"event_type": event_type, "data": dict(data or {})})


@dataclass
class ToolDecision:
    """What to do with one tool call (see :meth:`LoopHooks.before_tool_execution`)."""

    action: str = "allow"          # allow | skip | ask | deny
    result: str = ""               # tool result to use for skip / deny
    question: str = ""             # prompt shown to the user for ask
    args: dict | None = None       # replacement arguments for allow
    #: answer buttons for ask (default Approve / Deny)
    options: list | None = None
    #: called with the user's answer to an ask (e.g. to save an "always" rule)
    remember: Any = None

    @classmethod
    def allow(cls, args: dict | None = None) -> "ToolDecision":
        return cls("allow", args=args)

    @classmethod
    def skip(cls, result: str) -> "ToolDecision":
        return cls("skip", result=result)

    @classmethod
    def deny(cls, reason: str = "") -> "ToolDecision":
        return cls("deny", result=f"[Denied] {reason}".rstrip())

    @classmethod
    def ask(cls, question: str = "") -> "ToolDecision":
        return cls("ask", question=question)


def tool_call_parts(call: dict) -> tuple[str, dict]:
    """Return ``(name, args)`` of an OpenAI-style tool call.

    Broken JSON is repaired when it can be (:func:`parse_tool_args`); what
    cannot be read gives ``{}`` (see :func:`tool_call_args` for the status).
    """
    name, args, _ = tool_call_args(call)
    return name, args


def tool_call_args(call: dict) -> tuple[str, dict, str]:
    """``(name, args, status)``; status is ``ok`` | ``repaired`` | ``invalid``."""
    fn = call.get("function", {}) if isinstance(call, dict) else {}
    name = fn.get("name", "") or ""
    args, status = parse_tool_args(fn.get("arguments", "{}"))
    return name, args, status


def parse_tool_args(raw: Any) -> tuple[dict, str]:
    """Parse tool-call arguments, repairing the usual model mistakes.

    Handles code fences, text around the object, trailing commas, Python
    literals (single quotes, ``True`` / ``None``), unclosed brackets or
    strings at the end (a cut-off reply), and an object encoded twice.
    Returns ``(args, status)`` with status ``ok`` | ``repaired`` | ``invalid``.
    """
    if isinstance(raw, dict):
        return raw, "ok"
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return {}, "ok"
    if not isinstance(raw, str):
        return {}, "invalid"
    try:
        val = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        val = _repair_json(raw)
        if isinstance(val, dict):
            return val, "repaired"
        return {}, "invalid"
    if isinstance(val, dict):
        return val, "ok"
    if isinstance(val, str):  # '"{\"a\": 1}"': encoded twice
        inner, status = parse_tool_args(val)
        return (inner, "repaired") if status != "invalid" else ({}, "invalid")
    return {}, "invalid"


def _repair_json(raw: str) -> Any:
    import ast
    import re

    text = raw.strip()
    fence = re.match(r"^```[a-zA-Z]*\s*(.*?)\s*```$", text, re.S)
    if fence:
        text = fence.group(1).strip()
    start = text.find("{")
    if start < 0:
        return None
    text = text[start:]
    candidates = [text]
    end = text.rfind("}")
    if end >= 0:
        candidates.append(text[:end + 1])
    for cand in candidates:
        for attempt in (cand, re.sub(r",\s*([}\]])", r"\1", cand)):
            try:
                return json.loads(attempt)
            except (json.JSONDecodeError, TypeError):
                pass
            try:
                val = ast.literal_eval(attempt)
                if isinstance(val, dict):
                    return json.loads(json.dumps(val, default=str))
            except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
                pass
    return _close_truncated(text)


def _close_truncated(text: str) -> Any:
    """Close the strings and brackets a cut-off reply left open."""
    stack: list[str] = []
    in_str = escaped = False
    for ch in text:
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]" and stack:
            stack.pop()
    if not stack and not in_str:
        return None
    fixed = text + ('"' if in_str else "")
    fixed = fixed.rstrip().rstrip(",")
    if fixed.endswith(":"):
        fixed += " null"
    fixed += "".join(reversed(stack))
    try:
        return json.loads(fixed)
    except (json.JSONDecodeError, TypeError):
        return None


# ---------------------------------------------------------------------------
# Base class + chain
# ---------------------------------------------------------------------------

class LoopHooks:
    """Base class: every callback is a no-op."""

    name: str = ""

    def __init__(self, config: dict | None = None):
        self.config = dict(config or {})

    async def before_agent_loop(self, ctx: HookContext, payload: dict) -> dict | None:
        return None

    async def after_agent_loop(self, ctx: HookContext, result: Any) -> None:
        return None

    async def before_llm_call(self, ctx: HookContext, payload: dict) -> dict | None:
        return None

    async def after_llm_call(self, ctx: HookContext, acc: Any) -> None:
        return None

    async def before_tool_execution(self, ctx: HookContext, call: dict) -> ToolDecision | None:
        return None

    async def after_tool_execution(self, ctx: HookContext, call: dict, result: str) -> str | None:
        return None

    def preview(self, ctx: HookContext, call: dict) -> str:
        """What :meth:`before_tool_execution` would decide, without asking
        anyone: ``allow`` | ``deny`` | ``ask``.  Used to start a tool early or
        next to others; a hook that may stop a call says so here."""
        return "allow"


class HookChain(LoopHooks):
    """Run several hooks in order.

    Payload / result rewrites are threaded through the chain.  For
    ``before_tool_execution`` the first decision that is not ``allow``
    wins; an ``allow`` with new arguments replaces the call's arguments
    for the hooks after it.
    """

    name = "chain"

    def __init__(self, hooks: list[LoopHooks] | None = None):
        super().__init__()
        self.hooks: list[LoopHooks] = [h for h in (hooks or []) if h is not None]

    def __bool__(self) -> bool:
        return bool(self.hooks)

    def __len__(self) -> int:
        return len(self.hooks)

    async def before_agent_loop(self, ctx, payload):
        changed = None
        for h in self.hooks:
            new = await h.before_agent_loop(ctx, changed or payload)
            if isinstance(new, dict):
                changed = new
        return changed

    async def after_agent_loop(self, ctx, result):
        for h in self.hooks:
            await h.after_agent_loop(ctx, result)

    async def before_llm_call(self, ctx, payload):
        changed = None
        for h in self.hooks:
            new = await h.before_llm_call(ctx, changed or payload)
            if isinstance(new, dict):
                changed = new
        return changed

    async def after_llm_call(self, ctx, acc):
        for h in self.hooks:
            await h.after_llm_call(ctx, acc)

    async def before_tool_execution(self, ctx, call):
        args_override = None
        for h in self.hooks:
            cur = call
            if args_override is not None:
                cur = {**call, "function": {**call.get("function", {}),
                                            "arguments": json.dumps(args_override)}}
            decision = await h.before_tool_execution(ctx, cur)
            if decision is None:
                continue
            if decision.action == "allow":
                if decision.args is not None:
                    args_override = decision.args
                continue
            return decision
        if args_override is not None:
            return ToolDecision.allow(args_override)
        return None

    def preview(self, ctx, call):
        seen = {h.preview(ctx, call) for h in self.hooks}
        return "ask" if "ask" in seen else "deny" if "deny" in seen else "allow"

    async def after_tool_execution(self, ctx, call, result):
        changed = None
        for h in self.hooks:
            new = await h.after_tool_execution(ctx, call, changed if changed is not None else result)
            if isinstance(new, str):
                changed = new
        return changed


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_HOOKS: dict[str, Callable[[dict], LoopHooks]] = {}


def register_hook(name: str, factory: Callable[[dict], LoopHooks]) -> None:
    """Register a hook factory under *name* (``factory(config) -> LoopHooks``)."""
    if not name:
        raise ValueError("hook name must be non-empty")
    _HOOKS[name] = factory


def registered_hooks() -> list[str]:
    return sorted(_HOOKS)


def create_hook(spec: Any) -> LoopHooks | None:
    """Build a hook from ``"name"`` or ``{"name": ..., "config": {...}}``.

    A :class:`LoopHooks` instance is returned as is.  Unknown names are
    logged and ignored (``None``), so a stale agent definition never
    breaks a turn.
    """
    if isinstance(spec, LoopHooks):
        return spec
    if isinstance(spec, str):
        name, config = spec, {}
    elif isinstance(spec, dict):
        name = str(spec.get("name", ""))
        config = spec.get("config") or {k: v for k, v in spec.items() if k != "name"}
    else:
        return None
    factory = _HOOKS.get(name)
    if factory is None:
        log.warning("unknown loop hook %r ignored (known: %s)", name, ", ".join(registered_hooks()))
        return None
    return factory(dict(config))


def build_chain(specs: list | None) -> HookChain:
    return HookChain([create_hook(s) for s in (specs or [])])


# ---------------------------------------------------------------------------
# Built-in hooks
# ---------------------------------------------------------------------------

_RISKY_PERMISSIONS = {"execute", "write"}


class ApprovalHook(LoopHooks):
    """Ask the user before running risky tools (human in the loop).

    Config:

    * ``mode`` — ``all`` (every tool), ``execute`` / ``write`` (tools with
      that permission), ``risky`` (execute or write; the default) or
      ``tools`` (only the patterns in ``tools``).
    * ``tools`` — tool-name glob patterns that always need approval.
    * ``allow`` — tool-name glob patterns that never do.
    """

    name = "approval"

    def _permissions(self, ctx: HookContext, tool: str) -> set[str]:
        registry = getattr(ctx.graph, "tool_registry", None)
        if registry is None:
            return set()
        td = None
        try:
            td = registry.get(tool)
        except Exception:  # noqa: BLE001 — registries differ; no permissions known
            td = None
        return set(getattr(td, "permissions", ()) or ())

    def needs_approval(self, ctx: HookContext, tool: str) -> bool:
        if any(fnmatch.fnmatch(tool, p) for p in self.config.get("allow", []) or []):
            return False
        if any(fnmatch.fnmatch(tool, p) for p in self.config.get("tools", []) or []):
            return True
        mode = str(self.config.get("mode", "risky"))
        if mode == "all":
            return True
        if mode == "tools":
            return False
        perms = self._permissions(ctx, tool)
        if not perms:
            # Unknown permissions: be safe with anything that looks like a shell.
            perms = {"execute"} if tool.startswith(("shell", "code_run", "python")) else set()
        wanted = _RISKY_PERMISSIONS if mode == "risky" else {mode}
        return bool(perms & wanted)

    def _project(self, ctx: HookContext) -> str:
        work = getattr(ctx.graph, "_last_work", None) or {}
        return str(work.get("project", "") or "") if isinstance(work, dict) else ""

    def _store(self, ctx: HookContext):
        from acai.orchestrator.permissions import PermissionStore
        ws = getattr(getattr(ctx.graph, "config", None), "workspace", "") or ""
        return PermissionStore(ws) if ws and self.config.get("saved_rules", True) else None

    def _rules(self, ctx: HookContext) -> list:
        from acai.orchestrator.permissions import Rule
        rules = [r for r in (Rule.of(x, "config") for x in self.config.get("rules") or [])
                 if r is not None]
        store = self._store(ctx)
        if store is not None:
            rules.extend(store.rules())
        return rules

    def _remember(self, ctx: HookContext, tool: str, args: dict, answer: Any) -> None:
        from acai.orchestrator.permissions import answer_kind, remembered_rules
        kind = answer_kind(answer)
        store = self._store(ctx)
        if not kind or store is None:
            return
        action = "allow" if kind == "always" else "deny"
        for rule in remembered_rules(tool, args, action, project=self._project(ctx)):
            store.add(rule)
            log.info("permission rule saved: %s %s %r", action, rule.tool, rule.match)

    def preview(self, ctx, call):
        from acai.orchestrator.permissions import decide
        tool, args = tool_call_parts(call)
        if not tool:
            return "allow"
        d = decide(self._rules(ctx), tool, args, project=self._project(ctx))
        if d.action in ("allow", "deny", "ask"):
            return d.action
        return "ask" if self.needs_approval(ctx, tool) else "allow"

    async def before_tool_execution(self, ctx, call):
        from acai.orchestrator.permissions import decide
        tool, args = tool_call_parts(call)
        if not tool:
            return None
        d = decide(self._rules(ctx), tool, args, project=self._project(ctx))
        if d.action == "allow":
            return None
        if d.action == "deny":
            why = d.rule.reason if d.rule and d.rule.reason else (
                f"blocked by the permission rule {d.rule.tool} {d.rule.match!r}" if d.rule else "")
            return ToolDecision.deny(why)
        if d.action != "ask" and not self.needs_approval(ctx, tool):
            return None
        preview = json.dumps(args, ensure_ascii=False)
        if len(preview) > 600:
            preview = preview[:600] + "…"
        decision = ToolDecision.ask(f"Allow `{tool}` to run?\n\n{preview}")
        if self._store(ctx) is not None:
            decision.options = list(APPROVAL_OPTIONS_ALWAYS)
            decision.remember = lambda answer, _t=tool, _a=dict(args): self._remember(
                ctx, _t, _a, answer)
        return decision


#: Approval buttons when answers can be saved as rules.
APPROVAL_OPTIONS_ALWAYS = (
    {"id": "yes", "label": "Approve"},
    {"id": "always", "label": "Always allow"},
    {"id": "no", "label": "Deny"},
)


class ContextWindowHook(LoopHooks):
    """Context engineering example: shorten old tool results before each call.

    Config: ``keep_recent`` (tool messages left untouched, default 4),
    ``max_chars`` (older tool results are cut to this, default 400) and
    ``dedupe`` (an older result equal to a later one is replaced by a note,
    default on).  No model call: this is pruning, not summarizing.
    """

    name = "context_window"

    async def before_llm_call(self, ctx, payload):
        keep = int(self.config.get("keep_recent", 4))
        limit = int(self.config.get("max_chars", 400))
        msgs = list(payload.get("messages", []))
        tool_idx = [i for i, m in enumerate(msgs) if isinstance(m, dict) and m.get("role") == "tool"]
        old = tool_idx[:-keep] if keep > 0 else tool_idx
        changed = False
        if self.config.get("dedupe", True):
            # an older result identical to a later one says nothing new
            later: set[str] = set()
            for i in reversed(tool_idx):
                content = msgs[i].get("content")
                if not isinstance(content, str) or len(content) < 200:
                    continue
                if content in later and i in old:
                    msgs[i] = {**msgs[i], "content": "[same output as a later call of this tool]"}
                    changed = True
                later.add(content)
        for i in old:
            content = msgs[i].get("content")
            if isinstance(content, str) and len(content) > limit:
                msgs[i] = {**msgs[i], "content": content[:limit] + " …[trimmed]"}
                changed = True
        if not changed:
            return None
        return {**payload, "messages": msgs}


class WorkflowHook(LoopHooks):
    """Run a workflow (blueprint) at hook points.

    Config maps hook points to workflow ids: ``on_before_llm``,
    ``on_after_llm``, ``on_before_tool``, ``on_after_tool``, ``on_start``,
    ``on_end``.  The hook workflow's Start node exposes the hook inputs
    (``payload`` / ``call`` / ``result``) and a *Hook Return* node gives
    back the new value (see :mod:`acai.tasks.nodes_hooks`).
    """

    name = "workflow"

    async def _run(self, ctx: HookContext, point: str, inputs: dict) -> dict:
        wf_id = self.config.get(point)
        if not wf_id:
            return {}
        from acai.tasks.nodes_hooks import run_hook_workflow

        return await run_hook_workflow(ctx, str(wf_id), point, inputs)

    async def before_agent_loop(self, ctx, payload):
        out = await self._run(ctx, "on_start", {"payload": payload})
        return out.get("payload") if isinstance(out.get("payload"), dict) else None

    async def after_agent_loop(self, ctx, result):
        await self._run(ctx, "on_end", {"text": getattr(result, "text", "")})

    async def before_llm_call(self, ctx, payload):
        out = await self._run(ctx, "on_before_llm", {"payload": payload,
                                                     "messages": payload.get("messages", [])})
        if isinstance(out.get("payload"), dict):
            return out["payload"]
        if isinstance(out.get("messages"), list):
            return {**payload, "messages": out["messages"]}
        return None

    async def after_llm_call(self, ctx, acc):
        out = await self._run(ctx, "on_after_llm", {"text": acc.text, "tool_calls": acc.tool_calls})
        if isinstance(out.get("text"), str):
            acc.text = out["text"]
        if isinstance(out.get("tool_calls"), list):
            acc.tool_calls = out["tool_calls"]

    async def before_tool_execution(self, ctx, call):
        out = await self._run(ctx, "on_before_tool", {"call": call})
        action = out.get("action")
        if action in ("skip", "deny"):
            return ToolDecision(action, result=str(out.get("result", "")))
        if action == "ask":
            return ToolDecision.ask(str(out.get("result", "") or ""))
        if isinstance(out.get("args"), dict):
            return ToolDecision.allow(out["args"])
        return None

    async def after_tool_execution(self, ctx, call, result):
        out = await self._run(ctx, "on_after_tool", {"call": call, "result": result})
        return out.get("result") if isinstance(out.get("result"), str) else None


#: tools that change files: a call of one starts a new "epoch" (results may differ after it)
_WRITE_TOOL_PARTS = ("edit_file", "write_file", "apply_patch", "delete_file", "make_directory",
                     "move_file", "copy_file", "rename", "git_commit", "git_checkout", "git_merge",
                     "git_reset", "git_stash", "git_apply", "notebook_edit", "create_file")
#: shell commands that may write (redirections to /dev/null and 2>&1 are taken out first)
_SHELL_WRITE_RE = re.compile(
    r"(>|\btee\b|\bsed\s+(-[a-zA-Z]*\s+)*-i|\bperl\s+-[a-zA-Z]*i|\bmv\b|\bcp\b|\brm\b|"
    r"\bpatch\b|\btouch\b|\bmkdir\b|\bpython[0-9.]*\b|\bnode\b|\bpip\b|\bnpm\b|"
    r"\bgit\s+(apply|checkout|commit|merge|reset|stash|restore|am|cherry-pick|rebase|pull|switch)\b)")
_SHELL_NULL_RE = re.compile(r"[0-9&]?>\s*/dev/null|[0-9]?>&[0-9]")


def call_may_write(name: str, args: dict) -> bool:
    """True when a tool call may change files (an edit, or a shell command that may write)."""
    low = (name or "").lower()
    if any(p in low for p in _WRITE_TOOL_PARTS):
        return True
    if low.startswith("shell") or "bash" in low or "run_script" in low or low.endswith("_exec"):
        text = " ".join(str(args.get(k) or "") for k in ("command", "script", "cmd", "code"))
        return bool(_SHELL_WRITE_RE.search(_SHELL_NULL_RE.sub(" ", text)))
    return False


_VOLATILE = [
    # shell scripts ACAI writes per call (/tmp/acai-script-x28_80jg.sh) and other temp names
    (re.compile(r"/tmp/[\w.-]*?(?:tmp|acai|script)[\w.-]*"), "/tmp/<tmp>"),
    # "line 3: 52229 Bus error", "[1] 52229", "pid 52229", "(pid=52229)"
    (re.compile(r"(line \d+: )\d+(?= )"), r"\1<pid>"),
    (re.compile(r"\b(pid|PID|process)[ =:]+\d+"), r"\1 <pid>"),
    (re.compile(r"\b0x[0-9a-fA-F]{6,}\b"), "0x<addr>"),
    # clock times and durations: 21:49:38(.123), "1.23 sec", "took 12ms"
    (re.compile(r"\b\d{1,2}:\d{2}:\d{2}(?:[.,]\d+)?\b"), "<time>"),
    (re.compile(r"\b\d+(?:\.\d+)?\s*(?:sec|secs|seconds|s|ms)\b"), "<dur>"),
]


def stable_result(text: str) -> str:
    """*text* without what changes on every run of the same command (temp file
    names, process ids, addresses, clock times, durations): two runs of one
    test script that crash the same way compare equal (lython 5957e84a ran
    one script 400+ times, 2026-12-28; each result carried a new pid)."""
    for rx, sub in _VOLATILE:
        text = rx.sub(sub, text)
    return text


class LoopGuardHook(LoopHooks):
    """Stop an agent from repeating tool calls (doom loops).

    A call is the same when its tool and arguments are equal.  The guard
    remembers every call of the loop, not only the last one: small models
    cycle (A, B, A, B, ...) as often as they repeat one call.  Calls are
    counted per *epoch*: a call that may change files (an edit, a shell
    command that may write) starts a new one, so a build or a test run after
    an edit is never a repeat.

    Within one epoch, the ``warn_after``-th identical call with the same
    result (default 2) carries a note; from the ``block_after``-th (default 3)
    the call is not run and the model gets the earlier result back with the
    note (event ``loop_detected``).  After ``stop_after`` blocked calls in
    the loop (default 12) the guard asks the loop to stop
    (``ctx.state["loop_guard"]["stop"]``): the run ends as if it hit its
    tool-round cap, and a ticket run gets its wrap-up turn.  Calls whose
    result changes (polling a job, waiting on a file) are not blocked until
    ``max_same`` (default 10) runs of the same call in one epoch: a flaky
    test whose output flips between two results is a loop too.  Results are
    compared without temp names, pids, addresses and times
    (:func:`stable_result`).

    The tool loop adds this hook by default; ``{"name": "loop_guard",
    "enabled": false}`` in an agent's hooks turns it off.
    """

    name = "loop_guard"

    @staticmethod
    def signature(call: dict) -> str:
        name, args = tool_call_parts(call)
        return name + "\x00" + json.dumps(args, sort_keys=True, default=str)

    def _state(self, ctx: HookContext) -> dict:
        return ctx.state.setdefault("loop_guard", {"epoch": 0, "seen": {}, "blocked": 0,
                                                   "stop": ""})

    def _repeat_of(self, st: dict, sig: str) -> dict | None:
        e = st["seen"].get(sig)
        return e if e is not None and e["epoch"] == st["epoch"] else None

    def _over_cap(self, e: dict | None) -> bool:
        cap = int(self.config.get("max_same", 10))
        return cap > 0 and e is not None and e.get("runs", 0) >= cap

    def preview(self, ctx, call):
        st = self._state(ctx)
        block = int(self.config.get("block_after", 3))
        e = self._repeat_of(st, self.signature(call))
        if block > 0 and e is not None and e["count"] >= block - 1 or self._over_cap(e):
            return "deny"
        return "allow"

    async def before_tool_execution(self, ctx, call):
        st = self._state(ctx)
        block = int(self.config.get("block_after", 3))
        e = self._repeat_of(st, self.signature(call))
        capped = self._over_cap(e)
        if not capped and (block <= 0 or e is None or e["count"] < block - 1):
            return None
        assert e is not None
        e["count"] += 1
        st["blocked"] += 1
        name, _ = tool_call_parts(call)
        stop_after = int(self.config.get("stop_after", 12))
        if stop_after > 0 and st["blocked"] >= stop_after and not st["stop"]:
            st["stop"] = (f"{st['blocked']} repeated tool calls were refused (the last: {name}); "
                          "the run is looping")
        ctx.emit("warning", {"kind": "loop_detected", "tool": name, "count": e["count"],
                             "blocked": st["blocked"], "capped": capped,
                             "message": f"{name} called {e['count']} times with the same "
                                        "arguments since the last file change; not run"})
        earlier = e["result"]
        if len(earlier) > 3000:
            earlier = earlier[:3000] + "\n[... cut: the rest is the same as before]"
        if capped:
            return ToolDecision.skip(
                f"[Loop guard] Not run: you already ran {name} with these exact arguments "
                f"{e['runs']} times since your last file change. Running it again tells you "
                "nothing new (when its result changes between runs, it is flaky: note that "
                "and move on). Use what you have, change something, or write your answer. "
                f"Its last result:\n\n{earlier}")
        return ToolDecision.skip(
            f"[Loop guard] Not run: you already called {name} with these exact arguments "
            f"{e['count'] - 1} times since your last file change, and it gave the same result "
            "each time. Its result is below. Do not call it again: use it, or try something "
            f"else (another file, another search, or write your answer).\n\n{earlier}")

    async def after_tool_execution(self, ctx, call, result):
        st = self._state(ctx)
        if not isinstance(result, str) or result.startswith("[Loop guard]"):
            return None
        name, args = tool_call_parts(call)
        if call_may_write(name, args):
            st["epoch"] += 1
            return None
        sig = self.signature(call)
        digest = hash(stable_result(result))
        e = self._repeat_of(st, sig)
        if e is not None and e["hash"] == digest:
            e["count"] += 1
            e["runs"] = e.get("runs", 1) + 1
        else:
            runs = e.get("runs", 1) + 1 if e is not None else 1
            e = st["seen"][sig] = {"hash": digest, "epoch": st["epoch"], "count": 1,
                                   "result": result, "runs": runs}
        warn = int(self.config.get("warn_after", 2))
        if warn > 0 and e["count"] >= warn:
            if e["count"] == warn:
                ctx.emit("warning", {"kind": "loop_repeat", "tool": name, "count": e["count"],
                                     "message": f"{name} repeated with the same result"})
            return (f"{result}\n\n[Loop guard] You already ran this exact {name} call "
                    f"{e['count'] - 1} time(s) since your last file change and got this same "
                    "result. Do not repeat it: use the result or change approach.")
        return None


class ToolOutputHook(LoopHooks):
    """Keep long tool results out of the context: spill them to a file.

    A result longer than ``max_chars`` (default 12000) is saved under
    ``<workspace>/tool-output/`` and replaced by its head and tail with a
    note; the agent gets a ``tool_output_read(id, offset, limit)`` tool to
    page through the saved text.  No model call.
    """

    name = "tool_output"

    async def before_agent_loop(self, ctx, payload):
        from acai.tasks import tool_output

        tools = list(payload.get("tools") or [])
        if any((t.get("function") or {}).get("name") == tool_output.TOOL_NAME for t in tools):
            return None
        return {**payload, "tools": tools + [tool_output.tool_def()]}

    async def after_tool_execution(self, ctx, call, result):
        from acai.tasks import tool_output

        name, _ = tool_call_parts(call)
        limit = int(self.config.get("max_chars", 12000))
        if name in (tool_output.TOOL_NAME, "code_batch") or not isinstance(result, str) or len(result) <= limit:
            # a batch's calls went through this hook one by one
            return None
        graph = ctx.graph
        workspace = getattr(getattr(graph, "config", None), "workspace", "") or ""
        if not workspace:
            return None
        ref = tool_output.spill(workspace, ctx.conversation, result)
        return tool_output.excerpt(result, ref, limit)


register_hook("approval", ApprovalHook)
register_hook("loop_guard", LoopGuardHook)
register_hook("tool_output", ToolOutputHook)
register_hook("permissions", ApprovalHook)  # same hook; reads like a rule set in configs
register_hook("context_window", ContextWindowHook)
register_hook("workflow", WorkflowHook)
