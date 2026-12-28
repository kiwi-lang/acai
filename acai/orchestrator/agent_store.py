"""Agent definitions, persistence, and Jinja2 task hydration.

Built-in agents ship as files under ``acai/agents/<name>/``.
User customisations live in ``workspace/agents/<name>/``.

Each agent directory contains:
- ``definition.json`` -- serialised :class:`AgentDef`
- ``system.j2``       -- Jinja2 template that produces the LLM context

The workspace layer *shadows* the built-in layer: saving or editing a
built-in agent writes a copy to ``workspace/agents/`` (copy-on-write).
Deleting the workspace copy reveals the built-in again.
"""

from __future__ import annotations

import json
import logging
import os
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import jinja2

from acai.provider.base import UI_ONLY_KEYS

log = logging.getLogger(__name__)

_PACKAGE_AGENTS_DIR = str(Path(__file__).resolve().parent.parent / "agents")


def _read(path: str) -> str:
    with open(path) as f:
        return f.read()


# ------------------------------------------------------------------
# Dataclasses
# ------------------------------------------------------------------

@dataclass
class AgentDef:
    id: str = ""
    name: str = ""
    description: str = ""
    role: str = "worker"
    avatar: str = ""
    provider: str = "auto"
    output_format: str = "messages"
    model_overrides: dict = field(default_factory=dict)
    system_template: str = "system.j2"
    context_sources: list[str] = field(default_factory=list)
    tools: list[str] = field(default_factory=list)
    tool_permissions: list[str] = field(default_factory=lambda: ["read"])
    resource_permissions: list[str] = field(default_factory=list)
    scope: str = "global"
    uses_sandbox: bool = True
    max_iterations: int = 20
    approval_required: bool = False
    #: Agent-loop callbacks (acai.tasks.hooks): names or {"name", "config"}.
    hooks: list = field(default_factory=list)
    compressor: str = "compressor"
    complexity: str = "medium"
    model_set: str = ""
    provider_allow: list[str] = field(default_factory=list)
    provider_forbid: list[str] = field(default_factory=list)
    created_at: str = ""
    tags: list[str] = field(default_factory=list)
    #: Extra guidance appended to the rendered system prompt (e.g. accepted
    #: self-improvement proposals); works with any template.
    system_append: str = ""
    builtin: bool = field(default=False, repr=False, compare=False)

    def __post_init__(self):
        if not self.id:
            self.id = uuid.uuid4().hex[:12]
        if not self.created_at:
            self.created_at = datetime.now(timezone.utc).isoformat()
        # Migrate legacy per-agent sandbox dicts to boolean flag
        if isinstance(self.uses_sandbox, dict):
            self.uses_sandbox = self.uses_sandbox.get("type", "none") != "none"

    def is_provider_allowed(self, provider_name: str) -> bool:
        """Check whether *provider_name* passes the allow/forbid lists.

        Rules (evaluated in order):
        1. If provider_forbid is non-empty and the name is in it → blocked.
        2. If provider_allow is non-empty and the name is NOT in it → blocked.
        3. Otherwise → allowed.
        """
        if self.provider_forbid and provider_name in self.provider_forbid:
            return False
        if self.provider_allow and provider_name not in self.provider_allow:
            return False
        return True

    def to_dict(self) -> dict:
        d = asdict(self)
        d["builtin"] = self.builtin
        return d

    @classmethod
    def from_dict(cls, d: dict) -> AgentDef:
        d = dict(d)
        d.pop("builtin", None)
        # Migrate legacy "sandbox" dict to "uses_sandbox" bool
        if "sandbox" in d and "uses_sandbox" not in d:
            sb = d.pop("sandbox")
            if isinstance(sb, dict):
                d["uses_sandbox"] = sb.get("type", "none") != "none"
            elif isinstance(sb, bool):
                d["uses_sandbox"] = sb
        return cls(**d)


# ------------------------------------------------------------------
# AgentStore — layered (builtin + workspace) with copy-on-write
# ------------------------------------------------------------------

class AgentStore:
    """CRUD for agent definitions with a multi-layer layout.

    *Builtin* agents ship inside the ``acai`` package (and optionally
    from plugins) and are **read-only**.  *Workspace* agents live in
    the user's workspace and can be freely created, edited, and deleted.

    When a builtin agent is modified, the updated copy is written to
    the workspace layer, shadowing the builtin.  Deleting a workspace
    override reveals the original builtin again.

    Layout::

        acai/agents/          (builtin — read-only)
        └── coder/
            ├── definition.json
            └── system.j2

        workspace/agents/      (workspace — writable)
        └── my-agent/
            ├── definition.json
            └── system.j2
    """

    def __init__(
        self,
        workspace_dir: str,
        builtin_dir: str = _PACKAGE_AGENTS_DIR,
    ):
        self.workspace_dir = workspace_dir
        self._builtin_dirs: list[str] = [builtin_dir]
        os.makedirs(self.workspace_dir, exist_ok=True)

    @property
    def builtin_dir(self) -> str:
        """Primary builtin directory (backward compat)."""
        return self._builtin_dirs[0]

    def add_builtin_dir(self, path: str) -> None:
        """Register an additional read-only agent directory (e.g. from a plugin)."""
        if path and os.path.isdir(path) and path not in self._builtin_dirs:
            self._builtin_dirs.append(path)

    def scoped(self, *extra_dirs: str):
        """Context manager that temporarily adds directories to the builtin list.

        On exit the directories are removed so the global state stays clean.

        Usage::

            with agent_store.scoped(workflow_agents_dir):
                agents = agent_store.list()   # includes workflow agents
        """
        from contextlib import contextmanager

        @contextmanager
        def _ctx():
            added: list[str] = []
            for d in extra_dirs:
                if d and os.path.isdir(d) and d not in self._builtin_dirs:
                    self._builtin_dirs.append(d)
                    added.append(d)
            try:
                yield self
            finally:
                for d in added:
                    try:
                        self._builtin_dirs.remove(d)
                    except ValueError:
                        pass

        return _ctx()

    # -- path helpers ------------------------------------------------

    def _ws_dir(self, name: str) -> str:
        return os.path.join(self.workspace_dir, name)

    def _bi_dir(self, name: str) -> str | None:
        """Return the first builtin directory containing *name*, or ``None``."""
        for d in self._builtin_dirs:
            candidate = os.path.join(d, name)
            if os.path.isfile(self._def_path(candidate)):
                return candidate
        return None

    @staticmethod
    def _def_path(directory: str) -> str:
        return os.path.join(directory, "definition.json")

    @staticmethod
    def _tpl_path(directory: str) -> str:
        return os.path.join(directory, "system.j2")

    def _is_builtin(self, name: str) -> bool:
        return self._bi_dir(name) is not None

    def _has_workspace_override(self, name: str) -> bool:
        return os.path.isfile(self._def_path(self._ws_dir(name)))

    # -- reading (workspace shadows builtin) -------------------------

    def _load_from(self, directory: str, *, builtin: bool) -> AgentDef | None:
        path = self._def_path(directory)
        if not os.path.isfile(path):
            return None
        with open(path) as f:
            agent = AgentDef.from_dict(json.load(f))
        agent.builtin = builtin
        return agent

    def get(self, name: str) -> AgentDef | None:
        """Return an agent, preferring the workspace copy over builtin."""
        ws = self._load_from(self._ws_dir(name), builtin=False)
        if ws is not None:
            return ws
        bi = self._bi_dir(name)
        if bi is not None:
            return self._load_from(bi, builtin=True)
        return None

    def list(self) -> list[AgentDef]:
        """Merge builtin and workspace agents. Workspace wins on conflict."""
        agents: dict[str, AgentDef] = {}

        for root in self._builtin_dirs:
            if not os.path.isdir(root):
                continue
            for entry in sorted(os.listdir(root)):
                defn = os.path.join(root, entry, "definition.json")
                if os.path.isfile(defn):
                    with open(defn) as f:
                        agent = AgentDef.from_dict(json.load(f))
                    agent.builtin = True
                    agents[agent.name] = agent

        if os.path.isdir(self.workspace_dir):
            for entry in sorted(os.listdir(self.workspace_dir)):
                defn = os.path.join(self.workspace_dir, entry, "definition.json")
                if os.path.isfile(defn):
                    with open(defn) as f:
                        agent = AgentDef.from_dict(json.load(f))
                    agent.builtin = False
                    agents[agent.name] = agent

        return list(agents.values())

    # -- writing (always to workspace) --------------------------------

    def save(self, agent: AgentDef) -> None:
        """Save (or overwrite) an agent in the workspace layer."""
        d = self._ws_dir(agent.name)
        os.makedirs(d, exist_ok=True)
        data = agent.to_dict()
        data.pop("builtin", None)
        with open(self._def_path(d), "w") as f:
            json.dump(data, f, indent=2)

    def delete(self, name: str) -> bool:
        """Delete the workspace override. Returns False if nothing to delete."""
        import shutil
        d = self._ws_dir(name)
        if os.path.isdir(d):
            shutil.rmtree(d)
            return True
        return False

    def scaffold(self, agent: AgentDef) -> None:
        """Save definition and write the default template if none exists."""
        self.save(agent)
        tpl = self._tpl_path(self._ws_dir(agent.name))
        if not os.path.isfile(tpl):
            builtin_tpl = self._tpl_path(self._bi_dir("default"))
            fallback = ""
            if os.path.isfile(builtin_tpl):
                with open(builtin_tpl) as f:
                    fallback = f.read()
            self.save_template(agent.name, fallback)

    # -- Template I/O (workspace shadows builtin) --------------------

    def read_template(self, name: str) -> str:
        ws_path = self._tpl_path(self._ws_dir(name))
        if os.path.isfile(ws_path):
            return _read(ws_path)
        bi = self._bi_dir(name)
        if bi is not None:
            bi_path = self._tpl_path(bi)
            if os.path.isfile(bi_path):
                return _read(bi_path)
        bi_default = self._bi_dir("default")
        if bi_default is not None:
            default_path = self._tpl_path(bi_default)
            if os.path.isfile(default_path):
                log.warning(
                    "!! MISSING TEMPLATE: agent '%s' has no system.j2 — "
                    "falling back to default agent template. "
                    "Create %s to fix this.",
                    name,
                    self._tpl_path(self._ws_dir(name)),
                )
                return _read(default_path)
        return ""

    def has_template(self, name: str) -> bool:
        """Return True if *name* has its own template (not the default fallback)."""
        ws_path = self._tpl_path(self._ws_dir(name))
        if os.path.isfile(ws_path):
            return True
        bi = self._bi_dir(name)
        if bi is not None and os.path.isfile(self._tpl_path(bi)):
            return True
        return False

    def save_template(self, name: str, content: str) -> None:
        """Save a template to the workspace layer."""
        d = self._ws_dir(name)
        os.makedirs(d, exist_ok=True)
        with open(self._tpl_path(d), "w") as f:
            f.write(content)

    def template_path(self, name: str) -> str:
        """Return the effective template path (workspace first, then builtin)."""
        ws = self._tpl_path(self._ws_dir(name))
        if os.path.isfile(ws):
            return ws
        bi = self._tpl_path(self._bi_dir(name))
        if os.path.isfile(bi):
            return bi
        return ws

    _STANDARD_VARS = frozenset({
        "agent", "task", "messages", "project", "spec",
        "tools_description", "datetime", "node_registry",
        "current_workflow", "workflow_id",
        "range", "true", "false", "none", "loop",
    })

    def template_inputs(self, name: str) -> list[str]:
        """Return custom Jinja2 variable names used by the agent's template.

        Standard context variables (``agent``, ``task``, ``messages``, etc.)
        are excluded — only user-defined variables that need explicit values
        are returned, sorted alphabetically.
        """
        from jinja2 import Environment, meta as jinja_meta

        src = self.read_template(name)
        if not src:
            return []
        try:
            env = Environment()
            ast = env.parse(src)
            all_vars = jinja_meta.find_undeclared_variables(ast)
        except Exception:
            return []
        return sorted(all_vars - self._STANDARD_VARS)


# ------------------------------------------------------------------
# Context compression
# ------------------------------------------------------------------

def _content_len(m: dict) -> int:
    """Estimate character length of a message's content."""
    c = m.get("content")
    if isinstance(c, str):
        return len(c)
    if isinstance(c, list):
        return sum(len(p.get("text", "")) for p in c if isinstance(p, dict))
    return 0


def needs_compression(
    messages: list[dict],
    context_window: int,
    *,
    threshold: float = 0.60,
    keep_recent: int = 6,
) -> bool:
    """Return True if the conversation should be compressed.

    Uses accurate token estimation when the tokenizer is available.
    Threshold lowered from 0.70 to 0.60 to trigger compression earlier
    and avoid OOM on models with tight KV cache budgets.
    """
    try:
        from acai.utils.tokens import count_messages_tokens
        estimated_tokens = count_messages_tokens(messages)
    except Exception:
        total_chars = sum(_content_len(m) for m in messages if isinstance(m, dict))
        estimated_tokens = int(total_chars / 3.2)
    limit = int(context_window * threshold)
    return estimated_tokens > limit and len(messages) > keep_recent + 2


def compress_messages(
    messages: list[dict],
    context_window: int,
    llm,
    *,
    threshold: float = 0.60,
    keep_recent: int = 6,
) -> tuple[list[dict], bool]:
    """Compress a conversation if it exceeds *threshold* of *context_window*.

    Accepts any object with a ``complete(messages, **kwargs)`` method
    (i.e. an :class:`acai.provider.base.LLM` adapter).

    Keeps the system message (index 0) and the last *keep_recent* messages
    intact.  Everything in between is summarized by the compressor LLM
    into a single ``{"role": "system", "content": "..."}`` message.

    Returns ``(messages, was_compressed)``.
    """
    try:
        from acai.utils.tokens import count_messages_tokens
        estimated_tokens = count_messages_tokens(messages)
    except Exception:
        total_chars = sum(_content_len(m) for m in messages if isinstance(m, dict))
        estimated_tokens = int(total_chars / 3.2)
    limit = int(context_window * threshold)

    if estimated_tokens <= limit or len(messages) <= keep_recent + 2:
        return messages, False

    log.info(
        "Context compression triggered: ~%d tokens vs %d limit (%d messages)",
        estimated_tokens, limit, len(messages),
    )

    system_msg = messages[0] if messages and messages[0].get("role") == "system" else None
    start = 1 if system_msg else 0
    split = max(start, len(messages) - keep_recent)
    old_messages = messages[start:split]
    recent_messages = messages[split:]

    if not old_messages:
        return messages, False

    compressor_tpl_path = os.path.join(_PACKAGE_AGENTS_DIR, "compressor", "system.j2")
    try:
        with open(compressor_tpl_path) as f:
            compressor_tpl_src = f.read()
    except OSError:
        log.warning("Compressor template not found at %s", compressor_tpl_path)
        return messages, False

    env = jinja2.Environment(
        undefined=jinja2.Undefined,
        keep_trailing_newline=True,
    )
    tpl = env.from_string(compressor_tpl_src)
    prompt = tpl.render(messages=old_messages).strip()

    try:
        summary = llm.complete(
            [{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=min(2048, context_window // 4),
        )
        if not summary or not summary.strip():
            log.warning("Compression returned empty summary")
            return messages, False
        summary = summary.strip()
    except Exception:
        log.exception("Compression LLM call failed, keeping original messages")
        return messages, False

    summary_msg = {
        "role": "system",
        "content": f"[Conversation summary — earlier messages compressed]\n\n{summary}",
    }

    compressed: list[dict] = []
    if system_msg:
        compressed.append(system_msg)
    compressed.append(summary_msg)
    compressed.extend(recent_messages)

    log.info(
        "Compressed %d messages -> %d (%d old -> 1 summary + %d recent)",
        len(messages), len(compressed), len(old_messages), len(recent_messages),
    )
    return compressed, True


# ------------------------------------------------------------------
# Task resolution
# ------------------------------------------------------------------

def resolve_task(task, config: Any, chat: Any, projects: Any) -> dict:
    """Build a resolved dict with file contents loaded from task paths.

    The returned dict is passed to the Jinja2 template as ``task``.
    """
    resolved: dict[str, Any] = {
        "id": task.id,
        "kind": task.kind,
        "title": task.title,
        "description": task.description or "",
        "priority": task.priority,
        "project": task.project or "",
        "agent": task.agent or "",
        "gpu": task.gpu,
        "parent_task": task.parent_task or "",
        "root_task": task.root_task or "",
        "worktree": getattr(task, "worktree", "") or "",
    }

    resolved["spec"] = task.spec or ""
    resolved["spec_path"] = task.spec_path or ""
    resolved["spec_content"] = resolved["spec"]
    if not resolved["spec"] and task.spec_path and os.path.isfile(task.spec_path):
        try:
            with open(task.spec_path) as f:
                resolved["spec_content"] = f.read()
        except OSError:
            pass

    resolved["messages"] = []
    resolved["conversation"] = ""
    if task.spec_path and task.spec_path.endswith("conversation.json"):
        conv_dir = os.path.dirname(task.spec_path)
        resolved["conversation"] = os.path.basename(conv_dir)
        try:
            all_messages = json.loads(resolved["spec_content"])
        except (json.JSONDecodeError, TypeError):
            all_messages = []
        resolved["messages"] = fold_tool_history(all_messages)

    resolved["project_obj"] = None
    if resolved["project"] and projects is not None:
        resolved["project_obj"] = projects.get(resolved["project"])

    # what past tickets taught about the project (acai/improve/project_guide.py)
    resolved["project_guide"] = ""
    resolved["project_guide_path"] = ""
    root = getattr(projects, "root", "") if projects is not None else ""
    if resolved["project"] and isinstance(root, str) and root:
        from acai.improve.project_guide import GUIDE_FILE, load_guide

        resolved["project_guide"] = load_guide(os.path.dirname(root), resolved["project"])
        resolved["project_guide_path"] = os.path.join(root, resolved["project"], GUIDE_FILE)

    resolved["project_spec"] = ""
    if hasattr(config, "scribe"):
        spec_file = os.path.join(config.scribe.specs_dir, "spec.md")
        if os.path.isfile(spec_file):
            try:
                with open(spec_file) as f:
                    resolved["project_spec"] = f.read()
            except OSError:
                pass

    resolved["prior_work"] = getattr(task, "prior_work", []) or []

    return resolved


# ------------------------------------------------------------------
# Tool history folding
# ------------------------------------------------------------------

_TOOL_ROLES = ("tool_call", "tool_result")


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _call_signature(content: str, name: str) -> str:
    try:
        data = json.loads(content or "{}")
    except (json.JSONDecodeError, TypeError):
        return f"{name}(...)"
    tool = data.get("tool") or name or "tool"
    args = data.get("args") or {}
    parts = []
    for key, value in args.items():
        text = json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else repr(value)
        if len(text) > 120:
            text = text[:117] + "..."
        parts.append(f"{key}={text}")
    return f"{tool}({', '.join(parts)})"


def fold_tool_history(
    messages: list[dict],
    *,
    full_turns: int | None = None,
    max_result_chars: int | None = None,
    max_block_chars: int | None = None,
) -> list[dict]:
    """Turn persisted ``tool_call``/``tool_result`` rows into prompt text.

    Conversations store tool activity as display-only rows that are not
    valid chat roles.  Dropping them makes the model forget everything it
    learned from tools in earlier turns, so instead each turn's tool rows
    are folded into a ``<tool_history>`` block prepended to the assistant
    reply that followed them.  This keeps strict user/assistant
    alternation (required by e.g. Gemma chat templates) and works with
    templates that only render ``role``/``content``.

    The last *full_turns* user turns keep truncated results
    (*max_result_chars* each); older turns keep only call signatures.
    Defaults: ``ACAI_HISTORY_TOOL_TURNS`` (3) and
    ``ACAI_HISTORY_TOOL_RESULT_CHARS`` (1500).  One block holds at most
    *max_block_chars* (``ACAI_HISTORY_TOOL_BLOCK_CHARS``, 40000): a turn
    with hundreds of calls keeps its newest ones and a count of the rest
    (a solver turn of ~500 calls once folded into ~260k tokens, more than
    the model's context).
    """
    if full_turns is None:
        full_turns = _env_int("ACAI_HISTORY_TOOL_TURNS", 3)
    if max_result_chars is None:
        max_result_chars = _env_int("ACAI_HISTORY_TOOL_RESULT_CHARS", 1500)
    if max_block_chars is None:
        max_block_chars = _env_int("ACAI_HISTORY_TOOL_BLOCK_CHARS", 40000)

    # Index of the user message that starts each turn, to decide verbosity.
    user_idx = [i for i, m in enumerate(messages) if m.get("role") == "user"]
    full_from = user_idx[-full_turns] if full_turns > 0 and len(user_idx) >= full_turns else (
        0 if full_turns > 0 else len(messages)
    )

    out: list[dict] = []
    pending: list[str] = []

    def capped(lines: list[str]) -> list[str]:
        if max_block_chars <= 0 or sum(len(x) + 1 for x in lines) <= max_block_chars:
            return lines
        # entries = a call line and the result lines after it; keep the newest
        entries: list[list[str]] = []
        for line in lines:
            if line.startswith("- call ") or not entries:
                entries.append([line])
            else:
                entries[-1].append(line)
        kept: list[list[str]] = []
        size = 0
        for entry in reversed(entries):
            n = sum(len(x) + 1 for x in entry)
            if kept and size + n > max_block_chars:
                break
            kept.append(entry)
            size += n
        kept.reverse()
        dropped = len(entries) - len(kept)
        head = [f"- ... {dropped} earlier tool calls of this turn omitted"] if dropped else []
        return head + [x for entry in kept for x in entry]

    def flush_into(msg: dict) -> dict:
        block = "<tool_history>\n" + "\n".join(capped(pending)) + "\n</tool_history>"
        content = msg.get("content") or ""
        return {**msg, "content": f"{block}\n\n{content}" if content else block}

    for i, m in enumerate(messages):
        if any(k in m for k in UI_ONLY_KEYS):  # keep them out of prompts
            m = {k: v for k, v in m.items() if k not in UI_ONLY_KEYS}
        role = m.get("role")
        if role == "tool_call":
            pending.append("- call " + _call_signature(m.get("content", ""), m.get("name", "")))
            continue
        if role == "tool_result":
            if i >= full_from:
                text = str(m.get("content") or "")
                if len(text) > max_result_chars:
                    text = text[:max_result_chars] + f"\n...[truncated {len(text) - max_result_chars} chars]"
                pending.append("  result: " + text.replace("\n", "\n    "))
            continue
        if pending and role == "assistant":
            out.append(flush_into(m))
            pending = []
            continue
        if pending:
            # Tools ran but no assistant reply followed (interrupted turn):
            # attach to the previous assistant message or synthesise one.
            if out and out[-1].get("role") == "assistant":
                out[-1] = flush_into(out[-1])
            else:
                out.append(flush_into({"role": "assistant", "content": ""}))
            pending = []
        out.append(m)

    if pending:
        if out and out[-1].get("role") == "assistant":
            out[-1] = flush_into(out[-1])
        else:
            out.append(flush_into({"role": "assistant", "content": ""}))
    return out


# ------------------------------------------------------------------
# Project context files (AGENTS.md / CLAUDE.md / context_sources)
# ------------------------------------------------------------------

DEFAULT_CONTEXT_SOURCES = ("AGENTS.md", "CLAUDE.md")


def _context_root(resolved: dict) -> str:
    root = resolved.get("worktree") or ""
    if not root:
        project = resolved.get("project_obj")
        root = getattr(project, "path", "") or ""
    return root if root and os.path.isdir(root) else ""


def load_context_sources(agent: AgentDef, resolved: dict) -> str:
    """Read the agent's ``context_sources`` from the project root.

    Entries are paths or glob patterns relative to the task worktree (or
    the project path).  An empty list means the defaults (``AGENTS.md``,
    ``CLAUDE.md``); ``["-"]`` disables loading.  The total size is capped
    by ``ACAI_CONTEXT_SOURCES_CHARS`` (default 20000).
    """
    import glob

    sources = list(agent.context_sources or DEFAULT_CONTEXT_SOURCES)
    if sources == ["-"]:
        return ""
    guide = ""
    if resolved.get("project_guide"):
        guide = ("## Project guide\n\nWritten from earlier tickets of this project (where things are, "
                 "how to build and test, known traps): trust it before exploring. Kept at "
                 f"{resolved.get('project_guide_path', '')}.\n\n{resolved['project_guide'].strip()}")
    root = _context_root(resolved)
    if not root:
        return "# Project instructions\n\n" + guide if guide else ""

    budget = _env_int("ACAI_CONTEXT_SOURCES_CHARS", 20000)
    real_root = os.path.realpath(root)
    seen: set[str] = set()
    parts: list[str] = []
    for pattern in sources:
        for path in sorted(glob.glob(os.path.join(root, pattern))):
            real = os.path.realpath(path)
            # Stay inside the project root (no ../ or symlink escapes).
            if real in seen or not os.path.isfile(real) or not (
                real == real_root or real.startswith(real_root + os.sep)
            ):
                continue
            seen.add(real)
            try:
                with open(real, encoding="utf-8", errors="replace") as f:
                    text = f.read().strip()
            except OSError:
                continue
            if not text:
                continue
            rel = os.path.relpath(real, real_root)
            if len(text) > budget:
                text = text[:budget] + f"\n...[truncated, see {rel}]"
            parts.append(f"## {rel}\n\n{text}")
            budget -= len(text)
            if budget <= 0:
                break
        if budget <= 0:
            break
    if guide:
        parts.insert(0, guide)
    if not parts:
        return ""
    return "# Project instructions\n\n" + "\n\n".join(parts)


def _insert_after_system(messages: list[dict], msg: dict) -> list[dict]:
    i = 0
    while i < len(messages) and messages[i].get("role") == "system":
        i += 1
    return messages[:i] + [msg] + messages[i:]


# ------------------------------------------------------------------
# Jinja2 hydration
# ------------------------------------------------------------------

def hydrate_task(
    agent: AgentDef,
    store: AgentStore,
    resolved: dict,
    *,
    tools_description: str = "",
    extra_context: dict | None = None,
    template_src: str | None = None,
) -> list[dict]:
    """Render the agent's template with the resolved task.

    Returns a messages list ready for the LLM.

    If ``agent.output_format`` is ``"messages"`` the template must
    produce a JSON array.  If ``"text"`` it produces a system-prompt
    string that is automatically wrapped into a messages list.

    ``extra_context``, when provided, is passed as additional top-level
    variables to the Jinja2 template render call.

    ``template_src``, when provided, overrides the template loaded from
    the store (used for workflow-local agents).
    """
    if template_src is None:
        template_src = store.read_template(agent.name)

    env = jinja2.Environment(
        undefined=jinja2.Undefined,
        keep_trailing_newline=True,
    )
    tpl = env.from_string(template_src)

    from acai.tasks.nodes import describe_registry

    ctx: dict = {
        "agent": agent,
        "task": resolved,
        "messages": resolved.get("messages", []),
        "project": resolved.get("project_obj"),
        "spec": resolved.get("project_spec", ""),
        "tools_description": tools_description,
        "datetime": datetime.now(timezone.utc).isoformat(),
        "node_registry": describe_registry(),
    }
    project_context = load_context_sources(agent, resolved)
    ctx["project_context"] = project_context
    if extra_context:
        ctx.update(extra_context)

    rendered = tpl.render(**ctx).strip()

    if agent.output_format == "text":
        messages = [{"role": "system", "content": rendered}] + resolved.get("messages", [])
    else:
        try:
            messages = json.loads(rendered)
        except (json.JSONDecodeError, TypeError) as exc:
            log.warning("Agent %s template did not produce valid JSON, "
                         "falling back to text wrapping: %s", agent.name, exc)
            messages = [{"role": "system", "content": rendered}] + resolved.get("messages", [])

    # Templates may place ``project_context`` themselves; otherwise add it
    # right after the leading system message(s).
    if project_context and "project_context" not in template_src and isinstance(messages, list):
        messages = _insert_after_system(
            messages, {"role": "system", "content": project_context},
        )
    if agent.system_append and isinstance(messages, list):
        messages = _append_to_system(messages, agent.system_append)
    return messages


def _append_to_system(messages: list[dict], text: str) -> list[dict]:
    """Append *text* to the first system message (or add one in front)."""
    block = "## Learned guidance\n\n" + text.strip()
    for i, m in enumerate(messages):
        if isinstance(m, dict) and m.get("role") == "system" and isinstance(m.get("content"), str):
            out = list(messages)
            out[i] = {**m, "content": m["content"].rstrip() + "\n\n" + block}
            return out
    return [{"role": "system", "content": block}] + list(messages)
