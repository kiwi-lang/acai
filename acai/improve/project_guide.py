"""Project guide: what agents keep rediscovering about a codebase, written down once.

Every ticket run starts from zero: the lython solvers of 2026-12 read
``src/CMakeLists.txt`` in 9 of 19 tickets, ``src/ast/nodes.h`` in 8, searched for
``get_test_cases`` / ``WITH_COVERAGE`` / ``struct FunctionDef`` in 3-5 each and
redid the same PATH setup in 7. This module finds such repetition across the
saved runs of a project's tickets (``workspace/projects/<p>/<ticket>/conv_N.json``)
and its tracker notes, as a digest for the *librarian* agent, which updates the
project guide ``workspace/projects/<p>/AGENTS.md``. That guide is loaded into the
prompt of every agent working on the project (:func:`load_guide`).

Blueprint: ``acai/workflows/project-learn`` (nodes ``project_digest`` →
librarian → ``save_project_guide``). Each save keeps the previous guide and the
diff under ``guide-history/``; ``guide-state.json`` remembers which runs were read.
"""

from __future__ import annotations

import difflib
import json
import os
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterable

GUIDE_FILE = "AGENTS.md"
STATE_FILE = "guide-state.json"
HISTORY_DIR = "guide-history"
GUIDE_PROMPT_CHARS = 16000

_CLONE_PREFIX = re.compile(r"/[^\s'\"]*?/\.task-clones/[\w.-]+/?")
_FILE_REF = re.compile(r"(?<![\w/.-])((?:[\w.-]+/)+[\w.-]+\.(?:cpp|h|hpp|cc|c|py|txt|cmake|toml|yaml|yml|json|md|rst|sh))\b")
_ERROR_LINE = re.compile(
    r"(error:|Error:|ERROR|No such file|command not found|not found|cannot |Cannot |FAILED|"
    r"Traceback|undefined reference|\[Tool error\]|Permission denied|fatal:)")


# ---------------------------------------------------------------------------
# reading runs
# ---------------------------------------------------------------------------

@dataclass
class Call:
    tool: str
    args: dict
    result: str = ""


@dataclass
class Run:
    ticket: str
    path: str
    mtime: float
    calls: list[Call] = field(default_factory=list)
    final: str = ""

    @property
    def key(self) -> str:
        return os.path.relpath(self.path, os.path.dirname(os.path.dirname(self.path)))


def project_dir(workspace: str, project: str) -> str:
    return os.path.join(workspace, "projects", project)


def _read_run(path: str, ticket: str) -> Run | None:
    try:
        with open(path, encoding="utf-8") as f:
            msgs = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(msgs, list):
        return None
    run = Run(ticket=ticket, path=path, mtime=os.path.getmtime(path))
    pending: Call | None = None
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role == "tool_call":
            try:
                c = json.loads(m.get("content") or "{}")
            except json.JSONDecodeError:
                c = {}
            pending = Call(str(c.get("tool") or m.get("name") or ""), c.get("args") or {})
            run.calls.append(pending)
        elif role == "tool_result" and pending is not None:
            pending.result = str(m.get("content") or "")
            pending = None
        elif role == "assistant" and m.get("content"):
            run.final = str(m["content"])
    return run


def iter_runs(workspace: str, project: str, since: float = 0.0, skip: Iterable[str] = ()) -> list[Run]:
    """The saved ticket runs of *project* newer than *since* (mtime), minus *skip* keys."""
    root = project_dir(workspace, project)
    skip = set(skip)
    out: list[Run] = []
    if not os.path.isdir(root):
        return out
    for ticket in sorted(os.listdir(root)):
        tdir = os.path.join(root, ticket)
        if not os.path.isdir(tdir) or ticket == HISTORY_DIR:
            continue
        for name in sorted(os.listdir(tdir)):
            if not re.fullmatch(r"conv_\d+\.json", name):
                continue
            path = os.path.join(tdir, name)
            if os.path.getmtime(path) <= since or f"{ticket}/{name}" in skip:
                continue
            run = _read_run(path, ticket)
            if run is not None and run.calls:
                out.append(run)
    return out


# ---------------------------------------------------------------------------
# what repeats
# ---------------------------------------------------------------------------

def _norm(text: str) -> str:
    return _CLONE_PREFIX.sub("", text)


def _call_text(c: Call) -> str:
    if c.tool == "shell_bash":
        return _norm(str(c.args.get("command", "")))
    return _norm(json.dumps(c.args, ensure_ascii=False))


_GENERIC = {"cd", "sed", "grep", "rg", "ls", "tail", "head", "cat", "sleep", "echo", "wc", "find",
            "git", "awk", "sort", "uniq", "less", "true", "pwd", "diff", "python3", "python"}


def _command_head(cmd: str) -> str:
    """The first command of *cmd*, shortened; '' for generic ones (ls, sed, grep...) on project files."""
    cmd = re.sub(r"^\s*cd\s*\S*\s*(&&|;)\s*", "", cmd)
    first = re.split(r"\s*(?:&&|\|\||;|\|)\s*", cmd.strip())[0]
    toks = first.split()
    if not toks:
        return ""
    if toks[0] in _GENERIC and not re.search(r"/opt/|tools/|\.venv|which", first):
        return ""
    return " ".join(toks[:3])[:80]


_READS_ONLY = re.compile(r"^\s*(?:cd\s*\S*\s*&&\s*)?(?:sed|cat|grep|rg|head|awk|less|git (?:log|show|diff|blame)|wc|ls|find)\b")


def _runs_something(c: Call, text: str) -> bool:
    """A call that runs a program (its errors count), not one that prints files."""
    if not c.tool.startswith(_RUNS_COMMANDS):
        return False
    if c.tool == "shell_bash" and _READS_ONLY.match(text) and ".log" not in text:
        return False
    return True


_RUNS_COMMANDS = ("shell_bash", "code_build", "code_run_tests", "code_lint", "code_typecheck", "make_")


_SEARCH_IN_SHELL = re.compile(r"\b(?:grep|rg)\b[^|;&]*?(?:-e\s+)?['\"]([^'\"]{3,60})['\"]")


def _searches(c: Call) -> list[str]:
    if c.tool in ("search_grep", "code_search"):
        return [str(c.args.get("pattern", ""))[:60]]
    if c.tool == "code_show_symbol":
        return [str(c.args.get("name", ""))[:60]]
    if c.tool == "shell_bash":
        return [m for m in _SEARCH_IN_SHELL.findall(str(c.args.get("command", "")))]
    return []


def _error_lines(c: Call) -> list[str]:
    out = []
    for line in c.result.splitlines()[-60:]:
        if _ERROR_LINE.search(line):
            norm = _norm(line.strip())
            norm = re.sub(r"\b0x[0-9a-f]+\b|\b\d+\b", "N", norm)[:160]
            if norm and norm not in out:
                out.append(norm)
    return out[:5]


def _edits_paths(c: Call) -> list[str]:
    if c.tool in ("filesystem_edit_file", "filesystem_write_file"):
        return [_norm(str(c.args.get("path", "")))]
    if c.tool == "filesystem_apply_patch":
        return [_norm(p) for p in re.findall(r"\*\*\* (?:Update|Add) File: (\S+)", str(c.args.get("patch", "")))]
    return []


@dataclass
class Digest:
    project: str
    runs: int
    tickets: list[str]
    files: list[tuple[str, int]]
    searches: list[tuple[str, int]]
    commands: list[tuple[str, int]]
    errors: list[tuple[str, int, str]]
    calls_before_first_edit: list[int]
    notes: list[dict]
    run_keys: list[str]

    def as_dict(self) -> dict:
        return dict(self.__dict__)


def build_digest(runs: list[Run], project: str, notes: list[dict] | None = None,
                 min_tickets: int = 2, top: int = 25) -> Digest:
    files: dict[str, set] = defaultdict(set)
    searches: dict[str, set] = defaultdict(set)
    commands: dict[str, set] = defaultdict(set)
    errors: dict[str, set] = defaultdict(set)
    error_cmd: dict[str, str] = {}
    before_edit: list[int] = []
    for run in runs:
        first_edit = None
        for i, c in enumerate(run.calls):
            text = _call_text(c)
            for f in _FILE_REF.findall(text):
                if not f.startswith(("build/", "/")):
                    files[f].add(run.ticket)
            for s in _searches(c):
                if s.strip():
                    searches[s.strip()].add(run.ticket)
            if c.tool == "shell_bash":
                head = _command_head(text)
                if head:
                    commands[head].add(run.ticket)
            for e in (_error_lines(c) if _runs_something(c, text) else []):
                errors[e].add(run.ticket)
                error_cmd.setdefault(e, text[:160])
            if first_edit is None and _edits_paths(c):
                first_edit = i
        if first_edit is not None:
            before_edit.append(first_edit)

    def ranked(d: dict[str, set]) -> list[tuple[str, int]]:
        rows = [(k, len(v)) for k, v in d.items() if len(v) >= min_tickets]
        return sorted(rows, key=lambda kv: (-kv[1], kv[0]))[:top]

    errs = [(e, n, error_cmd.get(e, "")) for e, n in ranked(errors)]
    return Digest(project=project, runs=len(runs), tickets=sorted({r.ticket for r in runs}),
                  files=ranked(files), searches=ranked(searches), commands=ranked(commands),
                  errors=errs, calls_before_first_edit=before_edit, notes=notes or [],
                  run_keys=[f"{r.ticket}/{os.path.basename(r.path)}" for r in runs])


def ticket_notes(queue: Any, tickets: Iterable[str], kinds=("review", "comment", "plan"),
                 max_chars: int = 900) -> list[dict]:
    """Review notes, comments and plans of *tickets* (titles included)."""
    out: list[dict] = []
    if queue is None:
        return out
    for tid in tickets:
        try:
            task = queue.get(tid)
            notes = queue.notes(tid)
        except Exception:  # noqa: BLE001 - a missing ticket is not an error here
            continue
        title = getattr(task, "title", "") if task is not None else ""
        for n in notes:
            body = (getattr(n, "body", "") or "").strip()
            if getattr(n, "kind", "") not in kinds or not body:
                continue
            if re.match(r"^(released|claimed|published|moved)\b", body, re.I):
                continue  # tracker bookkeeping
            out.append({"ticket": tid, "title": title, "kind": n.kind,
                        "author": getattr(n, "author", "") or "",
                        "body": body[:max_chars]})
    return out


def format_digest(d: Digest, master_path: str = "") -> str:
    """The digest as a message for the librarian."""
    lines = [f"# Run digest: project {d.project}", "",
             f"{d.runs} runs over {len(d.tickets)} tickets: {', '.join(d.tickets)}."]
    if master_path:
        lines.append(f"The project's main checkout (read code there, cwd for the code tools): {master_path}")
    if d.calls_before_first_edit:
        avg = sum(d.calls_before_first_edit) / len(d.calls_before_first_edit)
        lines.append(f"Tool calls before the first edit: {avg:.0f} on average "
                     f"(max {max(d.calls_before_first_edit)}): that is the exploring the guide should save.")
    lines.append("Counts are the number of tickets (not calls) in which the item appears.")

    def section(title: str, rows: list, fmt) -> None:
        if rows:
            lines.extend(["", f"## {title}", ""])
            lines.extend(fmt(r) for r in rows)

    section("Files read in several tickets", d.files, lambda r: f"- {r[0]} ({r[1]})")
    section("Searches repeated across tickets (what agents look for)", d.searches,
            lambda r: f"- `{r[0]}` ({r[1]})")
    section("Shell commands repeated across tickets", d.commands, lambda r: f"- `{r[0]}` ({r[1]})")
    section("Errors hit in several tickets (with a command that hit it)", d.errors,
            lambda r: f"- ({r[1]}) {r[0]}\n  after: `{r[2]}`")
    if d.notes:
        lines.extend(["", "## Review notes, comments and plans", ""])
        for n in d.notes[:40]:
            body = n["body"].replace("\n", " ")
            lines.append(f"- [{n['ticket'][:8]} {n['kind']}] {n['title'][:70]}: {body}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# the guide on disk
# ---------------------------------------------------------------------------

def guide_path(workspace: str, project: str) -> str:
    return os.path.join(project_dir(workspace, project), GUIDE_FILE)


def load_guide(workspace: str, project: str, max_chars: int = GUIDE_PROMPT_CHARS) -> str:
    """The project guide for a prompt ('' when there is none)."""
    if not workspace or not project:
        return ""
    try:
        with open(guide_path(workspace, project), encoding="utf-8") as f:
            text = f.read()
    except OSError:
        return ""
    if len(text) > max_chars:
        text = text[:max_chars] + "\n\n[guide cut: read the whole file at " + guide_path(workspace, project) + "]"
    return text


def load_state(workspace: str, project: str) -> dict:
    try:
        with open(os.path.join(project_dir(workspace, project), STATE_FILE), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


def _write(path: str, text: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def extract_guide(reply: str) -> str:
    """The guide markdown from the librarian's reply (a fenced block or the whole reply)."""
    m = re.search(r"```(?:markdown|md)?\n(.*?)\n```\s*$", reply.strip(), re.S)
    text = m.group(1) if m else reply
    start = text.find("# ")
    return (text[start:] if start >= 0 else text).strip() + "\n"


def check_guide(new: str, old: str) -> str:
    """Why *new* must not replace *old* ('' = fine)."""
    if not new.strip():
        return "the librarian gave no guide (did it stop at its tool-round limit?)"
    if len(new.strip()) < 200:
        return "the new guide is under 200 characters"
    if not re.search(r"^#{1,3} ", new, re.M):
        return "the new guide has no markdown heading"
    if old and len(new) < 0.5 * len(old):
        return f"the new guide is less than half the old one ({len(new)} vs {len(old)} chars): sections were dropped"
    return ""


def save_guide(workspace: str, project: str, text: str, run_keys: Iterable[str] = (),
               source: str = "") -> dict:
    """Write the guide, keeping the previous one and the diff; remember the runs read."""
    pdir = project_dir(workspace, project)
    os.makedirs(pdir, exist_ok=True)
    path = guide_path(workspace, project)
    old = ""
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            old = f.read()
    why = check_guide(text, old)
    state = load_state(workspace, project)
    if why:
        return {"status": "rejected", "reason": why}
    stamp = time.strftime("%Y%m%d-%H%M%S")
    diff = "".join(difflib.unified_diff(old.splitlines(True), text.splitlines(True),
                                        f"{GUIDE_FILE} (before)", f"{GUIDE_FILE} ({stamp})"))
    result: dict = {"status": "unchanged" if text == old else "saved", "path": path}
    if text != old:
        hist = os.path.join(pdir, HISTORY_DIR)
        os.makedirs(hist, exist_ok=True)
        if old:
            _write(os.path.join(hist, f"{stamp}.before.md"), old)
        _write(os.path.join(hist, f"{stamp}.diff"), diff)
        _write(path, text)
        result.update({"diff": os.path.join(hist, f"{stamp}.diff"),
                       "added": sum(1 for ln in diff.splitlines() if ln.startswith("+") and not ln.startswith("+++")),
                       "removed": sum(1 for ln in diff.splitlines() if ln.startswith("-") and not ln.startswith("---"))})
    seen = list(dict.fromkeys(list(state.get("runs_seen", [])) + list(run_keys)))
    state.update({"runs_seen": seen[-5000:], "last_run": time.time(), "last_source": source})
    _write(os.path.join(pdir, STATE_FILE), json.dumps(state, indent=2))
    return result
