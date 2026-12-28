"""A ticket's context: what the agent runs on it learned, kept short.

After each ACAI run on a ticket, the run's conversation is condensed (the
agent's own words whole, tool calls on one line, tool results clipped) and
handed to the model with the current context; the model returns the updated
context.  It grows slowly: only facts about the code, decisions, what was
done and verified, dead ends and open questions are kept, and what a run
made obsolete is dropped.  The next run reads it in its prompt instead of
the raw conversations.

It lives next to the ticket's saved runs:
``<projects_dir>/<project>/<task_id>/context.md``.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading

log = logging.getLogger(__name__)

CONTEXT_FILE = "context.md"
#: the context the model is asked to stay under (words) and the hard cap (chars)
MAX_WORDS = 900
MAX_CHARS = 9000
#: how much of a run the model reads (chars, ~3 per token)
RUN_BUDGET = 90_000

_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def lock_for(task_id: str) -> threading.Lock:
    """One distillation at a time per ticket."""
    with _locks_guard:
        return _locks.setdefault(task_id, threading.Lock())


_progress: dict[str, dict] = {}


def set_progress(task_id: str, done: int, total: int, run: int = 0) -> None:
    """Progress of a rebuild (``done`` of ``total`` runs, ``run`` = the one in work)."""
    with _locks_guard:
        _progress[task_id] = {"done": done, "total": total, "run": run}


def clear_progress(task_id: str) -> None:
    with _locks_guard:
        _progress.pop(task_id, None)


def progress(task_id: str) -> dict | None:
    with _locks_guard:
        p = _progress.get(task_id)
        return dict(p) if p else None


def path(projects_dir: str, project: str, task_id: str) -> str:
    return os.path.join(projects_dir, project, task_id, CONTEXT_FILE)


def read(projects_dir: str, project: str, task_id: str) -> str:
    p = path(projects_dir, project, task_id)
    try:
        with open(p, encoding="utf-8") as f:
            return f.read()
    except OSError:
        return ""


def write(projects_dir: str, project: str, task_id: str, text: str) -> str:
    p = path(projects_dir, project, task_id)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text.strip() + "\n" if text.strip() else "")
    os.replace(tmp, p)
    return p


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(p.get("text", "") for p in content if isinstance(p, dict))
    return json.dumps(content, ensure_ascii=False) if content is not None else ""


def _clip(s: str, n: int) -> str:
    s = s.strip()
    return s if len(s) <= n else s[:n] + f" …[{len(s) - n} chars]"


def condense_run(messages: list[dict], budget: int = RUN_BUDGET) -> str:
    """The run as the model reads it: the agent's words whole (clipped when
    huge), one line per tool call, the first lines of each result.  The
    first user message (the ticket prompt) is left out.  Over *budget*, the
    middle goes: the start (how it read the ticket) and the end (where it
    got to) matter most."""
    lines: list[str] = []
    first_user = True
    for m in messages:
        role = m.get("role")
        if role == "user":
            if first_user:
                first_user = False
                continue
            lines.append(f"[user] {_clip(_text(m.get('content')), 600)}")
        elif role == "assistant":
            t = _text(m.get("content"))
            if t and t != "null":
                lines.append(f"[agent] {_clip(t, 4000)}")
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function", {})
                lines.append(f"  → {fn.get('name', '?')}({_clip(str(fn.get('arguments', '')), 240)})")
        elif role == "tool_call":
            lines.append(f"  → {m.get('name', '?')}({_clip(_text(m.get('content')), 240)})")
        elif role in ("tool_result", "tool"):
            lines.append(f"    ← {_clip(_text(m.get('content')), 400)}")
    text = "\n".join(lines)
    if len(text) <= budget:
        return text
    head, tail = int(budget * 0.25), int(budget * 0.75)
    return (text[:head] + f"\n\n…[{len(text) - head - tail} chars of the run left out]…\n\n"
            + text[-tail:])


SYSTEM = f"""You keep the working notes of one software ticket. Agents take turns on
the ticket (planner, solver, ...); each run starts fresh and reads only these
notes, so they must hold what the next agent needs to continue without
redoing the work.

You get the ticket, the current notes and the transcript of the latest run.
Return the updated notes, in markdown, with these sections (leave out an
empty one):

## Facts
What is true about the code: files, functions, line numbers, how things work.
## Decisions
Choices made and why.
## Done
What was changed (branch, commits, files) and how it was verified.
## Dead ends
What was tried and failed, and why: so it is not tried again.
## Open
What is left, open questions, the next step.

Rules: keep what is still true from the current notes; drop what the run
made obsolete; add only what matters for the ticket (no tool chatter, no
generic advice); be specific (paths, names, numbers); stay under
{MAX_WORDS} words. Reply with the notes only."""


def build_messages(title: str, description: str, current: str, role: str,
                   end_state: str, run_text: str) -> list[dict]:
    user = "\n".join([
        f"# Ticket: {title}", "", (description or "").strip(), "",
        "# Current notes", "", current.strip() or "(none yet)", "",
        f"# Latest run ({role or 'agent'}{f', left the ticket in {end_state}' if end_state else ''})",
        "", run_text,
    ])
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


_THINK = re.compile(r"<think>.*?</think>", re.S)


def clean_reply(reply: str) -> str:
    """The notes out of a model reply: no reasoning block, no code fence
    around the whole thing, capped."""
    text = _THINK.sub("", reply or "").strip()
    m = re.fullmatch(r"```(?:markdown|md)?\s*\n(.*)\n```", text, re.S)
    if m:
        text = m.group(1).strip()
    if len(text) > MAX_CHARS:
        text = text[:MAX_CHARS].rsplit("\n", 1)[0] + "\n\n…(cut to the size limit)"
    return text


def distill(llm, *, title: str, description: str, current: str, role: str,
            end_state: str, messages: list[dict]) -> str:
    """The updated context after a run (*llm*: a provider adapter with
    ``complete``).  Returns *current* unchanged when the run says nothing."""
    run_text = condense_run(messages)
    if not run_text.strip():
        return current
    reply = llm.complete(build_messages(title, description, current, role, end_state, run_text),
                         max_tokens=3000, temperature=0.2, enable_thinking=False)
    notes = clean_reply(reply)
    return notes or current
