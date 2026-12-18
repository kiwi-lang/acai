"""Long tool results saved to files (see :class:`acai.tasks.hooks.ToolOutputHook`).

The agent sees the head and tail of a long result and pages through the
rest with the ``tool_output_read`` tool, which the orchestrator answers
itself (it works in a sandbox too: the file never leaves the workspace).
"""

from __future__ import annotations

import os
import re
import uuid

TOOL_NAME = "tool_output_read"
_MAX_READ = 20000
_REF = re.compile(r"^[A-Za-z0-9_-]{1,64}/[A-Za-z0-9]{8,32}$")


def _root(workspace: str) -> str:
    return os.path.join(workspace, "tool-output")


def spill(workspace: str, conversation: str, text: str) -> str:
    """Save *text*; return its reference (``<conversation>/<id>``)."""
    conv = re.sub(r"[^A-Za-z0-9_-]", "_", conversation or "run")[:64] or "run"
    ref = f"{conv}/{uuid.uuid4().hex[:12]}"
    path = os.path.join(_root(workspace), ref + ".txt")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return ref


def read(workspace: str, ref: str, offset: int = 0, limit: int = 8000) -> str:
    """Text of a saved result from character *offset* (at most *limit* chars)."""
    ref = str(ref or "").strip()
    if not _REF.match(ref):
        return f"[Tool error] unknown tool output id {ref!r}"
    path = os.path.join(_root(workspace), ref + ".txt")
    if not os.path.isfile(path):
        return f"[Tool error] unknown tool output id {ref!r}"
    with open(path, encoding="utf-8") as f:
        text = f.read()
    offset = max(0, int(offset or 0))
    limit = max(1, min(int(limit or 8000), _MAX_READ))
    part = text[offset:offset + limit]
    end = offset + len(part)
    more = f" Next: offset={end}." if end < len(text) else " End of output."
    return f"[chars {offset}-{end} of {len(text)}.{more}]\n{part}"


def excerpt(text: str, ref: str, limit: int) -> str:
    head = int(limit * 0.6)
    tail = int(limit * 0.3)
    omitted = len(text) - head - tail
    return (f"{text[:head]}\n\n…[{omitted} characters omitted. The full output ({len(text)} chars) "
            f"is saved: call {TOOL_NAME}(id=\"{ref}\", offset={head}) to read it.]…\n\n"
            + (text[-tail:] if tail else ""))


def tool_def() -> dict:
    return {"type": "function", "function": {
        "name": TOOL_NAME,
        "description": "Read part of a long tool result that was saved instead of shown in full.",
        "parameters": {"type": "object", "properties": {
            "id": {"type": "string", "description": "The id given in the omitted-output note."},
            "offset": {"type": "integer", "description": "First character to read (default 0)."},
            "limit": {"type": "integer", "description": f"Characters to read (default 8000, max {_MAX_READ})."},
        }, "required": ["id"]},
    }}
