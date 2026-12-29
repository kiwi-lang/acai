"""Filesystem tools — read, write, list, and manage files and directories."""

from __future__ import annotations

import json
import os

from acai.orchestrator.tools import tool


_DEFAULT_MAX_LINES = 1000


@tool(permissions=("read",), resources=("files:read",))
def read_file(
    path: str,
    encoding: str = "utf-8",
    line_start: int = 0,
    line_limit: int = 0,
    offset: int = 0,
    limit: int = 0,
    max_lines: int = _DEFAULT_MAX_LINES,
) -> str:
    """Read the contents of a file, optionally a slice of lines.

    Large files are truncated to ``max_lines`` by default. Use
    ``file_outline`` or ``code_show_symbol`` to find the section you need,
    then read it in one range (``line_start`` / ``line_limit``): one read of
    200 lines beats four of 50.

    Args:
        path: Path to the file.
        encoding: Text encoding to use.
        line_start: First line to include (1-based). Use 0 to read the whole file.
        line_limit: Maximum number of lines to return after line_start. Use 0 for no limit.
        offset: Alias for line_start (1-based line offset).
        limit: Alias for line_limit (max lines to return).
        max_lines: Safety cap when reading the whole file (default 1000). Set to 0 to disable.
    """
    start = line_start or offset
    cap = line_limit or limit
    try:
        with open(path, encoding=encoding) as f:
            lines = f.readlines()

        total = len(lines)

        if start > 0:
            s = max(start - 1, 0)
            e = total if cap <= 0 else min(s + cap, total)
            body = "".join(lines[s:e])
            if e < total or s > 0:
                body += f"\n--- lines {s + 1}-{e} of {total} ---\n"
            return body

        if max_lines > 0 and total > max_lines:
            content = "".join(lines[:max_lines])
            content += (
                f"\n\n--- truncated ({max_lines} of {total} lines) ---\n"
                f"Use file_outline to see the full structure, or pass "
                f"line_start/line_limit to read a specific range.\n"
            )
            return content

        return "".join(lines)
    except OSError as exc:
        return json.dumps({"error": str(exc)})


@tool(permissions=("write",), resources=("files:write",), sandbox=True)
def edit_file(
    path: str,
    old_string: str = "",
    new_string: str = "",
    replace_all: bool = False,
    edits: list[dict] | None = None,
) -> str:
    """Edit a file by replacing text: one replacement, or several in one call with ``edits``.

    ``old_string`` must match one place in the file (add surrounding lines to make it
    unique) unless ``replace_all``. When there is no exact match the edit retries
    ignoring trailing whitespace, one level of escaping (``\\n`` for a newline), then
    indentation. A miss returns the closest lines of the file, numbered, so the next
    try needs no re-read. Success returns the edited lines with a few around them.

    Args:
        path: Path to the file.
        old_string: Text to find.
        new_string: Replacement text.
        replace_all: Replace every occurrence instead of exactly one.
        edits: Several edits of this file in one call, applied in order, all or none: [{"old_string": "...", "new_string": "...", "replace_all": false}, ...].
    """
    from acai.tools._lib import textedit

    todo = list(edits or [])
    if old_string or new_string:
        todo.insert(0, {"old_string": old_string, "new_string": new_string,
                        "replace_all": replace_all})
    if not todo:
        return json.dumps({"error": "nothing to edit: give old_string/new_string or edits"})
    try:
        with open(path, encoding="utf-8") as f:
            content = f.read()
    except OSError as exc:
        return json.dumps({"error": str(exc)})
    from acai.tools._lib import tidy

    ranges: list[tuple[int, int]] = []
    notes: list[str] = []
    count = 0
    fix = tidy.fixes_stray_space(path, content)
    stray = 0
    for i, e in enumerate(todo):
        new = str(e.get("new_string", ""))
        if fix:
            new, n = tidy.strip_stray_space(new)
            stray += n
        try:
            content, found, r = textedit.apply_one(
                content, str(e.get("old_string", "")), new,
                bool(e.get("replace_all", False)))
        except textedit.EditError as exc:
            info = {**exc.info, "path": path}
            if len(todo) > 1:
                info["edit"] = i
                info["applied"] = "none (edits are all or nothing)"
            return json.dumps(info)
        # earlier ranges move with the lines this edit added or removed
        delta = found.new_string.count("\n") - str(e.get("old_string", "")).count("\n")
        first = r[0][0]
        ranges = [(a + delta, b + delta) if a > first else (a, b) for a, b in ranges] + r
        count += len(r)
        if found.strategy != "exact":
            notes.append(f"edit {i}: matched with {found.strategy}" if len(todo) > 1
                         else f"matched with {found.strategy}")
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
    except OSError as exc:
        return json.dumps({"error": str(exc)})
    if stray:
        notes.append(f"removed a stray one-space indent on {stray} line(s)")
    if tidy.clang_format(path, ranges):
        notes.append("formatted the edited lines with clang-format")
        try:
            with open(path, encoding="utf-8") as f:
                content = f.read()
        except OSError:
            pass
    out: dict = {"ok": True, "path": path, "replacements": count}
    if notes:
        out["note"] = "; ".join(notes)
    shown = []
    for a, b in sorted(ranges)[:6]:
        shown.append(textedit.numbered(content, a, b, context=2, cap=30))
    out["result"] = "\n...\n".join(shown)
    return json.dumps(out)


@tool(permissions=("write",), resources=("files:write",), sandbox=True)
def apply_patch(patch: str, cwd: str = ".") -> str:
    """Change several files in one call with a patch (add, delete, update, move), all or none.

    The format (lines of an update hunk: ``' '`` context, ``-`` removed, ``+`` added; the
    ``@@`` line names a line the hunk comes after or starts at, e.g. a function signature)::

        *** Begin Patch
        *** Update File: src/a.cpp
        @@ int f(int x) {
        -    return x;
        +    return x + 1;
        *** Add File: src/new.h
        +#pragma once
        *** Delete File: src/old.h
        *** End Patch

    Context and removed lines are matched exactly, then ignoring trailing whitespace,
    then ignoring indentation. Nothing is written unless every section applies.

    Args:
        patch: The patch text.
        cwd: Directory the file paths are relative to.
    """
    from acai.tools._lib import textedit, tidy

    try:
        ops = textedit.parse_patch(patch)
    except textedit.EditError as exc:
        return json.dumps(exc.info)
    root = os.path.abspath(cwd or ".")

    def full(p: str) -> str:
        return p if os.path.isabs(p) else os.path.join(root, p)

    writes: dict[str, str | None] = {}     # path -> content (None = delete)
    changed: dict[str, list[tuple[int, int]] | None] = {}   # path -> line ranges (None: all)
    summary = []
    stray = 0

    def unstray(lines: list[str], target: str, original: str) -> list[str]:
        nonlocal stray
        if not tidy.fixes_stray_space(target, original):
            return lines
        out = []
        for l in lines:
            if l.startswith("+"):
                body, n = tidy.strip_stray_space(l[1:])
                stray += n
                l = "+" + body
            out.append(l)
        return out

    try:
        for op in ops:
            target = full(op.path)
            if op.kind == "add":
                if os.path.exists(target) and target not in writes:
                    raise textedit.EditError(f"{op.path} exists: use Update File")
                lines = unstray(list(op.lines), target, "")
                body = "\n".join(l[1:] if l.startswith("+") else l for l in lines)
                writes[target] = body if body.endswith("\n") or not body else body + "\n"
                changed[target] = None
                summary.append({"path": op.path, "action": "added",
                                "lines": body.count("\n") + 1})
            elif op.kind == "delete":
                if not os.path.exists(target):
                    raise textedit.EditError(f"{op.path} does not exist")
                writes[target] = None
                summary.append({"path": op.path, "action": "deleted"})
            else:
                if target in writes and writes[target] is not None:
                    content = writes[target]
                else:
                    try:
                        with open(target, encoding="utf-8") as f:
                            content = f.read()
                    except OSError as exc:
                        raise textedit.EditError(f"{op.path}: {exc}")
                new, ranges = textedit.apply_update(
                    content, unstray(list(op.lines), target, content), op.path)
                dest = full(op.move_to) if op.move_to else target
                if op.move_to:
                    writes[target] = None
                writes[dest] = new
                prev = changed.get(dest, [])
                changed[dest] = None if prev is None else [*prev, *ranges]
                shown = "\n...\n".join(textedit.numbered(new, a, b, context=1, cap=20)
                                        for a, b in ranges[:4])
                summary.append({"path": op.move_to or op.path,
                                "action": "moved" if op.move_to else "updated",
                                "hunks": len(ranges), "result": shown})
    except textedit.EditError as exc:
        return json.dumps({**exc.info, "applied": "none"})
    try:
        for target, content in writes.items():
            if content is None:
                if os.path.exists(target):
                    os.remove(target)
                continue
            os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
            with open(target, "w", encoding="utf-8") as f:
                f.write(content)
    except OSError as exc:
        return json.dumps({"error": str(exc), "applied": "partial"})
    out: dict = {"ok": True, "files": summary}
    notes = []
    if stray:
        notes.append(f"removed a stray one-space indent on {stray} line(s)")
    formatted = [os.path.relpath(t, root) for t, r in changed.items()
                 if writes.get(t) is not None and tidy.clang_format(t, r)]
    if formatted:
        notes.append("formatted with clang-format: " + ", ".join(formatted))
    if notes:
        out["note"] = "; ".join(notes)
    return json.dumps(out)


@tool(permissions=("write",), resources=("files:write",), sandbox=True)
def write_file(path: str, content: str, encoding: str = "utf-8") -> str:
    """Write content to a file, creating parent directories as needed.

    Args:
        path: Destination file path.
        content: Text content to write.
        encoding: Text encoding to use.
    """
    from acai.tools._lib import tidy

    try:
        original = ""
        if os.path.isfile(path):
            with open(path, encoding=encoding, errors="replace") as f:
                original = f.read()
        stray = 0
        if tidy.fixes_stray_space(path, original):
            content, stray = tidy.strip_stray_space(content)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding=encoding) as f:
            f.write(content)
        out: dict = {"written": path}
        notes = []
        if stray:
            notes.append(f"removed a stray one-space indent on {stray} line(s)")
        if tidy.clang_format(path):
            notes.append("formatted with clang-format")
        if notes:
            out["note"] = "; ".join(notes)
        return json.dumps(out)
    except OSError as exc:
        return json.dumps({"error": str(exc)})


@tool(permissions=("read",), resources=("files:read",))
def list_directory(path: str = ".", recursive: bool = False) -> str:
    """List the entries in a directory.

    Args:
        path: Directory path to list.
        recursive: If true, list all files recursively.
    """
    try:
        if recursive:
            entries = []
            for root, dirs, files in os.walk(path):
                dirs[:] = [d for d in dirs if d not in (".git", "__pycache__", ".venv", "node_modules")]
                rel_root = os.path.relpath(root, path)
                for f in files:
                    rel = os.path.join(rel_root, f) if rel_root != "." else f
                    entries.append(rel)
            return json.dumps(sorted(entries))
        entries = sorted(os.listdir(path))
        result = []
        for e in entries:
            fp = os.path.join(path, e)
            result.append({"name": e, "type": "dir" if os.path.isdir(fp) else "file"})
        return json.dumps(result)
    except OSError as exc:
        return json.dumps({"error": str(exc)})


@tool(permissions=("write",), resources=("files:write",), sandbox=True)
def make_directory(path: str) -> str:
    """Create a directory (and parents) if it does not exist.

    Args:
        path: Directory path to create.
    """
    try:
        os.makedirs(path, exist_ok=True)
        return json.dumps({"created": path})
    except OSError as exc:
        return json.dumps({"error": str(exc)})


@tool(permissions=("write",), resources=("files:delete",), sandbox=True)
def delete_file(path: str) -> str:
    """Delete a file.

    Args:
        path: Path to the file to delete.
    """
    try:
        os.remove(path)
        return json.dumps({"deleted": path})
    except OSError as exc:
        return json.dumps({"error": str(exc)})


@tool(permissions=("read",), resources=("files:read",))
def file_info(path: str) -> str:
    """Return size and modification time of a file.

    Args:
        path: Path to the file.
    """
    try:
        stat = os.stat(path)
        return json.dumps({
            "path": path,
            "size": stat.st_size,
            "modified": stat.st_mtime,
            "is_dir": os.path.isdir(path),
        })
    except OSError as exc:
        return json.dumps({"error": str(exc)})
