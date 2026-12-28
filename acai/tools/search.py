"""Search tools — glob file paths and grep/ripgrep contents (read-only)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess

from acai.orchestrator.tools import tool


@tool(permissions=("read",), resources=("files:read",))
def glob_files(pattern: str, path: str = ".") -> str:
    """Find files matching a glob pattern under a directory, newest first.

    Args:
        pattern: Glob pattern (e.g. ``**/*.py``). Use ``**`` for recursive search.
        path: Root directory to search in.
    """
    import glob as globmod

    root = os.path.abspath(path)
    if not os.path.isdir(root):
        return json.dumps({"error": f"not a directory: {root}"})

    try:
        matches = globmod.glob(
            pattern,
            root_dir=root,
            recursive=True,
        )
    except Exception as exc:
        return json.dumps({"error": str(exc)})

    def mtime_key(rel: str) -> float:
        fp = os.path.join(root, rel)
        try:
            return os.path.getmtime(fp)
        except OSError:
            return 0.0

    matches.sort(key=mtime_key, reverse=True)
    return json.dumps({"root": root, "matches": matches, "count": len(matches)})


# Directories a code search never wants (ripgrep skips them through .gitignore; grep needs telling).
_GREP_EXCLUDE_DIRS = (".git", "build", "node_modules", "__pycache__", ".venv", "dist")
# Static binaries shipped with the workspace tools (the sandbox image has no ripgrep).
_EXTRA_BIN_DIRS = ("/opt/acai/workspace/tools/bin",)


def _ripgrep() -> str | None:
    found = shutil.which("rg")
    if found:
        return found
    for d in _EXTRA_BIN_DIRS:
        cand = os.path.join(d, "rg")
        if os.access(cand, os.X_OK):
            return cand
    return None


def resolve_search_target(path: str, glob_filter: str) -> tuple[str, str]:
    """A glob that is really a path (``src/sema/sema.h``) becomes the path searched.

    ``grep --include`` and ``rg --glob`` only see what they are given: a filter
    with a ``/`` in it matched nothing before, silently.
    """
    if glob_filter and "/" in glob_filter and not any(c in glob_filter for c in "*?["):
        joined = glob_filter if os.path.isabs(glob_filter) else os.path.join(path or ".", glob_filter)
        if os.path.exists(joined):
            return joined, ""
    return path or ".", glob_filter


def _search_cmd(rg: str | None, pattern: str, path: str, *, glob_filter: str = "",
                output_mode: str = "content", context_before: int = 0, context_after: int = 0,
                context_lines: int = 0, case_insensitive: bool = False, line_numbers: bool = True,
                file_type: str = "") -> list[str]:
    if rg:
        cmd = [rg, "--color", "never", "--no-heading"]
        if output_mode == "files_with_matches":
            cmd.append("-l")
        elif output_mode == "count":
            cmd.append("-c")
        if case_insensitive:
            cmd.append("-i")
        if line_numbers and output_mode == "content":
            cmd.append("-n")
        if output_mode == "content":
            if context_lines > 0:
                cmd.extend(["-C", str(context_lines)])
            else:
                if context_before > 0:
                    cmd.extend(["-B", str(context_before)])
                if context_after > 0:
                    cmd.extend(["-A", str(context_after)])
        if glob_filter:
            cmd.extend(["--glob", glob_filter])
        if file_type:
            cmd.extend(["--type", file_type])
        cmd.extend(["-e", pattern, path])
        return cmd
    # -E: the pattern is an extended regex (`a|b`, `(x)+`), like ripgrep's syntax; -I skips binaries
    cmd = ["grep", "--color=never", "-E", "-I"]
    if case_insensitive:
        cmd.append("-i")
    if output_mode == "files_with_matches":
        cmd.append("-rl")
    elif output_mode == "count":
        cmd.extend(["-r", "-c"])
    else:
        cmd.append("-rn" if line_numbers else "-r")
        if context_lines > 0:
            cmd.extend(["-C", str(context_lines)])
        else:
            if context_before > 0:
                cmd.extend(["-B", str(context_before)])
            if context_after > 0:
                cmd.extend(["-A", str(context_after)])
    if glob_filter:
        cmd.extend(["--include", glob_filter])
    for d in _GREP_EXCLUDE_DIRS:
        cmd.append(f"--exclude-dir={d}")
    cmd.extend(["-e", pattern, path])
    return cmd


def _run(cmd: list[str], timeout: int = 60) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def _no_match_hint(rg: str | None, proc: subprocess.CompletedProcess, pattern: str, path: str,
                   glob_filter: str, case_insensitive: bool) -> str:
    """Say why a search found nothing, so the next call is not a guess."""
    if not os.path.exists(path):
        return f"{path} does not exist"
    err = (proc.stderr or "").strip()
    if proc.returncode not in (0, 1) and err:
        return f"the search failed: {err.splitlines()[-1][:300]}"
    if "\\|" in pattern:
        return "the pattern uses \\| : the regex syntax is extended, write a|b for alternation"
    if glob_filter and os.path.isdir(path):
        import glob as globmod
        if not globmod.glob(glob_filter if "/" in glob_filter else f"**/{glob_filter}",
                            root_dir=path, recursive=True):
            return f"no file under {path} matches the glob {glob_filter!r}"
    if not case_insensitive:
        try:
            again = _run(_search_cmd(rg, pattern, path, glob_filter=glob_filter,
                                     output_mode="count", case_insensitive=True))
            n = sum(int(l.rsplit(":", 1)[-1]) for l in (again.stdout or "").splitlines()
                    if l.rsplit(":", 1)[-1].isdigit())
            if n:
                return f"no match, but {n} ignoring case (pass case_insensitive=true)"
        except (subprocess.TimeoutExpired, OSError):
            pass
    return "no match"


def _per_file_counts(rg: str | None, pattern: str, path: str, glob_filter: str,
                     case_insensitive: bool, file_type: str = "", top: int = 25) -> list[str]:
    """``file: count`` for the files with the most matches, to narrow a broad search."""
    try:
        proc = _run(_search_cmd(rg, pattern, path, glob_filter=glob_filter, output_mode="count",
                                case_insensitive=case_insensitive, file_type=file_type))
    except (subprocess.TimeoutExpired, OSError):
        return []
    rows = []
    for line in (proc.stdout or "").splitlines():
        name, _, n = line.rpartition(":")
        if n.isdigit() and int(n) > 0:
            rows.append((int(n), name or path))
    rows.sort(reverse=True)
    return [f"{name}: {n}" for n, name in rows[:top]]


@tool(permissions=("read",), resources=("files:read",))
def grep(
    pattern: str,
    path: str = ".",
    glob_filter: str = "",
    output_mode: str = "content",
    context_before: int = 0,
    context_after: int = 0,
    context_lines: int = 0,
    case_insensitive: bool = False,
    line_numbers: bool = True,
    file_type: str = "",
    head_limit: int = 200,
) -> str:
    """Search file contents with ripgrep (``rg``), or ``grep -E`` as fallback.

    The pattern is an extended regex (``a|b``, ``foo\\(``). Build directories and
    ``.git`` are skipped. A search with more matches than ``head_limit`` also
    returns ``files``: the match count of the busiest files, to narrow the next
    search with ``path`` or ``glob_filter``. A search with no match says why in ``hint``.

    Args:
        pattern: Regex pattern to search for.
        path: File or directory to search.
        glob_filter: Optional glob for files (e.g. ``*.py``); a relative file path works too.
        output_mode: ``content``, ``files_with_matches``, or ``count``.
        context_before: Lines of context before each match (``rg -B``).
        context_after: Lines of context after each match (``rg -A``).
        context_lines: Lines before and after (``rg -C``); overrides B/A if > 0.
        case_insensitive: Case-insensitive search.
        line_numbers: Show line numbers in content mode.
        file_type: Ripgrep ``--type`` (e.g. ``py``, ``cpp``) when using ``rg``.
        head_limit: Max lines or files to return (depending on mode).
    """
    rg = _ripgrep()
    path, glob_filter = resolve_search_target(path, glob_filter)
    cmd = _search_cmd(rg, pattern, path, glob_filter=glob_filter, output_mode=output_mode,
                      context_before=context_before, context_after=context_after,
                      context_lines=context_lines, case_insensitive=case_insensitive,
                      line_numbers=line_numbers, file_type=file_type)
    try:
        proc = _run(cmd)
        raw = (proc.stdout or "").strip()
        lines = raw.splitlines()
        truncated = len(lines) > head_limit
        lines = lines[:head_limit]
        out = {
            "backend": "rg" if rg else "grep",
            "command": cmd,
            "returncode": proc.returncode,
            "lines": lines,
            "truncated": truncated,
        }
        if not lines:
            out["hint"] = _no_match_hint(rg, proc, pattern, path, glob_filter, case_insensitive)
        elif truncated and output_mode == "content":
            out["files"] = _per_file_counts(rg, pattern, path, glob_filter, case_insensitive, file_type)
        return json.dumps(out)
    except subprocess.TimeoutExpired:
        return json.dumps({"error": "grep timed out"})
    except OSError as exc:
        return json.dumps({"error": str(exc)})
