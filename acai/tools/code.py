"""Code tools — search, outline, test, lint, typecheck, and build.

Project-scoped development tools that operate within a worktree.
The worktree path is communicated to the agent via its system prompt
so it can pass it as the ``cwd`` argument.
"""

from __future__ import annotations

import ast
import json
import os
import re
import shlex
import shutil
import subprocess

from acai.orchestrator.tools import tool
from acai.tools._lib import cscan


# ---------------------------------------------------------------------------
# file_outline — AST-based for Python, regex fallback for others
# ---------------------------------------------------------------------------

_LANG_PATTERNS: dict[str, list[tuple[str, re.Pattern[str]]]] = {
    ".js":   [
        ("function",  re.compile(r"^(?:export\s+)?(?:async\s+)?function\s+(\w+)")),
        ("class",     re.compile(r"^(?:export\s+)?class\s+(\w+)")),
        ("variable",  re.compile(r"^(?:export\s+)?(?:const|let|var)\s+(\w+)")),
    ],
    ".ts":   [],  # filled from .js below
    ".tsx":  [],
    ".jsx":  [],
    ".go":   [
        ("function",  re.compile(r"^func\s+(?:\(\w+\s+\*?\w+\)\s+)?(\w+)")),
        ("type",      re.compile(r"^type\s+(\w+)")),
        ("variable",  re.compile(r"^var\s+(\w+)")),
    ],
    ".rs":   [
        ("function",  re.compile(r"^(?:pub\s+)?(?:async\s+)?fn\s+(\w+)")),
        ("struct",    re.compile(r"^(?:pub\s+)?struct\s+(\w+)")),
        ("enum",      re.compile(r"^(?:pub\s+)?enum\s+(\w+)")),
        ("trait",     re.compile(r"^(?:pub\s+)?trait\s+(\w+)")),
        ("impl",      re.compile(r"^impl(?:<[^>]+>)?\s+(\w+)")),
    ],
    ".java": [
        ("class",     re.compile(r"^(?:public|private|protected)?\s*(?:static\s+)?class\s+(\w+)")),
        ("interface", re.compile(r"^(?:public\s+)?interface\s+(\w+)")),
        ("method",    re.compile(r"^\s{2,4}(?:public|private|protected)\s+.*?\s+(\w+)\s*\(")),
    ],
    ".rb":   [
        ("class",     re.compile(r"^class\s+(\w+)")),
        ("module",    re.compile(r"^module\s+(\w+)")),
        ("method",    re.compile(r"^\s*def\s+(\w+)")),
    ],
}
_LANG_PATTERNS[".ts"] = _LANG_PATTERNS[".js"]
_LANG_PATTERNS[".tsx"] = _LANG_PATTERNS[".js"]
_LANG_PATTERNS[".jsx"] = _LANG_PATTERNS[".js"]


def _python_outline(source: str) -> list[dict]:
    """Extract top-level symbols from Python source using the AST."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [{"error": f"SyntaxError: {exc}"}]

    symbols: list[dict] = []
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = [a.arg for a in node.args.args]
            symbols.append({
                "type": "function",
                "name": node.name,
                "args": args,
                "line_start": node.lineno,
                "line_end": node.end_lineno or node.lineno,
            })
        elif isinstance(node, ast.ClassDef):
            members: list[dict] = []
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    members.append({
                        "type": "method",
                        "name": child.name,
                        "line_start": child.lineno,
                        "line_end": child.end_lineno or child.lineno,
                    })
            symbols.append({
                "type": "class",
                "name": node.name,
                "line_start": node.lineno,
                "line_end": node.end_lineno or node.lineno,
                "members": members,
            })
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    symbols.append({
                        "type": "variable",
                        "name": target.id,
                        "line_start": node.lineno,
                        "line_end": node.end_lineno or node.lineno,
                    })
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            symbols.append({
                "type": "variable",
                "name": node.target.id,
                "line_start": node.lineno,
                "line_end": node.end_lineno or node.lineno,
            })
        elif isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
            symbols.append({
                "type": "import",
                "name": ", ".join(names),
                "line_start": node.lineno,
                "line_end": node.end_lineno or node.lineno,
            })
        elif isinstance(node, ast.ImportFrom):
            symbols.append({
                "type": "import",
                "name": f"from {node.module or '?'}",
                "line_start": node.lineno,
                "line_end": node.end_lineno or node.lineno,
            })
    return symbols


def _regex_outline(source: str, ext: str) -> list[dict]:
    """Fallback outline using regex patterns keyed by file extension."""
    patterns = _LANG_PATTERNS.get(ext, [])
    if not patterns:
        return []

    symbols: list[dict] = []
    lines = source.splitlines()
    for i, line in enumerate(lines, start=1):
        for kind, pat in patterns:
            m = pat.match(line)
            if m:
                symbols.append({
                    "type": kind,
                    "name": m.group(1),
                    "line_start": i,
                    "line_end": i,
                })
                break
    return symbols


@tool(permissions=("read",), resources=("code:read",))
def file_outline(path: str) -> str:
    """Return the top-level structure of a source file — functions, classes, variables, and their line ranges.

    Use this before ``read_file`` to understand a file's layout and decide
    which sections to read, or ``code_show_symbol`` to print one of them.
    Python uses the AST; C/C++, JS/TS, Java, Rust, Go and C# use a brace
    scanner (functions, methods, classes, namespaces with first-last lines).

    Args:
        path: Path to the source file to outline.
    """
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            source = f.read()
    except OSError as exc:
        return json.dumps({"error": str(exc)})

    total_lines = source.count("\n") + (1 if source and not source.endswith("\n") else 0)
    _, ext = os.path.splitext(path)
    ext = ext.lower()

    if ext == ".py":
        symbols = _python_outline(source)
    elif ext in cscan.BRACE_EXTS:
        symbols = [sym.to_dict() for sym in cscan.scan(source)] or _regex_outline(source, ext)
    else:
        symbols = _regex_outline(source, ext)

    return json.dumps({
        "path": path,
        "total_lines": total_lines,
        "language": ext.lstrip(".") or "unknown",
        "symbols": symbols,
    })


_SHOW_MAX_LINES = 250
_SHOW_MAX_MATCHES = 3
_SOURCE_EXTS = cscan.BRACE_EXTS | {".py"}


def _py_symbols(source: str) -> list[cscan.Symbol]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    def visit(node, parent: str) -> list[cscan.Symbol]:
        out = []
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                kind = "class" if isinstance(child, ast.ClassDef) else ("method" if parent else "function")
                start = min([child.lineno] + [d.lineno for d in getattr(child, "decorator_list", [])])
                sym = cscan.Symbol(kind, child.name, start, child.end_lineno or child.lineno,
                                   f"{'class' if kind == 'class' else 'def'} {child.name}",
                                   parent=parent.replace(".", "::"))
                sym.children = visit(child, f"{parent}.{child.name}" if parent else child.name)
                out.append(sym)
        return out

    return visit(tree, "")


def _symbols_of(path: str) -> tuple[list[cscan.Symbol], list[str]]:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            source = f.read()
    except OSError:
        return [], []
    ext = os.path.splitext(path)[1].lower()
    syms = _py_symbols(source) if ext == ".py" else cscan.scan(source)
    return syms, source.splitlines()


def _candidate_files(word: str, root: str, target: str, ignore_case: bool = False) -> list[str]:
    """Source files under *target* that mention *word* (ripgrep / grep -l)."""
    from acai.tools import search as _search

    if os.path.isfile(target):
        return [target]
    rg = _search._ripgrep()
    pat = rf"\b{re.escape(word)}\b" if not ignore_case else re.escape(word)
    if rg:
        cmd = [rg, "-l", "--no-messages"] + (["-i"] if ignore_case else []) + \
            [arg for e in sorted(_SOURCE_EXTS) for arg in ("-g", f"*{e}")] + ["-e", pat, target]
    else:
        cmd = ["grep", "-rlEI"] + (["-i"] if ignore_case else []) + \
            [f"--include=*{e}" for e in sorted(_SOURCE_EXTS)] + \
            [f"--exclude-dir={d}" for d in (".git", "build", "node_modules", "__pycache__", ".venv", "dist")] + \
            ["-e", pat, target]
    try:
        proc = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=30)
    except (subprocess.TimeoutExpired, OSError):
        return []
    files = [ln if os.path.isabs(ln) else os.path.join(root, ln) for ln in proc.stdout.splitlines() if ln]
    # definitions first: sources before headers before tests
    def rank(f):
        e = os.path.splitext(f)[1]
        return ("test" in f.lower(), e in (".h", ".hpp", ".hh", ".hxx"), len(f))
    return sorted(files, key=rank)[:200]


def _declarations(word: str, files: list[str], root: str, owner: str = "", limit: int = 5) -> list[str]:
    """Header lines declaring *word* (``ret word(args) const;``), in *owner*'s headers when given."""
    out = []
    decl = re.compile(rf"^(?:[\w:<>,*&~\[\]]+\s+)*?[\w:<>*&]*[\s*&]{re.escape(word)}\s*\([^;={{}}]*\)"
                      rf"(?:\s*(?:const|override|final|noexcept|volatile|&|&&|= ?0|= ?default|= ?delete))*\s*;$")
    owner_re = re.compile(rf"\b(?:class|struct)\s+{re.escape(owner)}\b") if owner else None
    for f in files:
        if os.path.splitext(f)[1].lower() not in (".h", ".hpp", ".hh", ".hxx", ".inl"):
            continue
        try:
            with open(f, encoding="utf-8", errors="replace") as fh:
                text = fh.read()
        except OSError:
            continue
        if owner_re and not owner_re.search(text):
            continue
        for i, line in enumerate(text.splitlines(), 1):
            st = line.strip()
            if st.startswith(("return", "//", "*", "#")) or word not in st:
                continue
            if decl.match(st):
                out.append(f"{os.path.relpath(f, root)}:{i}: {st[:200]}")
                if len(out) >= limit:
                    return out
    return out


@tool(permissions=("read",), resources=("code:read",))
def show_symbol(name: str, cwd: str = ".", path: str = "") -> str:
    """Print the source of a function, method, class or struct by name, with line numbers.

    Finds the definition (not just a mention) in C/C++, Python, JS/TS, Java,
    Rust, Go or C#: one call instead of search + outline + read_file.
    ``name`` may be qualified (``SemanticAnalyser::exec``, ``Lexer.next_token``)
    or bare (``exec`` gives every definition named so, overloads included; the
    first few are shown). Also lists header declarations. When nothing matches,
    ``suggestions`` holds the closest names.

    Args:
        name: Symbol name, bare or qualified with :: or . (Class::method).
        cwd: Project root / worktree directory.
        path: Optional file or directory (relative to cwd) to look in; empty = the whole project.
    """
    import difflib

    root = os.path.abspath(cwd or ".")
    target = os.path.join(root, path) if path else root
    if not os.path.exists(target):
        return json.dumps({"error": f"no such file or directory: {path}"})
    query = name.strip().replace(".", "::")
    while query.endswith("()"):
        query = query[:-2]
    last = query.split("::")[-1]
    if not re.match(r"^~?[\w$]+$|^operator", last):
        return json.dumps({"error": f"not a symbol name: {name!r}"})
    files = _candidate_files(last.lstrip("~"), root, target)
    matches = []
    for f in files:
        syms, lines = _symbols_of(f)
        for sym in cscan.walk(syms):
            if cscan.name_matches(sym, query):
                matches.append((f, sym, lines))
    # bodies before one-line stubs; exact qualified names first
    matches.sort(key=lambda m: (m[1].qualified.replace(".", "::") != query and m[1].name != query,
                                m[1].line_end - m[1].line_start < 1))
    out: dict = {"name": name, "count": len(matches)}
    shown = []
    for f, sym, lines in matches[:_SHOW_MAX_MATCHES]:
        a, b = sym.line_start, sym.line_end
        cut = b - a + 1 > _SHOW_MAX_LINES
        end = a + _SHOW_MAX_LINES - 1 if cut else b
        body = "\n".join(f"{i:>5}\t{lines[i - 1]}" for i in range(a, min(end, len(lines)) + 1))
        entry = {"path": os.path.relpath(f, root), "kind": sym.kind, "qualified": sym.qualified,
                 "line_start": a, "line_end": b, "source": body}
        if cut:
            entry["note"] = (f"{b - a + 1} lines: first {_SHOW_MAX_LINES} shown; "
                             f"read_file(offset={end + 1}) for the rest")
        shown.append(entry)
    out["matches"] = shown
    if len(matches) > len(shown):
        out["more"] = [f"{os.path.relpath(f, root)}:{s.line_start} {s.qualified}"
                       for f, s, _ in matches[len(shown):len(shown) + 20]]
    owner = query.split("::")[-2] if "::" in query else ""
    decls = _declarations(last, files, root, owner)
    if decls:
        out["declarations"] = decls
    if not matches:
        # names that look alike, from files mentioning a part of the name
        stem = re.sub(r"^(get|set|is|has|make|to)_?", "", last.lower())[:4] or last.lower()
        pool: set[str] = set()
        for f in _candidate_files(stem, root, target, ignore_case=True)[:60]:
            syms, _ = _symbols_of(f)
            pool.update(s.qualified for s in cscan.walk(syms))
        by_last = {}
        for q in pool:
            by_last.setdefault(re.split(r"::|\.", q)[-1], []).append(q)
        close = difflib.get_close_matches(last, list(by_last), n=8, cutoff=0.6)
        out["suggestions"] = sorted({q for c in close for q in by_last[c]})[:12]
        out["hint"] = ("no definition found" + (" (only declarations: the body may be generated, "
                       "or in a file type not scanned)" if decls else "")
                       + ("; files mentioning the name: " + ", ".join(os.path.relpath(f, root) for f in files[:5])
                          if files else ""))
    return json.dumps(out)


@tool(permissions=("read",), resources=("code:read",))
def search(pattern: str, cwd: str = ".", file_glob: str = "", max_results: int = 50,
           context_lines: int = 0, path: str = "") -> str:
    """Search for a regex in project files (ripgrep, or ``grep -E``; build dirs and .git skipped).

    The pattern is an extended regex: ``a|b`` is an alternation. With more
    matches than ``max_results`` the result lists ``files``: the busiest files
    and their counts, to narrow the next search. With none, ``hint`` says why.

    Args:
        pattern: Regular expression to search for.
        cwd: Project root / worktree directory.
        file_glob: Optional glob filter (e.g. "*.py"), or a file / directory path relative to cwd.
        max_results: Maximum number of matches to return.
        context_lines: Lines shown around each match (0 = the matching line only).
        path: Same as file_glob: a file or directory to search, absolute or relative to cwd.
    """
    from acai.tools import search as _search

    rg = _search._ripgrep()
    root = os.path.abspath(cwd or ".")
    target, glob_filter = _search.resolve_search_target(root, file_glob or path)
    rel = os.path.relpath(target, root)
    cmd = _search._search_cmd(rg, pattern, rel, glob_filter=glob_filter,
                              context_lines=max(0, min(int(context_lines or 0), 20)))
    try:
        proc = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=30)
        all_lines = proc.stdout.strip().splitlines()
        lines = all_lines[:max_results]
        out = {"matches": lines, "count": len(lines), "truncated": len(all_lines) > max_results}
        if not lines:
            out["hint"] = _search._no_match_hint(rg, proc, pattern, target, glob_filter, False)
        elif out["truncated"]:
            out["total"] = len(all_lines)
            prefix = root.rstrip("/") + "/"
            out["files"] = [f.removeprefix(prefix) for f in
                            _search._per_file_counts(rg, pattern, target, glob_filter, False)]
        return json.dumps(out)
    except subprocess.TimeoutExpired:
        return json.dumps({"error": "search timed out"})
    except OSError as exc:
        return json.dumps({"error": str(exc)})


@tool(permissions=("execute",), resources=("code:test",), sandbox=True)
def run_tests(cwd: str = ".", command: str = "", timeout: int = 300) -> str:
    """Run the project test suite (or one test program).

    If no command is specified, auto-detects the test framework
    (pytest for Python, npm test for JS/TS). A failing run lists
    ``failed_tests`` (ctest) and compiler ``errors``; a crash (segfault,
    abort) is rerun under gdb and the result has its ``backtrace``, with file:line
    for each frame: no printf debugging needed.

    Args:
        cwd: Project root / worktree directory.
        command: Explicit test command to run. Leave empty for auto-detect.
        timeout: Maximum seconds before the test run is killed.
    """
    if not command:
        if os.path.isfile(os.path.join(cwd, "pyproject.toml")) or os.path.isfile(os.path.join(cwd, "setup.py")):
            command = "python -m pytest -x --tb=short -q"
        elif os.path.isfile(os.path.join(cwd, "package.json")):
            command = "npm test"
        elif os.path.isfile(os.path.join(cwd, "Makefile")):
            command = "make test"
        else:
            return json.dumps({"error": "could not detect test framework — provide an explicit command"})

    res = json.loads(_run(command, cwd, timeout))
    if res.get("crash") or any(t.get("why", "") not in ("Failed",) for t in res.get("failed_tests", [])):
        res = _add_backtrace(res, command, cwd)
    return json.dumps(res)


@tool(permissions=("execute",), resources=("code:lint",), sandbox=True)
def lint(cwd: str = ".", command: str = "", timeout: int = 120) -> str:
    """Run the project linter.

    Auto-detects ruff/flake8 for Python, eslint for JS/TS.

    Args:
        cwd: Project root / worktree directory.
        command: Explicit lint command. Leave empty for auto-detect.
        timeout: Maximum seconds before the linter is killed.
    """
    if not command:
        if os.path.isfile(os.path.join(cwd, "pyproject.toml")) or os.path.isfile(os.path.join(cwd, "setup.py")):
            command = "python -m ruff check ."
        elif os.path.isfile(os.path.join(cwd, "package.json")):
            command = "npx eslint ."
        else:
            return json.dumps({"error": "could not detect linter — provide an explicit command"})

    return _run(command, cwd, timeout)


@tool(permissions=("execute",), resources=("code:typecheck",), sandbox=True)
def typecheck(cwd: str = ".", command: str = "", timeout: int = 120) -> str:
    """Run the project type checker.

    Auto-detects mypy/pyright for Python, tsc for TypeScript.

    Args:
        cwd: Project root / worktree directory.
        command: Explicit typecheck command. Leave empty for auto-detect.
        timeout: Maximum seconds before the type checker is killed.
    """
    if not command:
        if os.path.isfile(os.path.join(cwd, "tsconfig.json")):
            command = "npx tsc --noEmit"
        elif os.path.isfile(os.path.join(cwd, "pyproject.toml")) or os.path.isfile(os.path.join(cwd, "setup.py")):
            command = "python -m mypy ."
        else:
            return json.dumps({"error": "could not detect type checker — provide an explicit command"})

    return _run(command, cwd, timeout)


@tool(permissions=("execute",), resources=("code:build",), sandbox=True)
def build(cwd: str = ".", command: str = "", timeout: int = 300) -> str:
    """Build the project.

    Auto-detects common build systems (make, npm, pip). A failed build lists
    every compiler error once (``errors``: file, line, message, the code and
    caret lines, notes), plus ``link_errors``, ``cmake_errors`` and ninja's
    ``failed_targets``: fix them all, then build again.

    Args:
        cwd: Project root / worktree directory.
        command: Explicit build command. Leave empty for auto-detect.
        timeout: Maximum seconds before the build is killed.
    """
    if not command:
        if os.path.isfile(os.path.join(cwd, "Makefile")):
            command = "make"
        elif os.path.isfile(os.path.join(cwd, "package.json")):
            command = "npm run build"
        elif os.path.isfile(os.path.join(cwd, "pyproject.toml")):
            command = "python -m build"
        elif os.path.isfile(os.path.join(cwd, "setup.py")):
            command = "pip install -e ."
        else:
            return json.dumps({"error": "could not detect build system — provide an explicit command"})

    return _run(command, cwd, timeout)


def _run(command: str, cwd: str, timeout: int) -> str:
    """Execute a command and return structured JSON output.

    On failure the whole output is read: every compiler / linker error
    (``errors``), ctest's failed tests (``failed_tests``) and a crash signal
    (``crash``), so the agent fixes all of them before building again.
    """
    from acai.tools._lib import diagnostics as diag

    try:
        from acai.tools._lib import proc as _proc

        proc = _proc.run(
            command, shell=True, cwd=cwd,
            capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        out = {"error": f"timed out after {timeout}s", "command": command}
        partial = (exc.stdout or b"")
        if isinstance(partial, bytes):
            partial = partial.decode("utf-8", "replace")
        if partial:
            out["stdout"] = partial[-2000:]
        return json.dumps(out)
    out: dict = {"command": command, "returncode": proc.returncode, "passed": proc.returncode == 0}
    stdout, stderr = proc.stdout, proc.stderr
    if proc.returncode != 0:
        both = stdout + "\n" + stderr
        parsed = diag.compiler_errors(both, cwd=os.path.abspath(cwd or "."))
        if parsed["errors"] or len(parsed) > 2:
            out.update({k: v for k, v in parsed.items() if v or k == "errors"})
        failed = diag.ctest_failures(both)
        if failed:
            out["failed_tests"] = failed[:50]
        crash = diag.crash_signal(proc.returncode, both)
        if crash:
            out["crash"] = crash
        if parsed["errors"]:
            # the errors carry the information: keep less raw output
            stdout = stdout[-1200:]
            stderr = stderr[-600:]
    out["stdout"] = stdout[-4000:] if len(stdout) > 4000 else stdout
    out["stderr"] = stderr[-2000:] if len(stderr) > 2000 else stderr
    return json.dumps(out)


# ---------------------------------------------------------------------------
# crash backtraces
# ---------------------------------------------------------------------------

def _ctest_test_command(command: str, cwd: str, test: str) -> tuple[list[str], str] | None:
    """argv and working directory of *test*, asked from ctest (``-N -V``)."""
    seg_at = command.rfind("ctest")
    if seg_at < 0:
        return None
    prefix_end = max(command.rfind("&&", 0, seg_at), command.rfind(";", 0, seg_at))
    prefix = command[:prefix_end + (2 if command[prefix_end:prefix_end + 2] == "&&" else 1)] if prefix_end >= 0 else ""
    seg = command[seg_at:]
    seg = re.split(r"\s*(?:\|\||&&|;|\|)\s*", seg)[0]
    try:
        argv = shlex.split(seg)
    except ValueError:
        return None
    keep: list[str] = [argv[0]]
    i = 1
    while i < len(argv):
        a = argv[i]
        if a in ("--test-dir", "-C", "--build-config") and i + 1 < len(argv):
            keep += [a, argv[i + 1]]
            i += 2
            continue
        if a.startswith("--test-dir="):
            keep.append(a)
        i += 1
    query = prefix + " " + shlex.join(keep + ["-N", "-V", "-R", "^" + re.escape(test) + "$"])
    try:
        from acai.tools._lib import proc as _proc
        proc = _proc.run(query, shell=True, cwd=cwd, capture_output=True, text=True, timeout=60)
    except (subprocess.TimeoutExpired, OSError):
        return None
    m = re.search(r"Test command: (.+)", proc.stdout)
    if not m:
        return None
    try:
        test_argv = shlex.split(m.group(1).strip())
    except ValueError:
        return None
    wd = re.search(r"Working Directory: (.+)", proc.stdout)
    return test_argv, (wd.group(1).strip() if wd else cwd)


def _backtrace(argv: list[str], cwd: str, root: str, timeout: int = 180) -> dict:
    from acai.tools._lib import diagnostics as diag

    if not shutil.which("gdb"):
        return {"backtrace_error": "gdb is not installed here"}
    try:
        from acai.tools._lib import proc as _proc
        proc = _proc.run(diag.gdb_argv(argv), cwd=cwd, capture_output=True, text=True,
                              timeout=timeout, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return {"backtrace_error": f"gdb timed out after {timeout}s"}
    except OSError as exc:
        return {"backtrace_error": str(exc)}
    bt = diag.trim_backtrace(proc.stdout + "\n" + proc.stderr, cwd=root)
    if not bt["signal"] and not bt["backtrace"]:
        return {"backtrace_error": "no crash under gdb (it passed, or crashes only outside gdb)",
                "gdb_tail": (proc.stdout + proc.stderr)[-800:]}
    return bt


def _add_backtrace(res: dict, command: str, cwd: str) -> dict:
    """On a crash, rerun the crashed test under gdb and add its backtrace."""
    from acai.tools._lib import diagnostics as diag

    root = os.path.abspath(cwd or ".")
    crashed = [t for t in res.get("failed_tests", [])
               if diag.crash_signal(0, f"({t['why']})") or "exception" in t["why"].lower()]
    if crashed and "ctest" in command:
        target = _ctest_test_command(command, root, crashed[0]["name"])
        if target is None:
            res["backtrace_error"] = f"could not read the command of test {crashed[0]['name']!r} from ctest"
            return res
        argv, wd = target
        res["backtrace_of"] = shlex.join(argv)
        res.update(_backtrace(argv, wd, root))
        return res
    if res.get("crash"):
        argv = diag.single_command(command)
        if argv:
            res["backtrace_of"] = shlex.join(argv)
            res.update(_backtrace(argv, root, root))
        else:
            res["backtrace_hint"] = ("the command crashed: run the crashing program alone "
                                     "(no pipes or &&) with code_run_tests to get a backtrace")
    return res


@tool(permissions=("read", "write", "execute"), resources=("code:read",))
def batch(calls: list[dict], stop_on_error: bool = True) -> str:
    """Run several tool calls in one turn, in order; every result comes back at once.

    Use it when you already know the next calls: read the three files you need,
    apply edits to several files then build, or show a few symbols. Each call
    is ``{"tool": "<tool name>", "args": {...}}``, with the same names and
    arguments as when called directly, at most 20. With ``stop_on_error`` the
    batch stops at the first failed call (the rest are reported as not run).
    Not for calls that depend on the result of an earlier one: send those after reading it.

    Args:
        calls: List of {"tool": name, "args": {...}} objects, run in order.
        stop_on_error: Stop at the first call that fails (default true).
    """
    # The harness (TaskGraph.execute_tool_call, acai/tasks/batch.py) expands this
    # tool so each call gets the agent's checks and hooks; reaching here means a
    # client called it without the harness (MCP).
    return json.dumps({"error": "code_batch runs inside the ACAI agent loop only; call the tools one by one"})
