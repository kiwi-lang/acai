"""Clean-ups the file tools make on what an agent writes, so it does not spend
calls on them (lython, 2026-12-29: a whole edit to remove one stray space).

* A stray leading space: a line of new code indented by exactly one space
  (not a `` *`` comment continuation) in a code file whose existing text has
  no such line.  No code style indents by one space, but models now and then
  emit one at the start of a line.  The space is removed and the tool says so.
* clang-format (opt-in per project, ``Project.clang_format``): the orchestrator
  sets ``ACAI_CLANG_FORMAT`` (the binary) in the sandbox's environment, and the
  lines an edit changed are formatted with the repo's ``.clang-format``
  (``--fallback-style=none``: a repo without one is left alone).
"""

from __future__ import annotations

import os
import re
import subprocess

#: files whose new lines lose a stray leading space
CODE_EXT = {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".py", ".pyi"}
#: files clang-format formats
CLANG_EXT = {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx"}
ENV = "ACAI_CLANG_FORMAT"

_ONE = re.compile(r"^ (?=[^ \t*])", re.M)


def _ext(path: str) -> str:
    return os.path.splitext(path)[1].lower()


def fixes_stray_space(path: str, original: str) -> bool:
    """Whether new lines written to *path* (now holding *original*) lose a
    one-space indentation: a code file that has no such line itself."""
    return _ext(path) in CODE_EXT and not _ONE.search(original or "")


def strip_stray_space(text: str) -> tuple[str, int]:
    """*text* without the one-space indentation of its lines; how many lines."""
    out, n = _ONE.subn("", text)
    return out, n


def clang_format_bin() -> str:
    """The clang-format binary when the project formats its code, else ""."""
    b = os.environ.get(ENV, "").strip()
    return b if b and os.path.isfile(b) and os.access(b, os.X_OK) else ""


def clang_format(path: str, ranges: list[tuple[int, int]] | None = None) -> bool:
    """Format *path* in place (only the 1-based line *ranges*, else all of it)
    when the project asked for it.  True when the file changed.  Never raises."""
    binary = clang_format_bin()
    if not binary or _ext(path) not in CLANG_EXT or not os.path.isfile(path):
        return False
    args = [binary, "-i", "--style=file", "--fallback-style=none"]
    for a, b in ranges or []:
        a = max(1, int(a))
        args.append(f"--lines={a}:{max(a, int(b))}")
    try:
        with open(path, "rb") as f:
            before = f.read()
        subprocess.run([*args, path], capture_output=True, timeout=60, check=False)
        with open(path, "rb") as f:
            return f.read() != before
    except (OSError, subprocess.SubprocessError):
        return False
