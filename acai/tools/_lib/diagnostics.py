"""Read build and test output: every compiler error at once, failed tests, crashes.

The lython solver runs (2026-12-28) rebuilt once per error: the tool returned the
last 4000 characters of a 200 kB ninja log, which held one error (or none: just the
"ninja: build stopped" line). ``compiler_errors`` lists them all, deduplicated, with
the caret lines, so one build gives the whole to-do list.
"""

from __future__ import annotations

import os
import re
import shlex
import signal

_DIAG = re.compile(
    r"^(?P<file>[^\s:][^:\n]*?):(?P<line>\d+):(?:(?P<col>\d+):)?\s+"
    r"(?P<sev>fatal error|error|warning|note|Error|Warning)\s*(?:\[[^\]]*\])?:\s*(?P<msg>.*)$")
_LINK = re.compile(
    r"(undefined reference to .*|multiple definition of .*|cannot find -l\S+|"
    r"ld(?:\.\w+)?: (?:error: )?.*|collect2: error: .*|clang(?:\+\+)?: error: linker .*|"
    r"Undefined symbols for architecture .*)$")
_FAILED = re.compile(r"^FAILED: (?:\[code=\d+\] )?(.*)$")
_CMAKE = re.compile(r"^CMake Error(?: at (?P<file>[^:]+):(?P<line>\d+))?.*$")
_IN_SCOPE = re.compile(r"^\S[^:]*: (?:In |At global scope|In instantiation)")


def _rel(path: str, cwd: str) -> str:
    if cwd and os.path.isabs(path):
        try:
            rel = os.path.relpath(path, cwd)
            if not rel.startswith(".."):
                return rel
        except ValueError:
            pass
    return path


def compiler_errors(output: str, cwd: str = "", limit: int = 40,
                    with_warnings: bool = False) -> dict:
    """Errors (and their notes) parsed from *output*, deduplicated across translation units."""
    lines = output.splitlines()
    errors: list[dict] = []
    seen: set[tuple] = set()
    warnings = 0
    current: dict | None = None
    link: list[str] = []
    failed: list[str] = []
    cmake: list[str] = []
    for i, raw in enumerate(lines):
        line = raw.rstrip()
        m = _DIAG.match(line)
        if m:
            sev = m.group("sev").lower()
            if sev == "note" and current is not None:
                if len(current["notes"]) < 4:
                    current["notes"].append(f"{_rel(m.group('file'), cwd)}:{m.group('line')}: {m.group('msg')[:300]}")
                continue
            if sev == "warning":
                warnings += 1
                if not with_warnings:
                    current = None
                    continue
            key = (os.path.basename(m.group("file")), m.group("line"), m.group("msg"))
            if key in seen:
                current = None
                continue
            seen.add(key)
            current = {"file": _rel(m.group("file"), cwd), "line": int(m.group("line")),
                       "col": int(m.group("col") or 0), "severity": sev,
                       "message": m.group("msg")[:400], "context": [], "notes": []}
            # the code line and the caret line gcc / clang print under the message
            for nxt in lines[i + 1:i + 4]:
                if (_DIAG.match(nxt) or _FAILED.match(nxt) or _IN_SCOPE.match(nxt)
                        or nxt.startswith(("In file included", "[", "                 from "))):
                    break
                if nxt.strip():
                    current["context"].append(nxt.rstrip()[:200])
            if len(errors) < limit:
                errors.append(current)
            continue
        fm = _FAILED.match(line)
        if fm:
            current = None
            tgt = fm.group(1).strip()
            if tgt not in failed:
                failed.append(tgt[:200])
            continue
        cm = _CMAKE.match(line)
        if cm:
            block = [line]
            for nxt in lines[i + 1:i + 8]:
                if not nxt.strip() and len(block) > 1:
                    break
                block.append(nxt.rstrip())
            cmake.append("\n".join(block)[:800])
            continue
        lm = _LINK.search(line)
        if lm and ("undefined reference" in line or "multiple definition" in line or
                   "collect2" in line or "ld" in line.split(":")[0] or "linker" in line or
                   "Undefined symbols" in line):
            txt = lm.group(1)[:300]
            if txt not in link:
                link.append(txt)
    out: dict = {"errors": errors, "error_count": len(seen)}
    if len(seen) > len(errors):
        out["errors_not_shown"] = len(seen) - len(errors)
    if warnings:
        out["warning_count"] = warnings
    if link:
        out["link_errors"] = link[:20]
    if failed:
        out["failed_targets"] = failed[:20]
    if cmake:
        out["cmake_errors"] = cmake[:5]
    return out


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------

_CTEST_FAILED = re.compile(r"^\s*\d+\s+-\s+(?P<name>.+?)\s+\((?P<why>[^)]+)\)\s*$")
_CTEST_CRASH = re.compile(r"\*\*\*Exception: (?P<sig>\w+)|\((?P<why>SEGFAULT|Subprocess aborted|"
                          r"Child aborted|ILLEGAL|BUS|Timeout|OTHER_FAULT|Exception)\)", re.I)
_CRASH_TEXT = re.compile(r"Segmentation fault|SIGSEGV|SIGABRT|SIGBUS|SIGILL|SIGFPE|Aborted \(core dumped\)|"
                         r"terminate called after throwing|AddressSanitizer|stack smashing detected")


def ctest_failures(output: str) -> list[dict]:
    """``[{name, why}]`` from ctest's "The following tests FAILED:" list."""
    out: list[dict] = []
    tail = output.split("The following tests FAILED:", 1)
    if len(tail) < 2:
        return out
    for line in tail[1].splitlines():
        m = _CTEST_FAILED.match(line)
        if m:
            out.append({"name": m.group("name"), "why": m.group("why")})
        elif line.strip() and out and not line.startswith(" "):
            break
    return out


def crash_signal(returncode: int, output: str) -> str:
    """The name of the signal that killed the run (``SIGSEGV``), or ``""``."""
    sig = 0
    if returncode < 0:
        sig = -returncode
    elif 128 < returncode < 160:
        sig = returncode - 128
    if sig in (signal.SIGSEGV, signal.SIGABRT, signal.SIGBUS, signal.SIGILL, signal.SIGFPE):
        return signal.Signals(sig).name
    m = _CTEST_CRASH.search(output)
    if m:
        why = (m.group("sig") or m.group("why") or "").lower()
        if why.startswith(("segfault", "sigsegv")):
            return "SIGSEGV"
        if "abort" in why:
            return "SIGABRT"
        if why in ("bus", "illegal", "other_fault", "exception"):
            return why.upper()
    m = _CRASH_TEXT.search(output)
    if m:
        t = m.group(0)
        return {"Segmentation fault": "SIGSEGV", "Aborted (core dumped)": "SIGABRT",
                "terminate called after throwing": "SIGABRT"}.get(t, t)
    return ""


def single_command(command: str) -> list[str] | None:
    """*command* as argv when it is one program run (no pipes, redirections or chains)."""
    if any(tok in command for tok in ("|", ";", "&&", "||", ">", "<", "$(", "`")):
        return None
    try:
        argv = shlex.split(command)
    except ValueError:
        return None
    # leading VAR=value assignments are kept for the caller to pass as env
    while argv and re.match(r"^[A-Za-z_]\w*=", argv[0]):
        argv = argv[1:]
    return argv or None


def gdb_argv(argv: list[str]) -> list[str]:
    return ["gdb", "-q", "-batch", "-nx",
            "-ex", "set pagination off", "-ex", "set disable-randomization off",
            "-ex", "set print thread-events off", "-ex", "handle SIGPIPE nostop noprint",
            "-ex", "run", "-ex", "bt 30", "-ex", "info registers rip pc",
            "--args", *argv]


_FRAME = re.compile(r"^#(\d+)\s+(?:0x[0-9a-f]+ in )?(.*?)(?: at (\S+):(\d+))?$")


def trim_backtrace(gdb_output: str, cwd: str = "") -> dict:
    """The crash line and the backtrace frames, with project frames marked."""
    lines = gdb_output.splitlines()
    signal_line = next((ln.strip() for ln in lines if "received signal" in ln or "terminated with signal" in ln), "")
    frames: list[str] = []
    in_bt = False
    for ln in lines:
        if ln.startswith("#"):
            in_bt = True
            m = _FRAME.match(ln)
            if m and m.group(3):
                where = _rel(m.group(3), cwd)
                frames.append(f"#{m.group(1)} {m.group(2)[:180]} at {where}:{m.group(4)}")
            else:
                frames.append(ln[:220])
        elif in_bt and ln.startswith("    "):
            continue
        elif in_bt and not ln.strip():
            continue
    out = {"signal": signal_line[:300], "backtrace": frames[:30]}
    if not frames:
        out["gdb_tail"] = "\n".join(lines[-20:])[-2000:]
    return out
