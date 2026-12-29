"""Shell tool — execute arbitrary commands."""

from __future__ import annotations

import json
import shlex
import subprocess

from acai.tools._lib import jobs as _jobs
from acai.tools._lib import proc as _proc
from typing import Optional

from acai.orchestrator.tools import tool


@tool(permissions=("execute",), resources=("shell:execute",), sandbox=True)
def run(command: str, cwd: Optional[str] = None, timeout: int = 300,
        background: bool = False) -> str:
    """Execute a shell command and return its output.

    Args:
        command: The shell command to execute.
        cwd: Working directory for the command.
        timeout: Maximum seconds before the command is killed.
        background: Start it and return a job id at once; shell_wait collects it.
    """
    if _truthy(background):
        if cwd:
            command = f"cd {shlex.quote(cwd)} && {command}"
        return _start_background(command, timeout, default=300)
    try:
        proc = _proc.run(
            command, shell=True, cwd=cwd,
            capture_output=True, text=True, timeout=timeout,
        )
        return json.dumps(_with_jobs({
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "returncode": proc.returncode,
        }))
    except subprocess.TimeoutExpired:
        return json.dumps(_with_jobs({"error": "timeout", "timeout": timeout}))


_INTERPRETERS = {"bash": ["bash"], "sh": ["sh"], "python3": ["python3"], "python": ["python3"]}


@tool(permissions=("execute",), resources=("shell:execute",), sandbox=True)
def run_script(script: str, interpreter: str = "bash", cwd: Optional[str] = None,
               timeout: int = 300) -> str:
    """Write a multi-line script to a temporary file and run it.

    Use this to perform several actions in one call (create files, run
    commands, check results) instead of many single commands.

    Args:
        script: The script body (several lines).
        interpreter: "bash" (default), "sh" or "python3".
        cwd: Working directory for the script.
        timeout: Maximum seconds before the script is killed.
    """
    import os
    import tempfile

    cmd = _INTERPRETERS.get(interpreter)
    if cmd is None:
        return json.dumps({"error": f"unknown interpreter {interpreter!r}",
                           "allowed": sorted(_INTERPRETERS)})
    suffix = ".py" if cmd[0].startswith("python") else ".sh"
    fd, path = tempfile.mkstemp(prefix="acai-script-", suffix=suffix)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(script)
        proc = _proc.run(
            cmd + [path], cwd=cwd, capture_output=True, text=True, timeout=timeout,
        )
        return json.dumps({
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "returncode": proc.returncode,
        })
    except subprocess.TimeoutExpired:
        return json.dumps({"error": "timeout", "timeout": timeout})
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


#: Freehand's command timeout range (seconds).
BASH_TIMEOUT_MIN, BASH_TIMEOUT_MAX = 1, 86_400


@tool(permissions=("execute",), resources=("shell:execute",), sandbox=True)
def bash(command: str, timeout_s: int = 120, background: bool = False) -> str:
    """Run a command with ``bash -lc`` and return its combined output and exit code.

    You choose the timeout for each command (1 to 86400 seconds).

    Independent commands sent as separate calls in the same reply run at the same
    time: run two test programs, or a test and a search, in one reply.

    ``background=true`` starts a long command (a full test suite, a big build) and
    returns at once with a job id, so you keep reading or editing while it runs; its
    timeout defaults to 1 h. When it ends, your next shell call says so; shell_wait
    returns its exit code and output. Use it instead of ``&`` + ``sleep``.

    Args:
        command: The bash command (may be a multi-line script).
        timeout_s: Seconds before the command is killed (default 120; 3600 in the background).
        background: Run it as a background job and return its id at once.
    """
    if _truthy(background):
        return _start_background(command, timeout_s, default=120)
    timeout = _clamp_timeout(timeout_s, 120)
    try:
        proc = _proc.run(
            ["bash", "-lc", command], capture_output=True, text=True,
            timeout=timeout, stdin=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout or ""
        if isinstance(out, bytes):
            out = out.decode("utf-8", "replace")
        return _with_notes(f"{out}\n[exit: timeout after {timeout}s]".lstrip("\n"))
    output = (proc.stdout or "") + (proc.stderr or "")
    return _with_notes(f"{output}\n[exit code: {proc.returncode}]".lstrip("\n"))


#: a background job's timeout when the call keeps the tool's foreground default
BACKGROUND_TIMEOUT = 3600


def _truthy(v) -> bool:
    return v not in (False, None, 0, "", "false", "False", "0", "no")


def _clamp_timeout(value, default: int) -> int:
    try:
        timeout = int(value)
    except (TypeError, ValueError):
        timeout = default
    return max(BASH_TIMEOUT_MIN, min(BASH_TIMEOUT_MAX, timeout))


def _start_background(command: str, timeout, default: int) -> str:
    t = _clamp_timeout(timeout, default)
    if t == default:  # the foreground default is too short for what goes in the background
        t = BACKGROUND_TIMEOUT
    job = _jobs.start(command, t)
    if isinstance(job, str):
        return _with_notes(f"[not started] {job}")
    return _with_notes(f"[job {job.id} started in the background, timeout {t} s] "
                       f"Keep working; your next shell call says when it ends, "
                       f"shell_wait(job={job.id}) returns its output.")


def _with_notes(text: str) -> str:
    notes = _jobs.finished_notes()
    return f"{text}\n{notes}" if notes else text


def _with_jobs(res: dict) -> dict:
    notes = _jobs.finished_notes()
    if notes:
        res["jobs"] = notes
    return res


@tool(permissions=("read",), resources=("shell:execute",), sandbox=True)
def wait(job: int = 0, timeout_s: int = 600, tail_lines: int = 200) -> str:
    """Wait for background jobs (shell_bash background=true) and return their output.

    Waits until the job ends or ``timeout_s`` passes, then gives its status (exit code,
    duration) and the last ``tail_lines`` lines of its output. ``job=0`` waits for every
    job of yours that is running or not yet collected. ``timeout_s=0`` only looks.

    Args:
        job: The job id shell_bash returned (0: all your jobs).
        timeout_s: Most seconds to wait (default 600).
        tail_lines: Lines of output to return per job (default 200).
    """
    try:
        ids = [int(job)] if int(job or 0) > 0 else []
    except (TypeError, ValueError):
        return f"[Tool error] job must be a job id (a number), not {job!r}"
    try:
        timeout = max(0, min(BASH_TIMEOUT_MAX, int(timeout_s)))
    except (TypeError, ValueError):
        timeout = 600
    try:
        lines = max(1, min(2000, int(tail_lines)))
    except (TypeError, ValueError):
        lines = 200
    if ids and _jobs.get(ids[0]) is None:
        known = ", ".join(str(j.id) for j in _jobs.of_owner()) or "none"
        return (f"[Tool error] no job {ids[0]} (your jobs: {known}; a sandbox restart "
                "loses running jobs: start it again)")
    jobs = _jobs.wait(ids, timeout)
    if not jobs:
        return "No background jobs to wait for."
    parts = []
    for j in jobs:
        if not j.running:
            j.reported = True
        out = _jobs.tail(j, lines if not j.running else min(lines, 20))
        parts.append(f"== job {j.id}: {j.status()} == {j.command[:200]}\n{out}")
    return _with_notes("\n\n".join(parts))
