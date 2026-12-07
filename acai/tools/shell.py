"""Shell tool — execute arbitrary commands."""

from __future__ import annotations

import json
import subprocess
from typing import Optional

from acai.orchestrator.tools import tool


@tool(permissions=("execute",), resources=("shell:execute",), sandbox=True)
def run(command: str, cwd: Optional[str] = None, timeout: int = 300) -> str:
    """Execute a shell command and return its output.

    Args:
        command: The shell command to execute.
        cwd: Working directory for the command.
        timeout: Maximum seconds before the command is killed.
    """
    try:
        proc = subprocess.run(
            command, shell=True, cwd=cwd,
            capture_output=True, text=True, timeout=timeout,
        )
        return json.dumps({
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "returncode": proc.returncode,
        })
    except subprocess.TimeoutExpired:
        return json.dumps({"error": "timeout", "timeout": timeout})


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
        proc = subprocess.run(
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
def bash(command: str, timeout_s: int = 120) -> str:
    """Run a command with ``bash -lc`` and return its combined output and exit code.

    You choose the timeout for each command (1 to 86400 seconds); long jobs
    can run in the background with ``&`` / ``nohup`` and be checked later.

    Args:
        command: The bash command (may be a multi-line script).
        timeout_s: Seconds before the command is killed (default 120).
    """
    try:
        timeout = int(timeout_s)
    except (TypeError, ValueError):
        timeout = 120
    timeout = max(BASH_TIMEOUT_MIN, min(BASH_TIMEOUT_MAX, timeout))
    try:
        proc = subprocess.run(
            ["bash", "-lc", command], capture_output=True, text=True,
            timeout=timeout, stdin=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout or ""
        if isinstance(out, bytes):
            out = out.decode("utf-8", "replace")
        return f"{out}\n[exit: timeout after {timeout}s]".lstrip("\n")
    output = (proc.stdout or "") + (proc.stderr or "")
    return f"{output}\n[exit code: {proc.returncode}]".lstrip("\n")
