"""``subprocess.run`` that kills the whole process tree on timeout.

``subprocess.run(..., timeout=)`` kills only its direct child: a ``bash -lc`` running
``for f in tests/*.py; do ./lython $f; done`` dies, the test it started keeps running (one ran
3 h at its sandbox's 12 GiB cap, 2026-12-29). Here the child starts a new session (its own
process group) and on timeout the whole group gets SIGKILL. A background job (``cmd &``) is in
that group too: it lives on when the command returns in time, it dies with it on timeout.
"""

from __future__ import annotations

import os
import signal
import subprocess


def kill_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        proc.kill()
    except OSError:
        pass


def run(args, *, timeout: float | None = None, input=None, **kwargs) -> subprocess.CompletedProcess:
    """Like :func:`subprocess.run` (``capture_output``, ``text``, ``cwd``, ``env``, ``shell``,
    ``stdin``...), but in a new process group that is SIGKILLed as a whole on timeout.
    Raises :class:`subprocess.TimeoutExpired` with the output read so far."""
    if kwargs.pop("capture_output", False):
        kwargs["stdout"] = subprocess.PIPE
        kwargs["stderr"] = subprocess.PIPE
    if input is not None:
        kwargs["stdin"] = subprocess.PIPE
    kwargs.pop("check", None)
    with subprocess.Popen(args, start_new_session=True, **kwargs) as proc:
        try:
            out, err = proc.communicate(input, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            kill_group(proc)
            try:
                # grandchildren are dead too, so the pipes close: no hang here
                out, err = proc.communicate(timeout=10)
            except subprocess.TimeoutExpired:
                out, err = exc.output, exc.stderr
            raise subprocess.TimeoutExpired(proc.args, timeout, output=out, stderr=err) from None
        except BaseException:
            kill_group(proc)
            raise
        return subprocess.CompletedProcess(proc.args, proc.returncode, out, err)
