"""Background shell jobs: ``shell_bash(background=true)`` starts one, ``shell_wait`` collects it.

A job runs ``bash -lc <command>`` in its own process group, its output going to a log
file. A watcher thread waits for it and SIGKILLs the whole group at its deadline (like
:func:`acai.tools._lib.proc.run`). The table lives in the process that runs the shell
tools: the task's sandbox container (one per task), or the host worker without a sandbox;
jobs are tagged with the run that started them (conversation / task id) so one agent
neither sees nor waits on another's.

The shell tools add a line for each job of the run that ended since it was last reported
(:func:`finished_notes`), so the agent learns about it on its next shell call without
polling with ``sleep``.
"""

from __future__ import annotations

import os
import signal
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field

#: running jobs one run may have at once (each may itself use several cores)
MAX_RUNNING = 4
#: output kept from a job's log in a result
TAIL_LINES = 200
TAIL_CHARS = 20_000


@dataclass
class Job:
    id: int
    owner: str
    command: str
    log_path: str
    proc: subprocess.Popen
    timeout: float
    started: float = field(default_factory=time.time)
    ended: float | None = None
    returncode: int | None = None
    timed_out: bool = False
    reported: bool = False

    @property
    def running(self) -> bool:
        return self.ended is None

    def elapsed(self) -> float:
        return (self.ended or time.time()) - self.started

    def status(self) -> str:
        if self.running:
            return f"running for {self.elapsed():.0f} s"
        if self.timed_out:
            return f"killed after its {self.timeout:.0f} s timeout"
        return f"exit {self.returncode} after {self.elapsed():.0f} s"


_lock = threading.Lock()
_jobs: dict[int, Job] = {}
_next_id = 1


def owner_key() -> str:
    """The run the current tool call belongs to ("" outside a run)."""
    try:
        from acai.orchestrator.context import current_context

        ctx = current_context()
    except Exception:  # noqa: BLE001 - no orchestrator package in a bare sandbox
        return ""
    if ctx is None:
        return ""
    return str(ctx.conversation or ctx.task_id or "")


def _watch(job: Job) -> None:
    try:
        job.proc.wait(timeout=job.timeout)
    except subprocess.TimeoutExpired:
        job.timed_out = True
        try:
            os.killpg(job.proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        job.proc.wait()
    job.returncode = job.proc.returncode
    job.ended = time.time()


def start(command: str, timeout: float, owner: str | None = None) -> Job | str:
    """Start *command* in the background; the :class:`Job`, or an error text."""
    global _next_id
    owner = owner_key() if owner is None else owner
    with _lock:
        running = [j for j in _jobs.values() if j.owner == owner and j.running]
        if len(running) >= MAX_RUNNING:
            ids = ", ".join(str(j.id) for j in running)
            return (f"{len(running)} background jobs are already running (ids {ids}): "
                    "collect one with shell_wait before starting another")
        job_id = _next_id
        _next_id += 1
    log_dir = os.path.join(tempfile.gettempdir(), "acai-jobs")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"job-{job_id}.log")
    with open(log_path, "wb") as log:
        proc = subprocess.Popen(["bash", "-lc", command], stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)
    job = Job(job_id, owner, command, log_path, proc, timeout)
    with _lock:
        _jobs[job_id] = job
    threading.Thread(target=_watch, args=(job,), daemon=True,
                     name=f"acai-job-{job_id}").start()
    return job


def get(job_id: int, owner: str | None = None) -> Job | None:
    owner = owner_key() if owner is None else owner
    job = _jobs.get(int(job_id))
    return job if job is not None and job.owner == owner else None


def of_owner(owner: str | None = None) -> list[Job]:
    owner = owner_key() if owner is None else owner
    return [j for j in _jobs.values() if j.owner == owner]


def tail(job: Job, lines: int = TAIL_LINES) -> str:
    try:
        with open(job.log_path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 4 * TAIL_CHARS))
            data = f.read().decode("utf-8", "replace")
    except OSError as exc:
        return f"(no output: {exc})"
    out = data.splitlines()[-max(1, lines):]
    text = "\n".join(out)
    if len(text) > TAIL_CHARS:
        text = text[-TAIL_CHARS:]
    return text


def wait(ids: list[int], timeout: float, owner: str | None = None) -> list[Job]:
    """Wait until every job of *ids* (all running jobs of the run when empty) ended, or
    *timeout* seconds passed; the jobs waited on."""
    owner = owner_key() if owner is None else owner
    jobs = ([j for j in (get(i, owner) for i in ids) if j is not None] if ids
            else [j for j in of_owner(owner) if j.running or not j.reported])
    deadline = time.time() + max(0.0, timeout)
    while any(j.running for j in jobs) and time.time() < deadline:
        time.sleep(min(0.5, max(0.05, deadline - time.time())))
    return jobs


def finished_notes(owner: str | None = None) -> str:
    """One line per job of the run that ended and was not reported yet (marks them)."""
    owner = owner_key() if owner is None else owner
    lines = []
    with _lock:
        for job in _jobs.values():
            if job.owner == owner and not job.running and not job.reported:
                job.reported = True
                lines.append(f"[job {job.id} finished: {job.status()}; shell_wait(job={job.id}) "
                             f"shows its output] {job.command[:120]}")
    return "\n".join(lines)
