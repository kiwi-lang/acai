"""The server's own worker for ACAI roles.

For each project whose ``auto_run`` is on, every ACAI role (``runner:
acai``, ``auto: true``) with a ticket waiting in a state it takes gets that
ticket claimed and run in the server (the same run as ``POST
/tasks/{id}/run``, with no HTTP client attached), ``per_role`` runs per
role at a time (``tracker.per_role``, default 1) and ``max_runs`` in all
(``tracker.max_runs``, default 1; both read from ``acai.yaml`` or
ACAI_TRACKER_*).  Each run gets its own sandbox, so more runs cost memory (12 GB cap
each) and share the LLM server's KV cache.  Roles further down the chain go
first (``depth``: the solver before the planner), so a ticket is finished
before new work starts.  It looks every ``interval`` seconds and as soon as
a ticket lands somewhere (:meth:`TrackerService.subscribe`).

Tickets it claimed and never finished (the server was killed mid-run) are
given back to the state they came from when it starts; a run cut short by a
shutdown releases its ticket the same way (see ``run_task``).
"""

from __future__ import annotations

import asyncio
import logging
import time

log = logging.getLogger(__name__)

#: claims are signed "<NAME>:<role>"
NAME = "acai-dispatch"


def role_depths(wf) -> dict[str, int]:
    """How far down the chain each role is: steps from the start state along
    the roles' ``next`` (the planner takes backlog: 0; the solver takes the
    planner's next: 1).  Roles off the chain get 0."""
    depth: dict[str, int] = {}
    state_depth = {wf.default_state: 0}
    frontier = [wf.default_state]
    while frontier:
        st = frontier.pop(0)
        for r in wf.roles.values():
            if st in r.takes and r.name not in depth:
                depth[r.name] = state_depth[st]
                if r.next and r.next not in state_depth:
                    state_depth[r.next] = state_depth[st] + 1
                    frontier.append(r.next)
    return depth


class Dispatcher:
    def __init__(self, service, run_ticket, *, interval: float = 30.0, max_runs: int = 0,
                 backoff: float = 300.0, name: str = NAME, per_role: int = 0,
                 llm_ready=None):
        self.service = service              # TrackerService
        self.run_ticket = run_ticket        # async (task_id) -> None, runs to the end
        #: () -> "" when the LLM answers, else why not. Checked before claiming:
        #: claiming with the LLM down left a claim + release + empty run per ticket
        #: every 5 min (lython 2026-12-29, 7 h: 488 of them)
        self.llm_ready = llm_ready
        self.llm_down = ""                  # why the last check failed ("" = up)
        self.interval = interval
        from acai.orchestrator.config import option   # env ACAI_TRACKER_*, or acai.yaml tracker:
        from acai.orchestrator.config import capped_by_agent_limit
        self._fixed = (max_runs, per_role)  # given by the caller: not taken from the config
        self.max_runs = capped_by_agent_limit(max_runs or option("tracker.max_runs", int, 1) or 1)
        self.per_role = per_role or option("tracker.per_role", int, 1) or 1
        self.backoff = backoff
        self.name = name
        self.runs: dict[tuple[str, str, str], dict] = {}  # (project, role, task) -> info
        self._tasks: dict[tuple[str, str, str], asyncio.Task] = {}
        self._held: dict[tuple[str, str], tuple[float, str]] = {}  # until, why
        self._wake: asyncio.Event | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._main: asyncio.Task | None = None
        self.draining = False                # no new runs: a restart waits for the ones in flight
        self._drain: asyncio.Task | None = None
        from acai.tracker.software import SoftwareRoles
        self.software = SoftwareRoles(service)   # runner: software roles (CI gate, conflicts)
        self._software: asyncio.Task | None = None

    # ------------------------------------------------------------------

    def agent_name(self, role: str) -> str:
        return f"{self.name}:{role}"

    def wake(self, *_a) -> None:
        """Look now (any thread)."""
        if self._loop is not None and self._wake is not None:
            self._loop.call_soon_threadsafe(self._wake.set)

    def apply_limits(self, changed: set[str] | None = None) -> None:
        """Take ``tracker.max_runs`` / ``tracker.per_role`` / ``limits.agents`` from the config
        again (a reload of acai.yaml, :mod:`acai.orchestrator.config_reload`). A lower limit
        lets the runs in flight finish; a higher one starts runs at the next pass, now."""
        from acai.orchestrator.config import capped_by_agent_limit, option
        max_runs, per_role = self._fixed
        self.max_runs = capped_by_agent_limit(max_runs or option("tracker.max_runs", int, 1) or 1)
        self.per_role = per_role or option("tracker.per_role", int, 1) or 1
        if self._loop is not None and self._wake is not None:
            self._loop.call_soon_threadsafe(self._wake.set)

    async def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._wake = asyncio.Event()
        self.service.subscribe(self.wake)
        try:
            await asyncio.to_thread(self.recover)
        except Exception:
            log.exception("dispatch: recovery failed")
        self._main = asyncio.create_task(self._run_forever(), name="tracker-dispatch")

    async def stop(self) -> None:
        self.service.unsubscribe(self.wake)
        tasks = [t for t in [self._main, self._software, *self._tasks.values()] if t is not None]
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def recover(self) -> list[str]:
        """Give back the tickets this dispatcher claimed and never finished."""
        released = []
        for p in self.service.projects.list():
            try:
                wf = self.service.workflow(p.name)
            except Exception:
                continue
            for role in wf.roles.values():
                if role.runner != "acai":
                    continue
                for t in self.service.queue.list(status=role.working):
                    ext = t.ext or {}
                    if t.project != p.name or ext.get("role") != role.name:
                        continue
                    if ext.get("claimed_by") != self.agent_name(role.name):
                        continue
                    try:
                        self.service.release(t.id, author=self.name,
                                             reason="the server restarted during the run")
                        released.append(t.id)
                        from acai.utils import run_health
                        run_health.record("run_released", project=p.name, task_id=t.id,
                                          agent=role.name,
                                          detail="the server restarted during the run")
                        log.info("dispatch: released %s (%s) after a restart", t.id, role.name)
                    except Exception:
                        log.exception("dispatch: release of %s failed", t.id)
        return released

    # ------------------------------------------------------------------

    async def _run_forever(self) -> None:
        while True:
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("dispatch: pass failed")
            assert self._wake is not None
            try:
                await asyncio.wait_for(self._wake.wait(), self.interval)
            except asyncio.TimeoutError:
                pass
            self._wake.clear()

    def candidates(self) -> list[tuple[str, str]]:
        """(project, role) pairs the dispatcher plays."""
        out = []
        for p in self.service.projects.list():
            if not getattr(p, "auto_run", False):
                continue
            try:
                wf = self.service.workflow(p.name)
            except Exception as exc:
                log.warning("dispatch: %s has no usable workflow: %s", p.name, exc)
                continue
            depth = role_depths(wf)
            mine = [r for r in wf.roles.values()
                    if r.runner == "acai" and r.auto and r.takes]
            mine.sort(key=lambda r: -depth.get(r.name, 0))
            out.extend((p.name, r.name) for r in mine)
        return out

    async def drain(self, timeout: float = 0) -> bool:
        """Start no more runs and wait for the ones in flight (all of them, or *timeout* s).

        True when none is left. A server restart goes through this so it does
        not kill a run half way (lython 80f219 lost two runs to restarts, 2026-12-28).
        """
        self.draining = True
        start = time.time()
        while self._tasks:
            if timeout and time.time() - start > timeout:
                return False
            await asyncio.wait(list(self._tasks.values()), timeout=5)
        return True

    async def stop_runs(self, timeout: float = 0) -> bool:
        """Stop every run at its next tool round, for a restart that loses nothing.

        New runs stop at once; each run in flight stops right after its next
        checkpoint and gives its ticket back, and the next run of that ticket
        resumes there (:mod:`acai.tasks.interrupt`). Runs still going after
        *timeout* s (0: ``tracker.restart_timeout``, default 600) are cancelled:
        they keep their last checkpoint and lose the round in progress.
        True when every run stopped at a round boundary.
        """
        from acai.orchestrator.config import option
        from acai.tasks import interrupt

        timeout = timeout or option("tracker.restart_timeout", float, 600.0) or 600.0
        self.draining = True
        interrupt.request_stop()
        if self.runs:
            log.warning("dispatch: stopping %d run(s) at their next tool round (%.0fs at most)",
                        len(self.runs), timeout)
        try:
            done = await self.drain(timeout)
            if not done:
                left = [t for t in self._tasks.values() if not t.done()]
                log.warning("dispatch: %d run(s) still in a tool round after %.0fs: cancelled",
                            len(left), timeout)
                for t in left:
                    t.cancel()
                await asyncio.gather(*left, return_exceptions=True)
        finally:
            interrupt.clear()       # no run left to stop; draining keeps new ones out
        return done

    def restart_when_idle(self, exit_fn, timeout: float = 0, *, at_round: bool = True) -> None:
        """Stop the runs, then call *exit_fn* (the server exits for systemd to restart it).

        *at_round* (default): stop each run at its next tool round, it resumes after
        the restart (:meth:`stop_runs`); else wait for the runs to end (*timeout*
        s, 0 = no limit)."""
        if self._drain is not None and not self._drain.done():
            return

        async def go():
            if at_round:
                done = await self.stop_runs(timeout)
                how = "at a round boundary" if done else "some cancelled"
            else:
                done = await self.drain(timeout)
                how = "idle" if done else "timeout"
            log.warning("dispatch: runs stopped (%s), restarting", how)
            exit_fn()

        self._drain = asyncio.ensure_future(go())

    def cancel_restart(self) -> bool:
        from acai.tasks import interrupt

        was = self.draining
        if self._drain is not None:
            self._drain.cancel()
            self._drain = None
        interrupt.clear()
        self.draining = False
        self.wake()
        return was

    def _software_pass(self) -> None:
        """Play the software roles in the background (gh calls are slow); one pass at a time."""
        if self._software is not None and not self._software.done():
            return

        async def go():
            try:
                moves = await asyncio.to_thread(self.software.tick)
                if moves:
                    log.info("dispatch: software roles moved %d ticket(s)", len(moves))
            except Exception:
                log.exception("dispatch: software roles failed")

        self._software = asyncio.ensure_future(go())

    async def tick(self) -> int:
        """One pass: start a run for every free role with a ticket waiting."""
        started = 0
        self._software_pass()
        if self.draining:
            return 0
        now = time.time()
        keys = self.candidates()
        if keys and self.llm_ready is not None and len(self._tasks) < self.max_runs:
            try:
                why = await asyncio.to_thread(self.llm_ready)
            except Exception as exc:
                why = f"{type(exc).__name__}: {exc}"
            if why and why != self.llm_down:
                log.warning("dispatch: LLM unavailable, no claims until it answers: %s", why)
            elif not why and self.llm_down:
                log.info("dispatch: LLM answers again")
            self.llm_down = why
            if why:
                return 0
        for key in keys:
            while len(self._tasks) < self.max_runs and self.running(key) < self.per_role:
                held = self._held.get(key)
                if held and held[0] > now:
                    break
                project, role = key
                try:
                    task = await asyncio.to_thread(
                        self.service.claim, project, role, self.agent_name(role))
                except Exception as exc:
                    self._hold(key, f"claim failed: {exc}")
                    break
                if task is None:
                    break
                run = (project, role, task.id)
                self.runs[run] = {"project": project, "role": role, "task_id": task.id,
                                  "title": task.title, "since": time.time()}
                self._tasks[run] = asyncio.create_task(self._run(run, task.id),
                                                       name=f"tracker-run-{task.id[:8]}")
                started += 1
        return started

    def running(self, key: tuple[str, str]) -> int:
        """Runs of a (project, role) in flight."""
        return sum(1 for run in self._tasks if run[:2] == key)

    def _hold(self, key, why: str) -> None:
        log.warning("dispatch: %s/%s paused %.0fs: %s", *key, self.backoff, why)
        self._held[key] = (time.time() + self.backoff, why)

    async def _run(self, run, task_id: str) -> None:
        try:
            log.info("dispatch: %s/%s runs %s", *run[:2], task_id)
            await self.run_ticket(task_id)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.exception("dispatch: run of %s failed", task_id)
            self._hold(run[:2], f"run of {task_id} failed: {exc}")
        finally:
            self._tasks.pop(run, None)
            self.runs.pop(run, None)
            self.wake()

    def status(self) -> dict:
        now = time.time()
        return {
            "max_runs": self.max_runs,
            "draining": self.draining,
            "llm_down": self.llm_down,
            "per_role": self.per_role,
            "interval": self.interval,
            "roles": [f"{p}/{r}" for p, r in self.candidates()],
            "runs": list(self.runs.values()),
            "held": [{"project": p, "role": r, "until": until, "why": why}
                     for (p, r), (until, why) in self._held.items() if until > now],
        }
