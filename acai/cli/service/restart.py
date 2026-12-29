"""`acai service restart`: restart the server without losing the ticket runs in flight.

Usage::

    acai service restart                 # runs stop at their next tool round, resume after it
    acai service restart --wait run      # wait for the runs to end instead
    acai service restart --now           # exit at once (runs resume from their last checkpoint)
    acai service restart --cancel        # call off a restart that waits for runs
    acai service restart --no_follow     # ask, do not wait for the new server

It asks the running server (POST /tracker/restart): new runs stop at once, each run
in flight stops right after its next checkpoint and gives its ticket back, then the
server exits and systemd starts it again; the tickets' next runs resume where they
stopped. A server that does not answer is restarted with `systemctl --user restart acai`.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass

from argklass import argument
from argklass.command import Command

from . import common


def log(message: str) -> None:
    print(f"[restart] {message}", file=sys.stderr, flush=True)


def server_pid(url: str) -> int | None:
    try:
        return common.http_json("GET", f"{url}/version", timeout=5).get("pid")
    except Exception:
        return None


def runs(url: str) -> list[dict]:
    try:
        return common.http_json("GET", f"{url}/tracker/dispatch", timeout=5).get("runs") or []
    except Exception:
        return []


def follow(url: str, old_pid: int | None, limit: float, poll: float = 2.0) -> int:
    """Wait for a server process other than *old_pid* to answer (at most *limit* s)."""
    start, last = time.time(), None
    while time.time() - start < limit:
        pid = server_pid(url)
        if pid is not None and pid != old_pid:
            log(f"the server is back (pid {pid}, {time.time() - start:.0f}s)")
            return 0
        if pid is None:
            state = "down, waiting for systemd to start it"
        else:
            left = runs(url)
            state = (f"{len(left)} run(s) finishing their tool round: "
                     + ", ".join(r.get("task_id", "?") for r in left)) if left else "exiting"
        if state != last:
            log(state)
            last = state
        time.sleep(poll)
    log(f"no new server after {limit:.0f}s: see journalctl --user -u {common.SERVE_UNIT}")
    return 1


@dataclass
class RestartArguments:
    url: str = None  # orchestrator API of the server (http://127.0.0.1:$ACAI_PORT/agent)
    wait: str = argument(default="round", choices=["round", "run"])  # stop runs at their next tool round, or wait for them to end
    timeout: float = 0  # s: round: cancel runs still in a round after it (0: tracker.restart_timeout, 600); run: stop waiting (0: never)
    now: bool = False  # exit at once; the runs resume from their last checkpoint
    cancel: bool = False  # call off a pending restart
    no_follow: bool = False  # do not wait for the new server to answer


class Restart(Command):
    """Restart the server; ticket runs stop at a round boundary and resume after"""

    name: str = "restart"

    Arguments = RestartArguments

    @staticmethod
    def execute(opts) -> int:
        url = opts.url or common.server_url()
        if opts.cancel:
            try:
                out = common.http_json("DELETE", f"{url}/tracker/restart")
            except Exception as exc:
                log(f"the server at {url} does not answer ({type(exc).__name__})")
                return 1
            log("restart cancelled" if out.get("cancelled") else "no restart was pending")
            return 0

        old_pid = server_pid(url)
        if old_pid is None:
            log(f"the server at {url} does not answer")
            if common.is_active(common.SERVE_UNIT):
                common.systemctl("restart", f"{common.SERVE_UNIT}.service", check=False)
                return 0 if opts.no_follow else follow(url, None, 180)
            if common.system_unit_active():
                log("the system-wide acai.service runs it: sudo systemctl restart acai")
            else:
                log("no running acai unit: nothing to restart")
            return 1

        query = f"wait={opts.wait}&timeout={opts.timeout:g}" + ("&now=true" if opts.now else "")
        out = common.http_json("POST", f"{url}/tracker/restart?{query}")
        waiting = out.get("waiting_for") or []
        if opts.now or not waiting:
            log("restarting now")
        elif opts.wait == "run":
            log(f"restarting once {len(waiting)} ticket run(s) are done "
                f"(cancel: acai service restart --cancel)")
        else:
            log(f"{len(waiting)} ticket run(s) stop at their next tool round, then the server "
                f"restarts; they resume after it")
        if opts.no_follow:
            return 0
        if opts.wait == "run" and not opts.now:
            limit = (opts.timeout or 24 * 3600) + 180
        else:
            limit = (opts.timeout or 600) + 180
        return follow(url, old_pid, limit)


COMMANDS = Restart
