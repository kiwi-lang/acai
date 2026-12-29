"""`acai service status`: versions (running, installed, PyPI), the units, the next update."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass

from argklass import argument
from argklass.command import Command

from acai.orchestrator import updater

from . import common


def unit_state(unit: str, user: bool = True) -> str:
    if not common.can_manage():
        return "no systemctl"
    scope = ["--user"] if user else []
    out = subprocess.run(["systemctl", *scope, "show", unit, "--property=LoadState,ActiveState,UnitFileState",
                          "--value"], capture_output=True, text=True)
    load, active, enabled = (out.stdout.split("\n") + ["", "", ""])[:3]
    if load == "not-found":
        return "not installed"
    return f"{active}, {enabled or 'static'}"


def next_run(timer: str) -> str:
    out = subprocess.run(["systemctl", "--user", "show", timer, "--property=NextElapseUSecRealtime", "--value"],
                         capture_output=True, text=True)
    return out.stdout.strip() or "-"


@dataclass
class StatusArguments:
    url: str = None  # orchestrator API of the server (http://127.0.0.1:$ACAI_PORT/agent)


class Status(Command):
    """Versions of acai and the state of its user units"""

    name: str = "status"

    Arguments = StatusArguments

    @staticmethod
    def execute(opts) -> int:
        url = opts.url or common.server_url()
        method = updater.install_method()
        try:
            latest = updater.fetch_latest(timeout=10)
        except Exception as exc:
            latest = f"? ({type(exc).__name__})"
        try:
            running = common.http_json("GET", f"{url}/version", timeout=10).get("version")
        except Exception:
            running = None
        rows = [
            ("installed", f"{updater.installed_version() or '?'} ({method['kind']})"),
            ("running", f"{running} at {url}" if running else f"- (no answer at {url})"),
            ("PyPI", latest),
            (f"{common.SERVE_UNIT}.service", unit_state(f"{common.SERVE_UNIT}.service")),
            (f"{common.UPDATE_UNIT}.timer", unit_state(f"{common.UPDATE_UNIT}.timer")),
        ]
        if "active" in rows[-1][1].split(",")[0]:
            rows.append(("next update", next_run(f"{common.UPDATE_UNIT}.timer")))
        if common.SYSTEM_UNIT_FILE.exists():
            rows.append(("system acai.service", unit_state("acai.service", user=False)))
        if method["kind"] == "editable":
            rows.append(("source", updater.source_root() or "?"))
        width = max(len(k) for k, _ in rows)
        for key, value in rows:
            print(f"{key:<{width}}  {value}")
        return 0


COMMANDS = Status
