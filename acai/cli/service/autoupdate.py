"""`acai service auto-update`: run `acai service update` from a systemd user timer.

Usage::

    acai service auto-update                          # daily, ~/.config/systemd/user/acai-update.timer
    acai service auto-update --on_calendar hourly     # any systemd OnCalendar= value
    acai service auto-update --print                  # show the units, change nothing
    acai service auto-update --uninstall              # stop and remove the timer
    acai service auto-update --run-now                # also run an update now

Two units: `acai-update.service` (oneshot, runs `acai service update`) and `acai-update.timer`
(Persistent: a run missed while the machine was off happens at the next boot; a random delay
spreads the runs). Logs: `journalctl --user -u acai-update`.
"""

from __future__ import annotations

from dataclasses import dataclass

from argklass import argument
from argklass.command import Command

from acai.orchestrator import updater

from . import common


def render_service(command: list[str], env: dict[str, str]) -> str:
    return "\n".join([
        "# written by `acai service auto-update`: rewrite it with the same command, remove it with --uninstall",
        "[Unit]",
        "Description=Update acai and restart its server when idle",
        "After=network-online.target",
        "Wants=network-online.target",
        "",
        "[Service]",
        "Type=oneshot",
        "WorkingDirectory=%h",
        "TimeoutStartSec=30min",
        *common.env_lines(env),
        common.exec_line(command),
        "",
    ])


def render_timer(on_calendar: str, delay: str) -> str:
    return "\n".join([
        "# written by `acai service auto-update`",
        "[Unit]",
        "Description=Update acai periodically",
        "",
        "[Timer]",
        f"OnCalendar={on_calendar}",
        f"RandomizedDelaySec={delay}",
        "Persistent=true",
        f"Unit={common.UPDATE_UNIT}.service",
        "",
        "[Install]",
        "WantedBy=timers.target",
        "",
    ])


@dataclass
class AutoUpdateArguments:
    on_calendar: str = "daily"  # when to check, a systemd OnCalendar= value
    delay: str = "1h"  # RandomizedDelaySec= of the timer
    port: int = None  # port of the server to restart (ACAI_PORT, else 5050)
    drain_timeout: float = 0  # restart anyway after this many seconds of draining (0: wait)
    env: list[str] = argument(action="append", default=[])  # more environment, KEY=VALUE, repeatable
    no_start: bool = False  # write the units, do not enable the timer
    run_now: bool = False  # also run an update now
    print: bool = False  # print the units and change nothing
    uninstall: bool = False  # stop, disable and remove the timer and its service


class AutoUpdate(Command):
    """Update acai periodically (a systemd user timer running `acai service update`)"""

    name: str = "auto-update"

    Arguments = AutoUpdateArguments

    @staticmethod
    def execute(opts) -> int:
        folder = common.units_folder()
        name = common.UPDATE_UNIT
        if opts.uninstall:
            if common.can_manage():
                common.systemctl("disable", "--now", f"{name}.timer", check=False)
            for suffix in ("timer", "service"):
                path = folder / f"{name}.{suffix}"
                if path.exists():
                    path.unlink()
                    common.log(f"removed {path}")
            if common.can_manage():
                common.systemctl("daemon-reload", check=False)
            return 0

        method = updater.install_method()
        if method["command"] is None:
            common.log(f"note: this installation is not upgraded from PyPI: {method['hint']}")
        command = [*common.acai_command(), "service", "update"]
        if opts.drain_timeout:
            command += ["--drain_timeout", f"{opts.drain_timeout:g}"]
        port = str(opts.port) if opts.port else None
        service = render_service(command, common.captured_env(opts.env, ACAI_PORT=port))
        timer = render_timer(opts.on_calendar, opts.delay)
        if opts.print:
            print(f"# {folder / f'{name}.service'}\n{service}")
            print(f"# {folder / f'{name}.timer'}\n{timer}")
            return 0
        if not common.can_manage():
            common.log("systemctl not found (systemd only)")
            return 1

        folder.mkdir(parents=True, exist_ok=True)
        for suffix, text in (("service", service), ("timer", timer)):
            path = folder / f"{name}.{suffix}"
            path.write_text(text)
            common.log(f"wrote {path}")
        common.systemctl("daemon-reload")
        if opts.no_start:
            common.log(f"enable it: systemctl --user enable --now {name}.timer")
        else:
            common.systemctl("enable", "--now", f"{name}.timer")
            common.log(f"next run: systemctl --user list-timers {name}.timer")
        if opts.run_now:
            common.systemctl("start", "--no-block", f"{name}.service")
        common.log(f"logs: journalctl --user -u {name}")
        return 0


COMMANDS = AutoUpdate
