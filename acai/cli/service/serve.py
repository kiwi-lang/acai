"""`acai service serve`: `acai uber` as a systemd user service (~/.config/systemd/user/acai.service).

Usage::

    acai service serve                                # 127.0.0.1:5050, workspace ~/acai/workspace
    acai service serve --host 0.0.0.0 --workspace /opt/acai/workspace
    acai service serve --print                        # show the unit, change nothing
    acai service serve --uninstall
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass

from argklass import argument
from argklass.command import Command

from . import common


def render_unit(command: list[str], env: dict[str, str], workdir: str, url: str) -> str:
    return "\n".join([
        "# written by `acai service serve`: rewrite it with the same command, remove it with --uninstall",
        "[Unit]",
        f"Description=Acai AI agent swarm server on {url}",
        "After=network-online.target",
        "Wants=network-online.target",
        "",
        "[Service]",
        "Type=simple",
        f"WorkingDirectory={common.quote(workdir)}",
        *common.env_lines(env),
        common.exec_line(command),
        "Restart=on-failure",
        # updates and POST /tracker/restart exit 42 once the ticket runs stopped
        "RestartForceExitStatus=42",
        "RestartSec=3",
        # SIGTERM to the server only: it stops the ticket runs at their next tool round
        # (they resume after the restart) while their tools finish; then the rest goes
        "KillMode=mixed",
        # covers tracker.restart_timeout (600 s) + the shutdown itself
        "TimeoutStopSec=720",
        "",
        "[Install]",
        "WantedBy=default.target",
        "",
    ])


@dataclass
class ServeArguments:
    host: str = "127.0.0.1"  # interface to listen on (0.0.0.0: every interface)
    port: int = common.DEFAULT_PORT  # port
    workspace: str = None  # workspace folder (ACAI_WORKSPACE, else ~/acai/workspace)
    internal_llm: bool = False  # let acai start its own LLM server (default: external)
    env: list[str] = argument(action="append", default=[])  # more environment, KEY=VALUE, repeatable
    no_start: bool = False  # write the unit, do not enable / start it
    force: bool = False  # install even when the system-wide acai.service runs
    print: bool = False  # print the unit and change nothing
    uninstall: bool = False  # stop, disable and remove the unit


class Serve(Command):
    """`acai uber` as a systemd user service"""

    name: str = "serve"

    Arguments = ServeArguments

    @staticmethod
    def execute(opts) -> int:
        name = common.SERVE_UNIT
        path = common.units_folder() / f"{name}.service"
        if opts.uninstall:
            if common.can_manage():
                common.systemctl("disable", "--now", f"{name}.service", check=False)
            if path.exists():
                path.unlink()
                common.log(f"removed {path}")
            if common.can_manage():
                common.systemctl("daemon-reload", check=False)
            return 0

        workspace = os.path.abspath(os.path.expanduser(opts.workspace)) if opts.workspace \
            else common.default_workspace()
        command = [*common.acai_command(), "uber", "--host", opts.host, "--port", str(opts.port),
                   "--extern_llm", "0" if opts.internal_llm else "1"]
        env = common.captured_env(opts.env, ACAI_WORKSPACE=workspace, ACAI_PORT=str(opts.port))
        url = f"http://{'127.0.0.1' if opts.host in ('0.0.0.0', '::') else opts.host}:{opts.port}"
        text = render_unit(command, env, os.path.dirname(workspace), url)
        if opts.print:
            print(text)
            return 0

        if not common.can_manage():
            common.log("systemctl not found (systemd only). The unit would be:\n")
            print(text)
            return 1
        if common.system_unit_active() and not opts.force:
            common.log(f"the system-wide {common.SYSTEM_UNIT_FILE} is running (the former sudo installer): "
                       "stop it first (sudo systemctl disable --now acai), or pass --force")
            return 1

        os.makedirs(workspace, exist_ok=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        common.log(f"wrote {path}")
        common.systemctl("daemon-reload")
        if opts.no_start:
            common.log(f"start it: systemctl --user enable --now {name}")
            return 0
        common.systemctl("enable", f"{name}.service")
        # restart, not start: a reinstall picks up the new unit
        common.systemctl("restart", f"{name}.service")
        common.log(f"acai on {url} (workspace {workspace}); logs: journalctl --user -u {name} -f")
        if shutil.which("loginctl"):
            common.log(f"keep it running after logout: loginctl enable-linger {os.environ.get('USER', '$USER')}")
        return 0


COMMANDS = Serve
