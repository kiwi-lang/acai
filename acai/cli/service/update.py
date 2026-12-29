"""`acai service update`: upgrade acai, then restart the server once its ticket runs are done.

Usage::

    acai service update                # upgrade when PyPI has a newer release, restart the server
    acai service update --check        # say whether one is out, change nothing
    acai service update --force        # run the upgrade even when PyPI says up to date
    acai service update --no-restart

The upgrade uses the tool that installed acai (`uv tool upgrade acai-swarm`, pip or uv pip). A
source checkout (editable install) is pulled instead (`git pull --ff-only`, the UI rebuilt when it
changed), and left alone when it has local changes, is on no branch or has commits of its own.

The restart drains: `POST /tracker/restart` on the running server, which starts no new ticket
run and exits with code 42 once the runs in flight are done; systemd starts the new version.
When the server does not answer, a running `acai` user unit is restarted at once.
`acai service auto-update` runs this command from a systemd timer.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass

from argklass import argument
from argklass.command import Command

from acai.orchestrator import updater

from . import common


def log(message: str) -> None:
    print(f"[update] {message}", file=sys.stderr, flush=True)


# -- Restart -------------------------------------------------------------------

def running_version(url: str) -> str | None:
    try:
        return common.http_json("GET", f"{url}/version").get("version")
    except Exception:
        return None


def restart_server(url: str, drain_timeout: float = 0) -> int:
    """Ask the server to restart (its ticket runs stop at their next tool round and resume
    after it); fall back to `systemctl --user restart acai`"""
    try:
        out = common.http_json("POST", f"{url}/tracker/restart?timeout={drain_timeout:g}")
    except Exception as exc:
        log(f"the server at {url} does not answer ({type(exc).__name__})")
        if common.is_active(common.SERVE_UNIT):
            common.systemctl("restart", f"{common.SERVE_UNIT}.service", check=False)
            return 0 if common.is_active(common.SERVE_UNIT) else 1
        if common.system_unit_active():
            log("the system-wide acai.service runs it: sudo systemctl restart acai")
        else:
            log("no running acai unit: nothing to restart")
        return 0
    waiting = out.get("waiting_for") or []
    if waiting:
        log(f"restart requested: {len(waiting)} ticket run(s) stop at their next tool round, "
            f"then the server restarts and they resume (cancel: acai service restart --cancel)")
    else:
        log("restart requested: the server restarts now")
    return 0


# -- PyPI install ----------------------------------------------------------------

def run_update(check: bool = False, force: bool = False, restart: bool = True,
               url: str | None = None, drain_timeout: float = 0) -> int:
    url = url or common.server_url()
    method = updater.install_method()
    if method["kind"] == "editable":
        return run_source_update(check=check, force=force, restart=restart, url=url,
                                 drain_timeout=drain_timeout)

    previous = updater.installed_version() or updater.RUNNING_VERSION
    log(f"installed: {previous} ({method['kind']})")
    try:
        latest = updater.fetch_latest(timeout=15)
        log(f"latest on PyPI: {latest}")
    except Exception as exc:
        log(f"cannot reach PyPI ({type(exc).__name__}: {exc})")
        if not force:
            return 1
        latest = None

    newer = updater.is_newer(latest, previous)
    if check:
        log("an update is available" if newer else "up to date")
        if newer and method["command"] is None:
            log(f"but acai cannot update this installation: {method['hint']}")
        return 0
    if method["command"] is None:
        if newer or force:
            log(f"cannot update this installation: {method['hint']}")
            return 2
        log("up to date")
        return 0

    installed = previous
    if newer or force:
        with common.update_lock() as locked:
            if not locked:
                log(f"another update is running ({common.cache_dir() / 'update.lock'})")
                return 1
            log(f"running: {' '.join(method['command'])}")
            try:
                proc = subprocess.run(method["command"], timeout=updater.UPGRADE_TIMEOUT)
            except subprocess.TimeoutExpired:
                log(f"the upgrade did not finish in {updater.UPGRADE_TIMEOUT}s")
                return 1
            if proc.returncode != 0:
                log(f"the upgrade failed ({proc.returncode}); {previous} is still installed")
                return proc.returncode
        installed = updater.installed_version() or previous
        log(f"updated {previous} -> {installed}" if installed != previous else f"still {installed}")
    else:
        log("up to date")

    # restart when the server runs another version than the one on disk (also catches a
    # restart an earlier update could not do)
    running = running_version(url)
    if running is None:
        stale = installed != previous
    else:
        stale = running != installed
        if stale:
            log(f"the server runs {running}, {installed} is installed")
    if not stale:
        return 0
    if not restart:
        log("not restarting (--no-restart)")
        return 0
    return restart_server(url, drain_timeout)


# -- Source checkout -------------------------------------------------------------

def git(root: str, *args: str, check: bool = True) -> str:
    proc = subprocess.run(["git", "-C", root, *args], capture_output=True, text=True)
    if check and proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {(proc.stderr or proc.stdout).strip()}")
    return proc.stdout.strip()


def build_ui(root: str) -> int:
    ui = os.path.join(root, "acai", "ui")
    npm = shutil.which("npm")
    if npm is None:
        log("npm not found: the UI is not rebuilt (cd acai/ui && npx vite build)")
        return 0
    log("building the UI (npm ci + vite build)")
    for cmd in ([npm, "ci", "--no-audit", "--no-fund"], ["npx", "vite", "build"]):
        if subprocess.run(cmd, cwd=ui).returncode != 0:
            log(f"`{' '.join(cmd)}` failed in {ui}")
            return 1
    return 0


def run_source_update(check: bool = False, force: bool = False, restart: bool = True,
                      url: str | None = None, drain_timeout: float = 0) -> int:
    url = url or common.server_url()
    root = updater.source_root()
    if root is None or not os.path.isdir(os.path.join(root, ".git")):
        log(f"a source install outside a git checkout ({root}): update it yourself")
        return 2
    try:
        branch = git(root, "rev-parse", "--abbrev-ref", "HEAD")
        if branch == "HEAD":
            log(f"{root} is on no branch: not updating it")
            return 2
        upstream = git(root, "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}", check=False)
        if not upstream:
            log(f"{root}: branch {branch} has no upstream: not updating it")
            return 2
        log(f"source checkout {root} ({branch} -> {upstream})")
        git(root, "fetch", "--quiet")
        ahead, behind = (int(n) for n in git(root, "rev-list", "--left-right", "--count",
                                             f"HEAD...{upstream}").split())
    except (RuntimeError, ValueError) as exc:
        log(str(exc))
        return 1

    dirty = git(root, "status", "--porcelain", "--untracked-files=no")
    if check:
        log(f"{behind} new commit(s) on {upstream}" if behind else "up to date")
        if behind and (dirty or ahead):
            log("but the checkout has local changes or commits: it will not be pulled")
        return 0
    if not behind and not force:
        log("up to date")
        return 0
    if dirty:
        log("the checkout has local changes: not pulling it (commit or stash them)")
        return 2
    if ahead:
        log(f"the checkout has {ahead} commit(s) not on {upstream}: not pulling it")
        return 2

    with common.update_lock() as locked:
        if not locked:
            log(f"another update is running ({common.cache_dir() / 'update.lock'})")
            return 1
        before = git(root, "rev-parse", "HEAD")
        try:
            git(root, "pull", "--ff-only", "--quiet")
        except RuntimeError as exc:
            log(str(exc))
            return 1
        after = git(root, "rev-parse", "HEAD")
        changed = git(root, "diff", "--name-only", before, after).splitlines() if before != after else []
        log(f"pulled {before[:8]} -> {after[:8]} ({len(changed)} file(s))")
        if any(f.startswith("acai/ui/") and not f.startswith("acai/ui/dist/") for f in changed) or force:
            if build_ui(root) != 0:
                return 1
        if "pyproject.toml" in changed:
            uv = shutil.which("uv")
            cmd = ([uv, "pip", "install", "--python", sys.executable, "-e", root] if uv
                   else [sys.executable, "-m", "pip", "install", "-e", root])
            log(f"pyproject.toml changed: {' '.join(cmd)}")
            if subprocess.run(cmd).returncode != 0:
                log("the reinstall failed")
                return 1

    if before == after and not force:
        return 0
    if not restart:
        log("not restarting (--no-restart)")
        return 0
    return restart_server(url, drain_timeout)


@dataclass
class UpdateArguments:
    check: bool = False  # only say whether an update is available
    force: bool = False  # upgrade (and restart) even when up to date
    no_restart: bool = False  # do not restart the server after the upgrade
    url: str = None  # orchestrator API of the server (http://127.0.0.1:$ACAI_PORT/agent)
    drain_timeout: float = 0  # restart anyway after this many seconds of draining (0: wait)


class Update(Command):
    """Upgrade acai (PyPI, or pull a clean source checkout) and restart the server when idle"""

    name: str = "update"

    Arguments = UpdateArguments

    @staticmethod
    def execute(opts) -> int:
        return run_update(check=opts.check, force=opts.force, restart=not opts.no_restart,
                          url=opts.url, drain_timeout=opts.drain_timeout)


COMMANDS = Update
