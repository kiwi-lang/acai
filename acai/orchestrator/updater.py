"""Self-update of acai: compare with PyPI, upgrade with the tool that installed it, restart.

Used by ``acai service update`` (and its timer, ``acai service auto-update``), by the
``POST /update`` / ``GET /version`` routes and by the optional in-process loop
(``auto_update`` in the workspace settings).

* How acai was installed decides the upgrade command (:func:`install_method`):
  ``uv tool install`` → ``uv tool upgrade acai-swarm``; a virtual environment → pip / uv pip.
  A source checkout (editable install) is never upgraded from PyPI: ``acai service update``
  pulls it instead, and only when it has no local changes.
* A restart drains first: the tracker dispatcher starts no new ticket run and the server
  exits with :data:`RESTART_EXIT_CODE` once the runs in flight are done; systemd starts the new
  version (``Restart=on-failure`` + ``RestartForceExitStatus=42``).
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from typing import AsyncIterator, Callable
from urllib.request import Request, urlopen

log = logging.getLogger("acai.updater")

PACKAGE = "acai-swarm"
PYPI_URL = f"https://pypi.org/pypi/{PACKAGE}/json"
UPGRADE_TIMEOUT = 900

# systemd picks this up via RestartForceExitStatus to restart the service
RESTART_EXIT_CODE = 42

_latest_cache: dict = {"version": None, "ts": 0.0}
_CACHE_TTL = 300  # 5 minutes


def current_version() -> str:
    """The version this process runs (metadata first: ``acai`` can be a namespace package)."""
    try:
        from importlib.metadata import version

        return version(PACKAGE)
    except Exception:
        import acai

        return getattr(acai, "__version__", "0")


# read once: the running code, not what a later upgrade puts on disk
RUNNING_VERSION = current_version()


def installed_version() -> str | None:
    """The version on disk, read by a fresh interpreter (this one keeps the old metadata)."""
    code = f"import importlib.metadata as m; print(m.version({PACKAGE!r}))"
    try:
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             timeout=60, cwd=os.path.expanduser("~"))
    except Exception:
        return None
    return (out.stdout.strip() or None) if out.returncode == 0 else None


def fetch_latest(timeout: float = 10.0) -> str:
    """The latest release on PyPI (PyPI leaves pre-releases out of ``info.version``)."""
    req = Request(PYPI_URL, headers={"User-Agent": PACKAGE, "Accept": "application/json"})
    with urlopen(req, timeout=timeout) as resp:
        return str(json.loads(resp.read())["info"]["version"])


def get_latest_version() -> str | None:
    now = time.monotonic()
    if _latest_cache["version"] and (now - _latest_cache["ts"]) < _CACHE_TTL:
        return _latest_cache["version"]
    try:
        ver = fetch_latest()
    except Exception:
        log.warning("Could not check PyPI for updates")
        return None
    _latest_cache.update(version=ver, ts=now)
    return ver


def _key(version: str):
    try:
        from packaging.version import Version

        return (0, Version(version))
    except Exception:
        return (1, tuple(int(n) for n in re.findall(r"\d+", version)))


def is_newer(latest: str | None, current: str) -> bool:
    if not latest:
        return False
    try:
        return _key(latest) > _key(current)
    except TypeError:
        return False


def needs_update(latest: str) -> bool:
    return is_newer(latest, RUNNING_VERSION)


# -- How acai was installed --------------------------------------------------

def _direct_url() -> dict:
    try:
        from importlib.metadata import distribution

        text = distribution(PACKAGE).read_text("direct_url.json")
        return json.loads(text) if text else {}
    except Exception:
        return {}


def source_root() -> str | None:
    """The checkout of an editable install (its pyproject.toml folder)."""
    url = _direct_url().get("url", "")
    if url.startswith("file://"):
        path = url[len("file://"):]
        if os.path.isfile(os.path.join(path, "pyproject.toml")):
            return path
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return here if os.path.isfile(os.path.join(here, "pyproject.toml")) else None


def install_method() -> dict:
    """``{kind, command, hint}``: the command that upgrades this installation (None: none).

    kinds: ``editable`` (a source checkout), ``uv-tool``, ``pip``, ``uv-pip``, ``unknown``.
    """
    direct = _direct_url()
    package_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    in_site = any(p in ("site-packages", "dist-packages") for p in package_dir.split(os.sep))
    if direct.get("dir_info", {}).get("editable") or not in_site:
        return {"kind": "editable", "command": None,
                "hint": "a source checkout: `acai service update` pulls it (when it has no local changes)"}

    uv = shutil.which("uv") or (os.path.expanduser("~/.local/bin/uv")
                                if os.access(os.path.expanduser("~/.local/bin/uv"), os.X_OK) else None)
    if os.path.exists(os.path.join(sys.prefix, "uv-receipt.toml")) and uv:
        return {"kind": "uv-tool", "command": [uv, "tool", "upgrade", PACKAGE], "hint": None}
    try:
        import pip  # noqa: F401
        has_pip = True
    except ImportError:
        has_pip = False
    if uv and sys.prefix != sys.base_prefix:
        return {"kind": "uv-pip", "hint": None,
                "command": [uv, "pip", "install", "--python", sys.executable, "--upgrade", PACKAGE]}
    if has_pip:
        return {"kind": "pip", "hint": None,
                "command": [sys.executable, "-m", "pip", "install", "--upgrade", PACKAGE]}
    return {"kind": "unknown", "command": None, "hint": f"upgrade the {PACKAGE} package with your installer"}


# -- Restart -------------------------------------------------------------------

def restart_service():
    """Exit with RESTART_EXIT_CODE so systemd restarts us with the new code."""
    log.info("Exiting with code %d for systemd restart", RESTART_EXIT_CODE)
    os._exit(RESTART_EXIT_CODE)


# set by the server: drain the ticket runs, then restart_service (see server.py)
_restart_hook: Callable[[], None] | None = None


def set_restart_hook(fn: Callable[[], None] | None) -> None:
    global _restart_hook
    _restart_hook = fn


def request_restart() -> None:
    """Restart once the work in flight is done (at once when the server set no hook)."""
    (_restart_hook or restart_service)()


# -- SSE streaming upgrade (POST /update) --------------------------------------

def _sse(event: str, data: str) -> str:
    return f"event: {event}\ndata: {data}\n\n"


async def stream_upgrade() -> AsyncIterator[str]:
    """Run the upgrade, yielding SSE events with live output."""
    current = RUNNING_VERSION
    method = install_method()
    yield _sse("log", f"Current version: {current} ({method['kind']})")
    if method["command"] is None:
        yield _sse("log", f"Cannot update from here: {method['hint']}")
        yield _sse("done", json.dumps({"status": "error", "message": method["hint"]}))
        return

    cmd = method["command"]
    yield _sse("log", f"$ {' '.join(cmd)}")
    lines: list[str] = []
    ok = False
    async for event in _stream_subprocess(cmd, timeout=UPGRADE_TIMEOUT):
        if isinstance(event, str):
            lines.append(event)
            yield _sse("log", event)
        else:
            ok = event
    if not ok:
        yield _sse("log", "ERROR: Upgrade failed")
        yield _sse("done", json.dumps({"status": "error", "message": "Upgrade failed",
                                        "output": "\n".join(lines)}))
        return

    installed = installed_version()
    if not installed or installed == current:
        yield _sse("log", f"Still {installed or current}: nothing to restart")
        yield _sse("done", json.dumps({"status": "up-to-date", "current": current}))
        return
    yield _sse("log", f"Updated {current} -> {installed}. Restarting once the ticket runs are done...")
    yield _sse("done", json.dumps({"status": "updated", "from": current, "to": installed,
                                    "restarted": True}))
    await asyncio.sleep(1)
    request_restart()


async def _stream_subprocess(cmd: list[str], timeout: int = 120) -> AsyncIterator[str | bool]:
    """Run a subprocess, yielding each output line, then a final bool (success)."""
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
        )
        assert proc.stdout is not None
        while True:
            try:
                raw = await asyncio.wait_for(proc.stdout.readline(), timeout=timeout)
            except asyncio.TimeoutError:
                proc.kill()
                yield f"Command timed out after {timeout}s"
                yield False
                return
            if not raw:
                break
            yield raw.decode("utf-8", errors="replace").rstrip()
        await proc.wait()
        yield proc.returncode == 0
    except FileNotFoundError:
        yield f"Command not found: {cmd[0]}"
        yield False
    except Exception as exc:
        yield f"{type(exc).__name__}: {exc}"
        yield False


# -- In-process auto-update loop (prefer the `acai service auto-update` timer) --

def _run(cmd: list[str], timeout: int = UPGRADE_TIMEOUT) -> tuple[bool, str]:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.returncode == 0, (r.stdout + r.stderr).strip()
    except subprocess.TimeoutExpired:
        return False, f"Command timed out after {timeout}s: {' '.join(cmd)}"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


async def check_and_update() -> dict:
    """One-shot check + update + (drained) restart. Returns a status dict."""
    loop = asyncio.get_running_loop()
    method = install_method()
    if method["command"] is None:
        return {"status": "error", "message": method["hint"]}
    latest = await loop.run_in_executor(None, get_latest_version)
    if latest is None:
        return {"status": "error", "message": "Could not reach PyPI"}
    if not needs_update(latest):
        return {"status": "up-to-date", "current": RUNNING_VERSION, "latest": latest}

    log.info("Upgrading %s -> %s", RUNNING_VERSION, latest)
    ok, out = await loop.run_in_executor(None, _run, method["command"])
    if not ok:
        return {"status": "error", "message": "Upgrade failed", "output": out}
    installed = await loop.run_in_executor(None, installed_version)
    if not installed or installed == RUNNING_VERSION:
        return {"status": "up-to-date", "current": RUNNING_VERSION, "latest": latest}
    request_restart()
    return {"status": "updated", "from": RUNNING_VERSION, "to": installed, "restarted": True}


async def _update_loop(interval_hours: float):
    while True:
        await asyncio.sleep(interval_hours * 3600)
        try:
            result = await check_and_update()
            if result["status"] == "updated":
                log.info("Updated to %s, restarting when idle", result["to"])
            elif result["status"] == "error":
                log.warning("Update check: %s", result.get("message"))
        except Exception:
            log.exception("Update loop error")


_update_task: asyncio.Task | None = None


def start_update_loop(interval_hours: float = 24.0):
    global _update_task
    _update_task = asyncio.create_task(_update_loop(interval_hours))
    log.info("Auto-update loop started (check every %sh)", interval_hours)
