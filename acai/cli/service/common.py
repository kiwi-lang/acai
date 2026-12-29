"""What the `acai service` commands share: systemd user units, the server URL, a lock."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

SERVE_UNIT = "acai"
UPDATE_UNIT = "acai-update"
SYSTEM_UNIT_FILE = Path("/etc/systemd/system/acai.service")
DEFAULT_PORT = 5050
# the ACAI_* variables not copied into the unit file, which other users may read
SECRET_HINTS = ("SECRET", "TOKEN", "PASSWORD", "SESSION", "KEY")


def log(message: str) -> None:
    print(f"[service] {message}", file=sys.stderr, flush=True)


def units_folder() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config")
    return Path(base) / "systemd" / "user"


def default_workspace() -> str:
    return os.path.abspath(os.path.expanduser(
        os.environ.get("ACAI_WORKSPACE") or os.path.join("~", "acai", "workspace")))


def acai_command() -> list[str]:
    """The `acai` of this environment, as an absolute command line"""
    script = Path(sys.executable).parent / "acai"
    if script.is_file() and os.access(script, os.X_OK):
        return [str(script)]
    found = shutil.which("acai")
    if found:
        return [os.path.abspath(found)]
    return [sys.executable, "-c", "import sys; from acai.cli import main; sys.exit(main())"]


def quote(value: str) -> str:
    """A word of a systemd ExecStart= / Environment= line"""
    value = value.replace("%", "%%")
    if value and not any(c in value for c in " \t\"'\\;$"):
        return value
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def service_path() -> str:
    """PATH of this shell for a unit: this environment's bin first, no duplicates, none of the
    folders an editor or agent session puts there for itself"""
    session = (os.path.join(os.path.expanduser("~"), ".vscode-server"),
               os.path.join(os.path.expanduser("~"), ".claude"))
    words = [os.path.dirname(sys.executable), *os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin").split(os.pathsep)]
    out: list[str] = []
    for word in words:
        if word and word not in out and not word.startswith(session):
            out.append(word)
    return os.pathsep.join(out)


def captured_env(extra: list[str], **fixed: str) -> dict[str, str]:
    """PATH and the ACAI_* variables of this shell, then `fixed`, then the --env KEY=VALUE"""
    env = {"PATH": service_path()}
    for key, value in sorted(os.environ.items()):
        if key.startswith("ACAI_") and not key.startswith("_") and not any(h in key for h in SECRET_HINTS):
            env[key] = value
    env.update({k: v for k, v in fixed.items() if v is not None})
    # argklass gives `--env A=1 --env B=2` as [["A=1"], ["B=2"]]
    flat = [w for item in extra or [] for w in ([item] if isinstance(item, str) else item)]
    for item in flat:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise SystemExit(f"acai service: --env {item!r}: expected KEY=VALUE")
        env[key] = value
    return env


def env_lines(env: dict[str, str]) -> list[str]:
    return [f"Environment={quote(f'{key}={value}')}" for key, value in env.items()]


def exec_line(command: list[str]) -> str:
    return f"ExecStart={' '.join(quote(word) for word in command)}"


def systemctl(*args: str, check: bool = True) -> int:
    command = ["systemctl", "--user", *args]
    log(" ".join(command))
    returncode = subprocess.run(command).returncode
    if check and returncode != 0:
        raise SystemExit(f"acai service: `{' '.join(command)}` failed ({returncode})")
    return returncode


def can_manage() -> bool:
    return shutil.which("systemctl") is not None


def is_active(name: str, user: bool = True) -> bool:
    if not can_manage():
        return False
    scope = ["--user"] if user else []
    return subprocess.run(["systemctl", *scope, "is-active", "--quiet", f"{name}.service"]).returncode == 0


def system_unit_active() -> bool:
    """The system-wide acai.service of the former sudo installer is running"""
    return SYSTEM_UNIT_FILE.exists() and is_active(SERVE_UNIT, user=False)


def server_url(port: int | None = None) -> str:
    """The orchestrator API of the local server (ACAI_URL overrides)"""
    if os.environ.get("ACAI_URL"):
        return os.environ["ACAI_URL"].rstrip("/")
    port = port or int(os.environ.get("ACAI_PORT") or DEFAULT_PORT)
    return f"http://127.0.0.1:{port}/agent"


def http_json(method: str, url: str, timeout: float = 20.0) -> dict:
    req = urllib.request.Request(url, method=method, headers={"Accept": "application/json"},
                                 data=b"" if method == "POST" else None)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read() or b"{}")


def cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return Path(base) / "acai"


@contextlib.contextmanager
def update_lock():
    """An exclusive, non-blocking lock: yields False when another update holds it"""
    import fcntl

    path = cache_dir() / "update.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)
