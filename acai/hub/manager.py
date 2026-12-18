"""Single-GPU service manager: which model servers run, and swapping them.

Every managed server (the worker's chat server, embedding / image / TTS
servers started on demand) is recorded in ``<workspace>/services/<name>.json``
(``pid`` + its start time, ``kind``, ``fraction`` of GPU memory,
``last_used``, ``pinned``).  :meth:`acai.provider.server.LLMServer.start_process`
runs, under a cross-process file lock (``services/.start.lock``):

1. :func:`before_start`: the GPU guard (:func:`acai.catalog.guard.gpu_busy`,
   ignoring our own servers) must say the GPU is free; the server's port must
   be free; the servers' fractions must fit ``hub.gpu_memory_budget`` (0.65 of
   the machine: 0.75 hung the GB10).  Unpinned servers are stopped until the
   new one fits: other kinds before chat, least recently used first.  A server
   bigger than the whole budget runs alone (a provider written before the hub,
   e.g. vLLM's default 0.9): every unpinned server is stopped, and for the chat
   server pinned ones too (chat always wins);
2. the launch, then :func:`record`.

A record whose pid is dead, or alive but started at another time (pid
reused after a reboot), is dropped, never killed.

Idle shutdown (toggleable, ``<workspace>/services/hub.json`` or
``hub.idle_minutes``): :func:`reap_idle` stops unpinned servers unused for
that long (chat only with ``idle_include_chat``).

:class:`Hub` starts non-chat providers on demand (:meth:`Hub.ensure`); chat
providers keep starting the usual way (the worker, on first use).
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import logging
import os
import re
import signal
import socket
import threading
import time
import weakref
from urllib.parse import urlparse

from acai.provider.config import ProviderConfig

log = logging.getLogger(__name__)

DEFAULT_BUDGET = 0.65
VLLM_DEFAULT_FRACTION = 0.9      # vLLM's own default when the flag is absent
OTHER_DEFAULT_FRACTION = 0.4     # llama.cpp etc. without a gpu_memory estimate
CHAT_SERVICE = "chat"            # the worker's server keeps its historical lock file

_lock = threading.RLock()
# in-process LLMServer objects by (workspace, name): evicting one closes its process and log properly
_live: "weakref.WeakValueDictionary[tuple[str, str], object]" = weakref.WeakValueDictionary()


class HubError(RuntimeError):
    pass


def budget() -> float:
    from acai.orchestrator.config import option

    return float(option("hub.gpu_memory_budget", float, DEFAULT_BUDGET) or DEFAULT_BUDGET)


def services_dir(workspace: str) -> str:
    return os.path.join(os.path.abspath(workspace), "services")


def lock_path(workspace: str, name: str) -> str:
    if name == CHAT_SERVICE:
        return os.path.join(os.path.abspath(workspace), "llm_server.lock")
    return os.path.join(services_dir(workspace), f"{_safe(name)}.lock")


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)[:80] or "service"


def _meta_path(workspace: str, name: str) -> str:
    return os.path.join(services_dir(workspace), f"{_safe(name)}.json")


def base_url(endpoint: str) -> str:
    """``http://host:port`` from an endpoint that may end in ``/v1``."""
    e = (endpoint or "").rstrip("/")
    return e[:-3] if e.endswith("/v1") else e


def gpu_fraction(prov: ProviderConfig) -> float:
    """Share of the GPU memory *prov*'s server takes."""
    if prov.gpu_memory:
        return float(prov.gpu_memory)
    cmd = prov.build_command()
    m = re.search(r"--gpu-memory-utilization[ =]([0-9.]+)", cmd)
    if m:
        return float(m.group(1))
    if re.search(r"(^|[/\s])vllm\s+serve\b", cmd):
        return VLLM_DEFAULT_FRACTION
    return OTHER_DEFAULT_FRACTION


# ── process identity ────────────────────────────────────────────────

def proc_start_time(pid) -> int | None:
    """Kernel start time of *pid* (clock ticks since boot), ``None`` if gone."""
    try:
        with open(f"/proc/{int(pid)}/stat", encoding="utf-8", errors="replace") as f:
            return int(f.read().rsplit(")", 1)[1].split()[19])
    except (OSError, ValueError, IndexError, TypeError):
        return None


def _alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except (ProcessLookupError, ValueError, TypeError):
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _same_process(rec: dict) -> bool:
    pid = rec.get("pid")
    if not _alive(pid):
        return False
    want = rec.get("pid_start")
    return want is None or proc_start_time(pid) == want


# ── records ──────────────────────────────────────────────────────────

def _write(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def records(workspace: str) -> list[dict]:
    """Live services (records of dead or reused pids are removed)."""
    d = services_dir(workspace)
    out = []
    with _lock:
        for name in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            if not name.endswith(".json") or name == "hub.json":
                continue
            path = os.path.join(d, name)
            try:
                with open(path, encoding="utf-8") as f:
                    rec = json.load(f)
            except (OSError, ValueError):
                continue
            if _same_process(rec):
                out.append(rec)
            else:
                if rec.get("container"):
                    # its ``podman run`` client is gone, the container (under conmon) may not be:
                    # nothing else knows about it, and it still holds the server's memory
                    from acai.provider.server import stop_container

                    log.warning("hub: %s's process is gone, removing its container %s",
                                rec.get("name"), rec["container"])
                    stop_container(rec["container"], rec.get("container_runtime", "podman"), kill=True)
                _remove_files(workspace, rec.get("name", name[:-5]))
    return out


def get(workspace: str, name: str) -> dict | None:
    return next((r for r in records(workspace) if r.get("name") == name), None)


def own_pids(workspace: str) -> set[int]:
    pids = {int(r["pid"]) for r in records(workspace) if r.get("pid")}
    try:
        with open(lock_path(workspace, CHAT_SERVICE)) as f:
            pid = int(f.read().strip())
        if _alive(pid):
            pids.add(pid)
    except (OSError, ValueError):
        pass
    return pids


def record(workspace: str, name: str, prov: ProviderConfig, pid: int, fraction: float,
           server=None) -> dict:
    now = time.time()
    prev = get(workspace, name) or {}
    rec = {"name": name, "provider": prov.name, "kind": prov.kind, "pid": int(pid),
           "pid_start": proc_start_time(pid), "fraction": round(float(fraction), 3),
           "endpoint": base_url(prov.endpoint), "model": prov.model, "started": now, "last_used": now,
           "pinned": bool(prev.get("pinned", False))}
    if (prov.extra or {}).get("container"):
        rec.update(container=prov.extra["container"], container_runtime=prov.extra.get("container_runtime", "podman"))
    with _lock:
        _write(_meta_path(workspace, name), rec)
        if server is not None:
            _live[(os.path.abspath(workspace), name)] = server
    return rec


def touch(workspace: str, name: str) -> None:
    path = _meta_path(workspace, name)
    with _lock:
        try:
            with open(path, encoding="utf-8") as f:
                rec = json.load(f)
        except (OSError, ValueError):
            return
        rec["last_used"] = time.time()
        _write(path, rec)


def set_pinned(workspace: str, name: str, pinned: bool) -> dict | None:
    with _lock:
        rec = get(workspace, name)
        if rec:
            rec["pinned"] = bool(pinned)
            _write(_meta_path(workspace, name), rec)
        return rec


def _remove_files(workspace: str, name: str) -> None:
    for p in (_meta_path(workspace, name), lock_path(workspace, name)):
        try:
            os.remove(p)
        except OSError:
            pass


def forget(workspace: str, name: str) -> None:
    with _lock:
        _remove_files(workspace, name)


def kill(workspace: str, name: str, timeout: float = 30) -> bool:
    """Stop a recorded service (whichever object or process started it)."""
    from acai.provider.server import _kill_tree, _pid_alive

    rec = get(workspace, name)                       # verified: same pid *and* start time
    if not rec:
        return False
    srv = _live.get((os.path.abspath(workspace), name))
    if srv is not None and getattr(srv, "process", None) is not None and srv.process.pid == rec["pid"]:
        log.info("hub: stopping %s (pid %d)", name, rec["pid"])
        srv.stop(timeout=timeout)                    # closes its log, clears lock + record
        return True
    pid = int(rec["pid"])
    log.info("hub: stopping %s (pid %d)", name, pid)
    _kill_tree(pid, signal.SIGTERM)
    deadline = time.monotonic() + timeout
    while _pid_alive(pid) and time.monotonic() < deadline:
        _reap(pid)
        time.sleep(0.2)
    if _pid_alive(pid):
        _kill_tree(pid, signal.SIGKILL)
        time.sleep(0.5)
        _reap(pid)
    if rec.get("container"):
        from acai.provider.server import stop_container

        stop_container(rec["container"], rec.get("container_runtime", "podman"))
    forget(workspace, name)
    return True


def _reap(pid: int) -> None:
    try:
        os.waitpid(pid, os.WNOHANG)
    except (ChildProcessError, OSError):
        pass


# ── starting ─────────────────────────────────────────────────────────

@contextlib.contextmanager
def start_lock(workspace: str):
    """Serialise check → launch → record across threads *and* processes."""
    d = services_dir(workspace)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, ".start.lock"), "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def port_in_use(endpoint: str) -> bool:
    u = urlparse(base_url(endpoint))
    if not u.port:
        return False
    try:
        with socket.create_connection((u.hostname or "127.0.0.1", u.port), timeout=0.5):
            return True
    except OSError:
        return False


def before_start(workspace: str, name: str, prov: ProviderConfig) -> float:
    """Guard, port, budget (raises :class:`HubError`) → the server's fraction.

    Call under :func:`start_lock`."""
    from acai.catalog.guard import gpu_busy

    need = gpu_fraction(prov)
    guard = gpu_busy(ignore_pids=own_pids(workspace))
    if guard.busy:
        raise HubError("GPU is busy, not starting " + name + ": " + "; ".join(guard.reasons[:3])
                       + " (set ACAI_HUB_GPU_GUARD=off to override)")
    with _lock:
        others = [r for r in records(workspace) if r.get("name") != name]
        clash = next((r for r in others if r.get("endpoint") == base_url(prov.endpoint)), None)
        if clash:
            raise HubError(f"{name}: port of {prov.endpoint} is already used by service {clash['name']}; "
                           "give the provider another server_port")
        limit = budget()
        used = sum(float(r.get("fraction", 0)) for r in others)
        fits = used + need <= limit + 1e-6
        if not fits:
            alone = need > limit + 1e-6
            chat_wins = name == CHAT_SERVICE
            pinned = [r for r in others if r.get("pinned")]
            pinned_used = sum(float(r.get("fraction", 0)) for r in pinned)
            if pinned and not chat_wins and (alone or pinned_used + need > limit + 1e-6):
                raise HubError(
                    f"{name} needs {need:.2f} of the GPU; pinned services use "
                    f"{pinned_used:.2f} of the {limit:.2f} budget "
                    f"({', '.join(r['name'] for r in pinned)}): unpin or stop one first")
            evictable = [r for r in others if chat_wins or not r.get("pinned")]
            # other kinds before the chat server, least recently used first
            order = sorted(evictable, key=lambda r: (r.get("name") == CHAT_SERVICE, r.get("last_used", 0)))
            for r in order:
                if not alone and used + need <= limit + 1e-6:
                    break
                log.info("hub: evicting %s (%.2f) to fit %s (%.2f)", r["name"], r["fraction"], name, need)
                kill(workspace, r["name"])
                used -= float(r.get("fraction", 0))
            if alone:
                log.warning("hub: %s takes %.2f of the GPU, over the %.2f budget: it runs alone",
                            name, need, limit)
    if port_in_use(prov.endpoint):
        raise HubError(f"{name}: something already listens on {base_url(prov.endpoint)}; "
                       "give the provider another server_port")
    return need


# ── idle shutdown ────────────────────────────────────────────────────

def _settings_path(workspace: str) -> str:
    return os.path.join(services_dir(workspace), "hub.json")


def settings(workspace: str) -> dict:
    from acai.orchestrator.config import option

    out = {"idle_minutes": float(option("hub.idle_minutes", float, 0) or 0),
           "idle_include_chat": bool(option("hub.idle_include_chat", bool, False))}
    try:
        with open(_settings_path(workspace), encoding="utf-8") as f:
            saved = json.load(f)
        out.update({k: saved[k] for k in out if k in saved})
    except (OSError, ValueError):
        pass
    out["idle_minutes"] = max(0.0, float(out["idle_minutes"] or 0))
    out["idle_include_chat"] = bool(out["idle_include_chat"])
    return out


def save_settings(workspace: str, **changes) -> dict:
    cur = settings(workspace)
    for k in ("idle_minutes", "idle_include_chat"):
        if k in changes and changes[k] is not None:
            cur[k] = changes[k]
    with _lock:
        _write(_settings_path(workspace), cur)
    return settings(workspace)


def reap_idle(workspace: str, now: float | None = None) -> list[str]:
    """Stop unpinned servers unused for ``idle_minutes`` (0 = off) → names stopped."""
    cfg = settings(workspace)
    if not cfg["idle_minutes"]:
        return []
    now = now or time.time()
    stopped = []
    for r in records(workspace):
        if r.get("pinned") or (r.get("name") == CHAT_SERVICE and not cfg["idle_include_chat"]):
            continue
        if now - float(r.get("last_used", now)) >= cfg["idle_minutes"] * 60:
            log.info("hub: %s idle for %.0f min, stopping", r["name"], (now - r["last_used"]) / 60)
            if kill(workspace, r["name"]):
                stopped.append(r["name"])
    return stopped


def start_reaper(workspace: str, interval: float = 60.0) -> threading.Thread:
    """Daemon thread running :func:`reap_idle` every *interval* seconds."""
    def loop():
        while True:
            time.sleep(interval)
            try:
                reap_idle(workspace)
            except Exception:  # noqa: BLE001 — never let the reaper die
                log.exception("hub: idle reaper failed")

    t = threading.Thread(target=loop, name="hub-idle-reaper", daemon=True)
    t.start()
    return t


# ── on-demand services ──────────────────────────────────────────────

class Hub:
    """Starts non-chat providers on demand, one per name (thread-safe)."""

    _instances: dict[str, "Hub"] = {}

    def __init__(self, workspace: str):
        self.workspace = os.path.abspath(workspace)
        self._servers: dict = {}
        self._name_locks: dict[str, threading.Lock] = {}
        self._failed: dict[str, tuple[float, str]] = {}

    @classmethod
    def for_workspace(cls, workspace: str) -> "Hub":
        key = os.path.abspath(workspace)
        with _lock:
            if key not in cls._instances:
                cls._instances[key] = cls(key)
            return cls._instances[key]

    def _server(self, prov: ProviderConfig):
        from acai.provider.server import LLMServer

        srv = self._servers.get(prov.name)
        if srv is None:
            srv = LLMServer(prov, workspace=self.workspace, service_name=prov.name)
            self._servers[prov.name] = srv
        srv.config = prov
        return srv

    def ensure(self, prov: ProviderConfig, *, wait: bool = True, retry_after: float = 0.0) -> str:
        """Base URL of *prov*'s server, starting it (and evicting others) if needed.

        With *retry_after*, a start refused (GPU busy, budget) less than that
        many seconds ago is refused again at once, without rescanning."""
        if prov.kind == "chat":
            raise HubError(f"{prov.name} is a chat provider: it starts when a conversation uses it")
        if not prov.managed:
            return base_url(prov.endpoint)
        failed = self._failed.get(prov.name)
        if retry_after and failed and time.monotonic() - failed[0] < retry_after:
            raise HubError(failed[1])
        with _lock:
            name_lock = self._name_locks.setdefault(prov.name, threading.Lock())
        with name_lock:
            srv = self._server(prov)
            comfy = prov.backend == "comfyui"
            if comfy:
                from acai.hub import comfy as comfy_mod

                comfy_mod.prepare_dirs(self.workspace, prov)
            try:
                if get(self.workspace, prov.name) and srv.is_running():
                    if wait and not srv.is_healthy():
                        srv.wait_healthy()
                elif wait:
                    srv.start()
                else:
                    srv.start_process()
            except Exception as exc:
                self._failed[prov.name] = (time.monotonic(), str(exc))
                raise
            self._failed.pop(prov.name, None)
            if comfy:
                # after the guard let the server start: downloading what the cache lacks is allowed now
                comfy_mod.link_models(self.workspace, prov, download=True)
            touch(self.workspace, prov.name)
            return base_url(prov.endpoint)

    def stop(self, name: str) -> bool:
        return kill(self.workspace, name)

    def status(self) -> dict:
        recs = records(self.workspace)
        return {"budget": budget(), "used": round(sum(float(r.get("fraction", 0)) for r in recs), 3),
                "services": recs, "settings": settings(self.workspace)}
