"""Single-GPU service manager: which model servers run, and swapping them.

Every managed server (the worker's chat server, embedding / image / TTS
servers started on demand) is recorded in ``<workspace>/services/<name>.json``
(``pid``, ``kind``, ``fraction`` of GPU memory, ``last_used``, ``pinned``).
:meth:`acai.provider.server.LLMServer.start_process` calls :func:`before_start`
and :func:`record`, so no start path bypasses the rules:

1. the GPU guard (:func:`acai.catalog.guard.gpu_busy`, ignoring our own
   servers) must say the GPU is free;
2. the servers' fractions must fit ``hub.gpu_memory_budget`` (0.65 of the
   machine by default: 0.75 hung the GB10).  Unpinned servers are stopped,
   least recently used first, until the new one fits.  A server bigger than
   the whole budget runs alone (every unpinned server is stopped) rather than
   being refused, so a provider written before the hub keeps working.

:class:`Hub` starts non-chat providers on demand (:meth:`Hub.ensure`); chat
providers keep starting the usual way (the worker, on first use).
"""

from __future__ import annotations

import json
import logging
import os
import re
import signal
import threading
import time

from acai.provider.config import ProviderConfig

log = logging.getLogger(__name__)

DEFAULT_BUDGET = 0.65
VLLM_DEFAULT_FRACTION = 0.9      # vLLM's own default when the flag is absent
OTHER_DEFAULT_FRACTION = 0.4     # llama.cpp etc. without a gpu_memory estimate
CHAT_SERVICE = "chat"            # the worker's server keeps its historical lock file

_lock = threading.RLock()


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


def _write(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def records(workspace: str) -> list[dict]:
    """Live services (records of dead processes are removed)."""
    d = services_dir(workspace)
    out = []
    with _lock:
        for name in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            if not name.endswith(".json"):
                continue
            path = os.path.join(d, name)
            try:
                with open(path, encoding="utf-8") as f:
                    rec = json.load(f)
            except (OSError, ValueError):
                continue
            if _alive(rec.get("pid")):
                out.append(rec)
            else:
                _remove_files(workspace, rec.get("name", name[:-5]))
    return out


def get(workspace: str, name: str) -> dict | None:
    return next((r for r in records(workspace) if r.get("name") == name), None)


def own_pids(workspace: str) -> set[int]:
    pids = {int(r["pid"]) for r in records(workspace) if r.get("pid")}
    try:
        with open(lock_path(workspace, CHAT_SERVICE)) as f:
            pids.add(int(f.read().strip()))
    except (OSError, ValueError):
        pass
    return pids


def record(workspace: str, name: str, prov: ProviderConfig, pid: int, fraction: float) -> dict:
    now = time.time()
    prev = get(workspace, name) or {}
    rec = {"name": name, "provider": prov.name, "kind": prov.kind, "pid": int(pid),
           "fraction": round(float(fraction), 3), "endpoint": prov.endpoint,
           "model": prov.model, "started": now, "last_used": now,
           "pinned": bool(prev.get("pinned", False))}
    with _lock:
        _write(_meta_path(workspace, name), rec)
    return rec


def touch(workspace: str, name: str) -> None:
    with _lock:
        rec = get(workspace, name)
        if rec:
            rec["last_used"] = time.time()
            _write(_meta_path(workspace, name), rec)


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
    """Stop a recorded service by pid (whichever object or process started it)."""
    from acai.provider.server import _kill_tree, _pid_alive

    rec = get(workspace, name)
    if not rec:
        return False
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
    forget(workspace, name)
    return True


def _reap(pid: int) -> None:
    try:
        os.waitpid(pid, os.WNOHANG)
    except (ChildProcessError, OSError):
        pass


def before_start(workspace: str, name: str, prov: ProviderConfig) -> float:
    """Guard + make room for *prov* (raises :class:`HubError`) → its fraction."""
    from acai.catalog.guard import gpu_busy

    need = gpu_fraction(prov)
    guard = gpu_busy(ignore_pids=own_pids(workspace))
    if guard.busy:
        raise HubError("GPU is busy, not starting " + name + ": " + "; ".join(guard.reasons[:3])
                       + " (set ACAI_HUB_GPU_GUARD=off to override)")
    with _lock:
        others = [r for r in records(workspace) if r.get("name") != name]
        limit = budget()
        used = sum(float(r.get("fraction", 0)) for r in others)
        if used + need <= limit + 1e-6:
            return need
        alone = need > limit + 1e-6
        pinned = [r for r in others if r.get("pinned")]
        pinned_used = sum(float(r.get("fraction", 0)) for r in pinned)
        if pinned and (alone or pinned_used + need > limit + 1e-6):
            raise HubError(
                f"{name} needs {need:.2f} of the GPU; pinned services use "
                f"{pinned_used:.2f} of the {limit:.2f} budget "
                f"({', '.join(r['name'] for r in pinned)}): unpin or stop one first")
        for r in sorted((r for r in others if not r.get("pinned")), key=lambda r: r.get("last_used", 0)):
            if not alone and used + need <= limit + 1e-6:
                break
            log.info("hub: evicting %s (%.2f) to fit %s (%.2f)", r["name"], r["fraction"], name, need)
            kill(workspace, r["name"])
            used -= float(r.get("fraction", 0))
        if alone:
            log.warning("hub: %s takes %.2f of the GPU, over the %.2f budget: it runs alone", name, need, limit)
    return need


# ── on-demand services ──────────────────────────────────────────────

class Hub:
    """Starts non-chat providers on demand, one per name (thread-safe)."""

    _instances: dict[str, "Hub"] = {}

    def __init__(self, workspace: str):
        self.workspace = os.path.abspath(workspace)
        self._servers: dict = {}
        self._name_locks: dict[str, threading.Lock] = {}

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

    def ensure(self, prov: ProviderConfig, *, wait: bool = True) -> str:
        """Endpoint of *prov*'s server, starting it (and evicting others) if needed."""
        if prov.kind == "chat":
            raise HubError(f"{prov.name} is a chat provider: it starts when a conversation uses it")
        if not prov.managed:
            return prov.endpoint
        with _lock:
            name_lock = self._name_locks.setdefault(prov.name, threading.Lock())
        with name_lock:
            srv = self._server(prov)
            if srv.is_running():
                if wait and not srv.is_healthy():
                    srv.wait_healthy()
            elif wait:
                srv.start()
            else:
                srv.start_process()
            touch(self.workspace, prov.name)
            return prov.endpoint

    def stop(self, name: str) -> bool:
        srv = self._servers.get(name)
        if srv is not None and srv.process is not None:
            srv.stop()
            return True
        return kill(self.workspace, name)

    def status(self) -> dict:
        recs = records(self.workspace)
        return {"budget": budget(), "used": round(sum(float(r.get("fraction", 0)) for r in recs), 3),
                "services": recs}
