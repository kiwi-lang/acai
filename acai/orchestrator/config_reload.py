"""Apply ``acai.yaml`` changes without restarting the server.

A thread (:func:`start_watcher`) looks at the file every few seconds; when it changed (or on
``POST /agent/config/reload``) :func:`reload`:

1. reads it (a file that does not parse is refused: the running config stays),
2. merges the machine profile under it, like :func:`acai.orchestrator.config.load_config`,
3. replaces the content of the global config dict *in place*, so every
   :func:`~acai.orchestrator.config.option` reader (env still wins) sees the new values,
4. copies the rebuilt sections (:data:`LIVE_SECTIONS`) onto the server's shared
   :class:`~acai.orchestrator.config.AcaiConfig`, field by field, so objects holding a
   section (the sandbox proxy holds ``config.sandbox``) see them too,
5. calls the hooks registered with :func:`on_reload` for values a component copied at start:
   the tracker dispatcher (``tracker.max_runs``, ``tracker.per_role``), the sandbox proxy
   (``worker.max_sandboxes``), the worker concurrency, all capped by ``limits.agents``.

What changes where: sandbox settings (``sandbox.*``: image, memory, env...) apply to the
sandboxes started after the reload; limits apply to the next run / sandbox started (a lowered
limit lets the runs in flight finish). Keys under :data:`RESTART_KEYS` (ports, workspace,
queue, providers...) are only read at start: the reload reports them as needing a restart.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import fields
from typing import Any, Callable

log = logging.getLogger(__name__)

#: sections of AcaiConfig rebuilt and copied onto the live object on a reload
LIVE_SECTIONS = ("sandbox", "worker", "git", "audit", "ci", "tts", "scribe", "curator", "dev")
#: keys (dotted prefixes) read only when the server starts
RESTART_KEYS = ("workspace", "queue", "providers", "model_sets", "machine", "embedding",
                "worker.host", "worker.port", "worker.tasks_dir", "audit.dir",
                "git.worktree_dir", "memory", "mcp")
POLL_SECONDS = 3.0

_listeners: list[Callable[[set[str]], None]] = []
_lock = threading.Lock()
_state: dict[str, Any] = {"live": None, "config": None, "path": "", "stamp": None,
                          "last": None}


def on_reload(fn: Callable[[set[str]], None]) -> Callable[[set[str]], None]:
    """Call ``fn(changed_keys)`` after each reload that changed something."""
    _listeners.append(fn)
    return fn


def _flatten(d: Any, prefix: str = "") -> dict[str, Any]:
    if not isinstance(d, dict):
        return {prefix: d}
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict) and v:
            out.update(_flatten(v, key))
        else:
            out[key] = v
    return out


def changed_keys(old: dict, new: dict) -> set[str]:
    a, b = _flatten(old or {}), _flatten(new or {})
    return {k for k in a.keys() | b.keys() if a.get(k, _MISSING) != b.get(k, _MISSING)}


_MISSING = object()


def needs_restart(keys: set[str]) -> list[str]:
    return sorted(k for k in keys
                  if any(k == p or k.startswith(p + ".") for p in RESTART_KEYS))


def _stamp(path: str) -> tuple[float, int] | None:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_mtime, st.st_size)


def attach(config: Any, path: str) -> None:
    """Remember the server's config object, the global config dict and the file."""
    from acai.orchestrator.config import config_global

    live = config_global.get()
    if live is None:
        live = {}
        config_global.set(live)
    _state.update(live=live, config=config, path=path, stamp=_stamp(path))


def reload(force: bool = False) -> dict:
    """Reload the file now; a summary (``changed``, ``restart_needed``, ``error``)."""
    import yaml

    from acai.orchestrator.config import AcaiConfig, config_global, with_machine_profile

    with _lock:
        path, live, config = _state["path"], _state["live"], _state["config"]
        if not path or live is None:
            return {"error": "no config file attached"}
        stamp = _stamp(path)
        if not force and stamp == _state["stamp"]:
            return {"changed": []}
        _state["stamp"] = stamp
        result: dict[str, Any] = {"at": time.time(), "path": path}
        try:
            with open(path, encoding="utf-8") as f:
                new = yaml.safe_load(f) or {}
            if not isinstance(new, dict):
                raise ValueError("the file does not hold a mapping")
            new = with_machine_profile(new)
        except Exception as exc:  # noqa: BLE001 - a half-written or broken file: keep the old
            result["error"] = f"{type(exc).__name__}: {exc}"
            log.warning("config reload: %s not applied: %s", path, result["error"])
            _state["last"] = result
            return result
        keys = changed_keys(live, new)
        result["changed"] = sorted(keys)
        result["restart_needed"] = needs_restart(keys)
        if not keys:
            _state["last"] = result
            return result
        live.clear()
        live.update(new)
        token = config_global.set(live)   # this thread's context (a watcher thread has none)
        try:
            if config is not None:
                fresh = AcaiConfig(workspace=config.workspace)
                for name in LIVE_SECTIONS:
                    cur, upd = getattr(config, name, None), getattr(fresh, name, None)
                    if cur is None or upd is None:
                        continue
                    for f in fields(cur):
                        setattr(cur, f.name, getattr(upd, f.name))
            hook_errors = []
            for fn in list(_listeners):
                try:
                    fn(keys)
                except Exception as exc:  # noqa: BLE001 - one bad hook must not stop the others
                    log.exception("config reload hook %r failed", fn)
                    hook_errors.append(f"{getattr(fn, '__qualname__', fn)}: {exc}")
            if hook_errors:
                result["hook_errors"] = hook_errors
        finally:
            config_global.reset(token)
        log.info("config reload: %s changed %s%s", path, ", ".join(result["changed"][:20]),
                 f" (restart needed for {', '.join(result['restart_needed'])})"
                 if result["restart_needed"] else "")
        _state["last"] = result
        return result


def last() -> dict | None:
    return _state["last"]


_watcher: threading.Thread | None = None


def start_watcher(config: Any, path: str, poll: float = POLL_SECONDS) -> None:
    """Attach and look at *path* every *poll* seconds (once per process)."""
    global _watcher
    attach(config, path)
    if (_watcher is not None and _watcher.is_alive()) or not path:
        return

    def loop() -> None:
        while _state["path"] == path:  # attached to another file (tests): stop
            time.sleep(poll)
            try:
                if _stamp(path) != _state["stamp"]:
                    time.sleep(0.5)  # let an editor finish writing
                    reload()
            except Exception:  # noqa: BLE001 - keep watching
                log.exception("config reload failed")

    _watcher = threading.Thread(target=loop, daemon=True, name="acai-config-watch")
    _watcher.start()
    log.info("watching %s for config changes", path)
