"""Worker-side sandbox proxy.

The :class:`SandboxProxy` owns the sandbox lifecycle and transparently
proxies tool calls marked with ``sandbox=True`` to the sandbox's
``acai mcp`` endpoint.

The sandbox is started **lazily** — the first qualifying tool call
(where both the tool requires sandboxing *and* the agent has
``uses_sandbox=True``) triggers sandbox startup.  The orchestrator
only passes ``context["uses_sandbox"] = True``; the actual
:class:`SandboxConfig` is a system-wide setting held by the worker.

Project isolation
~~~~~~~~~~~~~~~~~

Sandboxes are scoped to a **project**.  The project path is carried
in ``context["project_path"]`` (resolved by the orchestrator from
``Project.path``).  The proxy keeps up to ``max_sandboxes`` of them
(``worker.max_sandboxes``, default 1), one per project path: a tool call
for another project starts a sandbox with that project's worktree mounted,
and stops the least recently used one when the limit is reached (with 1,
the running one: concurrent tracker runs then restart each other's
sandbox, so ``tracker.max_runs`` > 1 needs as many sandboxes).
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from typing import TYPE_CHECKING, Callable

import aiohttp
from starlette.responses import StreamingResponse

if TYPE_CHECKING:
    from acai.orchestrator.config import SandboxConfig
    from acai.worker.sandbox.base import Sandbox

log = logging.getLogger(__name__)


def _dir_identity(path: str) -> tuple[int, int] | None:
    """(device, inode) of *path*: tells a recreated directory from the one
    a sandbox mounted, at the same path."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_dev, st.st_ino)



def effective_config(default: SandboxConfig, overrides: dict | None, project_path: str = "") -> SandboxConfig:
    """*default* with a project's sandbox overrides (``Project.sandbox``) applied.

    ``env`` is merged over the system env, the mount lists are added to the
    system ones, the other keys replace. A ``containerfile`` without an
    ``image`` gets the tag ``acai-sandbox-<project dir>:<file hash>``, so
    editing the file builds a new image (and recycles the sandbox).
    """
    if not overrides:
        return default
    import dataclasses
    import hashlib
    import re

    from acai.orchestrator.projects import clean_sandbox_overrides

    try:
        o = clean_sandbox_overrides(overrides)
    except ValueError:
        log.warning("ignoring invalid sandbox overrides of %s: %r", project_path, overrides)
        return default
    kw: dict = {k: o[k] for k in ("image", "containerfile", "memory_limit", "network", "gpu") if k in o}
    if "env" in o:
        kw["env"] = {**(default.env or {}), **o["env"]}
    for k in ("readonly_paths", "writable_paths"):
        if k in o:
            kw[k] = list(dict.fromkeys([*(getattr(default, k) or []), *o[k]]))
    cf = o.get("containerfile")
    if cf and "image" not in o:
        try:
            with open(cf, "rb") as fh:
                digest = hashlib.sha256(fh.read()).hexdigest()[:10]
        except OSError:
            digest = "missing"
        slug = re.sub(r"[^a-z0-9_.-]+", "-", os.path.basename(project_path.rstrip("/")).lower()) or "project"
        kw["image"] = f"acai-sandbox-{slug}:{digest}"
    return dataclasses.replace(default, **kw)


def _key_of(sb: object, default: str) -> str:
    """The config key a sandbox was started with (*default* when unknown)."""
    val = getattr(sb, "__dict__", {}).get("_acai_cfg_key")
    return val if isinstance(val, str) else default


def config_key(cfg: SandboxConfig) -> str:
    """What a running sandbox depends on: a change means a new container."""
    import dataclasses
    import json

    return json.dumps(dataclasses.asdict(cfg), sort_keys=True, default=str)

class SandboxProxy:
    """Manages a sandbox and proxies qualifying tool calls to it.

    Each sandbox is scoped to a single project.  ``_sandbox`` /
    ``_active_project`` are the one used last; the others wait in
    ``_parked`` (project path -> (sandbox, dir identity, last use)).

    Parameters
    ----------
    default_config:
        System-wide :class:`SandboxConfig` (from ``AcaiConfig.sandbox``).
    sandbox_predicate:
        Callable that returns ``True`` when a tool name requires
        sandbox execution.  Typically ``ToolRegistry.is_sandboxed``.
    """

    def __init__(
        self,
        default_config: SandboxConfig,
        sandbox_predicate: Callable[[str], bool] | None = None,
        max_sandboxes: int | None = None,
    ):
        given_max = max_sandboxes
        if max_sandboxes is None:
            from acai.orchestrator.config import option
            max_sandboxes = option("worker.max_sandboxes", int, 1) or 1
        self._default_config = default_config
        self._sandbox_predicate = sandbox_predicate
        from acai.orchestrator.config import capped_by_agent_limit
        self._fixed_max = given_max
        self.max_sandboxes = max(1, capped_by_agent_limit(int(max_sandboxes)))
        self._parked: dict[str, tuple] = {}
        self._lock = threading.Lock()
        self._sandbox: Sandbox | None = None
        self._effective_config: SandboxConfig | None = None
        self._active_project: str | None = None
        self._active_ident: tuple[int, int] | None = None

    def apply_limits(self, changed: set[str] | None = None) -> None:
        """Take ``worker.max_sandboxes`` / ``limits.agents`` from the config again (a reload
        of acai.yaml). A lower limit stops sandboxes as new ones start, like at the limit."""
        from acai.orchestrator.config import capped_by_agent_limit, option
        n = self._fixed_max if self._fixed_max is not None else (
            option("worker.max_sandboxes", int, 1) or 1)
        with self._lock:
            self.max_sandboxes = max(1, capped_by_agent_limit(int(n)))

    @property
    def running(self) -> bool:
        return self._sandbox is not None and self._sandbox.running

    @property
    def endpoint(self) -> str | None:
        if self._sandbox is not None and self._sandbox.running:
            return self._sandbox.endpoint
        return None

    @property
    def active_project(self) -> str | None:
        """The project path the current sandbox is bound to, or ``None``."""
        return self._active_project

    def _resolve_project_path(self, ctx: dict) -> str:
        """Extract the project workspace path from context."""
        path = ctx.get("project_path", "")
        if path:
            return os.path.abspath(path)
        return os.path.abspath(os.environ.get("ACAI_WORKSPACE", os.getcwd()))

    def _ensure_started(self, ctx: dict) -> str | None:
        """Make the sandbox of the call's project the current one, starting it
        if needed; returns its endpoint.

        A sandbox never serves another project: with ``max_sandboxes`` 1 the
        running one is stopped first, else it is parked for its next call.
        """
        with self._lock:
            self._select(ctx)
            return self.endpoint

    def _select(self, ctx: dict) -> None:
        from acai.worker.sandbox import create_sandbox

        if self._default_config.type == "none":
            return

        project_path = self._resolve_project_path(ctx)
        ident = _dir_identity(project_path)

        cfg = effective_config(self._default_config, ctx.get("sandbox"), project_path)
        key = config_key(cfg)

        if self._active_project != project_path and project_path in self._parked:
            sb, sb_ident, _ = self._parked.pop(project_path)
            if sb.running and _key_of(sb, key) != key:
                log.info("sandbox settings of %s changed, recycling its parked sandbox", project_path)
                sb.stop()
            elif sb.running:
                self._park_current()
                self._sandbox, self._active_project, self._active_ident = sb, project_path, sb_ident
            else:
                sb.stop()

        if (self.running and self._active_project == project_path
                and _key_of(self._sandbox, key) != key):
            log.info("sandbox settings of %s changed, recycling sandbox", project_path)
            self._stop_current()

        if self.running and self._active_project == project_path:
            if self._active_ident is None or ident is None or ident == self._active_ident:
                return
            # same path, new directory (a task clone deleted and cloned
            # again): the container's bind mount still shows the old,
            # deleted one, so every write would fail
            log.info("project dir %s was recreated, recycling sandbox", project_path)
            self._stop_current()

        if self.running and self._active_project != project_path:
            if self.max_sandboxes > 1:
                self._park_current()
            else:
                log.info(
                    "project changed (%s → %s), recycling sandbox",
                    self._active_project, project_path,
                )
                self._stop_current()

        self._effective_config = cfg
        self._sandbox = create_sandbox(cfg)
        self._sandbox._acai_cfg_key = key

        session_id = ctx.get("conversation", "default")
        agent_name = ctx.get("agent_name", "")

        log.info(
            "lazy-starting sandbox  backend=%s  image=%s  project=%s  agent=%s  session=%s",
            cfg.type, cfg.image, project_path, agent_name, session_id,
        )
        self._sandbox.start(
            project_path,
            sandbox_config=cfg,
            session_id=session_id,
            agent_name=agent_name,
        )
        self._active_project = project_path
        self._active_ident = ident

    def _park_current(self) -> None:
        """Keep the current sandbox for later, stopping the ones beyond
        ``max_sandboxes`` (the new one counts): those whose project directory
        is gone first, then the least recently used."""
        if self._sandbox is not None and self._active_project is not None:
            self._parked[self._active_project] = (self._sandbox, self._active_ident, time.time())
            self._sandbox = None
            self._effective_config = None
            self._active_project = None
            self._active_ident = None
        while len(self._parked) >= self.max_sandboxes:
            # finished runs first (their task clone is deleted), then the least
            # recently used: a run thinking for long must keep its sandbox
            oldest = min(self._parked,
                         key=lambda k: (os.path.isdir(k), self._parked[k][2]))
            sb, _, _ = self._parked.pop(oldest)
            log.info("sandbox limit %d reached, stopping the one of %s",
                     self.max_sandboxes, oldest)
            if os.path.isdir(oldest):
                # a run still working there loses its sandbox (restarted on its next call)
                import re as _re
                from acai.utils import run_health
                m = _re.search(r"task-([0-9a-f]{8})", oldest)
                run_health.record("sandbox_evict", task_id=m.group(1) if m else "",
                                  detail=f"limit {self.max_sandboxes}: stopped the sandbox of "
                                         f"{oldest} while its run was still going")
            try:
                sb.stop()
            except Exception:
                log.exception("stopping the sandbox of %s failed", oldest)

    def stop(self) -> None:
        """Stop every sandbox."""
        for path, (sb, _, _) in list(self._parked.items()):
            try:
                sb.stop()
            except Exception:
                log.exception("stopping the sandbox of %s failed", path)
        self._parked.clear()
        self._stop_current()

    def _stop_current(self) -> None:
        if self._sandbox is not None:
            self._sandbox.stop()
            self._sandbox = None
            self._effective_config = None
            self._active_project = None
            self._active_ident = None

    def should_proxy(self, tool_name: str, ctx: dict | None = None) -> bool:
        """True when the tool should be forwarded to a sandbox.

        A tool is proxied when **all** of:
        1. A sandbox backend is configured (type != "none").
        2. The tool is annotated ``sandbox=True`` (checked via the predicate).
        3. The agent has ``uses_sandbox=True`` (signalled in ctx), **or**
           the sandbox is already running for this session.
        """
        if self._default_config.type == "none":
            return False

        if self._sandbox_predicate is not None:
            if not self._sandbox_predicate(tool_name):
                return False
        else:
            return False

        if self.running:
            return True
        if ctx and ctx.get("uses_sandbox"):
            return True
        return False

    async def proxy_call(
        self,
        tool_name: str,
        args: dict,
        context: dict | None = None,
    ) -> StreamingResponse:
        """Forward a tool call to the sandbox, starting it lazily if needed."""
        import asyncio

        try:
            ep = await asyncio.to_thread(self._ensure_started, context or {})
        except Exception as exc:
            log.error("sandbox startup failed: %s", exc)
            err_msg = f"Sandbox startup failed: {exc}"
            async def _startup_error():
                yield f"event: error\ndata: {json.dumps({'tool': tool_name, 'error': err_msg})}\n\n"
                yield "event: done\ndata: {}\n\n"
            return StreamingResponse(_startup_error(), media_type="text/event-stream")

        if ep is None:
            async def _not_running():
                yield f"event: error\ndata: {json.dumps({'tool': tool_name, 'error': 'Sandbox is not running after startup attempt'})}\n\n"
                yield "event: done\ndata: {}\n\n"
            return StreamingResponse(_not_running(), media_type="text/event-stream")

        url = f"{ep}/tools/call"
        payload: dict = {"tool": tool_name, "args": args}
        if context:
            fwd_ctx = {k: v for k, v in context.items() if k != "uses_sandbox"}
            if fwd_ctx:
                payload["context"] = fwd_ctx

        log.info("proxying %s → sandbox at %s", tool_name, ep)
        # a tool's own timeout (shell run/bash) may exceed the default cap
        total = 300.0
        for key in ("timeout", "timeout_s"):
            try:
                total = max(total, float((args or {}).get(key) or 0) + 30)
            except (TypeError, ValueError):
                pass

        async def _relay():
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=total)) as resp:
                        if resp.status != 200:
                            body = await resp.text()
                            log.error("sandbox returned %s for %s: %s", resp.status, tool_name, body[:500])
                            yield f"event: error\ndata: {json.dumps({'tool': tool_name, 'error': f'Sandbox HTTP {resp.status}: {body[:300]}'})}\n\n"
                            yield "event: done\ndata: {}\n\n"
                            return
                        async for chunk in resp.content.iter_any():
                            yield chunk.decode("utf-8", errors="replace")
            except Exception as exc:
                log.error("sandbox proxy error for %s: %s", tool_name, exc)
                yield f"event: error\ndata: {json.dumps({'tool': tool_name, 'error': str(exc)})}\n\n"
                yield "event: done\ndata: {}\n\n"

        return StreamingResponse(_relay(), media_type="text/event-stream")
