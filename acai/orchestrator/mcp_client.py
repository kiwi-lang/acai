"""MCP client: use the tools of external MCP servers as ACAI tools.

Servers are listed in ``<workspace>/mcp.json`` (the usual ``mcpServers``
layout)::

    {"mcpServers": {
        "github": {"command": "github-mcp-server", "args": ["stdio"],
                   "env": {"GITHUB_TOKEN": "..."}},
        "docs":   {"url": "http://127.0.0.1:8811/mcp"},
        "off":    {"command": "x", "disabled": true}}}

Each server's tools are registered in the tool registry under the namespace
``mcp.<server>`` as ``mcp_<server>_<tool>``: an agent gets them by listing
``mcp`` (all servers) or ``mcp.<server>`` in its tool namespaces.  Tools a
server marks ``readOnlyHint`` get the ``read`` permission, the others
``write`` (so the approval hook asks for them in its default ``risky``
mode).  Calls run in the orchestrator, outside the sandbox: a stdio server
is a process the orchestrator starts with its own rights.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any

from acai.orchestrator.tools import ToolDef

log = logging.getLogger(__name__)

PREFIX = "mcp_"
NAMESPACE = "mcp"
#: Seconds to wait for a server to start and list its tools.
CONNECT_TIMEOUT = 30.0
#: Seconds one tool call may take.
CALL_TIMEOUT = 300.0


@dataclass
class ServerConfig:
    name: str
    command: str = ""
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    cwd: str = ""
    url: str = ""
    disabled: bool = False

    @classmethod
    def of(cls, name: str, raw: dict) -> "ServerConfig":
        return cls(name=name, command=str(raw.get("command", "")),
                   args=[str(a) for a in raw.get("args") or []],
                   env={str(k): str(v) for k, v in (raw.get("env") or {}).items()},
                   cwd=str(raw.get("cwd", "")), url=str(raw.get("url", "")),
                   disabled=bool(raw.get("disabled", False)))


def load_configs(workspace: str) -> list[ServerConfig]:
    path = os.path.join(workspace, "mcp.json") if workspace else ""
    if not path or not os.path.isfile(path):
        return []
    try:
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        log.warning("mcp.json unreadable: %s", exc)
        return []
    servers = raw.get("mcpServers") or raw.get("servers") or {}
    return [ServerConfig.of(name, cfg) for name, cfg in servers.items()
            if isinstance(cfg, dict)]


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", text).strip("_") or "x"


def tool_name(server: str, tool: str) -> str:
    return f"{PREFIX}{_slug(server)}_{_slug(tool)}"[:64]


def _get(obj: Any, camel: str, default: Any = None) -> Any:
    """An attribute under its 1.x camelCase or 2.x snake_case name."""
    if obj is None:
        return default
    if hasattr(obj, camel):
        return getattr(obj, camel)
    snake = re.sub(r"(?<!^)(?=[A-Z])", "_", camel).lower()
    return getattr(obj, snake, default)


def result_text(result: Any) -> str:
    """A tool call result as text (structured content as JSON)."""
    parts: list[str] = []
    for item in getattr(result, "content", None) or []:
        kind = getattr(item, "type", "")
        if kind == "text":
            parts.append(str(getattr(item, "text", "")))
        elif kind == "resource":
            res = getattr(item, "resource", None)
            parts.append(str(getattr(res, "text", "") or getattr(res, "uri", "")))
        elif kind in ("image", "audio"):
            parts.append(f"[{kind} {_get(item, 'mimeType', '')}]")
        else:
            parts.append(str(item))
    structured = _get(result, "structuredContent")
    if structured and not parts:
        parts.append(json.dumps(structured, ensure_ascii=False))
    text = "\n".join(p for p in parts if p)
    if _get(result, "isError", False):
        return f"[Tool error] {text or 'the MCP tool failed'}"
    return text


class _Server:
    """One connected server: its session lives in its own task."""

    def __init__(self, cfg: ServerConfig):
        self.cfg = cfg
        self.session: Any = None
        self.tools: list[Any] = []
        self.error = ""
        self._ready = asyncio.Event()
        self._stop = asyncio.Event()
        self._task: asyncio.Task | None = None

    async def start(self) -> None:
        self._task = asyncio.get_running_loop().create_task(self._run())
        try:
            await asyncio.wait_for(self._ready.wait(), CONNECT_TIMEOUT)
        except asyncio.TimeoutError:
            self.error = self.error or "timed out connecting"

    async def _run(self) -> None:
        from mcp import ClientSession

        try:
            async with self._transport() as streams:
                read, write = streams[0], streams[1]
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    listed = await session.list_tools()
                    self.tools = list(getattr(listed, "tools", []) or [])
                    self.session = session
                    self._ready.set()
                    await self._stop.wait()
        except Exception as exc:  # noqa: BLE001 - one bad server must not stop the others
            self.error = f"{type(exc).__name__}: {exc}"
            log.warning("MCP server %s: %s", self.cfg.name, self.error)
        finally:
            self.session = None
            self._ready.set()

    def _transport(self):
        if self.cfg.url:
            from mcp.client import streamable_http
            return streamable_http.streamable_http_client(self.cfg.url)
        from mcp import StdioServerParameters
        from mcp.client.stdio import stdio_client

        env = {**os.environ, **self.cfg.env} if self.cfg.env else None
        params = StdioServerParameters(command=self.cfg.command, args=self.cfg.args, env=env,
                                       cwd=self.cfg.cwd or None)
        return stdio_client(params)

    async def stop(self) -> None:
        self._stop.set()
        if self._task is not None:
            try:
                await asyncio.wait_for(self._task, 10)
            except (asyncio.TimeoutError, Exception):  # noqa: BLE001
                self._task.cancel()


class MCPClients:
    """The connected MCP servers of a workspace."""

    def __init__(self, configs: list[ServerConfig]):
        self.servers = {c.name: _Server(c) for c in configs if not c.disabled}
        self._by_tool: dict[str, tuple[str, str]] = {}

    async def start(self) -> None:
        await asyncio.gather(*(s.start() for s in self.servers.values()))
        for name, s in self.servers.items():
            for t in s.tools:
                self._by_tool[tool_name(name, t.name)] = (name, t.name)
            if s.session is not None:
                log.info("MCP server %s: %d tools", name, len(s.tools))

    async def stop(self) -> None:
        await asyncio.gather(*(s.stop() for s in self.servers.values()))

    def handles(self, name: str) -> bool:
        return name in self._by_tool

    def tool_defs(self) -> list[ToolDef]:
        defs = []
        for name, s in self.servers.items():
            for t in s.tools:
                schema = _get(t, "inputSchema") or {}
                ann = getattr(t, "annotations", None)
                read_only = bool(_get(ann, "readOnlyHint", False))
                qn = tool_name(name, t.name)

                def _remote(**_kw):  # called through MCPClients.call, never directly
                    raise RuntimeError("MCP tools run in the orchestrator")

                _remote._tool_meta = {"permissions": ("read",) if read_only else ("write",)}
                defs.append(ToolDef(
                    namespace=f"{NAMESPACE}.{_slug(name)}", name=_slug(t.name), qualified_name=qn,
                    description=(getattr(t, "description", "") or t.name)[:1024],
                    parameters=dict(schema.get("properties") or {}),
                    required=list(schema.get("required") or []), fn=_remote,
                    permissions=("read",) if read_only else ("write",),
                ))
        return defs

    def register(self, registry: Any) -> int:
        """Add the tools to a :class:`~acai.orchestrator.tools.ToolRegistry`."""
        count = 0
        for td in self.tool_defs():
            registry._tools[td.qualified_name] = td
            names = registry._namespaces.setdefault(td.namespace, [])
            if td.qualified_name not in names:
                names.append(td.qualified_name)
            count += 1
        return count

    async def call(self, name: str, args: dict) -> str:
        server_name, tool = self._by_tool[name]
        server = self.servers[server_name]
        if server.session is None:
            return f"[Tool error] MCP server {server_name!r} is not connected ({server.error})"
        try:
            result = await asyncio.wait_for(server.session.call_tool(tool, args or {}),
                                            CALL_TIMEOUT)
        except asyncio.TimeoutError:
            return f"[Tool error] MCP tool {tool} timed out after {CALL_TIMEOUT:.0f} s"
        except Exception as exc:  # noqa: BLE001 - reported to the model
            return f"[Tool error] {type(exc).__name__}: {exc}"
        return result_text(result)

    def status(self) -> list[dict]:
        return [{"name": n, "connected": s.session is not None, "error": s.error,
                 "tools": [tool_name(n, t.name) for t in s.tools],
                 "transport": "http" if s.cfg.url else "stdio"}
                for n, s in self.servers.items()]


#: The process's MCP clients (set by the server at startup).
_CLIENTS: MCPClients | None = None


def clients() -> MCPClients | None:
    return _CLIENTS


async def start_for(workspace: str, registry: Any) -> MCPClients | None:
    """Connect the servers of ``<workspace>/mcp.json`` and register their tools."""
    global _CLIENTS
    configs = load_configs(workspace)
    if not configs:
        return None
    mgr = MCPClients(configs)
    await mgr.start()
    if registry is not None:
        mgr.register(registry)
    _CLIENTS = mgr
    return mgr
