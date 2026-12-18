"""MCP client against a real stdio MCP server (a FastMCP script)."""

from __future__ import annotations

import json
import sys
import textwrap

import pytest

pytest.importorskip("mcp")

from acai.orchestrator import mcp_client  # noqa: E402
from acai.orchestrator.tools import ToolRegistry  # noqa: E402

SERVER = textwrap.dedent('''
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError:  # mcp >= 2
        from mcp.server.mcpserver import MCPServer as FastMCP
    from mcp.types import ToolAnnotations

    app = FastMCP("t")

    @app.tool()
    def add(a: int, b: int) -> str:
        """Add two numbers."""
        return str(a + b)

    @app.tool(annotations=ToolAnnotations(readOnlyHint=True))
    def echo(text: str) -> str:
        """Echo text back."""
        return text

    @app.tool()
    def boom() -> str:
        """Always fails."""
        raise ValueError("nope")

    app.run()
''')


@pytest.mark.asyncio
async def test_stdio_server_tools(tmp_path):
    script = tmp_path / "server.py"
    script.write_text(SERVER)
    (tmp_path / "mcp.json").write_text(json.dumps({"mcpServers": {
        "calc": {"command": sys.executable, "args": [str(script)]},
        "off": {"command": "nope", "disabled": True},
        "broken": {"command": str(tmp_path / "missing-binary")},
    }}))
    registry = ToolRegistry()
    mgr = await mcp_client.start_for(str(tmp_path), registry)
    try:
        status = {s["name"]: s for s in mgr.status()}
        assert set(status) == {"calc", "broken"}
        assert status["calc"]["connected"] and not status["broken"]["connected"]
        assert status["broken"]["error"]
        assert sorted(status["calc"]["tools"]) == ["mcp_calc_add", "mcp_calc_boom", "mcp_calc_echo"]

        defs = {d["function"]["name"]: d["function"] for d in registry.mcp_definitions(["mcp"])}
        assert defs["mcp_calc_add"]["parameters"]["required"] == ["a", "b"]
        assert defs["mcp_calc_echo"]["permissions"] == ["read"]
        assert defs["mcp_calc_add"]["permissions"] == ["write"]
        assert registry.mcp_definitions(["mcp.calc"]) and not registry.mcp_definitions(["other"])

        assert mgr.handles("mcp_calc_add") and not mgr.handles("files_read")
        assert await mgr.call("mcp_calc_add", {"a": 2, "b": 40}) == "42"
        assert await mgr.call("mcp_calc_echo", {"text": "hi"}) == "hi"
        assert (await mgr.call("mcp_calc_boom", {})).startswith("[Tool error]")
        assert mcp_client.clients() is mgr
    finally:
        await mgr.stop()
        mcp_client._CLIENTS = None


def test_no_config(tmp_path):
    import asyncio
    assert asyncio.run(mcp_client.start_for(str(tmp_path), None)) is None
    (tmp_path / "mcp.json").write_text("{bad")
    assert mcp_client.load_configs(str(tmp_path)) == []


def test_result_text():
    from types import SimpleNamespace as NS
    r = NS(content=[NS(type="text", text="a"), NS(type="image", mimeType="image/png")],
           structuredContent=None, isError=False)
    assert mcp_client.result_text(r) == "a\n[image image/png]"
    r = NS(content=[], structuredContent={"x": 1}, isError=True)
    assert mcp_client.result_text(r) == '[Tool error] {"x": 1}'
    assert mcp_client.tool_name("my server", "do-it") == "mcp_my_server_do_it"
