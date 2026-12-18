"""Tool-loop safety nets: argument repair, loop guard, long outputs, name repair."""

from __future__ import annotations

import json

import pytest

from acai.tasks import tool_output
from acai.tasks.graph import ToolCallOutcome, ToolLoopResult, with_loop_guard
from acai.tasks.hooks import (ContextWindowHook, HookChain, HookContext, LoopGuardHook,
                              ToolOutputHook, build_chain, parse_tool_args)

from .loop_helpers import ScriptedLLM, make_graph, tool_call, types


@pytest.mark.parametrize("raw,expected,status", [
    ('{"a": 1}', {"a": 1}, "ok"),
    ("", {}, "ok"),
    ('```json\n{"a": 1}\n```', {"a": 1}, "repaired"),
    ('Here you go: {"a": 1} thanks', {"a": 1}, "repaired"),
    ('{"a": [1, 2,], "b": 2,}', {"a": [1, 2], "b": 2}, "repaired"),
    ("{'a': True, 'b': None}", {"a": True, "b": None}, "repaired"),
    ('{"path": "x.py", "content": "def f():\\n  return 1', {"path": "x.py",
                                                            "content": "def f():\n  return 1"}, "repaired"),
    ('{"a": {"b": [1, 2', {"a": {"b": [1, 2]}}, "repaired"),
    ('"{\\"a\\": 1}"', {"a": 1}, "repaired"),
    ("not json at all", {}, "invalid"),
    ("[1, 2]", {}, "invalid"),
])
def test_parse_tool_args(raw, expected, status):
    assert parse_tool_args(raw) == (expected, status)


def _call(name, raw, call_id="c1"):
    return {"id": call_id, "function": {"name": name, "arguments": raw}}


@pytest.mark.asyncio
async def test_invalid_args_are_not_run(graph_deps):
    graph = make_graph(graph_deps)
    ran = []

    async def dispatch_tool(name, args, **kw):
        ran.append(args)
        return "ok"

    graph.dispatch_tool = dispatch_tool
    out = ToolCallOutcome()
    events = [ev async for ev in graph.execute_tool_call(_call("t", "nope"), out=out, persist=False)]
    assert not ran and out.result.startswith("[Tool error] The arguments are not valid JSON")
    assert events[0]["data"]["args_status"] == "invalid"
    out = ToolCallOutcome()
    _ = [ev async for ev in graph.execute_tool_call(_call("t", "{'x': 1,}"), out=out, persist=False)]
    assert ran == [{"x": 1}] and out.result == "ok"


async def _guard_round(hook, ctx, call, result):
    decision = await hook.before_tool_execution(ctx, call)
    if decision is not None:
        return decision.result
    new = await hook.after_tool_execution(ctx, call, result)
    return new if isinstance(new, str) else result


@pytest.mark.asyncio
async def test_loop_guard_warns_then_blocks():
    hook, ctx = LoopGuardHook(), HookContext(graph=None)
    call = tool_call("shell_bash", {"command": "ls"})
    results = [await _guard_round(hook, ctx, call, "a.txt") for _ in range(6)]
    assert results[:2] == ["a.txt", "a.txt"]
    assert "[Loop guard]" in results[2] and results[2].startswith("a.txt")
    assert results[4].startswith("[Loop guard] Not run") and results[5].startswith("[Loop guard] Not run")
    assert any(e["data"].get("kind") == "loop_detected" for e in ctx.events)
    # another call resets the count
    assert await _guard_round(hook, ctx, tool_call("shell_bash", {"command": "pwd"}), "/x") == "/x"
    assert await _guard_round(hook, ctx, call, "a.txt") == "a.txt"


@pytest.mark.asyncio
async def test_loop_guard_lets_changing_results_through():
    hook, ctx = LoopGuardHook(), HookContext(graph=None)
    call = tool_call("job_status", {"id": 1})
    results = [await _guard_round(hook, ctx, call, f"step {i}") for i in range(8)]
    assert results == [f"step {i}" for i in range(8)]


def test_loop_guard_is_added_by_default():
    chain = with_loop_guard(None)
    assert isinstance(chain.hooks[0], LoopGuardHook)
    own = build_chain(["approval"])
    assert [type(h).__name__ for h in with_loop_guard(own).hooks] == ["LoopGuardHook", "ApprovalHook"]
    configured = build_chain([{"name": "loop_guard", "block_after": 9}])
    assert with_loop_guard(configured) is configured
    off = with_loop_guard(build_chain([{"name": "loop_guard", "enabled": False}]))
    assert off is None
    off = with_loop_guard(build_chain(["approval", {"name": "loop_guard", "enabled": False}]))
    assert isinstance(off, HookChain) and [type(h).__name__ for h in off.hooks] == ["ApprovalHook"]


@pytest.mark.asyncio
async def test_tool_loop_stops_a_doom_loop(graph_deps):
    graph = make_graph(graph_deps)
    ran = []

    async def dispatch_tool(name, args, **kw):
        ran.append(args)
        return "same"

    graph.dispatch_tool = dispatch_tool
    same = ("", [tool_call("t", {"q": 1})])
    llm = ScriptedLLM([same] * 6 + [("ok, stopping", [])]).install(graph)
    result = ToolLoopResult()
    events = [ev async for ev in graph.tool_loop({"messages": [{"role": "user", "content": "go"}]},
                                                 result=result, max_iterations=20)]
    assert len(ran) == 4  # the 5th and 6th identical calls were not run
    assert "warning" in types(events)
    assert result.acc.text == "ok, stopping"
    assert len(llm.payloads) == 7


@pytest.mark.asyncio
async def test_tool_output_spill_and_read(graph_deps, tmp_path):
    ws = str(tmp_path)
    graph = make_graph(graph_deps)
    graph.config.workspace = ws
    hook = ToolOutputHook({"max_chars": 1000})
    ctx = HookContext(graph=graph, conversation="conv1")
    payload = await hook.before_agent_loop(ctx, {"messages": [], "tools": []})
    assert [t["function"]["name"] for t in payload["tools"]] == [tool_output.TOOL_NAME]
    long = "".join(f"line {i}\n" for i in range(2000))
    short = await hook.after_tool_execution(ctx, tool_call("shell_bash"), long)
    assert len(short) < 1500 and short.startswith("line 0\n") and short.rstrip().endswith("line 1999")
    ref = short.split('id="', 1)[1].split('"', 1)[0]
    assert ref.startswith("conv1/")
    page = await graph.dispatch_tool(tool_output.TOOL_NAME, {"id": ref, "offset": 600, "limit": 50})
    assert page.startswith(f"[chars 600-650 of {len(long)}. Next: offset=650.]")
    assert page.split("\n", 1)[1] == long[600:650]
    assert (await graph.dispatch_tool(tool_output.TOOL_NAME, {"id": "../../etc/passwd"})).startswith(
        "[Tool error]")
    assert await hook.after_tool_execution(ctx, tool_call("shell_bash"), "short") is None


@pytest.mark.asyncio
async def test_context_window_dedupes_old_results():
    big = "x" * 300
    msgs = [{"role": "user", "content": "go"}]
    for i in range(6):
        msgs.append({"role": "tool", "tool_call_id": str(i), "content": big if i % 2 == 0 else f"r{i}"})
    out = await ContextWindowHook({"keep_recent": 2, "max_chars": 10000}).before_llm_call(
        HookContext(graph=None), {"messages": msgs})
    contents = [m["content"] for m in out["messages"][1:]]
    assert contents[0] == contents[2] == "[same output as a later call of this tool]"
    assert contents[4] == big


def test_tool_name_repair(graph_deps):
    graph = make_graph(graph_deps)
    graph._allowed_tools = {"filesystem_read_file", "filesystem_write_file", "shell_bash"}
    assert graph._resolve_tool_name("Filesystem.read-file") == "filesystem_read_file"
    # no fuzzy spelling: a near name must not become another tool
    assert graph._resolve_tool_name("filesystem_read_fiel") == "filesystem_read_fiel"
    assert graph._resolve_tool_name("totally_else") == "totally_else"


def test_tool_output_read_bad_input(tmp_path):
    assert tool_output.read(str(tmp_path), "").startswith("[Tool error]")
    ref = tool_output.spill(str(tmp_path), "../evil", "hello")
    assert "/" in ref and ".." not in ref
    assert tool_output.read(str(tmp_path), ref).endswith("hello")
    assert json.dumps(tool_output.tool_def())
