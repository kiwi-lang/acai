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
    results = [await _guard_round(hook, ctx, call, "a.txt") for _ in range(4)]
    assert results[0] == "a.txt"
    assert "[Loop guard]" in results[1] and results[1].startswith("a.txt")
    # not run: the earlier result comes back with the note
    assert results[2].startswith("[Loop guard] Not run") and results[2].endswith("a.txt")
    assert results[3].startswith("[Loop guard] Not run")
    assert any(e["data"].get("kind") == "loop_detected" for e in ctx.events)


@pytest.mark.asyncio
async def test_loop_guard_catches_cycles():
    """A, B, A, B, ...: an interleaved repeat is still a repeat (lython f96231, 2026-12-28)."""
    hook, ctx = LoopGuardHook(), HookContext(graph=None)
    a = tool_call("shell_run", {"command": "grep -rn Module src/ast/nodes.h | head -3"})
    b = tool_call("read_file", {"path": "nodes.h", "line_start": 857, "limit": 10})
    out = []
    for _ in range(3):
        out.append(await _guard_round(hook, ctx, a, "hit"))
        out.append(await _guard_round(hook, ctx, b, "lines"))
    assert out[:2] == ["hit", "lines"]
    assert out[4].startswith("[Loop guard] Not run") and out[5].startswith("[Loop guard] Not run")


@pytest.mark.asyncio
async def test_loop_guard_edit_starts_a_new_epoch():
    hook, ctx = LoopGuardHook(), HookContext(graph=None)
    build = tool_call("code_build", {"command": "ninja"})
    edit = tool_call("filesystem_edit_file", {"path": "a.cpp", "old": "x", "new": "y"})
    sed = tool_call("shell_run", {"command": "sed -i s/x/y/ a.cpp"})
    grep = tool_call("shell_run", {"command": "grep -n x a.cpp 2>&1 >/dev/null | head"})
    assert await _guard_round(hook, ctx, build, "ok") == "ok"
    assert await _guard_round(hook, ctx, edit, "edited") == "edited"
    assert await _guard_round(hook, ctx, build, "ok") == "ok"          # after an edit: new
    assert await _guard_round(hook, ctx, sed, "") == ""
    assert await _guard_round(hook, ctx, build, "ok") == "ok"          # sed -i writes
    assert await _guard_round(hook, ctx, grep, "1:x") == "1:x"
    assert "[Loop guard]" in await _guard_round(hook, ctx, grep, "1:x")  # grep does not write


@pytest.mark.asyncio
async def test_loop_guard_stops_a_looping_run():
    hook, ctx = LoopGuardHook({"stop_after": 3}), HookContext(graph=None)
    call = tool_call("read_file", {"path": "a"})
    for _ in range(4):
        await _guard_round(hook, ctx, call, "same")
    assert ctx.state["loop_guard"]["stop"] == ""   # 2 run, 2 refused
    await _guard_round(hook, ctx, call, "same")
    assert "looping" in ctx.state["loop_guard"]["stop"]


@pytest.mark.asyncio
async def test_loop_guard_lets_changing_results_through():
    hook, ctx = LoopGuardHook(), HookContext(graph=None)
    call = tool_call("job_status", {"id": 1})
    results = [await _guard_round(hook, ctx, call, f"step {i}") for i in range(8)]
    assert results == [f"step {i}" for i in range(8)]


@pytest.mark.asyncio
async def test_loop_guard_ignores_pids_and_temp_names():
    """lython 5957e84a, 2026-12-28: one test script ran 400+ times; each result
    named a new temp script and pid, so no two results were equal."""
    hook, ctx = LoopGuardHook(), HookContext(graph=None)
    call = tool_call("shell_run_script", {"script": "./bin/vm_test >/dev/null 2>&1; echo $?"})
    out = [await _guard_round(
        hook, ctx, call,
        f"/tmp/acai-script-{i}x9q.sh: line 3: {52000 + i} Bus error  (core dumped) "
        f"at 0x7ffd{i:08x} 21:49:{i:02d} took 1.{i}s") for i in range(3)]
    assert "[Loop guard]" in out[1] and out[2].startswith("[Loop guard] Not run")


@pytest.mark.asyncio
async def test_loop_guard_caps_a_flaky_call():
    """A result flipping between two values is still a loop past ``max_same`` runs."""
    hook, ctx = LoopGuardHook({"max_same": 4}), HookContext(graph=None)
    call = tool_call("shell_run", {"command": "./bin/sema_test; echo $?"})
    out = [await _guard_round(hook, ctx, call, f"exit={i % 2}") for i in range(6)]
    assert out[:4] == ["exit=0", "exit=1", "exit=0", "exit=1"]
    assert out[4].startswith("[Loop guard] Not run") and "4 times" in out[4]
    # an edit starts a new epoch: the build/test after it runs again
    await _guard_round(hook, ctx, tool_call("filesystem_edit_file", {"path": "a"}), "ok")
    assert await _guard_round(hook, ctx, call, "exit=0") == "exit=0"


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
    assert len(ran) == 2  # the 3rd to 6th identical calls were not run
    assert "warning" in types(events)
    assert result.acc.text == "ok, stopping"
    assert len(llm.payloads) == 7


@pytest.mark.asyncio
async def test_tool_loop_ends_a_looping_run(graph_deps):
    """Past stop_after refused calls the loop ends like at its round cap."""
    graph = make_graph(graph_deps)

    async def dispatch_tool(name, args, **kw):
        return "same"

    graph.dispatch_tool = dispatch_tool
    same = ("", [tool_call("t", {"q": 1})])
    ScriptedLLM([same] * 40 + [("never", [])]).install(graph)
    result = ToolLoopResult()
    events = [ev async for ev in graph.tool_loop({"messages": [{"role": "user", "content": "go"}]},
                                                 result=result, max_iterations=100)]
    assert result.limit_hit
    assert "tool_limit" in types(events)
    assert result.rounds < 20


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


def test_recover_text_tool_calls():
    from acai.tasks.graph import recover_text_tool_calls
    text = ("I'll start by exploring.<tool_call>\n<function=filesystem_list_directory>\n"
            "<parameter=path>\n/opt/x\n</parameter>\n</function>\n</tool_call><tool_call>\n"
            "<function=code_file_outline>\n<parameter=path>\n/opt/x/a.h\n</parameter>\n"
            "<parameter=depth>\n2\n</parameter>\n</function>\n</tool_call>")
    calls, rest = recover_text_tool_calls(text)
    assert [c["function"]["name"] for c in calls] == ["filesystem_list_directory", "code_file_outline"]
    assert json.loads(calls[0]["function"]["arguments"]) == {"path": "/opt/x"}
    assert json.loads(calls[1]["function"]["arguments"]) == {"path": "/opt/x/a.h", "depth": 2}
    assert rest == "I'll start by exploring."
    calls, _ = recover_text_tool_calls('<tool_call>{"name": "t", "arguments": {"q": 1}}</tool_call>')
    assert calls[0]["function"]["name"] == "t"
    assert recover_text_tool_calls("no calls here") == ([], "no calls here")
