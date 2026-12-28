"""code_batch: several tool calls in one turn, expanded by the harness (acai/tasks/batch.py)."""

from __future__ import annotations

import json

import pytest

from acai.tasks import batch
from acai.tasks.graph import ToolCallOutcome
from acai.tasks.hooks import HookChain, LoopHooks, ToolDecision

from .loop_helpers import make_graph, tool_call


def _batch_call(calls, stop_on_error=True, cid="b1"):
    return tool_call("code_batch", {"calls": calls, "stop_on_error": stop_on_error}, cid)


async def _run(g, call, **kw):
    out = ToolCallOutcome()
    events = [ev async for ev in g.execute_tool_call(call, out=out, persist=False, **kw)]
    return out, events


class TestParse:
    def test_shapes(self):
        calls, err = batch.parse_calls({"calls": [
            {"tool": "a", "args": {"x": 1}},
            {"name": "b", "arguments": '{"y": 2}'},
            {"function": {"name": "c"}},
        ]})
        assert err == ""
        assert calls == [("a", {"x": 1}), ("b", {"y": 2}), ("c", {})]

    def test_json_string_list(self):
        calls, err = batch.parse_calls({"calls": '[{"tool": "a", "args": {}}]'})
        assert calls == [("a", {})] and not err

    @pytest.mark.parametrize("calls,needle", [
        ([], "non-empty"),
        ([{"args": {}}], "no tool name"),
        ([{"tool": "a", "args": "{bad"}], "not valid JSON"),
        ([{"tool": "code_batch", "args": {}}], "cannot run inside"),
        ([{"tool": "a"}] * 21, "at most 20"),
    ])
    def test_refused(self, calls, needle):
        _, err = batch.parse_calls({"calls": calls})
        assert needle in err

    @pytest.mark.parametrize("text,bad", [
        ("plain text", False),
        ('{"ok": true}', False),
        ('{"matches": []}', False),
        ('{"error": "nope"}', True),
        ('{"ok": false}', True),
        ('{"passed": false, "returncode": 1}', True),
        ("[Tool error] boom", True),
        ("[Denied by user] no", True),
    ])
    def test_failed(self, text, bad):
        assert batch.failed(text) is bad


@pytest.mark.asyncio
async def test_runs_every_call_in_order(graph_deps):
    g = make_graph(graph_deps)
    seen = []

    async def dispatch_tool(name, args, **kw):
        seen.append((name, args))
        return f"result of {name} {args.get('path', '')}"

    g.dispatch_tool = dispatch_tool
    out, events = await _run(g, _batch_call([
        {"tool": "filesystem_read_file", "args": {"path": "a.cpp"}},
        {"tool": "filesystem_read_file", "args": {"path": "b.cpp"}},
        {"tool": "code_show_symbol", "args": {"name": "f"}},
    ]))
    assert seen == [("filesystem_read_file", {"path": "a.cpp"}),
                    ("filesystem_read_file", {"path": "b.cpp"}),
                    ("code_show_symbol", {"name": "f"})]
    text = out.result
    assert "[1/3] filesystem_read_file" in text and "result of filesystem_read_file a.cpp" in text
    assert "[3/3] code_show_symbol" in text and "→ ok" in text
    # one outer start/end pair, plus one per inner call, tagged with the batch id
    starts = [e for e in events if e["event_type"] == "tool_start"]
    assert [e["data"]["call_id"] for e in starts] == ["b1", "b1.1", "b1.2", "b1.3"]
    assert all(e["data"].get("batch") == "b1" for e in starts[1:])


@pytest.mark.asyncio
async def test_stops_at_the_first_failure(graph_deps):
    g = make_graph(graph_deps)

    async def dispatch_tool(name, args, **kw):
        return json.dumps({"error": "no match"}) if name == "filesystem_edit_file" else "fine"

    g.dispatch_tool = dispatch_tool
    calls = [{"tool": "filesystem_edit_file", "args": {"path": "a"}},
             {"tool": "code_build", "args": {}}]
    out, _ = await _run(g, _batch_call(calls))
    assert "→ FAILED" in out.result and "not run (call 1 failed)" in out.result

    out, _ = await _run(g, _batch_call(calls, stop_on_error=False))
    assert "not run" not in out.result and out.result.count("===") == 2


@pytest.mark.asyncio
async def test_inner_calls_get_the_agent_checks_and_hooks(graph_deps):
    g = make_graph(graph_deps)
    ran = []

    async def dispatch_tool(name, args, **kw):
        ran.append(name)
        return "ran"

    g.dispatch_tool = dispatch_tool

    class DenyShell(LoopHooks):
        async def before_tool_execution(self, ctx, call):
            name = (call.get("function") or {}).get("name")
            return ToolDecision("deny", result="[Denied] no shell") if name == "shell_bash" else None

    hooks = HookChain([DenyShell()])
    out, _ = await _run(g, _batch_call([{"tool": "shell_bash", "args": {"command": "ls"}},
                                        {"tool": "filesystem_read_file", "args": {"path": "x"}}],
                                       stop_on_error=False), hooks=hooks)
    assert ran == ["filesystem_read_file"]
    assert "[Denied] no shell" in out.result


@pytest.mark.asyncio
async def test_batch_needs_the_tool_allowed(graph_deps):
    g = make_graph(graph_deps)
    g._allowed_tools = {"filesystem_read_file"}

    async def dispatch_tool(name, args, **kw):
        return f"dispatched {name}"

    g.dispatch_tool = dispatch_tool
    out, _ = await _run(g, _batch_call([{"tool": "filesystem_read_file", "args": {}}]))
    # not expanded: it went to dispatch_tool, which refuses tools the agent lacks
    assert out.result == "dispatched code_batch"


@pytest.mark.asyncio
async def test_long_results_are_clipped_per_call(graph_deps):
    g = make_graph(graph_deps)

    async def dispatch_tool(name, args, **kw):
        return "x" * 30000

    g.dispatch_tool = dispatch_tool
    out, _ = await _run(g, _batch_call([{"tool": "a_b", "args": {}}, {"tool": "c_d", "args": {}}]))
    assert len(out.result) < 2 * batch.PER_CALL_CHARS + 1000
    assert "chars cut" in out.result


@pytest.mark.asyncio
async def test_tool_output_hook_leaves_the_batch_whole(graph_deps, tmp_path):
    from acai.tasks.hooks import ToolOutputHook, HookContext

    g = make_graph(graph_deps)
    hook = ToolOutputHook({"max_chars": 100})
    ctx = HookContext(graph=g, conversation="c")
    assert await hook.after_tool_execution(ctx, tool_call("code_batch", {}), "y" * 5000) is None


def test_the_tool_is_registered_with_a_list_schema():
    from acai.orchestrator.tools import discover_tools

    td = discover_tools().get("code_batch")
    assert td is not None
    assert td.parameters["calls"]["type"] == "array"
    assert "read" in td.permissions and "execute" in td.permissions  # never run in parallel / early


