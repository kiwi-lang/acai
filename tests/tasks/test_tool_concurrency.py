"""Tool calls that start while the model streams, and writes to separate files
that run together (TaskGraph.start_early / plan_tool_batches)."""

from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace

import pytest

from acai.tasks.graph import ToolCallOutcome, ToolLoopResult, _paths_overlap
from acai.tasks.hooks import ApprovalHook, HookChain, LoopGuardHook

from .loop_helpers import collect, make_graph, tool_call, types

PERMS = {
    "read_file": ("read",), "search_grep": ("read",), "memo": ("read",),
    "write_file": ("write",), "make_dir": ("write",), "kb_write": ("write",),
    "shell": ("execute",), "edit_project": ("write", "execute"),
    "shell_bash": ("execute",), "shell_run_script": ("execute",), "code_build": ("execute",),
    "code_run_tests": ("execute",), "filesystem_edit_file": ("write",),
}


class _Registry:
    def get(self, name):
        perms = PERMS.get(name)
        if perms is None:
            return None

        def fn():
            return None
        fn._tool_meta = {"permissions": perms}
        return SimpleNamespace(fn=fn, permissions=perms)


def _graph(graph_deps):
    g = make_graph(graph_deps)
    g.tool_registry = _Registry()
    return g


def _ids(batches):
    return [[c["id"] for c in b] for b in batches]


class TestPlan:
    def test_writes_to_separate_files_run_together(self, graph_deps):
        g = _graph(graph_deps)
        calls = [tool_call("write_file", {"path": "a.py"}, "1"),
                 tool_call("write_file", {"path": "b.py"}, "2"),
                 tool_call("read_file", {"path": "c.py"}, "3")]
        assert _ids(g.plan_tool_batches(calls)) == [["1", "2", "3"]]

    def test_same_file_and_folders_clash(self, graph_deps):
        g = _graph(graph_deps)
        calls = [tool_call("write_file", {"path": "src/a.py"}, "1"),
                 tool_call("read_file", {"path": "src/a.py"}, "2"),
                 tool_call("make_dir", {"path": "out"}, "3"),
                 tool_call("write_file", {"path": "out/x.txt"}, "4")]
        assert _ids(g.plan_tool_batches(calls)) == [["1"], ["2", "3"], ["4"]]

    def test_reads_share_files(self, graph_deps):
        g = _graph(graph_deps)
        calls = [tool_call("read_file", {"path": "a.py"}, "1"),
                 tool_call("read_file", {"path": "a.py"}, "2"),
                 tool_call("search_grep", {"pattern": "x"}, "3")]  # whole workspace
        assert _ids(g.plan_tool_batches(calls)) == [["1", "2", "3"]]
        calls.append(tool_call("write_file", {"path": "b.py"}, "4"))
        assert _ids(g.plan_tool_batches(calls)) == [["1", "2", "3"], ["4"]]

    def test_barriers(self, graph_deps):
        g = _graph(graph_deps)
        calls = [tool_call("read_file", {"path": "a"}, "1"),
                 tool_call("shell", {"command": "ls"}, "2"),
                 tool_call("read_file", {"path": "b"}, "3"),
                 tool_call("kb_write", {"title": "t"}, "4"),       # no file: alone
                 tool_call("edit_project", {"path": "c"}, "5"),    # executes: alone
                 tool_call("unknown", {"path": "d"}, "6"),
                 tool_call("memo", {}, "7")]
        assert _ids(g.plan_tool_batches(calls)) == [["1"], ["2"], ["3"], ["4"], ["5"], ["6"], ["7"]]

    def test_a_call_that_asks_runs_alone(self, graph_deps):
        g = _graph(graph_deps)
        hooks = HookChain([ApprovalHook({"mode": "risky", "saved_rules": False})])
        calls = [tool_call("write_file", {"path": "a"}, "1"),
                 tool_call("write_file", {"path": "b"}, "2"),
                 tool_call("read_file", {"path": "c"}, "3"),
                 tool_call("read_file", {"path": "d"}, "4")]
        assert _ids(g.plan_tool_batches(calls, hooks)) == [["1"], ["2"], ["3", "4"]]

    def test_commands_that_change_no_file_run_together(self, graph_deps):
        g = _graph(graph_deps)
        calls = [tool_call("shell_bash", {"command": "./bin/sema_test 2>&1 | tail -5"}, "1"),
                 tool_call("shell_bash", {"command": "ctest -R vm > /tmp/vm.txt"}, "2"),
                 tool_call("read_file", {"path": "a.py"}, "3"),
                 tool_call("code_run_tests", {"command": "./bin/vm_test"}, "4")]
        assert _ids(g.plan_tool_batches(calls)) == [["1", "2", "3", "4"]]

    def test_edits_and_writing_commands_keep_their_order(self, graph_deps):
        g = _graph(graph_deps)
        calls = [tool_call("filesystem_edit_file", {"path": "src/a.cpp"}, "1"),
                 tool_call("shell_bash", {"command": "lython-build.sh . && ./bin/a_test"}, "2"),
                 tool_call("shell_bash", {"command": "./bin/b_test"}, "3"),
                 tool_call("shell_bash", {"command": "sed -i s/a/b/ src/x.cpp"}, "4"),
                 tool_call("shell_bash", {"command": "./bin/c_test"}, "5"),
                 tool_call("shell_run_script", {"script": "ls"}, "6"),
                 tool_call("shell_bash", {"command": "./bin/d_test"}, "7")]
        assert _ids(g.plan_tool_batches(calls)) == [["1"], ["2", "3"], ["4"], ["5"], ["6"], ["7"]]

    def test_one_build_per_batch_and_command_limit(self, graph_deps):
        g = _graph(graph_deps)
        calls = [tool_call("code_build", {"command": "ninja"}, "1"),
                 tool_call("shell_bash", {"command": "cd b && make -j8"}, "2"),
                 tool_call("shell_bash", {"command": "./t1"}, "3")]
        assert _ids(g.plan_tool_batches(calls)) == [["1"], ["2", "3"]]
        calls = [tool_call("shell_bash", {"command": f"./t{i}"}, str(i)) for i in range(6)]
        assert [len(b) for b in g.plan_tool_batches(calls)] == [4, 2]

    def test_limit(self, graph_deps):
        g = _graph(graph_deps)
        calls = [tool_call("read_file", {"path": f"f{i}"}, str(i)) for i in range(10)]
        assert [len(b) for b in g.plan_tool_batches(calls)] == [8, 2]

    def test_overlap(self):
        assert not _paths_overlap(["a.py"], ["b.py"])
        assert _paths_overlap(["src/a.py"], ["/w/src/a.py"])
        assert _paths_overlap(["/w/src"], ["/w/src/a.py"])
        assert not _paths_overlap(["/w/src/a.py"], ["/w/src/b.py"])
        assert _paths_overlap(["*"], ["x"])
        assert _paths_overlap(["."], ["x"])


@pytest.mark.asyncio
async def test_round_runs_separate_writes_together(graph_deps):
    g = _graph(graph_deps)
    active = {"now": 0, "max": 0}

    async def dispatch_tool(name, args, **kw):
        active["now"] += 1
        active["max"] = max(active["max"], active["now"])
        await asyncio.sleep(0.1)
        active["now"] -= 1
        return f"{name}:{args['path']}"

    g.dispatch_tool = dispatch_tool
    calls = [tool_call("write_file", {"path": "a"}, "1"),
             tool_call("write_file", {"path": "b"}, "2")]
    outcomes: list[ToolCallOutcome] = []
    [ev async for ev in g.run_tool_round(calls, outcomes, persist=False)]
    assert active["max"] == 2
    assert [o.result for o in outcomes] == ["write_file:a", "write_file:b"]


@pytest.mark.asyncio
async def test_round_runs_independent_commands_together(graph_deps):
    g = _graph(graph_deps)
    active = {"now": 0, "max": 0}

    async def dispatch_tool(name, args, **kw):
        active["now"] += 1
        active["max"] = max(active["max"], active["now"])
        await asyncio.sleep(0.1)
        active["now"] -= 1
        return f"{name}:{args['command']}"

    g.dispatch_tool = dispatch_tool
    calls = [tool_call("shell_bash", {"command": "./bin/a_test"}, "1"),
             tool_call("shell_bash", {"command": "./bin/b_test"}, "2"),
             tool_call("shell_bash", {"command": "./bin/c_test"}, "3")]
    outcomes: list[ToolCallOutcome] = []
    [ev async for ev in g.run_tool_round(calls, outcomes, persist=False)]
    assert active["max"] == 3
    assert [o.result for o in outcomes] == ["shell_bash:./bin/a_test", "shell_bash:./bin/b_test",
                                            "shell_bash:./bin/c_test"]


@pytest.mark.asyncio
async def test_serial_test_rounds_get_the_nudge_once(graph_deps):
    from acai.tasks.parallel import NUDGE_TEXT

    g = _graph(graph_deps)

    async def dispatch_tool(name, args, **kw):
        return "ok"

    g.dispatch_tool = dispatch_tool
    one = lambda i: ("", [tool_call("shell_bash", {"command": f"./bin/t{i}_test"}, str(i))])
    replies = [one(i) for i in range(4)] + [("all done", [])]
    _streaming_llm(g, replies, gap=0)
    result = ToolLoopResult()
    [ev async for ev in g.tool_loop({"messages": []}, result=result, persist=False)]
    notes = [m for m in result.added if m.get("role") == "user"
             and m.get("content", "").startswith(NUDGE_TEXT[:20])]
    assert len(notes) == 1, [(m.get("role"), str(m.get("content"))[:60]) for m in result.added]


def _streaming_llm(graph, replies, gap=0.2):
    """Like ScriptedLLM, with *gap* seconds between two tool calls and after the last."""
    marks: list[tuple[str, float]] = []

    async def dispatch(payload, *, stream_mode="token"):
        text, calls = replies.pop(0) if replies else ("done", [])
        if text:
            yield {"event_type": "token", "data": {"token": text}}
        for i, c in enumerate(calls):
            fn = c["function"]
            marks.append((f"delta {c['id']}", time.monotonic()))
            yield {"event_type": "tool_call_delta", "data": {
                "index": i, "id": c["id"], "name": fn["name"], "arguments": fn["arguments"]}}
            await asyncio.sleep(gap)
        marks.append(("end" if not any(k == "end" for k, _ in marks) else "end again",
                      time.monotonic()))

    graph.dispatch = dispatch
    return marks


@pytest.mark.asyncio
class TestEarlyStart:
    async def _loop(self, graph_deps, calls, *, hooks=None, parallel_tools=True, args_change=None):
        g = _graph(graph_deps)
        runs: list[tuple[str, float]] = []

        async def dispatch_tool(name, args, **kw):
            runs.append((json.dumps(args), time.monotonic()))
            await asyncio.sleep(0.05)
            return f"ok {args.get('path')}"

        g.dispatch_tool = dispatch_tool
        marks = _streaming_llm(g, [("", calls), ("all done", [])])
        result = ToolLoopResult()
        events = [ev async for ev in g.tool_loop({"messages": []}, result=result, persist=False,
                                                 hooks=hooks, parallel_tools=parallel_tools)]
        return g, runs, dict(marks), result, events

    async def test_read_starts_while_the_model_streams(self, graph_deps):
        calls = [tool_call("read_file", {"path": "a"}, "1"),
                 tool_call("read_file", {"path": "b"}, "2")]
        g, runs, marks, result, events = await self._loop(graph_deps, calls)
        # call 1 is complete once call 2 starts: it ran before the reply ended
        assert len(runs) == 2
        first = dict(runs)['{"path": "a"}']
        assert marks["delta 2"] <= first < marks["end"]
        assert [m["content"] for m in result.added if m["role"] == "tool"] == ["ok a", "ok b"]
        assert not g._early
        assert "tool_end" in types(events)

    async def test_no_early_start_when_off_or_not_read_only(self, graph_deps):
        calls = [tool_call("read_file", {"path": "a"}, "1"),
                 tool_call("read_file", {"path": "b"}, "2")]
        _, runs, marks, _, _ = await self._loop(graph_deps, calls, parallel_tools=False)
        assert all(t >= marks["end"] for _, t in runs)
        calls = [tool_call("write_file", {"path": "a"}, "1"),
                 tool_call("write_file", {"path": "b"}, "2")]
        _, runs, marks, _, _ = await self._loop(graph_deps, calls)
        assert all(t >= marks["end"] for _, t in runs)

    async def test_no_early_start_when_a_hook_would_ask(self, graph_deps):
        calls = [tool_call("read_file", {"path": "a"}, "1"),
                 tool_call("read_file", {"path": "b"}, "2")]
        hooks = HookChain([ApprovalHook({"mode": "all", "saved_rules": False})])
        g = _graph(graph_deps)
        g._early_hooks = (hooks, None)
        g.dispatch_tool = lambda *a, **k: asyncio.sleep(0, "x")
        g.start_early(calls[0])
        assert not g._early

    async def test_changed_or_unused_early_result_is_dropped(self, graph_deps):
        g = _graph(graph_deps)
        started = asyncio.Event()

        async def dispatch_tool(name, args, **kw):
            started.set()
            await asyncio.sleep(10)

        g.dispatch_tool = dispatch_tool
        g._early_hooks = (HookChain([LoopGuardHook()]), None)
        g.start_early(tool_call("read_file", {"path": "a"}, "1"))
        await started.wait()
        task = g._early["1"][2]
        assert g._take_early("1", "read_file", {"path": "other"}) is None
        await asyncio.sleep(0)
        assert task.cancelled()
        g.start_early(tool_call("read_file", {"path": "b"}, "2"))
        g.cancel_early()
        assert not g._early

    async def test_workflow_accumulate_starts_early(self, graph_deps):
        from acai.tasks.dynamic import _early_start_hooks
        spec = SimpleNamespace(nodes=[{"type": "run_tool_calls", "data": {"approval": "risky"}}])
        assert _early_start_hooks(spec) is not None
        spec.nodes[0]["data"]["approval"] = "all"
        assert _early_start_hooks(spec) is None
        assert _early_start_hooks(SimpleNamespace(nodes=[{"type": "accumulate"}])) is None


def test_hook_preview():
    from acai.tasks.hooks import HookContext
    ctx = HookContext(graph=SimpleNamespace(tool_registry=_Registry(), config=None))
    risky = ApprovalHook({"mode": "risky", "saved_rules": False})
    assert risky.preview(ctx, tool_call("read_file", {"path": "a"})) == "allow"
    assert risky.preview(ctx, tool_call("shell", {"command": "ls"})) == "ask"
    guard = LoopGuardHook({"block_after": 2})
    call = tool_call("read_file", {"path": "a"})
    assert guard.preview(ctx, call) == "allow"
    assert HookChain([risky, guard]).preview(ctx, tool_call("shell", {})) == "ask"
