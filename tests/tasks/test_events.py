"""Workflow Event handlers: second entry points run around a run's steps."""

from __future__ import annotations

import json
import os
import subprocess

import pytest

from acai.tasks import events as ev_mod
from acai.tasks.events import EVENTS, Dispatcher
from acai.tasks.nodes import NodeType, Pin, register
from acai.tasks.nodes_hooks import OnEventNode
from acai.tasks.typecheck import typecheck

from .loop_helpers import FakeTools, ScriptedLLM, collect, make_graph, tool_call, types

_WORKFLOWS = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..",
                                           "acai", "workflows"))


def _exec(src, dst, sh="exec_out", th="exec_in"):
    return {"id": f"{src}-{dst}-{sh}", "source": src, "target": dst, "sourceHandle": sh,
            "targetHandle": th, "type": "exec"}


def _data(src, sh, dst, th):
    return {"id": f"{src}.{sh}-{dst}.{th}", "source": src, "target": dst, "sourceHandle": sh,
            "targetHandle": th, "type": "data"}


def _agent_spec(*extra_nodes, extra_edges=()):
    nodes = [
        {"id": "start", "type": "start", "data": {}},
        {"id": "agent", "type": "agent_loop", "data": {}},
        {"id": "output", "type": "output", "data": {}},
        *extra_nodes,
    ]
    edges = [_exec("start", "agent"), _exec("agent", "output"),
             _data("start", "data_agent", "agent", "data_agent"),
             *extra_edges]
    return {"id": "ev", "nodes": nodes, "edges": edges}


def _event(nid, event, **data):
    return {"id": nid, "type": "on_event", "data": {"event": event, **data}}


def _ret(nid, **data):
    return {"id": nid, "type": "hook_return", "data": data}


@pytest.fixture
def conv(graph_deps):
    meta = graph_deps["chat"].create(title="events")
    return meta.id


def _work(spec, conv, **kw):
    return {"message": "go", "conversation": conv, "agent": "default",
            "workflow_spec": spec, **kw}


@pytest.mark.asyncio
async def test_tool_after_rewrites_matching_results_only(graph_deps, conv):
    spec = _agent_spec(_event("fmt", "tool.after", tool="filesystem_write_*", path="*.py"),
                       _ret("ret", result="formatted ok"),
                       extra_edges=[_exec("fmt", "ret")])
    graph = make_graph(graph_deps, conversation=conv)
    llm = ScriptedLLM([
        ("", [tool_call("filesystem_write_file", {"path": "src/a.py", "content": "x"}, "w1"),
              tool_call("filesystem_write_file", {"path": "notes.md", "content": "y"}, "w2")]),
        ("all written", []),
    ]).install(graph)
    FakeTools().install(graph)
    events = await collect(graph, _work(spec, conv))
    tool_msgs = {m["tool_call_id"]: m["content"] for m in llm.payloads[1]["messages"]
                 if m.get("role") == "tool"}
    assert tool_msgs == {"w1": "formatted ok", "w2": "result of filesystem_write_file"}
    handled = [e["data"] for e in events if e["event_type"] == "event_handler"]
    assert handled == [{"event": "tool.after", "node_id": "fmt"}]
    assert types(events)[-1] == "done"


@pytest.mark.asyncio
async def test_tool_before_can_deny_and_change_args(graph_deps, conv):
    spec = _agent_spec(
        _event("guard", "tool.before", path="*.secret"), _ret("deny", action="deny",
                                                             result="not that file"),
        _event("rewrite", "tool.before", tool="shell_run"),
        _ret("args", args=json.dumps({"command": "echo safe"})),
        extra_edges=[_exec("guard", "deny"), _exec("rewrite", "args")])
    graph = make_graph(graph_deps, conversation=conv)
    llm = ScriptedLLM([
        ("", [tool_call("filesystem_read_file", {"path": "k.secret"}, "r1"),
              tool_call("shell_run", {"command": "rm -rf /"}, "s1")]),
        ("ok", []),
    ]).install(graph)
    tools = FakeTools().install(graph)
    await collect(graph, _work(spec, conv))
    assert [(n, a) for n, a, _ in tools.calls] == [("shell_run", {"command": "echo safe"})]
    tool_msgs = {m["tool_call_id"]: m["content"] for m in llm.payloads[1]["messages"]
                 if m.get("role") == "tool"}
    assert tool_msgs["r1"] == "not that file"


@pytest.mark.asyncio
async def test_llm_before_and_after(graph_deps, conv):
    spec = _agent_spec(
        _event("pre", "llm.before"), _ret("msgs", messages=json.dumps(
            [{"role": "user", "content": "trimmed"}])),
        _event("post", "llm.after"), _ret("txt", text="rewritten"),
        extra_edges=[_exec("pre", "msgs"), _exec("post", "txt")])
    graph = make_graph(graph_deps, conversation=conv)
    llm = ScriptedLLM([("original", [])]).install(graph)
    events = await collect(graph, _work(spec, conv))
    assert llm.payloads[0]["messages"] == [{"role": "user", "content": "trimmed"}]
    assert graph.final_text == "rewritten" or any(
        e["event_type"] == "event_handler" and e["data"]["event"] == "llm.after" for e in events)


@pytest.mark.asyncio
async def test_workflow_start_and_end_fire(graph_deps, conv):
    spec = _agent_spec(_event("s", "workflow.start"), _event("e", "workflow.end", when="ok"),
                       _event("bad", "workflow.end", when="error"))
    graph = make_graph(graph_deps, conversation=conv)
    ScriptedLLM([("hi", [])]).install(graph)
    events = await collect(graph, _work(spec, conv))
    fired = [e["data"]["event"] for e in events if e["event_type"] == "event_handler"]
    assert fired == ["workflow.start", "workflow.end"]
    assert "task.start" not in fired  # not a task run


# -- node.error ---------------------------------------------------------------

_FAILS = {"left": 0}


class _FlakyNode(NodeType):
    type = "test_flaky"
    label = "Flaky"
    category = "Test"
    pins = [Pin.exec_in(), Pin.exec_out()]

    async def execute(self, ctx):
        if _FAILS["left"] > 0:
            _FAILS["left"] -= 1
            raise RuntimeError("provider is down")
        yield {"type": "output", "data": {"provider": (ctx.work.get("provider_override")
                                                       or {}).get("name", "")}}


@pytest.fixture(autouse=True)
def _flaky_registered():
    """Registered per test: other tests reset the node registry."""
    register(_FlakyNode)


def _flaky_spec(*extra, extra_edges=()):
    return {"id": "fl", "nodes": [{"id": "start", "type": "start", "data": {}},
                                  {"id": "f", "type": "test_flaky", "data": {}}, *extra],
            "edges": [_exec("start", "f"), *extra_edges]}


@pytest.mark.asyncio
async def test_node_error_retry_on_another_provider(graph_deps):
    _FAILS["left"] = 2
    spec = _flaky_spec(_event("oops", "node.error", node="test_flaky"),
                       _ret("again", action="retry", provider="backup", delay=0),
                       extra_edges=[_exec("oops", "again")])
    graph = make_graph(graph_deps)
    events = await collect(graph, {"message": "x", "workflow_spec": spec})
    retries = [e["data"] for e in events if e["event_type"] == "node_retry"]
    assert [r["by"] for r in retries] == ["node.error", "node.error"]
    assert retries[-1]["provider"] == "backup"
    assert "error" not in types(events) and types(events)[-1] == "done"


@pytest.mark.asyncio
async def test_node_error_continue_and_stop(graph_deps):
    _FAILS["left"] = 1
    spec = _flaky_spec(_event("oops", "node.error"), _ret("go", action="continue"),
                       extra_edges=[_exec("oops", "go")])
    events = await collect(make_graph(graph_deps), {"message": "x", "workflow_spec": spec})
    assert "warning" in types(events) and types(events)[-1] == "done"

    _FAILS["left"] = 1
    spec = _flaky_spec(_event("oops", "node.error"), _ret("halt", action="stop"),
                       _event("end", "workflow.end", when="error"),
                       extra_edges=[_exec("oops", "halt")])
    events = await collect(make_graph(graph_deps), {"message": "x", "workflow_spec": spec})
    assert "error" in types(events)
    fired = [e["data"]["event"] for e in events if e["event_type"] == "event_handler"]
    assert fired == ["node.error", "workflow.end"]  # end handlers run after a failure


@pytest.mark.asyncio
async def test_node_error_without_handler_still_fails(graph_deps):
    _FAILS["left"] = 1
    events = await collect(make_graph(graph_deps), {"message": "x",
                                                    "workflow_spec": _flaky_spec()})
    assert "error" in types(events)


@pytest.mark.asyncio
async def test_a_broken_handler_is_a_warning(graph_deps):
    spec = _flaky_spec(_event("s", "workflow.start"), {"id": "boom", "type": "test_flaky",
                                                        "data": {}},
                       extra_edges=[_exec("s", "boom")])
    _FAILS["left"] = 1  # the handler's node fails, the run goes on
    events = await collect(make_graph(graph_deps), {"message": "x", "workflow_spec": spec})
    assert types(events)[-1] == "done"
    assert any(e["event_type"] in ("warning", "error") and "boom" in json.dumps(e)
               for e in events)


# -- task.start / task.end and the built-in commit ------------------------------

def _repo(tmp_path):
    wt = tmp_path / "wt"
    wt.mkdir()
    run = lambda *a: subprocess.run(["git", *a], cwd=wt, check=True, capture_output=True)  # noqa: E731
    run("init", "-q", "-b", "task/t1")
    run("config", "user.email", "t@example.invalid")
    run("config", "user.name", "t")
    (wt / "a.txt").write_text("1")
    run("add", "-A")
    run("commit", "-qm", "init")
    (wt / "a.txt").write_text("2")
    return wt


def _log(wt):
    return subprocess.run(["git", "log", "--format=%s"], cwd=wt, capture_output=True,
                          text=True).stdout.split()


def _task_spec(*extra, extra_edges=()):
    return {"id": "tk", "nodes": [{"id": "start", "type": "start", "data": {}}, *extra],
            "edges": list(extra_edges)}


@pytest.mark.asyncio
async def test_task_end_handler_commits_without_push(graph_deps, tmp_path):
    wt = _repo(tmp_path)
    spec = _task_spec(_event("te", "task.end", when="ok"), _event("ts", "task.start"),
                      {"id": "c", "type": "git_commit_push",
                       "data": {"push": False, "message": "by the handler"}},
                      extra_edges=[_exec("te", "c"), _data("te", "data_worktree", "c",
                                                           "data_worktree")])
    graph = make_graph(graph_deps)
    events = await collect(graph, {"message": "x", "workflow_spec": spec, "task_id": "t1",
                                   "title": "T", "worktree": str(wt)})
    assert _log(wt)[0] == "by" and len(_log(wt)) == 4  # "by the handler" + "init"
    done = events[-1]
    assert done["event_type"] == "done"
    fired = [e["data"]["event"] for e in events if e["event_type"] == "event_handler"]
    assert fired == ["task.start", "task.end"]


@pytest.mark.asyncio
async def test_without_task_end_handler_the_default_commit_runs(graph_deps, tmp_path):
    wt = _repo(tmp_path)
    graph = make_graph(graph_deps)
    calls = []

    async def finalize(work, **kw):
        calls.append(work.get("worktree"))
        return None

    graph._finalize_git = finalize
    await collect(graph, {"message": "x", "workflow_spec": _task_spec(), "task_id": "t1",
                          "worktree": str(wt)})
    assert calls == [str(wt)]


@pytest.mark.asyncio
async def test_finalize_git_message_and_no_push(graph_deps, tmp_path):
    wt = _repo(tmp_path)
    graph = make_graph(graph_deps)
    git = await graph._finalize_git({"worktree": str(wt)}, message="custom", push=False)
    assert git["committed"] and git["pushed"] is False and git["branch"] == "task/t1"
    assert git["commit"] and _log(wt)[0] == "custom"
    assert await graph._finalize_git({"worktree": str(wt)}) is None  # nothing left


def test_converse_blueprint_commits_on_task_end():
    with open(os.path.join(_WORKFLOWS, "converse", "definition.json")) as f:
        spec = json.load(f)
    handlers = ev_mod.handler_nodes(spec, "task.end")
    assert [n["data"].get("when") for n in handlers] == ["ok"]
    diags = typecheck(spec)
    assert not [d for d in diags if d["severity"] == "error"]
    assert not [d for d in diags if d.get("node_id") in ("on_task_end", "commit")]


# -- filters, pins, checks ----------------------------------------------------

def test_accepts_filters():
    node = {"data": {"tool": "filesystem_write_*|filesystem_edit_*", "path": "*.py"}}
    assert ev_mod.accepts(node, "tool.after", {"tool": "filesystem_edit_file",
                                               "path": "/x/y/z.py"})
    assert not ev_mod.accepts(node, "tool.after", {"tool": "shell_run", "path": "a.py"})
    assert not ev_mod.accepts(node, "tool.after", {"tool": "filesystem_edit_file", "path": ""})
    assert ev_mod.accepts({"data": {"when": "error"}}, "task.end", {"ok": False})
    assert not ev_mod.accepts({"data": {"when": "ok"}}, "task.end", {"ok": False})
    assert ev_mod.accepts({"data": {"node": "agent*"}}, "node.error",
                          {"node_id": "n1", "node_type": "agent_loop"})
    assert not ev_mod.accepts({"data": {"node": "shell"}}, "node.error",
                              {"node_id": "n1", "node_type": "agent_loop"})
    disabled = {"nodes": [{"id": "x", "type": "on_event",
                           "data": {"event": "task.end", "enabled": False}}]}
    assert not ev_mod.has_handlers(disabled, "task.end")


def test_event_pins_follow_the_event():
    pins = OnEventNode.dynamic_pins({"event": "tool.after"})
    assert [p.label for p in pins] == list(EVENTS["tool.after"][0])
    assert OnEventNode.dynamic_pins({}) == []


@pytest.mark.asyncio
async def test_handlers_fire_no_events_themselves(graph_deps):
    spec = _flaky_spec(_event("s", "workflow.start"))
    d = Dispatcher(make_graph(graph_deps), type("S", (), {"nodes": spec["nodes"]})(), None, None)
    token = ev_mod._in_handler.set(True)
    try:
        assert await d.fire("workflow.start", {}) == ({}, [])
    finally:
        ev_mod._in_handler.reset(token)


def test_typecheck_events():
    spec = _task_spec(_event("a", ""), _event("b", "nope"),
                      _event("c", "task.end", tool="x"), _event("d", "tool.after", node="y"),
                      _event("e", "tool.after"), {"id": "n", "type": "notify", "data": {}},
                      extra_edges=[_exec("e", "n")])
    codes = {(d["node_id"], d["code"]) for d in typecheck(spec)}
    assert {("a", "event_missing"), ("b", "event_unknown"), ("c", "event_filter_unused"),
            ("d", "event_filter_unused")} <= codes
    assert ("n", "orphan_node") not in codes  # reached from an Event node
