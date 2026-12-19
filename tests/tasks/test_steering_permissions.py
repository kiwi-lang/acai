"""Tool loop integration: steering messages and "Always allow" answers."""

from __future__ import annotations

import json

import pytest

from acai.orchestrator import inbox
from acai.orchestrator.permissions import PermissionStore
from acai.tasks.graph import ToolCallOutcome, ToolLoopResult
from acai.tasks.hooks import build_chain

from .loop_helpers import ScriptedLLM, collect, make_graph, tool_call, types


def _call(name, **args):
    return {"id": "c1", "function": {"name": name, "arguments": json.dumps(args)}}


@pytest.mark.asyncio
async def test_always_answer_runs_the_tool_and_saves(graph_deps):
    graph = make_graph(graph_deps, conversation="c1")
    ran = []

    async def dispatch_tool(name, args, **kw):
        ran.append(args)
        return "ok"

    async def ask_user(ui_element, *, out, **kw):
        assert [o["id"] for o in ui_element["options"]] == ["yes", "always", "no"]
        out["answer"] = "Always allow"
        return
        yield  # noqa: B901

    graph.dispatch_tool = dispatch_tool
    graph.ask_user = ask_user
    graph.input_queue = object()
    out = ToolCallOutcome()
    _ = [ev async for ev in graph.execute_tool_call(
        _call("shell_bash", command="make test"), out=out, persist=False,
        hooks=build_chain(["approval"]))]
    assert ran and out.decision == "approved"
    ws = graph_deps["config"].workspace
    assert [r.match for r in PermissionStore(ws).rules()] == ["make test*"]
    # the next call of that kind is not asked about
    out = ToolCallOutcome()
    _ = [ev async for ev in graph.execute_tool_call(
        _call("shell_bash", command="make test -k x"), out=out, persist=False,
        hooks=build_chain(["approval"]))]
    assert out.decision == "" and len(ran) == 2


@pytest.mark.asyncio
async def test_steering_enters_the_next_model_call(graph_deps):
    chat = graph_deps["chat"]
    chat.append("c1", {"role": "user", "content": "do it"})
    graph = make_graph(graph_deps, conversation="c1")

    async def dispatch_tool(name, args, **kw):
        inbox.push("c1", "and after that, a summary", kind="queue")  # waits for the turn's end
        inbox.push("c1", "actually, use the blue one")  # sent while the tool runs
        return "tool ok"

    graph.dispatch_tool = dispatch_tool
    llm = ScriptedLLM([("", [tool_call("t", {}, "a")]), ("fine, blue", [])]).install(graph)
    result = ToolLoopResult()
    events = [ev async for ev in graph.tool_loop({"messages": [{"role": "user", "content": "do it"}]},
                                                 result=result)]
    assert "steered" in types(events)
    second = llm.payloads[1]["messages"]
    assert second[-1] == {"role": "user", "content": "actually, use the blue one"}
    rows = chat.read("c1")
    assert any(r.get("steered") and r["content"] == "actually, use the blue one" for r in rows)
    # the queued message is not taken by the turn: it becomes the next one
    assert all("summary" not in str(m.get("content")) for m in second)
    assert [i["text"] for i in inbox.drain("c1")] == ["and after that, a summary"]


@pytest.mark.asyncio
async def test_inbox_node(graph_deps):
    spec = {"id": "ib", "nodes": [
        {"id": "s", "type": "start", "data": {}},
        {"id": "i", "type": "inbox", "data": {}},
        {"id": "some", "type": "notify", "data": {"message": "got it"}},
        {"id": "none", "type": "notify", "data": {"message": "nothing"}}],
        "edges": [{"id": "1", "source": "s", "target": "i", "sourceHandle": "exec_out",
                   "targetHandle": "exec_in", "type": "exec"},
                  {"id": "2", "source": "i", "target": "some", "sourceHandle": "exec_some",
                   "targetHandle": "exec_in", "type": "exec"},
                  {"id": "3", "source": "i", "target": "none", "sourceHandle": "exec_none",
                   "targetHandle": "exec_in", "type": "exec"}]}
    graph_deps["chat"].append("c2", {"role": "user", "content": "hi"})
    inbox.push("c2", "more")
    events = await collect(make_graph(graph_deps, conversation="c2"),
                           {"workflow_spec": spec, "message": "hi"})
    ran = [e["data"]["node_id"] for e in events if e["event_type"] == "node_end"]
    assert "some" in ran and "none" not in ran
    events = await collect(make_graph(graph_deps, conversation="c2"),
                           {"workflow_spec": spec, "message": "hi"})
    ran = [e["data"]["node_id"] for e in events if e["event_type"] == "node_end"]
    assert "none" in ran


def test_inbox_module():
    inbox.clear("x")
    assert inbox.push("x", "a") == 1 and inbox.push("x", "") == 1 and inbox.push("", "a") == 0
    assert [m["text"] for m in inbox.drain("x")] == ["a"] and inbox.drain("x") == []
