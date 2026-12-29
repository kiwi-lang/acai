"""A restart stops a ticket run at its next tool round, right after the checkpoint is saved."""

from __future__ import annotations

import pytest

from acai.tasks import interrupt
from acai.tasks.graph import ToolLoopResult

from .loop_helpers import make_graph, tool_call
from .test_truncated_reply import _scripted


@pytest.fixture(autouse=True)
def _clear_stop():
    interrupt.clear()
    yield
    interrupt.clear()


async def _loop(graph):
    payload = {"agent": "default", "messages": [{"role": "user", "content": "fix it"}]}
    return [ev async for ev in graph.tool_loop(payload, result=ToolLoopResult(), max_iterations=5)]


@pytest.mark.asyncio
async def test_ticket_run_stops_after_the_checkpoint(graph_deps, chat_store):
    conv = chat_store.create(title="ticket")
    graph = make_graph(graph_deps, conversation=conv.id)
    graph._last_work = {"ticket": {"id": "t1"}}
    ran: list[str] = []
    _scripted(graph, [("Building.", [tool_call("shell_bash", {"command": "make"})], False)])

    async def dispatch_tool(name, args, **kw):
        ran.append(name)
        return "ok"

    graph.dispatch_tool = dispatch_tool
    interrupt.request_stop()
    with pytest.raises(interrupt.RunInterrupted) as stopped:
        await _loop(graph)
    assert stopped.value.tool_round == 0 and not ran          # the tool runs after the restart
    cp = chat_store.load_checkpoint(conv.id)
    assert cp["tool_round"] == 0
    assert cp["payload"]["messages"][-1]["tool_calls"][0]["function"]["name"] == "shell_bash"


@pytest.mark.asyncio
async def test_chat_run_is_not_stopped(graph_deps, chat_store):
    conv = chat_store.create(title="chat")
    graph = make_graph(graph_deps, conversation=conv.id)       # no ticket in the work
    _scripted(graph, [("", [tool_call("shell_bash", {"command": "ls"})], False), ("done", [], False)])
    interrupt.request_stop()
    events = await _loop(graph)
    assert not any(e["event_type"] == "error" for e in events)
