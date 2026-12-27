"""A final reply cut by the output-token limit is continued, not taken as finished."""

from __future__ import annotations

import pytest

from acai.tasks.graph import _MAX_CONTINUATIONS, ToolLoopResult

from .loop_helpers import make_graph, tool_call


def _scripted(graph, replies):
    """dispatch → each reply is (text, tool_calls, truncated)."""
    payloads = []

    async def dispatch(payload, *, stream_mode="token"):
        payloads.append(payload)
        text, calls, cut = replies.pop(0) if replies else ("done", [], False)
        if text:
            yield {"event_type": "token", "data": {"token": text}}
        for i, c in enumerate(calls):
            fn = c["function"]
            yield {"event_type": "tool_call_delta", "data": {
                "index": i, "id": c["id"], "name": fn["name"], "arguments": fn["arguments"]}}
        if cut:
            yield {"event_type": "truncated", "data": {"finish_reason": "length"}}

    async def dispatch_tool(name, args, **kw):
        return "ok"

    graph.dispatch = dispatch
    graph.dispatch_tool = dispatch_tool
    return payloads


async def _loop(graph, result):
    payload = {"agent": "default", "messages": [{"role": "user", "content": "plan it"}]}
    return [ev async for ev in graph.tool_loop(payload, result=result, max_iterations=5)]


@pytest.mark.asyncio
async def test_cut_reply_is_continued_and_joined(graph_deps):
    graph = make_graph(graph_deps)
    payloads = _scripted(graph, [("Step 1, step", [], True), (" 2.\nSTATE: ready", [], False)])
    result = ToolLoopResult()
    events = await _loop(graph, result)
    assert result.text == "Step 1, step 2.\nSTATE: ready"
    assert not result.truncated and not any(e["event_type"] == "error" for e in events)
    sent = payloads[1]["messages"]
    assert sent[-2] == {"role": "assistant", "content": "Step 1, step"}
    assert "cut off" in sent[-1]["content"]


@pytest.mark.asyncio
async def test_still_cut_after_continuations_is_an_error(graph_deps):
    graph = make_graph(graph_deps)
    payloads = _scripted(graph, [("x", [], True)] * (_MAX_CONTINUATIONS + 1))
    result = ToolLoopResult()
    events = await _loop(graph, result)
    assert len(payloads) == _MAX_CONTINUATIONS + 1
    assert result.truncated
    assert events[-1]["event_type"] == "error" and "output-token limit" in events[-1]["data"]["message"]


@pytest.mark.asyncio
async def test_continuation_that_calls_tools_goes_back_to_work(graph_deps):
    graph = make_graph(graph_deps)
    _scripted(graph, [("half", [], True), ("", [tool_call("shell_bash", {"command": "ls"})], False),
                      ("final", [], False)])
    result = ToolLoopResult()
    await _loop(graph, result)
    assert result.text == "final" and not result.truncated
