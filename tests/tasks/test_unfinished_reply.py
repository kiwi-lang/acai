"""A ticket run whose reply stops mid-work ("Rebuild and check:") is asked to go on.

lython 80f219 (2026-12-28): a resumed run ended on that sentence, with no tool call,
and the tracker published it as the solver's final work.
"""

from __future__ import annotations

import pytest

from acai.tasks.graph import _MAX_NUDGES, ToolLoopResult, unfinished_reply

from .loop_helpers import make_graph, tool_call
from .test_truncated_reply import _loop, _scripted

REPORT = "## What I changed\n\n" + "Fixed the forward bindings in sema.cpp and added tests. " * 8


def test_unfinished_reply_rules():
    assert unfinished_reply("Good, the edit applied. Rebuild and check:")
    assert unfinished_reply("")
    assert not unfinished_reply("short\nSTATE: review")
    assert not unfinished_reply("**STATE:** blocked")
    assert not unfinished_reply(REPORT)


@pytest.mark.asyncio
async def test_ticket_run_is_nudged_back_to_work(graph_deps):
    graph = make_graph(graph_deps)
    graph._last_work = {"ticket": {"id": "t1"}}
    payloads = _scripted(graph, [
        ("Good, the edit applied. Rebuild and check:", [], False),
        ("", [tool_call("shell_bash", {"command": "make"})], False),
        (REPORT + "\nSTATE: review", [], False),
    ])
    result = ToolLoopResult()
    await _loop(graph, result)
    assert result.text.endswith("STATE: review")
    nudge = payloads[1]["messages"][-1]["content"]
    assert "final report" in nudge


@pytest.mark.asyncio
async def test_nudges_are_bounded(graph_deps):
    graph = make_graph(graph_deps)
    graph._last_work = {"ticket": {"id": "t1"}}
    payloads = _scripted(graph, [("Now:", [], False)] * (_MAX_NUDGES + 2))
    result = ToolLoopResult()
    await _loop(graph, result)
    assert len(payloads) == _MAX_NUDGES + 1


@pytest.mark.asyncio
async def test_chat_runs_are_not_nudged(graph_deps):
    graph = make_graph(graph_deps)
    payloads = _scripted(graph, [("Sure:", [], False)])
    result = ToolLoopResult()
    await _loop(graph, result)
    assert len(payloads) == 1 and result.text == "Sure:"
