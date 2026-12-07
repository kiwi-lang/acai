"""The Freehand blueprint end to end on a scripted model.

The model's only tool is ``shell_bash``; here it is a Python function that
edits ``transcript.json`` the way the agent would with shell commands.
"""

from __future__ import annotations

import json
import os
from unittest.mock import MagicMock

import pytest

from acai.tasks.dynamic import DynamicGraph

from .loop_helpers import FakeTools, ScriptedLLM, collect, tool_call, types

_WF = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "acai", "workflows",
                                    "freehand"))


_REGISTRY = None


def _registry():
    global _REGISTRY
    if _REGISTRY is None:
        from acai.orchestrator.tools import discover_tools

        _REGISTRY = discover_tools()
    return _REGISTRY


def _spec(**start) -> dict:
    with open(os.path.join(_WF, "definition.json")) as f:
        spec = json.load(f)
    for node in spec["nodes"]:
        if node["type"] == "start":
            node["data"].update(start)
    return spec


def _setup(graph_deps, chat_store, replies, tools, usage_tokens=0, **start):
    conv = chat_store.create(title="freehand")
    chat_store.append(conv.id, {"role": "user", "content": "hello there"})
    work = {"message": "hello there", "conversation": conv.id, "agent": "default",
            "spec_path": chat_store._msg_path(conv.id), "stream_id": conv.id,
            "workflow_spec": _spec(**start), "workflow_dir": _WF}
    worker = MagicMock()
    worker.url = "http://fake:9999"
    graph = DynamicGraph.from_work(worker, work, **{**graph_deps, "tool_registry": _registry()})
    llm = ScriptedLLM(replies, usage_tokens=usage_tokens).install(graph)
    fake = FakeTools(tools).install(graph)
    return graph, work, llm, fake, conv


def _text(payload: dict) -> str:
    return json.dumps(payload.get("messages", payload))


def _path(work) -> str:
    return work["extra_context"]["transcript_path"]


@pytest.mark.asyncio
class TestFreehand:
    async def test_plain_reply_ends_loop(self, graph_deps, chat_store):
        graph, work, llm, fake, conv = _setup(graph_deps, chat_store, [("Hi!", [])], {})
        events = await collect(graph, work)
        assert types(events)[-1] == "done"
        assert not [e for e in events if e["event_type"] == "error"]
        assert len(llm.payloads) == 1 and fake.calls == []
        # the freehand agent has a single bash tool and the high reasoning effort
        p = llm.payloads[0]
        names = [t["function"]["name"] for t in p.get("tools") or []]
        assert names == ["shell_bash"]
        assert p["sampling"]["reasoning_effort"] == "high"
        # the prompt tells the agent where its transcript lives
        assert _path(work) in _text(p)
        saved = json.load(open(_path(work)))
        assert saved == [{"role": "user", "content": "hello there"}]

    async def test_transcript_edit_is_adopted(self, graph_deps, chat_store):
        state = {}

        def bash(args):
            path = state["path"]
            msgs = json.load(open(path))
            assert msgs[-1]["tool_calls"][0]["id"] == "c1"  # saved before the tool ran
            with open(path, "w") as f:
                json.dump([{"role": "user", "content": "EDITED SUMMARY"}, msgs[-1]], f)
            return "ok\n[exit code: 0]"

        graph, work, llm, fake, conv = _setup(
            graph_deps, chat_store,
            [("", [tool_call("shell_bash", {"command": "prune"})]), ("finished", [])],
            {"shell_bash": bash})
        orig = graph.dispatch

        async def dispatch(payload, **kw):
            state["path"] = _path(work)
            async for ev in orig(payload, **kw):
                yield ev

        graph.dispatch = dispatch
        events = await collect(graph, work)
        assert types(events)[-1] == "done"
        assert "transcript_edited" in types(events)
        second = _text(llm.payloads[1])
        assert "EDITED SUMMARY" in second and "hello there" not in second
        assert "ok\\n[exit code: 0]" in second
        assert "[harness] turn 1 | context" in second
        final = json.load(open(_path(work)))
        assert final[0]["content"] == "EDITED SUMMARY" and final[-1]["role"] == "tool"
        assert fake.calls[0][0] == "shell_bash"

    async def test_malformed_edit_is_reverted(self, graph_deps, chat_store):
        state = {}

        def bash(args):
            with open(state["path"], "w") as f:
                f.write("{not json")
            return "done"

        graph, work, llm, fake, conv = _setup(
            graph_deps, chat_store,
            [("", [tool_call("shell_bash", {"command": "break it"})]), ("ok", [])],
            {"shell_bash": bash})
        orig = graph.dispatch

        async def dispatch(payload, **kw):
            state["path"] = _path(work)
            async for ev in orig(payload, **kw):
                yield ev

        graph.dispatch = dispatch
        events = await collect(graph, work)
        assert "transcript_rejected" in types(events)
        second = _text(llm.payloads[1])
        assert "edit rejected and reverted" in second and "hello there" in second
        restored = json.load(open(_path(work)))  # valid JSON again
        assert restored[0] == {"role": "user", "content": "hello there"}

    async def test_budget_stops_endless_loop(self, graph_deps, chat_store):
        n = {"i": 0}

        def reply(payload):
            n["i"] += 1
            return ("", [tool_call("shell_bash", {"command": "true"}, f"c{n['i']}")])

        graph, work, llm, fake, conv = _setup(
            graph_deps, chat_store, [reply] * 50, {"shell_bash": lambda a: "[exit code: 0]"},
            usage_tokens=20, budget_tokens=100, budget_seconds=0)
        events = await collect(graph, work)
        limit = [e for e in events if e["event_type"] == "budget_limit"]
        assert limit and limit[0]["data"]["kind"] == "tokens"
        assert 2 <= len(llm.payloads) <= 4
        assert types(events)[-1] == "done"

    async def test_next_turn_reuses_transcript(self, graph_deps, chat_store):
        graph, work, llm, fake, conv = _setup(graph_deps, chat_store, [("first", [])], {})
        await collect(graph, work)
        path = _path(work)
        with open(path, "w") as f:
            json.dump([{"role": "user", "content": "kept from last turn"}], f)
        work2 = dict(work, message="second question",
                     workflow_spec=_spec())
        work2.pop("extra_context", None)
        work2.pop("_variables", None)
        graph2 = DynamicGraph.from_work(graph.worker, work2, **graph_deps)
        llm2 = ScriptedLLM([("second", [])]).install(graph2)
        await collect(graph2, work2)
        text = _text(llm2.payloads[0])
        assert "kept from last turn" in text and "second question" in text
