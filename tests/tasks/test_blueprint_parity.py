"""Parity: the built-in blueprints behave like the Python graphs they replace.

``workflows/converse`` vs ConverseGraph, ``workflows/think`` vs ThinkGraph.

Runs both against the mock worker and compares the client-visible event
sequence (blueprint bookkeeping events stripped) and what gets persisted
to the conversation.  This is the gate for making blueprints the default
harness logic.
"""

from __future__ import annotations

import json
import os

import pytest

from acai.tasks.converse import ConverseGraph
from acai.tasks.converse_scribe import ConverseScribeGraph
from acai.tasks.dynamic import DynamicGraph
from acai.tasks.think import ThinkGraph

_WORKFLOWS = os.path.normpath(os.path.join(
    os.path.dirname(__file__), "..", "..", "acai", "workflows",
))
_PAIRS = {"converse": ConverseGraph, "think": ThinkGraph,
          "converse-scribe": ConverseScribeGraph}
# Events only a blueprint emits (graph bookkeeping for the editor).
_BOOKKEEPING = {"workflow_start", "workflow_end", "node_start", "node_end", "edge_traversed"}


def _load_spec(blueprint: str) -> dict:
    with open(os.path.join(_WORKFLOWS, blueprint, "definition.json")) as f:
        return json.load(f)


async def _run(kind, load_balancer, chat_store, graph_deps, message, blueprint="converse"):
    conv = chat_store.create(title=f"{kind} parity")
    chat_store.append(conv.id, {"role": "user", "content": message})
    work = {
        "message": message,
        "conversation": conv.id,
        "agent": "default",
        "spec_path": chat_store._msg_path(conv.id),
        "stream_id": conv.id,
        "n_tokens": 3,
    }
    if kind == "blueprint":
        work["workflow_spec"] = _load_spec(blueprint)
        work["workflow_dir"] = os.path.join(_WORKFLOWS, blueprint)
        cls = DynamicGraph
    else:
        cls = _PAIRS[blueprint]

    events = []
    async with load_balancer.acquire() as worker:
        graph = cls.from_work(worker, work, **graph_deps)
        async for event in graph.run(work):
            events.append(event)
    persisted = [
        {k: m.get(k) for k in ("role", "content", "name")}
        for m in chat_store.read(conv.id)
    ]
    return events, persisted


def _visible(events):
    return [e["event_type"] for e in events if e["event_type"] not in _BOOKKEEPING]


def _phase_tokens(types):
    """Collapse runs of ``*_token`` too (background agents stream per phase)."""
    out = []
    for t in types:
        if t.endswith("_token") and out and out[-1] == t:
            continue
        out.append(t)
    return out


def _collapse_tokens(types):
    out = []
    for t in types:
        if t in ("token", "reasoning") and out and out[-1] == t:
            continue
        out.append(t)
    return out


@pytest.mark.asyncio
@pytest.mark.parametrize("blueprint", sorted(_PAIRS))
@pytest.mark.parametrize("message", [
    "hello there",
    "please use a tool [tool]",
    "boom [error:worker exploded]",
])
async def test_blueprint_matches_python_graph(
    blueprint, message, load_balancer, chat_store, graph_deps,
):
    py_events, py_persisted = await _run(
        "python", load_balancer, chat_store, graph_deps, message, blueprint)
    bp_events, bp_persisted = await _run(
        "blueprint", load_balancer, chat_store, graph_deps, message, blueprint)

    assert (_phase_tokens(_collapse_tokens(_visible(bp_events)))
            == _phase_tokens(_collapse_tokens(_visible(py_events))))
    assert bp_persisted == py_persisted


@pytest.mark.asyncio
async def test_blueprint_tool_events_are_tagged_with_node(load_balancer, chat_store, graph_deps):
    events, _ = await _run("blueprint", load_balancer, chat_store, graph_deps, "use [tool]")
    tool_events = [e for e in events if e["event_type"] in ("tool_start", "tool_end")]
    assert tool_events
    assert all(e["data"].get("node_id") == "agent" for e in tool_events)


@pytest.mark.asyncio
async def test_think_blueprint_injects_reasoning(load_balancer, chat_store, graph_deps):
    """The thinker's reasoning reaches the reply agent as a system message."""
    from unittest.mock import patch

    seen: list[list[dict]] = []
    orig = DynamicGraph.dispatch

    def spy(self, payload, *a, **kw):
        seen.append(list(payload.get("messages", [])))
        return orig(self, payload, *a, **kw)

    with patch.object(DynamicGraph, "dispatch", spy):
        events, _ = await _run("blueprint", load_balancer, chat_store, graph_deps,
                               "hello there", "think")
    assert any(e["event_type"] == "reasoning" for e in events)
    assert len(seen) == 2
    reply_sys = [m["content"] for m in seen[1] if m.get("role") == "system"]
    assert any(c.startswith("## Prior Reasoning") and "word0" in c for c in reply_sys)
