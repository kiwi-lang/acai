"""Parity: the built-in ``converse`` blueprint behaves like ConverseGraph.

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
from acai.tasks.dynamic import DynamicGraph

_BLUEPRINT = os.path.join(
    os.path.dirname(__file__), "..", "..", "acai", "workflows", "converse", "definition.json",
)
# Events only a blueprint emits (graph bookkeeping for the editor).
_BOOKKEEPING = {"workflow_start", "workflow_end", "node_start", "node_end", "edge_traversed"}


def _load_spec() -> dict:
    with open(_BLUEPRINT) as f:
        return json.load(f)


async def _run(kind, load_balancer, chat_store, graph_deps, message):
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
        work["workflow_spec"] = _load_spec()
        cls = DynamicGraph
    else:
        cls = ConverseGraph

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


def _collapse_tokens(types):
    out = []
    for t in types:
        if t in ("token", "reasoning") and out and out[-1] == t:
            continue
        out.append(t)
    return out


@pytest.mark.asyncio
@pytest.mark.parametrize("message", [
    "hello there",
    "please use a tool [tool]",
    "boom [error:worker exploded]",
])
async def test_converse_blueprint_matches_python_graph(
    message, load_balancer, chat_store, graph_deps,
):
    py_events, py_persisted = await _run("python", load_balancer, chat_store, graph_deps, message)
    bp_events, bp_persisted = await _run("blueprint", load_balancer, chat_store, graph_deps, message)

    assert _collapse_tokens(_visible(bp_events)) == _collapse_tokens(_visible(py_events))
    assert bp_persisted == py_persisted


@pytest.mark.asyncio
async def test_blueprint_tool_events_are_tagged_with_node(load_balancer, chat_store, graph_deps):
    events, _ = await _run("blueprint", load_balancer, chat_store, graph_deps, "use [tool]")
    tool_events = [e for e in events if e["event_type"] in ("tool_start", "tool_end")]
    assert tool_events
    assert all(e["data"].get("node_id") == "agent" for e in tool_events)
