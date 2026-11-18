"""The ``self-improve`` blueprint runs end to end on fixture audit runs."""

from __future__ import annotations

import json
import os

import pytest

from acai.tasks.dynamic import DynamicGraph
from acai.tasks.nodes import get as get_node_type

_WF = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "acai",
                                    "workflows", "self-improve"))


def _audit(root):
    for rid, outcome in (("good", {"status": "ok", "tool_calls": 1, "tool_errors": 0}),
                         ("bad", {"status": "error", "errors": ["boom"]})):
        d = os.path.join(root, rid)
        os.makedirs(d)
        with open(os.path.join(d, "audit.json"), "w") as f:
            json.dump({"request_id": rid, "meta": {"agent": "default", "model": "m"}}, f)
        with open(os.path.join(d, "outcome.json"), "w") as f:
            json.dump({"request_id": rid, **outcome}, f)


def test_nodes_registered():
    assert get_node_type("load_traces").category == "Improve"
    assert get_node_type("score_traces") is not None


@pytest.mark.asyncio
async def test_self_improve_blueprint(tmp_path, load_balancer, chat_store, graph_deps):
    audit_dir = str(tmp_path / "audit")
    _audit(audit_dir)
    with open(os.path.join(_WF, "definition.json")) as f:
        spec = json.load(f)
    for node in spec["nodes"]:
        if node["type"] == "load_traces":
            node["data"]["audit_dir"] = audit_dir
            node["data"]["days"] = 0

    conv = chat_store.create(title="improve")
    chat_store.append(conv.id, {"role": "user", "content": "how are we doing?"})
    work = {"message": "how are we doing?", "conversation": conv.id, "agent": "default",
            "spec_path": chat_store._msg_path(conv.id), "stream_id": conv.id,
            "workflow_spec": spec, "workflow_dir": _WF}
    events = []
    async with load_balancer.acquire() as worker:
        graph = DynamicGraph.from_work(worker, work, **graph_deps)
        async for ev in graph.run(work):
            events.append(ev)

    types = [e["event_type"] for e in events]
    assert "error" not in types and types[-1] == "done"
    scores = next(e for e in events if e["event_type"] == "improve_scores")["data"]
    assert scores["runs"] == 2 and scores["groups"][0]["labels"] == {"good": 1, "bad": 1}
    reply = chat_store.read(conv.id)[-1]
    assert reply["role"] == "assistant" and "**2 runs**" in reply["content"]
    assert "`bad` 0.10" in reply["content"]
