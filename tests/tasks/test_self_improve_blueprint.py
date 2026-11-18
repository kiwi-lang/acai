"""The ``self-improve`` blueprint runs end to end on fixture audit runs."""

from __future__ import annotations

import json
import os

import pytest

from acai.tasks.dynamic import DynamicGraph
from acai.tasks.nodes import get as get_node_type

_WF = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "acai",
                                    "workflows", "self-improve"))


REFLECTION = {
    "lessons": [{"name": "boom-retry", "title": "Boom errors",
                 "text": "When the worker says boom, retry once with a smaller context.",
                 "model": "m", "evidence": ["bad"]},
                {"name": "made-up", "text": "No evidence for this.", "evidence": ["nope"]}],
    "proposals": [{"agent": "default", "kind": "model_overrides",
                   "content": {"max_iterations": 12}, "rationale": "hit limits",
                   "evidence": ["bad"]}],
}


def _audit(root, *, failing=True):
    runs = [("good", {"status": "ok", "tool_calls": 1, "tool_errors": 0})]
    if failing:
        runs.append(("bad", {"status": "error", "errors": ["boom"]}))
    for rid, outcome in runs:
        d = os.path.join(root, rid)
        os.makedirs(d)
        with open(os.path.join(d, "audit.json"), "w") as f:
            json.dump({"request_id": rid, "meta": {"agent": "default", "model": "m"}}, f)
        with open(os.path.join(d, "outcome.json"), "w") as f:
            json.dump({"request_id": rid, **outcome}, f)
        if rid == "bad":  # the mock worker echoes this back as the reflector's reply
            with open(os.path.join(d, "payload-prepare-default.json"), "w") as f:
                json.dump({"messages": [{"role": "user", "content":
                                         "[echo]" + json.dumps(REFLECTION) + "[/echo]"}]}, f)


def test_nodes_registered():
    assert get_node_type("load_traces").category == "Improve"
    assert get_node_type("score_traces") is not None


@pytest.fixture
def memory_env(monkeypatch):
    from acai.memory import service

    monkeypatch.setenv("ACAI_MEMORY_SYNC_INTERVAL", "0")
    service.reset_cache()
    yield
    service.reset_cache()


async def _run(tmp_path, load_balancer, chat_store, graph_deps, *, failing=True):
    audit_dir = str(tmp_path / "audit")
    _audit(audit_dir, failing=failing)
    with open(os.path.join(_WF, "definition.json")) as f:
        spec = json.load(f)
    for node in spec["nodes"]:
        if node["type"] == "load_traces":
            node["data"]["audit_dir"] = audit_dir
            node["data"]["days"] = 0
        if node["type"] == "format_failures":  # keep the [echo] payload whole
            node["data"]["max_chars"] = 5000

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
    return events, chat_store.read(conv.id)[-1]


@pytest.mark.asyncio
async def test_self_improve_reflects_on_failures(tmp_path, load_balancer, chat_store, graph_deps,
                                                 memory_env):
    from acai.improve.proposals import ProposalStore
    from acai.memory import service

    events, reply = await _run(tmp_path, load_balancer, chat_store, graph_deps)
    types = [e["event_type"] for e in events]
    assert "error" not in types and types[-1] == "done"
    assert "reflect_start" in types and "reflect_end" in types
    scores = next(e for e in events if e["event_type"] == "improve_scores")["data"]
    assert scores["runs"] == 2 and scores["groups"][0]["labels"] == {"good": 1, "bad": 1}

    refl = next(e for e in events if e["event_type"] == "improve_reflection")["data"]
    assert [x["status"] for x in refl["lessons"]] == ["stored"]
    assert any("cites no known run" in w for w in refl["warnings"])

    ws = graph_deps["config"].workspace
    note = os.path.join(ws, "memory", "notes", "_global", "lesson-m-boom-retry.md")
    assert os.path.isfile(note)
    hits = service.search(ws, "worker boom retry smaller context", k=3)
    assert hits and hits[0].chunk.doc_id.endswith("lesson-m-boom-retry.md")

    pending = ProposalStore(ws).list("pending")
    assert len(pending) == 1 and pending[0]["content"] == {"max_iterations": 12}

    assert reply["role"] == "assistant" and "**2 runs**" in reply["content"]
    assert "`bad` 0.10" in reply["content"] and "**Reflection**" in reply["content"]
    assert "queued for the eval gate" in reply["content"]

    # a second pass finds the same pattern: nothing new is stored
    _, reply2 = await _run(tmp_path / "again", load_balancer, chat_store, graph_deps)
    assert "already pending" in reply2["content"]
    assert len(ProposalStore(ws).list("pending")) == 1
    notes = os.listdir(os.path.join(ws, "memory", "notes", "_global"))
    assert notes == ["lesson-m-boom-retry.md"]  # same name → the note is updated, not copied


@pytest.mark.asyncio
async def test_self_improve_without_failures_skips_reflector(tmp_path, load_balancer, chat_store,
                                                             graph_deps, memory_env):
    events, reply = await _run(tmp_path, load_balancer, chat_store, graph_deps, failing=False)
    types = [e["event_type"] for e in events]
    assert types[-1] == "done" and "reflect_start" not in types
    assert "improve_reflection" not in types
    assert reply["content"].startswith("**1 runs**") and "Reflection" not in reply["content"]
