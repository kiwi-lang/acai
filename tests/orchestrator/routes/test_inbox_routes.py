"""Queue / steer delivery while a conversation's turn runs."""

from __future__ import annotations

import asyncio
import json
from unittest.mock import MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from acai.orchestrator import inbox, transport
from acai.orchestrator.routes import RouterDeps
from acai.orchestrator.routes import conversations as conv_routes
from acai.orchestrator.routes.conversations import create_conversations_router

CID = "conv-busy"


@pytest.fixture(autouse=True)
def _clean():
    inbox.configure(None)
    yield
    inbox.configure(None)
    transport._runs.pop(CID, None)


@pytest.fixture
def deps(tmp_path):
    d = MagicMock(spec=RouterDeps)
    d.config = MagicMock()
    d.config.workspace = str(tmp_path)
    d.config.get_provider.return_value = None
    d.chat = MagicMock()
    d.chat.load_checkpoint.return_value = None
    d.chat.exists.return_value = True
    d.input_queue = None
    for name in ("queue", "projects", "agent_store", "tool_registry", "tracker",
                 "load_balancer", "task_runner"):
        setattr(d, name, MagicMock())
    d.workflows_dir = str(tmp_path / "workflows")
    d.builtin_wf_dir = str(tmp_path / "builtin")
    return d


@pytest.fixture
def client(deps):
    app = FastAPI()
    audit = MagicMock()
    audit.client_summary.return_value = {}
    app.include_router(create_conversations_router(
        deps, scheduler=MagicMock(), make_audit=MagicMock(return_value=audit)))
    with patch.object(conv_routes, "pending_question", return_value=None):
        yield TestClient(app)


class _Running:
    """Mark CID's turn as running (a pending task in transport._runs)."""

    def __enter__(self):
        fut = MagicMock()
        fut.done.return_value = False
        transport._runs[CID] = fut
        return self

    def __exit__(self, *exc):
        transport._runs.pop(CID, None)


def test_queue_and_steer_need_a_running_turn(client):
    assert client.post(f"/conversations/{CID}/queue", json={"message": "x"}).status_code == 409
    assert client.post(f"/conversations/{CID}/steer", json={"message": "x"}).status_code == 409
    assert client.post(f"/conversations/{CID}/queue", json={"message": " "}).status_code == 400
    assert client.get(f"/conversations/{CID}/inbox").json() == {
        "conversation": CID, "running": False, "items": []}


def test_queue_then_promote_and_withdraw(client):
    with _Running():
        q = client.post(f"/conversations/{CID}/queue", json={"message": "after"}).json()
        s = client.post(f"/conversations/{CID}/steer", json={"message": "now"}).json()
        assert q["delivery"] == "queue" and s["delivery"] == "steer" and s["pending"] == 2
        listed = client.get(f"/conversations/{CID}/inbox").json()
        assert listed["running"] is True
        assert [(i["text"], i["kind"]) for i in listed["items"]] == [("after", "queue"), ("now", "steer")]

        r = client.post(f"/conversations/{CID}/inbox/{q['id']}/steer")
        assert r.status_code == 200 and r.json()["item"]["kind"] == "steer"
        assert client.delete(f"/conversations/{CID}/inbox/{s['id']}").json()["item"]["text"] == "now"
        assert client.delete(f"/conversations/{CID}/inbox/{s['id']}").status_code == 409
        assert client.post(f"/conversations/{CID}/inbox/{s['id']}/steer").status_code == 409
    assert [i["text"] for i in inbox.drain(CID, kind="steer")] == ["after"]


def test_converse_while_running_queues_by_default(client):
    with _Running():
        r = client.post("/converse", json={"conversation": CID, "message": "next"})
        assert r.json()["delivery"] == "queue"
        r = client.post("/converse", json={"conversation": CID, "message": "turn now",
                                           "delivery": "steer"})
        assert r.json()["delivery"] == "steer"
    assert [(i["text"], i["kind"]) for i in inbox.items(CID)] == [
        ("next", "queue"), ("turn now", "steer")]


def test_converse_answers_a_waiting_question_instead(client, deps):
    deps.input_queue = MagicMock()
    deps.input_queue.has_pending.return_value = True
    async def follow(tracker, conversation):
        yield transport.event("done", {})

    with _Running(), patch.object(transport, "follow", follow):
        r = client.post("/converse", json={"conversation": CID, "message": "yes"})
    deps.input_queue.submit_input.assert_called_once_with(CID, {"text": "yes"})
    assert inbox.items(CID) == [] and r.status_code == 200


def test_unknown_delivery_is_not_queued(client):
    with _Running(), patch.object(conv_routes, "_start_converse", create=True):
        r = client.post("/converse", json={"conversation": CID, "message": "m",
                                           "delivery": "bogus", "graph": "workflow:none"})
    assert r.status_code == 404 and inbox.items(CID) == []


def _sse(body: str) -> list[tuple[str, dict]]:
    out = []
    for frame in body.split("\n\n"):
        ev = data = None
        for line in frame.splitlines():
            if line.startswith("event:"):
                ev = line[6:].strip()
            elif line.startswith("data:"):
                data = json.loads(line[5:].strip())
        if ev:
            out.append((ev, data))
    return out


def _fake_turns(script):
    """graph_events stand-in: each call plays the next turn of *script*
    (a callable run before ``done``, and whether the turn ends in error)."""
    calls = []

    async def graph_events(*, work, preamble=(), **_):
        n = len(calls)
        calls.append(work["message"])
        for ev in preamble:
            yield ev
        before, fail = script[n] if n < len(script) else (None, False)
        yield transport.event("token", {"token": f"reply {n}"})
        await asyncio.sleep(0)
        if before:
            before()
        if fail:
            yield transport.event("error", {"message": "boom"})
        else:
            yield transport.event("done", {})

    return graph_events, calls


def _converse(client, deps, script):
    graph_events, calls = _fake_turns(script)
    deps.chat.create.return_value = MagicMock(id=CID)
    with patch.object(transport, "graph_events", graph_events):
        r = client.post("/converse", json={"conversation": CID, "message": "first",
                                           "graph": "converse"})
    return _sse(r.text), calls


def test_queued_messages_become_the_next_turn(client, deps):
    events, calls = _converse(client, deps, [
        (lambda: (inbox.add(CID, "q1", kind="queue"), inbox.add(CID, "q2", kind="queue")), False),
    ])
    assert calls == ["first", "q1\n\nq2"]
    names = [e for e, _ in events]
    assert names.count("done") == 2 and "queue_start" in names
    start = dict(events)["queue_start"]
    assert start["message"] == "q1\n\nq2" and len(start["ids"]) == 2
    assert inbox.items(CID) == []


def test_failed_turn_keeps_the_queue(client, deps):
    events, calls = _converse(client, deps, [
        (lambda: inbox.add(CID, "later", kind="queue"), True),
    ])
    assert calls == ["first"] and "queue_start" not in dict(events)
    assert [i["text"] for i in inbox.items(CID)] == ["later"]


def test_queued_turn_that_cannot_start_keeps_the_queue(client, deps, tmp_path):
    wf = tmp_path / "workflows" / "wf"
    wf.mkdir(parents=True)
    (wf / "definition.json").write_text(json.dumps({"nodes": [], "edges": []}))

    def queue_and_break():
        inbox.add(CID, "later", kind="queue")
        (wf / "definition.json").unlink()  # the next turn cannot start

    graph_events, calls = _fake_turns([(queue_and_break, False)])
    with patch.object(transport, "graph_events", graph_events):
        r = client.post("/converse", json={"conversation": CID, "message": "first",
                                           "graph": "workflow:wf"})
    events = _sse(r.text)
    assert calls == ["first"]
    assert events[-1][0] == "error" and "still queued" in events[-1][1]["message"]
    assert [i["text"] for i in inbox.items(CID)] == ["later"]
