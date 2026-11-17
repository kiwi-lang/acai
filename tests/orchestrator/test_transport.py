"""Event transport: encoders, negotiation, keepalive, cancellation, WS."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from acai.orchestrator import transport
from acai.orchestrator.routes import RouterDeps
from acai.orchestrator.routes.conversations import create_conversations_router


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------

async def _agen(items, delay=0.0):
    for it in items:
        if delay:
            await asyncio.sleep(delay)
        yield it


async def _collect(aiter):
    return [x async for x in aiter]


def _req(query=None, accept=""):
    return SimpleNamespace(query_params=query or {}, headers={"accept": accept})


def _audit(request_id="r1"):
    a = MagicMock()
    a.client_summary.return_value = {"request_id": request_id} if request_id else {}
    return a


def _lb(worker_exc=None):
    acm = AsyncMock()
    if worker_exc:
        acm.__aenter__.side_effect = worker_exc
    else:
        acm.__aenter__.return_value = MagicMock(url="http://w")
    acm.__aexit__.return_value = False
    lb = MagicMock()
    lb.acquire.return_value = acm
    return lb


def _graph(events, hang=False):
    async def run(work):
        for e in events:
            yield e
        if hang:
            await asyncio.sleep(3600)
    return MagicMock(run=run)


# ----------------------------------------------------------------------
# encoders / negotiation
# ----------------------------------------------------------------------

class TestEncoders:
    def test_sse_frame(self):
        out = transport.SSEEncoder().encode("token", {"token": "é"}, 3)
        assert out == 'id: 3\nevent: token\ndata: {"token": "é"}\n\n'

    def test_sse_without_id(self):
        assert transport.SSEEncoder().encode("x", {}).startswith("event: x\n")

    def test_ndjson_line(self):
        out = transport.NDJSONEncoder().encode("done", {"a": 1}, 7)
        assert out.endswith("\n") and out.count("\n") == 1
        assert json.loads(out) == {"event": "done", "data": {"a": 1}, "id": 7}

    def test_keepalives_are_ignorable(self):
        assert transport.SSEEncoder().keepalive().startswith(":")
        assert transport.NDJSONEncoder().keepalive().strip() == ""

    @pytest.mark.parametrize("req,name", [
        (_req(), "sse"),
        (_req({"transport": "ndjson"}), "ndjson"),
        (_req({"transport": "NDJSON"}), "ndjson"),
        (_req({"transport": "bogus"}), "sse"),
        (_req(accept="application/x-ndjson"), "ndjson"),
        (_req(accept="text/event-stream"), "sse"),
        (None, "sse"),
    ])
    def test_negotiate(self, req, name):
        assert transport.negotiate(req).name == name


# ----------------------------------------------------------------------
# graph_events
# ----------------------------------------------------------------------

class TestGraphEvents:
    @pytest.mark.asyncio
    async def test_success_preamble_events_and_summary(self):
        audit = _audit()
        evs = [transport.event("token", {"token": "a"}), transport.event("done")]
        out = await _collect(transport.graph_events(
            lb=_lb(), make_graph=lambda w: _graph(evs), work={}, audit=audit,
            preamble=[transport.event("meta", {"conversation": "c"})],
        ))
        assert [e["event_type"] for e in out] == ["meta", "token", "done", "audit_complete"]
        assert audit.observe.call_count == 2
        audit.finalize.assert_called_once()

    @pytest.mark.asyncio
    async def test_worker_timeout(self):
        audit = _audit(request_id="")
        out = await _collect(transport.graph_events(
            lb=_lb(TimeoutError()), make_graph=lambda w: None, work={}, audit=audit,
        ))
        assert [e["event_type"] for e in out] == ["error"]
        assert "No worker" in out[0]["data"]["message"]
        audit.finalize.assert_called_once()

    @pytest.mark.asyncio
    async def test_graph_exception_becomes_error_event(self):
        def boom(w):
            raise RuntimeError("bad graph")
        out = await _collect(transport.graph_events(
            lb=_lb(), make_graph=boom, work={}, audit=_audit(),
        ))
        assert out[0]["event_type"] == "error"
        assert "RuntimeError: bad graph" in out[0]["data"]["message"]
        assert out[-1]["event_type"] == "audit_complete"

    @pytest.mark.asyncio
    async def test_close_mid_stream_finalizes_without_yield_error(self):
        """Closing the generator early (client gone) must not raise
        'async generator ignored GeneratorExit' and must finalise audit."""
        audit = _audit()
        gen = transport.graph_events(
            lb=_lb(), make_graph=lambda w: _graph([transport.event("token")], hang=True),
            work={}, audit=audit,
        )
        first = await gen.__anext__()
        assert first["event_type"] == "token"
        await gen.aclose()
        audit.finalize.assert_called_once()


# ----------------------------------------------------------------------
# keepalive / pumping
# ----------------------------------------------------------------------

class TestKeepalive:
    @pytest.mark.asyncio
    async def test_keepalive_during_silence(self):
        out = await _collect(transport.with_keepalive(
            _agen([1, 2], delay=0.05), interval=0.01))
        assert [x for x in out if x is not None] == [1, 2]
        assert None in out

    @pytest.mark.asyncio
    async def test_producer_error_propagates(self):
        async def bad():
            yield 1
            raise ValueError("x")
        with pytest.raises(ValueError):
            await _collect(transport.with_keepalive(bad(), interval=1))

    @pytest.mark.asyncio
    async def test_consumer_close_cancels_producer(self):
        state = {"cancelled": False}

        async def slow():
            try:
                yield 1
                await asyncio.sleep(3600)
                yield 2
            except asyncio.CancelledError:
                state["cancelled"] = True
                raise

        gen = transport.with_keepalive(slow(), interval=5)
        assert await gen.__anext__() == 1
        await gen.aclose()
        assert state["cancelled"]

    @pytest.mark.asyncio
    async def test_producer_runs_in_a_single_task(self):
        """The graph generator must not hop between tasks (aiohttp timeouts)."""
        seen = set()

        async def gen():
            for i in range(5):
                seen.add(id(asyncio.current_task()))
                await asyncio.sleep(0.005)
                yield i

        await _collect(transport.with_keepalive(gen(), interval=0.001))
        assert len(seen) == 1

    @pytest.mark.asyncio
    async def test_encode_stream_heartbeat_event_and_ids(self):
        out = await _collect(transport.encode_stream(
            _agen([transport.event("a")], delay=0.03), transport.NDJSONEncoder(),
            keepalive=0.01, heartbeat=transport.event("heartbeat", {"t": 1}),
        ))
        parsed = [json.loads(line) for line in out]
        assert parsed[0]["event"] == "heartbeat"
        assert parsed[-1]["event"] == "a"
        ids = [p["id"] for p in parsed]
        assert ids == sorted(ids) and len(set(ids)) == len(ids)


# ----------------------------------------------------------------------
# /converse over NDJSON and WebSocket
# ----------------------------------------------------------------------

@pytest.fixture
def deps(tmp_path):
    d = MagicMock(spec=RouterDeps)
    d.config = MagicMock(workspace=str(tmp_path))
    d.config.active_provider.return_value = MagicMock(model_slug="m", context_window=1000)
    d.chat = MagicMock()
    d.chat.create.return_value = MagicMock(id="c1")
    d.chat.load_checkpoint.return_value = None
    d.queue = MagicMock()
    d.projects = MagicMock()
    d.agent_store = MagicMock()
    d.tool_registry = MagicMock()
    d.tracker = MagicMock()
    d.load_balancer = _lb()
    d.workflows_dir = str(tmp_path / "wf")
    d.builtin_wf_dir = str(tmp_path / "builtin")
    return d


def _client(deps):
    app = FastAPI()
    app.include_router(create_conversations_router(
        deps, scheduler=MagicMock(), make_audit=MagicMock(return_value=_audit()),
    ))
    return TestClient(app)


class TestConverseTransports:
    def test_ndjson_via_query(self, deps):
        g = _graph([transport.event("token", {"token": "hi"}), transport.event("done")])
        with patch("acai.orchestrator.routes.conversations.get_graph", return_value=g):
            resp = _client(deps).post("/converse?transport=ndjson", json={"message": "x"})
        assert resp.headers["content-type"].startswith("application/x-ndjson")
        assert resp.headers["X-Event-Transport"] == "ndjson"
        lines = [json.loads(line) for line in resp.text.splitlines() if line.strip()]
        assert [l["event"] for l in lines] == ["meta", "token", "done", "audit_complete"]

    def test_sse_default_has_ids(self, deps):
        g = _graph([transport.event("done")])
        with patch("acai.orchestrator.routes.conversations.get_graph", return_value=g):
            resp = _client(deps).post("/converse", json={"message": "x"})
        assert resp.headers["content-type"].startswith("text/event-stream")
        assert "id: 1\nevent: meta" in resp.text

    def test_websocket_turn(self, deps):
        g = _graph([transport.event("token", {"token": "hi"}), transport.event("done")])
        with patch("acai.orchestrator.routes.conversations.get_graph", return_value=g):
            with _client(deps).websocket_connect("/converse/ws") as ws:
                ws.send_json({"type": "converse", "message": "x"})
                got = []
                while True:
                    m = ws.receive_json()
                    got.append(m["event"])
                    if m["event"] == "audit_complete":
                        break
                # second turn on the same socket continues the id sequence
                ws.send_json({"type": "converse", "message": "y"})
                first = ws.receive_json()
        assert got == ["meta", "token", "done", "audit_complete"]
        assert first["event"] == "meta" and first["id"] == 5

    def test_websocket_validation_error(self, deps):
        with _client(deps).websocket_connect("/converse/ws") as ws:
            ws.send_json({"type": "converse", "message": ""})
            m = ws.receive_json()
            ws.send_json({"type": "nope"})
            m2 = ws.receive_json()
        assert m["event"] == "error" and "message is required" in m["data"]["error"]
        assert m2["event"] == "error"

    def test_websocket_cancel(self, deps):
        g = _graph([transport.event("token", {"token": "hi"})], hang=True)
        with patch("acai.orchestrator.routes.conversations.get_graph", return_value=g):
            with _client(deps).websocket_connect("/converse/ws") as ws:
                ws.send_json({"type": "converse", "message": "x"})
                assert ws.receive_json()["event"] == "meta"
                assert ws.receive_json()["event"] == "token"
                ws.send_json({"type": "cancel"})
                assert ws.receive_json()["event"] == "cancelled"
