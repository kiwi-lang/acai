"""Event transport — how graph events reach clients.

Graphs yield transport-free dicts ``{"event_type": str, "data": dict}``.
This module is the only place that knows how those dicts go over the wire:

* :func:`graph_events` — runs a graph on a worker and yields the event dicts
  every streaming endpoint sends (preamble such as ``meta``, the graph's
  events, ``error`` on failure, ``audit_complete`` at the end).  It is
  transport-free too.
* encoders — :class:`SSEEncoder` (default, ``text/event-stream``) and
  :class:`NDJSONEncoder` (``application/x-ndjson``), picked per request by
  :func:`negotiate` (``?transport=`` or the ``Accept`` header).
* :func:`stream_response` — HTTP streaming response with keepalives.
* :func:`send_ws` — the same events as JSON messages over a WebSocket.

The producer runs in its **own task** feeding a bounded queue.  That keeps
the graph's async generator in one task (aiohttp timeouts and contextvars
need that) while the consumer can send keepalives during long silent tool
calls and cancel the run when the client goes away.

Wire format, all transports: an event type, a JSON object payload and a
per-stream sequence number ``id`` (SSE ``id:`` field / JSON ``"id"`` key).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import traceback as _tb
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Callable, Iterable, Protocol

from starlette.responses import StreamingResponse

log = logging.getLogger(__name__)

KEEPALIVE_SECONDS = float(os.environ.get("ACAI_STREAM_KEEPALIVE", "15"))
_QUEUE_SIZE = 256

Event = dict  # {"event_type": str, "data": dict}


def event(event_type: str, data: dict | None = None) -> Event:
    return {"event_type": event_type, "data": data or {}}


# ----------------------------------------------------------------------
# Encoders
# ----------------------------------------------------------------------

class EventEncoder(Protocol):
    name: str
    media_type: str

    def encode(self, event_type: str, data: Any, seq: int | None = None) -> str: ...

    def keepalive(self) -> str: ...


class SSEEncoder:
    """Server-Sent Events (``EventSource`` compatible)."""

    name = "sse"
    media_type = "text/event-stream"

    def encode(self, event_type: str, data: Any, seq: int | None = None) -> str:
        head = f"id: {seq}\n" if seq is not None else ""
        body = json.dumps(data, ensure_ascii=False, default=str)
        return f"{head}event: {event_type}\ndata: {body}\n\n"

    def keepalive(self) -> str:
        return ": keepalive\n\n"


class NDJSONEncoder:
    """One JSON object per line: ``{"id": n, "event": type, "data": {...}}``.

    Keepalives are blank lines; clients skip empty lines.
    """

    name = "ndjson"
    media_type = "application/x-ndjson"

    def encode(self, event_type: str, data: Any, seq: int | None = None) -> str:
        obj: dict[str, Any] = {"event": event_type, "data": data}
        if seq is not None:
            obj["id"] = seq
        return json.dumps(obj, ensure_ascii=False, default=str) + "\n"

    def keepalive(self) -> str:
        return "\n"


ENCODERS: dict[str, EventEncoder] = {
    "sse": SSEEncoder(),
    "ndjson": NDJSONEncoder(),
}


def negotiate(request: Any = None, default: str = "sse") -> EventEncoder:
    """Pick an encoder from ``?transport=`` or the ``Accept`` header."""
    if request is not None:
        name = (request.query_params.get("transport") or "").lower()
        if name in ENCODERS:
            return ENCODERS[name]
        accept = (request.headers.get("accept") or "").lower()
        for enc in ENCODERS.values():
            if enc.media_type in accept:
                return enc
    return ENCODERS[default]


# ----------------------------------------------------------------------
# Producing events
# ----------------------------------------------------------------------

async def graph_events(
    *,
    lb: Any,
    make_graph: Callable[[Any], Any],
    work: dict,
    audit: Any,
    preamble: Iterable[Event] = (),
    label: str = "stream",
    timeout_message: str = "No worker available (timeout waiting for a free worker).",
) -> AsyncIterator[Event]:
    """Acquire a worker, run the graph, yield its events (transport-free).

    ``make_graph(worker)`` builds the graph.  Every event goes through
    ``audit.observe``.  Errors become an ``error`` event; on normal
    completion an ``audit_complete`` summary closes the stream.  The audit
    is always finalised, also when the consumer cancels the run.
    """
    for ev in preamble:
        yield ev
    finished = False
    try:
        try:
            async with lb.acquire() as worker:
                audit.record("worker.acquired", phase="server", worker=worker.url)
                graph = make_graph(worker)
                async for ev in graph.run(work):
                    audit.observe(ev)
                    yield ev
        except TimeoutError:
            audit.record("error", phase="server", error="worker timeout")
            yield event("error", {"message": timeout_message})
        except Exception as exc:  # noqa: BLE001 — reported to the client
            log.exception("%s stream error", label)
            audit.record("error", phase="server", error=str(exc))
            yield event("error", {
                "message": f"{type(exc).__name__}: {exc}",
                "traceback": _tb.format_exc(),
            })
        finished = True
    finally:
        audit.finalize()
    # Outside ``finally``: never yield while the generator is being closed.
    if finished:
        summary = audit.client_summary() or {}
        if summary.get("request_id"):
            yield event("audit_complete", summary)


_DONE = object()


class _Failed:
    __slots__ = ("exc",)

    def __init__(self, exc: BaseException):
        self.exc = exc


@asynccontextmanager
async def pumped(events: AsyncIterator[Event]):
    """Run *events* in a producer task; yield ``(queue, task)``.

    Queue items are event dicts, then ``_DONE`` (or a ``_Failed``).
    Leaving the context cancels the producer (client went away).
    """
    q: asyncio.Queue = asyncio.Queue(maxsize=_QUEUE_SIZE)

    async def _produce():
        try:
            async for ev in events:
                await q.put(ev)
        except asyncio.CancelledError:
            raise
        except BaseException as exc:  # noqa: BLE001
            await q.put(_Failed(exc))
            return
        await q.put(_DONE)

    task = asyncio.create_task(_produce())
    try:
        yield q, task
    finally:
        if not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass


async def with_keepalive(
    events: AsyncIterator[Event], interval: float | None = None,
) -> AsyncIterator[Event | None]:
    """Yield events, or ``None`` after *interval* seconds of silence."""
    interval = KEEPALIVE_SECONDS if interval is None else interval
    async with pumped(events) as (q, _task):
        while True:
            try:
                item = await asyncio.wait_for(q.get(), timeout=interval)
            except asyncio.TimeoutError:
                yield None
                continue
            if item is _DONE:
                return
            if isinstance(item, _Failed):
                raise item.exc
            yield item


# ----------------------------------------------------------------------
# Sending events
# ----------------------------------------------------------------------

async def encode_stream(
    events: AsyncIterator[Event],
    encoder: EventEncoder,
    keepalive: float | None = None,
    heartbeat: Event | None = None,
) -> AsyncIterator[str]:
    """Encode *events*; during silence send a keepalive, or *heartbeat*
    as a real event when the client wants to see liveness."""
    seq = 0
    async for ev in with_keepalive(events, keepalive):
        if ev is None:
            if heartbeat is None:
                yield encoder.keepalive()
                continue
            ev = heartbeat
        seq += 1
        yield encoder.encode(ev.get("event_type", "message"), ev.get("data", {}), seq)


def stream_response(
    events: AsyncIterator[Event],
    encoder: EventEncoder | None = None,
    *,
    headers: dict | None = None,
    keepalive: float | None = None,
    heartbeat: Event | None = None,
) -> StreamingResponse:
    """HTTP streaming response for *events* in the negotiated encoding."""
    encoder = encoder or ENCODERS["sse"]
    hdrs = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no",
            "X-Event-Transport": encoder.name}
    hdrs.update(headers or {})
    return StreamingResponse(
        encode_stream(events, encoder, keepalive, heartbeat),
        media_type=encoder.media_type,
        headers=hdrs,
    )


async def send_ws(
    websocket: Any,
    events: AsyncIterator[Event],
    *,
    keepalive: float | None = None,
    seq_start: int = 0,
) -> int:
    """Send *events* as JSON text messages; returns the last sequence id.

    Message shape matches NDJSON: ``{"id", "event", "data"}``; keepalives
    are ``{"event": "keepalive"}``.
    """
    seq = seq_start
    async for ev in with_keepalive(events, keepalive):
        if ev is None:
            await websocket.send_text('{"event":"keepalive"}')
            continue
        seq += 1
        await websocket.send_text(json.dumps({
            "id": seq,
            "event": ev.get("event_type", "message"),
            "data": ev.get("data", {}),
        }, ensure_ascii=False, default=str))
    return seq
