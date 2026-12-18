"""Triggers: schedules, the store, the scheduler and the REST routes."""

from __future__ import annotations

import asyncio
import time
from datetime import datetime
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from acai.orchestrator.triggers import (Scheduler, Trigger, TriggerStore, consume, next_time,
                                        render_message, validate)


def test_next_time():
    base = datetime(2026, 12, 18, 10, 0).timestamp()
    assert next_time({}, base) == 0
    assert next_time({"every": 10}, base) == base + 60  # at least a minute
    assert next_time({"every": 3600}, base) == base + 3600
    assert next_time({"cron": "30 10 * * *"}, base) == datetime(2026, 12, 18, 10, 30).timestamp()
    assert next_time({"at": "2026-12-19T09:00"}, base) == datetime(2026, 12, 19, 9).timestamp()
    assert next_time({"at": "2026-12-17T09:00"}, base) == 0


def test_validate():
    ok = {"id": "a", "schedule": {"every": 60}, "target": {"message": "hi"}}
    assert validate(ok) == ""
    assert "id" in validate({**ok, "id": "../x"})
    assert "message" in validate({**ok, "target": {}})
    assert "schedule" in validate({**ok, "schedule": {"cron": "nope"}})


def test_store_keeps_history(tmp_path):
    store = TriggerStore(str(tmp_path))
    t = store.put({"id": "a", "schedule": {"every": 120}, "target": {"message": "m"}})
    assert t.next_run > time.time()
    t.runs, t.last_status = 3, "ok"
    store.save(t)
    t2 = store.put({"id": "a", "enabled": False, "schedule": {}, "target": {"message": "m2"}})
    assert (t2.runs, t2.last_status, t2.next_run) == (3, "ok", 0)
    assert [x.id for x in store.list()] == ["a"]
    assert store.delete("a") and not store.delete("a") and store.get("../etc") is None
    with pytest.raises(ValueError):
        store.put({"id": "b", "target": {}})


def test_render():
    t = Trigger(id="t", name="Digest")
    assert render_message("{{trigger}} {{payload}} {{nope}}", t, {"a": 1}) == 'Digest {"a": 1} {{nope}}'


async def _events(*evs):
    for ev in evs:
        yield ev


@pytest.mark.asyncio
async def test_scheduler_fires_due(tmp_path):
    store = TriggerStore(str(tmp_path))
    store.put({"id": "a", "name": "A", "schedule": {"every": 60}, "target": {"message": "go {{trigger}}"}})
    store.put({"id": "off", "enabled": False, "schedule": {"every": 60}, "target": {"message": "x"}})
    started = []

    def start(data):
        started.append(data)
        return _events({"event_type": "done", "data": {}}), "conv-1"

    async def run(events, conversation):
        return await consume(events)

    sched = Scheduler(store, start, run)
    assert await sched.tick() == []          # not due yet
    fired = await sched.tick(now=time.time() + 61)
    assert fired == ["a"] and started[0]["message"] == "go A"
    assert started[0]["title"].endswith("A")
    await asyncio.sleep(0.01)
    t = store.get("a")
    assert (t.runs, t.last_conversation, t.last_status) == (1, "conv-1", "ok")
    assert t.next_run > time.time()


@pytest.mark.asyncio
async def test_consume_status():
    assert await consume(_events({"event_type": "error", "data": {}})) == "error"
    assert await consume(_events({"event_type": "done", "data": {"parked": True}})) == "parked"


@pytest.mark.asyncio
async def test_fire_error(tmp_path):
    store = TriggerStore(str(tmp_path))
    t = store.put({"id": "a", "schedule": {}, "target": {"message": "x"}})
    sched = Scheduler(store, lambda data: JSONResponse({"error": "bad agent"}, 400), None)
    assert sched.fire(t) == {"error": "bad agent"}
    assert store.get("a").last_status == "failed"


def test_routes(tmp_path):
    from acai.orchestrator.routes.automation import create_automation_router

    started = []

    def start_converse(data):
        started.append(data)
        return JSONResponse({"error": "no worker"}, status_code=503)

    conv = SimpleNamespace(start_converse=start_converse, then_queued=None)
    deps = SimpleNamespace(config=SimpleNamespace(workspace=str(tmp_path)), tracker=None)
    router, _ = create_automation_router(deps, conv)
    app = FastAPI()
    app.include_router(router)
    c = TestClient(app)
    r = c.put("/triggers/daily", json={"schedule": {"cron": "0 8 * * *"},
                                       "target": {"message": "hello"}})
    assert r.status_code == 200 and r.json()["next_run"] > 0
    assert c.put("/triggers/bad", json={"target": {}}).status_code == 400
    assert [t["id"] for t in c.get("/triggers").json()] == ["daily"]
    r = c.post("/triggers/daily/fire", json={"message": "now"})
    assert r.status_code == 400 and started[0]["message"] == "now"
    assert c.post("/triggers/nope/fire").status_code == 404
    assert c.delete("/triggers/daily").json() == {"deleted": True}

    assert c.post("/permissions", json={"tool": "shell_bash", "match": "ls*",
                                        "action": "allow"}).status_code == 200
    assert c.post("/permissions", json={"action": "maybe"}).status_code == 400
    assert c.get("/permissions").json()["rules"][0]["match"] == "ls*"
    chk = c.post("/permissions/check", json={"tool": "shell_bash",
                                             "args": {"command": "ls && rm x"}}).json()
    assert chk["action"] == "default" and chk["subjects"] == ["ls", "rm x"]
    assert c.delete("/permissions/0").json() == {"deleted": True}


def test_cron_parser():
    from acai.orchestrator.triggers import cron_next

    base = datetime(2026, 12, 18, 10, 0).timestamp()   # a Friday
    nxt = lambda e: datetime.fromtimestamp(cron_next(e, base))  # noqa: E731
    assert nxt("*/15 * * * *") == datetime(2026, 12, 18, 10, 15)
    assert nxt("0 8 * * mon-fri") == datetime(2026, 12, 21, 8, 0)
    assert nxt("0 0 * * 7") == datetime(2026, 12, 20, 0, 0)     # Sunday
    assert nxt("0 0 29 2 *") == datetime(2028, 2, 29, 0, 0)
    assert nxt("0 0 13 * 5") == datetime(2026, 12, 25, 0, 0)    # dom OR dow
    assert nxt("@monthly") == datetime(2027, 1, 1, 0, 0)
    for bad in ("* * *", "61 * * * *", "0 0 31 2 *", "*/0 * * * *"):
        with pytest.raises(ValueError):
            cron_next(bad, base)
