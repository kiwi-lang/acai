"""The server's dispatcher of ACAI roles, and claims that wait for a ticket."""

from __future__ import annotations

import asyncio
import threading
import time

import yaml

from acai.tracker.dispatch import Dispatcher
from tests.tracker.test_tracker import WF, env  # noqa: F401  (fixture)


def _auto(svc, on=True):
    p = svc.projects.get("p")
    p.auto_run = on
    svc.projects.save(p)


def test_off_unless_project_opts_in(env):  # noqa: F811
    svc, _, _ = env
    svc.create("p", "t")
    d = Dispatcher(svc, None)
    assert d.candidates() == []
    _auto(svc)
    # acai roles that take something; the external reviewer is not the server's
    assert sorted(d.candidates()) == [("p", "planner"), ("p", "solver")]


def test_role_auto_false_is_skipped(env, tmp_path):  # noqa: F811
    svc, _, _ = env
    wf = {**WF, "roles": {**WF["roles"], "planner": {**WF["roles"]["planner"], "auto": False}}}
    (tmp_path / "projects" / "p" / "workflow.yaml").write_text(yaml.safe_dump(wf))
    _auto(svc)
    assert Dispatcher(svc, None).candidates() == [("p", "solver")]
    assert svc.workflow("p").to_file()["roles"]["planner"]["auto"] is False


def test_tick_claims_and_runs_one_per_role(env):  # noqa: F811
    svc, _, _ = env
    _auto(svc)
    a = svc.create("p", "a", priority=5)
    b = svc.create("p", "b")
    ran: list[str] = []

    async def run_ticket(tid):
        ran.append(tid)
        await asyncio.to_thread(svc.finish, tid, True, summary="plan\nSTATE: ready", agent="x")

    async def go():
        d = Dispatcher(svc, run_ticket)
        assert await d.tick() == 1          # one planner run at a time
        assert d.runs[("p", "planner", a.id)]["task_id"] == a.id
        assert await d.tick() == 0          # planner busy, solver has nothing
        await asyncio.gather(*d._tasks.values())
        return d

    d = asyncio.run(go())
    assert ran == [a.id] and not d.runs
    t = svc.queue.get(a.id)
    assert t.status == "ready"
    assert svc.queue.get(b.id).status == "backlog"


def test_failed_run_holds_the_role(env):  # noqa: F811
    svc, _, _ = env
    _auto(svc)
    svc.create("p", "a")
    svc.create("p", "b")

    async def boom(tid):
        raise RuntimeError("no worker")

    async def go():
        d = Dispatcher(svc, boom, backoff=60)
        await d.tick()
        await asyncio.gather(*d._tasks.values(), return_exceptions=True)
        assert await d.tick() == 0          # held: the second ticket waits
        return d

    d = asyncio.run(go())
    assert d.status()["held"][0]["role"] == "planner"


def test_recover_releases_own_claims_only(env):  # noqa: F811
    svc, _, _ = env
    mine = svc.create("p", "mine")
    other = svc.create("p", "other")
    d = Dispatcher(svc, None)
    svc.claim("p", "planner", d.agent_name("planner"), task_id=mine.id)
    svc.claim("p", "planner", "someone", task_id=other.id)
    assert d.recover() == [mine.id]
    assert svc.queue.get(mine.id).status == "backlog"
    assert svc.queue.get(other.id).status == "planning"


def test_listeners_fire_on_create_and_transition(env):  # noqa: F811
    svc, _, _ = env
    seen = []
    svc.subscribe(lambda p, s: seen.append((p, s)))
    t = svc.create("p", "t")
    svc.transition(t.id, to="ready")
    assert seen == [("p", "backlog"), ("p", "ready")]


def test_claim_route_waits_for_a_ticket(env):  # noqa: F811
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from acai.orchestrator.routes.tracker import create_tracker_router

    svc, _, _ = env
    app = FastAPI()
    app.include_router(create_tracker_router(svc, lambda t: {"id": t.id, "status": t.status}))
    client = TestClient(app)
    r = client.post("/tracker/projects/p/claim", json={"role": "planner", "agent": "c"})
    assert r.status_code == 204
    t0 = time.time()
    r = client.post("/tracker/projects/p/claim",
                    json={"role": "planner", "agent": "c", "wait": 0.3})
    assert r.status_code == 204 and time.time() - t0 >= 0.3

    made = {}
    threading.Timer(0.3, lambda: made.setdefault("t", svc.create("p", "late"))).start()
    t0 = time.time()
    r = client.post("/tracker/projects/p/claim",
                    json={"role": "planner", "agent": "c", "wait": 20})
    assert r.status_code == 200, r.text
    assert time.time() - t0 < 10        # woken by the create, not the 30 s look
    assert r.json()["id"] == made["t"].id and r.json()["status"] == "planning"


def test_downstream_roles_go_first(env):  # noqa: F811
    from acai.tracker.dispatch import role_depths
    svc, _, _ = env
    _auto(svc)
    assert role_depths(svc.workflow("p")) == {"planner": 0, "solver": 1, "reviewer": 2}
    assert Dispatcher(svc, None).candidates() == [("p", "solver"), ("p", "planner")]
    assert Dispatcher(svc, None).max_runs == 1


def test_claim_prefers_states_listed_first(env):  # noqa: F811
    svc, _, _ = env
    new = svc.create("p", "new work", state="ready", priority=9)
    rework = svc.create("p", "rework", state="changes_requested")
    # the WF solver takes [ready, changes_requested]: ready first
    assert svc.claim("p", "solver", "q").id == new.id
    svc.queue.claim("p", ["changes_requested", "ready"], assignee="x",
                    working_state="in_progress", ext={})
    assert svc.queue.get(rework.id).status == "in_progress"


def test_one_run_at_a_time_solver_first(env):  # noqa: F811
    svc, _, _ = env
    _auto(svc)
    plan_me = svc.create("p", "plan me", priority=9)
    solve_me = svc.create("p", "solve me", state="ready")
    started = []

    async def run_ticket(tid):
        started.append(tid)
        await asyncio.to_thread(svc.finish, tid, True, summary="done", agent="x")

    async def go():
        d = Dispatcher(svc, run_ticket)
        assert await d.tick() == 1
        assert await d.tick() == 0          # max_runs 1
        await asyncio.gather(*d._tasks.values())
        await d.tick()
        await asyncio.gather(*d._tasks.values())

    asyncio.run(go())
    assert started == [solve_me.id, plan_me.id]


def test_infra_errors_are_recognized():
    """An unreachable LLM releases the ticket instead of blocking it (server.py)."""
    from acai.orchestrator.server import _is_infra_error

    assert _is_infra_error("Failed: ConnectionError — HTTPConnectionPool(host='127.0.0.1', "
                           "port=9123): Max retries exceeded (Connection refused)")
    assert _is_infra_error("Worker connection error: Cannot connect to host")
    assert _is_infra_error("Failed: 503 — model is loading")
    assert not _is_infra_error("Failed: 400 — context length exceeded")
    assert not _is_infra_error("Reply cut by the output-token limit")
    assert not _is_infra_error("error")


def test_two_runs_per_role(env):  # noqa: F811
    svc, _, _ = env
    _auto(svc)
    ids = [svc.create("p", f"s{i}", state="ready").id for i in range(3)]
    plan_me = svc.create("p", "plan me")
    gate = asyncio.Event
    started = []

    async def go():
        release = gate()

        async def run_ticket(tid):
            started.append(tid)
            await release.wait()
            await asyncio.to_thread(svc.finish, tid, True, summary="done", agent="x")

        d = Dispatcher(svc, run_ticket, max_runs=2, per_role=2)
        assert await d.tick() == 2          # two solvers; the planner waits
        assert d.running(("p", "solver")) == 2 and await d.tick() == 0
        assert d.status()["per_role"] == 2 and len(d.status()["runs"]) == 2
        release.set()
        await asyncio.gather(*d._tasks.values())
        return d

    asyncio.run(go())
    assert set(started) <= set(ids) and len(started) == 2
    assert svc.queue.get(plan_me.id).status == "backlog"


def test_restart_waits_for_the_runs_in_flight(env):  # noqa: F811
    """A restart with wait=run drains: no new run starts, the running one ends, then the server exits."""
    svc, _, _ = env
    _auto(svc)
    a = svc.create("p", "a", priority=5)
    svc.create("p", "b")
    release = asyncio.Event()
    exited: list[float] = []

    async def run_ticket(tid):
        await release.wait()
        await asyncio.to_thread(svc.finish, tid, True, summary="plan\nSTATE: ready", agent="x")

    async def go():
        d = Dispatcher(svc, run_ticket)
        assert await d.tick() == 1
        d.restart_when_idle(lambda: exited.append(time.time()), at_round=False)
        await asyncio.sleep(0.05)
        assert d.draining and not exited          # the run is still going
        assert await d.tick() == 0                # and nothing new starts
        release.set()
        await asyncio.wait_for(d._drain, 10)
        return d

    d = asyncio.run(go())
    assert exited and not d.runs
    assert svc.queue.get(a.id).status == "ready"


def test_cancel_restart_resumes_dispatch(env):  # noqa: F811
    svc, _, _ = env
    _auto(svc)
    svc.create("p", "a")

    async def run_ticket(tid):
        await asyncio.to_thread(svc.finish, tid, True, summary="plan\nSTATE: ready", agent="x")

    async def go():
        d = Dispatcher(svc, run_ticket)
        d.draining = True
        assert await d.tick() == 0
        assert d.cancel_restart()
        assert await d.tick() == 1
        await asyncio.gather(*d._tasks.values())

    asyncio.run(go())


def test_restart_stops_runs_at_their_next_round(env):  # noqa: F811
    """The default restart asks the runs to stop at a round boundary; they end, the server exits."""
    from acai.tasks import interrupt

    svc, _, _ = env
    _auto(svc)
    svc.create("p", "a")
    exited: list[float] = []
    seen: list[bool] = []

    async def run_ticket(tid):
        while not interrupt.requested():          # a tool loop reaching its next round
            await asyncio.sleep(0.01)
        seen.append(True)
        await asyncio.to_thread(svc.release, tid, author="x", reason="restart")

    async def go():
        d = Dispatcher(svc, run_ticket)
        assert await d.tick() == 1
        d.restart_when_idle(lambda: exited.append(time.time()))
        await asyncio.wait_for(d._drain, 10)
        return d

    d = asyncio.run(go())
    assert seen and exited and not d.runs and d.draining
    assert not interrupt.requested()              # cleared once the runs stopped


def test_stop_runs_cancels_a_run_stuck_in_its_round(env):  # noqa: F811
    from acai.tasks import interrupt

    svc, _, _ = env
    _auto(svc)
    svc.create("p", "a")
    cancelled: list[bool] = []

    async def run_ticket(tid):
        try:
            await asyncio.sleep(60)               # a long tool call
        except asyncio.CancelledError:
            cancelled.append(True)
            raise

    async def go():
        d = Dispatcher(svc, run_ticket)
        assert await d.tick() == 1
        assert await d.stop_runs(timeout=0.2) is False
        return d

    d = asyncio.run(go())
    assert cancelled and not d.runs and not interrupt.requested()


def test_cancel_restart_clears_the_stop(env):  # noqa: F811
    from acai.tasks import interrupt

    svc, _, _ = env
    interrupt.request_stop()
    d = Dispatcher(svc, lambda tid: None)
    d.draining = True
    assert d.cancel_restart() and not interrupt.requested()
