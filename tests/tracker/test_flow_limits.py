"""Work-in-progress cap, review return cap and the dispatcher's LLM check (2026-12-30:
lython had 12 tickets open for 4 solvers, PRs at their 4th review round, and 488
empty claim/release runs while the LLM was down)."""

from __future__ import annotations

import asyncio

import pytest
import yaml

from acai.tracker import workflow as wfmod
from acai.tracker.dispatch import Dispatcher
from tests.tracker.test_tracker import WF, env  # noqa: F401  (fixture)


def _wf(tmp_path, **roles):
    wf = {**WF, "roles": {**WF["roles"]}}
    for name, extra in roles.items():
        wf["roles"][name] = {**wf["roles"][name], **extra}
    (tmp_path / "projects" / "p" / "workflow.yaml").write_text(yaml.safe_dump(wf))


def test_wip_and_returns_validated():
    bad = {**WF, "roles": {**WF["roles"], "solver": {**WF["roles"]["solver"], "wip": 2}}}
    with pytest.raises(wfmod.WorkflowError, match="wip needs"):
        wfmod.parse(bad)
    bad = {**WF, "roles": {**WF["roles"], "reviewer": {**WF["roles"]["reviewer"],
                                                        "max_returns": 2}}}
    with pytest.raises(wfmod.WorkflowError, match="max_returns needs"):
        wfmod.parse(bad)
    ok = {**WF, "roles": {**WF["roles"], "solver": {**WF["roles"]["solver"], "wip": 2,
                                                    "wip_new": "ready",
                                                    "wip_open": ["review", "changes_requested"]}}}
    wf = wfmod.parse(ok)
    assert wf.role("solver").wip_new == ["ready"]
    assert wf.to_file()["roles"]["solver"]["wip"] == 2


def test_wip_cap_takes_reworks_but_no_new_work(env, tmp_path):  # noqa: F811
    svc, _, _ = env
    _wf(tmp_path, solver={"wip": 2, "wip_new": ["ready"],
                          "wip_open": ["in_progress", "review", "changes_requested"]})
    new = [svc.create("p", f"new{i}") for i in range(2)]
    open_ = [svc.create("p", f"open{i}") for i in range(2)]
    for t in new:
        svc.transition(t.id, to="ready")
    svc.transition(open_[0].id, to="review")
    svc.transition(open_[1].id, to="review")
    assert svc.claim("p", "solver", "x") is None          # 2 open: no new ticket
    svc.transition(open_[1].id, to="changes_requested")
    got = svc.claim("p", "solver", "x")                    # a rework is still taken
    assert got.id == open_[1].id
    svc.transition(open_[0].id, to="done")
    svc.transition(open_[1].id, to="done")
    assert svc.claim("p", "solver", "x").id in {t.id for t in new}   # room again
    # a claim by id is the maintainer's choice: never capped
    svc.transition(open_[0].id, to="review")
    svc.transition(open_[1].id, to="review")
    other = next(t for t in new if svc.queue.get(t.id).status == "ready")
    assert svc.claim("p", "solver", "x", task_id=other.id).id == other.id


def test_reviewer_escalates_after_max_returns(env, tmp_path):  # noqa: F811
    svc, _, _ = env
    _wf(tmp_path, reviewer={"working": "reviewing", "max_returns": 2,
                            "returns": "changes_requested",
                            "targets": ["done", "changes_requested", "failed"]})
    wf = yaml.safe_load((tmp_path / "projects" / "p" / "workflow.yaml").read_text())
    wf["states"]["reviewing"] = {}
    (tmp_path / "projects" / "p" / "workflow.yaml").write_text(yaml.safe_dump(wf))
    t = svc.create("p", "hard one")
    for i in range(3):
        svc.transition(t.id, to="review")
        svc.claim("p", "reviewer", "claude:reviewer")
        svc.transition(t.id, outcome="changes_requested", author="claude:reviewer",
                       comment=f"round {i + 1}")
    after = svc.queue.get(t.id)
    assert after.status == "failed"                       # the 3rd return escalates
    bodies = [n.body for n in svc.queue.notes(t.id)]
    assert any("sent this ticket back 3 times (cap 2)" in b for b in bodies)
    assert any(b == "round 3" or b.startswith("round 3\n") for b in bodies)


def test_no_claims_while_the_llm_is_down(env):  # noqa: F811
    svc, _, _ = env
    p = svc.projects.get("p")
    p.auto_run = True
    svc.projects.save(p)
    a = svc.create("p", "a")
    before = len(svc.queue.notes(a.id))
    state = {"why": "qwen: ConnectionError"}

    async def run_ticket(tid):
        await asyncio.to_thread(svc.finish, tid, True, summary="plan\nSTATE: ready", agent="x")

    async def go():
        d = Dispatcher(svc, run_ticket, llm_ready=lambda: state["why"])
        assert await d.tick() == 0 and d.status()["llm_down"] == "qwen: ConnectionError"
        assert svc.queue.get(a.id).status == "backlog"     # not claimed, no notes
        assert len(svc.queue.notes(a.id)) == before        # no claim / release notes
        state["why"] = ""
        assert await d.tick() == 1
        await asyncio.gather(*d._tasks.values())

    asyncio.run(go())
    assert svc.queue.get(a.id).status == "ready"
