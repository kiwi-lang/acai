"""Role targets, software roles (CI gate, conflict watch) and ACAI's own git on ticket branches."""

from __future__ import annotations

import subprocess
import time

import pytest
import yaml

from acai.tracker import branchwork, forge, software, workflow as wfmod
from acai.tracker.service import TrackerError
from tests.tracker.test_tracker import WF, _git, env  # noqa: F401  (fixture)

GATED = {
    **WF,
    "states": {**WF["states"], "ci": {}},
    "roles": {
        **WF["roles"],
        "planner": {**WF["roles"]["planner"], "targets": ["ready", "failed"]},
        "solver": {**WF["roles"]["solver"], "next": "ci", "targets": ["ci"]},
        "reviewer": {**WF["roles"]["reviewer"], "targets": ["done", "changes_requested"]},
        "ci": {"runner": "software", "action": "ci", "takes": ["ci"], "next": "review",
               "fail": "changes_requested"},
        "conflicts": {"runner": "software", "action": "conflicts", "takes": ["done"],
                      "fail": "changes_requested"},
    },
}


@pytest.fixture
def gated(env):  # noqa: F811
    svc, proj, forge_repo = env
    (svc.projects_dir and __import__("pathlib").Path(svc.projects_dir) / "p" /
     "workflow.yaml").write_text(yaml.safe_dump(GATED))
    p = svc.projects.get("p")
    p.auto_run = True
    svc.projects.save(p)
    return svc, proj, forge_repo


def test_targets_and_software_roles_parse():
    wf = wfmod.parse(GATED)
    assert sorted(wf.targets_for(wf.role("solver"))) == ["ci", "failed"]   # + the error state
    assert wf.role("ci").working == "ci" and wf.role("ci").git == "none"
    assert not wf.working_only("ci")
    with pytest.raises(wfmod.WorkflowError, match="needs an action"):
        wfmod.parse({**WF, "roles": {"x": {"runner": "software", "takes": ["review"]}}})
    with pytest.raises(wfmod.WorkflowError, match="action is for runner: software"):
        wfmod.parse({**WF, "roles": {"x": {"runner": "external", "action": "ci"}}})
    with pytest.raises(wfmod.WorkflowError, match="unknown state"):
        wfmod.parse({**WF, "roles": {"x": {"runner": "external", "targets": ["nope"]}}})
    again = wfmod.parse(yaml.safe_load(wfmod.dump(wf)))
    assert again.role("solver").targets == ["ci"] and again.role("ci").fail == "changes_requested"


def test_finish_refuses_a_state_the_role_may_not_pick(gated):
    svc, _, _ = gated
    t = svc.create("p", "x")
    svc.claim("p", "planner", "qwen")
    # the planner may not approve its own ticket: next (ready) instead, with a note
    res = svc.finish(t.id, True, summary="done already\nSTATE: done", agent="qwen")
    assert res["state"] == "ready"
    assert any("may only pick" in n.body for n in svc.queue.notes(t.id, kind="comment"))
    # an outside role finishing through the API is refused outright
    svc.transition(t.id, to="review")
    svc.claim("p", "reviewer", "claude")
    with pytest.raises(TrackerError, match="may not send"):
        svc.transition(t.id, outcome="ready", role_name="reviewer")
    assert svc.transition(t.id, outcome="done", role_name="reviewer").status == "done"
    with pytest.raises(TrackerError, match="nobody claims"):
        svc.claim("p", "ci", "someone")
    prompt = svc.run_prompt(svc.queue.get(t.id), wfmod.parse(GATED).role("solver"), "/x")
    assert "`ci`" in prompt and "`done`" not in prompt


def _pr(**kw):
    base = {"number": 5, "state": "OPEN", "headRefOid": "abc123", "mergeable": "MERGEABLE",
            "baseRefName": "main", "checks": []}
    return {**base, **kw}


def test_ci_gate(gated, monkeypatch):
    svc, _, _ = gated
    t = svc.create("p", "x")
    svc.queue.merge_ext(t.id, branch="agent/x")
    svc.transition(t.id, to="ci")
    roles = software.SoftwareRoles(svc, poll=0)
    pr = {"v": _pr(checks=[{"name": "tests", "status": "IN_PROGRESS", "conclusion": ""}])}
    monkeypatch.setattr(forge, "pr_status", lambda repo, branch: pr["v"])
    monkeypatch.setattr(forge, "git", lambda *a, **k: "")
    monkeypatch.setattr(forge, "failed_log", lambda repo, url: "error: boom at a.cpp:3")
    assert roles.tick() == [] and svc.queue.get(t.id).status == "ci"       # still running
    pr["v"] = _pr(checks=[{"name": "tests", "status": "COMPLETED", "conclusion": "FAILURE",
                           "url": "https://x/actions/runs/1/job/2"},
                          {"name": "build", "status": "COMPLETED", "conclusion": "SUCCESS"}])
    moves = roles.tick()
    assert moves and moves[0]["to"] == "changes_requested"
    note = [n.body for n in svc.queue.notes(t.id, kind="comment")][-1]
    assert "CI failed on abc123" in note and "boom at a.cpp:3" in note
    # green after the fix: on to the reviewer
    svc.transition(t.id, to="ci")
    pr["v"] = _pr(checks=[{"name": "tests", "status": "COMPLETED", "conclusion": "SUCCESS"},
                          {"name": "pages", "status": "COMPLETED", "conclusion": "SKIPPED"}])
    assert roles.tick()[0]["to"] == "review"
    # no checks at all: wait a while, then hand on
    svc.transition(t.id, to="ci")
    pr["v"] = _pr(checks=[])
    assert roles.tick() == []
    monkeypatch.setattr(software, "NO_CHECKS_AFTER", -1)
    assert roles.tick()[0]["to"] == "review"


def test_conflict_watch(gated, monkeypatch):
    svc, _, _ = gated
    t = svc.create("p", "x")
    svc.queue.merge_ext(t.id, branch="agent/x", pr_state="OPEN", pr_number=5)
    svc.transition(t.id, to="done")
    roles = software.SoftwareRoles(svc, poll=0)
    monkeypatch.setattr(svc, "sync_prs", lambda project, **k: {})
    state = {"m": "MERGEABLE"}
    monkeypatch.setattr(forge, "pr_status", lambda repo, branch: _pr(mergeable=state["m"]))
    monkeypatch.setattr(forge, "conflicting_files", lambda repo, base, branch: ["src/a.cpp"])
    assert roles.tick() == []
    state["m"] = "CONFLICTING"
    assert roles.tick()[0]["to"] == "changes_requested"
    assert "src/a.cpp" in [n.body for n in svc.queue.notes(t.id, kind="comment")][-1]


# ---------------------------------------------------------------------------
# branchwork: ACAI merges the base in and commits

def _repo_pair(tmp_path):
    origin = tmp_path / "origin"
    origin.mkdir()
    _git(origin, "init", "-q", "-b", "main")
    for k, v in (("user.name", "t"), ("user.email", "t@t")):
        _git(origin, "config", k, v)
    (origin / "a.txt").write_text("one\ntwo\n")
    _git(origin, "add", "a.txt")
    _git(origin, "commit", "-qm", "init")
    clone = tmp_path / "clone"
    _git(tmp_path, "clone", "-q", str(origin), str(clone))
    for k, v in (("user.name", "t"), ("user.email", "t@t")):
        _git(clone, "config", k, v)
    _git(clone, "checkout", "-qb", "ticket")
    return origin, clone


def test_merge_base_clean_and_commit(tmp_path):
    origin, clone = _repo_pair(tmp_path)
    (origin / "b.txt").write_text("new on main\n")
    _git(origin, "add", "b.txt")
    _git(origin, "commit", "-qm", "main moved")
    assert branchwork.merge_base(str(clone), "main")["merged"]
    assert (clone / "b.txt").exists()
    assert branchwork.merge_base(str(clone), "main") == {"merged": False, "conflicts": [],
                                                          "error": ""}
    (clone / "c.txt").write_text("work\n")
    msg = branchwork.commit_message("Fix it", "Did X.\n\nSTATE: review", "t1")
    assert "STATE" not in msg and msg.startswith("Fix it\n\nDid X.") and msg.endswith("Ticket: t1")
    done = branchwork.commit_work(str(clone), msg)
    assert done["commit"] and not done["error"]
    assert _git(clone, "log", "-1", "--format=%s") == "Fix it"
    assert branchwork.commit_work(str(clone), msg) == {"commit": "", "error": ""}


def test_merge_conflict_left_for_the_agent(tmp_path):
    origin, clone = _repo_pair(tmp_path)
    (origin / "a.txt").write_text("one\nTWO main\n")
    _git(origin, "commit", "-qam", "main edit")
    (clone / "a.txt").write_text("one\ntwo branch\n")
    _git(clone, "commit", "-qam", "branch edit")
    res = branchwork.merge_base(str(clone), "main")
    assert res["conflicts"] == ["a.txt"] and branchwork.merging(str(clone))
    # markers left: no commit
    assert "conflict markers" in branchwork.commit_work(str(clone), "m")["error"]
    # a second run finds the merge in progress and says so again
    assert branchwork.merge_base(str(clone), "main")["conflicts"] == ["a.txt"]
    (clone / "a.txt").write_text("one\nTWO main and branch\n")
    done = branchwork.commit_work(str(clone), "resolve")
    assert done["commit"] and not branchwork.merging(str(clone))
    parents = _git(clone, "log", "-1", "--format=%P").split()
    assert len(parents) == 2


def test_merge_base_commits_leftover_work_first(tmp_path):
    origin, clone = _repo_pair(tmp_path)
    (origin / "a.txt").write_text("one\ntwo\nthree\n")
    _git(origin, "commit", "-qam", "main edit")
    (clone / "a.txt").write_text("ONE\ntwo\n")          # left uncommitted by a killed run
    res = branchwork.merge_base(str(clone), "main")
    assert res["merged"] and res["wip"] and not res["error"]
    assert (clone / "a.txt").read_text() == "ONE\ntwo\nthree\n"


def test_merge_base_commits_leftover_work_when_base_did_not_move(tmp_path):
    origin, clone = _repo_pair(tmp_path)
    (clone / "a.txt").write_text("ONE\ntwo\n")          # left uncommitted by a killed run
    (clone / "new.txt").write_text("new\n")
    res = branchwork.merge_base(str(clone), "main")
    assert not res["merged"] and res["wip"] and not res["error"]
    assert _git(clone, "status", "--porcelain") == ""
    assert _git(clone, "log", "-1", "--format=%s") == \
        "Work left by an interrupted run (committed by ACAI)"
    # a clean tree: nothing to commit, no wip key
    assert branchwork.merge_base(str(clone), "main") == {"merged": False, "conflicts": [],
                                                          "error": ""}
