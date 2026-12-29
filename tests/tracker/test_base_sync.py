"""Base sync: open PR branches nobody works on are kept up to date with the
base branch; a conflict goes to the solver early; a reused task clone takes
the project's newer copy of its branch before a run."""

import subprocess

from acai.tracker import branchwork, forge
from acai.tracker.software import SoftwareRoles
from tests.tracker.test_software import _repo_pair
from tests.tracker.test_tracker import WF, _use, env  # noqa: F401  (fixture)

WF_SYNC = {
    **WF,
    "states": {**WF["states"], "ci": {}, "reviewing": {}},
    "roles": {
        **WF["roles"],
        # as lython: a ticket being reviewed is in its own state
        "reviewer": {**WF["roles"]["reviewer"], "working": "reviewing"},
        "solver": {**WF["roles"]["solver"], "publish": "pr", "next": "ci"},
        "ci": {"runner": "software", "action": "ci", "takes": ["ci"], "working": "ci",
               "next": "review", "fail": "changes_requested"},
        "conflicts": {"runner": "software", "action": "conflicts", "takes": ["done"],
                      "working": "done", "fail": "changes_requested"},
    },
}


def _g(cwd, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd,
                          check=True, capture_output=True, text=True).stdout.strip()


def _ok(cwd, *args) -> bool:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True).returncode == 0


def _ticket(svc, proj, name, state, path, text):
    """A ticket in *state* whose open PR branch *name* writes *text* to *path*."""
    _g(proj, "checkout", "-q", "-b", name, "main")
    (proj / path).write_text(text)
    _g(proj, "add", path)
    _g(proj, "commit", "-qm", f"work on {name}")
    _g(proj, "push", "-q", "origin", name)
    _g(proj, "checkout", "-q", "main")
    t = svc.create("p", name, state=state)
    svc.queue.merge_ext(t.id, branch=name, pr_state="OPEN", pr_url=f"https://x/{name}")
    return t


def _main_moves(tmp_path, forge_repo, path, text):
    other = tmp_path / "other"
    if not other.exists():
        _g(tmp_path, "clone", "-q", str(forge_repo), str(other))
    _g(other, "pull", "-q", "origin", "main")
    (other / path).write_text(text)
    _g(other, "add", path)
    _g(other, "commit", "-qm", f"main changes {path}")
    _g(other, "push", "-q", "origin", "main")


def test_base_sync(env, tmp_path, monkeypatch):
    svc, proj, forge_repo = env
    _use(svc, WF_SYNC)
    monkeypatch.setattr(forge, "list_prs", lambda repo, limit=500: [])
    clean = _ticket(svc, proj, "agent/clean", "review", "b.txt", "b\n")
    clash = _ticket(svc, proj, "agent/clash", "done", "README", "branch side\n")
    busy = _ticket(svc, proj, "agent/busy", "in_progress", "c.txt", "c\n")
    _main_moves(tmp_path, forge_repo, "README", "main side\n")

    moves = SoftwareRoles(svc, poll=0).sync_bases()
    by_task = {m["task"]: m for m in moves}
    # clean: merged, pushed, back through the CI gate before the review
    assert by_task[clean.id]["to"] == "ci" and svc.queue.get(clean.id).status == "ci"
    assert _ok(forge_repo, "merge-base", "--is-ancestor", "main", "agent/clean")
    assert any("base sync" in n.body for n in svc.queue.notes(clean.id))
    # clash: README conflicts, to the solver now (not after the review)
    assert svc.queue.get(clash.id).status == "changes_requested"
    assert by_task[clash.id]["conflict"] == ["README"]
    # busy: a solver is on it, left alone
    assert busy.id not in by_task
    assert not _ok(forge_repo, "merge-base", "--is-ancestor", "main", "agent/busy")
    # nothing new on main: nothing to do
    svc.transition(clean.id, to="review")
    assert SoftwareRoles(svc, poll=0).sync_bases() == []


def test_sync_runs_on_its_timer(env, monkeypatch):
    svc, _, _ = env
    roles = SoftwareRoles(svc, poll=0, sync_every=3600)
    calls = []
    monkeypatch.setattr(roles, "sync_bases", lambda: calls.append(1) or [])
    roles.tick()
    roles.tick()
    assert calls == [1]


def test_reused_clone_takes_the_projects_newer_branch(tmp_path):
    origin, clone = _repo_pair(tmp_path)
    (clone / "w.txt").write_text("run 1\n")
    _g(clone, "add", "w.txt")
    _g(clone, "commit", "-qm", "run 1")
    _g(clone, "push", "-q", "origin", "ticket")
    # between runs ACAI merged the base into the project's copy of the branch
    _g(origin, "checkout", "-q", "ticket")
    (origin / "s.txt").write_text("from the sync\n")
    _g(origin, "add", "s.txt")
    _g(origin, "commit", "-qm", "base sync")
    _g(origin, "checkout", "-q", "main")
    res = branchwork.merge_base(str(clone), "main")
    assert res["synced"] and not res["error"] and (clone / "s.txt").exists()
    # the run's push is a fast-forward again
    (clone / "w.txt").write_text("run 2\n")
    assert branchwork.commit_work(str(clone), "run 2")["commit"]
    _g(clone, "push", "-q", "origin", "HEAD")
