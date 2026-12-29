"""Ticket tracker: workflow parsing, claims, transitions, publishing, TODO import."""

from __future__ import annotations

import os
import subprocess
import textwrap

import pytest
import yaml

from acai.orchestrator.projects import Project, ProjectStore
from acai.queue.work import WorkQueue
from acai.tracker import forge, todo, workflow as wfmod
from acai.tracker.service import TrackerError, TrackerService

WF = {
    "name": "t",
    "default_state": "backlog",
    "error_state": "failed",
    "states": {"backlog": {}, "ready": {}, "planning": {}, "in_progress": {},
               "review": {}, "changes_requested": {}, "done": {"terminal": True},
               "failed": {"terminal": True}},
    "roles": {
        "planner": {"runner": "acai", "agent": "planner", "takes": ["backlog"],
                    "working": "planning", "git": "scratch", "next": "ready"},
        "solver": {"runner": "acai", "agent": "coder", "takes": ["ready", "changes_requested"],
                   "working": "in_progress", "git": "branch", "publish": "push",
                   "branch": "agent/{id8}-{slug}", "next": "review"},
        "reviewer": {"runner": "external", "takes": ["review"], "working": "review"},
    },
}


def _git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                          text=True).stdout.strip()


@pytest.fixture
def env(tmp_path):
    forge_repo = tmp_path / "forge.git"
    _git(tmp_path, "init", "--bare", "-b", "main", str(forge_repo))
    seed = tmp_path / "seed"
    _git(tmp_path, "clone", str(forge_repo), str(seed))
    (seed / "README").write_text("hi\n")
    _git(seed, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "init",
         "--allow-empty")
    _git(seed, "add", "README")
    _git(seed, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "readme")
    _git(seed, "push", "-q", "origin", "main")
    proj_path = tmp_path / "proj"
    _git(tmp_path, "clone", "-q", str(forge_repo), str(proj_path))

    projects_dir = tmp_path / "projects"
    store = ProjectStore(str(projects_dir))
    store.save(Project(name="p", path=str(proj_path), source="clone"))
    (projects_dir / "p" / "workflow.yaml").write_text(yaml.safe_dump(WF))
    queue = WorkQueue(f"sqlite:///{tmp_path / 'work.db'}")
    svc = TrackerService(queue, store, str(projects_dir))
    return svc, proj_path, forge_repo


def test_workflow_validation():
    wf = wfmod.parse(WF)
    assert wf.role("solver").next == "review" and wf.error_state == "failed"
    assert wf.owner("review").name == "reviewer" and wf.owner("done") is None
    # working-only states are not targets; the reviewer's working state is its own
    assert wf.working_only("planning") and wf.working_only("in_progress")
    assert not wf.working_only("review")
    assert "planning" not in wf.targets() and "done" in wf.targets()
    assert wf.resolve(wf.role("solver"), "ok") == "review"
    assert wf.resolve(wf.role("solver"), "error") == "failed"
    assert wf.resolve(None, "done") == "done"
    with pytest.raises(wfmod.WorkflowError, match="unknown state"):
        wf.resolve(wf.role("reviewer"), "approve")
    bad = {**WF, "roles": {"x": {"runner": "acai", "agent": "a", "takes": ["nope"]}}}
    with pytest.raises(wfmod.WorkflowError, match="unknown state"):
        wfmod.parse(bad)
    with pytest.raises(wfmod.WorkflowError, match="publish needs git"):
        wfmod.parse({**WF, "roles": {"x": {"runner": "external", "publish": "pr"}}})
    with pytest.raises(wfmod.WorkflowError, match="needs an agent"):
        wfmod.parse({**WF, "roles": {"x": {"runner": "acai"}}})
    # one owner per state
    two = {**WF, "roles": {**WF["roles"], "other": {"runner": "external", "takes": ["ready"]}}}
    with pytest.raises(wfmod.WorkflowError, match="taken by both"):
        wfmod.parse(two)
    steal = {**WF, "roles": {**WF["roles"], "other": {"runner": "external",
                                                      "takes": ["in_progress"]}}}
    with pytest.raises(wfmod.WorkflowError, match="which 'other' takes"):
        wfmod.parse(steal)


def test_legacy_outcomes_load():
    old = {"states": {"a": {}, "b": {}, "work": {}, "stuck": {}},
           "roles": {"r": {"runner": "acai", "agent": "x", "takes": ["a"], "working": "work",
                           "outcomes": {"ok": "b", "error": "stuck"}}}}
    wf = wfmod.parse(old)
    assert wf.role("r").next == "b" and wf.error_state == "stuck"
    assert "outcomes" not in wfmod.dump(wf) and "next: b" in wfmod.dump(wf)


def test_branch_name():
    role = wfmod.parse(WF).role("solver")
    assert wfmod.branch_name(role, "abcdef123456", "Fix: the `vm` crash!") == \
        "agent/abcdef12-fix-the-vm-crash"


def test_claim_priority_and_notes(env):
    svc, _, _ = env
    a = svc.create("p", "low", priority=0)
    b = svc.create("p", "high", priority=5)
    assert a.status == "backlog"
    got = svc.claim("p", "planner", "qwen")
    assert got.id == b.id and got.status == "planning" and got.assigned_to == "qwen"
    assert got.ext["role"] == "planner" and got.ext["claimed_from"] == "backlog"
    # nothing for the solver yet
    assert svc.claim("p", "solver", "qwen") is None
    done = svc.finish(b.id, True, summary="1. do x\n2. test", agent="qwen")
    assert done["state"] == "ready"     # no STATE line: the role's next
    t = svc.queue.get(b.id)
    assert t.status == "ready" and t.assigned_to == "" and "role" not in t.ext
    kinds = [n.kind for n in svc.queue.notes(b.id)]
    assert kinds == ["transition", "transition", "plan", "transition"]
    # the plan reaches the solver's prompt
    claimed = svc.claim("p", "solver", "qwen")
    role = svc.role_of(claimed)
    prompt = svc.run_prompt(claimed, role, "/tmp/x")
    assert "1. do x" in prompt and claimed.ext["branch"] in prompt
    # the agent is told where tickets can go, and how to say it
    assert "- `review` (taken by reviewer)" in prompt and "`STATE: <state>`" in prompt
    assert "- `planning`" not in prompt


def test_claim_specific_task_and_deps(env):
    svc, _, _ = env
    a = svc.create("p", "first")
    b = svc.create("p", "second", depends_on=[a.id])
    with pytest.raises(TrackerError, match="not eligible"):
        svc.claim("p", "planner", "x", task_id=b.id)
    with pytest.raises(TrackerError, match="takes"):
        svc.claim("p", "solver", "x", task_id=a.id)
    assert svc.claim("p", "planner", "x", task_id=a.id).id == a.id
    rel = svc.release(a.id, author="x", reason="later")
    assert rel.status == "backlog"


def test_transition_rules(env):
    svc, _, _ = env
    t = svc.create("p", "t", state="review")
    with pytest.raises(TrackerError, match="not being worked"):
        svc.transition(t.id, outcome="done")
    svc.claim("p", "reviewer", "claude")
    with pytest.raises(TrackerError, match="unknown state"):
        svc.transition(t.id, outcome="approve")
    with pytest.raises(TrackerError, match="only holds tickets"):
        svc.transition(t.id, outcome="in_progress")
    t2 = svc.transition(t.id, outcome="changes_requested", author="claude",
                        comment="add a test", role_name="reviewer")
    assert t2.status == "changes_requested"
    reviews = svc.queue.notes(t.id, kind="review")
    assert reviews[-1].body == "add a test"
    with pytest.raises(TrackerError, match="unknown state"):
        svc.transition(t.id, to="nowhere")


def test_solver_branch_publish(env):
    svc, proj, forge_repo = env
    t = svc.create("p", "Add file", state="ready")
    c = svc.claim("p", "solver", "qwen")
    branch = c.ext["branch"]
    assert c.ext["base"] == "main"
    # what the task clone does: commit on the branch, push it to the project repo
    clone = proj.parent / "clone"
    _git(proj.parent, "clone", "-q", str(proj), str(clone))
    _git(clone, "checkout", "-q", "-b", branch)
    (clone / "new.txt").write_text("x\n")
    _git(clone, "add", "new.txt")
    _git(clone, "-c", "user.name=q", "-c", "user.email=q@q", "commit", "-qm", "add")
    _git(clone, "push", "-q", "origin", branch)
    res = svc.finish(t.id, True, summary="added new.txt", agent="qwen")
    assert res["state"] == "review" and res["pushed"] and res["commits"] == 1
    assert svc.queue.get(t.id).status == "review"
    assert branch in _git(forge_repo, "branch", "--list", branch)


def _commit(repo, name, text, msg):
    (repo / name).write_text(text)
    _git(repo, "add", name)
    _git(repo, "-c", "user.name=q", "-c", "user.email=q@q", "commit", "-qm", msg)


def _published_branch(svc, proj):
    """A solver ticket whose branch (one commit) is already on the forge, then
    claimed again for a rework.  Returns (task, branch, task clone)."""
    t = svc.create("p", "Rework", state="ready")
    branch = svc.claim("p", "solver", "qwen").ext["branch"]
    clone = proj.parent / "clone"
    _git(proj.parent, "clone", "-q", str(proj), str(clone))
    _git(clone, "checkout", "-q", "-b", branch)
    _commit(clone, "new.txt", "x\n", "add")
    _git(clone, "push", "-q", "origin", branch)
    assert svc.finish(t.id, True, agent="qwen")["pushed"]
    svc.transition(t.id, to="changes_requested")
    svc.claim("p", "solver", "qwen")
    return t, branch, clone


def _update_on_forge(forge_repo, branch, name, text):
    """Someone else pushes a commit on *branch* straight to the forge."""
    other = forge_repo.parent / f"other-{name}"
    _git(forge_repo.parent, "clone", "-q", "-b", branch, str(forge_repo), str(other))
    _commit(other, name, text, f"forge edit of {name}")
    _git(other, "push", "-q", "origin", branch)
    return _git(other, "rev-parse", "HEAD")


def test_publish_merges_forge_commits(env):
    svc, proj, forge_repo = env
    t, branch, clone = _published_branch(svc, proj)
    theirs = _update_on_forge(forge_repo, branch, "other.txt", "o\n")
    _commit(clone, "more.txt", "m\n", "rework")            # the rework, local only
    _git(clone, "push", "-q", "origin", branch)
    res = svc.finish(t.id, True, agent="qwen")
    assert res["state"] == "review" and res["pushed"]
    assert res["synced"]["merged"] and not res["synced"]["fast_forward"]
    tip = _git(forge_repo, "rev-parse", branch)
    assert _git(forge_repo, "merge-base", "--is-ancestor", theirs, tip) == ""
    files = _git(forge_repo, "ls-tree", "--name-only", tip).split()
    assert {"new.txt", "more.txt", "other.txt"} <= set(files)
    assert _git(proj, "branch", "--show-current") == "main"   # checkout untouched
    assert any("merged the forge" in n.body for n in svc.queue.notes(t.id, kind="publish"))


def test_publish_forge_only_commits_fast_forward(env):
    svc, proj, forge_repo = env
    t, branch, _ = _published_branch(svc, proj)
    theirs = _update_on_forge(forge_repo, branch, "other.txt", "o\n")
    res = svc.finish(t.id, True, agent="qwen")
    assert res["state"] == "review" and res["synced"]["fast_forward"]
    assert _git(proj, "rev-parse", branch) == theirs == _git(forge_repo, "rev-parse", branch)


def test_publish_conflict_goes_to_error_state(env):
    svc, proj, forge_repo = env
    t, branch, clone = _published_branch(svc, proj)
    theirs = _update_on_forge(forge_repo, branch, "new.txt", "forge\n")
    _commit(clone, "new.txt", "local\n", "rework")
    _git(clone, "push", "-q", "origin", branch)
    local = _git(proj, "rev-parse", branch)
    res = svc.finish(t.id, True, agent="qwen")
    assert res["state"] == "failed" and "new.txt" in res["error"]
    assert svc.queue.get(t.id).status == "failed"
    assert _git(proj, "rev-parse", branch) == local          # nothing changed
    assert _git(forge_repo, "rev-parse", branch) == theirs


def test_solver_without_commits(env):
    svc, _, _ = env
    t = svc.create("p", "Nothing", state="ready")
    svc.claim("p", "solver", "qwen")
    res = svc.finish(t.id, True, summary="nothing to do", agent="qwen")
    assert res["state"] == "failed"     # nothing to publish: the error state
    assert svc.queue.get(t.id).status == "failed"
    assert any("nothing committed" in n.body for n in svc.queue.notes(t.id, kind="comment"))


def test_todo_parse():
    text = textwrap.dedent("""\
        Sema
        ----

        The builtins are declared in builtins.pyi.

        * [ ] First item: details
              continued here
        * [x] Done item
        * [ ] Second item
              - sub a
              - sub b

        # Other
        - [ ] md item
    """)
    items = todo.parse(text)
    assert [(i.section, i.done) for i in items] == [
        ("Sema", False), ("Sema", True), ("Sema", False), ("Other", False)]
    assert items[0].title == "[Sema] First item"
    assert "continued here" in items[0].text
    assert "- sub b" in items[2].text
    assert items[0].context == ["The builtins are declared in builtins.pyi."]
    assert "line 6" in todo.description(items[0], "TODO")


def test_reply_picks_state(env):
    svc, _, _ = env
    t = svc.create("p", "x")
    svc.claim("p", "planner", "qwen")
    res = svc.finish(t.id, True, summary="Already fixed upstream.\n\n**STATE:** `done`",
                     agent="qwen")
    assert res["state"] == "done"
    # an unknown or working-only pick falls back to next, with a note
    for bad in ("nowhere", "in_progress"):
        svc.transition(t.id, to="backlog")
        svc.claim("p", "planner", "qwen")
        res = svc.finish(t.id, True, summary=f"plan\nSTATE: {bad}", agent="qwen")
        assert res["state"] == "ready"
        assert any(f"picked {bad!r}" in n.body for n in svc.queue.notes(t.id, kind="comment"))
    # a failed run goes to the error state whatever it picked
    svc.transition(t.id, to="backlog")
    svc.claim("p", "planner", "qwen")
    assert svc.finish(t.id, False, summary="STATE: ready", error="boom")["state"] == "failed"


# ---------------------------------------------------------------------------
# Workflow library: templates, project selection, the project's own copy
# ---------------------------------------------------------------------------

def test_builtin_templates_are_valid():
    ids = {wf.id for wf in wfmod.list_templates("")}
    assert {"codebase", "simple"} <= ids
    cb = wfmod.load_template("", "codebase")
    assert cb.source == "builtin"
    assert cb.roles["solver"].blueprint == "codebase-solve"
    assert cb.roles["solver"].next == "ci" and cb.error_state == "blocked"
    assert cb.roles["ci"].runner == "software" and cb.roles["ci"].next == "review"
    assert cb.roles["solver"].targets == ["ci", "blocked"]
    # every node of the graph view is placed: the Entry node and the roles
    assert set(cb.layout) == {"entry"} | {f"role:{r}" for r in cb.roles}
    # the solver's blueprint exists in the workflow library
    root = os.path.join(os.path.dirname(wfmod.__file__), os.pardir, "workflows")
    assert os.path.isfile(os.path.join(root, "codebase-solve", "definition.json"))


def test_to_file_round_trip():
    wf = wfmod.load_template("", "codebase")
    again = wfmod.parse(yaml.safe_load(wfmod.dump(wf)))
    keep = lambda d: {k: v for k, v in d.items() if k not in ("id", "source", "path")}
    assert keep(again.to_dict()) == keep(wf.to_dict())


def test_project_selection(env, tmp_path):
    svc, _, _ = env
    # a project with its own workflow.yaml and no selection uses it
    assert svc.workflow("p").id == wfmod.PROJECT
    choices = svc.workflow_choices("p")
    assert choices["used"] == "project" and choices["choices"][0]["id"] == "project"
    # pick the codebase template
    wf = svc.select_workflow("p", "codebase")
    assert wf.id == "codebase" and svc.projects.get("p").workflow == "codebase"
    assert svc.workflow("p").default_state == "backlog"
    with pytest.raises(TrackerError):
        svc.select_workflow("p", "nope")
    # back to its own copy
    assert svc.select_workflow("p", "project").id == "project"


def test_save_project_copy_keeps_original(env):
    svc, _, _ = env
    path = os.path.join(svc.projects_dir, "p", "workflow.yaml")
    hand_written = open(path).read()
    data = svc.workflow("p").to_dict()
    data["states"]["triaged"] = {"description": "seen by someone"}
    data["layout"] = {"state:triaged": {"x": 10, "y": 20}}
    wf = svc.save_project_workflow("p", data)
    assert "triaged" in wf.states and wf.layout["state:triaged"] == {"x": 10.0, "y": 20.0}
    assert open(path + ".orig").read() == hand_written
    assert svc.projects.get("p").workflow == "project"
    with pytest.raises(TrackerError, match="is not a state"):
        svc.save_project_workflow("p", {**data, "default_state": "nowhere"})


def test_project_without_copy_defaults_to_codebase(env):
    svc, proj_path, _ = env
    svc.projects.save(Project(name="q", path=str(proj_path), source="clone"))
    assert svc.workflow("q").id == "codebase"
    t = svc.create("q", "a ticket")
    assert t.status == "backlog"
    with pytest.raises(TrackerError, match="no workflow of its own"):
        svc.select_workflow("q", "project")


def test_workspace_templates(tmp_path):
    ws = str(tmp_path)
    data = wfmod.load_template(ws, "simple").to_dict()
    data["description"] = "mine"
    saved = wfmod.save_template(ws, "simple", data)
    assert saved.source == "workspace" and saved.description == "mine"
    wfmod.save_template(ws, "my-flow", data)
    assert {"simple", "my-flow", "codebase"} <= {w.id for w in wfmod.list_templates(ws)}
    with pytest.raises(wfmod.WorkflowError, match="bad workflow id"):
        wfmod.save_template(ws, "../x", data)
    with pytest.raises(wfmod.WorkflowError, match="bad workflow id"):
        wfmod.save_template(ws, "project", data)
    wfmod.delete_template(ws, "simple")
    assert wfmod.load_template(ws, "simple").source == "builtin"
    with pytest.raises(wfmod.WorkflowError, match="built-ins stay"):
        wfmod.delete_template(ws, "codebase")


def test_checks_and_picked_outcome(env):
    svc, proj_path, _ = env
    wf = svc.workflow("p")
    solver = wf.roles["solver"]
    assert svc.checks_of("p", solver) == ""
    proj = svc.projects.get("p")
    proj.checks = "make test"
    svc.projects.save(proj)
    assert svc.checks_of("p", solver) == "make test"
    t = svc.create("p", "x", state="backlog")
    svc.claim("p", "planner", "qwen", task_id=t.id)
    assert "make test" not in svc.run_prompt(svc.queue.get(t.id), wf.roles["planner"], "")
    # a run graph picks an outcome of the role (ignored when the role lacks it)
    res = svc.finish(t.id, True, summary="did it", agent="qwen", state="error",
                     note="checks output")
    assert res["state"] == "failed" and svc.queue.get(t.id).status == "failed"
    assert any(n.body == "checks output" for n in svc.queue.notes(t.id))


def test_sync_prs_and_archive(env, monkeypatch):
    svc, _, _ = env
    a = svc.create("p", "with open PR")
    b = svc.create("p", "merged by branch")
    c = svc.create("p", "no PR")
    svc.queue.merge_ext(a.id, branch="agent/a", pr_number=7, pr_url="u7", pr_state="OPEN")
    svc.queue.merge_ext(b.id, branch="agent/b")
    prs = [{"number": 9, "url": "u9", "state": "MERGED", "headRefName": "agent/b"},
           {"number": 7, "url": "u7", "state": "OPEN", "headRefName": "agent/a"}]
    calls = []
    monkeypatch.setattr(forge, "list_prs", lambda repo: calls.append(repo) or prs)
    assert svc.sync_prs("p") == {"changed": 1, "prs": 2}
    ext_b = svc.queue.get(b.id).ext
    assert ext_b["pr_state"] == "MERGED" and ext_b["pr_number"] == 9 and ext_b["pr_url"] == "u9"
    assert "pr_state" not in (svc.queue.get(c.id).ext or {})
    # within a minute the forge is not asked again, unless max_age=0
    assert svc.sync_prs("p")["skipped"] and len(calls) == 1
    prs[1]["state"] = "MERGED"
    assert svc.sync_prs("p", max_age=0)["changed"] == 1 and len(calls) == 2

    assert sorted(svc.archive_merged("p")) == sorted([a.id, b.id])
    assert svc.queue.get(a.id).ext["archived"] is True
    assert svc.archive_merged("p") == []
    svc.set_archived(a.id, False)
    assert "archived" not in svc.queue.get(a.id).ext
    svc.set_archived(c.id)
    assert svc.queue.get(c.id).ext["archived"] is True


def test_terminal_state_runs_hooks_once(env):
    import threading
    svc, _, _ = env
    t = svc.create("p", "finish me")
    seen, fired = [], threading.Event()
    svc.on_terminal.append(lambda task: (seen.append((task.id, task.status)), fired.set()))
    svc.transition(t.id, to="review")
    assert not fired.wait(0.2)
    svc.transition(t.id, to="done")
    assert fired.wait(5) and seen == [(t.id, "done")]
    fired.clear()
    svc.transition(t.id, to="failed")   # terminal → terminal: nothing new to clean
    assert not fired.wait(0.2) and len(seen) == 1
    assert [x.id for x in svc.terminal_tasks("p")] == [t.id]


def test_hard_clean_removes_clones_and_checkpoint(tmp_path):
    from acai.tracker import cleanup
    repo = tmp_path / "proj"
    repo.mkdir()
    clones = tmp_path / ".task-clones"
    for name in ("task-abcdef12-solver", "task-abcdef12-reviewer", "task-99999999-solver"):
        (clones / name / "src").mkdir(parents=True)

    class Chat:
        cleared = []
        def load_checkpoint(self, conv): return {} if conv == "ephemeral-task-abcdef123456" else None
        def clear_checkpoint(self, conv): self.cleared.append(conv)

    chat = Chat()
    removed = cleanup.hard_clean("abcdef123456", str(repo), chat)
    assert sorted(os.path.basename(p) for p in removed["clones"]) == \
        ["task-abcdef12-reviewer", "task-abcdef12-solver"]
    assert not removed["container"] and chat.cleared == ["ephemeral-task-abcdef123456"]
    assert os.listdir(clones) == ["task-99999999-solver"]
    assert cleanup.hard_clean("abcdef123456", str(repo)) == {"clones": [], "container": ""}


def test_hand_move_into_working_state_refused(env):
    svc, _, _ = env
    t = svc.create("p", "Replan", state="failed")
    with pytest.raises(TrackerError, match="move it to 'backlog'") as exc:
        svc.transition(t.id, to="planning", author="ui")
    assert exc.value.status == 409 and svc.queue.get(t.id).status == "failed"
    assert svc.transition(t.id, to="backlog", author="ui").status == "backlog"


def test_ticket_conversations_route(env, tmp_path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from acai.orchestrator.chat import ChatStore
    from acai.orchestrator.routes.tracker import create_tracker_router

    svc, _, _ = env
    chat = ChatStore(str(tmp_path / "ws"))
    t = svc.create("p", "Runs", state="ready")
    svc.claim("p", "solver", "qwen")
    # a run saved before run metadata existed: role from the claim note
    chat.save_task_conversation("p", t.id, [{"role": "user", "content": "go"},
                                             {"role": "tool_call", "name": "x", "content": "{}"}])
    chat.save_task_conversation("p", t.id, [{"role": "user", "content": "again"}],
                                meta={"role": "solver", "agent": "coder", "end_state": "review"})
    app = FastAPI()
    app.include_router(create_tracker_router(svc, lambda x: {"id": x.id}, chat))
    runs = TestClient(app).get(f"/tracker/tasks/{t.id}/conversations").json()
    assert runs["live"] is None
    first, second = runs["runs"]
    assert first["run"] == 1 and first["role"] == "solver" and first["inferred"]
    assert first["claimed_by"] == "qwen" and first["tool_calls"] == 1 and first["messages"] == 2
    assert second == {"run": 2, "messages": 1, "tool_calls": 0, "role": "solver",
                      "agent": "coder", "end_state": "review"}


def test_ticket_conversations_skip_external_claims(env, tmp_path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from acai.orchestrator.chat import ChatStore
    from acai.orchestrator.routes.tracker import create_tracker_router

    svc, _, _ = env
    chat = ChatStore(str(tmp_path / "ws"))
    t = svc.create("p", "Runs", state="ready")
    svc.claim("p", "solver", "qwen")
    svc.transition(t.id, to="review")
    svc.claim("p", "reviewer", "claude")     # external: its session is not saved here
    chat.save_task_conversation("p", t.id, [{"role": "user", "content": "go"}])
    app = FastAPI()
    app.include_router(create_tracker_router(svc, lambda x: {"id": x.id}, chat))
    (run,) = TestClient(app).get(f"/tracker/tasks/{t.id}/conversations").json()["runs"]
    assert run["role"] == "solver" and run["claimed_by"] == "qwen"


def test_claim_clears_last_error(env):
    svc, _, _ = env
    t = svc.create("p", "Flaky", state="ready")
    svc.queue.update(t.id, error_log="RuntimeError: boom")
    c = svc.claim("p", "solver", "qwen")
    assert c.error_log == ""


# ---------------------------------------------------------------------------
# Splitting a ticket into parts; a solver giving a ticket back
# ---------------------------------------------------------------------------

WF_SPLIT = {
    **WF,
    "states": {**WF["states"], "split": {}},
    "roles": {
        **WF["roles"],
        "planner": {**WF["roles"]["planner"], "targets": ["ready", "split", "failed"]},
        "solver": {**WF["roles"]["solver"], "give_up": "backlog",
                   "targets": ["review", "backlog", "failed"]},
        "parts": {"runner": "software", "action": "children", "takes": ["split"],
                  "next": "done"},
    },
}

SPLIT_REPLY = """Shared plan: own the types in the module being analysed.

**PART 1: Audit node ownership**
Add GCObject::audit_ownership and a test.

PART 2: Copy foreign types under the module
Use owned() at the sites listed above.

PART (parallel): Docs for ownership
docs/sema.rst

STATE: split
"""


def test_split_parts():
    from acai.tracker.service import split_parts
    pre, parts = split_parts(SPLIT_REPLY)
    assert pre.startswith("Shared plan")
    assert [p["title"] for p in parts] == ["Audit node ownership",
                                           "Copy foreign types under the module",
                                           "Docs for ownership"]
    assert [p["after_previous"] for p in parts] == [True, True, False]
    assert parts[1]["body"] == "Use owned() at the sites listed above."
    assert "STATE" not in parts[2]["body"]
    assert split_parts("no parts here")[1] == []


def _use(svc, wf):
    (os.path.join(svc.projects_dir, "p", "workflow.yaml"))
    with open(os.path.join(svc.projects_dir, "p", "workflow.yaml"), "w") as f:
        f.write(yaml.safe_dump(wf))


def test_split_parts_ignores_the_draft():
    from acai.tracker.service import split_parts
    reply = ("Thinking: 2 parts?\n"
             "PART 1: the runner\n"
             "PART 2: the json report\n"
             "Wait, part 2 needs part 1.\n\n"
             "## Shared design\nbig design\n\n"
             "PART: `lython tests` runner\n\nbuild the runner\n\n"
             "PART (needs the part before): the `--json` report\n\nthe report\n"
             "STATE: split\n")
    pre, parts = split_parts(reply)
    assert [p["title"] for p in parts] == ["`lython tests` runner", "the `--json` report"]
    assert [p["body"] for p in parts] == ["build the runner", "the report"]
    assert all(p["after_previous"] for p in parts)
    assert "big design" in pre and "Wait" in pre
    _, parts = split_parts("PART (parallel): a\nx\nPART (independent): b\ny\n")
    assert [p["after_previous"] for p in parts] == [False, False]


def test_planner_splits_and_parent_closes(env):
    from acai.tracker.software import SoftwareRoles
    svc, _, _ = env
    _use(svc, WF_SPLIT)
    t = svc.create("p", "[Sema] Types point into another module", priority=8, labels=["sema"])
    svc.claim("p", "planner", "qwen")
    prompt = svc.run_prompt(svc.queue.get(t.id), svc.workflow("p").role("planner"), "")
    assert "PART: <short title>" in prompt and "STATE: split" in prompt
    res = svc.finish(t.id, True, summary=SPLIT_REPLY, agent="qwen")
    assert res["state"] == "split"
    kids = svc.children(t.id)
    assert [k.title for k in kids] == ["[Sema] Audit node ownership",
                                       "[Sema] Copy foreign types under the module",
                                       "[Sema] Docs for ownership"]
    assert all(k.status == "ready" and k.priority == 8 and "split" in k.ext["labels"]
               for k in kids)
    assert kids[1].depends_on == kids[0].id and not kids[2].depends_on
    assert any(n.kind == "plan" and n.body.startswith("Shared plan")
               for n in svc.queue.notes(kids[0].id))
    # part 2 waits for part 1; part 3 does not
    first = svc.claim("p", "solver", "qwen")
    second = svc.claim("p", "solver", "qwen")
    assert {first.id, second.id} == {kids[0].id, kids[2].id}
    assert svc.claim("p", "solver", "qwen") is None
    roles = SoftwareRoles(svc, poll=0)
    roles.tick()
    assert svc.queue.get(t.id).status == "split"
    # part 1 merged, part 3 done with nothing to merge: part 2 may start
    svc.queue.merge_ext(kids[0].id, pr_url="u", pr_state="MERGED")
    svc.transition(kids[0].id, to="done")
    svc.transition(kids[2].id, to="done")
    assert svc.claim("p", "solver", "qwen").id == kids[1].id
    roles.tick()
    assert svc.queue.get(t.id).status == "split"
    svc.transition(kids[1].id, to="done")
    roles.tick()
    assert svc.queue.get(t.id).status == "done"


def test_split_without_parts_falls_back(env):
    svc, _, _ = env
    _use(svc, WF_SPLIT)
    t = svc.create("p", "x")
    svc.claim("p", "planner", "qwen")
    res = svc.finish(t.id, True, summary="Too big.\nPART: only one\nSTATE: split")
    assert res["state"] == "ready" and not svc.children(t.id)


def test_solver_gives_up_once(env):
    svc, _, _ = env
    _use(svc, WF_SPLIT)
    t = svc.create("p", "x", state="ready")
    svc.claim("p", "solver", "qwen")
    prompt = svc.run_prompt(svc.queue.get(t.id), svc.workflow("p").role("solver"), "")
    assert "pick `backlog`" in prompt
    # a failed run (cap, context) goes back to the planner the first time
    assert svc.finish(t.id, False, error="context too long")["state"] == "backlog"
    svc.transition(t.id, to="ready")
    svc.claim("p", "solver", "qwen")
    assert svc.finish(t.id, False, error="again")["state"] == "failed"
    # a solver picking the error state is sent to re-plan first, then to a person
    u = svc.create("p", "y", state="ready")
    svc.claim("p", "solver", "qwen")
    assert svc.finish(u.id, True, summary="half done\nSTATE: failed")["state"] == "backlog"
    svc.transition(u.id, to="ready")
    svc.claim("p", "solver", "qwen")
    assert svc.finish(u.id, True, summary="still\nSTATE: backlog")["state"] == "failed"
