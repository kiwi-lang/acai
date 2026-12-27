"""Ticket tracker: workflow parsing, claims, transitions, publishing, TODO import."""

from __future__ import annotations

import os
import subprocess
import textwrap

import pytest
import yaml

from acai.orchestrator.projects import Project, ProjectStore
from acai.queue.work import WorkQueue
from acai.tracker import todo, workflow as wfmod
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
    assert cb.roles["solver"].next == "review" and cb.error_state == "blocked"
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
