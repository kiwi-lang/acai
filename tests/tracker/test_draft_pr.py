"""``publish: draft_pr``: the PR stays a draft until the review approves the
ticket, and becomes a draft again when an approved ticket comes back."""

import copy

import yaml

from acai.tracker import forge
from tests.tracker.test_tracker import WF, env  # noqa: F401  (fixture)


def _draft_workflow(svc):
    wf = copy.deepcopy(WF)
    wf["roles"]["solver"]["publish"] = "draft_pr"
    path = svc.projects_dir + "/p/workflow.yaml"
    with open(path, "w") as fh:
        fh.write(yaml.safe_dump(wf))


def _fake_forge(monkeypatch, pr):
    calls = []
    monkeypatch.setattr(forge, "branch_exists", lambda repo, b: True)
    monkeypatch.setattr(forge, "commits_ahead", lambda repo, base, b: 1)
    monkeypatch.setattr(forge, "sync_branch", lambda repo, b: {})
    monkeypatch.setattr(forge, "push_branch", lambda repo, b: calls.append(("push", b)))

    def open_pr(repo, branch, base, title, body, draft=False):
        calls.append(("open", draft))
        if pr.get("number"):
            return {**pr, "created": False}
        pr.update(number=7, url="https://x/pull/7", state="OPEN", isDraft=draft)
        return {**pr, "created": True}

    def set_draft(repo, branch, draft):
        calls.append(("draft" if draft else "ready", branch))
        pr["isDraft"] = draft

    monkeypatch.setattr(forge, "open_pr", open_pr)
    monkeypatch.setattr(forge, "set_draft", set_draft)
    return calls


def test_draft_until_approved_and_again_when_it_comes_back(env, monkeypatch):
    svc, _, _ = env
    _draft_workflow(svc)
    pr: dict = {}
    calls = _fake_forge(monkeypatch, pr)
    t = svc.create("p", "x", state="ready")
    svc.claim("p", "solver", "qwen")
    res = svc.publish(t.id)
    assert ("open", True) in calls and res["pr"]["isDraft"] is True
    # the review approves: the PR is marked ready
    svc.transition(t.id, to="review")
    svc.transition(t.id, to="done")
    assert calls[-1][0] == "ready" and pr["isDraft"] is False
    assert any("ready for review" in n.body for n in svc.queue.notes(t.id))
    # it comes back (a conflict): the next publish makes it a draft again
    svc.transition(t.id, to="changes_requested")
    svc.claim("p", "solver", "qwen")
    res = svc.publish(t.id)
    assert calls[-1][0] == "draft" and res.get("redrafted") and pr["isDraft"] is True
    # a draft PR stays as it is on later pushes
    n = len(calls)
    svc.publish(t.id)
    assert not any(c[0] in ("draft", "ready") for c in calls[n:])


def test_plain_pr_workflow_never_touches_the_draft_state(env, monkeypatch):
    svc, _, _ = env
    wf = copy.deepcopy(WF)
    wf["roles"]["solver"]["publish"] = "pr"
    with open(svc.projects_dir + "/p/workflow.yaml", "w") as fh:
        fh.write(yaml.safe_dump(wf))
    pr: dict = {}
    calls = _fake_forge(monkeypatch, pr)
    t = svc.create("p", "x", state="ready")
    svc.claim("p", "solver", "qwen")
    svc.publish(t.id)
    svc.transition(t.id, to="done")
    assert ("open", False) in calls and not any(c[0] in ("draft", "ready") for c in calls)


def test_a_failed_ready_is_noted(env, monkeypatch):
    svc, _, _ = env
    _draft_workflow(svc)
    pr: dict = {}
    _fake_forge(monkeypatch, pr)

    def boom(repo, branch, draft):
        raise forge.ForgeError("gh pr ready failed: no auth")

    t = svc.create("p", "x", state="ready")
    svc.claim("p", "solver", "qwen")
    svc.publish(t.id)
    monkeypatch.setattr(forge, "set_draft", boom)
    assert svc.transition(t.id, to="done").status == "done"
    assert any("could not mark" in n.body for n in svc.queue.notes(t.id))
