"""The planner names the tickets a ticket depends on (``DEPENDS: <id>``):
no role claims it until they are merged or done."""

from acai.tracker.service import depends_ids
from tests.tracker.test_tracker import WF_SPLIT, _use, env  # noqa: F401  (fixture)


def test_depends_ids():
    reply = ("Plan...\n**DEPENDS:** 52c9c0673415, `abcdef12` (the transport)\n"
             "Depends on: 52c9c0673415\nDEPENDS: none\nSTATE: ready")
    assert depends_ids(reply) == ["52c9c0673415", "abcdef12"]
    assert depends_ids("no line here 52c9c0673415") == []


def test_planner_dependency_holds_the_ticket(env):
    svc, _, _ = env
    base = svc.create("p", "JSON-RPC transport", state="ready")
    lsp = svc.create("p", "lython lsp")
    svc.claim("p", "planner", "qwen")
    prompt = svc.run_prompt(svc.queue.get(lsp.id), svc.workflow("p").role("planner"), "")
    assert "DEPENDS: <ticket id>" in prompt and f"{base.id[:12]} [ready] JSON-RPC" in prompt
    res = svc.finish(lsp.id, True, agent="qwen",
                     summary=f"Use the transport.\nDEPENDS: {base.id[:8]}\nSTATE: ready")
    assert res["state"] == "ready"
    assert svc.queue.get(lsp.id).depends_on == base.id
    assert svc.view(lsp.id)["waiting_for"][0]["id"] == base.id
    # the solver gets the transport first, then nothing until it is merged
    assert svc.claim("p", "solver", "qwen").id == base.id
    assert svc.claim("p", "solver", "qwen") is None
    svc.queue.merge_ext(base.id, pr_url="u", pr_state="MERGED")
    svc.transition(base.id, to="done")
    assert "waiting_for" not in svc.view(lsp.id)
    assert svc.claim("p", "solver", "qwen").id == lsp.id
    # the solver does not get the dependency section
    solver_prompt = svc.run_prompt(svc.queue.get(lsp.id), svc.workflow("p").role("solver"), "")
    assert "## Tickets this one depends on" not in solver_prompt


def test_bad_dependencies_are_skipped(env):
    svc, _, _ = env
    a = svc.create("p", "a")
    b = svc.create("p", "b")
    svc.set_depends(a.id, [b.id])
    res = svc.set_depends(b.id, [a.id, b.id, "0123456789ab", "abc"])
    assert res["added"] == []
    assert len(res["skipped"]) == 4 and any("cycle" in s for s in res["skipped"])
    assert not svc.queue.get(b.id).depends_on
    # a merged ticket is not waited for
    svc.queue.merge_ext(b.id, resolved=True)
    c = svc.create("p", "c")
    assert svc.set_depends(c.id, [b.id])["added"] == []
    # an error pick records nothing
    for t in (a, b, c):
        svc.transition(t.id, to="done")
    e, d = svc.create("p", "e"), svc.create("p", "d")
    assert svc.claim("p", "planner", "qwen").id == e.id
    svc.finish(e.id, True, summary=f"DEPENDS: {d.id}\nSTATE: failed")
    assert not svc.queue.get(e.id).depends_on


def test_split_children_inherit_the_parent_dependencies(env):
    svc, _, _ = env
    _use(svc, WF_SPLIT)
    base = svc.create("p", "base", state="ready")
    t = svc.create("p", "big")
    svc.claim("p", "planner", "qwen")
    reply = (f"Shared plan.\nDEPENDS: {base.id}\n\nPART: one\nDo one.\n\n"
             "PART (parallel): two\nDo two.\n\nSTATE: split")
    assert svc.finish(t.id, True, summary=reply)["state"] == "split"
    one, two = svc.children(t.id)
    assert one.depends_on == base.id
    assert two.depends_on == base.id                  # parallel: only the parent's
    assert svc.claim("p", "solver", "qwen").id == base.id
    assert svc.claim("p", "solver", "qwen") is None
