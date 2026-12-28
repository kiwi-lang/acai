"""Project guide: digest of repeated discovery across ticket runs, guide save + prompt loading."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest

from acai.improve import project_guide as pg
from acai.orchestrator.agent_store import AgentDef, load_context_sources, resolve_task

CLONE = "/opt/acai/workspace/.worktrees/.task-clones/task-{t}-solver"


def _conv(calls):
    msgs = [{"role": "user", "content": "do the ticket"}]
    for tool, args, result in calls:
        msgs.append({"role": "tool_call", "content": json.dumps({"tool": tool, "args": args}), "name": tool})
        msgs.append({"role": "tool_result", "content": result, "name": tool})
    msgs.append({"role": "assistant", "content": "done\nSTATE: review"})
    return msgs


def _write_run(ws, project, ticket, n, calls):
    d = os.path.join(ws, "projects", project, ticket)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, f"conv_{n}.json"), "w") as f:
        json.dump(_conv(calls), f)


def _ticket_calls(t):
    clone = CLONE.format(t=t)
    return [
        ("shell_bash", {"command": f"cd {clone} && grep -rn 'struct FunctionDef' src/ast"}, "src/ast/nodes.h:10:struct FunctionDef {"),
        ("filesystem_read_file", {"path": f"{clone}/src/ast/nodes.h"}, "// error: in a comment, not an error"),
        ("shell_bash", {"command": f"cd {clone}/build && ctest -j8"}, "bash: line 1: ctest: command not found"),
        ("shell_bash", {"command": "export PATH=/opt/acai/workspace/tools/venv/bin:$PATH && ctest"}, "100% tests passed"),
        ("filesystem_edit_file", {"path": f"{clone}/src/sema/sema.cpp", "old_string": "a", "new_string": "b"}, '{"ok": true}'),
    ]


@pytest.fixture
def ws(tmp_path):
    for i, t in enumerate(("aaaa1111", "bbbb2222", "cccc3333")):
        _write_run(str(tmp_path), "proj", t, 1, _ticket_calls(t))
    # a one-off: only in one ticket
    _write_run(str(tmp_path), "proj", "aaaa1111", 2,
               [("shell_bash", {"command": "cat src/only/here.cpp"}, "x")])
    return str(tmp_path)


def test_digest_counts_tickets_not_calls(ws):
    runs = pg.iter_runs(ws, "proj")
    assert len(runs) == 4
    d = pg.build_digest(runs, "proj")
    assert ("src/ast/nodes.h", 3) in d.files
    assert ("src/sema/sema.cpp", 3) in d.files
    assert all(f != "src/only/here.cpp" for f, _ in d.files)  # one ticket: not a pattern
    assert ("struct FunctionDef", 3) in d.searches
    assert any("ctest: command not found" in e for e, n, _ in d.errors)
    assert not any("in a comment" in e for e, _, _ in d.errors)  # file contents are not errors
    assert any(c.startswith("export PATH=/opt/acai/workspace/tools/venv") for c, _ in d.commands)
    assert d.calls_before_first_edit == [4, 4, 4]
    text = pg.format_digest(d, "/repo")
    assert "Files read in several tickets" in text and "/repo" in text and ".task-clones" not in text


def test_skip_runs_already_read(ws):
    keys = pg.build_digest(pg.iter_runs(ws, "proj"), "proj").run_keys
    assert pg.iter_runs(ws, "proj", skip=keys) == []


def test_notes(ws):
    note = SimpleNamespace(kind="review", body="Add a test in tests/sema_test.cpp", author="claude:reviewer")
    bookkeeping = SimpleNamespace(kind="comment", body="released: the server restarted", author="acai")
    queue = SimpleNamespace(get=lambda t: SimpleNamespace(title="T " + t),
                            notes=lambda t: [note, bookkeeping])
    notes = pg.ticket_notes(queue, ["aaaa1111"])
    assert notes == [{"ticket": "aaaa1111", "title": "T aaaa1111", "kind": "review",
                      "author": "claude:reviewer", "body": "Add a test in tests/sema_test.cpp"}]


GUIDE = "# proj guide\n\n## Layout\n\n" + "- src/ast/nodes.h: the AST nodes [aaaa1111]\n" * 10


def test_save_keeps_history_and_state(ws):
    r = pg.save_guide(ws, "proj", GUIDE, ["aaaa1111/conv_1.json"])
    assert r["status"] == "saved" and os.path.isfile(pg.guide_path(ws, "proj"))
    new = GUIDE + "\n## Known traps\n\n- ctest is not on PATH [bbbb2222]\n"
    r2 = pg.save_guide(ws, "proj", new, ["bbbb2222/conv_1.json"])
    assert r2["status"] == "saved" and r2["added"] >= 2 and r2["removed"] == 0
    hist = os.listdir(os.path.join(ws, "projects", "proj", pg.HISTORY_DIR))
    assert any(h.endswith(".diff") for h in hist) and any(h.endswith(".before.md") for h in hist)
    assert pg.load_state(ws, "proj")["runs_seen"] == ["aaaa1111/conv_1.json", "bbbb2222/conv_1.json"]
    assert pg.save_guide(ws, "proj", new)["status"] == "unchanged"


@pytest.mark.parametrize("bad,why", [
    ("short", "under 200"),
    ("  ", "gave no guide"),
    ("x" * 300, "no markdown heading"),
])
def test_refused_guides(ws, bad, why):
    assert why in pg.save_guide(ws, "proj", bad)["reason"]


def test_refuses_a_guide_that_drops_half(ws):
    pg.save_guide(ws, "proj", GUIDE * 3)
    r = pg.save_guide(ws, "proj", GUIDE)
    assert r["status"] == "rejected" and "half" in r["reason"]
    assert open(pg.guide_path(ws, "proj")).read() == GUIDE * 3


def test_extract_guide_from_fenced_reply():
    reply = "Here it is:\n\n```markdown\n# g\n\n## Layout\n- a\n```\n"
    assert pg.extract_guide(reply) == "# g\n\n## Layout\n- a\n"
    assert pg.extract_guide("intro\n# g\nbody") == "# g\nbody\n"


def test_guide_is_loaded_into_the_prompt(ws, tmp_path):
    pg.save_guide(ws, "proj", GUIDE)
    from acai.orchestrator.projects import ProjectStore

    resolved = {"project": "proj", "project_guide": pg.load_guide(ws, "proj"),
                "project_guide_path": pg.guide_path(ws, "proj"), "worktree": ""}
    text = load_context_sources(AgentDef(name="a"), resolved)
    assert "Project guide" in text and "src/ast/nodes.h: the AST nodes" in text
    assert load_context_sources(AgentDef(name="a", context_sources=["-"]), resolved) == ""
    # with a worktree holding its own AGENTS.md both are there, the guide first
    wt = tmp_path / "wt"
    wt.mkdir()
    (wt / "AGENTS.md").write_text("Repo rules.")
    text = load_context_sources(AgentDef(name="a"), {**resolved, "worktree": str(wt)})
    assert text.index("Project guide") < text.index("Repo rules.")
    assert isinstance(ProjectStore(os.path.join(ws, "projects")).root, str)
