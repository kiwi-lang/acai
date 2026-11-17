"""Tests for project context-file loading in hydrate_task."""

from types import SimpleNamespace

from acai.orchestrator.agent_store import AgentDef, hydrate_task, load_context_sources


class _Store:
    def __init__(self, tpl):
        self.tpl = tpl

    def read_template(self, name):
        return self.tpl


_TPL = '[{"role": "system", "content": "sys"}{% for m in messages %}, {"role": {{ m.role | tojson }}, "content": {{ m.content | tojson }}}{% endfor %}]'


def _resolved(root, **kw):
    return {"worktree": str(root), "messages": [{"role": "user", "content": "hi"}], **kw}


def test_loads_agents_md_by_default(tmp_path):
    (tmp_path / "AGENTS.md").write_text("Use tabs.")
    out = hydrate_task(AgentDef(name="a"), _Store(_TPL), _resolved(tmp_path))
    assert [m["role"] for m in out] == ["system", "system", "user"]
    assert "Use tabs." in out[1]["content"]
    assert "AGENTS.md" in out[1]["content"]


def test_no_files_no_message(tmp_path):
    out = hydrate_task(AgentDef(name="a"), _Store(_TPL), _resolved(tmp_path))
    assert [m["role"] for m in out] == ["system", "user"]


def test_disabled_with_dash(tmp_path):
    (tmp_path / "AGENTS.md").write_text("x")
    assert load_context_sources(AgentDef(name="a", context_sources=["-"]), _resolved(tmp_path)) == ""


def test_custom_globs_and_no_escape(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.md").write_text("AAA")
    outside = tmp_path.parent / "secret.md"
    outside.write_text("SECRET")
    agent = AgentDef(name="a", context_sources=["docs/*.md", "../secret.md"])
    text = load_context_sources(agent, _resolved(tmp_path))
    assert "AAA" in text and "SECRET" not in text


def test_budget_truncates(tmp_path, monkeypatch):
    monkeypatch.setenv("ACAI_CONTEXT_SOURCES_CHARS", "50")
    (tmp_path / "AGENTS.md").write_text("y" * 500)
    text = load_context_sources(AgentDef(name="a"), _resolved(tmp_path))
    assert "truncated" in text and text.count("y") == 50


def test_project_path_fallback(tmp_path):
    (tmp_path / "CLAUDE.md").write_text("from claude")
    resolved = {"worktree": "", "project_obj": SimpleNamespace(path=str(tmp_path)), "messages": []}
    assert "from claude" in load_context_sources(AgentDef(name="a"), resolved)


def test_template_can_place_it(tmp_path):
    (tmp_path / "AGENTS.md").write_text("Rule")
    tpl = '[{"role": "system", "content": {{ ("sys " ~ project_context) | tojson }}}]'
    out = hydrate_task(AgentDef(name="a"), _Store(tpl), _resolved(tmp_path))
    assert len(out) == 1 and "Rule" in out[0]["content"]
