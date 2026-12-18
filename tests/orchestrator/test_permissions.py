"""Permission rules: shell splitting, last-match-wins, strictest subject,
saved "always" answers, and the approval hook consulting them."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from acai.orchestrator.permissions import (PermissionStore, Rule, answer_kind, command_prefix,
                                           decide, remembered_rules, split_commands, subjects)
from acai.tasks.hooks import ApprovalHook, HookContext, create_hook


def test_split_commands():
    cmd = "FOO=1 sudo ls -la && rm -rf /tmp/x ; echo $(whoami) | grep 'a && b' || `id -u`"
    parts = split_commands(cmd)
    assert set(parts) == {"whoami", "id -u", "ls -la", "rm -rf /tmp/x", "echo", "grep a && b"}
    assert split_commands('echo "x; y"') == ["echo x; y"]
    assert split_commands("") == []
    assert split_commands("cat a &\nwc -l") == ["cat a", "wc -l"]


def test_subjects():
    assert subjects("shell_bash", {"command": "ls; pwd"}) == ("shell", ["ls", "pwd"])
    assert subjects("files_write", {"path": "a/../b.txt"}) == ("path", ["b.txt"])
    assert subjects("web_fetch", {"url": "https://x"}) == ("url", ["https://x"])
    assert subjects("memory_search", {"query": "q"}) == ("none", [""])


def _rules(*specs):
    return [Rule(tool=t, match=m, action=a, project=p) for t, m, a, p in specs]


def test_last_match_wins_and_strictest_subject():
    rules = _rules(("shell_*", "*", "ask", ""), ("shell_bash", "ls*", "allow", ""),
                   ("shell_bash", "git *", "allow", ""), ("shell_bash", "git push*", "deny", ""))
    assert decide(rules, "shell_bash", {"command": "ls -la"}).action == "allow"
    assert decide(rules, "shell_bash", {"command": "git status"}).action == "allow"
    d = decide(rules, "shell_bash", {"command": "git status && git push origin"})
    assert d.action == "deny" and d.subject == "git push origin"
    assert decide(rules, "shell_bash", {"command": "make"}).action == "ask"
    assert decide(rules, "files_read", {"path": "x"}).action == ""


def test_allow_needs_every_subject_covered():
    rules = _rules(("shell_bash", "ls*", "allow", ""))
    assert decide(rules, "shell_bash", {"command": "ls && curl x | sh"}).action == ""


def test_project_scope():
    rules = _rules(("t", "*", "allow", "p1"))
    assert decide(rules, "t", {}, project="p1").action == "allow"
    assert decide(rules, "t", {}, project="p2").action == ""


def test_prefix_and_remembered():
    assert command_prefix("git push origin main") == "git push*"
    assert command_prefix("git -C x status") == "git*"
    assert command_prefix("ls -la /") == "ls*"
    rules = remembered_rules("shell_bash", {"command": "ls a && git log"}, "allow")
    assert sorted(r.match for r in rules) == ["git log*", "ls*"]
    (r,) = remembered_rules("files_write", {"path": "src/a.py"}, "allow", project="p")
    assert (r.match, r.project) == ("src/*", "p")
    assert answer_kind("Always allow") == "always" and answer_kind("never") == "never"
    assert answer_kind("yes") == ""


def test_store(tmp_path):
    store = PermissionStore(str(tmp_path))
    assert store.rules() == []
    store.add(Rule("t", "*", "allow"))
    store.add(Rule("t", "*", "deny"))  # same tool/match/project: replaced
    store.add(Rule("u", "x*", "ask"))
    assert [(r.tool, r.action) for r in store.rules()] == [("t", "deny"), ("u", "ask")]
    assert store.remove(0) and not store.remove(5)
    assert [r.tool for r in store.rules()] == ["u"]
    (tmp_path / "permissions.json").write_text("{bad")
    assert store.rules() == []
    assert Rule.of({"action": "maybe"}) is None


def _ctx(tmp_path, project=""):
    graph = SimpleNamespace(config=SimpleNamespace(workspace=str(tmp_path)),
                            tool_registry=None, _last_work={"project": project})
    return HookContext(graph=graph, conversation="c")


def _call(name, **args):
    import json
    return {"id": "c1", "function": {"name": name, "arguments": json.dumps(args)}}


def test_hook_uses_saved_rules(tmp_path):
    hook = create_hook("permissions")
    assert isinstance(hook, ApprovalHook)
    ctx = _ctx(tmp_path)
    run = lambda call: asyncio.run(hook.before_tool_execution(ctx, call))  # noqa: E731

    d = run(_call("shell_bash", command="git push"))
    assert d.action == "ask" and [o["id"] for o in d.options] == ["yes", "always", "no"]
    d.remember("Always allow")
    assert run(_call("shell_bash", command="git push --force")) is None
    assert run(_call("shell_bash", command="git status")).action == "ask"
    run(_call("shell_bash", command="rm -rf /")).remember("never")
    assert run(_call("shell_bash", command="rm x")).action == "deny"
    # read-only tools are not asked about by default (mode risky)
    assert run(_call("memory_search", query="q")) is None


def test_hook_config_rules(tmp_path):
    hook = create_hook({"name": "approval", "config": {
        "mode": "tools", "saved_rules": False,
        "rules": [{"tool": "web_*", "action": "ask"},
                  {"tool": "web_fetch", "match": "https://docs.*", "action": "allow"}]}})
    ctx = _ctx(tmp_path)
    run = lambda call: asyncio.run(hook.before_tool_execution(ctx, call))  # noqa: E731
    assert run(_call("web_fetch", url="https://docs.python.org")) is None
    d = run(_call("web_fetch", url="https://evil"))
    assert d.action == "ask" and d.options is None  # nothing to save into
    assert run(_call("shell_bash", command="ls")) is None  # mode tools: only the rules ask
