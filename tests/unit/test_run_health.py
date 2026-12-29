"""Run health events: recorded live, counted per ticket / tool / hour."""

from __future__ import annotations

import pytest

from acai.tasks.hooks import HookContext, LoopGuardHook
from acai.utils import run_health
from acai.utils.audit import AuditTrail


@pytest.fixture
def audit_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(run_health, "_dir", "")
    run_health.configure(str(tmp_path))
    return str(tmp_path)


def _tool_end(tool, preview, agent="coder"):
    return {"event_type": "tool_end", "data": {"tool_name": tool, "result_preview": preview,
                                               "agent": agent}}


def test_audit_feeds_run_health(audit_dir):
    trail = AuditTrail(output_dir=audit_dir)
    trail.set_meta(endpoint="task_run", task_id="5957e84a5031", project="lython", agent="coder")
    trail.observe(_tool_end("shell_run", "ok"))
    trail.observe(_tool_end("shell_run", "[Tool error] boom"))
    trail.observe({"event_type": "warning", "data": {"kind": "loop_repeat", "tool": "shell_run"}})
    trail.observe({"event_type": "warning", "data": {"kind": "loop_detected",
                                                     "tool": "shell_run", "capped": True}})
    trail.observe({"event_type": "error", "data": {
        "message": "This model's maximum context length is 262144 tokens"}})
    trail.record("turn.loop_stop", phase="tool", reason="looping")
    run_health.record("sandbox_evict", task_id="5957e84a", detail="limit 2")
    rep = run_health.report(hours=1, titles={"5957e84a5031": "[Sema] modules"})
    assert rep["calls"] == 2 and rep["errors"] == 1
    for kind in ("tool_error", "loop_repeat", "loop_cap", "context_overflow", "loop_stop",
                 "sandbox_evict"):
        assert rep["totals"][kind] == 1, kind
    (t,) = rep["tickets"]
    assert t["task_id"] == "5957e84a5031" and t["title"] == "[Sema] modules"
    assert t["sandbox_evict"] == 1 and t["calls"] == 2 and t["running"] == 1
    (tool,) = rep["tools"]
    assert tool["tool"] == "shell_run" and tool["errors"] == 1 and tool["loop_cap"] == 1
    assert sum(h["calls"] for h in rep["hourly"]) == 2
    # a restart: runs still running are interrupted; a finished run keeps its status
    run_health.configure(audit_dir, server_start=True)
    assert run_health.report(hours=1)["runs"][0]["status"] == "interrupted"
    assert run_health.report(hours=1, project="other")["calls"] == 0


@pytest.mark.asyncio
async def test_loop_guard_emits_repeat_and_cap():
    hook, ctx = LoopGuardHook({"max_same": 3}), HookContext(graph=None)
    from tests.tasks.loop_helpers import tool_call
    call = tool_call("shell_run", {"command": "./t"})
    same = tool_call("shell_run", {"command": "ls"})
    for _ in range(2):
        await hook.after_tool_execution(ctx, same, "a")      # 2nd identical: loop_repeat
    for i in range(5):                                      # flaky: capped after 3 runs
        d = await hook.before_tool_execution(ctx, call)
        if d is None:
            await hook.after_tool_execution(ctx, call, f"r{i % 2}")
    kinds = [(e["data"]["kind"], e["data"].get("capped")) for e in ctx.events]
    assert ("loop_repeat", None) in kinds and ("loop_detected", True) in kinds


def test_unconfigured_is_a_no_op(monkeypatch):
    monkeypatch.setattr(run_health, "_dir", "")
    run_health.record("tool_error")
    run_health.tool_result({"run_id": "x"}, "t", True)
    assert run_health.report()["calls"] == 0
