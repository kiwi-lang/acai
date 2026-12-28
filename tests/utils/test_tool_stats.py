"""Tool usage statistics per agent (acai.utils.tool_stats + AuditTrail tallies)."""

from __future__ import annotations

import json
import os

from acai.utils import tool_stats
from acai.utils.audit import AuditTrail


def _end(name, call_id, preview="ok", **extra):
    return {"event_type": "tool_end",
            "data": {"tool_name": name, "call_id": call_id, "result_preview": preview, **extra}}


def _start(name, call_id):
    return {"event_type": "tool_start", "data": {"tool_name": name, "call_id": call_id}}


def _run(trail: AuditTrail, agent: str, offered, calls):
    trail.set_meta(agent=agent, project="p")
    trail.record("prepare.start", agent=agent)
    trail.offer(agent, offered)
    for i, (name, preview, extra) in enumerate(calls):
        cid = f"c{i}"
        trail.observe(_start(name, cid))
        trail.observe(_end(name, cid, preview, **extra))
    trail.observe({"event_type": "done", "data": {}})


def test_audit_tallies_offered_and_per_agent(tmp_path):
    trail = AuditTrail(output_dir=str(tmp_path))
    _run(trail, "coder", ["a_x", "a_y", "a_z"], [
        ("a_x", "ok", {"result_chars": 9000}),
        ("a_x", "[Tool error] bad", {}),
        ("b_q", "[Tool error] Tool 'b_q' is not permitted for this agent.", {}),
        ("x", "ok", {"resolved": "a_y", "batch": "p1"}),
    ])
    out = trail.outcome()
    assert out["offered"] == {"coder": ["a_x", "a_y", "a_z"]}
    by = out["tools_by_agent"]["coder"]
    assert by["a_x"]["calls"] == 2 and by["a_x"]["errors"] == 1
    assert by["a_x"]["result_chars"] == 9000 + len("[Tool error] bad")
    assert by["b_q"]["blocked"] == 1 and by["b_q"]["errors"] == 0
    assert by["a_y"]["aliased"] == 1 and by["a_y"]["in_batch"] == 1
    assert "x" not in by


def test_finalize_ingests_and_is_idempotent(tmp_path):
    trail = AuditTrail(output_dir=str(tmp_path))
    _run(trail, "coder", ["a_x", "a_y"], [("a_x", "ok", {})])
    trail.finalize()
    trail.finalize()
    conn = tool_stats.connect(tool_stats.db_path(str(tmp_path)))
    rows = {r["tool"]: dict(r) for r in conn.execute("SELECT * FROM run_tools")}
    assert set(rows) == {"a_x", "a_y"}
    assert rows["a_x"]["calls"] == 1 and rows["a_y"]["offered"] == 1 and rows["a_y"]["calls"] == 0
    assert conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 1


def test_report_suggestions(tmp_path):
    conn = tool_stats.connect(str(tmp_path / "s.db"))
    for i in range(12):
        tools = {"use": {"calls": 3, "errors": 1 if i % 2 else 0}}
        if i == 0:
            tools["want"] = {"calls": 1, "errors": 0, "blocked": 1}
        tool_stats.ingest(conn, {
            "request_id": f"r{i}", "status": "ok", "meta": {"agent": "coder"},
            "offered": {"coder": ["use", "never", "big"]},
            "tools_by_agent": {"coder": {**tools,
                                         "big": {"calls": 1, "result_chars": 20000}}},
        })
    rep = tool_stats.report(conn)["agents"]["coder"]
    assert rep["runs"] == 12 and rep["runs_with_offers"] == 12
    t = {r["tool"]: r for r in rep["tools"]}
    assert t["never"]["suggestion"] == "defer"
    assert t["want"]["suggestion"] == "add"
    assert t["use"]["calls"] == 36 and t["use"]["error_rate"] == round(6 / 36, 3)
    assert t["use"]["suggestion"] == ""            # 17 % < 20 %
    assert t["big"]["suggestion"] == "trim"
    assert "never" in tool_stats.format_report({"agents": {"coder": rep}})


def test_backfill_reads_old_outcomes(tmp_path):
    d = tmp_path / "abc"
    d.mkdir()
    (d / "outcome.json").write_text(json.dumps({
        "request_id": "abc", "status": "ok", "meta": {"agent": "planner"},
        "tools": {"fs_read": {"calls": 4, "errors": 1}}}))
    os.symlink("abc", tmp_path / "latest")
    assert tool_stats.backfill(str(tmp_path)) == 1
    conn = tool_stats.connect(tool_stats.db_path(str(tmp_path)))
    rep = tool_stats.report(conn)["agents"]["planner"]
    assert rep["runs_with_offers"] == 0
    assert rep["tools"][0]["calls"] == 4 and rep["tools"][0]["offered_runs"] == 0
