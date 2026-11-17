"""Outcome tracking on AuditTrail (input to the self-improvement loop)."""

import json
import os

import pytest

from acai.utils.audit import AuditTrail, NullAuditTrail, read_outcome, record_feedback


def _tool_end(name, preview="ok"):
    return {"event_type": "tool_end", "data": {"tool_name": name, "result_preview": preview}}


def test_ok_run(tmp_path):
    a = AuditTrail("r1", output_dir=str(tmp_path))
    a.observe(_tool_end("fs_read"))
    a.observe(_tool_end("fs_read", "[Tool error] FileNotFoundError: x"))
    a.observe({"event_type": "done", "data": {}})
    a.finalize()
    out = read_outcome(str(tmp_path / "r1"))
    assert out["status"] == "ok"
    assert out["tool_calls"] == 2 and out["tool_errors"] == 1
    assert out["tools"]["fs_read"] == {"calls": 2, "errors": 1}
    with open(tmp_path / "r1" / "audit.json") as f:
        assert json.load(f)["outcome"]["status"] == "ok"


def test_limit_beats_error(tmp_path):
    a = AuditTrail("r2", output_dir=str(tmp_path))
    a.observe({"event_type": "tool_limit", "data": {"max_iterations": 3}})
    a.observe({"event_type": "error", "data": {"message": "Tool loop exceeded"}})
    assert a.outcome()["status"] == "limit"


def test_error_and_incomplete():
    a = AuditTrail("r3")
    assert a.outcome()["status"] == "incomplete"
    a.record("error", phase="server", error="worker timeout")
    assert a.outcome()["status"] == "error"
    assert "worker timeout" in a.outcome()["errors"]


def test_phase_scoped_tool_events():
    a = AuditTrail("r4")
    a.observe({"event_type": "planner_tool_end", "data": {"tool_name": "x", "result_preview": "y"}})
    assert a.outcome()["tool_calls"] == 1


def test_feedback_roundtrip(tmp_path):
    a = AuditTrail("r5", output_dir=str(tmp_path))
    a.observe({"event_type": "done", "data": {}})
    a.finalize()
    record_feedback(str(tmp_path), "r5", -1, "wrong file")
    out = read_outcome(str(tmp_path / "r5"))
    assert out["feedback"]["rating"] == -1 and out["status"] == "ok"
    # A later finalize keeps feedback already on disk.
    a.finalize()
    assert read_outcome(str(tmp_path / "r5"))["feedback"]["comment"] == "wrong file"


@pytest.mark.parametrize("bad", ["", "..", "latest", "../x", "missing"])
def test_feedback_rejects_bad_ids(tmp_path, bad):
    with pytest.raises(FileNotFoundError):
        record_feedback(str(tmp_path), bad, 1)


def test_null_trail_has_api():
    n = NullAuditTrail()
    n.observe({"event_type": "done"})
    n.set_feedback(1)
    assert n.outcome() == {}


def test_node_path_and_blame():
    a = AuditTrail("r6")
    a.observe({"event_type": "node_start", "data": {"node_id": "memory", "type": "retrieve_memory"}})
    a.observe({"event_type": "node_start", "data": {"node_id": "agent", "type": "agent_loop"}})
    a.observe({"event_type": "tool_end", "data": {
        "tool_name": "x", "result_preview": "[Tool error] boom", "node_id": "agent"}})
    nodes = a.outcome()["nodes"]
    assert [n["node_id"] for n in nodes] == ["memory", "agent"]
    assert nodes[1]["tool_errors"] == 1 and "tool_errors" not in nodes[0]
