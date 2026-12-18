"""The parked-run store and checkpoint answers (acai.orchestrator.approvals)."""

from __future__ import annotations

from acai.orchestrator.approvals import (
    ANY_QUESTION, DISMISSED, PENDING, ApprovalStore, RunParked, apply_answer, can_park,
    mark_parked, pending_question, request_id_of,
)


class FakeChat:
    def __init__(self):
        self.cps = {}

    def load_checkpoint(self, conv):
        return self.cps.get(conv)

    def save_checkpoint(self, conv, cp):
        self.cps[conv] = cp


def _parked(conv="c1", rid="approve-c9", ui=None):
    return RunParked(conv, rid, ui or {
        "type": "confirm", "id": rid, "message": "Allow `shell_run`?", "tool": "shell_run",
        "args": {"cmd": "ls"}, "options": [{"id": "yes", "label": "Approve"}]})


def test_can_park_and_request_id():
    assert can_park("abc") and not can_park("") and not can_park("ephemeral-task-1")
    assert request_id_of({"id": "x"}, "y") == "x"
    assert request_id_of({"type": "ask"}, "t") == "t"
    assert request_id_of({"type": "ask"}) == "ask"


def test_store_add_list_update(tmp_path):
    store = ApprovalStore(str(tmp_path))
    work = {"graph": "workflow:shell-hitl", "agent": "explorer", "project": "p",
            "provider": "auto", "workflow_spec": {"id": "shell-hitl", "name": "Shell HITL"}}
    rec = store.add(_parked(), work, route="workflow-run")
    assert rec["status"] == PENDING and rec["kind"] == "approval"
    assert rec["tool"] == "shell_run" and rec["args"] == {"cmd": "ls"}
    assert rec["origin"]["graph"] == "workflow:shell-hitl"
    assert rec["origin"]["workflow"] == "Shell HITL" and rec["origin"]["route"] == "workflow-run"
    assert store.get(rec["id"]) == rec
    assert store.pending_for("c1")["id"] == rec["id"]
    assert store.list(PENDING, conversation="other") == []

    # a newer question on the same conversation supersedes the old one
    newer = store.add(_parked(rid="ask-n1", ui={"type": "ask", "id": "ask-n1",
                                               "question": "Colour?"}), {}, route="converse")
    assert newer["kind"] == "question" and newer["message"] == "Colour?"
    assert newer["allow_free_text"] is True and newer["origin"]["graph"] == "converse"
    assert store.get(rec["id"])["status"] == DISMISSED
    assert [r["id"] for r in store.list(PENDING)] == [newer["id"]]
    updated = store.update(newer["id"], status="answered", answer="blue", note="ok")
    assert updated["history"][-1]["status"] == "answered"
    assert store.update("missing", status="x") is None
    assert store.get("../../etc/passwd") is None


def test_apply_answer_paths():
    chat = FakeChat()
    assert not apply_answer(chat, "c1", "yes")
    assert pending_question(chat, "c1") is None

    chat.cps["c1"] = {"workflow_resume": {"workflow_id": "w", "node_id": "a"}}
    mark_parked(chat, "c1", "approve-a")
    assert pending_question(chat, "c1") == {"kind": "workflow", "request_id": "approve-a",
                                            "node_id": "a"}
    assert apply_answer(chat, "c1", "yes")
    assert chat.cps["c1"]["workflow_resume"]["answers"] == {"approve-a": "yes"}

    chat.cps["c2"] = {"workflow_resume": {"workflow_id": "w", "node_id": "a"}}
    apply_answer(chat, "c2", "go")
    assert chat.cps["c2"]["workflow_resume"]["answers"] == {ANY_QUESTION: "go"}

    chat.cps["c3"] = {"payload": {}, "pending_interaction": {"kind": "approval",
                                                             "tool_name": "t"}}
    assert pending_question(chat, "c3")["kind"] == "approval"
    assert apply_answer(chat, "c3", "no")
    assert chat.cps["c3"]["pending_interaction"]["answer"] == "no"
