"""Failure digest, reflector-reply validation, lesson notes and the proposal store."""

from __future__ import annotations

import json

import pytest

from acai.improve.proposals import ProposalStore, fingerprint
from acai.improve.reflect import (
    MAX_LESSONS, failure_digest, lesson_note, parse_reflection, slug,
)

FAILS = [
    {"trace": {"request_id": "r1", "agent": "coder", "model": "qwen", "status": "ok",
               "tools": {"filesystem_edit": {"calls": 3, "errors": 2}, "ok": {"calls": 1, "errors": 0}},
               "errors": [], "user_text": "fix   the\nbug", "response_text": "done",
               "feedback_comment": "wrong file"},
     "score": {"value": 0.0, "label": "bad", "reasons": ["user 👎: wrong file"]}},
    {"trace": {"request_id": "r2", "agent": "default", "model": "gemma", "status": "error",
               "errors": ["x" * 1000]},
     "score": {"value": 0.1, "label": "bad", "reasons": ["run failed"]}},
]


class TestDigest:
    def test_contents(self):
        d = failure_digest(FAILS, [{"agent": "coder", "model": "qwen", "runs": 3,
                                    "mean_score": 0.5, "labels": {}, "failing_tools": {}}])
        assert "## Groups" in d and "coder / qwen: 3 runs" in d
        assert "run `r1`" in d and "filesystem_edit" in d and "'ok'" not in d
        assert "user asked: fix the bug" in d and "user comment: wrong file" in d
        assert "x" * 400 not in d and "…" in d

    def test_max_runs(self):
        d = failure_digest(FAILS, max_runs=1)
        assert "(1 of 2)" in d and "r2" not in d


def _reply(obj) -> str:
    return "Here you go:\n```json\n" + json.dumps(obj) + "\n```"


class TestParse:
    def test_valid(self):
        lessons, props, warns = parse_reflection(_reply({
            "lessons": [{"name": "Edit With Tabs", "title": "Tabs", "text": "Use write_file.",
                         "model": "qwen", "evidence": ["r1", "nope"]}],
            "proposals": [{"agent": "coder", "kind": "model_overrides",
                           "content": {"temperature": 0.2, "rm_rf": True}, "evidence": ["r1"]}],
        }), {"r1", "r2"})
        assert lessons[0]["name"] == "edit-with-tabs" and lessons[0]["evidence"] == ["r1"]
        assert props[0]["content"] == {"temperature": 0.2}
        assert any("rm_rf" in w for w in warns)

    def test_drops_unsupported_items(self):
        lessons, props, warns = parse_reflection(json.dumps({
            "lessons": [{"name": "a", "text": "no evidence"}, {"name": "b", "text": "", "evidence": ["r1"]},
                        "junk"],
            "proposals": [{"agent": "coder", "kind": "rewrite_everything", "content": "x", "evidence": ["r1"]},
                          {"agent": "", "kind": "system_append", "content": "x", "evidence": ["r1"]},
                          {"agent": "coder", "kind": "system_append", "content": "  ", "evidence": ["r1"]},
                          {"agent": "coder", "kind": "model_overrides", "content": "temp", "evidence": ["r1"]}],
        }), {"r1"})
        assert lessons == [] and props == []
        assert any("cites no known run" in w for w in warns)

    def test_caps(self):
        many = [{"name": f"l{i}", "text": "t", "evidence": ["r1"]} for i in range(9)]
        lessons, _, warns = parse_reflection(json.dumps({"lessons": many}), {"r1"})
        assert len(lessons) == MAX_LESSONS and any("extra lessons" in w for w in warns)

    @pytest.mark.parametrize("text", ["", "no json here", "[1, 2]", "{broken"])
    def test_not_an_object(self, text):
        assert parse_reflection(text, {"r1"})[2]

    def test_trailing_prose_is_ignored(self):
        lessons, _, _ = parse_reflection(
            '{"lessons": [{"name": "n", "text": "t", "evidence": ["r1"]}]} hope this helps', {"r1"})
        assert len(lessons) == 1


def test_lesson_note():
    name, title, body = lesson_note({"name": "tabs", "title": "", "text": "Use write_file.",
                                     "model": "Qwen3.6 NVFP4", "agent": "coder", "evidence": ["r1"]})
    assert name == "lesson-qwen3-6-nvfp4-tabs" and title == "tabs"
    assert "coder / Qwen3.6 NVFP4" in body and "r1" in body
    assert slug("  !!  ") == "x"


class TestProposalStore:
    P = {"agent": "coder", "model": "", "kind": "system_append", "content": "Prefer write_file.",
         "rationale": "r", "evidence": ["r1"]}

    def test_add_dedupe_and_status(self, tmp_path):
        store = ProposalStore(str(tmp_path))
        p, created = store.add(self.P, source="run-a")
        assert created and p["status"] == "pending" and p["fingerprint"] == fingerprint(self.P)
        again, created = store.add({**self.P, "evidence": ["r9"]})
        assert not created and again["id"] == p["id"] and store.get(p["id"])["evidence"] == ["r1", "r9"]
        assert [x["id"] for x in store.list("pending")] == [p["id"]]
        assert store.set_status(p["id"], "rejected", note="meh")["note"] == "meh"
        assert store.list("pending") == []
        _, created = store.add(self.P)  # rejected ones do not block a new proposal
        assert created

    def test_bad_ids_and_status(self, tmp_path):
        store = ProposalStore(str(tmp_path))
        assert store.get("../etc/passwd") is None and store.set_status("nope", "accepted") is None
        with pytest.raises(ValueError):
            store.set_status("x", "maybe")
        assert store.list() == []
