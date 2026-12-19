"""The conversation inbox: queued vs steered messages, kept on disk."""

from __future__ import annotations

import json
import os

import pytest

from acai.orchestrator import inbox
from acai.utils.atomic import atomic_write_json, atomic_write_text


@pytest.fixture(autouse=True)
def _memory_inbox():
    inbox.configure(None)
    yield
    inbox.configure(None)


def test_kinds_drain_separately():
    inbox.add("c", "later", kind="queue")
    inbox.add("c", "now", kind="steer")
    assert inbox.pending("c") == 2 and inbox.pending("c", "queue") == 1
    assert [i["text"] for i in inbox.drain("c", kind="steer")] == ["now"]
    assert [i["text"] for i in inbox.items("c")] == ["later"]
    assert [i["text"] for i in inbox.drain("c")] == ["later"]
    assert inbox.drain("c") == [] and inbox.pending("c") == 0


def test_push_counts_and_ignores_empty():
    assert inbox.push("c", "a") == 1
    assert inbox.push("c", "") == 1
    assert inbox.add("", "x") is None
    assert inbox.drain("") == []
    with pytest.raises(ValueError):
        inbox.add("c", "x", kind="bogus")


def test_promote_withdraw_restore():
    a = inbox.add("c", "a", kind="queue")
    b = inbox.add("c", "b", kind="queue")
    assert inbox.set_kind("c", a["id"], "steer")["kind"] == "steer"
    assert inbox.set_kind("c", "nope", "steer") is None
    with pytest.raises(ValueError):
        inbox.set_kind("c", a["id"], "bogus")
    assert inbox.remove("c", b["id"])["text"] == "b"
    assert inbox.remove("c", b["id"]) is None
    taken = inbox.drain("c")
    inbox.add("c", "newer", kind="queue")
    inbox.restore("c", taken)
    assert [i["text"] for i in inbox.items("c")] == ["a", "newer"]
    inbox.restore("c", [])
    inbox.remove("c", inbox.items("c")[1]["id"])
    inbox.remove("c", inbox.items("c")[0]["id"])
    assert inbox.items("c") == []


def test_survives_a_restart(tmp_path):
    d = str(tmp_path / "inbox")
    inbox.configure(d)
    inbox.add("conv/1", "keep me", kind="queue")
    inbox.add("conv/1", "and me", kind="steer")
    files = os.listdir(d)
    assert files == ["conv_1.json"]
    inbox.configure(d)  # a new process
    assert [(i["text"], i["kind"]) for i in inbox.items("conv/1")] == [
        ("keep me", "queue"), ("and me", "steer")]
    inbox.drain("conv/1")
    assert os.listdir(d) == []  # an empty box leaves no file
    inbox.add("x", "y")
    inbox.clear("x")
    assert os.listdir(d) == []


def test_unreadable_box_is_kept_not_erased(tmp_path):
    d = tmp_path / "inbox"
    d.mkdir()
    (d / "bad.json").write_text("{not json")
    (d / "other.txt").write_text("ignored")
    (d / "empty.json").write_text(json.dumps({"conversation": "e", "items": []}))
    inbox.configure(str(d))
    assert inbox.items("e") == []
    assert (d / "bad.json").read_text() == "{not json"


def test_write_failure_keeps_the_message_in_memory(tmp_path, monkeypatch):
    inbox.configure(str(tmp_path))

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(inbox, "atomic_write_json", boom)
    inbox.add("c", "still here")
    assert [i["text"] for i in inbox.items("c")] == ["still here"]


def test_atomic_write_replaces_whole_file(tmp_path):
    p = tmp_path / "sub" / "f.json"
    atomic_write_json(str(p), {"a": 1})
    os.chmod(p, 0o600)
    atomic_write_text(str(p), "two")
    assert p.read_text() == "two"
    assert oct(os.stat(p).st_mode & 0o777) == "0o600"
    assert [n for n in os.listdir(p.parent) if n.endswith(".tmp")] == []


def test_atomic_write_failure_leaves_old_file(tmp_path, monkeypatch):
    p = tmp_path / "f.txt"
    p.write_text("old")

    def boom(src, dst):
        raise OSError("rename failed")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        atomic_write_text(str(p), "new")
    assert p.read_text() == "old"
    assert os.listdir(tmp_path) == ["f.txt"]
