"""tracker_file_ticket: agents file what they find off their ticket."""

import json

import pytest

from acai.orchestrator.context import OrchestratorClient, WorkerContext, reset_context, set_context
from acai.tools import tracker


class _Resp:
    def __init__(self, data, status=200):
        self._data, self.status_code = data, status

    def json(self):
        return self._data


@pytest.fixture
def fake(monkeypatch):
    state = {"columns": {"backlog": [], "done": []}, "posts": []}

    def get(url, params=None, timeout=0):
        assert url.endswith("/tracker/projects/proj/board")
        return _Resp({"columns": state["columns"]})

    def post(url, json=None, timeout=0):
        state["posts"].append((url, json))
        if url.endswith("/tasks"):
            return _Resp({"id": "newticket1234", "status": "backlog"}, 201)
        return _Resp({}, 201)

    monkeypatch.setattr(tracker.http, "get", get)
    monkeypatch.setattr(tracker.http, "post", post)
    return state


@pytest.fixture
def run_ctx():
    ctx = WorkerContext.from_work(
        {"project": "proj", "ticket": "parent123456", "role": "solver"},
        client=OrchestratorClient("http://x/agent"))
    token = set_context(ctx)
    yield ctx
    reset_context(token)


DESC = "src/a.cpp:12 crashes on empty input: run `lython rvm empty.py`, SIGSEGV."


def test_files_and_links_to_the_ticket(fake, run_ctx):
    r = json.loads(tracker.file_ticket("Crash on empty input in a.cpp", DESC))
    assert r["filed"] and r["id"] == "newticket1234"
    (url, body), (nurl, note) = fake["posts"]
    assert url == "http://x/agent/tracker/projects/proj/tasks"
    assert body["source"] == "parent123456" and body["labels"] == ["found-by-agent"]
    assert body["author"] == "acai/solver" and "Found while working parent123456" in body["description"]
    assert nurl.endswith("/tasks/parent123456/notes") and "newticke:" in note["body"]


def test_open_duplicate_is_not_filed(fake, run_ctx):
    fake["columns"]["backlog"].append({"id": "old1", "title": "crash on empty input in a.cpp"})
    r = json.loads(tracker.file_ticket("Crash on empty input in A.cpp!", DESC))
    assert r["filed"] is False and r["duplicate"] == "old1" and not fake["posts"]


def test_done_ticket_with_same_title_is_no_duplicate(fake, run_ctx):
    fake["columns"]["done"].append({"id": "old1", "title": "Crash on empty input in a.cpp"})
    assert json.loads(tracker.file_ticket("Crash on empty input in a.cpp", DESC))["filed"]


def test_cap_per_ticket(fake, run_ctx):
    fake["columns"]["backlog"] += [{"id": f"t{i}", "title": f"other thing {i}",
                                    "ext": {"source": "parent123456"}} for i in range(3)]
    r = json.loads(tracker.file_ticket("Yet another unrelated problem", DESC))
    assert "max 3" in r["error"] and not fake["posts"]


def test_needs_a_real_description(fake, run_ctx):
    assert "error" in json.loads(tracker.file_ticket("Crash", "it crashes"))


def test_outside_a_project_run(fake):
    assert "project run" in json.loads(tracker.file_ticket("Crash somewhere", DESC))["error"]


@pytest.mark.parametrize("a,b,same", [
    ("Crash in lexer on tabs", "crash in lexer on tabs", True),
    ("Sema misses forward refs in class bodies", "sema misses forward refs in class bodies (methods)", True),
    ("Crash in lexer", "Crash in parser", False),
])
def test_similar(a, b, same):
    assert tracker._similar(a, b) is same
