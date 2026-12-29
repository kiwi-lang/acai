"""Runs are folded into the ticket context in order; failed ones are retried and noted."""

from __future__ import annotations

import requests

from acai.tracker import context_updater as cu
from tests.tracker.test_context import RUN, FakeLLM
from tests.tracker.test_tracker import env  # noqa: F401  (fixture)


class FakeChat:
    """Saved runs as conv_<n>.json paths; every run has the same messages."""

    def __init__(self, runs=(1, 2, 3)):
        self.runs = list(runs)

    def task_history(self, project, task_id):
        return [f"/x/{project}/{task_id}/conv_{n}.json" for n in self.runs]

    def read_task_conversation(self, path):
        return RUN


class Flaky:
    """An LLM factory whose client raises *exc* for the first *fails* calls."""

    def __init__(self, exc, fails, reply="## Facts\n- run"):
        self.exc, self.fails, self.calls = exc, fails, 0
        self.reply = reply

    def __call__(self):
        outer = self

        class LLM(FakeLLM):
            def complete(self, messages, **kw):
                outer.calls += 1
                if outer.calls <= outer.fails:
                    raise outer.exc
                return super().complete(messages, **kw)
        return LLM(f"{self.reply} {self.calls}")


def _notes(svc, tid):
    return [n.body for n in svc.queue.notes(tid) if n.kind == cu.NOTE_KIND]


def test_runs_fold_in_order_with_a_note_each(env):  # noqa: F811
    svc, _, _ = env
    t = svc.create("p", "Cache", "x", state="ready")
    up = cu.ContextUpdater(svc, FakeChat(), lambda: FakeLLM())
    up.submit(t.id, 1, role="solver", end_state="review")
    up.submit(t.id, 2, role="solver", end_state="blocked")
    up.submit(t.id, 2)                               # twice: queued once
    assert [p["run"] for p in up.pending(t.id)] == [1, 2]
    assert up.process_once()
    assert up.pending(t.id) == [] and "context_pending" not in (svc.queue.get(t.id).ext or {})
    assert svc.context(t.id)["run"] == 2
    notes = _notes(svc, t.id)
    assert notes[0].startswith("Context updated from run 1 (solver, ended review): 0 →")
    assert notes[1].startswith("Context unchanged by run 2 (solver, ended blocked)")


def test_unreachable_model_keeps_the_run_and_retries(env):  # noqa: F811
    svc, _, _ = env
    t = svc.create("p", "Cache", "x", state="ready")
    llm = Flaky(requests.ConnectionError("Connection refused"), fails=3)
    up = cu.ContextUpdater(svc, FakeChat(), llm)
    up.max_attempts = 2                              # not counted for a model that is down
    up.submit(t.id, 1, role="solver")
    up.submit(t.id, 2, role="solver")
    for _ in range(3):
        assert up.process_once() is False            # down: stop the pass
    pending = up.pending(t.id)
    assert [p["run"] for p in pending] == [1, 2] and pending[0]["attempts"] == 3
    assert len(_notes(svc, t.id)) == 1 and "retried once the model answers" in _notes(svc, t.id)[0]
    assert up.process_once() is True                 # back: both runs, in order
    assert up.pending(t.id) == []
    notes = _notes(svc, t.id)
    assert "run 1" in notes[1] and "Retried after 3 failed attempt(s)" in notes[1]
    assert "run 2" in notes[2] and "Retried" not in notes[2]


def test_other_errors_give_up(env):  # noqa: F811
    svc, _, _ = env
    t = svc.create("p", "Cache", "x", state="ready")
    up = cu.ContextUpdater(svc, FakeChat(), Flaky(ValueError("bad reply"), fails=99))
    up.max_attempts = 2
    up.submit(t.id, 1)
    assert up.process_once() is True and up.pending(t.id)[0]["attempts"] == 1
    up.process_once()
    assert up.pending(t.id) == []
    assert "given up after 2 attempts: ValueError: bad reply" in _notes(svc, t.id)[-1]


def test_unsaved_run_is_skipped_and_pending_survives_a_restart(env):  # noqa: F811
    svc, _, _ = env
    t = svc.create("p", "Cache", "x", state="ready")
    first = cu.ContextUpdater(svc, FakeChat(runs=[1]), lambda: FakeLLM())
    first.submit(t.id, 5)                            # never saved
    first.submit(t.id, 1)
    # a new server finds the pending runs in the ticket
    again = cu.ContextUpdater(svc, FakeChat(runs=[1]), lambda: FakeLLM())
    again._tickets = {x.id for x in svc.queue.list() if (x.ext or {}).get(cu.PENDING_KEY)}
    assert again.process_once() and again.pending(t.id) == []
    notes = _notes(svc, t.id)
    assert "run 5 skipped" in notes[0] and "updated from run 1" in notes[1]


def test_is_unreachable():
    assert cu.is_unreachable(ConnectionRefusedError())
    assert cu.is_unreachable(requests.ConnectionError("x"))
    try:
        try:
            raise ConnectionRefusedError(111, "Connection refused")
        except OSError as e:
            raise RuntimeError("LLM call failed") from e
    except RuntimeError as wrapped:
        assert cu.is_unreachable(wrapped)
    assert not cu.is_unreachable(ValueError("bad"))
