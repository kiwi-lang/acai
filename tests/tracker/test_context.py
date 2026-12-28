"""Ticket context: runs distilled into short notes the next run reads."""

from __future__ import annotations

import time

from acai.tracker import context as ctxmod
from tests.tracker.test_tracker import env  # noqa: F401  (fixture)


class FakeLLM:
    def __init__(self, reply="## Facts\n- `src/sema.cpp` owns the cache"):
        self.reply, self.calls = reply, []

    def complete(self, messages, **kw):
        self.calls.append((messages, kw))
        return f"<think>hmm</think>\n```markdown\n{self.reply}\n```"


RUN = [
    {"role": "user", "content": "# Ticket abc: the long ticket prompt"},
    {"role": "assistant", "content": "Reading the cache code."},
    {"role": "tool_call", "name": "filesystem_read_file", "content": '{"path": "src/sema.cpp"}'},
    {"role": "tool_result", "name": "filesystem_read_file", "content": "x" * 5000},
    {"role": "assistant", "content": "Done: the cache is per thread now."},
]


def test_condense_run_keeps_words_clips_results():
    text = ctxmod.condense_run(RUN)
    assert "long ticket prompt" not in text                 # the prompt is known already
    assert "[agent] Reading the cache code." in text and "per thread now" in text
    assert '→ filesystem_read_file({"path": "src/sema.cpp"})' in text
    assert "…[4600 chars]" in text
    big = ctxmod.condense_run(RUN * 200, budget=4000)
    assert "of the run left out" in big and len(big) < 4200


def test_clean_reply_strips_reasoning_and_fence():
    assert ctxmod.clean_reply("<think>x</think>\n```md\n## Facts\n- a\n```") == "## Facts\n- a"
    assert len(ctxmod.clean_reply("y" * 20000)) <= ctxmod.MAX_CHARS + 40


def test_distill_run_updates_context_and_prompt(env):  # noqa: F811
    svc, _, _ = env
    t = svc.create("p", "Cache", "the cache is shared", state="ready")
    llm = FakeLLM()
    svc.distill_run(t.id, llm, RUN, run=1, role="solver", end_state="review")
    ctx = svc.context(t.id)
    assert ctx["text"].startswith("## Facts") and ctx["run"] == 1 and not ctx["busy"]
    sent = llm.calls[0][0][1]["content"]
    assert "(none yet)" in sent and "left the ticket in review" in sent
    assert llm.calls[0][1]["enable_thinking"] is False
    # the next run reads it; a second run sees the current notes
    wf = svc.workflow("p")
    prompt = svc.run_prompt(svc.queue.get(t.id), wf.role("solver"), "/tmp/x")
    assert "What earlier runs on this ticket learned" in prompt and "owns the cache" in prompt
    svc.distill_run(t.id, FakeLLM("## Facts\n- updated"), RUN, run=2)
    assert svc.context(t.id)["text"].strip() == "## Facts\n- updated"


def test_context_routes(env, tmp_path):  # noqa: F811
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from acai.orchestrator.chat import ChatStore
    from acai.orchestrator.routes.tracker import create_tracker_router

    svc, _, _ = env
    chat = ChatStore(str(tmp_path / "ws"))
    t = svc.create("p", "Cache", state="ready")
    llm = FakeLLM()
    app = FastAPI()
    app.include_router(create_tracker_router(svc, lambda x: {"id": x.id}, chat,
                                             llm_factory=lambda: llm))
    c = TestClient(app)
    assert c.post(f"/tracker/tasks/{t.id}/context/rebuild").status_code == 409   # no run yet
    chat.save_task_conversation("p", t.id, RUN)
    chat.save_task_conversation("p", t.id, RUN, meta={"role": "solver", "end_state": "review"})
    assert c.post(f"/tracker/tasks/{t.id}/context/rebuild").json() == {"started": True, "runs": 2}
    for _ in range(100):
        got = c.get(f"/tracker/tasks/{t.id}/context").json()
        if got["run"] == 2 and not got["busy"]:
            break
        time.sleep(0.05)
    assert got["run"] == 2 and "owns the cache" in got["text"] and len(llm.calls) == 2
    put = c.put(f"/tracker/tasks/{t.id}/context", json={"text": "## Open\n- by hand"}).json()
    assert put["text"].strip() == "## Open\n- by hand"


def test_rebuild_reports_progress(env, tmp_path):  # noqa: F811
    import threading
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from acai.orchestrator.chat import ChatStore
    from acai.orchestrator.routes.tracker import create_tracker_router

    svc, _, _ = env
    chat = ChatStore(str(tmp_path / "ws"))
    t = svc.create("p", "Cache", state="ready")
    gate = [threading.Event() for _ in range(3)]

    class GatedLLM(FakeLLM):
        def complete(self, *a, **kw):  # one call per run, held until released
            gate[len(self.calls)].wait(5)
            return super().complete(*a, **kw)

    llm = GatedLLM()
    app = FastAPI()
    app.include_router(create_tracker_router(svc, lambda x: {"id": x.id}, chat, llm_factory=lambda: llm))
    c = TestClient(app)
    for _ in range(3):
        chat.save_task_conversation("p", t.id, RUN)
    assert c.post(f"/tracker/tasks/{t.id}/context/rebuild").json()["runs"] == 3
    got = c.get(f"/tracker/tasks/{t.id}/context").json()
    assert got["busy"] and got["progress"]["total"] == 3 and got["progress"]["done"] == 0
    assert c.post(f"/tracker/tasks/{t.id}/context/rebuild").status_code == 409
    gate[0].set()
    for _ in range(100):
        got = c.get(f"/tracker/tasks/{t.id}/context").json()
        if (got["progress"] or {}).get("done") == 1:
            break
        time.sleep(0.02)
    assert got["busy"] and got["progress"]["done"] == 1
    gate[1].set()
    gate[2].set()
    for _ in range(100):
        got = c.get(f"/tracker/tasks/{t.id}/context").json()
        if not got["busy"]:
            break
        time.sleep(0.02)
    assert not got["busy"] and got["progress"] is None and got["run"] == 3
