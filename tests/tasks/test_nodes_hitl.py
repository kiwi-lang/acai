"""Ask User / Approve / Notify, the memory nodes, and pausing a workflow at a question."""

from __future__ import annotations

import pytest

from acai.orchestrator.approvals import RunParked, apply_answer
from acai.orchestrator.input_queue import InputQueue
from acai.tasks.nodes_hitl import (
    ApproveNode,
    AskUserNode,
    ForgetMemoryNode,
    MemorySearchNode,
    MemorySyncNode,
    NotifyNode,
    _options,
)

from .loop_helpers import answer_when_asked, collect, make_graph, run_node, types


def test_options_forms():
    assert _options('["a", {"id": "x", "label": "B"}, {"id": "y"}, 3]') == [
        {"id": "opt0", "label": "a"}, {"id": "x", "label": "B"}]
    assert _options(None) == []


@pytest.mark.asyncio
class TestAskUser:
    async def test_headless_uses_default(self, graph_deps):
        r = await run_node(AskUserNode(), make_graph(graph_deps),
                           data={"question": "?", "default": "fallback"})
        assert r["out"] == {"answer": "fallback", "timed_out": False}

    async def test_interactive(self, graph_deps, chat_store, stream_tracker):
        conv = chat_store.create(title="ask")
        queue = InputQueue()
        g = make_graph(graph_deps, conversation=conv.id, input_queue=queue)
        task = answer_when_asked(queue, conv.id, "blue")
        r = await run_node(AskUserNode(), g, data={"question": "Colour?", "options": "red, blue",
                                                   "context": {"why": "theme"}})
        await task
        assert r["out"]["answer"] == "blue"
        ui = r["events"][0]["data"]["ui_element"]
        assert ui["options"][1]["label"] == "blue" and '"why"' in ui["context"]
        assert [e["event_type"] for e in r["events"]] == ["interaction", "waiting_for_input"]

    async def test_timeout(self, graph_deps, chat_store):
        conv = chat_store.create(title="ask timeout")

        class SlowQueue:
            async def wait_for_input(self, conv_id, request):
                raise TimeoutError

        g = make_graph(graph_deps, conversation=conv.id, input_queue=SlowQueue())
        # A stored conversation parks: the question waits on the Approvals page.
        with pytest.raises(RunParked) as info:
            await run_node(AskUserNode(), g, data={"question": "?"})
        assert info.value.request_id == "ask-n1"
        assert "timeout" in info.value.reason

    async def test_timeout_without_a_stored_conversation(self, graph_deps):
        class SlowQueue:
            async def wait_for_input(self, conv_id, request):
                raise TimeoutError

        g = make_graph(graph_deps, conversation="ephemeral-x", input_queue=SlowQueue())
        r = await run_node(AskUserNode(), g, data={"question": "?"})
        assert r["out"]["timed_out"] is True and "timed out" in r["out"]["answer"]

    async def test_headless_without_default_parks(self, graph_deps, chat_store):
        conv = chat_store.create(title="ask parked")
        g = make_graph(graph_deps, conversation=conv.id)
        with pytest.raises(RunParked):
            await run_node(AskUserNode(), g, data={"question": "Colour?"})

    async def test_preset_answer_is_used(self, graph_deps):
        g = make_graph(graph_deps)
        g.preset_answers["ask-n1"] = "green"
        r = await run_node(AskUserNode(), g, data={"question": "Colour?", "default": "x"})
        assert r["out"] == {"answer": "green", "timed_out": False} and not g.preset_answers


@pytest.mark.asyncio
class TestApprove:
    async def test_headless_default_denies(self, graph_deps):
        r = await run_node(ApproveNode(), make_graph(graph_deps), data={"details": {"cmd": "ls"}})
        assert r["out"]["_exec"] == "exec_denied" and r["out"]["approved"] is False

    async def test_headless_can_approve(self, graph_deps):
        r = await run_node(ApproveNode(), make_graph(graph_deps), data={"headless": "approve"})
        assert r["out"]["_exec"] == "exec_approved"

    async def test_interactive_both_ways(self, graph_deps, chat_store):
        conv = chat_store.create(title="approve")
        queue = InputQueue()
        g = make_graph(graph_deps, conversation=conv.id, input_queue=queue)
        task = answer_when_asked(queue, conv.id, "Approve", "Deny")
        ok = await run_node(ApproveNode(), g, data={"message": "Run?", "details": "x" * 2000})
        no = await run_node(ApproveNode(), g, data={"message": "Run?"})
        await task
        assert ok["out"]["_exec"] == "exec_approved" and no["out"]["_exec"] == "exec_denied"
        assert ok["events"][0]["data"]["ui_element"]["message"].endswith("…")
        assert no["out"]["comment"] == "Deny"


@pytest.mark.asyncio
async def test_notify(graph_deps, stream_tracker):
    g = make_graph(graph_deps, conversation="c1")
    r = await run_node(NotifyNode(), g, data={"message": "hi", "level": "loud"})
    ui = r["events"][0]["data"]["ui_element"]
    assert ui == {"type": "notify", "message": "hi", "level": "info", "title": ""}


@pytest.mark.asyncio
class TestPauseResume:
    """A workflow paused at Approve resumes there on the next turn."""

    def _spec(self):
        return {"id": "pause-wf", "nodes": [
            {"id": "s", "type": "start", "data": {}},
            {"id": "v", "type": "set_variable", "data": {"name": "seen", "value": "before"}},
            {"id": "a", "type": "approve", "data": {"message": "Go on?"}},
            {"id": "yes", "type": "print", "data": {"label": "Approved"}},
            {"id": "no", "type": "print", "data": {"label": "Denied"}}],
            "edges": [
                {"id": "1", "source": "s", "target": "v", "sourceHandle": "exec_out", "type": "exec"},
                {"id": "2", "source": "v", "target": "a", "sourceHandle": "exec_out", "type": "exec"},
                {"id": "3", "source": "a", "target": "yes", "sourceHandle": "exec_approved",
                 "type": "exec"},
                {"id": "4", "source": "a", "target": "no", "sourceHandle": "exec_denied",
                 "type": "exec"},
                {"id": "d", "source": "v", "target": "yes", "sourceHandle": "data_value",
                 "targetHandle": "data_value", "type": "data"}]}

    async def test_checkpoint_saved_then_cleared(self, graph_deps, chat_store):
        conv = chat_store.create(title="pause")
        queue = InputQueue()
        g = make_graph(graph_deps, conversation=conv.id, input_queue=queue)
        seen = {}

        async def answer():
            import asyncio
            for _ in range(200):
                await asyncio.sleep(0.01)
                if queue.has_pending(conv.id):
                    seen["cp"] = chat_store.load_checkpoint(conv.id)
                    queue.submit_input(conv.id, {"text": "yes"})
                    return

        import asyncio
        task = asyncio.create_task(answer())
        events = await collect(g, {"workflow_spec": self._spec(), "message": "go"})
        await task
        state = seen["cp"]["workflow_resume"]
        assert state["node_id"] == "a" and state["workflow_id"] == "pause-wf"
        assert state["variables"] == {"seen": "before"}
        assert chat_store.load_checkpoint(conv.id) is None
        assert any(e["event_type"] == "print" and e["data"]["label"] == "Approved" for e in events)

    async def test_resume_after_disconnect(self, graph_deps, chat_store):
        conv = chat_store.create(title="resume")
        chat_store.save_checkpoint(conv.id, {"workflow_resume": {
            "workflow_id": "pause-wf", "node_id": "a",
            "outputs": {"s": {"message": {"role": "user", "content": "go"}}},
            "produced_at": {"s": 0}, "variables": {"seen": "restored"}, "foreach": [],
            "final_text": ""}})
        queue = InputQueue()
        g = make_graph(graph_deps, conversation=conv.id, input_queue=queue)
        task = answer_when_asked(queue, conv.id, "no")
        work = {"workflow_spec": self._spec(), "message": "next turn"}
        events = await collect(g, work)
        await task
        assert types(events)[:2] == ["workflow_start", "workflow_resume"]
        started = [e["data"]["node_id"] for e in events if e["event_type"] == "node_start"]
        assert started == ["a", "no"]  # Start and Set Variable did not run again
        assert work["_variables"]["seen"] == "restored"
        assert chat_store.load_checkpoint(conv.id) is None

    async def _collect_until_parked(self, g, work):
        events = []
        with pytest.raises(RunParked):
            async for ev in g.run(work):
                events.append(ev)
        return events

    async def test_paused_state_of_other_workflow_dropped(self, graph_deps, chat_store):
        conv = chat_store.create(title="other")
        chat_store.save_checkpoint(conv.id, {"workflow_resume": {"workflow_id": "else",
                                                                 "node_id": "a"}})
        g = make_graph(graph_deps, conversation=conv.id)
        events = await self._collect_until_parked(
            g, {"workflow_spec": self._spec(), "message": "go"})
        assert "workflow_resume" not in types(events)
        # the stale state is gone; the run parked at its own Approve node
        state = chat_store.load_checkpoint(conv.id)["workflow_resume"]
        assert (state["workflow_id"], state["node_id"]) == ("pause-wf", "a")

    async def test_paused_at_missing_node_dropped(self, graph_deps, chat_store):
        conv = chat_store.create(title="gone")
        chat_store.save_checkpoint(conv.id, {"workflow_resume": {"workflow_id": "pause-wf",
                                                                 "node_id": "deleted"}})
        g = make_graph(graph_deps, conversation=conv.id)
        events = await self._collect_until_parked(
            g, {"workflow_spec": self._spec(), "message": "go"})
        assert "workflow_resume" not in types(events)

    async def test_parks_headless_then_resumes_with_the_answer(self, graph_deps, chat_store):
        conv = chat_store.create(title="park")
        g = make_graph(graph_deps, conversation=conv.id)
        await self._collect_until_parked(g, {"workflow_spec": self._spec(), "message": "go"})
        state = chat_store.load_checkpoint(conv.id)["workflow_resume"]
        assert state["request_id"] == "approve-a"

        assert apply_answer(chat_store, conv.id, "yes")
        g2 = make_graph(graph_deps, conversation=conv.id)   # still nobody connected
        events = await collect(g2, {"workflow_spec": self._spec(), "message": ""})
        assert types(events)[:2] == ["workflow_start", "workflow_resume"]
        assert any(e["event_type"] == "print" and e["data"]["label"] == "Approved" for e in events)
        assert chat_store.load_checkpoint(conv.id) is None

    async def test_headless_deny_still_denies(self, graph_deps, chat_store):
        conv = chat_store.create(title="deny")
        spec = self._spec()
        spec["nodes"][2]["data"]["headless"] = "deny"
        g = make_graph(graph_deps, conversation=conv.id)
        events = await collect(g, {"workflow_spec": spec, "message": "go"})
        assert any(e["event_type"] == "print" and e["data"]["label"] == "Denied" for e in events)

    async def test_live_objects_not_saved(self, graph_deps, chat_store):
        from acai.tasks.dynamic import WorkflowSpec

        conv = chat_store.create(title="live")
        g = make_graph(graph_deps, conversation=conv.id)
        g._save_workflow_resume(WorkflowSpec(self._spec()), "a",
                                {"x": {"ok": 1, "stream": object()}}, {"x": 1},
                                {"_variables": {"a": 1, "b": object()}}, [], "")
        state = chat_store.load_checkpoint(conv.id)["workflow_resume"]
        assert state["outputs"] == {"x": {"ok": 1}} and state["variables"] == {"a": 1}
        g._clear_workflow_resume()
        assert chat_store.load_checkpoint(conv.id) is None
        # without a conversation nothing is saved or loaded
        g2 = make_graph(graph_deps)
        g2._save_workflow_resume(WorkflowSpec(self._spec()), "a", {}, {}, {}, [], "")
        g2._clear_workflow_resume()
        assert g2._load_workflow_resume(WorkflowSpec(self._spec())) is None


@pytest.mark.asyncio
class TestMemoryNodes:
    async def test_search_forget_sync(self, graph_deps, acai_config, monkeypatch):
        from acai.memory import service as memory

        monkeypatch.setenv("ACAI_MEMORY_EMBEDDER", "hash")
        memory.reset_cache()
        ws = acai_config.workspace
        g = make_graph(graph_deps)
        res = memory.remember(ws, "The deploy script lives in tools/deploy.sh and needs sudo.",
                              "deploy-notes")
        assert res["status"] == "stored"
        r = await run_node(MemorySyncNode(), g)
        assert isinstance(r["out"]["report"], dict)
        r = await run_node(MemorySearchNode(), g, inputs={"query": {"content": "deploy script"}},
                           data={"limit": "3", "mode": "weird"})
        assert r["out"]["count"] >= 1 and "deploy" in r["out"]["text"]
        hit = r["out"]["hits"][0]
        assert {"doc_id", "title", "text", "score", "kind", "source", "path"} <= set(hit)
        r = await run_node(MemorySearchNode(), g, inputs={"query": "deploy"}, data={"kind": "note"})
        assert r["out"]["count"] >= 1
        r = await run_node(ForgetMemoryNode(), g, data={"name": "deploy-notes"})
        assert r["out"]["deleted"] is True
        r = await run_node(ForgetMemoryNode(), g, data={"name": "deploy-notes"},
                           work={"project": "p"})
        assert r["out"]["deleted"] is False
        r = await run_node(ForgetMemoryNode(), g, data={})
        assert r["out"]["deleted"] is False
        memory.reset_cache()

    async def test_search_empty_query_and_failure(self, graph_deps, monkeypatch):
        from acai.memory import service as memory

        g = make_graph(graph_deps)
        r = await run_node(MemorySearchNode(), g, inputs={"query": "  "})
        assert r["out"] == {"hits": [], "text": "", "count": 0}

        def boom(*a, **k):
            raise RuntimeError("index broken")

        monkeypatch.setattr(memory, "sync", boom)
        r = await run_node(MemorySearchNode(), g, inputs={"query": "x"})
        assert r["warnings"] and r["out"]["count"] == 0

    async def test_sync_without_project_path(self, graph_deps, monkeypatch):
        from acai.memory import service as memory

        g = make_graph(graph_deps)
        g._resolve_project_path = lambda: (_ for _ in ()).throw(RuntimeError("x"))
        monkeypatch.setattr(memory, "sync", lambda *a, **k: {"ok": True, **k})
        r = await run_node(MemorySyncNode(), g, data={"force": False})
        assert r["out"]["report"]["project_path"] == "" and r["out"]["report"]["force"] is False
