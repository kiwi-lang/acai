"""TaskGraph pieces shared by tool_loop and the agent-loop nodes:
execute_tool_call, ask_user, approval resume, usage tracking and the
model-options merge in prepare()."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from acai.orchestrator.agent_store import AgentDef
from acai.orchestrator.input_queue import InputQueue
from acai.tasks.graph import ToolCallOutcome, approval_element, is_affirmative

from .loop_helpers import FakeTools, answer_when_asked, make_graph, tool_call


def test_is_affirmative():
    for yes in ("yes", "Y", " Approve. ", "ok!", "run", "1"):
        assert is_affirmative(yes)
    for no in ("no", "", None, "deny", "maybe"):
        assert not is_affirmative(no)


def test_approval_element():
    ui = approval_element("shell_run", {"cmd": "x" * 1000}, "c9")
    assert ui["type"] == "confirm" and ui["id"] == "approve-c9" and ui["tool"] == "shell_run"
    assert ui["message"].startswith("Allow `shell_run` to run?") and ui["message"].endswith("…")
    assert [o["label"] for o in ui["options"]] == ["Approve", "Deny"]
    assert approval_element("t", {}, question="Sure?")["message"] == "Sure?"
    assert approval_element("t", {})["id"] == "approve-t"


def test_outcome_is_error():
    assert ToolCallOutcome(result="[Tool error] x").is_error
    assert ToolCallOutcome(result="[Denied by user]").is_error
    assert not ToolCallOutcome(result="fine").is_error


async def _run(graph, call, **kw):
    out = ToolCallOutcome()
    events = [ev async for ev in graph.execute_tool_call(call, out=out, **kw)]
    return out, events


@pytest.mark.asyncio
class TestExecuteToolCall:
    async def test_empty_name(self, graph_deps):
        g = make_graph(graph_deps)
        out, events = await _run(g, {"id": "c1", "function": {"name": "", "arguments": "{}"}})
        assert out.result.startswith("[Tool error]") and out.tool_msg["tool_call_id"] == "c1"
        assert [e["event_type"] for e in events] == ["tool_start", "tool_end"]

    async def test_dispatch_error_and_prefix(self, graph_deps):
        g = make_graph(graph_deps)

        async def boom(name, args, **kw):
            raise RuntimeError("nope")

        g.dispatch_tool = boom
        out, events = await _run(g, tool_call("fs_read", {"p": 1}), event_prefix="sub")
        assert out.result == "[Tool error] RuntimeError: nope"
        assert [e["event_type"] for e in events] == ["sub_tool_start", "sub_tool_end"]
        assert out.args == {"p": 1}

    async def test_truncation(self, graph_deps):
        import acai.tasks.graph as graph_mod

        g = make_graph(graph_deps)
        FakeTools({"big": lambda a: "x" * (graph_mod._MAX_TOOL_RESULT_CHARS + 50)}).install(g)
        out, _ = await _run(g, tool_call("big"))
        assert out.result.endswith(graph_mod._TOOL_RESULT_TRUNCATION_MSG)

    async def test_subagent_tool(self, graph_deps):
        g = make_graph(graph_deps)

        async def handle(name, args, events):
            events.append({"event_type": "subagent_start", "data": {}})
            return f"sub:{args['task']}"

        g._handle_subagent_tool = handle
        out, events = await _run(g, tool_call("subagent_run_task", {"task": "t"}))
        assert out.result == "sub:t"
        assert "subagent_start" in [e["event_type"] for e in events]

        async def fail(name, args, events):
            raise ValueError("bad")

        g._handle_subagent_tool = fail
        out, _ = await _run(g, tool_call("subagent_run_task", {}))
        assert out.result == "[Tool error] ValueError: bad"

    async def test_rows_persisted(self, graph_deps, chat_store):
        conv = chat_store.create(title="rows")
        g = make_graph(graph_deps, conversation=conv.id)
        FakeTools({"fs_read": lambda a: "content"}).install(g)
        await _run(g, tool_call("fs_read", {"p": "a"}))
        rows = [m for m in chat_store.read(conv.id) if m["role"] in ("tool_call", "tool_result")]
        assert [r["role"] for r in rows] == ["tool_call", "tool_result"]
        assert json.loads(rows[0]["content"]) == {"tool": "fs_read", "args": {"p": "a"}}
        # persist=False writes nothing
        await _run(g, tool_call("fs_read"), persist=False)
        assert len([m for m in chat_store.read(conv.id) if m["role"] == "tool_result"]) == 1

    async def test_interaction_tool_waits_and_checkpoints(self, graph_deps, chat_store):
        conv = chat_store.create(title="interact")
        queue = InputQueue()
        g = make_graph(graph_deps, conversation=conv.id, input_queue=queue)
        widget = {"type": "ask", "id": "q1", "question": "Pick?", "options": []}
        FakeTools({"interaction_ask_user": lambda a: json.dumps({"ui_element": widget})}).install(g)
        seen = {}

        async def answer():
            import asyncio
            for _ in range(200):
                await asyncio.sleep(0.01)
                if queue.has_pending(conv.id):
                    seen["cp"] = chat_store.load_checkpoint(conv.id)
                    queue.submit_input(conv.id, {"text": "B"})
                    return

        import asyncio
        task = asyncio.create_task(answer())
        out, events = await _run(g, tool_call("interaction_ask_user", {"question": "Pick?"}),
                                 checkpoint=lambda: {"payload": {"messages": []}})
        await task
        assert out.result == "B"
        assert seen["cp"]["pending_interaction"]["tool_name"] == "interaction_ask_user"
        assert [e["event_type"] for e in events] == [
            "tool_start", "interaction", "waiting_for_input", "tool_end"]
        rows = [m["role"] for m in chat_store.read(conv.id)]
        assert rows.count("tool_call") == 1 and rows.count("tool_result") == 1

    async def test_interaction_tool_non_widget_result(self, graph_deps, chat_store):
        conv = chat_store.create(title="no widget")
        g = make_graph(graph_deps, conversation=conv.id, input_queue=InputQueue())
        FakeTools({"interaction_notify": lambda a: "not json"}).install(g)
        out, _ = await _run(g, tool_call("interaction_notify"))
        assert out.result == "not json"

    async def test_ask_user_timeout(self, graph_deps, chat_store):
        conv = chat_store.create(title="timeout")

        class Q:
            async def wait_for_input(self, c, r):
                raise TimeoutError

        g = make_graph(graph_deps, conversation=conv.id, input_queue=Q())
        box: dict = {}
        _ = [e async for e in g.ask_user({"type": "ask", "question": "?"}, out=box)]
        assert box["timed_out"] is True and "timed out" in box["answer"]
        headless = make_graph(graph_deps)
        box = {}
        assert [e async for e in headless.ask_user({"type": "ask"}, out=box)] == []
        assert box == {"answer": "", "timed_out": False}


@pytest.mark.asyncio
class TestApprovalResume:
    """A disconnect while an approval prompt was open resumes at the prompt."""

    async def _resume(self, graph_deps, chat_store, answer):
        conv = chat_store.create(title="resume")
        chat_store.save_checkpoint(conv.id, {
            "payload": {"messages": [{"role": "user", "content": "go"}]},
            "tool_round": 1,
            "pending_interaction": {
                "kind": "approval", "tool_name": "shell_run", "tool_args": {"cmd": "ls"},
                "call_id": "c1",
                "ui_element": approval_element("shell_run", {"cmd": "ls"}, "c1")}})
        queue = InputQueue()
        g = make_graph(graph_deps, conversation=conv.id, input_queue=queue)
        tools = FakeTools({"shell_run": lambda a: "file.txt"}).install(g)
        sent = {}

        async def run_with_tools(payload, **kw):
            sent["payload"] = payload
            yield {"event_type": "done", "data": {}}

        g._run_with_tools = run_with_tools
        task = answer_when_asked(queue, conv.id, answer)
        events = [e async for e in g._resume_from_checkpoint()]
        await task
        return events, sent["payload"], tools, chat_store.read(conv.id)

    async def test_approved_runs_tool(self, graph_deps, chat_store):
        events, payload, tools, rows = await self._resume(graph_deps, chat_store, "Approve")
        assert events[0]["data"]["ui_element"]["type"] == "confirm"
        assert payload["messages"][-1] == {"role": "tool", "tool_call_id": "c1",
                                           "content": "file.txt"}
        assert tools.calls[0][:2] == ("shell_run", {"cmd": "ls"})
        assert rows[-1]["role"] == "tool_result" and rows[-1]["content"] == "file.txt"

    async def test_denied_skips_tool(self, graph_deps, chat_store):
        events, payload, tools, rows = await self._resume(graph_deps, chat_store, "no thanks")
        assert payload["messages"][-1]["content"] == "[Denied by user] no thanks"
        assert tools.calls == []

    async def test_approved_tool_error(self, graph_deps, chat_store, monkeypatch):
        conv = chat_store.create(title="resume err")
        chat_store.save_checkpoint(conv.id, {
            "payload": {"messages": []},
            "pending_interaction": {"kind": "approval", "tool_name": "t", "tool_args": {},
                                    "call_id": "c1"}})
        queue = InputQueue()
        g = make_graph(graph_deps, conversation=conv.id, input_queue=queue)

        async def boom(name, args, **kw):
            raise OSError("disk")

        g.dispatch_tool = boom
        sent = {}

        async def run_with_tools(payload, **kw):
            sent["p"] = payload
            yield {"event_type": "done", "data": {}}

        g._run_with_tools = run_with_tools
        task = answer_when_asked(queue, conv.id, "yes")
        events = [e async for e in g._resume_from_checkpoint()]
        await task
        # without a saved ui_element the ask widget is rebuilt from the args
        assert events[0]["data"]["ui_element"]["type"] == "ask"
        assert sent["p"]["messages"][-1]["content"] == "[Tool error] OSError: disk"


class TestUsage:
    def test_record_usage(self, graph_deps):
        g = make_graph(graph_deps)
        g._record_usage({"messages": []}, {"input_tokens": 10, "output_tokens": 5}, 0)
        g._record_usage({"messages": [{"role": "user", "content": "x" * 400}]},
                        {"prompt_tokens": "bad", "output_tokens": "bad"}, 7)
        assert g.usage["calls"] == 2 and g.usage["output_tokens"] == 12
        assert g.usage["input_tokens"] > 10  # estimated when the server sent nothing usable

    def test_record_cost_adds_to_usage(self, graph_deps, chat_store):
        conv = chat_store.create(title="cost")
        g = make_graph(graph_deps, conversation=conv.id)
        payload = {"messages": [{"role": "user", "content": "hi"}],
                   "_routed_entry": {"price_input": 1_000_000, "price_output": 1_000_000}}
        g._record_cost(payload, {"output_tokens": 2})
        assert g.usage["cost_usd"] > 2
        g._record_cost({"messages": []}, {"output_tokens": 2})  # no routed entry: no cost
        assert g.usage["cost_usd"] < 100

    @pytest.mark.asyncio
    async def test_mock_worker_usage(self, load_balancer, graph_deps):
        from acai.tasks.dynamic import DynamicGraph

        async with load_balancer.acquire() as worker:
            g = DynamicGraph(worker, **graph_deps)
            payload = g.prepare("default", {"message": "hello"})
            _ = [e async for e in g.dispatch(payload)]
        assert g.usage["calls"] == 1 and g.usage["output_tokens"] > 0


class TestPrepareOptions:
    def test_overrides_then_options(self, graph_deps, agent_store):
        agent_store.save(AgentDef(name="tuned", model_overrides={
            "temperature": 0.2, "max_tokens": 100, "unknown_key": 1}))
        g = make_graph(graph_deps)
        p = g.prepare("tuned", {"message": "hi"}, options={"temperature": 0.9, "seed": 3})
        assert p["sampling"] == {"temperature": 0.9, "max_tokens": 100, "seed": 3}
        agent_store.save(AgentDef(name="bare"))
        assert "sampling" not in g.prepare("bare", {"message": "hi"})

    def test_grammar_with_tools_is_audited(self, graph_deps, agent_store):
        agent_store.save(AgentDef(name="gt", tools=["fs_read"],
                                  model_overrides={"grammar": "root ::= \"x\""}))
        reg = MagicMock()
        reg.mcp_definitions.side_effect = lambda namespaces=None, **kw: (
            [] if namespaces else [{"function": {"name": "fs_read", "description": "d",
                                                 "parameters": {}}}])
        g = make_graph(graph_deps, )
        g.tool_registry = reg
        g.audit = MagicMock()
        p = g.prepare("gt", {"message": "hi"})
        # exact tool name resolved through the full listing
        assert [t["function"]["name"] for t in p["tools"]] == ["fs_read"]
        assert p["sampling"]["grammar"]
        names = [c.args[0] for c in g.audit.record.call_args_list]
        assert "options.grammar_with_tools" in names


@pytest.mark.asyncio
class TestParkedApproval:
    """Nobody connected: the approval parks; the stored answer resumes it."""

    def _checkpoint(self, chat_store, title, extra_calls=()):
        conv = chat_store.create(title=title)
        calls = [{"id": "c1", "type": "function",
                  "function": {"name": "shell_run", "arguments": '{"cmd": "ls"}'}}]
        calls += [{"id": cid, "type": "function", "function": {"name": "t", "arguments": "{}"}}
                  for cid in extra_calls]
        chat_store.save_checkpoint(conv.id, {
            "payload": {"messages": [{"role": "user", "content": "go"},
                                     {"role": "assistant", "content": "", "tool_calls": calls}]},
            "tool_round": 0,
            "pending_interaction": {
                "kind": "approval", "tool_name": "shell_run", "tool_args": {"cmd": "ls"},
                "call_id": "c1",
                "ui_element": approval_element("shell_run", {"cmd": "ls"}, "c1")}})
        return conv

    def _graph(self, graph_deps, conv, sent):
        g = make_graph(graph_deps, conversation=conv.id)   # no input queue
        tools = FakeTools({"shell_run": lambda a: "file.txt"}).install(g)

        async def run_with_tools(payload, **kw):
            sent["payload"] = payload
            yield {"event_type": "done", "data": {}}

        g._run_with_tools = run_with_tools
        return g, tools

    async def test_parks_again_without_an_answer(self, graph_deps, chat_store):
        from acai.orchestrator.approvals import RunParked

        conv = self._checkpoint(chat_store, "parked")
        g, tools = self._graph(graph_deps, conv, {})
        with pytest.raises(RunParked) as info:
            [e async for e in g._resume_from_checkpoint()]
        assert info.value.request_id == "approve-c1" and tools.calls == []
        assert chat_store.load_checkpoint(conv.id)["pending_interaction"]["call_id"] == "c1"

    async def test_stored_answer_runs_the_tool(self, graph_deps, chat_store):
        from acai.orchestrator.approvals import apply_answer, pending_question

        conv = self._checkpoint(chat_store, "answered", extra_calls=("c2",))
        assert pending_question(chat_store, conv.id)["kind"] == "approval"
        assert apply_answer(chat_store, conv.id, "yes")
        sent = {}
        g, tools = self._graph(graph_deps, conv, sent)
        [e async for e in g._resume_from_checkpoint()]
        assert tools.calls[0][:2] == ("shell_run", {"cmd": "ls"})
        msgs = sent["payload"]["messages"]
        assert msgs[-2] == {"role": "tool", "tool_call_id": "c1", "content": "file.txt"}
        # the call after the parked one gets a "not run" result
        assert msgs[-1]["tool_call_id"] == "c2" and msgs[-1]["content"].startswith("[Not run]")

    async def test_stored_denial_skips_the_tool(self, graph_deps, chat_store):
        from acai.orchestrator.approvals import apply_answer

        conv = self._checkpoint(chat_store, "denied")
        apply_answer(chat_store, conv.id, "no")
        sent = {}
        g, tools = self._graph(graph_deps, conv, sent)
        [e async for e in g._resume_from_checkpoint()]
        assert tools.calls == []
        assert sent["payload"]["messages"][-1]["content"] == "[Denied by user] no"


@pytest.mark.asyncio
async def test_resume_keeps_the_agents_sandbox(graph_deps):
    """A run resumed after a restart skips prepare(): it must still send its tools to the
    sandbox (they ran on the host before, 2026-12-29)."""
    g = make_graph(graph_deps, conversation="resumed-run")
    assert g._agent_uses_sandbox is False
    [e async for e in g._resume_from_checkpoint(work={"agent": "default", "project": "p"})]
    agent_def = g.agent("default")
    assert g._agent_uses_sandbox is bool(agent_def and agent_def.uses_sandbox)
