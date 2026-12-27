"""Model option nodes, tool-step nodes, Loop Guard and Shell."""

from __future__ import annotations

import json

import pytest

from acai.orchestrator.input_queue import InputQueue
from acai.tasks import nodes as registry
from acai.tasks.nodes_agent import (
    ApproveToolCallNode,
    AssistantMessageNode,
    GrammarNode,
    HasToolCallsNode,
    LoopGuardNode,
    LoRANode,
    RunToolCallNode,
    RunToolCallsNode,
    SamplingOptionsNode,
    ShellNode,
    SplitToolCallsNode,
    ToolResultNode,
    ToolRoundMessagesNode,
    as_bool,
    as_int,
    as_list,
    normalize_call,
    parse_shell_result,
)

from .loop_helpers import FakeTools, answer_when_asked, make_graph, run_node, tool_call


class TestHelpers:
    def test_as_bool(self):
        assert as_bool(True) and as_bool("yes") and as_bool("1")
        assert not as_bool("no") and not as_bool(None) and as_bool("", True)

    def test_as_int(self):
        assert as_int("3") == 3 and as_int("2.9") == 2 and as_int("x", 5) == 5

    def test_as_list(self):
        assert as_list(None) == [] and as_list([1]) == [1]
        assert as_list('["a", "b"]') == ["a", "b"] and as_list('[bad') == ["[bad"]
        assert as_list("a, b,") == ["a", "b"] and as_list('{"x":1}') == ['{"x":1}']
        assert as_list(3) == [3] and as_list('"[1]"') == ['"[1]"'] and as_list("[1]") == [1]
        assert as_list('["x"]x') == ['["x"]x']

    def test_normalize_call(self):
        c = tool_call("t", {"a": 1})
        assert normalize_call(c) is c
        assert normalize_call({"call": c}) is c
        n = normalize_call({"name": "x", "args": {"b": 2}}, 4)
        assert n["id"] == "call_4" and json.loads(n["function"]["arguments"]) == {"b": 2}
        assert normalize_call({"tool": "y", "arguments": "{}", "id": "q"})["function"] == {
            "name": "y", "arguments": "{}"}
        assert normalize_call("bad") == {}

    def test_parse_shell_result(self):
        assert parse_shell_result('{"stdout": "o", "stderr": "e", "returncode": 2}') == ("o", "e", 2)
        assert parse_shell_result("[Tool error] boom") == ("", "[Tool error] boom", -1)
        assert parse_shell_result("plain") == ("plain", "", 0)
        assert parse_shell_result("[1]") == ("[1]", "", 0)
        assert parse_shell_result('{"error": "timeout", "timeout": 5}') == ("", "timeout after 5 s", 124)


@pytest.mark.asyncio
class TestOptionNodes:
    async def test_sampling_merges_and_filters(self, graph_deps):
        g = make_graph(graph_deps)
        r = await run_node(SamplingOptionsNode(), g, inputs={"options": {"lora": [{"name": "a", "scale": 1}]},
                                                             "temperature": "0.4"},
                           data={"top_k": 20, "reasoning_effort": "high", "seed": ""})
        assert r["out"]["options_out"] == {"lora": [{"name": "a", "scale": 1}], "temperature": 0.4,
                                           "top_k": 20, "reasoning_effort": "high"}

    async def test_grammar_inline_and_root(self, graph_deps):
        g = make_graph(graph_deps)
        r = await run_node(GrammarNode(), g, data={"grammar": 'a ::= "y"', "root": "a"})
        assert r["out"]["options_out"] == {"grammar": 'a ::= "y"', "grammar_root": "a"}

    async def test_grammar_file_from_workflow_dir(self, graph_deps, tmp_path):
        (tmp_path / "g.gbnf").write_text('root ::= "ok"')
        g = make_graph(graph_deps)
        g._workflow_dir = str(tmp_path)
        r = await run_node(GrammarNode(), g, data={"file": "g.gbnf"})
        assert r["out"]["grammar_text"] == 'root ::= "ok"'
        r = await run_node(GrammarNode(), g, data={"file": str(tmp_path / "g.gbnf")})
        assert r["out"]["options_out"]["grammar"] == 'root ::= "ok"'

    async def test_grammar_missing_file_aborts(self, graph_deps):
        g = make_graph(graph_deps)
        r = await run_node(GrammarNode(), g, data={"file": "nope.gbnf"})
        assert r["out"] == {"_abort": True} and r["events"][0]["event_type"] == "error"

    async def test_grammar_empty_warns(self, graph_deps):
        r = await run_node(GrammarNode(), make_graph(graph_deps))
        assert r["warnings"] and r["out"]["options_out"] == {}

    async def test_lora_stacks_and_replaces(self, graph_deps):
        g = make_graph(graph_deps)
        r = await run_node(LoRANode(), g, inputs={"options": {"lora": "a", "temperature": 1}},
                           data={"name": "b", "scale": "0.5"})
        assert r["out"]["options_out"]["lora"] == [{"name": "a", "scale": 1.0},
                                                   {"name": "b", "scale": 0.5}]
        r = await run_node(LoRANode(), g, inputs={"options": r["out"]["options_out"]},
                           data={"name": "a", "scale": "bad"})
        assert r["out"]["options_out"]["lora"] == [{"name": "b", "scale": 0.5},
                                                   {"name": "a", "scale": 1.0}]

    async def test_lora_without_name_warns(self, graph_deps):
        r = await run_node(LoRANode(), make_graph(graph_deps))
        assert r["warnings"] and "lora" not in r["out"]["options_out"]


@pytest.mark.asyncio
class TestOptionsReachTheWorker:
    """Option nodes → agent nodes → prepare → the worker payload."""

    async def test_agent_call_options_in_payload(self, load_balancer, graph_deps, worker_requests):
        spec = {"id": "opts", "nodes": [
            {"id": "s", "type": "start", "data": {}},
            {"id": "sp", "type": "sampling_options", "data": {"temperature": 0.25}},
            {"id": "lo", "type": "lora", "data": {"name": "coder", "scale": 0.5}},
            {"id": "gr", "type": "grammar", "data": {"grammar": 'root ::= "y"'}},
            {"id": "c", "type": "agent_call", "data": {"agent": "default"}},
            {"id": "a", "type": "accumulate", "data": {}},
            {"id": "o", "type": "output", "data": {}}],
            "edges": [
                {"id": "1", "source": "s", "target": "sp", "sourceHandle": "exec_out", "type": "exec"},
                {"id": "2", "source": "sp", "target": "lo", "sourceHandle": "exec_out", "type": "exec"},
                {"id": "3", "source": "lo", "target": "gr", "sourceHandle": "exec_out", "type": "exec"},
                {"id": "4", "source": "gr", "target": "c", "sourceHandle": "exec_out", "type": "exec"},
                {"id": "5", "source": "c", "target": "a", "sourceHandle": "exec_out", "type": "exec"},
                {"id": "6", "source": "a", "target": "o", "sourceHandle": "exec_out", "type": "exec"},
                {"id": "d1", "source": "sp", "target": "lo", "sourceHandle": "data_options_out",
                 "targetHandle": "data_options", "type": "data"},
                {"id": "d2", "source": "lo", "target": "gr", "sourceHandle": "data_options_out",
                 "targetHandle": "data_options", "type": "data"},
                {"id": "d3", "source": "gr", "target": "c", "sourceHandle": "data_options_out",
                 "targetHandle": "data_options", "type": "data"},
                {"id": "d4", "source": "c", "target": "a", "sourceHandle": "data_stream",
                 "targetHandle": "data_stream", "type": "data"}]}
        async with load_balancer.acquire() as worker:
            g = make_graph(graph_deps, worker=worker)
            events = [e async for e in g.run({"workflow_spec": spec, "message": "hi"})]
        assert not [e for e in events if e["event_type"] == "error"]
        sampling = worker_requests[-1]["sampling"]
        assert sampling["temperature"] == 0.25
        assert sampling["lora"] == [{"name": "coder", "scale": 0.5}]
        assert sampling["grammar"] == 'root ::= "y"'
        # the default agent's model_overrides are the base layer
        assert sampling["max_tokens"] == 4096

    async def test_agent_loop_and_simple_agent_accept_options(self, load_balancer, graph_deps,
                                                              worker_requests):
        for ntype in ("agent_loop", "simple_agent", "background_agent"):
            spec = {"id": "o2", "nodes": [
                {"id": "s", "type": "start", "data": {}},
                {"id": "a", "type": ntype, "data": {"agent": "default",
                                                   "options": {"seed": 11}, "persist": False}}],
                "edges": [{"id": "1", "source": "s", "target": "a", "sourceHandle": "exec_out",
                           "type": "exec"}]}
            worker_requests.clear()
            async with load_balancer.acquire() as worker:
                g = make_graph(graph_deps, worker=worker)
                [e async for e in g.run({"workflow_spec": spec, "message": "hi"})]
            assert worker_requests and worker_requests[-1]["sampling"]["seed"] == 11, ntype

    async def test_options_as_json_string(self, graph_deps):
        from acai.tasks.nodes import NodeContext, _options_input

        ctx = NodeContext(graph=None, node_id="n", data={"options": '{"seed": 3}'}, inputs={}, work={})
        assert _options_input(ctx) == {"seed": 3}
        ctx = NodeContext(graph=None, node_id="n", data={"options": "{bad"}, inputs={}, work={})
        assert _options_input(ctx) is None


@pytest.mark.asyncio
class TestToolSteps:
    async def test_has_tool_calls(self, graph_deps):
        g = make_graph(graph_deps)
        r = await run_node(HasToolCallsNode(), g, inputs={"tool_calls": [tool_call("t")]})
        assert r["out"] == {"count": 1, "_exec": "exec_yes"}
        r = await run_node(HasToolCallsNode(), g, inputs={"tool_calls": []})
        assert r["out"]["_exec"] == "exec_no"
        r = await run_node(HasToolCallsNode(), g, inputs={"tool_calls": json.dumps([tool_call("t")])})
        assert r["out"]["count"] == 1
        r = await run_node(HasToolCallsNode(), g, inputs={"tool_calls": "{bad"})
        assert r["out"]["count"] == 0
        r = await run_node(HasToolCallsNode(), g, inputs={"tool_calls": tool_call("t")})
        assert r["out"]["count"] == 1

    async def test_assistant_message(self, graph_deps):
        r = await run_node(AssistantMessageNode(), make_graph(graph_deps),
                           inputs={"text": "hi", "tool_calls": [tool_call("t")]})
        assert r["out"]["message"]["role"] == "assistant" and r["out"]["message"]["tool_calls"]
        r = await run_node(AssistantMessageNode(), make_graph(graph_deps), inputs={})
        assert r["out"]["message"] == {"role": "assistant", "content": None}

    async def test_run_tool_calls_on_mock_worker(self, load_balancer, graph_deps, chat_store):
        conv = chat_store.create(title="run tools")
        async with load_balancer.acquire() as worker:
            g = make_graph(graph_deps, worker=worker, conversation=conv.id)
            r = await run_node(RunToolCallsNode(), g, inputs={
                "tool_calls": [tool_call("t1", call_id="a"), tool_call("fail", call_id="b")],
                "messages": [{"role": "user", "content": "go"}, "junk"], "text": "working"})
        out = r["out"]
        assert [m["role"] for m in out["messages_out"]] == ["user", "assistant", "tool", "tool"]
        assert out["messages_out"][2]["content"] == "result of t1"
        assert out["errors"] == 1 and out["results"][1]["error"] is True
        assert out["_final_reset"] is True
        ev_types = [e["event_type"] for e in r["events"]]
        assert ev_types == ["tool_start", "tool_end", "tool_start", "tool_end"]
        assert all(e["data"]["node_id"] == "n1" for e in r["events"])
        rows = [m["role"] for m in chat_store.read(conv.id)]
        assert rows == ["assistant", "tool_call", "tool_result", "tool_call", "tool_result"]

    async def test_run_tool_calls_round_counter_and_no_assistant(self, graph_deps):
        g = make_graph(graph_deps)
        FakeTools().install(g)
        work: dict = {}
        r = await run_node(RunToolCallsNode(), g, work=work, inputs={
            "tool_calls": [tool_call("t")], "messages": "not a list"},
            data={"include_assistant": False, "persist": False})
        assert [m["role"] for m in r["out"]["messages_out"]] == ["tool"]
        assert "_final_reset" not in r["out"]
        await run_node(RunToolCallsNode(), g, work=work, inputs={"tool_calls": []})
        assert work["_variables"]["_tool_round_n1"] == 2

    async def test_run_tool_calls_with_approval(self, graph_deps, chat_store):
        conv = chat_store.create(title="approve tools")
        queue = InputQueue()
        g = make_graph(graph_deps, conversation=conv.id, input_queue=queue)
        tools = FakeTools().install(g)
        task = answer_when_asked(queue, conv.id, "no")
        r = await run_node(RunToolCallsNode(), g, inputs={"tool_calls": [tool_call("shell_run")]},
                           data={"approval": "risky"})
        await task
        assert r["out"]["results"][0]["decision"] == "denied" and tools.calls == []

    async def test_split_and_run_one(self, graph_deps):
        g = make_graph(graph_deps)
        FakeTools({"t": lambda a: f"got {a['x']}"}).install(g)
        r = await run_node(SplitToolCallsNode(), g, inputs={"tool_calls": [
            tool_call("t", {"x": 1}, "a"), {"function": {"name": "t", "arguments": "{}"}}]})
        calls = r["out"]["calls"]
        assert r["out"]["count"] == 2 and calls[1]["id"] == "call_1"
        r = await run_node(RunToolCallNode(), g, inputs={"call": calls[0]}, data={"persist": False})
        assert r["out"]["message"] == {"role": "tool", "tool_call_id": "a", "content": "got 1"}
        assert r["out"]["tool"] == "t" and r["out"]["is_error"] is False

    async def test_run_one_without_call(self, graph_deps):
        r = await run_node(RunToolCallNode(), make_graph(graph_deps), inputs={"call": None})
        assert r["warnings"] and r["out"]["is_error"] is True

    async def test_tool_result(self, graph_deps):
        r = await run_node(ToolResultNode(), make_graph(graph_deps),
                           inputs={"call": {"id": "z", "name": "t"}, "text": "denied"})
        assert r["out"]["message"] == {"role": "tool", "tool_call_id": "z", "content": "denied"}
        r = await run_node(ToolResultNode(), make_graph(graph_deps), inputs={"call": tool_call("t")})
        assert r["out"]["message"]["content"] == "[Skipped]"

    async def test_split_saves_text_before_the_calls(self, graph_deps, chat_store):
        conv = chat_store.create(title="split")
        g = make_graph(graph_deps, conversation=conv.id)
        r = await run_node(SplitToolCallsNode(), g, inputs={
            "tool_calls": [tool_call("t")], "text": "let me look"})
        assert r["out"]["_final_reset"] is True
        assert [m["content"] for m in chat_store.read(conv.id)] == ["let me look"]
        r = await run_node(SplitToolCallsNode(), g, inputs={"tool_calls": [], "text": "x"})
        assert "_final_reset" not in r["out"]  # no calls: the text is the final reply

    async def test_run_one_with_approval(self, graph_deps, chat_store):
        conv = chat_store.create(title="approve one")
        queue = InputQueue()
        g = make_graph(graph_deps, conversation=conv.id, input_queue=queue)
        tools = FakeTools().install(g)
        task = answer_when_asked(queue, conv.id, "no")
        r = await run_node(RunToolCallNode(), g, inputs={"call": tool_call("shell_run")},
                           data={"approval": "risky"})
        await task
        assert r["out"]["decision"] == "denied" and tools.calls == []
        assert r["out"]["message"]["content"].startswith("[Denied by user]")

    async def test_loop_guard(self, graph_deps):
        g = make_graph(graph_deps)
        work: dict = {}
        outs = [(await run_node(LoopGuardNode(), g, data={"max": 2}, work=work)) for _ in range(3)]
        assert [o["out"]["_exec"] for o in outs] == ["exec_continue", "exec_continue",
                                                     "exec_exhausted"]
        assert outs[2]["events"][0]["event_type"] == "tool_limit"
        r = await run_node(LoopGuardNode(), g, data={"max": 0, "name": "x"}, work=work)
        assert r["out"]["_exec"] == "exec_continue"


@pytest.mark.asyncio
class TestShellNode:
    async def test_command_and_script(self, graph_deps):
        g = make_graph(graph_deps)
        tools = FakeTools({"shell_run": lambda a: json.dumps({"stdout": "hi\n", "stderr": "",
                                                              "returncode": 0}),
                           "shell_run_script": lambda a: json.dumps({"stdout": "", "stderr": "e",
                                                                     "returncode": 3})}).install(g)
        r = await run_node(ShellNode(), g, data={"command": "echo hi", "cwd": "/tmp"})
        assert r["out"]["stdout"] == "hi\n" and r["out"]["exit_code"] == 0
        assert [e["event_type"] for e in r["events"]] == ["tool_start", "tool_end"]
        name, args, kw = tools.calls[0]
        assert name == "shell_run" and args["cwd"] == "/tmp"
        assert kw == {"enforce_agent_tools": False, "sandbox": True}
        r = await run_node(ShellNode(), g, data={"script": "x\ny", "interpreter": "sh",
                                                 "sandbox": False})
        assert r["out"]["exit_code"] == 3 and tools.calls[1][1]["interpreter"] == "sh"
        assert tools.calls[1][2]["sandbox"] is False

    async def test_nothing_to_run(self, graph_deps):
        r = await run_node(ShellNode(), make_graph(graph_deps))
        assert r["warnings"] and r["out"]["exit_code"] == -1

    async def test_dispatch_tool_overrides(self, load_balancer, graph_deps):
        """enforce_agent_tools=False passes an agent allow-list; sandbox sets the context flag."""
        from unittest.mock import AsyncMock, patch

        async with load_balancer.acquire() as worker:
            g = make_graph(graph_deps, worker=worker)
            g._allowed_tools = {"other"}
            blocked = await g.dispatch_tool("shell_run", {})
            assert "not permitted" in blocked
            res = type("R", (), {"error": "", "text": "ok"})()
            with patch("acai.orchestrator.dispatcher.dispatch_tool",
                       AsyncMock(return_value=res)) as d:
                assert await g.dispatch_tool("shell_run", {}, enforce_agent_tools=False,
                                             sandbox=True) == "ok"
            assert d.call_args.kwargs["context"]["uses_sandbox"] is True


@pytest.mark.asyncio
class TestApproveToolCall:
    async def test_safe_tool_runs_without_asking(self, graph_deps):
        r = await run_node(ApproveToolCallNode(), make_graph(graph_deps),
                           inputs={"call": tool_call("read_file", call_id="a")})
        assert r["out"]["_exec"] == "exec_run" and r["out"]["decision"] == "allowed"
        assert r["out"]["call_out"]["id"] == "a" and r["out"]["message"] is None

    async def test_none_never_asks(self, graph_deps):
        r = await run_node(ApproveToolCallNode(), make_graph(graph_deps),
                           inputs={"call": tool_call("shell_run")}, data={"approval": "none"})
        assert r["out"]["approved"] is True

    async def test_split_item_and_user_approves(self, graph_deps, chat_store):
        conv = chat_store.create(title="gate")
        queue = InputQueue()
        g = make_graph(graph_deps, conversation=conv.id, input_queue=queue)
        task = answer_when_asked(queue, conv.id, "yes")
        item = {"id": "b", "name": "shell_run", "args": {"cmd": "ls"},
                "call": tool_call("shell_run", {"cmd": "ls"}, "b")}
        r = await run_node(ApproveToolCallNode(), g, inputs={"call": item})
        await task
        assert r["out"]["decision"] == "approved" and r["out"]["_exec"] == "exec_run"
        assert any(e.get("event_type") == "interaction" for e in r["events"])
        assert chat_store.read(conv.id) == []  # nothing saved: Run Tool Call does that

    async def test_user_denies(self, graph_deps, chat_store):
        conv = chat_store.create(title="gate no")
        queue = InputQueue()
        g = make_graph(graph_deps, conversation=conv.id, input_queue=queue)
        task = answer_when_asked(queue, conv.id, "not now")
        r = await run_node(ApproveToolCallNode(), g,
                           inputs={"call": tool_call("shell_run", call_id="b")})
        await task
        out = r["out"]
        assert out["_exec"] == "exec_skip" and out["approved"] is False
        assert out["message"] == {"role": "tool", "tool_call_id": "b",
                                  "content": "[Denied by user] not now"}
        assert [m["role"] for m in chat_store.read(conv.id)] == ["tool_call", "tool_result"]

    async def test_headless(self, graph_deps):
        g = make_graph(graph_deps)
        r = await run_node(ApproveToolCallNode(), g, inputs={"call": tool_call("shell_run")},
                           data={"headless": "deny"})
        assert r["out"]["decision"] == "denied"
        r = await run_node(ApproveToolCallNode(), g, inputs={"call": tool_call("shell_run")},
                           data={"headless": "approve"})
        assert r["out"]["decision"] == "approved"

    async def test_no_call(self, graph_deps):
        r = await run_node(ApproveToolCallNode(), make_graph(graph_deps), inputs={"call": None})
        assert r["warnings"] and r["out"]["_exec"] == "exec_skip"


@pytest.mark.asyncio
class TestToolRoundMessages:
    CALLS = [tool_call("t", call_id="a"), tool_call("u", call_id="b"), tool_call("v", call_id="c")]

    async def test_orders_answers_and_fills_missing(self, graph_deps):
        results = [
            {"message": {"role": "tool", "tool_call_id": "c", "content": "C"}},  # Run Tool Call out
            None,  # a branch that set nothing
            [{"role": "tool", "tool_call_id": "a", "content": "A"}],
            {"role": "tool", "tool_call_id": "a", "content": "late"},  # second answer: dropped
            {"role": "tool", "tool_call_id": "zz", "content": "stray"},  # not a call of the round
        ]
        r = await run_node(ToolRoundMessagesNode(), make_graph(graph_deps), inputs={
            "messages": [{"role": "user", "content": "go"}], "text": "ok",
            "tool_calls": self.CALLS, "results": results})
        msgs = r["out"]["messages_out"]
        assert [m["role"] for m in msgs] == ["user", "assistant", "tool", "tool", "tool"]
        assert msgs[1]["content"] == "ok" and len(msgs[1]["tool_calls"]) == 3
        assert [m["content"] for m in msgs[2:]] == ["A", "[Skipped] u was not run", "C"]
        assert r["out"]["missing_count"] == 1 and len(r["out"]["added"]) == 4

    async def test_drop_missing_and_no_assistant(self, graph_deps):
        r = await run_node(ToolRoundMessagesNode(), make_graph(graph_deps), inputs={
            "tool_calls": self.CALLS,
            "results": [{"role": "tool", "tool_call_id": "b", "content": "B"}]},
            data={"drop_missing": True, "missing": "unused"})
        msgs = r["out"]["messages_out"]
        assert [c["id"] for c in msgs[0]["tool_calls"]] == ["b"] and msgs[1]["content"] == "B"
        r = await run_node(ToolRoundMessagesNode(), make_graph(graph_deps), inputs={
            "tool_calls": self.CALLS[:1]}, data={"include_assistant": False, "missing": "no: {tool}"})
        assert r["out"]["messages_out"] == [{"role": "tool", "tool_call_id": "a",
                                             "content": "no: t"}]


def test_all_new_nodes_registered():
    for t in ("sampling_options", "grammar", "lora", "has_tool_calls", "assistant_message",
              "run_tool_calls", "split_tool_calls", "run_tool_call", "tool_result", "loop_guard",
              "shell", "approve_tool_call", "tool_round_messages"):
        nt = registry.get(t)
        assert nt is not None and nt.to_dict()["pins"]
