"""Agent-loop callbacks: the hook chain, built-in hooks, and hooks inside tool_loop."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from acai.orchestrator.input_queue import InputQueue
from acai.tasks.graph import ToolLoopResult
from acai.tasks.hooks import (
    ApprovalHook,
    ContextWindowHook,
    HookChain,
    HookContext,
    LoopHooks,
    ToolDecision,
    WorkflowHook,
    build_chain,
    create_hook,
    register_hook,
    registered_hooks,
    tool_call_parts,
)

from .loop_helpers import FakeTools, ScriptedLLM, answer_when_asked, make_graph, tool_call, types


class Recorder(LoopHooks):
    """Records every callback; can rewrite payload/result and decide tool calls."""

    def __init__(self, config=None, decision=None, rewrite_result=None, new_payload=None):
        super().__init__(config)
        self.log: list[str] = []
        self.decision = decision
        self.rewrite_result = rewrite_result
        self.new_payload = new_payload

    async def before_agent_loop(self, ctx, payload):
        self.log.append("before_agent_loop")
        ctx.emit("hook_note", {"at": "start"})

    async def after_agent_loop(self, ctx, result):
        self.log.append("after_agent_loop")
        ctx.emit("hook_note", {"at": "end"})

    async def before_llm_call(self, ctx, payload):
        self.log.append(f"before_llm_call:{ctx.tool_round}")
        if self.new_payload:
            return self.new_payload(payload)
        return None

    async def after_llm_call(self, ctx, acc):
        self.log.append("after_llm_call")

    async def before_tool_execution(self, ctx, call):
        self.log.append(f"before_tool:{tool_call_parts(call)[0]}")
        return self.decision

    async def after_tool_execution(self, ctx, call, result):
        self.log.append("after_tool")
        return self.rewrite_result


# ---------------------------------------------------------------------------
# Pure hook logic
# ---------------------------------------------------------------------------

class TestHookPrimitives:
    def test_tool_call_parts(self):
        assert tool_call_parts(tool_call("a", {"x": 1})) == ("a", {"x": 1})
        assert tool_call_parts({"function": {"name": "b", "arguments": "{bad"}}) == ("b", {})
        assert tool_call_parts({"function": {"name": "c", "arguments": {"y": 2}}}) == ("c", {"y": 2})
        assert tool_call_parts({"function": {"name": "d", "arguments": "[1]"}}) == ("d", {})
        assert tool_call_parts("nope") == ("", {})

    def test_decisions(self):
        assert ToolDecision.allow({"a": 1}).args == {"a": 1}
        assert ToolDecision.skip("r").result == "r"
        assert ToolDecision.deny("why").result == "[Denied] why"
        assert ToolDecision.deny().result == "[Denied]"
        assert ToolDecision.ask("q").question == "q"

    def test_context_emit(self):
        ctx = HookContext(graph=None)
        ctx.emit("x", {"a": 1})
        assert ctx.events == [{"event_type": "x", "data": {"a": 1}}]

    @pytest.mark.asyncio
    async def test_base_class_noops(self):
        h, ctx = LoopHooks(), HookContext(graph=None)
        assert await h.before_agent_loop(ctx, {}) is None
        assert await h.after_agent_loop(ctx, None) is None
        assert await h.before_llm_call(ctx, {}) is None
        assert await h.after_llm_call(ctx, None) is None
        assert await h.before_tool_execution(ctx, {}) is None
        assert await h.after_tool_execution(ctx, {}, "r") is None


class TestRegistry:
    def test_builtins_registered(self):
        assert {"approval", "context_window", "workflow"} <= set(registered_hooks())

    def test_create_forms(self):
        assert isinstance(create_hook("approval"), ApprovalHook)
        h = create_hook({"name": "approval", "config": {"mode": "all"}})
        assert h.config == {"mode": "all"}
        h = create_hook({"name": "context_window", "keep_recent": 2})
        assert h.config == {"keep_recent": 2}
        inst = Recorder()
        assert create_hook(inst) is inst
        assert create_hook(42) is None

    def test_unknown_name_ignored(self, caplog):
        assert create_hook("does-not-exist") is None
        assert "unknown loop hook" in caplog.text

    def test_register_custom(self):
        register_hook("test-recorder", Recorder)
        chain = build_chain(["test-recorder", "nope"])
        assert len(chain) == 1 and isinstance(chain.hooks[0], Recorder)
        with pytest.raises(ValueError):
            register_hook("", Recorder)

    def test_empty_chain_is_falsy(self):
        assert not build_chain([]) and not build_chain(None)


@pytest.mark.asyncio
class TestHookChain:
    async def test_payload_threaded(self):
        a = Recorder(new_payload=lambda p: {**p, "a": 1})
        b = Recorder(new_payload=lambda p: {**p, "b": p.get("a")})
        out = await HookChain([a, b]).before_llm_call(HookContext(graph=None), {})
        assert out == {"a": 1, "b": 1}

    async def test_first_non_allow_wins_and_args_flow(self):
        class Rewriter(LoopHooks):
            async def before_tool_execution(self, ctx, call):
                return ToolDecision.allow({"cmd": "safe"})

        class Seer(LoopHooks):
            seen = None

            async def before_tool_execution(self, ctx, call):
                Seer.seen = tool_call_parts(call)[1]
                return None

        chain = HookChain([Rewriter(), Seer()])
        d = await chain.before_tool_execution(HookContext(graph=None), tool_call("t", {"cmd": "x"}))
        assert d.action == "allow" and d.args == {"cmd": "safe"} and Seer.seen == {"cmd": "safe"}

        chain = HookChain([Recorder(decision=ToolDecision.skip("no")), Recorder(
            decision=ToolDecision.deny())])
        d = await chain.before_tool_execution(HookContext(graph=None), tool_call("t"))
        assert d.action == "skip"
        assert await HookChain([Recorder()]).before_tool_execution(
            HookContext(graph=None), tool_call("t")) is None

    async def test_result_threaded(self):
        chain = HookChain([Recorder(rewrite_result="one"), Recorder(), Recorder(rewrite_result="two")])
        assert await chain.after_tool_execution(HookContext(graph=None), {}, "r") == "two"
        assert await HookChain([Recorder()]).after_tool_execution(HookContext(graph=None), {}, "r") is None

    async def test_agent_loop_points(self):
        a, b = Recorder(), Recorder()
        chain = HookChain([a, None, b])
        ctx = HookContext(graph=None)
        assert await chain.before_agent_loop(ctx, {}) is None
        await chain.after_agent_loop(ctx, None)
        await chain.after_llm_call(ctx, None)
        assert a.log == b.log == ["before_agent_loop", "after_agent_loop", "after_llm_call"]


@pytest.mark.asyncio
class TestBuiltinHooks:
    def _ctx(self, perms=None):
        registry = None
        if perms is not None:
            registry = SimpleNamespace(get=lambda name: SimpleNamespace(permissions=perms.get(name, ())))
        return HookContext(graph=SimpleNamespace(tool_registry=registry))

    async def test_approval_modes(self):
        perms = {"fs_write": ("write",), "fs_read": ("read",), "shell_run": ("execute",)}
        ctx = self._ctx(perms)
        risky = ApprovalHook()
        assert risky.needs_approval(ctx, "fs_write") and risky.needs_approval(ctx, "shell_run")
        assert not risky.needs_approval(ctx, "fs_read")
        assert ApprovalHook({"mode": "execute"}).needs_approval(ctx, "shell_run")
        assert not ApprovalHook({"mode": "execute"}).needs_approval(ctx, "fs_write")
        assert ApprovalHook({"mode": "all"}).needs_approval(ctx, "fs_read")
        assert not ApprovalHook({"mode": "tools"}).needs_approval(ctx, "shell_run")
        assert ApprovalHook({"mode": "tools", "tools": ["fs_*"]}).needs_approval(ctx, "fs_read")
        assert not ApprovalHook({"mode": "all", "allow": ["fs_read"]}).needs_approval(ctx, "fs_read")

    async def test_approval_without_registry_guesses_shell(self):
        ctx = self._ctx(None)
        assert ApprovalHook().needs_approval(ctx, "shell_bash")
        assert not ApprovalHook().needs_approval(ctx, "web_fetch")

    async def test_approval_registry_errors_are_safe(self):
        def boom(name):
            raise KeyError(name)

        ctx = HookContext(graph=SimpleNamespace(tool_registry=SimpleNamespace(get=boom)))
        assert ApprovalHook().needs_approval(ctx, "shell_run")

    async def test_approval_decision(self):
        ctx = self._ctx({"shell_run": ("execute",)})
        d = await ApprovalHook().before_tool_execution(ctx, tool_call("shell_run", {"command": "x" * 900}))
        assert d.action == "ask" and "shell_run" in d.question and d.question.endswith("…")
        assert await ApprovalHook().before_tool_execution(ctx, tool_call("other")) is None

    async def test_context_window_trims_old_tool_results(self):
        msgs = [{"role": "user", "content": "q"}] + [
            {"role": "tool", "tool_call_id": str(i), "content": "x" * 50} for i in range(4)]
        out = await ContextWindowHook({"keep_recent": 1, "max_chars": 10}).before_llm_call(
            HookContext(graph=None), {"messages": msgs})
        contents = [m["content"] for m in out["messages"][1:]]
        assert contents[:3] == ["x" * 10 + " …[trimmed]"] * 3 and contents[3] == "x" * 50
        assert await ContextWindowHook({"keep_recent": 9}).before_llm_call(
            HookContext(graph=None), {"messages": msgs}) is None
        out = await ContextWindowHook({"keep_recent": 0, "max_chars": 10}).before_llm_call(
            HookContext(graph=None), {"messages": msgs})
        assert all(m["content"].endswith("[trimmed]") for m in out["messages"][1:])


# ---------------------------------------------------------------------------
# Hooks inside tool_loop
# ---------------------------------------------------------------------------

def _payload():
    return {"agent": "default", "messages": [{"role": "system", "content": "s"},
                                             {"role": "user", "content": "go"}]}


async def _loop(graph, hooks=None, payload=None, **kw):
    result = ToolLoopResult()
    events = [ev async for ev in graph.tool_loop(payload or _payload(), result=result,
                                                 hooks=hooks, **kw)]
    return result, events


@pytest.mark.asyncio
class TestHooksInToolLoop:
    async def test_order_of_callbacks(self, graph_deps):
        g = make_graph(graph_deps)
        ScriptedLLM([("", [tool_call("t1")]), ("final", [])]).install(g)
        FakeTools().install(g)
        rec = Recorder()
        result, events = await _loop(g, HookChain([rec]))
        assert rec.log == ["before_agent_loop", "before_llm_call:0", "after_llm_call",
                           "before_tool:t1", "after_tool", "before_llm_call:1", "after_llm_call",
                           "after_agent_loop"]
        assert types(events).count("hook_note") == 2
        assert result.text == "final"

    async def test_events_from_every_point_are_streamed(self, graph_deps, chat_store,
                                                        stream_tracker):
        class Chatty(LoopHooks):
            async def before_llm_call(self, ctx, payload):
                ctx.emit("hook_note", {"at": f"llm{ctx.tool_round}"})

            async def after_llm_call(self, ctx, acc):
                ctx.emit("hook_note", {"at": "after_llm"})

            async def before_tool_execution(self, ctx, call):
                ctx.emit("hook_note", {"at": "tool"})

            async def after_tool_execution(self, ctx, call, result):
                ctx.emit("hook_note", {"at": "after_tool"})

        conv = chat_store.create(title="chatty")
        g = make_graph(graph_deps, conversation=conv.id)
        ScriptedLLM([("", [tool_call("t1")]), ("final", [])]).install(g)
        FakeTools().install(g)
        sub = stream_tracker.subscribe(conv.id)
        result, events = await _loop(g, HookChain([Chatty()]))
        notes = [e["data"]["at"] for e in events if e["event_type"] == "hook_note"]
        assert notes == ["llm0", "after_llm", "tool", "after_tool", "llm1", "after_llm"]
        pushed = []
        while not sub.empty():
            ev = sub.get_nowait()
            if isinstance(ev, dict) and ev.get("event_type") == "hook_note":
                pushed.append(ev)
        assert len(pushed) == 6  # also pushed to the live stream

    async def test_before_llm_call_rewrites_messages(self, graph_deps):
        g = make_graph(graph_deps)
        llm = ScriptedLLM([("", [tool_call("t1")]), ("ok", [])]).install(g)
        FakeTools().install(g)

        def drop_system(p):
            return {**p, "messages": [m for m in p["messages"] if m["role"] != "system"]}

        await _loop(g, HookChain([Recorder(new_payload=drop_system)]))
        assert all(m["role"] != "system" for p in llm.payloads for m in p["messages"])
        assert len(llm.payloads) == 2

    async def test_before_agent_loop_replaces_payload(self, graph_deps):
        class Swap(LoopHooks):
            async def before_agent_loop(self, ctx, payload):
                return {**payload, "messages": [{"role": "user", "content": "swapped"}]}

        g = make_graph(graph_deps)
        llm = ScriptedLLM([("ok", [])]).install(g)
        await _loop(g, HookChain([Swap()]))
        assert llm.payloads[0]["messages"] == [{"role": "user", "content": "swapped"}]

    async def test_skip_and_rewrite(self, graph_deps):
        g = make_graph(graph_deps)
        ScriptedLLM([("", [tool_call("t1", call_id="a"), tool_call("t2", call_id="b")]),
                     ("ok", [])]).install(g)
        tools = FakeTools().install(g)

        class SkipT1(LoopHooks):
            async def before_tool_execution(self, ctx, call):
                return ToolDecision.skip("cached") if tool_call_parts(call)[0] == "t1" else None

            async def after_tool_execution(self, ctx, call, result):
                return result.upper()

        result, _ = await _loop(g, HookChain([SkipT1()]))
        tool_msgs = [m for m in result.added if m.get("role") == "tool"]
        assert [m["content"] for m in tool_msgs] == ["CACHED", "RESULT OF T2"]
        assert [c[0] for c in tools.calls] == ["t2"]

    async def test_allow_with_new_args(self, graph_deps):
        g = make_graph(graph_deps)
        ScriptedLLM([("", [tool_call("t1", {"cmd": "rm -rf /"})]), ("ok", [])]).install(g)
        tools = FakeTools().install(g)

        class Safer(LoopHooks):
            async def before_tool_execution(self, ctx, call):
                return ToolDecision.allow({"cmd": "ls"})

        await _loop(g, HookChain([Safer()]))
        assert tools.calls[0][1] == {"cmd": "ls"}

    async def test_ask_without_user_denies(self, graph_deps):
        g = make_graph(graph_deps)
        ScriptedLLM([("", [tool_call("shell_run")]), ("ok", [])]).install(g)
        tools = FakeTools().install(g)
        result, _ = await _loop(g, build_chain(["approval"]))
        assert result.added[1]["content"].startswith("[Denied]")
        assert tools.calls == []

    async def test_ask_user_approves_then_denies(self, graph_deps, chat_store):
        conv = chat_store.create(title="approval")
        queue = InputQueue()
        g = make_graph(graph_deps, conversation=conv.id, input_queue=queue)
        ScriptedLLM([("", [tool_call("shell_run", {"command": "ls"}, "a")]),
                     ("", [tool_call("shell_run", {"command": "rm x"}, "b")]),
                     ("ok", [])]).install(g)
        tools = FakeTools().install(g)
        task = answer_when_asked(queue, conv.id, "Approve", "no thanks")
        result, events = await _loop(g, build_chain(["approval"]))
        await task
        assert types(events).count("interaction") == 2
        widget = next(e for e in events if e["event_type"] == "interaction")["data"]["ui_element"]
        assert widget["type"] == "confirm" and widget["tool"] == "shell_run"
        tool_msgs = [m["content"] for m in result.added if m.get("role") == "tool"]
        assert tool_msgs == ["result of shell_run", "[Denied by user] no thanks"]
        assert [c[1] for c in tools.calls] == [{"command": "ls"}]
        rows = chat_store.read(conv.id)
        assert [r["role"] for r in rows].count("tool_call") == 2
        assert chat_store.load_checkpoint(conv.id) is None

    async def test_default_hooks_come_from_agent(self, graph_deps, agent_store):
        from acai.orchestrator.agent_store import AgentDef

        agent_store.save(AgentDef(name="hooked", hooks=["approval"], approval_required=True))
        agent_store.save(AgentDef(name="plain"))
        g = make_graph(graph_deps)
        g.prepare("hooked", {"message": "hi"})
        assert len(g._agent_hooks) == 1  # approval_required does not add a second approval
        g.prepare("plain", {"message": "hi"})
        assert g._agent_hooks is None
        agent_store.save(AgentDef(name="needs-ok", approval_required=True))
        g.prepare("needs-ok", {"message": "hi"})
        assert isinstance(g._agent_hooks.hooks[0], ApprovalHook)

        ScriptedLLM([("", [tool_call("shell_run")]), ("ok", [])]).install(g)
        FakeTools().install(g)
        result, _ = await _loop(g)  # hooks=None → the agent's approval hook
        assert result.added[1]["content"].startswith("[Denied]")

    async def test_non_hook_object_ignored(self, graph_deps):
        g = make_graph(graph_deps)
        g._agent_hooks = "not a hook"
        ScriptedLLM([("ok", [])]).install(g)
        result, _ = await _loop(g)
        assert result.text == "ok"


@pytest.mark.asyncio
class TestWorkflowHook:
    async def test_before_tool_workflow_asks_for_shell(self, graph_deps):
        g = make_graph(graph_deps)
        ScriptedLLM([("", [tool_call("shell_run", call_id="a"), tool_call("web_get", call_id="b")]),
                     ("ok", [])]).install(g)
        tools = FakeTools().install(g)
        hooks = build_chain([{"name": "workflow",
                              "config": {"on_before_tool": "hook-approve-risky-tools"}}])
        result, _ = await _loop(g, hooks)
        contents = [m["content"] for m in result.added if m.get("role") == "tool"]
        assert contents[0].startswith("[Denied]")  # asked, nobody to answer
        assert contents[1] == "result of web_get"
        assert [c[0] for c in tools.calls] == ["web_get"]

    async def test_before_llm_workflow_trims(self, graph_deps):
        g = make_graph(graph_deps)
        llm = ScriptedLLM([("ok", [])]).install(g)
        msgs = [{"role": "system", "content": "s"}] + [
            {"role": "user", "content": f"m{i}"} for i in range(40)]
        hooks = build_chain([{"name": "workflow", "config": {"on_before_llm": "hook-trim-before-llm"}}])
        await _loop(g, hooks, payload={"agent": "default", "messages": msgs})
        sent = llm.payloads[0]["messages"]
        assert len([m for m in sent if m["role"] != "system"]) == 30 and sent[-1]["content"] == "m39"

    async def test_missing_workflow_warns(self, graph_deps):
        g = make_graph(graph_deps)
        ScriptedLLM([("ok", [])]).install(g)
        hooks = build_chain([{"name": "workflow", "config": {"on_before_llm": "no-such-wf"}}])
        _, events = await _loop(g, hooks)
        assert any(e["event_type"] == "warning" and "no-such-wf" in e["data"]["message"]
                   for e in events)

    async def test_all_points_with_custom_workflow(self, graph_deps, acai_config, tmp_path):
        """A workspace hook workflow returning every kind of value."""
        import os

        def wf(wid, ret):
            d = os.path.join(acai_config.workspace, "workflows", wid)
            os.makedirs(d, exist_ok=True)
            spec = {"id": wid, "nodes": [
                {"id": "s", "type": "start", "data": {}},
                {"id": "r", "type": "hook_return", "data": ret}],
                "edges": [{"id": "e", "source": "s", "target": "r", "sourceHandle": "exec_out",
                           "targetHandle": "exec_in", "type": "exec"}]}
            with open(os.path.join(d, "definition.json"), "w") as f:
                json.dump(spec, f)

        wf("h-start", {"payload": json.dumps({"agent": "default", "messages": [
            {"role": "user", "content": "from hook"}]})})
        wf("h-after-llm", {"text": "rewritten", "tool_calls": json.dumps([tool_call("t9")])})
        wf("h-tool", {"args": json.dumps({"k": "v"})})
        wf("h-after-tool", {"result": "hooked result"})
        wf("h-end", {})
        g = make_graph(graph_deps)
        llm = ScriptedLLM([("orig", []), ("final", [])]).install(g)
        tools = FakeTools().install(g)
        hooks = build_chain([{"name": "workflow", "config": {
            "on_start": "h-start", "on_after_llm": "h-after-llm", "on_before_tool": "h-tool",
            "on_after_tool": "h-after-tool", "on_end": "h-end"}}])
        result, _ = await _loop(g, hooks)
        assert llm.payloads[0]["messages"] == [{"role": "user", "content": "from hook"}]
        assert tools.calls[0][:2] == ("t9", {"k": "v"})
        assert result.added[1]["content"] == "hooked result"

    async def test_hook_actions(self, graph_deps, acai_config):
        import os

        hook = WorkflowHook({"on_before_tool": "h-act"})
        d = os.path.join(acai_config.workspace, "workflows", "h-act")
        os.makedirs(d, exist_ok=True)
        g = make_graph(graph_deps)
        ctx = HookContext(graph=g)
        for action, expect in (("skip", "skip"), ("deny", "deny"), ("ask", "ask")):
            spec = {"id": "h-act", "nodes": [
                {"id": "s", "type": "start", "data": {}},
                {"id": "r", "type": "hook_return", "data": {"action": action, "result": "why"}}],
                "edges": [{"id": "e", "source": "s", "target": "r", "sourceHandle": "exec_out",
                           "targetHandle": "exec_in", "type": "exec"}]}
            with open(os.path.join(d, "definition.json"), "w") as f:
                json.dump(spec, f)
            decision = await hook.before_tool_execution(ctx, tool_call("t"))
            assert decision.action == expect
        assert await WorkflowHook({}).before_llm_call(ctx, {"messages": []}) is None

    async def test_unreadable_workflow(self, graph_deps, acai_config):
        import os

        d = os.path.join(acai_config.workspace, "workflows", "broken")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "definition.json"), "w") as f:
            f.write("{not json")
        g = make_graph(graph_deps)
        ctx = HookContext(graph=g)
        assert await WorkflowHook({"on_before_llm": "broken"}).before_llm_call(ctx, {}) is None
        assert ctx.events and "broken" in ctx.events[0]["data"]["message"]
