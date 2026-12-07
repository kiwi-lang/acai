"""Executor features for hand-built loops: _exec branching, step caps, budgets,
latest-value data edges and the final-reply reset."""

from __future__ import annotations

import pytest

from acai.tasks import nodes as registry
from acai.tasks.dynamic import UNBOUNDED_STEP_CEILING, WorkflowSpec, _float_or_zero, _int_or_none
from acai.tasks.nodes import NodeType, Pin

from .loop_helpers import collect, make_graph, types


def _exec(src, tgt, handle="exec_out"):
    return {"id": f"{src}-{tgt}-{handle}", "source": src, "target": tgt, "sourceHandle": handle,
            "targetHandle": "exec_in", "type": "exec"}


def _data(src, sh, tgt, th):
    return {"id": f"{src}.{sh}-{tgt}.{th}", "source": src, "target": tgt, "sourceHandle": sh,
            "targetHandle": th, "type": "data"}


class _Counter(NodeType):
    """Test node: increments a counter variable, emits a token, outputs the count."""

    type = "test_counter"
    pins = [Pin.exec_in(), Pin.exec_out(),
            Pin.data("data_in", "in", "#fff", "left", pin_type="any"),
            Pin.data("data_n", "n", "#fff", "right", pin_type="int")]

    async def execute(self, ctx):
        store = ctx.work.setdefault("_variables", {})
        store["n"] = store.get("n", 0) + 1
        yield {"type": "output", "data": {"n": store["n"], "seen": ctx.inputs.get("in")}}


class _Say(NodeType):
    type = "test_say"
    pins = [Pin.exec_in(), Pin.exec_out()]

    async def execute(self, ctx):
        yield {"type": "event", "data": {"event_type": "token",
                                         "data": {"token": ctx.data.get("text", "")}}}
        out = {}
        if ctx.data.get("reset"):
            out["_final_reset"] = True
        yield {"type": "output", "data": out}


@pytest.fixture(autouse=True)
def _test_nodes():
    registry.register(_Counter)
    registry.register(_Say)
    yield
    registry._REGISTRY.pop("test_counter", None)
    registry._REGISTRY.pop("test_say", None)


def test_parsers():
    assert _int_or_none(None) is None and _int_or_none("") is None and _int_or_none("x") is None
    assert _int_or_none("-3") == 0 and _int_or_none("7") == 7
    assert _float_or_zero("x") == 0.0 and _float_or_zero(None) == 0.0 and _float_or_zero("2") == 2.0
    assert WorkflowSpec({"nodes": [{"id": "s"}], "max_steps": "12"}).max_steps == 12


@pytest.mark.asyncio
class TestLoops:
    def _loop_spec(self, guard_max=3, **start):
        return {"id": "loop", "nodes": [
            {"id": "s", "type": "start", "data": start},
            {"id": "c", "type": "test_counter", "data": {}},
            {"id": "g", "type": "loop_guard", "data": {"max": guard_max}},
            {"id": "o", "type": "output", "data": {}}],
            "edges": [_exec("s", "c"), _exec("c", "g"), _exec("g", "c", "exec_continue"),
                      _exec("g", "o", "exec_exhausted")]}

    async def test_exec_branch_loops_until_guard(self, graph_deps):
        work = {"workflow_spec": self._loop_spec(5), "message": "hi"}
        events = await collect(make_graph(graph_deps), work)
        assert work["_variables"]["n"] == 6
        assert "tool_limit" in types(events) and types(events)[-1] == "done"

    async def test_default_step_cap_hits_long_loop(self, graph_deps):
        work = {"workflow_spec": self._loop_spec(1000), "message": "hi"}
        events = await collect(make_graph(graph_deps), work)
        err = [e for e in events if e["event_type"] == "error"]
        assert err and "raise max_steps" in err[0]["data"]["message"]

    async def test_start_max_steps_raises_cap(self, graph_deps):
        work = {"workflow_spec": self._loop_spec(100, max_steps=1000), "message": "hi"}
        events = await collect(make_graph(graph_deps), work)
        assert not [e for e in events if e["event_type"] == "error"]
        assert work["_variables"]["n"] == 101

    async def test_unbounded_ceiling_message(self, graph_deps, monkeypatch):
        import acai.tasks.dynamic as dyn

        monkeypatch.setattr(dyn, "UNBOUNDED_STEP_CEILING", 30)
        spec = self._loop_spec(0)
        spec["max_steps"] = 0
        events = await collect(make_graph(graph_deps), {"workflow_spec": spec, "message": "hi"})
        err = [e for e in events if e["event_type"] == "error"]
        assert err and "without a budget" in err[0]["data"]["message"]
        assert UNBOUNDED_STEP_CEILING == 100_000

    async def test_time_budget(self, graph_deps):
        spec = self._loop_spec(0, max_steps=0, budget_seconds=0.05)

        class Slow(NodeType):
            type = "test_counter"
            pins = _Counter.pins

            async def execute(self, ctx):
                import asyncio
                await asyncio.sleep(0.02)
                yield {"type": "output", "data": {}}

        registry.register(Slow)
        events = await collect(make_graph(graph_deps), {"workflow_spec": spec, "message": "hi"})
        limit = [e for e in events if e["event_type"] == "budget_limit"]
        assert limit and limit[0]["data"]["kind"] == "time"
        assert any("budget exhausted" in e["data"].get("message", "") for e in events
                   if e["event_type"] == "error")
        assert types(events)[-1] == "done"

    async def test_token_budget(self, graph_deps):
        spec = self._loop_spec(0, max_steps=0, budget_tokens=100)
        g = make_graph(graph_deps)

        class Spender(NodeType):
            type = "test_counter"
            pins = _Counter.pins

            async def execute(self, ctx):
                g.usage["output_tokens"] += 40
                yield {"type": "output", "data": {}}

        registry.register(Spender)
        events = await collect(g, {"workflow_spec": spec, "message": "hi"})
        limit = [e for e in events if e["event_type"] == "budget_limit"]
        assert limit and limit[0]["data"] == {"kind": "tokens", "limit": 100, "used": 120}

    async def test_latest_value_wins_on_loop_edges(self, graph_deps):
        """A pin fed from before the loop and from inside it takes the newest value."""
        spec = {"id": "latest", "nodes": [
            {"id": "s", "type": "start", "data": {}},
            {"id": "seed", "type": "set_variable", "data": {"name": "x", "value": 0}},
            {"id": "first", "type": "test_counter", "data": {}},
            {"id": "body", "type": "test_counter", "data": {}},
            {"id": "g", "type": "loop_guard", "data": {"max": 2}},
            {"id": "o", "type": "output", "data": {}}],
            "edges": [_exec("s", "first"), _exec("first", "body"), _exec("body", "g"),
                      _exec("g", "body", "exec_continue"), _exec("g", "o", "exec_exhausted"),
                      # body.in ← first.n (before the loop) and ← body.n (its own last pass);
                      # list the loop edge first so edge order cannot decide
                      _data("body", "data_n", "body", "data_in"),
                      _data("first", "data_n", "body", "data_in")]}
        g = make_graph(graph_deps)
        seen = []
        orig = _Counter.execute

        async def spy(self, ctx):
            if ctx.node_id == "body":
                seen.append(ctx.inputs.get("in"))
            async for item in orig(self, ctx):
                yield item

        _Counter.execute = spy
        try:
            await collect(g, {"workflow_spec": spec, "message": "hi"})
        finally:
            _Counter.execute = orig
        assert seen == [1, 2, 3]

    async def test_final_reset_keeps_only_last_text(self, graph_deps, chat_store):
        conv = chat_store.create(title="reset")
        spec = {"id": "reset", "nodes": [
            {"id": "s", "type": "start", "data": {}},
            {"id": "a", "type": "test_say", "data": {"text": "thinking...", "reset": False}},
            {"id": "b", "type": "test_say", "data": {"text": "", "reset": True}},
            {"id": "c", "type": "test_say", "data": {"text": "final answer"}},
            {"id": "o", "type": "output", "data": {}}],
            "edges": [_exec("s", "a"), _exec("a", "b"), _exec("b", "c"), _exec("c", "o")]}
        g = make_graph(graph_deps, conversation=conv.id)
        await collect(g, {"workflow_spec": spec, "message": "hi"})
        saved = [m for m in chat_store.read(conv.id) if m["role"] == "assistant"]
        assert saved[-1]["content"] == "final answer"

    async def test_condition_still_branches(self, graph_deps):
        spec = {"id": "cond", "nodes": [
            {"id": "s", "type": "start", "data": {}},
            {"id": "c", "type": "condition", "data": {"expression": "False"}},
            {"id": "t", "type": "test_say", "data": {"text": "T"}},
            {"id": "f", "type": "test_say", "data": {"text": "F"}}],
            "edges": [_exec("s", "c"), _exec("c", "t", "exec_true"), _exec("c", "f", "exec_false"),
                      _data("s", "data_message", "c", "data_value")]}
        events = await collect(make_graph(graph_deps), {"workflow_spec": spec, "message": "hi"})
        tokens = [e["data"]["token"] for e in events if e["event_type"] == "token"]
        assert tokens == ["F"]


@pytest.mark.asyncio
async def test_tool_loop_checkpoint_still_resumes(graph_deps, chat_store):
    """A tool-loop checkpoint (no workflow_resume) resumes the loop, not the graph."""
    conv = chat_store.create(title="tool cp")
    chat_store.save_checkpoint(conv.id, {"payload": {"messages": []}, "tool_round": 1})
    g = make_graph(graph_deps, conversation=conv.id)
    ran = {}

    async def resume():
        from acai.tasks.graph import CompletedAcc

        ran["yes"] = True
        g._last_acc = CompletedAcc(text="resumed")
        yield {"event_type": "token", "data": {"token": "resumed"}}

    g._resume_from_checkpoint = resume
    spec = {"id": "x", "nodes": [{"id": "s", "type": "start", "data": {}},
                                 {"id": "t", "type": "test_say", "data": {"text": "fresh"}}],
            "edges": [_exec("s", "t")]}
    events = await collect(g, {"workflow_spec": spec, "message": "hi"})
    tokens = [e["data"]["token"] for e in events if e["event_type"] == "token"]
    assert ran and tokens == ["resumed"] and types(events)[-1] == "done"

    async def failing():
        yield {"event_type": "error", "data": {"message": "lost"}}

    chat_store.save_checkpoint(conv.id, {"payload": {"messages": []}})
    g2 = make_graph(graph_deps, conversation=conv.id)
    g2._resume_from_checkpoint = failing
    events = await collect(g2, {"workflow_spec": spec, "message": "hi"})
    assert types(events)[-1] == "error"
