"""Executor flow features: For Each results, Parallel fork/join, Parallel For
Each, per-node error routes / retries / fallback providers / side-task
provider, Call Workflow, and parallel read-only tool calls."""

from __future__ import annotations

import asyncio
import json
import os
import time
from types import SimpleNamespace

import pytest

from acai.tasks import nodes as registry
from acai.tasks.dynamic import _RunSettings, _Scope
from acai.tasks.nodes import NodeType, Pin
from acai.tasks.typecheck import typecheck

from .loop_helpers import ScriptedLLM, collect, make_graph, tool_call, types


def _exec(src, tgt, handle="exec_out"):
    return {"id": f"{src}-{tgt}-{handle}", "source": src, "target": tgt, "sourceHandle": handle,
            "targetHandle": "exec_in", "type": "exec"}


def _data(src, sh, tgt, th):
    return {"id": f"{src}.{sh}-{tgt}.{th}", "source": src, "target": tgt, "sourceHandle": sh,
            "targetHandle": th, "type": "data"}


_RUNNING = {"now": 0, "max": 0}


class _Work(NodeType):
    """Test node: optional sleep and token, echoes ``in`` (times ``mul``) on ``out``."""

    type = "test_work"
    pins = [Pin.exec_in(), Pin.exec_out(),
            Pin.data("data_in", "in", "#fff", "left", pin_type="any"),
            Pin.data("data_out", "out", "#fff", "right", pin_type="any")]

    async def execute(self, ctx):
        _RUNNING["now"] += 1
        _RUNNING["max"] = max(_RUNNING["max"], _RUNNING["now"])
        try:
            if ctx.data.get("sleep"):
                await asyncio.sleep(float(ctx.data["sleep"]))
        finally:
            _RUNNING["now"] -= 1
        if ctx.data.get("text"):
            yield {"type": "event", "data": {"event_type": "token",
                                             "data": {"token": ctx.data["text"]}}}
        value = ctx.inputs.get("in", ctx.data.get("value"))
        if ctx.data.get("mul") and value is not None:
            value = value * int(ctx.data["mul"])
        yield {"type": "output", "data": {"out": value}}


class _Flaky(NodeType):
    """Fails ``fail`` times (exception, or an error event with ``as_event``)."""

    type = "test_flaky"
    pins = [Pin.exec_in(), Pin.exec_out(),
            Pin.data("data_out", "out", "#fff", "right", pin_type="any")]

    async def execute(self, ctx):
        seen = ctx.work.setdefault("_seen", [])
        seen.append((ctx.work.get("provider_override") or {}).get("name", ""))
        if len(seen) <= int(ctx.data.get("fail", 0)):
            if ctx.data.get("as_event"):
                yield {"type": "event", "data": {"event_type": "error",
                                                 "data": {"message": "llm down"}}}
                yield {"type": "output", "data": {"_abort": True}}
                return
            raise RuntimeError("boom")
        ctx.work["set_by_node"] = len(seen)
        yield {"type": "output", "data": {"out": "ok"}}


@pytest.fixture(autouse=True)
def _test_nodes():
    registry.register(_Work)
    registry.register(_Flaky)
    _RUNNING.update(now=0, max=0)
    yield
    registry._REGISTRY.pop("test_work", None)
    registry._REGISTRY.pop("test_flaky", None)


def _errors(events):
    return [e["data"]["message"] for e in events if e["event_type"] == "error"]


@pytest.mark.asyncio
class TestForEach:
    async def test_results_collect_the_result_pin(self, graph_deps):
        spec = {"id": "fe", "nodes": [
            {"id": "s", "type": "start", "data": {}},
            {"id": "f", "type": "for_each", "data": {"array": [1, 2, 3]}},
            {"id": "w", "type": "test_work", "data": {"mul": 10}},
            {"id": "after", "type": "test_work", "data": {}},
            {"id": "o", "type": "output", "data": {}}],
            "edges": [_exec("s", "f"), _exec("f", "w", "exec_body"), _exec("f", "after", "exec_then"),
                      _exec("after", "o"), _data("f", "data_item", "w", "data_in"),
                      _data("w", "data_out", "f", "data_result"),
                      _data("f", "data_results", "after", "data_in")]}
        g = make_graph(graph_deps)
        events = await collect(g, {"workflow_spec": spec, "message": "hi"})
        assert not _errors(events)
        ends = [e for e in events if e["event_type"] == "node_end" and e["data"]["node_id"] == "after"]
        assert ends[0]["data"]["output_preview"] == "[10, 20, 30]"

    async def test_json_string_array(self, graph_deps):
        spec = {"id": "fe", "nodes": [
            {"id": "s", "type": "start", "data": {}},
            {"id": "f", "type": "for_each", "data": {"array": "[1, 2]"}},
            {"id": "w", "type": "test_work", "data": {}}],
            "edges": [_exec("s", "f"), _exec("f", "w", "exec_body"),
                      _data("f", "data_item", "w", "data_in")]}
        events = await collect(make_graph(graph_deps), {"workflow_spec": spec, "message": "hi"})
        assert [e["data"]["output_preview"] for e in events
                if e["event_type"] == "node_end" and e["data"]["node_id"] == "w"] == ["1", "2"]


@pytest.mark.asyncio
class TestParallel:
    def _spec(self, sleep=0.2):
        return {"id": "par", "nodes": [
            {"id": "s", "type": "start", "data": {}},
            {"id": "p", "type": "parallel", "data": {"branches": 2}},
            {"id": "a", "type": "test_work", "data": {"sleep": sleep, "value": 1, "text": "A"}},
            {"id": "b", "type": "test_work", "data": {"sleep": sleep, "value": 2, "text": "B"}},
            {"id": "b2", "type": "test_work", "data": {"mul": 5}},
            {"id": "j", "type": "test_work", "data": {}},
            {"id": "o", "type": "output", "data": {}}],
            "edges": [_exec("s", "p"), _exec("p", "a", "exec_branch_0"),
                      _exec("p", "b", "exec_branch_1"), _exec("b", "b2"),
                      _data("b", "data_out", "b2", "data_in"),
                      _exec("p", "j", "exec_then"), _exec("j", "o"),
                      _data("b2", "data_out", "j", "data_in")]}

    async def test_branches_overlap_and_join(self, graph_deps):
        g = make_graph(graph_deps, conversation="c1")
        graph_deps["chat"].append("c1", {"role": "user", "content": "hi"})
        t0 = time.monotonic()
        events = await collect(g, {"workflow_spec": self._spec(), "message": "hi"})
        assert time.monotonic() - t0 < 0.38  # 2 x 0.2 s ran side by side
        assert not _errors(events) and types(events)[-1] == "done"
        assert _RUNNING["max"] == 2
        # the join sees branch b's last output
        j_end = [e for e in events if e["event_type"] == "node_end" and e["data"]["node_id"] == "j"]
        assert j_end[0]["data"]["output_preview"] == "10"
        # branch events are tagged, reply text is kept in branch order
        assert {e.get("branch") for e in events if e["event_type"] == "token"} == {"p:0", "p:1"}
        assert graph_deps["chat"].read("c1")[-1]["content"] == "AB"

    async def test_error_in_a_branch_stops_the_run(self, graph_deps):
        spec = self._spec(sleep=0.5)
        spec["nodes"][2] = {"id": "a", "type": "test_flaky", "data": {"fail": 1}}
        t0 = time.monotonic()
        events = await collect(make_graph(graph_deps), {"workflow_spec": spec, "message": "hi"})
        assert time.monotonic() - t0 < 0.45  # the sleeping branch was cancelled
        assert _errors(events) and "boom" in _errors(events)[0]
        assert "done" not in types(events)

    async def test_output_in_a_branch_ends_only_the_branch(self, graph_deps):
        spec = self._spec(sleep=0)
        spec["nodes"].append({"id": "o2", "type": "output", "data": {}})
        spec["edges"].append(_exec("a", "o2"))
        events = await collect(make_graph(graph_deps), {"workflow_spec": spec, "message": "hi"})
        assert "j" in [e["data"]["node_id"] for e in events if e["event_type"] == "node_end"]

    async def test_dynamic_pins(self):
        nt = registry.get("parallel")
        pins = nt.dynamic_pins({"branches": 3})
        assert [p.id for p in pins] == ["exec_branch_0", "exec_branch_1", "exec_branch_2"]
        spec = self._spec()
        assert not [d for d in typecheck(spec) if d.get("code") == "unknown_handle"]


@pytest.mark.asyncio
class TestParallelForEach:
    def _spec(self, items, concurrency=2, sleep=0.1):
        return {"id": "pfe", "nodes": [
            {"id": "s", "type": "start", "data": {}},
            {"id": "f", "type": "parallel_for_each", "data": {"array": items,
                                                              "concurrency": concurrency}},
            {"id": "w", "type": "test_work", "data": {"sleep": sleep, "mul": 2}},
            {"id": "after", "type": "test_work", "data": {}}],
            "edges": [_exec("s", "f"), _exec("f", "w", "exec_body"),
                      _exec("f", "after", "exec_then"),
                      _data("f", "data_item", "w", "data_in"),
                      _data("w", "data_out", "f", "data_result"),
                      _data("f", "data_results", "after", "data_in")]}

    async def test_results_in_item_order_with_concurrency_cap(self, graph_deps):
        t0 = time.monotonic()
        events = await collect(make_graph(graph_deps),
                               {"workflow_spec": self._spec([3, 1, 2, 5], 2), "message": "hi"})
        elapsed = time.monotonic() - t0
        assert not _errors(events)
        assert _RUNNING["max"] == 2 and 0.18 < elapsed < 0.38
        after = [e for e in events if e["event_type"] == "node_end" and e["data"]["node_id"] == "after"]
        assert after[0]["data"]["output_preview"] == "[6, 2, 4, 10]"

    async def test_empty_array(self, graph_deps):
        events = await collect(make_graph(graph_deps),
                               {"workflow_spec": self._spec([]), "message": "hi"})
        after = [e for e in events if e["event_type"] == "node_end" and e["data"]["node_id"] == "after"]
        assert after[0]["data"]["output_preview"] == "[]"


@pytest.mark.asyncio
class TestErrorRoutes:
    def _spec(self, **flaky):
        return {"id": "err", "nodes": [
            {"id": "s", "type": "start", "data": {}},
            {"id": "x", "type": "test_flaky", "data": flaky},
            {"id": "ok", "type": "test_work", "data": {"value": "fine"}},
            {"id": "h", "type": "test_work", "data": {}}],
            "edges": [_exec("s", "x"), _exec("x", "ok"), _exec("x", "h", "exec_error"),
                      _data("x", "data_error", "h", "data_in")]}

    async def test_branch_on_error(self, graph_deps):
        work = {"workflow_spec": self._spec(fail=1, on_error="branch"), "message": "hi"}
        events = await collect(make_graph(graph_deps), work)
        assert not _errors(events) and types(events)[-1] == "done"
        ran = [e["data"]["node_id"] for e in events if e["event_type"] == "node_end"]
        assert "h" in ran and "ok" not in ran
        h = [e for e in events if e["event_type"] == "node_end" and e["data"]["node_id"] == "h"]
        assert "boom" in h[0]["data"]["output_preview"]

    async def test_error_event_routed_too(self, graph_deps):
        work = {"workflow_spec": self._spec(fail=1, as_event=True, on_error="branch"),
                "message": "hi"}
        events = await collect(make_graph(graph_deps), work)
        assert not _errors(events)  # the node's error event became a warning
        assert any("llm down" in e["data"]["message"] for e in events
                   if e["event_type"] == "warning")

    async def test_continue_on_error(self, graph_deps):
        events = await collect(make_graph(graph_deps),
                               {"workflow_spec": self._spec(fail=1, on_error="continue"),
                                "message": "hi"})
        ran = [e["data"]["node_id"] for e in events if e["event_type"] == "node_end"]
        assert "ok" in ran and not _errors(events)

    async def test_stop_is_the_default(self, graph_deps):
        events = await collect(make_graph(graph_deps),
                               {"workflow_spec": self._spec(fail=1), "message": "hi"})
        assert "boom" in _errors(events)[0]

    async def test_retries(self, graph_deps):
        work = {"workflow_spec": self._spec(fail=2, retries=2, retry_delay=0), "message": "hi"}
        events = await collect(make_graph(graph_deps), work)
        assert not _errors(events)
        assert [e["data"]["attempt"] for e in events if e["event_type"] == "node_retry"] == [1, 2]

    async def test_retries_exhausted(self, graph_deps):
        work = {"workflow_spec": self._spec(fail=5, retries=1, retry_delay=0, as_event=True),
                "message": "hi"}
        events = await collect(make_graph(graph_deps), work)
        assert _errors(events) == ["llm down"] and "done" not in types(events)

    async def test_fallback_providers_and_merge_back(self, graph_deps):
        work = {"workflow_spec": self._spec(fail=2, provider="small",
                                            fallback_providers="big, other", retry_delay=0),
                "message": "hi"}
        events = await collect(make_graph(graph_deps), work)
        assert not _errors(events)
        assert work["_seen"] == ["small", "big", "other"]
        assert work["set_by_node"] == 3 and "provider_override" not in work

    async def test_settings_parse_and_pins(self):
        st = _RunSettings.of({"on_error": "nope", "retries": "3", "fallback_providers": ["a", ""]})
        assert st.on_error == "stop" and st.attempts() == ["", "", "", "", "a"]
        assert [p.id for p in registry.settings_pins({"on_error": "branch"})] == [
            "exec_error", "data_error"]
        assert registry.settings_pins({}) == []
        diags = typecheck(self._spec(on_error="branch"))
        assert not [d for d in diags if d.get("code") == "unknown_handle"]

    async def test_scope_lookup(self):
        root = _Scope()
        root.set("a", {"v": 1}, 0)
        child = _Scope(root)
        child.set("b", {"v": 2}, 1)
        assert child.lookup("a") == ({"v": 1}, 0) and root.lookup("b") == (None, -1)
        child.merge_up()
        assert root.flat()[0] == {"a": {"v": 1}, "b": {"v": 2}}


def _write_workflow(ws: str, wf_id: str, spec: dict) -> None:
    os.makedirs(os.path.join(ws, "workflows", wf_id), exist_ok=True)
    with open(os.path.join(ws, "workflows", wf_id, "definition.json"), "w") as f:
        json.dump({"id": wf_id, **spec}, f)


@pytest.mark.asyncio
class TestCallWorkflow:
    def _child(self):
        return {"nodes": [
            {"id": "s", "type": "start", "data": {}},
            {"id": "in", "type": "workflow_inputs", "data": {}},
            {"id": "w", "type": "test_work", "data": {"text": "child says hi"}},
            {"id": "r", "type": "workflow_return", "data": {}},
            {"id": "o", "type": "output", "data": {}}],
            "edges": [_exec("s", "in"), _exec("in", "w"), _exec("w", "r"), _exec("r", "o"),
                      _data("in", "data_inputs", "w", "data_in"),
                      _data("w", "data_out", "r", "data_value")]}

    def _parent(self, wf="child", **call):
        return {"id": "parent", "nodes": [
            {"id": "s", "type": "start", "data": {}},
            {"id": "c", "type": "call_workflow", "data": {"workflow": wf,
                                                          "inputs": {"k": [1]}, **call}},
            {"id": "after", "type": "test_work", "data": {}}],
            "edges": [_exec("s", "c"), _exec("c", "after"),
                      _data("c", "data_value", "after", "data_in")]}

    async def test_inputs_return_and_reply(self, graph_deps):
        _write_workflow(graph_deps["config"].workspace, "child", self._child())
        g = make_graph(graph_deps, conversation="c1")
        graph_deps["chat"].append("c1", {"role": "user", "content": "hi"})
        events = await collect(g, {"workflow_spec": self._parent(), "message": "hi"})
        assert not _errors(events)
        c_end = [e for e in events if e["event_type"] == "node_end" and e["data"]["node_id"] == "c"]
        assert c_end[0]["data"]["output_preview"] == "child says hi"
        after = [e for e in events if e["event_type"] == "node_end" and e["data"]["node_id"] == "after"]
        assert json.loads(after[0]["data"]["output_preview"]) == {"k": [1]}
        # the child's tokens are not part of the parent's reply unless stream is on
        assert "token" not in types(events)
        assert [m["role"] for m in graph_deps["chat"].read("c1")] == ["user"]

    async def test_stream(self, graph_deps):
        _write_workflow(graph_deps["config"].workspace, "child", self._child())
        events = await collect(make_graph(graph_deps),
                               {"workflow_spec": self._parent(stream=True), "message": "hi"})
        assert "token" in types(events)

    async def test_missing_and_recursive(self, graph_deps):
        events = await collect(make_graph(graph_deps),
                               {"workflow_spec": self._parent("nope"), "message": "hi"})
        assert "not found" in _errors(events)[0]
        _write_workflow(graph_deps["config"].workspace, "loop", self._parent("loop"))
        events = await collect(make_graph(graph_deps),
                               {"workflow_spec": self._parent("loop"), "message": "hi"})
        assert "nested calls" in _errors(events)[0]


def _read_only(fn):
    fn._tool_meta = {"permissions": ("read",)}
    return fn


class _Registry:
    def __init__(self, read_only: set[str]):
        self.read_only = read_only

    def get(self, name):
        def fn():
            return None
        if name in self.read_only:
            _read_only(fn)
            return SimpleNamespace(fn=fn, permissions=("read",))
        return SimpleNamespace(fn=fn, permissions=("write",))


@pytest.mark.asyncio
class TestParallelToolCalls:
    async def _run(self, graph_deps, read_only, parallel=True):
        g = make_graph(graph_deps)
        g.tool_registry = _Registry(read_only)
        active = {"now": 0, "max": 0}

        async def slow(args):
            active["now"] += 1
            active["max"] = max(active["max"], active["now"])
            await asyncio.sleep(0.15)
            active["now"] -= 1
            return f"r{args.get('i')}"

        async def dispatch_tool(name, args, **kw):
            return await slow(args)

        g.dispatch_tool = dispatch_tool
        calls = [tool_call("t_read", {"i": 1}, "c1"), tool_call("t_read", {"i": 2}, "c2"),
                 tool_call("t_write", {"i": 3}, "c3"), tool_call("t_read", {"i": 4}, "c4")]
        from acai.tasks.graph import ToolCallOutcome
        outcomes: list[ToolCallOutcome] = []
        events = [ev async for ev in g.run_tool_round(calls, outcomes, persist=False,
                                                      parallel=parallel)]
        return active, outcomes, events

    async def test_read_only_calls_run_together(self, graph_deps):
        active, outcomes, events = await self._run(graph_deps, {"t_read"})
        assert active["max"] == 2
        assert [o.result for o in outcomes] == ["r1", "r2", "r3", "r4"]
        assert [o.tool_msg["tool_call_id"] for o in outcomes] == ["c1", "c2", "c3", "c4"]
        assert {e["data"]["call_id"] for e in events if e["event_type"] == "tool_end"} == {
            "c1", "c2", "c3", "c4"}

    async def test_off_or_not_read_only(self, graph_deps):
        active, _, _ = await self._run(graph_deps, {"t_read"}, parallel=False)
        assert active["max"] == 1
        _RUNNING.update(now=0, max=0)
        active, _, _ = await self._run(graph_deps, set())
        assert active["max"] == 1

    async def test_tool_loop_uses_it(self, graph_deps):
        g = make_graph(graph_deps)
        g.tool_registry = _Registry({"t_read"})
        seen = {"now": 0, "max": 0}

        async def slow(args):
            seen["now"] += 1
            seen["max"] = max(seen["max"], seen["now"])
            await asyncio.sleep(0.1)
            seen["now"] -= 1
            return "x"

        async def dispatch_tool(name, args, **kw):
            return await slow(args)

        g.dispatch_tool = dispatch_tool
        ScriptedLLM([("", [tool_call("t_read", {}, "a"), tool_call("t_read", {}, "b")]),
                     ("all done", [])]).install(g)
        from acai.tasks.graph import ToolLoopResult
        result = ToolLoopResult()
        events = [ev async for ev in g.tool_loop({"messages": []}, result=result, persist=False)]
        assert seen["max"] == 2 and "tool_end" in types(events)
        assert [m["tool_call_id"] for m in result.added if m["role"] == "tool"] == ["a", "b"]


def test_templated_turn():
    from types import SimpleNamespace as NS
    from acai.tasks.nodes import _templated_turn

    ctx_msgs = [{"role": "user", "content": "hi"}]
    work = {"message": "rendered"}
    assert _templated_turn(NS(data={}), ctx_msgs, work) == ctx_msgs
    assert _templated_turn(NS(data={"prompt_template": "Judge: {{ context }}"}), ctx_msgs, work) == [
        {"role": "user", "content": "rendered"}]
    assert _templated_turn(NS(data={"prompt_template": "Summarise."}), ctx_msgs, work) == ctx_msgs + [
        {"role": "user", "content": "rendered"}]


# ---------------------------------------------------------------------------
# Loop Start / Loop End and Expression
# ---------------------------------------------------------------------------

def _loop_spec(*, cont="n < 4", use_break=False, max_iterations=10):
    nodes = [
        {"id": "s", "type": "start", "data": {}},
        {"id": "L", "type": "loop_start",
         "data": {"vars": ["n", "trail"], "init_n": 0, "init_trail": "",
                  "max_iterations": max_iterations}},
        {"id": "inc", "type": "expression", "data": {"expression": "n + 1"}},
        {"id": "tr", "type": "expression", "data": {"expression": "trail + str(n)"}},
        {"id": "more", "type": "expression", "data": {"expression": cont}},
        {"id": "E", "type": "loop_end", "data": {"loop": "L"}},
        {"id": "w", "type": "test_work", "data": {}},
    ]
    edges = [
        _exec("s", "L"),
        _data("L", "data_n", "inc", "data_n"),
        _data("L", "data_trail", "tr", "data_trail"),
        _data("L", "data_n", "tr", "data_n"),
        _data("inc", "data_value", "more", "data_n"),
        _data("inc", "data_value", "E", "data_next_n"),
        _data("tr", "data_value", "E", "data_next_trail"),
        _exec("E", "w"),
        _data("E", "data_trail", "w", "data_in"),
    ]
    if use_break:
        nodes.append({"id": "c", "type": "condition", "data": {"expression": "value >= 2"}})
        edges += [_exec("L", "c", "exec_body"), _data("inc", "data_value", "c", "data_value"),
                  {**_exec("c", "E", "exec_true"), "targetHandle": "exec_break"},
                  _exec("c", "E", "exec_false")]
    else:
        edges += [_exec("L", "E", "exec_body"), _data("more", "data_value", "E", "data_continue")]
    return {"id": "loop", "nodes": nodes, "edges": edges}


def _work_out(events):
    ends = [e["data"] for e in events if e["event_type"] == "node_end" and e["data"]["node_id"] == "w"]
    return ends[-1]["output_preview"] if ends else None


@pytest.mark.asyncio
async def test_loop_start_end(graph_deps):
    registry.register(_Work)
    events = await collect(make_graph(graph_deps), {"workflow_spec": _loop_spec(), "message": "x"})
    assert "error" not in types(events)
    assert "0123" in _work_out(events)  # n = 0..3 ran; stopped when n + 1 == 4
    loop_ends = [e for e in events if e["event_type"] == "node_end" and e["data"]["node_id"] == "E"]
    assert loop_ends[-1]["data"]["output_preview"] == "done after 4 iteration(s)"


@pytest.mark.asyncio
async def test_loop_break_and_max(graph_deps):
    registry.register(_Work)
    events = await collect(make_graph(graph_deps), {"workflow_spec": _loop_spec(use_break=True),
                                                    "message": "x"})
    # n=0: 1 >= 2 is false, go on; n=1: break, with this round's next values
    assert "01" in _work_out(events) and "012" not in _work_out(events)
    events = await collect(make_graph(graph_deps), {"workflow_spec": _loop_spec(cont="True",
                                                    max_iterations=3), "message": "x"})
    assert "012" in _work_out(events)
    assert any("max_iterations (3)" in e["data"].get("message", "") for e in events
               if e["event_type"] == "warning")


def test_loop_pins_and_typecheck():
    spec = _loop_spec()
    pins = {p.id for p in registry.node_pins(registry.get("loop_start"), {**spec["nodes"][1]["data"]})}
    assert {"data_init_n", "data_n", "data_init_trail", "data_trail", "data_index"} <= pins
    end = registry.node_pins(registry.get("loop_end"), {"loop": "L", "_node_id": "E"}, spec)
    assert {"data_next_n", "data_n", "data_continue", "exec_break"} <= {p.id for p in end}
    expr = registry.node_pins(registry.get("expression"), {"expression": "a + len(b) + [x for x in c][0]"})
    assert [p.id for p in expr if p.side == "left"] == ["data_a", "data_b", "data_c"]
    assert not [d for d in typecheck(spec) if d.get("level") == "error"]


@pytest.mark.parametrize("expr", ["().__class__", "__import__('os')", "(lambda: 1)()",
                                  "open('/etc/passwd')"])
def test_expression_is_sandboxed(expr):
    from acai.tasks.nodes_flow import eval_expression
    with pytest.raises(Exception):
        eval_expression(expr, {})


@pytest.mark.asyncio
async def test_bad_expression_is_a_node_error(graph_deps):
    registry.register(_Work)
    spec = {"id": "x", "nodes": [
        {"id": "s", "type": "start", "data": {}},
        {"id": "bad", "type": "expression", "data": {"expression": "1 / 0"}},
        {"id": "w", "type": "test_work", "data": {}}],
        "edges": [_exec("s", "w"), _data("bad", "data_value", "w", "data_in")]}
    events = await collect(make_graph(graph_deps), {"workflow_spec": spec, "message": "x"})
    errs = [e for e in events if e["event_type"] == "error"]
    assert errs and "ZeroDivisionError" in errs[0]["data"]["message"]


def test_loop_variable_types_are_deduced():
    import json as _json
    from acai.tasks.nodes_flow import loop_var_types
    path = os.path.join(os.path.dirname(__file__), "..", "..", "acai", "workflows",
                        "custom-agent-loop", "definition.json")
    with open(path) as f:
        spec = _json.load(f)
    assert loop_var_types("rounds", spec) == {"messages": "message_list"}
    end = registry.node_pins(registry.get("loop_end"), {"loop": "rounds", "_node_id": "rounds_end"}, spec)
    assert {p.id: p.pin_type for p in end if p.id.endswith("messages")} == {
        "data_next_messages": "message_list", "data_messages": "message_list"}
    # a string into the next value is a type error now
    spec["edges"].append({"id": "x", "source": "acc", "sourceHandle": "data_text", "target": "rounds_end",
                          "targetHandle": "data_next_messages", "type": "data"})
    errors = [d for d in typecheck(spec) if d.get("severity") == "error"]
    assert any("incompatible" in d["message"] and "messages (next)" in d["message"] for d in errors)
    # nothing typed wired: any (and from the reader when only that is typed)
    spec2 = _loop_spec()
    assert loop_var_types("L", spec2) == {"n": "any", "trail": "any"}


# ---------------------------------------------------------------------------
# Variables: set once, read anywhere
# ---------------------------------------------------------------------------

def _var_spec(extra_nodes=(), extra_edges=()):
    return {"id": "vars", "nodes": [
        {"id": "s", "type": "start", "data": {}},
        {"id": "n", "type": "expression", "data": {"expression": "len(message[\"content\"]) * 10"}},
        {"id": "set", "type": "set_variable", "data": {"name": "size"}},
        {"id": "g1", "type": "get_variable", "data": {"name": "size"}},
        {"id": "g2", "type": "get_variable", "data": {"name": "size"}},
        {"id": "total", "type": "expression", "data": {"expression": "str(a + b)"}},
        {"id": "o", "type": "print", "data": {}},
        *extra_nodes],
        "edges": [
            {"id": "e1", "source": "s", "target": "o", "sourceHandle": "exec_out",
             "targetHandle": "exec_in", "type": "exec"},
            {"id": "e2", "source": "s", "target": "n", "sourceHandle": "data_message",
             "targetHandle": "data_message", "type": "data"},
            {"id": "e3", "source": "n", "target": "set", "sourceHandle": "data_value",
             "targetHandle": "data_value", "type": "data"},
            {"id": "e4", "source": "g1", "target": "total", "sourceHandle": "data_value",
             "targetHandle": "data_a", "type": "data"},
            {"id": "e5", "source": "g2", "target": "total", "sourceHandle": "data_value",
             "targetHandle": "data_b", "type": "data"},
            {"id": "e6", "source": "total", "target": "o", "sourceHandle": "data_value",
             "targetHandle": "data_value", "type": "data"},
            *extra_edges]}


@pytest.mark.asyncio
async def test_variable_read_twice(graph_deps):
    events = await collect(make_graph(graph_deps), {"workflow_spec": _var_spec(), "message": "hey"})
    assert not _errors(events)
    printed = [e["data"] for e in events if e["event_type"] == "print"]
    assert printed and "60" in json.dumps(printed[0]), events


def test_variable_checks():
    from acai.tasks.nodes_flow import variable_type
    assert not [d for d in typecheck(_var_spec()) if d["code"].startswith("variable")]
    assert variable_type("size", _var_spec()) == "any"  # an Expression's value
    twice = _var_spec([{"id": "set2", "type": "set_variable", "data": {"name": "size"}}])
    assert {d["code"] for d in typecheck(twice)} >= {"variable_set_twice"}
    missing = _var_spec([{"id": "g3", "type": "get_variable", "data": {"name": "nope"}},
                         {"id": "set3", "type": "set_variable", "data": {}}])
    codes = {d["code"] for d in typecheck(missing)}
    assert {"variable_not_set", "variable_unnamed"} <= codes
    loop = _var_spec([{"id": "self", "type": "set_variable", "data": {"name": "me"}},
                      {"id": "gme", "type": "get_variable", "data": {"name": "me"}}],
                     [{"id": "c", "source": "gme", "target": "self", "sourceHandle": "data_value",
                       "targetHandle": "data_value", "type": "data"}])
    assert "variable_cycle" in {d["code"] for d in typecheck(loop)}


def test_variable_type_follows_its_source():
    from acai.tasks.nodes_flow import variable_type
    spec = {"nodes": [{"id": "s", "type": "start", "data": {}},
                      {"id": "set", "type": "set_variable", "data": {"name": "msg"}},
                      {"id": "g", "type": "get_variable", "data": {"name": "msg"}}],
            "edges": [{"source": "s", "target": "set", "sourceHandle": "data_message",
                       "targetHandle": "data_value", "type": "data"}]}
    assert variable_type("msg", spec) == "message"
    pins = registry.node_pins(registry.get("get_variable"), {"name": "msg", "_node_id": "g"}, spec)
    assert [(p.id, p.pin_type, p.side) for p in pins] == [("data_value", "message", "right")]


# ---------------------------------------------------------------------------
# The per-call tool loop (Split → For Each → Approve → Run → Tool Round Messages)
# ---------------------------------------------------------------------------

_PER_CALL = os.path.join(os.path.dirname(__file__), "..", "..", "acai", "workflows",
                         "per-call-tools")


def test_per_call_tools_definition_matches_code():
    from acai.tasks.flow_dsl import compile_code
    with open(os.path.join(_PER_CALL, "workflow.py")) as f:
        spec = compile_code(f.read())
    with open(os.path.join(_PER_CALL, "definition.json")) as f:
        assert spec == json.load(f)
    gate = next(e for e in spec["edges"] if e["source"] == "gate" and e["target"] == "run"
                and e["type"] == "data")  # `if (gate := ...)`: the body reads gate's outputs
    assert gate["sourceHandle"] == "data_call_out"
    assert not [d for d in typecheck(spec) if d.get("severity") == "error"]


@pytest.mark.asyncio
async def test_per_call_tools_runs_approved_and_answers_denied(graph_deps, chat_store):
    from acai.orchestrator.input_queue import InputQueue

    from .loop_helpers import FakeTools, answer_when_asked

    with open(os.path.join(_PER_CALL, "definition.json")) as f:
        spec = json.load(f)
    conv = chat_store.create(title="per call")
    queue = InputQueue()
    g = make_graph(graph_deps, conversation=conv.id, input_queue=queue)
    tools = FakeTools().install(g)
    llm = ScriptedLLM([("checking", [tool_call("read_file", {"path": "a"}, "a"),
                                     tool_call("shell_run", {"cmd": "rm -rf /"}, "b")]),
                       ("all done", [])]).install(g)
    task = asyncio.ensure_future(answer_when_asked(queue, conv.id, "no"))
    events = await collect(g, {"workflow_spec": spec, "message": "go", "agent": "default"})
    await task
    assert not _errors(events), events
    assert [c[0] for c in tools.calls] == ["read_file"]  # the denied call never ran
    second = llm.payloads[1]["messages"]
    assistant = next(m for m in second if m.get("tool_calls"))
    assert [c["id"] for c in assistant["tool_calls"]] == ["a", "b"]
    answers = [m for m in second if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in answers] == ["a", "b"]
    assert answers[0]["content"] == "result of read_file"
    assert answers[1]["content"].startswith("[Denied by user]")
    rows = [m["role"] for m in chat_store.read(conv.id)]
    assert rows == ["assistant", "tool_call", "tool_result", "tool_call", "tool_result",
                    "assistant"]  # the text before the tools, both calls, the final reply
