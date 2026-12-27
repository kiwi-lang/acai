"""Template and LLM Call: an Agent Call rebuilt from workflow parts."""

from __future__ import annotations

import pytest

from acai.tasks import nodes as registry
from acai.tasks.nodes import node_pins
from acai.tasks.nodes_llm import (
    LLMCallNode,
    TemplateNode,
    render_template,
    template_names,
    transcript,
)

from .loop_helpers import ScriptedLLM, collect, make_graph, run_node, tool_call


def test_template_names():
    src = ("{{ system }} {% for m in history %}{{ m.content }}{% endfor %}"
           "{% set n = 2 %}{{ n }} {{ loop }} {{ history | transcript }} {{ task.title }}")
    assert template_names(src) == ["system", "history", "task"]
    assert template_names("{{ text }} {{ role }} {{ x }}") == ["x"]
    assert template_names("{{ text }} {{ x }}", reserved=True) == ["text"]
    assert template_names("{% if %}") == []  # does not parse: no pins
    # order of first use in the blocks, not in plain text or string literals (as the editor)
    assert template_names("a b {{ x | default('a b') }} {{ f(y, k=z) }} {% if a == b %}{% endif %}") == [
        "x", "f", "y", "z", "a", "b"]


def test_render_and_filters():
    hist = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": None}, "junk"]
    assert transcript(hist) == "user: hi\nassistant: "
    assert render_template("{{ h | transcript }}|{{ d | json }}|{{ gone }}",
                           {"h": hist[:1], "d": {"a": 1}}) == 'user: hi|{"a": 1}|'
    with pytest.raises(Exception):  # sandboxed: no reaching into Python internals
        render_template("{{ x.__class__.__mro__[1].__subclasses__() }}", {"x": ""})


def test_template_pins_follow_the_template():
    nt = registry.get("template")
    ids = [p.id for p in node_pins(nt, {"template": "{{ a }} and {{ b }}"})]
    assert ids[-2:] == ["data_a", "data_b"]


@pytest.mark.asyncio
class TestTemplateNode:
    async def test_render(self, graph_deps):
        r = await run_node(TemplateNode(), make_graph(graph_deps),
                           inputs={"name": "Ada", "items": [1, 2]},
                           data={"template": "Hi {{ name }}: {% for i in items %}{{ i }}{% endfor %}"
                                             " {{ inline }}", "inline": "set here",
                                 "role": "system"})
        assert r["out"]["text"] == "Hi Ada: 12 set here"
        assert r["out"]["message"] == {"role": "system", "content": "Hi Ada: 12 set here"}

    async def test_missing_value_is_empty_and_reserved_warns(self, graph_deps):
        r = await run_node(TemplateNode(), make_graph(graph_deps),
                           data={"template": "[{{ x }}][{{ text }}]"})
        assert r["out"]["text"] == "[][]" and r["out"]["message"]["role"] == "user"
        assert r["warnings"] and "text" in str(r["warnings"][0])

    async def test_bad_template_is_an_error(self, graph_deps):
        with pytest.raises(ValueError, match="Template"):
            await run_node(TemplateNode(), make_graph(graph_deps), data={"template": "{{ x | nope }}"})


@pytest.mark.asyncio
class TestLLMCall:
    async def _payload(self, graph_deps, inputs=None, data=None):
        g = make_graph(graph_deps)
        llm = ScriptedLLM([("hello", [])]).install(g)
        r = await run_node(LLMCallNode(), g, inputs=inputs or {}, data=data or {})
        events = [ev async for ev in r["out"]["stream"]]
        return r, llm.payloads[0], events, g

    async def test_prompt_only(self, graph_deps):
        r, payload, events, _ = await self._payload(graph_deps, inputs={"prompt": "hi"})
        assert payload["messages"] == [{"role": "user", "content": "hi"}]
        assert payload["kind"] == "llm_complete"
        assert not {"tools", "provider", "sampling", "response_format"} & set(payload)
        assert events[0]["data"]["token"] == "hello"
        assert r["out"]["messages_sent"] == payload["messages"]

    async def test_system_history_and_options(self, graph_deps):
        hist = [{"role": "system", "content": "old"}, {"role": "user", "content": "q"}]
        _, payload, _, _ = await self._payload(graph_deps, inputs={
            "system": "be brief", "messages": hist, "prompt": "and?",
            "options": {"temperature": 0.2}, "tools": [{"type": "function", "function": {"name": "t"}}],
            "format": {"title": "Answer", "type": "object"}},
            data={"provider": "local", "model": "m1"})
        assert [m["content"] for m in payload["messages"]] == ["be brief", "q", "and?"]
        assert payload["sampling"]["temperature"] == 0.2
        assert payload["tools"][0]["function"]["name"] == "t"
        assert payload["provider"] == {"name": "local", "model": "m1"}
        assert payload["response_format"]["json_schema"]["name"] == "Answer"

    async def test_history_keeps_its_system_without_system_pin(self, graph_deps):
        _, payload, _, _ = await self._payload(graph_deps, inputs={
            "messages": '[{"role": "system", "content": "s"}]', "tools": "not json"})
        assert payload["messages"] == [{"role": "system", "content": "s"}] and "tools" not in payload

    async def test_model_alone_uses_the_active_provider(self, graph_deps):
        _, payload, _, g = await self._payload(graph_deps, inputs={"prompt": "x"},
                                               data={"model": "m2"})
        assert payload["provider"] == {"name": g.config.active_provider().name, "model": "m2"}

    async def test_nothing_to_send_warns(self, graph_deps):
        r, _, _, _ = await self._payload(graph_deps)
        assert r["warnings"]


CODE = '''
from acai.tasks.flow import *


@workflow("llm-parts", name="LLM parts")
def llm_parts(start):
    """Agent Call rebuilt: two templates, an LLM call, accumulate."""
    system = template(template="You answer {{ style }}.", style="briefly", role="system")
    prompt = template(template="History:\\n{{ history | transcript }}\\n\\nUser: {{ turn.content }}",
                      history=start.history, turn=start.message)
    call = llm_call(system=system.text, prompt=prompt.text)
    acc = accumulate(stream=call.stream)
    output = output()
'''


def test_code_form_refuses_an_output_name_as_input():
    from acai.tasks.flow_dsl import CodeError, compile_code

    bad = CODE.replace("turn=start.message", "message=start.message")
    with pytest.raises(CodeError, match="'message' is an output of template"):
        compile_code(bad)


@pytest.mark.asyncio
async def test_agent_call_rebuilt_in_a_workflow(graph_deps):
    from acai.tasks.flow_dsl import compile_code

    spec = compile_code(CODE)
    prompt = next(n for n in spec["nodes"] if n["id"] == "prompt")
    wired = {e["targetHandle"] for e in spec["edges"] if e["target"] == "prompt"}
    assert {"data_history", "data_turn"} <= wired, (prompt, spec["edges"])
    g = make_graph(graph_deps)
    llm = ScriptedLLM([("short answer", [tool_call("ignored")])]).install(g)
    events = await collect(g, {"workflow_spec": spec, "message": "why?",
                               "history_override": [{"role": "user", "content": "earlier"}]})
    assert not [e for e in events if e["event_type"] == "error"], events
    sent = llm.payloads[0]["messages"]
    assert sent[0] == {"role": "system", "content": "You answer briefly."}
    assert sent[1]["role"] == "user" and sent[1]["content"].endswith("User: why?")
    assert "user: earlier" in sent[1]["content"]
    assert llm.payloads[0]["agent"] == "" and "tools" not in llm.payloads[0]
