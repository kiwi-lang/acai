"""Context curation: Render Transcript, Edit Messages, Curate Context."""

from __future__ import annotations

import json

import pytest

from acai.tasks.nodes import get
from acai.tasks.nodes_context import apply_edits, parse_edits, render_transcript

from .loop_helpers import make_graph, run_node


def _conv():
    return [
        {"role": "system", "content": "be brief"},                       # 0
        {"role": "user", "content": "fix the bug"},                       # 1
        {"role": "assistant", "content": "", "tool_calls": [             # 2
            {"id": "t1", "type": "function", "function": {"name": "read", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "t1", "name": "read", "content": "x" * 50},  # 3
        {"role": "assistant", "content": "found it in a.py"},            # 4
        {"role": "user", "content": "thanks, now add a test"},           # 5
    ]


def test_render_numbers_marks_and_cuts():
    text = render_transcript(_conv(), max_chars=20, protected={0, 5})
    assert "[0] system [protected]:" in text and "[5] user [protected]:" in text
    assert "(calls tools: read)" in text and "[3] tool read:" in text
    assert "chars cut" in text


def test_drop_keeps_protected_and_tool_pairs():
    out, rep = apply_edits(_conv(), {"drop": [0, 3, 5, 99, "x"]})
    roles = [m["role"] for m in out]
    # 0 and 5 are protected (system, last user); 3 takes its call (2) with it
    assert roles == ["system", "user", "assistant", "user"]
    assert rep["dropped"] == 2 and len(rep["skipped"]) == 4


def test_protected_tool_pair_stays():
    conv = _conv()[:4]  # the tool result is the last message
    out, rep = apply_edits(conv, {"drop": [2]}, protect="last")
    assert len(out) == 4 and any("protected" in s for s in rep["skipped"])


def test_replace_summarize_insert():
    out, rep = apply_edits(_conv(), {
        "replace": [{"id": 4, "content": "bug: a.py"}, {"id": 0, "content": "no"}],
        "summarize": [{"from": 1, "to": 3, "summary": "user asked for a fix; a.py read"}],
        "insert": [{"after": -1, "role": "system", "content": "first"},
                   {"after": 4, "role": "user", "content": "(note)"}],
        "note": "tidied"})
    texts = [m["content"] for m in out]
    assert texts[0] == "first" and texts[1] == "be brief"
    assert texts[2].startswith("[Summary of earlier messages]")
    assert texts[3:] == ["bug: a.py", "(note)", "thanks, now add a test"]
    assert rep["summarized"] == 1 and rep["replaced"] == 1 and rep["inserted"] == 2
    assert rep["note"] == "tidied" and any("replace" in s for s in rep["skipped"])


def test_bad_summaries_and_inserts_are_skipped():
    out, rep = apply_edits(_conv(), {"summarize": [{"from": 4, "to": 2, "summary": "x"},
                                                   {"from": 0, "to": 0, "summary": "s"}],
                                     "insert": ["nope"]})
    assert out == _conv() and len(rep["skipped"]) == 3


def test_rewrite_keeps_protected_messages():
    out, rep = apply_edits(_conv(), {"messages": [
        {"role": "user", "content": "context: bug fixed in a.py"},
        {"role": "tool", "content": "dropped: tool rows cannot stand alone"},
        {"role": "assistant", "content": "ok"}]})
    assert rep["rewritten"]
    assert [m["content"] for m in out] == ["be brief", "context: bug fixed in a.py", "ok",
                                           "thanks, now add a test"]
    same, rep = apply_edits(_conv(), {"messages": [{"role": "bogus", "content": 1}]})
    assert same == _conv() and rep["skipped"]


def test_parse_edits():
    assert parse_edits('```json\n{"drop": [1],}\n```') == {"drop": [1]}
    assert parse_edits([{"role": "user", "content": "a"}]) == {
        "messages": [{"role": "user", "content": "a"}]}
    assert parse_edits("no json here") is None and parse_edits("") is None


@pytest.mark.asyncio
async def test_render_and_edit_nodes(graph_deps):
    graph = make_graph(graph_deps)
    r = await run_node(get("render_transcript"), graph, {"messages": _conv()})
    assert r["out"]["count"] == 6 and "[5] user [protected]" in r["out"]["text"]
    r = await run_node(get("edit_messages"), graph,
                       {"messages": _conv(), "edits": '{"drop": [4]}'})
    assert r["out"]["changed"] and len(r["out"]["messages_out"]) == 5
    r = await run_node(get("edit_messages"), graph, {"messages": _conv(), "edits": "??"})
    assert not r["out"]["changed"] and r["warnings"]


def _install(graph, replies):
    sent = []

    async def dispatch(payload, *, stream_mode="token"):
        sent.append((payload, stream_mode))
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        yield {"event_type": "token", "data": {"token": reply}}

    graph.dispatch = dispatch
    return sent


@pytest.mark.asyncio
async def test_curate_context_applies_the_models_edits(graph_deps):
    graph = make_graph(graph_deps)
    sent = _install(graph, [json.dumps({"drop": [4], "note": "dropped chatter"})])
    r = await run_node(get("curate_context"), graph,
                       {"messages": _conv(), "instructions": "drop chatter",
                        "provider": "p1", "model": "m1"}, node_id="cur")
    payload, mode = sent[0]
    assert mode == "silent" and payload["response_format"]["type"] == "json_schema"
    assert payload["provider"] == {"name": "p1", "model": "m1"}
    prompt = payload["messages"][0]["content"]
    assert "drop chatter" in prompt and "[4] assistant:" in prompt
    assert r["out"]["changed"] and r["out"]["note"] == "dropped chatter"
    assert len(r["out"]["messages_out"]) == 5
    assert r["out"]["report"]["tokens_after"] < r["out"]["report"]["tokens_before"]
    assert r["events"][0]["event_type"] == "context_curated"


@pytest.mark.asyncio
async def test_curate_context_rewrite_mode_and_edit_mode_ignores_rewrites(graph_deps):
    graph = make_graph(graph_deps)
    rewrite = json.dumps({"messages": [{"role": "user", "content": "all in one"}]})
    _install(graph, [rewrite, rewrite])
    r = await run_node(get("curate_context"), graph, {"messages": _conv(), "mode": "rewrite"})
    assert [m["content"] for m in r["out"]["messages_out"]] == [
        "be brief", "all in one", "thanks, now add a test"]
    r = await run_node(get("curate_context"), graph, {"messages": _conv()})
    assert not r["out"]["changed"]  # "messages" only counts in rewrite mode


@pytest.mark.asyncio
async def test_curate_context_never_breaks_the_run(graph_deps):
    graph = make_graph(graph_deps)
    _install(graph, [RuntimeError("model down"), "I would drop some things"])
    r = await run_node(get("curate_context"), graph, {"messages": _conv()})
    assert r["out"]["messages_out"] == _conv() and "model down" in r["warnings"][0]["message"]
    r = await run_node(get("curate_context"), graph, {"messages": _conv()})
    assert r["out"]["messages_out"] == _conv() and r["out"]["report"]["raw"]
    # small contexts skip the call (no reply is scripted: it would fail)
    r = await run_node(get("curate_context"), graph, {"messages": _conv(), "min_tokens": 10**6})
    assert r["out"]["note"] == "under min_tokens"
    r = await run_node(get("curate_context"), graph, {"messages": []})
    assert r["out"]["messages_out"] == []
