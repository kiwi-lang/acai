"""compress_context node: compress a wired conversation (pure) or the stored one."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from acai.tasks.nodes import NodeContext, get

from tests.tasks.test_graph import _make_graph

CONV = [{"role": "system", "content": "sys"},
        {"role": "user", "content": "x" * 5000},
        {"role": "tool_call", "name": "fs_read", "content": '{"path": "a"}'},
        {"role": "tool_result", "name": "fs_read", "content": "file body"},
        {"role": "assistant", "content": "y" * 5000, "audit_id": "r1"}]
SUMMARY = [{"role": "system", "content": "sys"}, {"role": "system", "content": "summary"}]


async def _run(graph, *, inputs=None, data=None):
    node = get("compress_context")
    ctx = NodeContext(graph=graph, node_id="c", data=data or {}, inputs=inputs or {},
                      work={"conversation": graph.conversation})
    return [x async for x in node.execute(ctx)]


def _patched(needed=True, result=(SUMMARY, True), side_effect=None):
    cm = MagicMock(return_value=result, side_effect=side_effect)
    nc = MagicMock(return_value=needed)
    return cm, nc, (patch("acai.orchestrator.agent_store.compress_messages", cm),
                    patch("acai.orchestrator.agent_store.needs_compression", nc),
                    patch("acai.provider.create_llm"))


@pytest.mark.asyncio
async def test_wired_conversation_is_compressed_without_persisting():
    g = _make_graph(chat=MagicMock(), conversation="conv-1")
    cm, _, ps = _patched()
    with ps[0], ps[1], ps[2]:
        out = await _run(g, inputs={"conversation": CONV})
    sent = cm.call_args.args[0]
    assert all(m["role"] in ("system", "user", "assistant") for m in sent)  # tool rows folded
    assert "audit_id" not in sent[-1]
    assert out[-1] == {"type": "output", "data": {"context": SUMMARY, "compressed": True, "summary": ""}}
    ev = out[0]["data"]
    assert ev["event_type"] == "context_compressed" and ev["data"]["persisted"] is False
    g.chat.write.assert_not_called()
    g.chat.read.assert_not_called()


@pytest.mark.asyncio
async def test_wired_under_budget_passes_folded_input_through():
    g = _make_graph(chat=MagicMock(), conversation="conv-1")
    cm, _, ps = _patched(needed=False)
    with ps[0], ps[1], ps[2]:
        out = await _run(g, inputs={"conversation": CONV})
    assert len(out) == 1 and out[0]["data"]["compressed"] is False
    ctx_msgs = out[0]["data"]["context"]
    assert len(ctx_msgs) == 3 and "<tool_history>" in ctx_msgs[-1]["content"]
    cm.assert_not_called()


@pytest.mark.asyncio
async def test_wired_failure_warns_and_passes_through():
    g = _make_graph(chat=MagicMock(), conversation="conv-1")
    _, _, ps = _patched(side_effect=RuntimeError("llm down"))
    with ps[0], ps[1], ps[2]:
        out = await _run(g, inputs={"conversation": CONV})
    assert out[0]["type"] == "warning" and "llm down" in out[0]["data"]["message"]
    assert out[-1]["data"]["compressed"] is False and len(out[-1]["data"]["context"]) == 3


@pytest.mark.asyncio
async def test_unwired_compresses_and_saves_stored_conversation():
    chat = MagicMock()
    chat.read.side_effect = [CONV, SUMMARY]  # before, then after the write
    g = _make_graph(chat=chat, conversation="conv-1")
    _, _, ps = _patched()
    with ps[0], ps[1], ps[2]:
        out = await _run(g)
    chat.write.assert_called_once_with("conv-1", SUMMARY)
    assert out[0]["data"]["event_type"] == "context_compressed"
    assert out[-1]["data"] == {"context": SUMMARY, "compressed": True, "summary": ""}


@pytest.mark.asyncio
@pytest.mark.parametrize("data,threshold,keep", [
    ({}, 0.60, 6),
    ({"threshold": "0.8", "keep_recent": 2}, 0.8, 2),
    ({"force": True, "threshold": 0.9}, 0.0, 6),
])
async def test_settings(data, threshold, keep):
    g = _make_graph(chat=MagicMock(), conversation="conv-1")
    _, nc, ps = _patched(needed=False)
    with ps[0], ps[1], ps[2]:
        await _run(g, inputs={"conversation": CONV}, data=data)
    assert nc.call_args.kwargs == {"threshold": threshold, "keep_recent": keep}


def test_pins():
    nt = get("compress_context")
    ids = {p.id: p for p in nt.pins}
    assert ids["data_conversation"].side == "left" and ids["data_conversation"].optional
    assert ids["data_context"].side == "right" and ids["data_context"].pin_type == "message_list"


# ----------------------------------------------------------------------
# wired into agent_loop / the converse blueprint
# ----------------------------------------------------------------------

@pytest.mark.asyncio
async def test_wired_persist_keeps_this_turns_message():
    turn = {"role": "user", "content": "new question"}
    g = _make_graph(chat=MagicMock(), conversation="conv-1")
    g.chat.read.return_value = CONV + [turn]  # stored = history + this turn
    _, _, ps = _patched()
    with ps[0], ps[1], ps[2]:
        out = await _run(g, inputs={"conversation": CONV}, data={"persist": True})
    g.chat.write.assert_called_once_with("conv-1", SUMMARY + [turn])
    ev = out[0]["data"]["data"]
    assert ev["persisted"] is True and ev["conversation"] == "conv-1"


@pytest.mark.asyncio
async def test_wired_persist_refuses_unrelated_input():
    g = _make_graph(chat=MagicMock(), conversation="conv-1")
    g.chat.read.return_value = [{"role": "user", "content": "something else"}]
    _, _, ps = _patched()
    with ps[0], ps[1], ps[2]:
        out = await _run(g, inputs={"conversation": CONV}, data={"persist": True})
    g.chat.write.assert_not_called()
    assert any(o["type"] == "warning" and "not saved" in o["data"]["message"] for o in out)
    assert out[-1]["data"] == {"context": SUMMARY, "compressed": True, "summary": ""}


@pytest.mark.asyncio
@pytest.mark.parametrize("stored,history_len", [
    ([{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
      {"role": "user", "content": "hi"}], 2),
    ([{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}], 2),
    ([], 0),
])
async def test_start_history_excludes_this_turn(stored, history_len):
    graph = MagicMock(conversation="conv-1")
    graph.chat.read.return_value = stored
    ctx = NodeContext(graph=graph, node_id="start", data={}, inputs={}, work={"message": "hi"})
    out = [x async for x in get("start").execute(ctx)][-1]["data"]
    assert out["conversation"] == stored and out["history"] == stored[:history_len]
    assert out["message"] == {"role": "user", "content": "hi"}


@pytest.mark.asyncio
async def test_agent_loop_history_replaces_stored_conversation():
    graph = MagicMock()
    graph.prepare.side_effect = RuntimeError("stop after prepare")
    graph._error_event.return_value = {"event_type": "error", "data": {}}
    node = get("agent_loop")
    ctx = NodeContext(graph=graph, node_id="agent", data={"persist": True},
                      inputs={"history": SUMMARY, "knowledge_context": "kc"}, work={})
    [x async for x in node.execute(ctx)]
    kwargs = graph.prepare.call_args.kwargs
    assert kwargs["messages"] == SUMMARY
    assert kwargs["extra_context"] == {"knowledge_context": "kc"}  # history is not a template var


def test_prepare_renders_given_messages(tmp_path):
    import json as _json

    chat = MagicMock()
    g = _make_graph(chat=chat, conversation="conv-1")
    conv_file = tmp_path / "conversation.json"
    conv_file.write_text(_json.dumps([{"role": "user", "content": "STORED"}]))
    agent_def = MagicMock(system_template="system.j2", output_format="messages", name="x")
    with patch("acai.orchestrator.agent_store.hydrate_task") as hydrate, \
            patch.object(g, "agent", return_value=agent_def), \
            patch.object(g, "_resolve_tools", return_value=(None, "")), \
            patch.object(g, "_record_run_meta"):
        hydrate.return_value = [{"role": "user", "content": "x"}]
        try:
            g.prepare("x", {"spec_path": str(conv_file)},
                      messages=[{"role": "user", "content": "GIVEN", "audit_id": "r"}])
        except Exception:
            pass
    resolved = hydrate.call_args.args[2]
    assert resolved["messages"] == [{"role": "user", "content": "GIVEN"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("persist", [True, False])
async def test_converse_blueprint_sends_compressed_history(persist, load_balancer, chat_store,
                                                          graph_deps, worker_requests):
    import json as _json
    import os

    from acai.tasks.dynamic import DynamicGraph
    wf = os.path.join(os.path.dirname(__file__), "..", "..", "acai", "workflows", "converse")
    with open(os.path.join(wf, "definition.json")) as f:
        spec = _json.load(f)
    for node in spec["nodes"]:
        if node["type"] == "compress_context":
            assert node["data"]["persist"] is True
            node["data"]["persist"] = persist
    conv = chat_store.create(title="c")
    for i in range(10):
        chat_store.append(conv.id, {"role": "user" if i % 2 == 0 else "assistant",
                                    "content": f"old turn {i}"})
    chat_store.append(conv.id, {"role": "user", "content": "latest question"})
    summary = [{"role": "system", "content": "SUMMARY OF OLD TURNS"}]
    work = {"message": "latest question", "conversation": conv.id, "agent": "default",
            "spec_path": chat_store._msg_path(conv.id), "stream_id": conv.id,
            "workflow_spec": spec, "workflow_dir": wf}
    with patch("acai.orchestrator.agent_store.needs_compression", return_value=True), \
            patch("acai.provider.create_llm"), \
            patch("acai.orchestrator.agent_store.compress_messages",
                  return_value=(summary, True)) as compress:
        async with load_balancer.acquire() as worker:
            graph = DynamicGraph.from_work(worker, work, **graph_deps)
            events = [ev async for ev in graph.run(work)]
    types = [e["event_type"] for e in events]
    assert "context_compressed" in types and types[-1] == "done"
    compressed_input = compress.call_args.args[0]
    assert all("latest question" not in m["content"] for m in compressed_input)  # Start.history
    sent = _json.dumps(worker_requests[-1]["messages"])
    assert "SUMMARY OF OLD TURNS" in sent and "old turn 3" not in sent
    assert sent.count("latest question") == 1  # appended once, by Append Message
    stored = chat_store.read(conv.id)
    if persist:  # kept for the next turn, this turn's message after the summary
        assert stored[0]["content"] == "SUMMARY OF OLD TURNS"
        assert stored[1] == {"role": "user", "content": "latest question"}
    else:  # the agent still got the summary, through the history wire
        assert stored[0]["content"] == "old turn 0"


# ----------------------------------------------------------------------
# conversation summaries into memory
# ----------------------------------------------------------------------

MARKED = [{"role": "system", "content": "sys"},
          {"role": "system", "content": "[Conversation summary — earlier messages compressed]\n\n"
                                        "We chose the zebra layout for the dashboard."}]


@pytest.mark.asyncio
async def test_summary_output_and_remember_node(tmp_path):
    from acai.memory import service as memory

    graph = _make_graph()
    graph.conversation = "conv1"
    graph.config = MagicMock(workspace=str(tmp_path))
    graph.chat.get_meta = MagicMock(return_value={"title": "Dashboard work"})
    cm, nc, patches = _patched(result=(MARKED, True))
    with patches[0], patches[1], patches[2]:
        out = await _run(graph, inputs={"conversation": CONV})
    summary = out[-1]["data"]["summary"]
    assert summary == "We chose the zebra layout for the dashboard."

    node = get("remember_summary")
    ctx = NodeContext(graph=graph, node_id="r", data={}, inputs={"summary": summary},
                      work={"conversation": graph.conversation, "project": ""})
    res = [x async for x in node.execute(ctx)]
    doc_id = res[-1]["data"]["doc_id"]
    assert doc_id == f"summary:_global:{graph.conversation}.md"
    assert res[0]["data"]["event_type"] == "memory_write"
    hits = memory.search(str(tmp_path), "zebra layout dashboard", k=3)
    assert hits and hits[0].chunk.doc_id == doc_id and hits[0].chunk.kind == "summary"
    assert "Dashboard work" in hits[0].chunk.text

    ctx = NodeContext(graph=graph, node_id="r", data={}, inputs={"summary": ""},
                      work={"conversation": graph.conversation})
    assert [x async for x in node.execute(ctx)] == [{"type": "output", "data": {"doc_id": ""}}]
    ctx = NodeContext(graph=graph, node_id="r", data={"enabled": False}, inputs={"summary": "x"},
                      work={"conversation": graph.conversation})
    assert [x async for x in node.execute(ctx)][-1]["data"]["doc_id"] == ""


def test_remember_summary_service(tmp_path):
    import os

    from acai.memory import service as memory

    ws = str(tmp_path)
    assert memory.summary_of(MARKED) == "We chose the zebra layout for the dashboard."
    assert memory.summary_of([{"role": "system", "content": "plain"}]) == ""
    assert memory.remember_summary(ws, "c1", "  ") is None
    r = memory.remember_summary(ws, "c1", "first summary about llamas", project="proj")
    assert r["doc_id"] == "summary:proj:c1.md" and os.path.isfile(r["path"])
    memory.remember_summary(ws, "c1", "longer summary about llamas and alpacas", project="proj")
    docs = [d for d in memory.workspace_index(ws).documents() if d["kind"] == "summary"]
    assert len(docs) == 1 and docs[0]["project"] == "proj"
    assert "alpacas" in memory.workspace_index(ws).doc_chunks("summary:proj:c1.md")[0]["text"]
    import glob

    memory.reset_cache()                                   # a rebuilt index finds it again through sync
    for db in glob.glob(os.path.join(ws, "memory", "*.db*")):
        os.remove(db)
    memory.sync(ws, force=True)
    assert any(d["doc_id"] == "summary:proj:c1.md" for d in memory.workspace_index(ws).documents())


@pytest.mark.asyncio
async def test_legacy_compress_indexes_summary(tmp_path):
    from acai.memory import service as memory

    graph = _make_graph()
    graph.conversation = "conv2"
    graph.config = MagicMock(workspace=str(tmp_path))
    graph.config.active_provider.return_value = MagicMock(context_window=1000)
    graph.chat.read = MagicMock(return_value=CONV)
    graph.chat.get_meta = MagicMock(return_value={"title": "T"})
    cm, nc, patches = _patched(result=(MARKED, True))
    with patches[0], patches[1], patches[2]:
        ev = await graph._try_compress_conversation({"conversation": graph.conversation})
    assert ev and ev["event_type"] == "context_compressed"
    docs = [d["doc_id"] for d in memory.workspace_index(str(tmp_path)).documents()]
    assert f"summary:_global:{graph.conversation}.md" in docs


def test_blueprints_wire_remember_summary():
    import json as _json
    import os

    for wf in ("converse", "think", "converse-scribe"):
        path = os.path.join(os.path.dirname(__file__), "..", "..", "acai", "workflows", wf, "definition.json")
        with open(path) as f:
            spec = _json.load(f)
        edges = {(e["source"], e["sourceHandle"], e["target"], e["targetHandle"]) for e in spec["edges"]}
        assert ("compress", "data_summary", "remember", "data_summary") in edges, wf
        assert ("compress", "exec_out", "remember", "exec_in") in edges, wf
        assert ("remember", "exec_out", "turn", "exec_in") in edges, wf
