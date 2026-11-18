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
    assert out[-1] == {"type": "output", "data": {"context": SUMMARY, "compressed": True}}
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
    assert out[-1]["data"] == {"context": SUMMARY, "compressed": True}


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
