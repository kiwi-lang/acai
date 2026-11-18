"""Assistant replies carry their audit id; UI-only keys never reach a model."""

from __future__ import annotations

from unittest.mock import MagicMock

from acai.orchestrator.agent_store import fold_tool_history
from acai.provider.base import strip_ui_keys
from acai.tasks.graph import CompletedAcc


def _graph(audit_id: str):
    from tests.tasks.test_graph import _make_graph

    audit = MagicMock()
    audit.request_id = audit_id
    return _make_graph(audit=audit, conversation="c1")


def test_saved_reply_carries_audit_id():
    g = _graph("req-42")
    g._save_response(CompletedAcc(text="hi", reasoning=""))
    msg = g.chat.append.call_args.args[1]
    assert msg == {"role": "assistant", "content": "hi", "audit_id": "req-42"}


def test_no_audit_id_without_audit():
    g = _graph("")
    g._save_response(CompletedAcc(text="hi", reasoning=""))
    assert "audit_id" not in g.chat.append.call_args.args[1]


def test_fold_tool_history_drops_ui_keys():
    msgs = [{"role": "user", "content": "q"},
            {"role": "assistant", "content": "a", "audit_id": "r", "feedback": 1}]
    out = fold_tool_history(msgs)
    assert out[1] == {"role": "assistant", "content": "a"}
    assert msgs[1]["audit_id"] == "r"  # input untouched


def test_provider_payload_strips_ui_keys():
    from acai.provider.openai import OpenAIAdapter
    from acai.provider.vllm import VLLMAdapter

    msgs = [{"role": "assistant", "content": "a", "audit_id": "r", "feedback": -1}]
    assert strip_ui_keys(msgs) == [{"role": "assistant", "content": "a"}]
    for cls in (OpenAIAdapter, VLLMAdapter):
        llm = cls.__new__(cls)
        llm.model, llm.temperature, llm.max_tokens = "m", 0.0, 10
        assert llm._payload(msgs)["messages"] == [{"role": "assistant", "content": "a"}]
