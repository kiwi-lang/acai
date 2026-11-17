"""Tests for agent_store.fold_tool_history."""

import json

from acai.orchestrator.agent_store import fold_tool_history


def _call(tool, **args):
    return {"role": "tool_call", "name": tool,
            "content": json.dumps({"tool": tool, "args": args})}


def _result(tool, text):
    return {"role": "tool_result", "name": tool, "content": text}


def test_no_tools_is_identity():
    msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]
    assert fold_tool_history(msgs) == msgs


def test_tools_folded_into_following_assistant():
    msgs = [
        {"role": "user", "content": "read it"},
        _call("filesystem_read_file", path="a.py"),
        _result("filesystem_read_file", "print('x')"),
        {"role": "assistant", "content": "It prints x."},
    ]
    out = fold_tool_history(msgs)
    assert [m["role"] for m in out] == ["user", "assistant"]
    body = out[1]["content"]
    assert "<tool_history>" in body
    assert "filesystem_read_file(path='a.py')" in body
    assert "print('x')" in body
    assert body.endswith("It prints x.")


def test_no_tool_roles_remain_and_alternation_kept():
    msgs = [
        {"role": "user", "content": "q1"},
        _call("t"), _result("t", "r1"),
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "q2"},
        _call("t"), _result("t", "r2"),
        {"role": "assistant", "content": "a2"},
    ]
    out = fold_tool_history(msgs)
    assert all(m["role"] in ("user", "assistant") for m in out)
    assert [m["role"] for m in out] == ["user", "assistant", "user", "assistant"]


def test_old_turns_keep_only_signatures():
    msgs = []
    for i in range(4):
        msgs += [
            {"role": "user", "content": f"q{i}"},
            _call("t", n=i), _result("t", f"RESULT{i}"),
            {"role": "assistant", "content": f"a{i}"},
        ]
    out = fold_tool_history(msgs, full_turns=2)
    text = "\n".join(m["content"] for m in out)
    assert "RESULT0" not in text and "RESULT1" not in text
    assert "RESULT2" in text and "RESULT3" in text
    assert "t(n=0)" in text  # signature still present


def test_results_truncated():
    msgs = [
        {"role": "user", "content": "q"},
        _call("t"), _result("t", "x" * 5000),
        {"role": "assistant", "content": "a"},
    ]
    out = fold_tool_history(msgs, max_result_chars=100)
    assert "truncated 4900 chars" in out[1]["content"]
    assert len(out[1]["content"]) < 400


def test_interrupted_turn_synthesises_assistant():
    msgs = [
        {"role": "user", "content": "q"},
        _call("t"), _result("t", "r"),
        {"role": "user", "content": "q2"},
    ]
    out = fold_tool_history(msgs)
    assert [m["role"] for m in out] == ["user", "assistant", "user"]
    assert "<tool_history>" in out[1]["content"]
