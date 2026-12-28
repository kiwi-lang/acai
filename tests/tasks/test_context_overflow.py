"""A turn with hundreds of tool calls must not fold into a prompt larger than
the context (lython ticket 223aecce, 2026-12-28: 9 messages, ~259k tokens)."""

from __future__ import annotations

import json

from acai.orchestrator.agent_store import fold_tool_history
from acai.tasks.graph import _estimate_tokens, enforce_context_limit


def _turn(calls: int, result_chars: int = 1500) -> list[dict]:
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "fix it"}]
    for i in range(calls):
        msgs.append({"role": "tool_call", "name": "shell_bash",
                     "content": json.dumps({"tool": "shell_bash", "args": {"command": f"ls {i}"}})})
        msgs.append({"role": "tool_result", "content": f"out {i} " + "x" * result_chars})
    msgs.append({"role": "assistant", "content": "done"})
    return msgs


def test_folded_block_is_capped_newest_kept():
    out = fold_tool_history(_turn(500), max_block_chars=20000)
    block = out[-1]["content"]
    assert len(block) < 25000
    assert "earlier tool calls of this turn omitted" in block
    assert "'ls 499'" in block and "'ls 0'" not in block
    assert block.endswith("done")


def test_small_turn_is_untouched():
    out = fold_tool_history(_turn(3), max_block_chars=20000)
    assert "omitted" not in out[-1]["content"]


def test_few_huge_messages_are_shrunk_to_fit():
    msgs = [{"role": "system", "content": "sys"},
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "y " * 400_000},
            {"role": "user", "content": "go on"}]
    fitted, cut = enforce_context_limit(msgs, 262144, 8192, keep_recent=12)
    assert cut
    assert _estimate_tokens(fitted) <= int((262144 - 8192) * 0.85)
    assert fitted[-1]["content"] == "go on" and fitted[1]["content"] == "task"
    assert "chars cut to fit the context" in fitted[2]["content"]
