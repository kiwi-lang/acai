"""Context-engineering nodes and the editable transcript (Freehand) nodes."""

from __future__ import annotations

import json
import os
import time

import pytest

from acai.tasks.nodes_context import (
    CountTokensNode,
    FilterMessagesNode,
    FoldToolHistoryNode,
    InsertSystemNode,
    LoadTranscriptNode,
    SaveTranscriptNode,
    StatusFooterNode,
    SyncTranscriptNode,
    TrimContextNode,
    default_transcript_path,
    format_footer,
    trim_messages,
    unwrap_items,
    validate_transcript,
)

from .loop_helpers import make_graph, run_node, tool_call

SYS = {"role": "system", "content": "sys"}


def _conv(n):
    return [SYS] + [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"}
                    for i in range(n)]


class TestTrimMessages:
    def test_keep_last(self):
        out, dropped = trim_messages(_conv(6), keep_last=2)
        assert out == [SYS, {"role": "user", "content": "m4"}, {"role": "assistant", "content": "m5"}]
        assert dropped == 4

    def test_token_budget_and_marker(self):
        msgs = [SYS] + [{"role": "user", "content": "x" * 400} for _ in range(10)]
        out, dropped = trim_messages(msgs, max_tokens=300, marker="[trimmed]")
        assert dropped > 0 and out[1] == {"role": "system", "content": "[trimmed]"}

    def test_never_starts_with_tool(self):
        msgs = [SYS, {"role": "user", "content": "u"},
                {"role": "assistant", "content": None, "tool_calls": [tool_call("t")]},
                {"role": "tool", "tool_call_id": "c1", "content": "r"},
                {"role": "assistant", "content": "a"}]
        out, _ = trim_messages(msgs, keep_last=2)
        assert [m["role"] for m in out] == ["system", "user", "assistant"]

    def test_keeps_the_request_in_a_long_tool_loop(self):
        request = {"role": "user", "content": "do the task"}
        loop = []
        for i in range(10):
            loop += [{"role": "assistant", "content": None, "tool_calls": [tool_call("t")]},
                     {"role": "tool", "tool_call_id": "c1", "content": f"r{i}"}]
        out, dropped = trim_messages([SYS, {"role": "user", "content": "old"},
                                      {"role": "assistant", "content": "a"}, request] + loop,
                                     keep_last=3)
        assert out[1] is request
        assert [m["role"] for m in out] == ["system", "user", "assistant", "tool"]
        assert dropped == 23 - 3

    def test_token_budget_keeps_the_request(self):
        request = {"role": "user", "content": "task " * 50}
        msgs = [SYS, request] + [{"role": "assistant", "content": "x" * 400} for _ in range(10)]
        out, dropped = trim_messages(msgs, max_tokens=150)
        assert out[1] is request and dropped >= 9

    def test_noop(self):
        out, dropped = trim_messages(_conv(2))
        assert dropped == 0 and out == _conv(2)


class TestValidate:
    def test_valid(self):
        msgs = [{"role": "user", "content": [{"type": "text", "text": "hi"},
                                             {"type": "image_url", "image_url": {"url": "data:x"}}]},
                {"role": "assistant", "content": None, "tool_calls": [tool_call("t")]},
                {"role": "tool", "tool_call_id": "c1", "content": "r"}]
        assert validate_transcript(msgs) == ""

    @pytest.mark.parametrize("msgs,needle", [
        ({}, "JSON array"),
        (["x"], "not an object"),
        ([{"role": "robot"}], "unknown role"),
        ([{"role": "user", "content": 3}], "content"),
        ([{"role": "user", "content": ["x"]}], "type"),
        ([{"role": "user", "content": [{"type": "text", "text": 1}]}], "text"),
        ([{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}], "url"),
        ([{"role": "assistant", "tool_calls": [{"function": {}}]}], "without an id"),
        ([{"role": "tool", "tool_call_id": "zz", "content": "r"}], "unknown tool call"),
    ])
    def test_invalid(self, msgs, needle):
        assert needle in validate_transcript(msgs)

    def test_unwrap_items(self):
        assert unwrap_items({"items": [1]}) == [1]
        assert unwrap_items([2]) == [2] and unwrap_items({"x": 1}) == {"x": 1}


def test_format_footer():
    line = format_footer(3, 1234, {"input_tokens": 1000, "output_tokens": 50, "cost_usd": 0.5}, 90)
    assert line == ("[harness] turn 3 | context 1,234 tokens | total in 1,000 out 50 | $0.50 | "
                    "1.5 min elapsed")


@pytest.mark.asyncio
class TestTransforms:
    async def test_trim_node(self, graph_deps):
        r = await run_node(TrimContextNode(), make_graph(graph_deps),
                           inputs={"messages": _conv(5)}, data={"keep_last": "1", "marker": "cut"})
        assert r["out"]["dropped"] == 4 and r["out"]["messages_out"][-1]["content"] == "m4"

    async def test_fold_node(self, graph_deps):
        msgs = [{"role": "user", "content": "q"},
                {"role": "tool_call", "content": json.dumps({"tool": "t", "args": {}}), "name": "t"},
                {"role": "tool_result", "content": "r" * 50, "name": "t"},
                {"role": "assistant", "content": "a"}]
        r = await run_node(FoldToolHistoryNode(), make_graph(graph_deps), inputs={"messages": msgs},
                           data={"full_turns": 1, "max_result_chars": 10})
        out = r["out"]["messages_out"]
        assert [m["role"] for m in out] == ["user", "assistant"]
        assert "<tool_history>" in out[1]["content"]
        r = await run_node(FoldToolHistoryNode(), make_graph(graph_deps), inputs={"messages": msgs})
        assert len(r["out"]["messages_out"]) == 2

    async def test_filter_roles_and_expression(self, graph_deps):
        g = make_graph(graph_deps)
        r = await run_node(FilterMessagesNode(), g, inputs={"messages": _conv(4)},
                           data={"keep_roles": "user,system"})
        assert {m["role"] for m in r["out"]["messages_out"]} == {"user", "system"}
        r = await run_node(FilterMessagesNode(), g, inputs={"messages": _conv(4)},
                           data={"drop_roles": ["system"], "expression": "content != 'm1'"})
        assert [m["content"] for m in r["out"]["messages_out"]] == ["m0", "m2", "m3"]
        r = await run_node(FilterMessagesNode(), g, inputs={"messages": [
            {"role": "user", "content": [{"type": "text", "text": "keep"}]}, {"role": "user"}]},
            data={"expression": "len(content) > 2"})
        assert len(r["out"]["messages_out"]) == 1
        r = await run_node(FilterMessagesNode(), g, inputs={"messages": _conv(2)},
                           data={"expression": "undefined_name"})
        assert r["out"]["dropped"] == 0  # a broken expression keeps everything

    async def test_insert_positions(self, graph_deps):
        g = make_graph(graph_deps)
        base = _conv(2)
        r = await run_node(InsertSystemNode(), g, inputs={"messages": base}, data={"text": "note"})
        assert r["out"]["messages_out"][1] == {"role": "system", "content": "note"}
        r = await run_node(InsertSystemNode(), g, inputs={"messages": base},
                           data={"text": "u", "role": "user", "position": "end"})
        assert r["out"]["messages_out"][-1] == {"role": "user", "content": "u"}
        r = await run_node(InsertSystemNode(), g, inputs={"messages": base,
                                                          "message": {"role": "user", "content": "m"}},
                           data={"position": "start"})
        assert r["out"]["messages_out"][0]["content"] == "m"
        r = await run_node(InsertSystemNode(), g, inputs={"messages": base})
        assert r["out"]["messages_out"] == base

    async def test_count_tokens(self, graph_deps):
        r = await run_node(CountTokensNode(), make_graph(graph_deps),
                           inputs={"messages": {"role": "user", "content": "hello world"}})
        assert r["out"]["count"] == 1 and r["out"]["tokens"] > 0


@pytest.mark.asyncio
class TestTranscript:
    def _graph(self, graph_deps, conv="conv-x"):
        return make_graph(graph_deps, conversation=conv)

    async def test_default_path_uses_workspace(self, graph_deps, acai_config):
        from acai.tasks.nodes import NodeContext

        g = self._graph(graph_deps)
        ctx = NodeContext(graph=g, node_id="n", data={}, inputs={}, work={})
        assert default_transcript_path(ctx) == os.path.join(
            acai_config.workspace, ".freehand", "conv-x", "transcript.json")

    async def test_default_path_uses_project(self, graph_deps, tmp_path):
        from types import SimpleNamespace

        from acai.tasks.nodes import NodeContext

        g = self._graph(graph_deps)
        g.projects = SimpleNamespace(get=lambda name: SimpleNamespace(path=str(tmp_path / name)))
        ctx = NodeContext(graph=g, node_id="n", data={}, inputs={}, work={"project": "p1"})
        assert default_transcript_path(ctx).startswith(str(tmp_path / "p1"))
        g._last_work = {"worktree": str(tmp_path / "wt")}
        assert default_transcript_path(ctx).startswith(str(tmp_path / "wt"))

    async def test_load_seeds_then_reuses(self, graph_deps):
        g = self._graph(graph_deps)
        work: dict = {}
        history = [{"role": "user", "content": "old"}, {"role": "assistant", "content": "ans"},
                   {"role": "tool_call", "content": "x"}, {"role": "assistant", "content": ""}]
        r = await run_node(LoadTranscriptNode(), g, work=work, inputs={
            "history": history, "message": {"role": "user", "content": "new"}})
        path = r["out"]["path_out"]
        assert r["out"]["existed"] is False
        assert [m["content"] for m in r["out"]["messages_out"]] == ["old", "ans", "new"]
        assert work["extra_context"]["transcript_path"] == path
        assert json.load(open(path)) == r["out"]["messages_out"]
        # next turn: the file wins over the history, the new message is appended once
        r = await run_node(LoadTranscriptNode(), g, work={}, inputs={
            "history": [], "message": {"role": "user", "content": "again"}})
        assert r["out"]["existed"] is True
        assert [m["content"] for m in r["out"]["messages_out"]] == ["old", "ans", "new", "again"]
        r = await run_node(LoadTranscriptNode(), g, work={}, inputs={
            "message": {"role": "user", "content": "again"}})
        assert [m["content"] for m in r["out"]["messages_out"]][-1] == "again"
        assert len(r["out"]["messages_out"]) == 4

    async def test_load_broken_file_starts_over(self, graph_deps, tmp_path):
        g = self._graph(graph_deps)
        path = tmp_path / "t.json"
        path.write_text("{oops")
        r = await run_node(LoadTranscriptNode(), g, data={"path": str(path)},
                           inputs={"history": [{"role": "user", "content": "h"}]})
        assert r["warnings"] and r["out"]["messages_out"] == [{"role": "user", "content": "h"}]
        path.write_text(json.dumps({"items": [{"role": "robot"}]}))
        r = await run_node(LoadTranscriptNode(), g, data={"path": str(path)})
        assert r["warnings"] and "unknown role" in r["warnings"][0]["message"]

    async def test_relative_path_and_save_strips_system(self, graph_deps):
        g = self._graph(graph_deps)
        work: dict = {}
        r = await run_node(SaveTranscriptNode(), g, work=work, data={"path": "other.json"},
                           inputs={"messages": [SYS, {"role": "user", "content": "u"}]})
        assert r["out"]["path_out"].endswith(os.path.join("conv-x", "other.json"))
        assert json.load(open(r["out"]["path_out"])) == [{"role": "user", "content": "u"}]

    async def _setup_round(self, graph_deps):
        g = self._graph(graph_deps)
        work: dict = {}
        call_msg = {"role": "assistant", "content": None, "tool_calls": [tool_call("shell_bash")]}
        before = [{"role": "user", "content": "task"}, {"role": "assistant", "content": "noise"},
                  call_msg]
        r = await run_node(SaveTranscriptNode(), g, work=work, inputs={"messages": before})
        path = r["out"]["path_out"]
        tool_msg = {"role": "tool", "tool_call_id": "c1", "content": "out"}
        return g, work, path, before, tool_msg

    async def test_sync_unchanged(self, graph_deps):
        g, work, path, before, tool_msg = await self._setup_round(graph_deps)
        r = await run_node(SyncTranscriptNode(), g, work=work,
                           inputs={"messages": before + [tool_msg], "added": [tool_msg]})
        assert r["out"]["edited"] is False and r["out"]["messages_out"] == before + [tool_msg]

    async def test_sync_adopts_edit_and_keeps_current_call(self, graph_deps):
        g, work, path, before, tool_msg = await self._setup_round(graph_deps)
        # the agent drops the noise and forgets the current call
        with open(path, "w") as f:
            json.dump({"items": [{"role": "user", "content": "task (short)"}]}, f)
        r = await run_node(SyncTranscriptNode(), g, work=work,
                           inputs={"messages": before + [tool_msg], "added": [tool_msg]})
        assert r["out"]["edited"] is True
        assert r["out"]["messages_out"] == [{"role": "user", "content": "task (short)"}, before[-1],
                                            tool_msg]
        assert r["events"][0]["event_type"] == "transcript_edited"
        # a second sync with no new edit changes nothing
        r2 = await run_node(SyncTranscriptNode(), g, work=work,
                            inputs={"messages": r["out"]["messages_out"], "added": []})
        assert r2["out"]["edited"] is False

    async def test_sync_moves_current_call_to_end(self, graph_deps):
        g, work, path, before, tool_msg = await self._setup_round(graph_deps)
        with open(path, "w") as f:
            json.dump([before[2], {"role": "user", "content": "task"}], f)
        r = await run_node(SyncTranscriptNode(), g, work=work,
                           inputs={"messages": before + [tool_msg], "added": [tool_msg]})
        assert r["out"]["messages_out"] == [{"role": "user", "content": "task"}, before[2], tool_msg]

    async def test_sync_rejects_malformed_and_reverts(self, graph_deps):
        g, work, path, before, tool_msg = await self._setup_round(graph_deps)
        with open(path, "w") as f:
            f.write("[{broken")
        r = await run_node(SyncTranscriptNode(), g, work=work,
                           inputs={"messages": before + [tool_msg], "added": [tool_msg]})
        assert r["out"]["edited"] is False and "invalid JSON" in r["out"]["error"]
        assert "edit rejected and reverted" in r["out"]["messages_out"][-1]["content"]
        assert json.load(open(path)) == before  # restored
        assert r["events"][0]["event_type"] == "transcript_rejected"

    async def test_sync_rejects_bad_roles_without_tool_message(self, graph_deps):
        g, work, path, before, _ = await self._setup_round(graph_deps)
        with open(path, "w") as f:
            json.dump([{"role": "robot", "content": "x"}], f)
        r = await run_node(SyncTranscriptNode(), g, work=work, inputs={"messages": before})
        assert r["out"]["messages_out"][-1]["role"] == "user"
        assert "unknown role" in r["out"]["error"]

    async def test_sync_restores_deleted_file(self, graph_deps):
        g, work, path, before, tool_msg = await self._setup_round(graph_deps)
        os.remove(path)
        r = await run_node(SyncTranscriptNode(), g, work=work,
                           inputs={"messages": before + [tool_msg], "added": [tool_msg]})
        assert r["out"]["edited"] is False and json.load(open(path)) == before

    async def test_footer(self, graph_deps):
        g = self._graph(graph_deps)
        g.usage.update(input_tokens=10, output_tokens=5, cost_usd=0.0)
        work = {"_started_at": time.monotonic() - 120}
        msgs = [{"role": "user", "content": "q"},
                {"role": "tool", "tool_call_id": "c1", "content": "out"}]
        r = await run_node(StatusFooterNode(), g, work=work, inputs={"messages": msgs})
        assert r["out"]["messages_out"][-1]["content"].startswith("out\n[harness] turn 1 |")
        assert "2.0 min elapsed" in r["out"]["footer"] and msgs[-1]["content"] == "out"
        r = await run_node(StatusFooterNode(), g, work=work, inputs={"messages": [
            {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "x"}]}]})
        assert r["out"]["turn"] == 2 and r["out"]["messages_out"][0]["content"][-1]["type"] == "text"
        r = await run_node(StatusFooterNode(), g, work={}, inputs={"messages": [
            {"role": "user", "content": "no tools"}]})
        assert r["out"]["messages_out"][-1]["role"] == "user"
        assert "0.0 min" in r["out"]["footer"]
