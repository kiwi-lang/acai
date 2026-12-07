"""Helpers for the agent-loop node tests (scripted LLM, user answers, node runner)."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Callable

from acai.tasks.dynamic import DynamicGraph
from acai.tasks.nodes import NodeContext


def tool_call(name: str, args: dict | None = None, call_id: str = "c1") -> dict:
    return {"id": call_id, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args or {})}}


class ScriptedLLM:
    """Replace ``graph.dispatch`` with scripted replies.

    Each reply is ``(text, [tool_call, ...])`` or a callable taking the payload
    and returning one.  The payloads the graph sent are kept in ``payloads``.
    After the script runs out the LLM answers ``"done"``.
    """

    def __init__(self, replies: list, usage_tokens: int = 0):
        self.replies = list(replies)
        self.payloads: list[dict] = []
        self.usage_tokens = usage_tokens

    def install(self, graph) -> "ScriptedLLM":
        async def dispatch(payload, *, stream_mode="token"):
            self.payloads.append(json.loads(json.dumps(payload, default=str)))
            reply = self.replies.pop(0) if self.replies else ("done", [])
            if callable(reply):
                reply = reply(payload)
            text, calls = reply
            if text:
                yield {"event_type": "token", "data": {"token": text}}
            for i, c in enumerate(calls):
                fn = c["function"]
                yield {"event_type": "tool_call_delta", "data": {
                    "index": i, "id": c["id"], "name": fn["name"], "arguments": fn["arguments"]}}
            graph.usage["calls"] += 1
            graph.usage["input_tokens"] += self.usage_tokens
            graph.usage["output_tokens"] += self.usage_tokens

        graph.dispatch = dispatch
        return self


class FakeTools:
    """Replace ``graph.dispatch_tool`` with Python functions keyed by tool name."""

    def __init__(self, funcs: dict[str, Callable[[dict], str]] | None = None):
        self.funcs = funcs or {}
        self.calls: list[tuple[str, dict, dict]] = []

    def install(self, graph) -> "FakeTools":
        async def dispatch_tool(name, args, **kw):
            self.calls.append((name, args, kw))
            fn = self.funcs.get(name)
            return fn(args) if fn else f"result of {name}"

        graph.dispatch_tool = dispatch_tool
        return self


def answer_when_asked(queue, conversation: str, *answers: str) -> asyncio.Task:
    """Submit *answers* one by one each time the graph waits for input."""

    async def _run():
        for answer in answers:
            for _ in range(200):
                await asyncio.sleep(0.01)
                if queue.has_pending(conversation):
                    queue.submit_input(conversation, {"text": answer})
                    break
            else:
                raise AssertionError("the graph never asked")

    return asyncio.create_task(_run())


def make_graph(graph_deps, worker=None, conversation: str = "", **kw) -> DynamicGraph:
    from unittest.mock import MagicMock

    if worker is None:
        worker = MagicMock()
        worker.url = "http://fake:9999"
    return DynamicGraph(worker, conversation=conversation, stream_id=conversation, **kw,
                        **graph_deps)


async def run_node(node, graph, inputs: dict | None = None, data: dict | None = None,
                   work: dict | None = None, node_id: str = "n1") -> dict[str, Any]:
    """Run one node; return ``{"out", "events", "warnings"}``."""
    ctx = NodeContext(graph=graph, node_id=node_id, data=data or {}, inputs=inputs or {},
                      work=work if work is not None else {})
    out: dict = {}
    events: list = []
    warnings: list = []
    async for item in node.execute(ctx):
        if item["type"] == "output":
            out.update(item["data"])
        elif item["type"] == "event":
            events.append(item["data"])
        elif item["type"] == "warning":
            warnings.append(item["data"])
    return {"out": out, "events": events, "warnings": warnings}


async def collect(graph, work: dict) -> list[dict]:
    return [ev async for ev in graph.run(work)]


def types(events: list[dict]) -> list[str]:
    return [e["event_type"] for e in events]
