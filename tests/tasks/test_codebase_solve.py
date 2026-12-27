"""The codebase-solve blueprint (tracker solver): checks loop and Ticket nodes."""

from __future__ import annotations

import json
import os

import pytest

from acai.tasks.dynamic import DynamicGraph

_WF = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "acai", "workflows",
                                    "codebase-solve"))


def _spec() -> dict:
    with open(os.path.join(_WF, "definition.json")) as f:
        return json.load(f)


def test_definition_matches_source():
    from acai.tasks.flow_dsl import compile_code
    with open(os.path.join(_WF, "workflow.py")) as f:
        spec = compile_code(f.read())
    saved = _spec()
    strip = lambda s: sorted((n["id"], n["type"], json.dumps(n.get("data"), sort_keys=True))
                             for n in s["nodes"])
    assert strip(spec) == strip(saved)
    edges = lambda s: sorted((e["source"], e["sourceHandle"], e["target"], e["targetHandle"])
                             for e in s["edges"])
    assert edges(spec) == edges(saved)


async def _run(load_balancer, chat_store, graph_deps, ticket):
    conv = chat_store.create(title="solve")
    chat_store.append(conv.id, {"role": "user", "content": "fix it"})
    work = {"message": "fix it", "conversation": conv.id, "agent": "default",
            "spec_path": chat_store._msg_path(conv.id), "stream_id": conv.id,
            "workflow_spec": _spec(), "workflow_dir": _WF, "ticket": ticket}
    events = []
    async with load_balancer.acquire() as worker:
        graph = DynamicGraph.from_work(worker, work, **graph_deps)
        real = graph.dispatch_tool

        async def dispatch(name, args, **kw):
            # the mock worker answers every tool with a stub: run checks for real
            if name == "shell_run":
                from acai.tools import shell
                return shell.run(**args)
            return await real(name, args, **kw)

        graph.dispatch_tool = dispatch
        async for ev in graph.run(work):
            events.append(ev)
    errors = [e["data"] for e in events if e["event_type"] == "error"]
    assert errors == []
    shells = [e for e in events if e["event_type"] == "tool_start"
              and (e.get("data") or {}).get("tool_name") == "shell_run"]
    return work, shells


@pytest.mark.asyncio
async def test_checks_pass_once(load_balancer, chat_store, graph_deps, tmp_path):
    work, shells = await _run(load_balancer, chat_store, graph_deps,
                              {"checks": "true", "worktree": str(tmp_path)})
    assert len(shells) == 1
    assert "ticket_result" not in work


@pytest.mark.asyncio
async def test_checks_fail_every_round(load_balancer, chat_store, graph_deps, tmp_path):
    work, shells = await _run(load_balancer, chat_store, graph_deps,
                              {"checks": "echo broken >&2; exit 3", "worktree": str(tmp_path)})
    assert len(shells) == 4
    result = work["ticket_result"]
    assert result["state"] == "error"
    assert "exit code 3" in result["note"] and "broken" in result["note"]


@pytest.mark.asyncio
async def test_no_checks_no_shell(load_balancer, chat_store, graph_deps):
    work, shells = await _run(load_balancer, chat_store, graph_deps, {})
    assert shells == [] and "ticket_result" not in work
