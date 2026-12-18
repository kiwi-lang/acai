"""Every built-in workflow is a valid graph: it type-checks and runs on the mock worker.

Guards against graphs that go stale when node types or pins change (they
then render wrong in the editor and fail at run time).
"""

from __future__ import annotations

import json
import os

import pytest

from acai.tasks.dynamic import DynamicGraph
from acai.tasks.nodes import migrate_spec
from acai.tasks.typecheck import typecheck

_WF = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "acai", "workflows"))
_IDS = sorted(d for d in os.listdir(_WF) if os.path.isfile(os.path.join(_WF, d, "definition.json")))


def _spec(wf: str) -> dict:
    with open(os.path.join(_WF, wf, "definition.json")) as f:
        return json.load(f)


@pytest.mark.parametrize("wf", _IDS)
def test_builtin_workflow_typechecks(wf, agent_store):
    spec = _spec(wf)
    assert migrate_spec(spec) == [], "built-in graphs must use current node types"
    extra = [os.path.join(_WF, wf, "agents")] if os.path.isdir(os.path.join(_WF, wf, "agents")) else []
    with agent_store.scoped(*extra):
        diags = typecheck(spec, agent_store=agent_store, workflow_dir=os.path.join(_WF, wf))
    errors = [d["message"] for d in diags if d.get("severity") == "error"]
    assert errors == []


#: blueprints that wait on the Approvals page when run with nobody connected
_PARKS_HEADLESS = {"shell-hitl"}


@pytest.mark.asyncio
@pytest.mark.parametrize("wf", [w for w in _IDS if w != "converse-audio"])  # needs a TTS service
async def test_builtin_workflow_runs(wf, load_balancer, chat_store, graph_deps):
    conv = chat_store.create(title=wf)
    chat_store.append(conv.id, {"role": "user", "content": "hello there"})
    work = {"message": "hello there", "conversation": conv.id, "agent": "default",
            "spec_path": chat_store._msg_path(conv.id), "stream_id": conv.id,
            "workflow_spec": _spec(wf), "workflow_dir": os.path.join(_WF, wf)}
    from acai.orchestrator.approvals import RunParked

    events = []
    async with load_balancer.acquire() as worker:
        graph = DynamicGraph.from_work(worker, work, **graph_deps)
        try:
            async for ev in graph.run(work):
                events.append(ev)
        except RunParked:
            # nobody is connected: an Approve node parks the run
            assert wf in _PARKS_HEADLESS
            assert chat_store.load_checkpoint(conv.id)["workflow_resume"]["request_id"]
            return
    assert wf not in _PARKS_HEADLESS
    types = [e["event_type"] for e in events]
    errors = [e["data"] for e in events if e["event_type"] == "error"]
    assert errors == [] and types[-1] == "done"


def test_migrate_spec_renames_old_agent_nodes():
    spec = {"nodes": [{"id": "a", "type": "agent"}, {"id": "b", "type": "agent_loop"}]}
    assert migrate_spec(spec) == ["a: agent → simple_agent"]
    assert [n["type"] for n in spec["nodes"]] == ["simple_agent", "agent_loop"]
    assert migrate_spec(spec) == []


def test_unknown_handle_is_reported():
    spec = {"nodes": [{"id": "s", "type": "start", "data": {}},
                      {"id": "o", "type": "output", "data": {}}],
            "edges": [{"id": "e1", "source": "s", "target": "o", "sourceHandle": "exec_out",
                       "targetHandle": "exec_in", "type": "exec"},
                      {"id": "e2", "source": "s", "target": "o", "sourceHandle": "data_gone",
                       "targetHandle": "data_response", "type": "data"},
                      {"id": "e3", "source": "o", "target": "s", "sourceHandle": "exec_in",
                       "targetHandle": "exec_out", "type": "exec"}]}
    msgs = [d["message"] for d in typecheck(spec) if d["code"] == "unknown_handle"]
    assert any("has no pin 'data_gone'" in m for m in msgs)
    assert any("pin 'exec_in' is an input" in m for m in msgs)
