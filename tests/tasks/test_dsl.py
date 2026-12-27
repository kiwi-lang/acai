"""The workflow DSL: builder, graph → code, code → graph (safe and exec)."""

from __future__ import annotations

import glob
import json
import os

import pytest

from acai.tasks.dsl import (DSLError, Workflow, exec_python, normalize_spec, parse_python,
                            to_python)
from acai.tasks.typecheck import typecheck

BUILTINS = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "..", "..", "acai",
                                         "workflows", "*", "definition.json")))


@pytest.mark.parametrize("path", BUILTINS, ids=lambda p: os.path.basename(os.path.dirname(p)))
def test_builtin_round_trip(path):
    with open(path) as f:
        spec = json.load(f)
    code = to_python(spec)
    assert normalize_spec(parse_python(code)) == normalize_spec(spec)
    assert normalize_spec(exec_python(code)) == normalize_spec(spec)
    # and code → graph → code is stable
    assert to_python(parse_python(code)) == code


def test_builtins_found():
    assert len(BUILTINS) >= 10


def _small() -> Workflow:
    wf = Workflow("small", name="Small")
    start = wf.start("start")
    ctx = wf.append("ctx", a=start.history, b=start.message)
    agent = wf.simple_agent("agent", agent="default", context=ctx.result,
                            prompt_template="Do: {{context}}", on_error="branch", retries=1)
    oops = wf.notify("oops", message="it failed")
    end = wf.output("end")
    start >> ctx >> agent >> end
    agent.exec_error >> oops >> end
    return wf


def test_builder_spec_is_valid():
    spec = _small().to_spec()
    assert [n["id"] for n in spec["nodes"]] == ["start", "ctx", "agent", "oops", "end"]
    assert all(n["position"] for n in spec["nodes"])  # auto layout
    assert ("agent", "exec_error", "oops") in {(e["source"], e["sourceHandle"], e["target"])
                                               for e in spec["edges"]}
    agent = next(n for n in spec["nodes"] if n["id"] == "agent")
    assert agent["data"] == {"agent": "default", "prompt_template": "Do: {{context}}",
                             "on_error": "branch", "retries": 1}
    errors = [d for d in typecheck(spec) if d.get("severity") == "error"]
    assert not errors, errors
    # graph → code → graph
    assert normalize_spec(parse_python(to_python(spec))) == normalize_spec(spec)


def test_builder_errors():
    wf = Workflow("x")
    start = wf.start("s")
    with pytest.raises(DSLError, match="unknown node type"):
        wf.node("no_such_type")
    with pytest.raises(AttributeError, match="no node type"):
        wf.no_such_type  # noqa: B018
    with pytest.raises(AttributeError, match="has no output 'nope'"):
        start.nope  # noqa: B018
    with pytest.raises(DSLError, match="has no input 'zzz'"):
        wf.append("a", zzz=start.history)
    with pytest.raises(DSLError, match="data output"):
        start.history >> wf.output("o")
    with pytest.raises(DSLError, match="duplicate node id"):
        wf.start("s")
    with pytest.raises(DSLError, match="give an output pin"):
        wf.append("b", a=start)
    with pytest.raises(DSLError, match="JSON values"):
        wf.notify("n", message=object())


def test_parallel_and_for_each_pins():
    wf = Workflow("par")
    start = wf.start("s")
    par = wf.parallel("p", branches=3)
    a, b, c = (wf.notify(i, message=i) for i in "abc")
    fe = wf.parallel_for_each("fe", array=[1, 2], concurrency=2)
    body = wf.append("body", a=fe.item)
    fe.wire(result=body.result)
    start >> par
    par.exec_branch_0 >> a
    par.exec_branch_1 >> b
    par.exec_branch_2 >> c
    par.exec_then >> fe
    fe.exec_body >> body
    spec = wf.to_spec()
    assert len([e for e in spec["edges"] if e["sourceHandle"].startswith("exec_branch_")]) == 3


def test_safe_parser_rejects_code():
    head = "from acai.tasks.dsl import Workflow\nwf = Workflow('x')\n"
    for bad, msg in [
        ("import os", "may be imported"),
        ("__import__('os')", "unknown name"),
        ("open('/etc/passwd')", "unknown name"),
        ("for i in range(3): pass", "not part of the workflow DSL"),
        ("wf._edge('a','b','c','d','e')", "private attribute"),
        ("s = wf.start('s')\ns.node_type.upper()", "attributes only"),
        ("x = (lambda: 1)()", "expected a literal"),
        ("wf.to_spec.__globals__", "private attribute"),
    ]:
        with pytest.raises(DSLError, match=msg):
            parse_python(head + bad)
    with pytest.raises(DSLError, match="syntax error"):
        parse_python("wf = (")
    with pytest.raises(DSLError, match="no workflow"):
        parse_python("x = 1")


def test_safe_parser_reports_line():
    src = "from acai.tasks.dsl import Workflow\nwf = Workflow('x')\ns = wf.start('s')\ns.nope\n"
    with pytest.raises(DSLError) as info:
        parse_python(src)
    assert info.value.lineno == 4


def test_exec_mode_allows_python():
    src = """
from acai.tasks.dsl import Workflow

def workflow():
    wf = Workflow("loop")
    prev = wf.start("s")
    for i in range(3):
        n = wf.notify(f"n{i}", message=f"step {i}")
        prev >> n
        prev = n
    return wf
"""
    spec = exec_python(src)
    assert [n["id"] for n in spec["nodes"]] == ["s", "n0", "n1", "n2"]
    # what exec mode built converts to plain DSL the safe parser reads
    assert normalize_spec(parse_python(to_python(spec))) == normalize_spec(spec)


def test_odd_ids_and_keys():
    spec = {"id": "odd", "name": "Odd", "description": "", "nodes": [
        {"id": "start", "type": "start", "position": {"x": 0, "y": 0}, "data": {}},
        {"id": "2-notify", "type": "notify", "position": {"x": 1.5, "y": 2},
         "data": {"message": "multi\nline\ntext that is long enough to be split up nicely ok",
                  "weird-key": 1, "class": True}},
        {"id": "wf", "type": "notify", "position": {"x": 3, "y": 4}, "data": {}}],
        "edges": [{"id": "e", "source": "start", "target": "2-notify", "sourceHandle": "exec_out",
                   "targetHandle": "exec_in", "type": "exec"},
                  {"id": "e2", "source": "2-notify", "target": "wf", "sourceHandle": "exec_out",
                   "targetHandle": "exec_in", "type": "exec"}]}
    code = to_python(spec)  # code form: readable names, the ids kept in IDS
    assert "notify_1 = notify(" in code and '"notify_1": "2-notify"' in code
    assert normalize_spec(parse_python(code)) == normalize_spec(spec)
    builder = to_python(spec, style="builder")
    assert 'notify_1 = wf.notify(\n    "2-notify"' in builder and "wf_ = wf.notify" in builder
    assert normalize_spec(parse_python(builder)) == normalize_spec(spec)


def test_subscripts_of_literals():
    src = ("from acai.tasks.dsl import Workflow\nwf = Workflow('x')\nP = {'a': 'hi'}\n"
           "n = wf.notify('n', message=P['a'])\n")
    assert parse_python(src)["nodes"][0]["data"] == {"message": "hi"}
    with pytest.raises(DSLError, match="only literal values"):
        parse_python(src + "n2 = wf.notify('m', message=n['x'])\n")


@pytest.mark.parametrize("wf_id", ["goal-loop", "parallel-review"])
def test_builtin_python_sources_match_json(wf_id):
    root = os.path.join(os.path.dirname(__file__), "..", "..", "acai", "workflows", wf_id)
    with open(os.path.join(root, "workflow.py")) as f:
        from_code = parse_python(f.read())
    with open(os.path.join(root, "definition.json")) as f:
        assert normalize_spec(from_code) == normalize_spec(json.load(f))
