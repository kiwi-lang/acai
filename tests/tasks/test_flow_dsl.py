"""The code form of workflows: Python control flow ↔ node graph."""

from __future__ import annotations

import json
import os
import textwrap

import pytest

from acai.tasks.dsl import DSLError, normalize_spec, parse_python, to_python
from acai.tasks.flow_dsl import CodeError, compile_code, decompile, is_code_form
from acai.tasks.typecheck import typecheck

from .loop_helpers import collect, make_graph, types

HERE = os.path.dirname(__file__)


def _code(body: str, head: str = "") -> str:
    return (f"from acai.tasks.flow import *\n{textwrap.dedent(head)}\n"
            f"@workflow(\"t\")\ndef t(start):\n{textwrap.indent(textwrap.dedent(body), '    ')}")


def _edges(spec):
    return {(e["source"], e["sourceHandle"], e["target"], e["targetHandle"]) for e in spec["edges"]}


def _errors(spec):
    return [d for d in typecheck(spec) if d.get("severity") == "error" or d.get("level") == "error"]


def _round_trip(spec):
    code = decompile(spec)
    assert code is not None, "expected a code form"
    assert normalize_spec(compile_code(code)) == normalize_spec(spec)
    assert decompile(compile_code(code)) == code
    return code


def test_sequence_and_data():
    spec = compile_code(_code("""
        ctx = append(a=start.history, b=start.message)
        reply = simple_agent(context=ctx.result, agent="default", label="Reply")
        end = output()
    """))
    assert [n["id"] for n in spec["nodes"]] == ["start", "ctx", "reply", "end"]
    e = _edges(spec)
    assert ("start", "exec_out", "ctx", "exec_in") in e
    assert ("ctx", "exec_out", "reply", "exec_in") in e and ("reply", "exec_out", "end", "exec_in") in e
    assert ("ctx", "data_result", "reply", "data_context") in e
    assert next(n for n in spec["nodes"] if n["id"] == "reply")["data"] == {"agent": "default",
                                                                           "label": "Reply"}
    assert not _errors(spec)
    _round_trip(spec)


def test_if_else_join_and_merged_variable():
    spec = compile_code(_code("""
        if len(start.message) > 100:
            a = simple_agent(context=start.history, agent="big")
            text = a.text
        else:
            b = simple_agent(context=start.history, agent="small")
            text = b.text
        say = notify(message=text)
    """))
    e = _edges(spec)
    assert ("if_1", "exec_true", "a", "exec_in") in e and ("if_1", "exec_false", "b", "exec_in") in e
    assert ("a", "exec_out", "say", "exec_in") in e and ("b", "exec_out", "say", "exec_in") in e
    # the variable set on both branches: both wired, the newest wins at run time
    assert ("a", "data_text", "say", "data_message") in e and ("b", "data_text", "say", "data_message") in e
    expr = next(n for n in spec["nodes"] if n["type"] == "expression")
    assert expr["data"]["expression"] == "len(start_message) > 100"
    code = decompile(spec)
    assert code is None or "if len(start.message) > 100:" in code


def test_if_break_and_loop_variables():
    src = _code("""
        n = 0
        trail = ""
        for rounds in loop(n, trail, max_iterations=10):
            trail = trail + str(n)
            n = n + 1
            if n >= 4:
                break
        w = notify(message=trail)
    """)
    spec = compile_code(src)
    start = next(n for n in spec["nodes"] if n["type"] == "loop_start")
    assert start["data"]["vars"] == ["n", "trail"] and start["data"]["init_n"] == 0
    assert not _errors(spec)
    code = _round_trip(spec)
    assert "for rounds in loop(n, trail, max_iterations=10):" in code


@pytest.mark.asyncio
async def test_compiled_loop_runs(graph_deps):
    spec = compile_code(_code("""
        n = 0
        trail = ""
        for rounds in loop(n, trail, max_iterations=10):
            trail = trail + str(n)
            n = n + 1
            if n >= 4:
                break
        say = notify(message=trail)
    """))
    events = await collect(make_graph(graph_deps), {"workflow_spec": spec, "message": "x"})
    assert "error" not in types(events)
    say = [e for e in events if e["event_type"] == "node_end" and e["data"]["node_id"] == "say"]
    assert say, types(events)
    assert any("0123" in json.dumps(e) for e in events if e["event_type"] == "interaction")


def test_each_and_collect():
    spec = compile_code(_code("""
        for item in each(start.history):
            r = simple_agent(context=item, agent="default")
            collect(r.text)
        say = notify(message=item.results)
    """))
    e = _edges(spec)
    assert ("item", "exec_body", "r", "exec_in") in e and ("item", "exec_then", "say", "exec_in") in e
    assert ("item", "data_item", "r", "data_context") in e
    assert ("r", "data_text", "item", "data_result") in e
    assert ("item", "data_results", "say", "data_message") in e
    _round_trip(spec)


def test_two_way_node_with_walrus():
    spec = compile_code(_code("""
        history = start.history
        for rounds in loop(history, max_iterations=5):
            work = agent_loop(history=history, agent="default")
            if not (guard := loop_guard(max=3)):
                break
            history = work.messages
        end = output()
    """))
    e = _edges(spec)
    assert ("guard", "exec_exhausted", "rounds_end", "exec_break") in e
    assert ("guard", "exec_continue", "rounds_end", "exec_in") in e
    assert ("work", "data_messages", "rounds_end", "data_next_history") in e
    _round_trip(spec)


def test_constants_and_multiline_prompt():
    spec = compile_code(_code("""
        r = simple_agent(context=start.history, prompt_template=PROMPT)
    """, head='PROMPT = """Line one\n{{context}}\nline three\nline four"""\n'))
    r = next(n for n in spec["nodes"] if n["id"] == "r")
    assert r["data"]["prompt_template"] == "Line one\n{{context}}\nline three\nline four"
    code = _round_trip(spec)
    assert 'PROMPT = """Line one' in code  # the written constant name is kept


@pytest.mark.parametrize("body,msg", [
    ("import os\n", "imported"),
    ("x = os.system('ls')\n", "unknown name"),
    ("x = start.message.__class__\n", "private"),
    ("while True:\n    pass\n", "not part of the workflow language"),
    ("end = output()\nx = notify(message='late')\n", "unreachable"),
    ("break\n", "outside a loop"),
    ("x = nosuchnode()\n", "unknown name"),
    ("g = loop_guard(max=3)\n", "branches"),
    ("for i in range(3):\n    pass\n", "loop("),
    ("r = simple_agent(nope=start.message)\n", "no input 'nope'"),
])
def test_compile_errors(body, msg):
    code = _code(body) if not body.startswith("import") else "import os\n" + _code("pass\n")
    with pytest.raises(CodeError) as exc:
        compile_code(code)
    assert msg in str(exc.value)
    assert exc.value.lineno


def test_code_error_is_a_dsl_error_and_never_runs(tmp_path):
    marker = tmp_path / "ran"
    src = _code(f"x = notify(message=open({str(marker)!r}, 'w'))\n")
    with pytest.raises(DSLError):
        parse_python(src)
    assert not marker.exists()


def test_detection_and_entry_points():
    src = _code("end = output()\n")
    assert is_code_form(src) and not is_code_form("wf = Workflow('x')\n")
    spec = parse_python(src)
    assert to_python(spec) == src  # the stored source, as written
    spec.pop("source")
    assert to_python(spec).startswith("from acai.tasks.flow import output, workflow\n")


def test_parallel_falls_back_to_builder():
    path = os.path.join(HERE, "..", "..", "acai", "workflows", "parallel-review", "definition.json")
    with open(path) as f:
        spec = json.load(f)
    assert decompile(spec) is None
    code = to_python(spec)
    assert "Workflow(" in code
    with pytest.raises(DSLError):
        to_python(spec, style="code")


def test_goal_loop_source_matches_definition():
    base = os.path.join(HERE, "..", "..", "acai", "workflows", "goal-loop")
    with open(os.path.join(base, "workflow.py")) as f:
        spec = compile_code(f.read())
    with open(os.path.join(base, "definition.json")) as f:
        saved = json.load(f)
    assert normalize_spec(spec) == normalize_spec(saved)
    assert not _errors(spec)
    code = decompile(saved)
    assert code is not None and "for rounds in loop(history" in code
    assert "if \"DONE\" in judge.text[:40]:\n            break" in code


# ---------------------------------------------------------------------------
# Lossless both ways: the stored source, comments, constants, ids
# ---------------------------------------------------------------------------

_COMMENTED = '''"""My workflow.

Two paragraphs of notes.
"""
from acai.tasks.flow import *

# the prompt
PROMPT = """Answer briefly.

{{context}}

Then stop, and do not add anything the user did not ask for. Keep it to one line please."""


@workflow("commented", name="Commented")
def commented(start):
    """Does one thing."""
    # build the context
    ctx = append(a=start.history, b=start.message, label="Context")
    history = ctx.result
    for rounds in loop(history, max_iterations=2):
        reply = simple_agent(context=history, agent="default", prompt_template=PROMPT)  # the model
        if "DONE" in reply.text:
            break  # finished
        more = append(a=history, b=reply.text)
        history = more.result
    end = output()
'''


def test_unchanged_graph_exports_the_written_code():
    spec = parse_python(_COMMENTED)
    assert spec["source"] == _COMMENTED
    assert to_python(spec) == _COMMENTED


def test_moved_nodes_only_rewrite_layout():
    import copy
    spec = parse_python(_COMMENTED)
    moved = copy.deepcopy(spec)
    moved["nodes"][2]["position"] = {"x": 1234, "y": 56}
    code = to_python(moved)
    assert code.split("\n\n\nLAYOUT")[0] == _COMMENTED.rstrip()
    assert '(1234, 56)' in code
    assert normalize_spec(parse_python(code)) == normalize_spec(moved)


def test_edited_graph_keeps_docstring_constants_and_comments():
    import copy
    spec = parse_python(_COMMENTED)
    edited = copy.deepcopy(spec)
    for n in edited["nodes"]:
        if n["id"] == "reply":
            n["data"]["agent"] = "explorer"
    code = to_python(edited)
    assert normalize_spec(parse_python(code)) == normalize_spec(edited)
    assert code.startswith('"""My workflow.\n\nTwo paragraphs of notes.\n"""')
    assert "prompt_template=PROMPT" in code and 'PROMPT = """Answer briefly.' in code
    for comment in ("# the prompt", "# build the context", "# the model", "# finished"):
        assert comment in code, comment
    assert 'agent="explorer"' in code


def test_base_keeps_edge_ids_and_unplaced_positions():
    spec = parse_python(_COMMENTED)
    for i, e in enumerate(spec["edges"]):
        e["id"] = f"ui-edge-{i}"
    for n in spec["nodes"]:
        n["position"] = {"x": 7, "y": 7}
    spec.pop("source")
    code = _COMMENTED.replace('agent="default"', 'agent="explorer"')
    back = parse_python(code, base=spec)
    assert {e["id"] for e in back["edges"]} == {e["id"] for e in spec["edges"]}
    assert all(n["position"] == {"x": 7, "y": 7} for n in back["nodes"])


def test_builder_source_is_kept_too():
    from acai.tasks.dsl import Workflow
    wf = Workflow("b", name="B")
    start = wf.start("start")
    end = wf.output("end")
    start >> end
    builder = to_python(wf.to_spec(), style="builder")
    spec = parse_python(builder)
    assert to_python(spec, style="builder") == builder


def test_every_workflow_round_trips_without_loss():
    import glob
    paths = glob.glob(os.path.join(HERE, "..", "..", "acai", "workflows", "*", "definition.json"))
    for path in paths:
        with open(path) as f:
            spec = json.load(f)
        code = to_python(spec)
        back = parse_python(code, base=spec)
        assert normalize_spec(back) == normalize_spec(spec), path
        assert sorted(e["id"] for e in back["edges"]) == sorted(e["id"] for e in spec["edges"]), path
        assert to_python(back) == code, path


_VARS = '''"""Variables."""
from acai.tasks.flow import *


@workflow("vars")
def vars(start):
    size = variable(len(start.message) * 10)
    first = print(value=size)
    total = str(size + size)
    o = print(value=total)
    unused = variable(3)
    lonely = get_variable(name="size")
'''


def test_variables_set_once_read_anywhere():
    spec = compile_code(_VARS)
    types_ = {n["id"]: n["type"] for n in spec["nodes"]}
    assert types_["size"] == "set_variable" and types_["unused"] == "set_variable"
    gets = sorted(i for i, t in types_.items() if t == "get_variable")
    assert gets == ["first_value", "lonely", "total_size"]  # one per reader, plus the explicit one
    spec.pop("source")
    code = decompile(spec)
    assert "size = variable(len(start.message) * 10)" in code
    assert "total = str(size + size)" in code and 'lonely = get_variable(name="size")' in code
    assert normalize_spec(compile_code(code)) == normalize_spec(spec)


def test_variable_errors():
    with pytest.raises(CodeError, match="set once"):
        compile_code(_VARS.replace("unused = variable(3)", "size = variable(3)"))
    with pytest.raises(CodeError, match="one value"):
        compile_code(_VARS.replace("variable(3)", "variable(3, 4)"))
