"""Workflows as Python code: control flow compiled to the node graph.

The *code form* of a workflow is a Python function; statements run in order,
``if`` / ``for`` / ``break`` / ``continue`` / ``return`` are the control
flow and variables carry values from node to node::

    from acai.tasks.flow import *

    JUDGE = "Is the request done? Answer DONE or CONTINUE: <what is missing>.\\n\\n{{context}}"

    @workflow("goal-loop", name="Goal Loop")
    def goal_loop(start):
        \"\"\"Work, let a judge check, repeat until done.\"\"\"
        turn = append(a=start.history, b=start.message)
        history = turn.result
        for rounds in loop(history, max_iterations=3):
            work = agent_loop(history=history, agent=start.agent, persist=True)
            judge = simple_agent(context=work.messages, prompt_template=JUDGE)
            if "DONE" in judge.text[:40]:
                break
            feedback = append(a=work.messages, b=judge.text, role="user")
            history = feedback.result
        end = output()

How it maps to the graph:

* ``x = <node_type>(...)`` adds a node with id ``x``; it runs after the
  statement before it (exec edge).  A keyword naming an input pin and given
  a value from another node is a data edge; a literal is the node's inline
  data (``label``, ``prompt_template``, run settings, ...).  ``x.pin`` is
  one of its outputs.
* Any other expression (``n + 1``, ``"DONE" in judge.text[:40]``) is an
  **Expression** node: computed when read, no exec wiring.
* ``if <value>:`` is a **Condition** node (``if not`` swaps the branches);
  ``if (g := loop_guard(max=3)):`` uses a node with two exec outputs (its
  first output is the ``if`` body).  ``check(value, expression, ...)`` is a
  Condition with its own expression.
* ``for r in loop(a, b, max_iterations=N):`` is a **Loop Start / Loop End**
  pair carrying ``a`` and ``b``: assign them in the body to set the next
  values; after the loop they hold the final values.  ``break`` /
  ``continue`` go to Loop End.  ``r.index``, ``r.iterations``.
* ``for item in each(values):`` is **For Each** (``item.index``,
  ``collect(value)`` feeds ``item.results``).
* ``return`` ends the workflow there.
* ``LAYOUT = {"node": (x, y), ...}`` places the nodes in the editor.

:func:`compile_code` reads the code **without running it** (the AST is
interpreted).  :func:`decompile` writes a graph as code and checks that it
compiles back to the same graph; a graph with no structured form (Parallel,
exec edges that jump around) returns ``None`` and is written in the builder
form of :mod:`acai.tasks.dsl` instead.
"""

from __future__ import annotations

import ast
import copy
import keyword
import re
from dataclasses import dataclass, field
from typing import Any

from acai.tasks import nodes as registry
from acai.tasks.nodes import node_pins
from acai.tasks.nodes_flow import SAFE_FUNCTIONS, expression_names

#: Functions of the code form that are not node types.
SPECIAL = ("workflow", "loop", "each", "check", "collect", "variable")
_MODULES = ("acai.tasks.flow", "acai.tasks.dsl", "acai.tasks.flow_dsl")
_TWO_WAY_SKIP = {"exec_error"}  # settings pin; a wired one has no code form


from acai.tasks.dsl import DSLError  # noqa: E402


class CodeError(DSLError):
    pass


# ----------------------------------------------------------------------
# Values
# ----------------------------------------------------------------------

@dataclass(frozen=True)
class _Ref:
    """An output pin."""
    node: str
    handle: str


@dataclass
class _Multi:
    """A variable set differently on two branches: every source is wired
    (the executor reads the newest)."""
    refs: list


@dataclass
class _NodeVal:
    node: str
    type: str


@dataclass
class _LoopVal:
    start: str
    end: str
    vars: list


@dataclass
class _EachVal:
    node: str


@dataclass
class _VarVal:
    """A variable (``name = variable(value)``): each read is a Get Variable."""
    name: str


@dataclass
class _Const:
    value: Any


def _pins(node_type: str, data: dict, node_id: str, spec: dict) -> list:
    nt = registry.get(node_type)
    if nt is None:
        return []
    return node_pins(nt, {**data, "_node_id": node_id}, spec)


def _open_pins(node_type: str) -> bool:
    nt = registry.get(node_type)
    return nt is not None and (type(nt).dynamic_pins.__func__
                               is not registry.NodeType.dynamic_pins.__func__)


def _exec_outs(pins: list) -> list[str]:
    return [p.id for p in pins if p.kind == "exec" and p.side == "right"
            and p.id not in _TWO_WAY_SKIP]


def _has_exec_in(pins: list) -> bool:
    return any(p.kind == "exec" and p.side == "left" and p.id == "exec_in" for p in pins)


def _short(handle: str) -> str:
    return handle[5:] if handle.startswith("data_") else handle


# ----------------------------------------------------------------------
# Code → graph
# ----------------------------------------------------------------------

@dataclass
class _LoopCtx:
    kind: str                 # loop | each
    node: str                 # loop start / for each id
    end: str = ""
    vars: list = field(default_factory=list)


class _Compiler:
    def __init__(self) -> None:
        self.nodes: dict[str, dict] = {}
        self.edges: list[dict] = []
        self.consts: dict[str, Any] = {}
        self.layout: dict[str, Any] = {}
        self.ids: dict[str, str] = {}
        self.meta: dict[str, Any] = {}
        self.ifs = 0
        self.loops: list[_LoopCtx] = []
        #: layout cursor: column of the next exec node, current row, rows used
        self.col, self.row, self.rows = 0, 0, 1
        self.place_at: dict[str, tuple[int, float]] = {}

    # -- helpers ------------------------------------------------------
    def fail(self, node: ast.AST | None, msg: str) -> CodeError:
        return CodeError(msg, getattr(node, "lineno", None))

    def spec(self) -> dict:
        return {"nodes": list(self.nodes.values()), "edges": self.edges}

    def new_id(self, base: str) -> str:
        base = base if base.isidentifier() else "node"
        nid, i = base, 1
        while nid in self.nodes:
            i += 1
            nid = f"{base}_{i}"
        return nid

    def add_node(self, nid: str, ntype: str, data: dict) -> dict:
        node = {"id": nid, "type": ntype, "position": None, "data": data}
        self.nodes[nid] = node
        if getattr(registry.get(ntype), "pure", False):
            # under the node that reads it
            self.place_at[nid] = (max(self.col - 1, 0), self.row + 0.75)
        else:
            self.place_at[nid] = (self.col, self.row)
            self.col += 1
        return node

    def edge(self, src: str, sh: str, tgt: str, th: str, kind: str) -> None:
        e = {"source": src, "sourceHandle": sh, "target": tgt, "targetHandle": th, "type": kind}
        if any(all(x.get(k) == v for k, v in e.items()) for x in self.edges):
            return
        self.edges.append({"id": f"e-{src}.{sh}-{tgt}.{th}", **e})

    def chain(self, ends: list, nid: str, handle: str = "exec_in") -> None:
        for src, sh in ends:
            self.edge(src, sh, nid, handle, "exec")

    def pins_of(self, nid: str) -> list:
        n = self.nodes[nid]
        return _pins(n["type"], n["data"], nid, self.spec())

    # -- module -------------------------------------------------------
    def module(self, tree: ast.Module) -> dict:
        fn = None
        for i, s in enumerate(tree.body):
            if i == 0 and isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant):
                continue  # module docstring
            if isinstance(s, ast.ImportFrom) and s.module in _MODULES:
                continue
            if isinstance(s, (ast.Import, ast.ImportFrom)):
                raise self.fail(s, "only `from acai.tasks.flow import ...` may be imported")
            if isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name):
                name = s.targets[0].id
                value = self.literal(s.value)
                if name == "LAYOUT":
                    if not isinstance(value, dict):
                        raise self.fail(s, "LAYOUT must be a dict {node: (x, y)}")
                    self.layout = value
                elif name == "IDS":
                    if not (isinstance(value, dict) and all(
                            isinstance(k, str) and isinstance(v, str) for k, v in value.items())):
                        raise self.fail(s, "IDS must be a dict {name: node id}")
                    self.ids = value
                else:
                    self.consts[name] = value
                continue
            if isinstance(s, ast.FunctionDef):
                if fn is not None:
                    raise self.fail(s, "one @workflow function per file")
                fn = s
                continue
            raise self.fail(s, "at module level only imports, constants, LAYOUT, IDS and the "
                               "@workflow function are allowed")
        if fn is None:
            raise CodeError("no @workflow function")
        return self.function(fn)

    def literal(self, e: ast.expr) -> Any:
        if isinstance(e, ast.Name) and e.id in self.consts:
            return copy.deepcopy(self.consts[e.id])
        if isinstance(e, ast.BinOp) and isinstance(e.op, ast.Add):  # "a" "b" + CONST
            left, right = self.literal(e.left), self.literal(e.right)
            if isinstance(left, str) and isinstance(right, str):
                return left + right
            raise self.fail(e, "only strings can be added in a constant")
        if isinstance(e, ast.Name) and e.id in ("True", "False", "None"):
            return {"True": True, "False": False, "None": None}[e.id]
        try:
            value = ast.literal_eval(e)
        except (ValueError, SyntaxError, TypeError):
            raise self.fail(e, "expected a constant (str, number, list, dict ...)") from None
        return _jsonable(value)

    def is_literal(self, e: ast.expr) -> bool:
        try:
            self.literal(e)
            return True
        except CodeError:
            return False

    def function(self, fn: ast.FunctionDef) -> dict:
        deco = [d for d in fn.decorator_list
                if isinstance(d, ast.Call) and isinstance(d.func, ast.Name) and d.func.id == "workflow"]
        if len(deco) != 1 or len(fn.decorator_list) != 1:
            raise self.fail(fn, "decorate the function with @workflow(\"id\", ...)")
        d = deco[0]
        if len(d.args) != 1:
            raise self.fail(d, "@workflow needs the workflow id")
        self.meta["id"] = self.literal(d.args[0])
        start_data: dict = {}
        for kw in d.keywords:
            if kw.arg == "start":
                start_data = self.literal(kw.value)
            elif kw.arg:
                self.meta[kw.arg] = self.literal(kw.value)
        body = list(fn.body)
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                and isinstance(body[0].value.value, str):
            self.meta.setdefault("description", ast.get_docstring(fn) or "")
            body = body[1:]
        args = fn.args.args
        if len(args) != 1 or fn.args.vararg or fn.args.kwarg or fn.args.kwonlyargs:
            raise self.fail(fn, "the workflow function takes one argument: the Start node")
        sid = args[0].arg
        self.add_node(sid, "start", dict(start_data))
        env: dict[str, Any] = {sid: _NodeVal(sid, "start")}
        self.block(body, env, [(sid, "exec_out")])
        return self.finish()

    def finish(self) -> dict:
        from acai.tasks.dsl import Workflow, _position

        meta = dict(self.meta)
        wf = Workflow(meta.pop("id"), name=meta.pop("name", None),
                      description=meta.pop("description", ""), **meta)
        for nid, n in self.nodes.items():
            pos = self.layout.get(nid)
            if pos is None and nid in self.place_at:
                col, row = self.place_at[nid]
                pos = (50 + 280 * col, 100 + 200 * row)
            wf.nodes[nid] = _WfNode(nid, n["type"], n["data"], _position(pos) if pos else None)
        wf.edges = list(self.edges)
        return wf.to_spec()

    # -- statements ---------------------------------------------------
    def block(self, stmts: list, env: dict, ends: list) -> list:
        for s in stmts:
            if ends == [] and not isinstance(s, ast.Pass):
                raise self.fail(s, "unreachable statement (after break, continue, return or Output)")
            ends = self.stmt(s, env, ends)
        return ends

    def stmt(self, s: ast.stmt, env: dict, ends: list) -> list:  # noqa: C901
        if isinstance(s, ast.Pass):
            return ends
        if isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str):
            return ends  # a string statement is a comment
        if isinstance(s, ast.Assign):
            if len(s.targets) != 1 or not isinstance(s.targets[0], ast.Name):
                raise self.fail(s, "assign to one name")
            return self.assign(s.targets[0].id, s.value, env, ends, s)
        if isinstance(s, ast.Expr) and isinstance(s.value, ast.Call):
            call = s.value
            fname = call.func.id if isinstance(call.func, ast.Name) else ""
            if fname == "collect":
                return self.collect(call, env, ends)
            if fname and registry.get(fname) is not None:
                nid = self.new_id(fname)
                return self.node_call(nid, call, env, ends)
            raise self.fail(s, f"{ast.unparse(call.func)}() is not a node type")
        if isinstance(s, ast.If):
            return self.if_(s, env, ends)
        if isinstance(s, ast.For):
            return self.for_(s, env, ends)
        if isinstance(s, (ast.Break, ast.Continue)):
            return self.jump(s, env, ends)
        if isinstance(s, ast.Return):
            if s.value is not None:
                raise self.fail(s, "use output(...) or workflow_return(...); return takes no value")
            return []
        raise self.fail(s, f"{type(s).__name__} statements are not part of the workflow language")

    def assign(self, name: str, value: ast.expr, env: dict, ends: list, s: ast.stmt) -> list:
        if name in SPECIAL or name == "LAYOUT" or name.startswith("_"):
            raise self.fail(s, f"{name!r} cannot be assigned")
        if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) \
                and registry.get(value.func.id) is not None:
            nid = self.new_id(name)
            ends = self.node_call(nid, value, env, ends)
            env[name] = _NodeVal(nid, value.func.id)
            return ends
        if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == "variable":
            return self.variable(name, value, env, ends)
        if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id in SPECIAL:
            raise self.fail(value, f"{value.func.id}() is used in an if / for statement")
        v = self.value(value, env, self.new_id(name), named=True)
        env[name] = v
        return ends

    def variable(self, name: str, call: ast.Call, env: dict, ends: list) -> list:
        """``name = variable(value)``: a Set Variable named *name* (set once);
        reading ``name`` later adds a Get Variable next to the reader."""
        if len(call.args) != 1 or call.keywords:
            raise self.fail(call, "variable(value) takes one value")
        if name in self.nodes or name in env:
            raise self.fail(call, f"{name!r} is already defined: a variable is set once")
        node = self.add_node(name, "set_variable", {"name": name})
        if self.is_literal(call.args[0]) and not (isinstance(call.args[0], ast.Name)
                                                  and call.args[0].id in env):
            node["data"]["value"] = self.literal(call.args[0])
        else:
            self.wire_input(name, "value", call.args[0], env, call)
        env[name] = _VarVal(name)
        return ends

    def get_var(self, v: "_VarVal", gid: str) -> _Ref:
        nid = self.new_id(gid)
        self.add_node(nid, "get_variable", {"name": v.name})
        return _Ref(nid, "data_value")

    def node_call(self, nid: str, call: ast.Call, env: dict, ends: list) -> list:
        ntype = call.func.id  # type: ignore[union-attr]
        data: dict = {}
        self.add_node(nid, ntype, data)
        wired: list[tuple[str, Any, ast.AST]] = []
        for kw in call.keywords:
            if kw.arg is None:
                raise self.fail(kw.value, "**kwargs are not supported")
            if kw.arg == "data":
                extra = self.literal(kw.value)
                if not isinstance(extra, dict):
                    raise self.fail(kw.value, "data= takes a dict")
                data.update(extra)
                continue
            if self.is_literal(kw.value):
                data[kw.arg] = self.literal(kw.value)
            else:
                wired.append((kw.arg, kw.value, kw.value))
        # positional values fill the input pins in order
        if call.args:
            inputs = [p for p in self.pins_of(nid) if p.kind == "data" and p.side == "left"
                      and _short(p.id) not in data and _short(p.id) not in {w[0] for w in wired}]
            if len(call.args) > len(inputs):
                raise self.fail(call, f"{ntype}() takes {len(inputs)} positional input(s)")
            for a, p in zip(call.args, inputs):
                if self.is_literal(a):
                    data[_short(p.id)] = self.literal(a)
                else:
                    wired.append((_short(p.id), a, a))
        for key, expr, where in wired:
            self.wire_input(nid, key, expr, env, where)
        pins = self.pins_of(nid)
        if not _has_exec_in(pins):
            if getattr(registry.get(ntype), "pure", False):
                return ends
            raise self.fail(call, f"{ntype} has no exec input: it cannot be a statement")
        self.chain(ends, nid)
        outs = _exec_outs(pins)
        if not outs:
            return []
        if len(outs) == 1:
            return [(nid, outs[0])]
        raise self.fail(call, f"{ntype} branches ({', '.join(outs)}): use it as `if ({nid} := "
                              f"{ntype}(...)):`")

    def wire_input(self, nid: str, key: str, expr: ast.expr, env: dict, where: ast.AST) -> None:
        pins = self.pins_of(nid)
        handle = next((p.id for p in pins if p.side == "left" and p.kind == "data"
                       and (p.id == f"data_{key}" or p.id == key)), None)
        if handle is None:
            if not _open_pins(self.nodes[nid]["type"]):
                names = [_short(p.id) for p in pins if p.side == "left" and p.kind == "data"]
                raise self.fail(where, f"{self.nodes[nid]['type']} has no input {key!r}; "
                                       f"inputs: {names}")
            handle = f"data_{key}"
            if any(p.id == handle for p in pins):  # an output of the node, not an input
                raise self.fail(where, f"{key!r} is an output of {self.nodes[nid]['type']}, "
                                       "not an input: rename the variable")
        v = self.value(expr, env, f"{nid}_{key}")
        self.wire_value(v, nid, handle, key, where)

    def wire_value(self, v: Any, nid: str, handle: str, key: str, where: ast.AST) -> None:
        if isinstance(v, _Const):
            self.nodes[nid]["data"][key] = v.value
            return
        for ref in self.refs(v, where):
            self.edge(ref.node, ref.handle, nid, handle, "data")

    def refs(self, v: Any, where: ast.AST) -> list[_Ref]:
        if isinstance(v, _Ref):
            return [v]
        if isinstance(v, _Multi):
            return list(v.refs)
        if isinstance(v, _NodeVal):
            return [self.default_out(v, where)]
        if isinstance(v, _EachVal):
            return [_Ref(v.node, "data_item")]
        if isinstance(v, _VarVal):
            return [self.get_var(v, f"{v.name}_get")]
        raise self.fail(where, "this value cannot be wired")

    def default_out(self, v: _NodeVal, where: ast.AST) -> _Ref:
        outs = [p.id for p in self.pins_of(v.node) if p.kind == "data" and p.side == "right"]
        if len(outs) == 1:
            return _Ref(v.node, outs[0])
        raise self.fail(where, f"{v.node} has several outputs ({', '.join(_short(o) for o in outs)}): "
                               f"pick one, e.g. {v.node}.{_short(outs[0]) if outs else 'x'}")

    # -- values -------------------------------------------------------
    def value(self, e: ast.expr, env: dict, expr_id: str, named: bool = False) -> Any:
        """A value: a constant, an output (or several), or a new Expression node."""
        if self.is_literal(e) and not (isinstance(e, ast.Name) and e.id in env):
            return _Const(self.literal(e))
        ref = self.reference(e, env)
        if isinstance(ref, _VarVal):
            return self.get_var(ref, expr_id)
        if ref is not None:
            return ref
        return self.expression(e, env, expr_id)

    def reference(self, e: ast.expr, env: dict) -> Any:
        if isinstance(e, ast.Name) and e.id in env:
            v = env[e.id]
            if isinstance(v, _LoopVal):
                raise self.fail(e, f"{e.id} is a loop: use {e.id}.index or a loop variable")
            return v
        if isinstance(e, ast.Attribute) and isinstance(e.value, ast.Name) and e.value.id in env:
            base, attr = env[e.value.id], e.attr
            if attr.startswith("_"):
                raise self.fail(e, "private names are not allowed")
            if isinstance(base, _NodeVal):
                return self.output(base.node, attr, e)
            if isinstance(base, _LoopVal):
                if attr == "iterations":
                    return _Ref(base.end, "data_iterations")
                if attr == "index" or attr in base.vars:
                    return _Ref(base.start, f"data_{attr}")
                raise self.fail(e, f"loop {e.value.id} has index, iterations and {base.vars}")
            if isinstance(base, _EachVal):
                if attr in ("index", "results", "item"):
                    return _Ref(base.node, f"data_{attr}")
                return None  # item.key: an expression on the item
        return None

    def output(self, nid: str, attr: str, where: ast.AST) -> _Ref:
        pins = self.pins_of(nid)
        for p in pins:
            if p.side == "right" and p.kind == "data" and p.id in (f"data_{attr}", attr):
                return _Ref(nid, p.id)
        if _open_pins(self.nodes[nid]["type"]):
            return _Ref(nid, f"data_{attr}")
        names = [_short(p.id) for p in pins if p.side == "right" and p.kind == "data"]
        raise self.fail(where, f"{nid} ({self.nodes[nid]['type']}) has no output {attr!r}; "
                               f"outputs: {names}")

    def expression(self, e: ast.expr, env: dict, expr_id: str) -> _Ref:
        """An Expression node computing *e*; its references become input pins."""
        inputs: dict[str, Any] = {}
        compiler = self

        class Sub(ast.NodeTransformer):
            def visit_Name(self, node: ast.Name) -> Any:  # noqa: N802
                if node.id in env:
                    return self.ref(node, node.id)
                if node.id in compiler.consts:
                    return ast.copy_location(_parse(repr(compiler.consts[node.id])), node)
                if node.id in SAFE_FUNCTIONS or node.id in ("True", "False", "None"):
                    return node
                if node.id in bound:
                    return node
                raise compiler.fail(node, f"unknown name {node.id!r}")

            def visit_Attribute(self, node: ast.Attribute) -> Any:  # noqa: N802
                if isinstance(node.value, ast.Name) and node.value.id in env:
                    r = compiler.reference(node, env)
                    if r is not None:
                        return self.ref(node, f"{node.value.id}_{node.attr}", r)
                return self.generic_visit(node)

            def ref(self, node: ast.AST, name: str, value: Any = None) -> ast.Name:
                value = value if value is not None else compiler.reference(node, env)
                if isinstance(value, _Const):
                    return ast.copy_location(_parse(repr(value.value)), node)
                name = re.sub(r"\W", "_", name)
                if name in SAFE_FUNCTIONS or keyword.iskeyword(name) or name == "value":
                    name = f"{name}_"
                if name in inputs and inputs[name] != value:
                    i = 2
                    while f"{name}_{i}" in inputs:
                        i += 1
                    name = f"{name}_{i}"
                inputs[name] = value
                return ast.copy_location(ast.Name(id=name, ctx=ast.Load()), node)

        bound = {t.id for c in ast.walk(e) if isinstance(c, ast.comprehension)
                 for t in ast.walk(c.target) if isinstance(t, ast.Name)}
        tree = Sub().visit(copy.deepcopy(e))
        text = ast.unparse(tree)
        from acai.tasks.nodes_flow import check_expression
        try:
            check_expression(text)
        except ValueError as exc:
            raise self.fail(e, str(exc)) from None
        nid = self.new_id(expr_id)
        self.add_node(nid, "expression", {"expression": text})
        for name, v in inputs.items():
            if isinstance(v, _VarVal):
                v = self.get_var(v, f"{nid}_{name}")
            for ref in self.refs(v, e):
                self.edge(ref.node, ref.handle, nid, f"data_{name}", "data")
        return _Ref(nid, "data_value")

    # -- control flow -------------------------------------------------
    def if_(self, s: ast.If, env: dict, ends: list) -> list:
        test, negate = s.test, False
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            test, negate = test.operand, True
        name = None
        if isinstance(test, ast.NamedExpr):
            name, test = test.target.id, test.value
        if isinstance(test, ast.Call) and isinstance(test.func, ast.Name) and test.func.id == "check":
            nid = self.check(name, test, env)
        elif isinstance(test, ast.Call) and isinstance(test.func, ast.Name) \
                and registry.get(test.func.id) is not None:
            nid = self.new_id(name or test.func.id)
            self.node_call_branching(nid, test, env)
            if name is not None:  # its outputs: ``if (g := node(...)): run(x=g.out)``
                env[name] = _NodeVal(nid, test.func.id)
        else:
            if name is None:
                self.ifs += 1
                nid = self.new_id(f"if_{self.ifs}")
            else:
                nid = self.new_id(name)
            self.add_node(nid, "condition", {"expression": "value"})
            v = self.value(test, env, f"{nid}_value")
            self.wire_value(v, nid, "data_value", "value", test)
        outs = _exec_outs(self.pins_of(nid))
        if len(outs) != 2:
            raise self.fail(s, f"{self.nodes[nid]['type']} has {len(outs)} exec outputs; "
                               "an if needs a node with two")
        self.chain(ends, nid)
        yes, no = (outs[1], outs[0]) if negate else (outs[0], outs[1])
        env_yes, env_no = dict(env), dict(env)
        col0, row0 = self.col, self.row
        ends_yes = self.block(s.body, env_yes, [(nid, yes)])
        col_yes = self.col
        if s.orelse:
            self.col, self.row = col0, self.rows
            self.rows += 1
            ends_no = self.block(s.orelse, env_no, [(nid, no)])
        else:
            ends_no = [(nid, no)]
        self.col, self.row = max(col_yes, self.col), row0
        self.merge(env, env_yes, env_no, bool(ends_yes), bool(ends_no))
        return ends_yes + ends_no

    def check(self, name: str | None, call: ast.Call, env: dict) -> str:
        nid = self.new_id(name or "check")
        data: dict = {}
        self.add_node(nid, "condition", data)
        args = list(call.args)
        kws = {k.arg: k.value for k in call.keywords}
        if args:
            kws.setdefault("value", args[0])
        if len(args) > 1:
            kws.setdefault("expression", args[1])
        for key, val in kws.items():
            if key == "value" and not self.is_literal(val):
                self.wire_value(self.value(val, env, f"{nid}_value"), nid, "data_value", "value", val)
            elif key == "data":
                data.update(self.literal(val))
            else:
                data[key] = self.literal(val)
        return nid

    def node_call_branching(self, nid: str, call: ast.Call, env: dict) -> None:
        saved = self.chain
        self.chain = lambda *a, **k: None  # type: ignore[assignment]
        try:
            try:
                self.node_call(nid, call, env, [])
            except CodeError as exc:
                if "branches" not in str(exc):
                    raise
        finally:
            self.chain = saved  # type: ignore[assignment]

    @staticmethod
    def merge(env: dict, a: dict, b: dict, a_open: bool, b_open: bool) -> None:
        """Variables after an if: from the branch(es) that fall through."""
        sources = [x for x, open_ in ((a, a_open), (b, b_open)) if open_] or [a]
        for name in set(a) | set(b):
            vals = [x[name] for x in sources if name in x]
            if not vals:
                continue
            first = vals[0]
            if all(v == first for v in vals):
                env[name] = first
                continue
            refs: list = []
            for v in vals:
                for r in (v.refs if isinstance(v, _Multi) else [v]):
                    if isinstance(r, _Ref) and r not in refs:
                        refs.append(r)
            env[name] = _Multi(refs) if refs else first

    def for_(self, s: ast.For, env: dict, ends: list) -> list:
        if s.orelse:
            raise self.fail(s, "for ... else is not supported")
        it = s.iter
        if not (isinstance(s.target, ast.Name) and isinstance(it, ast.Call)
                and isinstance(it.func, ast.Name) and it.func.id in ("loop", "each")):
            raise self.fail(s, "loops are `for r in loop(vars...)` or `for item in each(values)`")
        name = s.target.id
        if it.func.id == "each":
            return self.each(name, it, s, env, ends)
        return self.loop(name, it, s, env, ends)

    def loop(self, name: str, call: ast.Call, s: ast.For, env: dict, ends: list) -> list:
        sid = self.new_id(name)
        eid = self.new_id(f"{sid}_end")
        vars_: list[str] = []
        for a in call.args:
            if not isinstance(a, ast.Name):
                raise self.fail(a, "loop() takes the names of the variables it carries")
            vars_.append(a.id)
        sdata: dict = {"vars": vars_}
        edata: dict = {"loop": sid}
        for kw in call.keywords:
            if kw.arg == "end_label":
                edata["label"] = self.literal(kw.value)
            elif kw.arg == "end_data":
                edata.update(self.literal(kw.value))
            elif kw.arg == "data":
                sdata.update(self.literal(kw.value))
            elif kw.arg:
                sdata[kw.arg] = self.literal(kw.value)
        self.add_node(sid, "loop_start", sdata)
        for v in vars_:
            if v not in env and v not in self.consts:
                raise self.fail(call, f"{v} has no value before the loop")
            init = env[v] if v in env else _Const(copy.deepcopy(self.consts[v]))
            if isinstance(init, _Const) and init.value is None:
                continue  # no start value
            self.wire_value(init, sid, f"data_init_{v}", f"init_{v}", call)
        self.chain(ends, sid)
        body_env = dict(env)
        for v in vars_:
            body_env[v] = _Ref(sid, f"data_{v}")
        body_env[name] = _LoopVal(sid, eid, vars_)
        ctx = _LoopCtx("loop", sid, eid, vars_)
        self.loops.append(ctx)
        # Loop End's pins depend on Loop Start: add it now, place it after the body
        self.add_node(eid, "loop_end", edata)
        self.col -= 1
        row0 = self.row
        self.row, self.rows = self.rows, self.rows + 1  # the body on its own row
        try:
            body_ends = self.block(s.body, body_env, [(sid, "exec_body")])
            self.row = row0
            self.place_at[eid] = (self.col, self.row)
            self.col += 1
            if body_ends:
                self.loop_exit(ctx, body_env, body_ends, "exec_in", s)
        finally:
            self.loops.pop()
        for v in vars_:
            env[v] = _Ref(eid, f"data_{v}")
        env[name] = _LoopVal(sid, eid, vars_)
        return [(eid, "exec_out")]

    def loop_exit(self, ctx: _LoopCtx, env: dict, ends: list, handle: str, where: ast.AST) -> None:
        for v in ctx.vars:
            cur = env.get(v)
            if cur == _Ref(ctx.node, f"data_{v}"):
                continue  # unchanged: Loop End keeps it
            self.wire_value(cur, ctx.end, f"data_next_{v}", f"next_{v}", where)
        self.chain(ends, ctx.end, handle)

    def each(self, name: str, call: ast.Call, s: ast.For, env: dict, ends: list) -> list:
        nid = self.new_id(name)
        data: dict = {}
        self.add_node(nid, "for_each", data)
        args = list(call.args)
        kws = {k.arg: k.value for k in call.keywords}
        if args:
            kws.setdefault("array", args[0])
        for key, val in kws.items():
            if key == "array" and not self.is_literal(val):
                self.wire_value(self.value(val, env, f"{nid}_array"), nid, "data_array", "array", val)
            elif key == "data":
                data.update(self.literal(val))
            else:
                data[key] = self.literal(val)
        self.chain(ends, nid)
        body_env = dict(env)
        body_env[name] = _EachVal(nid)
        self.loops.append(_LoopCtx("each", nid))
        row0 = self.row
        self.row, self.rows = self.rows, self.rows + 1
        try:
            self.block(s.body, body_env, [(nid, "exec_body")])  # a dead end: next item
        finally:
            self.loops.pop()
            self.row = row0
        env[name] = _EachVal(nid)
        return [(nid, "exec_then")]

    def collect(self, call: ast.Call, env: dict, ends: list) -> list:
        ctx = next((c for c in reversed(self.loops) if c.kind == "each"), None)
        if ctx is None or len(call.args) != 1:
            raise self.fail(call, "collect(value) is used once inside `for item in each(...)`")
        self.wire_value(self.value(call.args[0], env, f"{ctx.node}_result"), ctx.node,
                        "data_result", "result", call)
        return ends

    def jump(self, s: ast.stmt, env: dict, ends: list) -> list:
        if not self.loops:
            raise self.fail(s, f"{type(s).__name__.lower()} outside a loop")
        ctx = self.loops[-1]
        if ctx.kind == "each":
            if isinstance(s, ast.Break):
                raise self.fail(s, "break is not supported in each(): use loop()")
            return []  # continue: a dead end ends the item
        self.loop_exit(ctx, env, ends, "exec_break" if isinstance(s, ast.Break) else "exec_in", s)
        return []


class _WfNode:
    """Stand-in for :class:`acai.tasks.dsl.Node` (only what to_spec reads)."""

    def __init__(self, node_id: str, node_type: str, data: dict, position: dict | None):
        self.node_id, self.node_type, self.data, self.position = node_id, node_type, data, position


def _jsonable(value: Any) -> Any:
    if isinstance(value, tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise CodeError(f"{value!r} is not a JSON value")


def is_code_form(source: str) -> bool:
    """True when *source* is the code form (an ``@workflow`` function)."""
    return re.search(r"^@workflow\(", source, re.M) is not None


def compile_code(source: str, base: dict | None = None) -> dict:
    """The workflow spec of code-form *source*, without running it.

    With *base* (the graph the code replaces), edges that did not change keep
    their ids and nodes the code does not place (no LAYOUT entry) keep their
    position.  The source is kept in ``spec["source"]``.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise CodeError(f"syntax error: {exc.msg}", exc.lineno) from None
    c = _Compiler()
    spec = c.module(tree)
    ids = getattr(c, "ids", None) or {}
    laid_out = set(c.layout)
    if ids:
        spec = rename_nodes(spec, ids)
        laid_out = {ids.get(n, n) for n in laid_out}
    reuse_base(spec, base, laid_out)
    spec["source"] = source
    return spec


def rename_nodes(spec: dict, names: dict[str, str]) -> dict:
    """*spec* with node ids renamed (``names``: old -> new) in nodes, edges
    and the node references in node data (a Loop End's ``loop``)."""
    if not names:
        return spec
    out = dict(spec)
    nodes = []
    for n in spec.get("nodes") or []:
        n = {**n, "id": names.get(n["id"], n["id"])}
        data = n.get("data")
        if isinstance(data, dict) and isinstance(data.get("loop"), str) and data["loop"] in names:
            n["data"] = {**data, "loop": names[data["loop"]]}
        nodes.append(n)
    out["nodes"] = nodes
    edges = []
    for e in spec.get("edges") or []:
        src, tgt = e.get("source"), e.get("target")
        new = {**e, "source": names.get(src, src), "target": names.get(tgt, tgt)}
        sh, th = e.get("sourceHandle"), e.get("targetHandle")
        if e.get("id") == f"e-{src}.{sh}-{tgt}.{th}":  # an id made from the ends: follow them
            new["id"] = f"e-{new['source']}.{sh}-{new['target']}.{th}"
        edges.append(new)
    out["edges"] = edges
    return out


# ----------------------------------------------------------------------
# Graph → code
# ----------------------------------------------------------------------

class _Unstructured(Exception):
    pass


_KNOWN_META = ("name", "description")


class _Decompiler:
    def __init__(self, spec: dict):
        self.spec = spec
        self.nodes = {n["id"]: n for n in spec.get("nodes") or []}
        self.edges = list(spec.get("edges") or [])
        self.exec_out: dict[tuple[str, str], dict] = {}
        for e in self.edges:
            if e.get("type") == "exec":
                key = (e["source"], e.get("sourceHandle") or "exec_out")
                if key in self.exec_out:
                    raise _Unstructured(f"{key} has several exec edges")
                self.exec_out[key] = e
        self.data_in: dict[str, list[dict]] = {}
        for e in self.edges:
            if e.get("type") == "data":
                self.data_in.setdefault(e["target"], []).append(e)
        self.consumers: dict[str, list[dict]] = {}
        for e in self.edges:
            if e.get("type") == "data":
                self.consumers.setdefault(e["source"], []).append(e)
        self.visited: set[str] = set()
        self.emitted_exprs: set[str] = set()
        #: long texts written as module constants: name -> text
        self.consts: dict[str, str] = {}
        self.hints = _Hints()
        self.ifs = 0
        self._phis: dict[tuple[str, str], tuple[str, list[tuple[str, str]]]] | None = None
        self.loop_stack: list[dict] = []
        self.ends_of: dict[str, str] = {}
        for n in self.nodes.values():
            if n.get("type") == "loop_end":
                from acai.tasks.nodes_flow import loop_start_of
                start = loop_start_of(n["id"], n.get("data") or {}, spec)
                if start is None:
                    raise _Unstructured("Loop End without its Loop Start")
                if start["id"] in self.ends_of:
                    raise _Unstructured("a Loop Start with two Loop Ends")
                self.ends_of[start["id"]] = n["id"]
        for nid in self.nodes:
            if not nid.isidentifier() or keyword.iskeyword(nid) or nid in SPECIAL \
                    or nid in SAFE_FUNCTIONS or nid in ("LAYOUT", "value") or nid.startswith("_"):
                raise _Unstructured(f"node id {nid!r} is not a Python name")

    # -- helpers ------------------------------------------------------
    def pins(self, nid: str) -> list:
        n = self.nodes[nid]
        return _pins(n.get("type", ""), n.get("data") or {}, nid, self.spec)

    def next_of(self, nid: str, handle: str) -> tuple[str | None, str]:
        e = self.exec_out.get((nid, handle))
        if e is None:
            return None, ""
        return e["target"], e.get("targetHandle") or "exec_in"

    # -- data ---------------------------------------------------------
    def render_ref(self, src: str, handle: str, out: list, indent: str, for_node: str = "",
                   pin: str = "") -> ast.expr:
        n = self.nodes.get(src)
        if n is None:
            raise _Unstructured(f"edge from unknown node {src}")
        t = n.get("type")
        short = _short(handle)
        if t == "expression":
            return self.render_expression(src, out, indent, for_node, pin)
        if t == "get_variable":
            return self.render_get(src, out, indent, for_node, pin)
        if t == "loop_start":
            if short == "index":
                return _parse(f"{src}.index")
            inside = [L for L in self.loop_stack if L["start"] == src]
            if short in (n.get("data") or {}).get("vars", []) or short in _loop_vars(n):
                if inside and short in inside[-1].setdefault("rebound", set()):
                    raise _Unstructured(f"{short} read after it was set in the loop body")
                return _parse(short if inside else f"{src}.{short}")
            raise _Unstructured(f"loop output {short}")
        if t == "loop_end":
            start = (n.get("data") or {}).get("loop") or next(
                (s for s, e in self.ends_of.items() if e == src), "")
            if short == "iterations":
                return _parse(f"{start}.iterations")
            return _parse(short)
        if t == "for_each":
            if short == "item":
                return _parse(src)
            return _parse(f"{src}.{short}")
        if not short.isidentifier() or keyword.iskeyword(short):
            raise _Unstructured(f"pin {handle}")
        return _parse(f"{src}.{short}")

    # -- variables ----------------------------------------------------
    def var_sugar(self, sid: str) -> bool:
        """A Set Variable written ``name = variable(value)``: its id is its name."""
        data = self.nodes[sid].get("data") or {}
        return (sid == data.get("name") and set(data) <= {"name", "value"}
                and sid.isidentifier() and not keyword.iskeyword(sid))

    def emit_set(self, sid: str, out: list, indent: str) -> None:
        if sid in self.visited:
            return
        self.visited.add(sid)
        data = self.nodes[sid].get("data") or {}
        if self.var_sugar(sid):
            wired = self.data_in.get(sid, [])
            if len(wired) > 1:
                raise _Unstructured("variable set twice")
            if wired:
                val = ast.unparse(self.render_ref(wired[0]["source"], wired[0].get("sourceHandle", ""),
                                                  out, indent, sid, "value"))
            else:
                val = _lit(data.get("value"), indent)
            out.append(f"{indent}{sid} = variable({val})")
            return
        out.append(_call_line(f"{indent}{sid} = set_variable", self.call_args(sid, out, indent), indent))

    def render_get(self, gid: str, out: list, indent: str, for_node: str, pin: str) -> ast.expr:
        from acai.tasks.nodes_flow import variable_name, variable_setter
        name = variable_name(self.nodes[gid].get("data"))
        setter = variable_setter(self.spec, name)
        if setter is not None:
            self.emit_set(setter, out, indent)
        data = self.nodes[gid].get("data") or {}
        reader_is_expr = self.nodes.get(for_node, {}).get("type") == "expression"
        if (setter is not None and self.var_sugar(setter) and set(data) == {"name"}
                and gid == f"{for_node}_{pin}" and len(self.consumers.get(gid, [])) == 1
                and (pin == name or not reader_is_expr)):
            self.visited.add(gid)
            return _parse(name)
        self.emit_get(gid, out, indent)
        return _parse(f"{gid}.value")

    def emit_get(self, gid: str, out: list, indent: str) -> None:
        if gid in self.visited:
            return
        self.visited.add(gid)
        out.append(_call_line(f"{indent}{gid} = get_variable", self.call_args(gid, out, indent), indent))

    def inline_expr(self, nid: str, for_node: str, pin: str) -> bool:
        cons = self.consumers.get(nid, [])
        return (len(cons) == 1 and nid == f"{for_node}_{pin}"
                and not (self.nodes[nid].get("data") or {}).get("label"))

    def render_expression(self, nid: str, out: list, indent: str, for_node: str, pin: str) -> ast.expr:
        if not self.inline_expr(nid, for_node, pin):
            if nid not in self.emitted_exprs:
                self.emitted_exprs.add(nid)
                L = self.loop_stack[-1] if self.loop_stack else None
                if L is not None and nid in L["vars"]:
                    # `n = n + 1` rebinds a loop variable: first write the
                    # expressions that still read its current value
                    self.emit_readers(L, nid, out, indent)
                text = ast.unparse(self.expression_ast(nid, out, indent))
                out.append(f"{indent}{nid} = {text}")
                if L is not None and nid in L["vars"]:
                    L.setdefault("rebound", set()).add(nid)
            return _parse(nid)
        return self.expression_ast(nid, out, indent)

    def emit_readers(self, L: dict, var: str, out: list, indent: str) -> None:
        for e in self.consumers.get(L["start"], []):
            reader = e["target"]
            if e.get("sourceHandle") != f"data_{var}" or reader in self.emitted_exprs \
                    or reader == var or self.nodes[reader].get("type") != "expression":
                continue
            cons = self.consumers.get(reader, [])
            if len(cons) == 1 and self.inline_expr(reader, cons[0]["target"],
                                                   _short(cons[0].get("targetHandle", ""))):
                continue  # written inline where it is used; checked there
            self.render_expression(reader, out, indent, "", "")

    def expression_ast(self, nid: str, out: list, indent: str) -> ast.expr:
        data = self.nodes[nid].get("data") or {}
        if set(data) - {"expression"}:
            raise _Unstructured("expression with extra data")
        text = str(data.get("expression") or "")
        tree = ast.parse(text, mode="eval").body
        subs: dict[str, ast.expr] = {}
        for e in self.data_in.get(nid, []):
            name = _short(e.get("targetHandle", ""))
            if name in subs:
                raise _Unstructured("expression input wired twice")
            subs[name] = self.render_ref(e["source"], e.get("sourceHandle", ""), out, indent, nid, name)
        free = expression_names(text)
        if set(free) - set(subs):
            raise _Unstructured("expression input not wired")

        class Sub(ast.NodeTransformer):
            def visit_Name(self, node: ast.Name) -> Any:  # noqa: N802
                return copy.deepcopy(subs[node.id]) if node.id in subs else node

        return Sub().visit(tree)

    def call_args(self, nid: str, out: list, indent: str, skip_pins: tuple = ()) -> list[str]:
        n = self.nodes[nid]
        data = dict(n.get("data") or {})
        args: list[str] = []
        wired: dict[str, ast.expr] = {}
        for e in self.data_in.get(nid, []):
            name = _short(e.get("targetHandle", ""))
            if name in skip_pins:
                continue
            phi = self.phis.get((nid, e.get("targetHandle", "")))
            if phi is not None:
                wired[name] = ast.Name(phi[0])
                continue
            if name in wired or not name.isidentifier() or keyword.iskeyword(name) or name == "data":
                raise _Unstructured(f"input {name} of {nid}")
            wired[name] = self.render_ref(e["source"], e.get("sourceHandle", ""), out, indent, nid, name)
        odd: dict = {}
        for k, v in data.items():
            if k in wired or not k.isidentifier() or keyword.iskeyword(k) or k == "data":
                odd[k] = v
        order = [_short(p.id) for p in self.pins(nid) if p.kind == "data" and p.side == "left"]
        for name in sorted(wired, key=lambda x: order.index(x) if x in order else 999):
            args.append(f"{name}={ast.unparse(wired[name])}")
        from acai.tasks.dsl import without_default_label

        data = without_default_label(n.get("type"), {k: v for k, v in data.items()
                                                     if k not in odd})
        if "label" in data:  # the label reads best last
            data = {**{k: v for k, v in data.items() if k != "label"}, "label": data["label"]}
        for k, v in data.items():
            args.append(f"{k}={self.lit(v, indent, f'{nid}_{k}')}")
        if odd:
            args.append(f"data={_lit(odd, indent)}")
        return args

    def lit(self, value: Any, indent: str, hint: str) -> str:
        """A literal; a long text becomes a module constant named after *hint*
        (or the name the stored source gave it)."""
        known = self.hints.consts.get(value) if isinstance(value, str) else None
        if not known and not (isinstance(value, str) and (len(value) > 90 or "\n" in value)):
            return _lit(value, indent)
        for name, text in self.consts.items():
            if text == value:
                return name
        if known and known not in self.consts and known not in self.nodes:
            self.consts[known] = value
            return known
        base = re.sub(r"\W", "_", hint).upper().strip("_") or "TEXT"
        name, i = base, 1
        while name in self.consts or name in ("LAYOUT",):
            i += 1
            name = f"{base}_{i}"
        self.consts[name] = value
        return name

    # -- merged values ----------------------------------------------
    @property
    def phis(self) -> dict[tuple[str, str], tuple[str, list[tuple[str, str]]]]:
        """Inputs fed from several places (one per branch of an if): a
        variable each branch sets, ``(target, pin) -> (name, sources)``.
        ``x = a.out`` in one branch and ``x = b.out`` in the other give the
        input both edges when it reads ``x``."""
        if self._phis is None:
            self._phis = {}
            used = set(self.nodes)
            for tgt, edges in self.data_in.items():
                by_pin: dict[str, list[tuple[str, str]]] = {}
                for e in edges:
                    by_pin.setdefault(e.get("targetHandle", ""), []).append(
                        (e["source"], e.get("sourceHandle", "")))
                for pin, srcs in by_pin.items():
                    if len(srcs) < 2:
                        continue
                    outs = {_short(h) for _, h in srcs}
                    base = outs.pop() if len(outs) == 1 else _short(pin)
                    name, i = base, 1
                    while name in used or _bad_name(name) or name in self.consts:
                        i += 1
                        name = f"{base}_{i}"
                    used.add(name)
                    self._phis[(tgt, pin)] = (name, srcs)
        return self._phis

    def phi_sets(self, nid: str, branches: list[tuple[list, set, str]], sub: str) -> None:
        """End each branch of the if *nid* that goes on past it with the
        merged values it provides (see :attr:`phis`)."""
        for name, srcs in self.phis.values():
            picks = []
            for _body, seen, status in branches:
                mine = [(s, h) for s, h in srcs if s in seen]
                if not mine:
                    mine = [(s, h) for s, h in srcs if s == nid]
                picks.append(mine if status != "term" else [])
            if len({m[0] for m in picks if len(m) == 1}) < 2:
                continue  # not merged here (an inner if did it, or no branch has one)
            for (body, _seen, _status), mine in zip(branches, picks):
                if len(mine) == 1 and _short(mine[0][1]).isidentifier():
                    body.append(f"{sub}{name} = {mine[0][0]}.{_short(mine[0][1])}")

    # -- statements ---------------------------------------------------
    def node_stmt(self, nid: str, out: list, indent: str) -> None:
        n = self.nodes[nid]
        args = self.call_args(nid, out, indent)
        out.append(_call_line(f"{indent}{nid} = {n['type']}", args, indent))

    def seq(self, cur: str | None, handle: str, out: list, indent: str, stops: set,
            tail: str) -> str:
        """Emit statements from *cur*.  Returns ``stop`` (reached a stop: falls
        through to it), ``term`` (ended by break / continue / return / an end
        node) or ``dead`` (fell off: a dead end with nothing written).
        *tail* says what a dead end is here: ``end`` (falling off the block
        ends the run or the item) or ``return`` (it must be written)."""
        while True:
            if cur is None:  # dead end
                if tail == "return":
                    out.append(f"{indent}return")
                    return "term"
                return "dead"
            if cur in stops:
                return "stop"
            n = self.nodes.get(cur)
            if n is None:
                raise _Unstructured(f"exec edge to unknown node {cur}")
            t = n.get("type", "")
            if t == "loop_end":
                L = self.loop_stack[-1] if self.loop_stack else None
                if L is None or L["end"] != cur:
                    raise _Unstructured("jump to another loop's end")
                if handle == "exec_break":
                    out.append(f"{indent}break")
                else:
                    self.next_values(L, out, indent)
                    out.append(f"{indent}continue")
                return "term"
            if handle not in ("exec_in", ""):
                raise _Unstructured(f"exec edge into {cur}.{handle}")
            if cur in self.visited:
                raise _Unstructured(f"{cur} is reached twice")
            self.visited.add(cur)
            if t == "loop_start":
                cur, handle = self.loop(cur, out, indent)
                continue
            if t == "for_each":
                cur, handle = self.each(cur, out, indent)
                continue
            if t in ("parallel", "parallel_for_each"):
                raise _Unstructured("parallel")
            pins = self.pins(cur)
            if (cur, "exec_error") in self.exec_out:
                raise _Unstructured("error route")
            outs = _exec_outs(pins)
            if not _has_exec_in(pins):
                raise _Unstructured(f"{cur} has no exec input")
            if len(outs) == 2:
                status, join = self.if_(cur, outs, out, indent, stops, tail)
                if join is None:
                    return status
                cur, handle = join, "exec_in"
                continue
            if len(outs) > 2:
                raise _Unstructured(f"{cur} has {len(outs)} exec outputs")
            self.node_stmt(cur, out, indent)
            if not outs:
                return "term"
            cur, handle = self.next_of(cur, outs[0])

    def next_values(self, L: dict, out: list, indent: str) -> None:
        for v in L["vars"]:
            srcs = [e for e in self.data_in.get(L["end"], []) if e.get("targetHandle") == f"data_next_{v}"]
            if len(srcs) > 1:
                raise _Unstructured("next value from several sources")
            if srcs:
                e = srcs[0]
                val = self.render_ref(e["source"], e.get("sourceHandle", ""), out, indent,
                                      L["end"], f"next_{v}")
                text = ast.unparse(val)
                if text != v:
                    out.append(f"{indent}{v} = {text}")

    def reach(self, start: str | None, handle: str, stops: set) -> dict[str, int]:
        """Nodes reachable from *start* (distance), not past stops or loop ends."""
        dist: dict[str, int] = {}
        frontier = [(start, 0)] if start else []
        while frontier:
            cur, d = frontier.pop(0)
            if cur is None or cur in dist:
                continue
            dist[cur] = d
            if cur in stops or self.nodes.get(cur, {}).get("type") == "loop_end":
                continue
            t = self.nodes.get(cur, {}).get("type")
            if t == "loop_start":
                end = self.ends_of.get(cur)
                nxt, _ = self.next_of(end, "exec_out") if end else (None, "")
                frontier.append((nxt, d + 1))
                continue
            if t == "for_each":
                nxt, _ = self.next_of(cur, "exec_then")
                frontier.append((nxt, d + 1))
                continue
            for h in _exec_outs(self.pins(cur)):
                nxt, _ = self.next_of(cur, h)
                frontier.append((nxt, d + 1))
        return dist

    def if_(self, nid: str, outs: list, out: list, indent: str, stops: set,
            tail: str) -> tuple[str, str | None]:
        """Emit an if; returns (status, join node to continue from)."""
        n = self.nodes[nid]
        data = n.get("data") or {}
        yes, no = outs
        y_t, y_h = self.next_of(nid, yes)
        n_t, n_h = self.next_of(nid, no)
        ry, rn = self.reach(y_t, y_h, stops), self.reach(n_t, n_h, stops)
        common = [c for c in ry if c in rn and self.nodes.get(c, {}).get("type") != "loop_end"]
        join = min(common, key=lambda c: (ry[c] + rn[c], c)) if common else None
        if join is not None and join in stops:
            join_is_outer = True
        else:
            join_is_outer = False
        inner_stops = stops | ({join} if join else set())
        # with a join, a branch that dead-ends must say return (else it would
        # run on into the join)
        inner_tail = "return" if join else tail
        plain = (n.get("type") == "condition" and data.get("expression") == "value"
                 and set(data) <= {"expression"} and nid == f"if_{self.ifs + 1}")
        walrus: tuple[str, list[str]] | None = None
        negate = False
        if plain:
            self.ifs += 1
            vals = [e for e in self.data_in.get(nid, []) if e.get("targetHandle") == "data_value"]
            if len(vals) != 1:
                raise _Unstructured("condition value")
            test = ast.unparse(self.render_ref(vals[0]["source"], vals[0].get("sourceHandle", ""),
                                               out, indent, nid, "value"))
        else:  # ``if name := node(...):``, laid out once the line is known
            fn = "check" if n.get("type") == "condition" else n["type"]
            walrus = (f"{nid} := {fn}", self.call_args(nid, out, indent))
            test = ""
        body_y: list[str] = []
        body_n: list[str] = []
        sub = indent + "    "
        seen0 = set(self.visited)
        st_y = self.seq(y_t, y_h, body_y, sub, inner_stops, inner_tail)
        seen1 = set(self.visited)
        st_n = self.seq(n_t, n_h, body_n, sub, inner_stops, inner_tail)
        if self.phis:
            self.phi_sets(nid, [(body_y, seen1 - seen0, st_y),
                                (body_n, set(self.visited) - seen1, st_n)], sub)
        if not body_y and body_n:
            negate = True
            body_y, body_n, st_y, st_n = body_n, body_y, st_n, st_y
        if walrus is not None:
            head, args = walrus
            out.append(_call_line(f"{indent}if not ({head}" if negate else f"{indent}if {head}",
                                  args, indent, "):" if negate else ":"))
        else:
            if negate:
                test = test[4:] if plain and test.startswith("not ") else f"not {test}"
            out.append(f"{indent}if {test}:")
        out.extend(body_y or [f"{sub}pass"])
        if body_n and st_y == "term" and join is None:
            # the body leaves (break / continue / return): the rest follows unindented
            out.extend(_dedent(body_n))
        elif body_n:
            out.append(f"{indent}else:")
            out.extend(body_n)
        elif st_y != "term" and join is None and st_n == "dead" and tail == "return":
            # the empty branch dead-ends where that needs a return
            out.append(f"{indent}else:")
            out.append(f"{sub}return")
        if join is not None:
            if join_is_outer:
                return "stop", None
            return "stop", join
        statuses = {st_y, st_n}
        if "stop" in statuses:
            return "stop", None
        return ("term" if statuses == {"term"} else "dead"), None

    def loop(self, sid: str, out: list, indent: str) -> tuple[str | None, str]:
        n = self.nodes[sid]
        data = dict(n.get("data") or {})
        eid = self.ends_of.get(sid)
        if eid is None:
            raise _Unstructured("Loop Start without Loop End")
        vars_ = _loop_vars(n)
        if data.get("vars") != vars_:
            raise _Unstructured("loop vars not a clean list")
        for v in vars_:
            if v in self.nodes and self.nodes[v].get("type") != "expression":
                raise _Unstructured(f"loop variable {v} is also a node id")
            ins = [e for e in self.data_in.get(sid, []) if e.get("targetHandle") == f"data_init_{v}"]
            key = f"init_{v}"
            if len(ins) > 1:
                raise _Unstructured("init from several sources")
            if ins:
                if key in data:
                    raise _Unstructured("init wired and inline")
                val = ast.unparse(self.render_ref(ins[0]["source"], ins[0].get("sourceHandle", ""),
                                                  out, indent, sid, key))
                if val != v:
                    out.append(f"{indent}{v} = {val}")
            else:
                if key in data and data[key] is None:
                    raise _Unstructured("start value None stored")
                out.append(f"{indent}{v} = {_lit(data.pop(key, None), indent)}")
            data.pop(key, None)
        extra = {k: v for k, v in data.items() if k != "vars"}
        args = list(vars_)
        odd = {k: v for k, v in extra.items() if not k.isidentifier() or k in ("data", "end_label",
                                                                              "end_data")}
        args += [f"{k}={_lit(v, indent)}" for k, v in extra.items() if k not in odd]
        if odd:
            args.append(f"data={_lit(odd, indent)}")
        edata = dict(self.nodes[eid].get("data") or {})
        edata.pop("loop", None)
        if eid != f"{sid}_end":
            raise _Unstructured("loop end id")
        if set(edata) - {"label"}:
            args.append(f"end_data={_lit({k: v for k, v in edata.items() if k != 'label'}, indent)}")
        if "label" in edata:
            args.append(f"end_label={_lit(edata['label'], indent)}")
        if (eid, "exec_error") in self.exec_out or self.data_in.get(eid) is None and False:
            raise _Unstructured("loop end route")
        for e in self.data_in.get(eid, []):
            th = e.get("targetHandle", "")
            if not (th.startswith("data_next_") and th[10:] in vars_):
                raise _Unstructured(f"Loop End input {th}")
        out.append(_call_line(f"{indent}for {sid} in loop", args, indent, ":"))
        body: list[str] = []
        sub = indent + "    "
        L = {"start": sid, "end": eid, "vars": vars_}
        self.loop_stack.append(L)
        try:
            b_t, b_h = self.next_of(sid, "exec_body")
            self.seq(b_t, b_h, body, sub, set(), "return")
        finally:
            self.loop_stack.pop()
        if body and body[-1] == f"{sub}continue":
            body.pop()
        out.extend(body or [f"{sub}pass"])
        self.visited.add(eid)
        return self.next_of(eid, "exec_out")

    def each(self, nid: str, out: list, indent: str) -> tuple[str | None, str]:
        n = self.nodes[nid]
        args: list[str] = []
        data = dict(n.get("data") or {})
        arr = [e for e in self.data_in.get(nid, []) if e.get("targetHandle") == "data_array"]
        res = [e for e in self.data_in.get(nid, []) if e.get("targetHandle") == "data_result"]
        merged = self.phis.get((nid, "data_result")) if len(res) > 1 else None
        if len(arr) > 1 or (len(res) > 1 and merged is None) \
                or len(self.data_in.get(nid, [])) != len(arr) + len(res):
            raise _Unstructured("for each inputs")
        if arr:
            args.append(ast.unparse(self.render_ref(arr[0]["source"], arr[0].get("sourceHandle", ""),
                                                    out, indent, nid, "array")))
        for k, v in data.items():
            if not k.isidentifier() or k == "data":
                raise _Unstructured("for each data")
            args.append(f"{k}={_lit(v, indent)}")
        out.append(_call_line(f"{indent}for {nid} in each", args, indent, ":"))
        body: list[str] = []
        sub = indent + "    "
        b_t, b_h = self.next_of(nid, "exec_body")
        self.loop_stack.append({"start": nid, "end": "", "vars": []})
        try:
            self.seq(b_t, b_h, body, sub, set(), "end")
            if merged is not None:
                body.append(f"{sub}collect({merged[0]})")
            elif res:
                val = self.render_ref(res[0]["source"], res[0].get("sourceHandle", ""), body, sub,
                                      nid, "result")
                body.append(f"{sub}collect({ast.unparse(val)})")
        finally:
            self.loop_stack.pop()
        out.extend(body or [f"{sub}pass"])
        return self.next_of(nid, "exec_then")

    # -- module -------------------------------------------------------
    def module(self) -> str:
        starts = [n for n in self.nodes.values() if n.get("type") == "start"]
        if len(starts) != 1:
            raise _Unstructured("needs one Start")
        sid = starts[0]["id"]
        self.visited.add(sid)
        body: list[str] = []
        nxt, h = self.next_of(sid, "exec_out")
        self.seq(nxt, h, body, "    ", set(), "end")
        # variables nothing reads (yet): after the rest, before a final return
        tail: list[str] = []
        for n in self.nodes.values():
            if n["id"] not in self.visited and n.get("type") == "set_variable":
                self.emit_set(n["id"], tail, "    ")
        for n in self.nodes.values():
            if n["id"] not in self.visited and n.get("type") == "get_variable" \
                    and not self.consumers.get(n["id"]):
                self.emit_get(n["id"], tail, "    ")
        if tail:
            at = len(body) - 1 if body and body[-1].strip() == "return" else len(body)
            body[at:at] = tail
        for n in self.nodes.values():
            if n["id"] in self.visited:
                continue
            if n.get("type") == "expression" and self.consumers.get(n["id"]):
                continue
            raise _Unstructured(f"{n['id']} is not reached from Start")
        meta_args = [_lit(self.spec.get("id", "untitled"), "")]
        for k, v in self.spec.items():
            if k in ("id", "nodes", "edges", "description", "source"):
                continue
            if k == "name" and v == self.spec.get("id"):
                continue
            if not k.isidentifier() or k in ("start",):
                raise _Unstructured("odd meta")
            meta_args.append(f"{k}={_lit(v, '')}")
        desc = self.spec.get("description") or ""
        # a long one-line description reads better wrapped, as a constant
        long_desc = bool(desc) and "\n" not in desc and len(desc) > 88
        if long_desc:
            meta_args.append(f"description={self.lit(desc, '', 'DESCRIPTION')}")
        from acai.tasks.dsl import without_default_label

        sdata = without_default_label("start", starts[0].get("data") or {})
        if sdata:
            meta_args.append(f"start={_lit(sdata, '')}")
        lines = [_IMPORTS_MARK]
        if self.hints.doc is not None:  # the stored source's module docstring
            lines = [_docstring(self.hints.doc), "", _IMPORTS_MARK]
        for name, text in self.consts.items():
            lines += ["", f"{name} = {_text_literal(text, len(name) + 3)}"]
        lines += ["", ""]
        lines.append(_call_line("@workflow", meta_args, ""))
        lines.append(f"def {_fn_name(self.spec.get('id', 'workflow'))}({sid}):")
        if desc and not long_desc:
            lines.append(f"    {_docstring(desc)}")
        lines.extend(body or ["    pass"])
        # in code order (Start, then as the statements use them)
        order = [sid] + [nid for nid in re.findall(r"\b([A-Za-z_]\w*)\b", "\n".join(body))
                         if nid in self.nodes]
        order = list(dict.fromkeys(order + sorted(self.nodes)))
        layout = {nid: self.nodes[nid].get("position") for nid in order
                  if isinstance(self.nodes[nid].get("position"), dict)}
        if layout:
            lines += ["", "", "LAYOUT = {"]
            for nid, p in layout.items():
                lines.append(f"    {_lit(nid, '')}: ({_num(p.get('x', 0))}, {_num(p.get('y', 0))}),")
            lines.append("}")
        return _with_imports("\n".join(lines) + "\n")


_IMPORTS_MARK = "from acai.tasks.flow import __IMPORTS__"


def _with_imports(source: str) -> str:
    """*source* with the import line listing the flow names it calls."""
    import acai.tasks.flow as flow

    exported = set(flow.__all__)
    tree = ast.parse(source)
    used = sorted({n.func.id for n in ast.walk(tree)
                   if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                   and n.func.id in exported})
    line = f"from acai.tasks.flow import {', '.join(used)}"
    if len(line) > 100:
        line = "from acai.tasks.flow import (\n" + "".join(f"    {u},\n" for u in used) + ")"
    from acai.tasks.dsl import prefer_double_quotes

    return prefer_double_quotes(source.replace(_IMPORTS_MARK, line, 1))


def _loop_vars(node: dict) -> list[str]:
    from acai.tasks.nodes_flow import loop_vars
    return loop_vars(node.get("data") or {})


def _parse(text: str) -> ast.expr:
    return ast.parse(text, mode="eval").body


#: ids the editor makes (``n_<counter>_<time>``): no meaning, renamed in code
_AUTO_ID = re.compile(r"^n_\d+_[0-9a-z]{5,}$")
_RESERVED = {"LAYOUT", "IDS", "value", "start", "self"}


def _bad_name(nid: str) -> bool:
    return (not nid.isidentifier() or keyword.iskeyword(nid) or nid in SPECIAL
            or nid in SAFE_FUNCTIONS or nid in _RESERVED or nid.startswith("_")
            or registry.get(nid) is not None or bool(_AUTO_ID.match(nid))
            or nid in ("True", "False", "None") or nid in _BUILTINS)


_BUILTINS = frozenset(dir(__import__("builtins")))


def readable_names(spec: dict) -> dict[str, str]:
    """Code names for nodes whose id makes a poor (or no) Python name:
    ``{old id: new name}``.  Names come from the node's label, else its type;
    they never shadow a node function (``append = append(...)``) or a
    builtin, and are unique.  The Start node becomes ``start``."""
    nodes = spec.get("nodes") or []
    taken = {n["id"] for n in nodes if not _bad_name(n["id"])}
    out: dict[str, str] = {}
    for n in nodes:
        nid, ntype = n["id"], str(n.get("type") or "node")
        if ntype == "start":
            if nid != "start" and "start" not in taken:
                out[nid] = "start"
                taken.add("start")
            continue
        if not _bad_name(nid) or ntype in ("set_variable", "get_variable") and nid.isidentifier() \
                and not _AUTO_ID.match(nid) and not keyword.iskeyword(nid):
            continue
        nt = registry.get(ntype)
        label = str((n.get("data") or {}).get("label") or "")
        generic = not label or label == getattr(nt, "label", None)
        base = re.sub(r"[^0-9a-zA-Z]+", "_", ntype if generic else label).strip("_").lower()[:32]
        base = base or "node"
        if base == "output":
            base = "end"
        if base[0].isdigit():
            base = "n_" + base
        i = 0 if not _bad_name(base) else 1
        name = base if i == 0 else f"{base}_{i}"
        while name in taken or _bad_name(name):
            i += 1
            name = f"{base}_{i}"
        taken.add(name)
        out[nid] = name
    return out


def _num(v: Any) -> Any:
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


def _lit(value: Any, indent: str) -> str:
    from acai.tasks.dsl import _literal
    return _literal(value, len(indent) + 4)


def _text_literal(text: str, lead: int = 0) -> str:
    """A long text as source, after *lead* columns of its line: one line is
    a plain string, wrapped at spaces into adjacent strings (same text) when
    it does not fit in 100 columns; several lines are a triple-quoted block
    when that is exact."""
    if "\n" not in text:
        one = _lit(text, "")
        if lead + len(one) <= 100:
            return one
        if 4 + len(one) <= 100:  # on a line of its own, as ruff puts it
            return f"(\n    {one}\n)"
        pieces = _wrap_pieces(text, 76)
        if len(pieces) > 1:
            return "(\n" + "".join(f"    {_lit(p, '')}\n" for p in pieces) + ")"
        return one
    if '"""' not in text and "\\" not in text and not text.endswith('"') \
            and all(c == "\n" or c.isprintable() for c in text):
        return '"""' + text + '"""'
    return "(\n" + "".join(f"    {_lit(line, '')}\n" for line in text.splitlines(keepends=True)) + ")"


def _wrap_pieces(text: str, width: int) -> list[str]:
    """*text* cut after spaces into pieces of about *width* chars; joined
    back they are *text* exactly."""
    pieces: list[str] = []
    cur = ""
    for word in re.findall(r"\S+\s*|\s+", text):
        if cur and len(cur) + len(word.rstrip()) > width:
            pieces.append(cur)
            cur = ""
        cur += word
    if cur:
        pieces.append(cur)
    return pieces


def _docstring(text: str) -> str:
    if '"""' in text or text.endswith("\\") or text.endswith('"'):
        return repr(text)
    return '"""' + text + '"""'


def _fn_name(wf_id: str) -> str:
    name = re.sub(r"\W", "_", str(wf_id)).strip("_") or "workflow"
    if name[0].isdigit() or keyword.iskeyword(name):
        name = f"wf_{name}"
    return name


def _call_line(head: str, args: list[str], indent: str, tail: str = "") -> str:
    """``head(args)tail`` on one line when it fits in 100 columns, else one
    argument a line with a trailing comma (which ruff keeps as it is)."""
    one = f"{head}({', '.join(args)}){tail}"
    if len(one) <= 100 and "\n" not in one:
        return one
    pad = indent + "    "
    return head + "(\n" + "".join(f"{pad}{a},\n" for a in args) + indent + ")" + tail


def _dedent(lines: list[str]) -> list[str]:
    return [line[4:] if line.startswith("    ") else line for line in lines]


def _strip_positions(spec: dict, like: dict) -> dict:
    keep = {n["id"] for n in like.get("nodes") or [] if isinstance(n.get("position"), dict)}
    out = dict(spec)
    out["nodes"] = [{**n, "position": n.get("position") if n["id"] in keep else None}
                    for n in spec.get("nodes") or []]
    return out


def decompile(spec: dict) -> str | None:
    """Code-form source for *spec*, or ``None`` when it has no structured form.

    The result is compiled back and compared with *spec*: only code that
    gives the same graph is returned.  The docstring, constant names and
    comments of a stored ``spec["source"]`` are kept.
    """
    from acai.tasks.dsl import normalize_spec

    stored = spec.get("source") if isinstance(spec.get("source"), str) else ""
    hints = _hints(stored) if stored and is_code_form(stored) else _Hints()
    names = readable_names(spec)
    try:
        d = _Decompiler(rename_nodes(spec, names))
        d.hints = hints
        source = d.module()
    except (_Unstructured, KeyError, ValueError, SyntaxError):
        return None
    if names:
        source += "\n\n# node ids in the graph (the editor's), by name in this code\nIDS = {\n" + "".join(
            f"    {_lit(new, '')}: {_lit(old, '')},\n" for old, new in names.items()) + "}\n"
    a = normalize_spec(_strip_positions(spec, spec))

    def same(code: str) -> bool:
        try:
            back = compile_code(code)
        except CodeError:
            return False
        return normalize_spec(_strip_positions(back, spec)) == a

    if not same(source):
        return None
    try:
        commented = _apply_comments(source, hints)
    except (SyntaxError, IndexError, ValueError):
        return source
    return commented if commented != source and same(commented) else source


# ----------------------------------------------------------------------
# Keeping what the code says beyond the graph
# ----------------------------------------------------------------------
#
# A spec made from code keeps that code in ``spec["source"]``.  Exporting it
# again gives the stored text as is while it still compiles to the graph
# (with only node positions changed, its LAYOUT is rewritten).  After the
# graph was edited, the code is regenerated but keeps the stored module
# docstring, constant names and comments (attached to the statement they
# precede or end, by node id / loop / test).

def _stmt_key(s: ast.stmt, parent: str) -> str:
    if isinstance(s, ast.FunctionDef):
        return "def"
    if isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name):
        name = s.targets[0].id
        if parent == "module":
            return f"const:{name}"
        if isinstance(s.value, (ast.Name, ast.Attribute)):
            return f"{name}={ast.unparse(s.value)}"
        return name
    if isinstance(s, ast.For):
        return f"for:{ast.unparse(s.target)}"
    if isinstance(s, ast.If):
        test = s.test.operand if isinstance(s.test, ast.UnaryOp) and isinstance(s.test.op, ast.Not) \
            else s.test
        if isinstance(test, ast.NamedExpr):
            return f"if:{test.target.id}"
        return f"if:{ast.unparse(s.test)}"
    if isinstance(s, (ast.Break, ast.Continue, ast.Return, ast.Pass)):
        return f"{type(s).__name__.lower()}@{parent}"
    return ast.unparse(s)


def _statements(tree: ast.Module) -> list[tuple[str, ast.stmt]]:
    """Every statement with a key that survives regeneration (``key#n`` for repeats)."""
    out: list[tuple[str, ast.stmt]] = []
    seen: dict[str, int] = {}

    def walk(stmts: list, parent: str) -> None:
        for s in stmts:
            key = _stmt_key(s, parent)
            n = seen.get(key, 0)
            seen[key] = n + 1
            out.append((f"{key}#{n}", s))
            if isinstance(s, ast.FunctionDef):
                walk(s.body, "def")
            elif isinstance(s, (ast.For, ast.If)):
                walk(s.body, key)
                walk(s.orelse, key + ":else")

    walk(tree.body, "module")
    return out


def _first_line(s: ast.stmt) -> int:
    if isinstance(s, ast.FunctionDef) and s.decorator_list:
        return min(d.lineno for d in s.decorator_list)
    return s.lineno


def _comment_line(s: ast.stmt) -> int:
    """The line a same-line comment of *s* sits on."""
    if isinstance(s, (ast.For, ast.If, ast.FunctionDef)):
        return s.lineno
    return s.end_lineno or s.lineno


@dataclass
class _Hints:
    doc: str | None = None
    consts: dict = field(default_factory=dict)     # text -> name
    above: dict = field(default_factory=dict)      # key -> [comment lines]
    trailing: dict = field(default_factory=dict)   # key -> comment


def _hints(source: str) -> _Hints:
    import io
    import tokenize

    hints = _Hints()
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return hints
    hints.doc = ast.get_docstring(tree, clean=False)
    for s in tree.body:
        if isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name) \
                and s.targets[0].id != "LAYOUT":
            try:
                value = _Compiler().literal(s.value)
            except CodeError:
                continue
            if isinstance(value, str):
                hints.consts.setdefault(value, s.targets[0].id)
    comments: dict[int, tuple[str, bool]] = {}
    lines = source.splitlines()
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type == tokenize.COMMENT:
                row, col = tok.start
                full = not lines[row - 1][:col].strip()
                comments[row] = (tok.string, full)
    except (tokenize.TokenError, IndentationError):
        return hints
    for key, s in _statements(tree):
        first = _first_line(s)
        block: list[str] = []
        row = first - 1
        while row in comments and comments[row][1]:
            block.insert(0, comments[row][0])
            row -= 1
        if block:
            hints.above[key] = block
        c = comments.get(_comment_line(s))
        if c and not c[1]:
            hints.trailing[key] = c[0]
    return hints


def _apply_comments(code: str, hints: _Hints) -> str:
    if not hints.above and not hints.trailing:
        return code
    tree = ast.parse(code)
    lines = code.splitlines()
    inserts: list[tuple[int, list[str]]] = []
    for key, s in _statements(tree):
        if key in hints.trailing:
            row = _comment_line(s) - 1
            lines[row] = f"{lines[row]}  {hints.trailing[key]}"
        if key in hints.above:
            first = _first_line(s) - 1
            indent = re.match(r"\s*", lines[first]).group(0)
            inserts.append((first, [indent + c for c in hints.above[key]]))
    for row, block in sorted(inserts, reverse=True):
        lines[row:row] = block
    return "\n".join(lines) + "\n"


def _with_layout(source: str, spec: dict) -> str:
    """*source* with its LAYOUT replaced by the positions in *spec*."""
    tree = ast.parse(source)
    lines = source.splitlines()
    code_name: dict[str, str] = {}  # graph id -> name in the code (IDS)
    for s in tree.body:
        if isinstance(s, ast.Assign) and len(s.targets) == 1 \
                and isinstance(s.targets[0], ast.Name) and s.targets[0].id == "IDS":
            try:
                code_name = {v: k for k, v in ast.literal_eval(s.value).items()}
            except (ValueError, SyntaxError, AttributeError):
                code_name = {}
    for s in tree.body:
        if isinstance(s, ast.Assign) and len(s.targets) == 1 \
                and isinstance(s.targets[0], ast.Name) and s.targets[0].id == "LAYOUT":
            del lines[s.lineno - 1:s.end_lineno]
            break
    while lines and not lines[-1].strip():
        lines.pop()
    layout = [(code_name.get(n["id"], n["id"]), n["position"]) for n in spec.get("nodes") or []
              if isinstance(n.get("position"), dict)]
    if layout:
        lines += ["", "", "LAYOUT = {"]
        lines += [f"    {_lit(nid, '')}: ({_num(p.get('x', 0))}, {_num(p.get('y', 0))})," for nid, p in layout]
        lines.append("}")
    return "\n".join(lines) + "\n"


def from_stored_source(spec: dict) -> str | None:
    """The spec's stored source when it still describes the graph (LAYOUT
    refreshed when only positions moved), else ``None``."""
    from acai.tasks.dsl import DSLError, normalize_spec, parse_python

    source = spec.get("source")
    if not isinstance(source, str) or not source.strip():
        return None
    def parse(code: str) -> dict:
        # edge ids from the graph; positions only from the code itself, so the
        # text stands on its own
        return reuse_base(parse_python(code), spec)

    try:
        back = parse(source)
    except (DSLError, SyntaxError, ValueError):
        return None
    if normalize_spec(back) == normalize_spec(spec):
        return source
    unplaced = lambda s: normalize_spec({**s, "nodes": [{**n, "position": None}  # noqa: E731
                                                         for n in s.get("nodes") or []]})
    if unplaced(back) != unplaced(spec) or not is_code_form(source):
        return None
    try:
        moved = _with_layout(source, spec)
        if normalize_spec(parse(moved)) == normalize_spec(spec):
            return moved
    except (DSLError, SyntaxError, ValueError):
        pass
    return None


def reuse_base(spec: dict, base: dict | None, laid_out: set | None = None) -> dict:
    """Keep *base*'s edge ids for the same edges, and its node positions for
    nodes the code does not place (*laid_out*: ids that LAYOUT placed)."""
    if not isinstance(base, dict):
        return spec
    ids = {}
    for e in base.get("edges") or []:
        key = (e.get("source"), e.get("sourceHandle"), e.get("target"), e.get("targetHandle"),
               e.get("type"))
        ids.setdefault(key, e.get("id"))
    taken: set = set()
    for e in spec.get("edges") or []:
        key = (e.get("source"), e.get("sourceHandle"), e.get("target"), e.get("targetHandle"),
               e.get("type"))
        old = ids.get(key)
        if old and old not in taken:
            e["id"] = old
        taken.add(e["id"])
    if laid_out is not None:
        pos = {n.get("id"): n.get("position") for n in base.get("nodes") or []
               if isinstance(n.get("position"), dict)}
        for n in spec.get("nodes") or []:
            if n["id"] not in laid_out and n["id"] in pos:
                n["position"] = dict(pos[n["id"]])
    return spec
