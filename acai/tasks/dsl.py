"""Workflows as Python: a builder DSL and the conversion graph ↔ code.

A workflow can be written as code and opened as a graph, or drawn as a graph
and exported as code; both directions give the same ``definition.json``.

Writing one::

    from acai.tasks.dsl import Workflow

    wf = Workflow("plan-code", name="Plan → Code")
    start = wf.start("start")
    ctx = wf.append("ctx", list=start.history, item=start.message)
    plan = wf.simple_agent("plan", agent="default", context=ctx.list,
                           prompt_template="Plan: {{context}}")
    end = wf.output("end")
    start >> ctx >> plan >> end

* ``wf.<node_type>(id, **kwargs)`` adds a node (``wf.node(type, id, ...)``
  for any type).  A keyword naming one of the node's input pins and given
  an output (``other.pin``) becomes a data edge; any other keyword is node
  data (``label``, ``prompt_template``, inline pin values, the run settings
  ``on_error`` / ``retries`` / ...).  ``pos=(x, y)`` places it in the editor;
  ``data={...}`` adds data whose keys are not Python names or clash.
* ``node.<pin>`` is one of its outputs, named by pin id without ``data_``
  (``ctx.list``, ``tools.messages_out``); exec outputs keep their id
  (``cond.exec_true``, ``loop.exec_body``).  ``node.pin("id")`` takes a raw
  handle id.
* ``a >> b`` wires ``a``'s ``exec_out`` to ``b``; ``a.exec_true >> b`` wires
  another exec output.  ``>>`` returns its right side, so chains read left to
  right.
* ``b.wire(pin=a.out)`` adds data edges after the fact (loop back-edges).
* ``wf.to_spec()`` gives the workflow JSON.

Converting:

* :func:`to_python` turns a spec into code in this style (ids, positions and
  data kept, so the round trip is lossless).
* :func:`parse_python` turns such code back into a spec **without running
  it**: an AST interpreter that only accepts DSL statements (assignments,
  ``>>`` chains, ``wire``/``connect`` calls, literal values).  The REST API
  and the editor use this.
* :func:`exec_python` runs the code as real Python (loops, helpers, imports)
  and returns the workflow it built; for trusted files only (the CLI).
"""

from __future__ import annotations

import ast
import json
import keyword
import os
import re
from typing import Any

from acai.tasks import nodes as registry
from acai.tasks.nodes import Pin, node_pins

__all__ = ["Workflow", "Node", "Out", "DSLError", "to_python", "parse_python",
           "exec_python", "normalize_spec"]

#: Spec keys written as ``Workflow(...)`` arguments.
_META_KEYS = ("name", "description", "max_steps")


class DSLError(ValueError):
    """A workflow program that does not describe a valid graph."""

    def __init__(self, message: str, lineno: int | None = None):
        self.lineno = lineno
        super().__init__(f"line {lineno}: {message}" if lineno else message)


# ----------------------------------------------------------------------
# Builder
# ----------------------------------------------------------------------

class Out:
    """An output pin of a node (data or exec)."""

    __slots__ = ("node", "handle", "kind")

    def __init__(self, node: "Node", handle: str, kind: str):
        self.node, self.handle, self.kind = node, handle, kind

    def __rshift__(self, other: Any) -> Any:
        if self.kind != "exec":
            raise DSLError(f"{self!r} is a data output: wire it with a keyword "
                           "(node(pin=...)) or .wire(), not >>")
        target, handle = _exec_target(other)
        self.node._wf._edge(self.node.node_id, self.handle, target.node_id, handle, "exec")
        return other

    def __repr__(self) -> str:
        return f"{self.node.node_id}.{_attr_of(self.handle)}"


class In:
    """An input pin, from ``node.pin("exec_x")`` on the right of ``>>``."""

    __slots__ = ("node", "handle")

    def __init__(self, node: "Node", handle: str):
        self.node, self.handle = node, handle


def _exec_target(other: Any) -> tuple["Node", str]:
    if isinstance(other, Node):
        return other, "exec_in"
    if isinstance(other, In):
        return other.node, other.handle
    if isinstance(other, Out) and other.handle.startswith("exec_"):
        # ``a >> b.pin("exec_in")`` style written as an Out by mistake
        return other.node, other.handle
    raise DSLError(f"cannot wire an exec edge to {other!r}")


class Node:
    """A node of a :class:`Workflow` (made by ``wf.<type>(...)``)."""

    def __init__(self, wf: "Workflow", node_id: str, node_type: str, data: dict,
                 position: dict | None):
        self._wf = wf
        self.node_id = node_id
        self.node_type = node_type
        self.data = data
        self.position = position

    # -- pins -----------------------------------------------------------
    def _pins(self) -> list[Pin]:
        nt = registry.get(self.node_type)
        if nt is None:
            return []
        data = {**self.data, "_node_id": self.node_id}
        return node_pins(nt, data, self._wf._spec_for_pins())

    def _open_pins(self) -> bool:
        """True when the type has config-dependent pins we cannot list
        offline (tool parameters, reply fields): any handle is accepted."""
        nt = registry.get(self.node_type)
        if nt is None:
            return True
        return type(nt).dynamic_pins.__func__ is not registry.NodeType.dynamic_pins.__func__

    def _find(self, name: str, side: str) -> Pin | None:
        for p in self._pins():
            if p.side != side:
                continue
            if p.id == name or (p.kind == "data" and p.id == f"data_{name}"):
                return p
        return None

    def pin(self, name: str) -> Out | In:
        """A pin by handle id (``data_x`` / ``exec_x``) or short name."""
        p = self._find(name, "right")
        if p is not None:
            return Out(self, p.id, p.kind)
        p = self._find(name, "left")
        if p is not None:
            return In(self, p.id)
        if self._open_pins():
            handle = name if name.startswith(("data_", "exec_")) else f"data_{name}"
            return Out(self, handle, "exec" if handle.startswith("exec_") else "data")
        raise DSLError(f"{self.node_type} node {self.node_id!r} has no pin {name!r}; "
                       f"outputs: {self._names('right')}")

    def _names(self, side: str) -> list[str]:
        return [_attr_of(p.id) for p in self._pins() if p.side == side]

    def __getattr__(self, name: str) -> Out:
        if name.startswith("_"):
            raise AttributeError(name)
        p = self._find(name, "right")
        if p is not None:
            return Out(self, p.id, p.kind)
        if self._open_pins():
            return self.pin(name)  # type: ignore[return-value]
        raise AttributeError(f"{self.node_type} node {self.node_id!r} has no output "
                             f"{name!r}; outputs: {self._names('right')}")

    # -- wiring ---------------------------------------------------------
    def wire(self, **inputs: Any) -> "Node":
        """Wire data inputs: ``node.wire(pin=other.output, ...)``."""
        for key, value in inputs.items():
            self._wf._wire_input(self, key, value)
        return self

    def __rshift__(self, other: Any) -> Any:
        target, handle = _exec_target(other)
        self._wf._edge(self.node_id, "exec_out", target.node_id, handle, "exec")
        return other

    def __repr__(self) -> str:
        return f"<{self.node_type} {self.node_id}>"


class Workflow:
    """A workflow being built; ``wf.<node_type>(id, ...)`` adds nodes."""

    def __init__(self, id: str = "untitled", *, name: str | None = None,
                 description: str = "", max_steps: int | None = None, **extra: Any):
        self.id = id
        self.meta: dict[str, Any] = {"name": name if name is not None else id,
                                     "description": description}
        if max_steps is not None:
            self.meta["max_steps"] = max_steps
        self.meta.update(extra)
        self.nodes: dict[str, Node] = {}
        self.edges: list[dict] = []
        self._auto = 0

    # -- nodes ----------------------------------------------------------
    def node(self, node_type: str, id: str | None = None, *, pos: Any = None,
             data: dict | None = None, **kwargs: Any) -> Node:
        if registry.get(node_type) is None and node_type not in _EXECUTOR_TYPES:
            raise DSLError(f"unknown node type {node_type!r}")
        node_id = id or self._new_id(node_type)
        if node_id in self.nodes:
            raise DSLError(f"duplicate node id {node_id!r}")
        node = Node(self, node_id, node_type, dict(data or {}), _position(pos))
        self.nodes[node_id] = node
        for key, value in kwargs.items():
            if isinstance(value, (Out, Node)):
                self._wire_input(node, key, value)
            else:
                node.data[key] = _plain(value, f"{node_id}.{key}")
        return node

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)
        if registry.get(name) is None:
            raise AttributeError(f"no node type {name!r}")

        def make(id: str | None = None, **kwargs: Any) -> Node:
            return self.node(name, id, **kwargs)

        make.__name__ = name
        return make

    def _new_id(self, node_type: str) -> str:
        while True:
            self._auto += 1
            node_id = f"{node_type}_{self._auto}"
            if node_id not in self.nodes:
                return node_id

    # -- edges ----------------------------------------------------------
    def connect(self, source: Out, target: Node | In, pin: str | None = None) -> None:
        """``wf.connect(a.out, b, "in")`` (data) or ``wf.connect(a.exec_x, b)`` (exec)."""
        if source.kind == "exec":
            source >> target
            return
        if pin is None:
            if not isinstance(target, In):
                raise DSLError("connect(data_output, node) needs the input pin name")
            self._edge(source.node.node_id, source.handle, target.node.node_id,
                       target.handle, "data")
            return
        node = target.node if isinstance(target, In) else target
        self._wire_input(node, pin, source)

    def _wire_input(self, node: Node, key: str, value: Any) -> None:
        if isinstance(value, Node):
            raise DSLError(f"{node.node_id}.{key}: give an output pin "
                           f"({value.node_id}.<pin>), not the node")
        if not isinstance(value, Out) or value.kind != "data":
            raise DSLError(f"{node.node_id}.{key}: expected a data output, got {value!r}")
        p = node._find(key, "left")
        if p is None:
            if not node._open_pins():
                raise DSLError(f"{node.node_type} node {node.node_id!r} has no input "
                               f"{key!r}; inputs: {node._names('left')}")
            handle = key if key.startswith("data_") else f"data_{key}"
        else:
            handle = p.id
        self._edge(value.node.node_id, value.handle, node.node_id, handle, "data")

    def _edge(self, source: str, sh: str, target: str, th: str, kind: str) -> None:
        self.edges.append({"id": _edge_id(source, sh, target, th), "source": source,
                           "target": target, "sourceHandle": sh, "targetHandle": th,
                           "type": kind})

    def _spec_for_pins(self) -> dict:
        return {"nodes": [{"id": n.node_id, "type": n.node_type, "data": n.data}
                          for n in self.nodes.values()],
                "edges": self.edges}

    # -- output ---------------------------------------------------------
    def to_spec(self) -> dict:
        """The workflow JSON (``definition.json``)."""
        _auto_layout(self)
        spec: dict[str, Any] = {"id": self.id}
        spec.update(self.meta)
        spec["nodes"] = [{"id": n.node_id, "type": n.node_type, "position": n.position,
                          "data": n.data} for n in self.nodes.values()]
        seen: set[str] = set()
        edges = []
        for e in self.edges:
            e = dict(e)
            base, i = e["id"], 1
            while e["id"] in seen:
                i += 1
                e["id"] = f"{base}-{i}"
            seen.add(e["id"])
            edges.append(e)
        spec["edges"] = edges
        return spec

    def to_python(self) -> str:
        return to_python(self.to_spec())


#: Node types run by the executor that may not be registered in old builds.
_EXECUTOR_TYPES = {"for_each", "parallel", "parallel_for_each"}


def _edge_id(source: str, sh: str, target: str, th: str) -> str:
    return f"e-{source}.{sh}-{target}.{th}"


def _position(pos: Any) -> dict | None:
    if pos is None:
        return None
    if isinstance(pos, dict):
        return {"x": pos.get("x", 0), "y": pos.get("y", 0)}
    x, y = pos
    return {"x": x, "y": y}


def _plain(value: Any, where: str) -> Any:
    if isinstance(value, tuple):
        value = list(value)
    try:
        json.dumps(value)
    except (TypeError, ValueError) as exc:
        raise DSLError(f"{where}: node data must be JSON values ({exc})") from None
    return value


def _attr_of(handle: str) -> str:
    return handle.removeprefix("data_") if handle.startswith("data_") else handle


def _auto_layout(wf: Workflow) -> None:
    """Positions for nodes written without ``pos``: columns by exec depth."""
    missing = [n for n in wf.nodes.values() if n.position is None]
    if not missing:
        return
    depth: dict[str, int] = {}
    starts = [n.node_id for n in wf.nodes.values() if n.node_type == "start"] or \
        [next(iter(wf.nodes))]
    frontier = list(starts)
    for s in starts:
        depth[s] = 0
    while frontier:
        nxt = []
        for nid in frontier:
            for e in wf.edges:
                if e["source"] == nid and e["target"] not in depth:
                    depth[e["target"]] = depth[nid] + 1
                    nxt.append(e["target"])
        frontier = nxt
    rows: dict[int, int] = {}
    for n in wf.nodes.values():
        col = depth.get(n.node_id, max(depth.values(), default=0) + 1)
        row = rows.get(col, 0)
        rows[col] = row + 1
        if n.position is None:
            n.position = {"x": 50 + 260 * col, "y": 100 + 160 * row}


# ----------------------------------------------------------------------
# Graph → code
# ----------------------------------------------------------------------

_RESERVED = {"wf", "Workflow"} | set(dir(Workflow)) | set(keyword.kwlist) | {
    "True", "False", "None", "print", "id", "type", "list", "dict", "str", "int"}


def _var_names(nodes: list[dict]) -> dict[str, str]:
    from acai.tasks.flow_dsl import readable_names

    nicer = readable_names({"nodes": nodes})
    names: dict[str, str] = {}
    used: set[str] = set()
    for n in nodes:
        base = nicer.get(n["id"]) or re.sub(r"\W", "_", str(n["id"])).strip("_") or "node"
        if base[0].isdigit():
            base = f"n_{base}"
        if base in _RESERVED or keyword.iskeyword(base):
            base = f"{base}_"
        name, i = base, 1
        while name in used:
            i += 1
            name = f"{base}_{i}"
        used.add(name)
        names[n["id"]] = name
    return names


def _literal(value: Any, indent: int) -> str:
    """Python source for a JSON value (multi-line strings split per line)."""
    if isinstance(value, str) and "\n" in value and len(value) > 60:
        pad = " " * (indent + 1)
        parts = value.splitlines(keepends=True)
        return "(" + f"\n{pad}".join(_str_repr(p) for p in parts) + ")"
    if isinstance(value, str):
        return _str_repr(value)
    if isinstance(value, (list, dict)):
        return _container_repr(value)
    return repr(value)


def _str_repr(text: str) -> str:
    """repr() with double quotes when the text has none."""
    r = repr(text)
    if r.startswith("'") and '"' not in text:
        r = '"' + r[1:-1].replace("\\'", "'") + '"'
    return r


def prefer_double_quotes(source: str) -> str:
    """*source* with its plain single-quoted strings in double quotes, as
    ruff writes them (``ast.unparse`` always picks single quotes)."""
    import io
    import tokenize

    lines = source.splitlines(keepends=True)
    edits: list[tuple[int, int, int, str]] = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            text = tok.string
            if (tok.type != tokenize.STRING or not text.startswith("'")
                    or text.startswith("'''") or tok.start[0] != tok.end[0]):
                continue
            value = ast.literal_eval(text)
            if isinstance(value, str) and '"' not in value:
                edits.append((tok.start[0], tok.start[1], tok.end[1], _str_repr(value)))
    except (tokenize.TokenError, SyntaxError, ValueError):
        return source
    for row, start, end, new in reversed(edits):
        line = lines[row - 1]
        lines[row - 1] = line[:start] + new + line[end:]
    return "".join(lines)


def _container_repr(value: Any) -> str:
    if isinstance(value, list):
        return "[" + ", ".join(_literal(v, 0) for v in value) + "]"
    return "{" + ", ".join(f"{_str_repr(str(k))}: {_literal(v, 0)}" for k, v in value.items()) + "}"


def _num(v: Any) -> Any:
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


def _exec_order(spec: dict) -> list[dict]:
    """Nodes in the order the code lists them: depth-first along exec edges
    from Start, then the rest by position."""
    nodes = spec.get("nodes") or []
    by_id = {n["id"]: n for n in nodes}
    out_edges: dict[str, list[dict]] = {}
    for e in spec.get("edges") or []:
        if e.get("type") == "exec":
            out_edges.setdefault(e["source"], []).append(e)
    order: list[str] = []
    seen: set[str] = set()

    def visit(nid: str) -> None:
        stack = [nid]
        while stack:
            cur = stack.pop()
            if cur in seen or cur not in by_id:
                continue
            seen.add(cur)
            order.append(cur)
            for e in reversed(out_edges.get(cur, [])):
                stack.append(e["target"])

    for n in nodes:
        if n.get("type") == "start":
            visit(n["id"])
    rest = sorted((n for n in nodes if n["id"] not in seen),
                  key=lambda n: ((n.get("position") or {}).get("x", 0),
                                 (n.get("position") or {}).get("y", 0)))
    for n in rest:
        visit(n["id"])
    return [by_id[i] for i in order]


def to_python(spec: dict, style: str = "auto") -> str:
    """Python source for a workflow spec.

    *style* ``code`` / ``auto`` (default) writes the code form
    (:mod:`acai.tasks.flow_dsl`) when the graph has one; ``builder`` (and
    ``auto`` for graphs that have none) writes the builder form.
    """
    from acai.tasks.flow_dsl import decompile, from_stored_source, is_code_form

    stored = from_stored_source(spec)
    if stored is not None and (style == "auto" or (style == "code") == is_code_form(stored)):
        return stored  # the code the graph was made from, as written
    if style in ("auto", "code"):
        source = decompile(spec)
        if source is not None:
            return format_source(source, spec)
        if style == "code":
            raise DSLError("this graph has no code form (Parallel nodes, or exec edges "
                           "that jump back); use the builder form")
    return format_source(to_builder_python(spec), spec)


def _ruff_command() -> list[str] | None:
    import importlib.util
    import shutil
    import sys

    if os.environ.get("ACAI_DSL_RUFF", "1") in ("0", "false", "no", "off"):
        return None
    exe = shutil.which("ruff")
    if exe:
        return [exe]
    if importlib.util.find_spec("ruff") is not None:
        return [sys.executable, "-m", "ruff"]
    return None


def format_source(source: str, spec: dict | None = None) -> str:
    """*source* through ``ruff format`` (line length 100) when ruff is
    installed (``ACAI_DSL_RUFF=0`` turns it off).  The formatted text is
    kept only if it still gives the same graph as *spec*."""
    import subprocess

    cmd = _ruff_command()
    if cmd is None:
        return source
    try:
        res = subprocess.run([*cmd, "format", "--line-length", "100", "--quiet", "-"],
                             input=source, capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return source
    out = res.stdout
    if res.returncode != 0 or not out.strip() or out == source:
        return source
    if spec is not None:
        try:
            if normalize_spec(parse_python(out)) != normalize_spec(parse_python(source)):
                return source
        except (DSLError, SyntaxError, ValueError):
            return source
    return out


def to_builder_python(spec: dict) -> str:
    """Python (builder DSL) source for a workflow spec."""
    nodes = _exec_order(spec)
    names = _var_names(nodes)
    edges = list(spec.get("edges") or [])
    lines = ["from acai.tasks.dsl import Workflow", ""]
    consts: dict[str, str] = {}

    def lit(value: Any, hint: str, key: str = "") -> str:
        """A literal; a multi-line text, or one too long for its argument
        line (``    key=value,``), becomes a module constant."""
        if not (isinstance(value, str)
                and ("\n" in value or len(_literal(value, 4)) + len(key) + 6 > 100)):
            return _literal(value, 4)
        for name, text in consts.items():
            if text == value:
                return name
        base = re.sub(r"\W", "_", hint).upper().strip("_") or "TEXT"
        name, i = base, 1
        while name in consts or name in names.values() or name in ("Workflow", "wf"):
            i += 1
            name = f"{base}_{i}"
        consts[name] = value
        return name

    meta_args = [_str_repr(str(spec.get("id", "untitled")))]
    for k in _META_KEYS:
        if k in spec:
            meta_args.append(f"{k}={lit(spec[k], k, k)}")
    for k, v in spec.items():
        if k not in ("id", "nodes", "edges", *_META_KEYS):
            meta_args.append(f"{k}={_literal(v, 4)}" if k.isidentifier()
                             and not keyword.iskeyword(k) else f"**{{{k!r}: {_literal(v, 4)}}}")
    lines.append(_call("wf = Workflow", meta_args, 0))
    lines.append("")

    defined: set[str] = set()
    pending_data: list[dict] = []
    data_in: dict[str, list[dict]] = {}
    for e in edges:
        if e.get("type") == "data":
            data_in.setdefault(e["target"], []).append(e)

    for n in nodes:
        var = names[n["id"]]
        ntype = n.get("type", "")
        args: list[str] = [_str_repr(str(n["id"]))]
        data = dict(n.get("data") or {})
        wired_keys: set[str] = set()
        kw_inline: list[str] = []
        for e in data_in.get(n["id"], []):
            src = e["source"]
            key = _attr_of(e.get("targetHandle", ""))
            ok_key = (key.isidentifier() and not keyword.iskeyword(key)
                      and key not in ("pos", "data", "id") and key not in wired_keys)
            if src in defined and src in names and ok_key and _out_attr_ok(e):
                kw_inline.append(f"{key}={names[src]}.{_attr_of(e['sourceHandle'])}")
                wired_keys.add(key)
            else:
                pending_data.append(e)
        extra: dict[str, Any] = {}
        data = without_default_label(ntype, data)
        if "label" in data:  # the label reads best last
            data = {**{k: v for k, v in data.items() if k != "label"}, "label": data["label"]}
        settings: list[str] = []
        for key, value in data.items():
            if (key.isidentifier() and not keyword.iskeyword(key)
                    and key not in ("pos", "data", "id") and key not in wired_keys):
                settings.append(f"{key}={lit(value, f'{var}_{key}', key)}")
            else:
                extra[key] = value
        args.extend(kw_inline)  # what feeds it, then how it is set up, then its label
        args.extend(settings)
        if extra:
            args.append(f"data={_literal(extra, 4)}")
        pos = n.get("position")
        if isinstance(pos, dict):
            args.append(f"pos=({_num(pos.get('x', 0))!r}, {_num(pos.get('y', 0))!r})")
        if ntype.isidentifier() and not keyword.iskeyword(ntype) and not hasattr(Workflow, ntype) \
                and not ntype.startswith("_"):
            head = f"{var} = wf.{ntype}"
        else:
            head = f"{var} = wf.node"
            args.insert(0, _str_repr(ntype))
        lines.append(_call(head, args, 0))
        defined.add(n["id"])

    # data edges to nodes defined later (loop back-edges) or odd pin names
    if pending_data:
        lines.append("")
        for e in pending_data:
            src, tgt = names.get(e["source"]), names.get(e["target"])
            if src is None or tgt is None:
                continue
            key = _attr_of(e.get("targetHandle", ""))
            out = (f"{src}.{_attr_of(e['sourceHandle'])}" if _out_attr_ok(e)
                   else f"{src}.pin({_str_repr(e['sourceHandle'])})")
            if key.isidentifier() and not keyword.iskeyword(key):
                lines.append(f"{tgt}.wire({key}={out})")
            else:
                lines.append(f"wf.connect({out}, {tgt}.pin({_str_repr(e['targetHandle'])}))")

    # exec edges, as chains
    exec_edges = [e for e in edges if e.get("type") == "exec"]
    if exec_edges:
        lines.append("")
        lines.extend(_exec_chains(nodes, exec_edges, names))
    if consts:
        from acai.tasks.flow_dsl import _text_literal

        block = []
        for name, text in consts.items():
            block += [f"{name} = {_text_literal(text, len(name) + 3)}", ""]
        lines[2:2] = block
    return prefer_double_quotes("\n".join(lines) + "\n")


def _out_attr_ok(e: dict) -> bool:
    attr = _attr_of(e.get("sourceHandle", ""))
    return attr.isidentifier() and not keyword.iskeyword(attr) and not attr.startswith("_") \
        and attr not in ("pin", "wire", "data", "position", "node_id", "node_type")


def _exec_chains(nodes: list[dict], exec_edges: list[dict], names: dict) -> list[str]:
    order = {n["id"]: i for i, n in enumerate(nodes)}
    remaining = list(exec_edges)
    lines: list[str] = []

    def side(e: dict) -> str:
        sh = e.get("sourceHandle", "exec_out")
        src = names[e["source"]]
        return src if sh == "exec_out" else (
            f"{src}.{sh}" if sh.isidentifier() else f"{src}.pin({_str_repr(sh)})")

    def target(e: dict) -> str:
        th = e.get("targetHandle", "exec_in")
        tgt = names[e["target"]]
        return tgt if th == "exec_in" else f"{tgt}.pin({_str_repr(th)})"

    remaining.sort(key=lambda e: order.get(e["source"], 1e9))  # stable: keeps handle order
    used = [False] * len(remaining)
    for i, e in enumerate(remaining):
        if used[i] or e["source"] not in names or e["target"] not in names:
            continue
        used[i] = True
        chain = [side(e), target(e)]
        cur = e
        # extend while the target continues with one plain exec_out edge and
        # nobody else enters it with a plain edge
        while cur.get("targetHandle", "exec_in") == "exec_in":
            nxt = [j for j, f in enumerate(remaining)
                   if not used[j] and f["source"] == cur["target"]
                   and f.get("sourceHandle", "exec_out") == "exec_out"
                   and f["target"] in names]
            if len(nxt) != 1:
                break
            f = remaining[nxt[0]]
            used[nxt[0]] = True
            chain.append(target(f))
            cur = f
        one = " >> ".join(chain)
        # a long chain: one step a line, in parentheses, as ruff lays it out
        lines.append(one if len(one) <= 100
                     else "(\n    " + "\n    >> ".join(chain) + "\n)")
    return lines


def _call(head: str, args: list[str], indent: int) -> str:
    one = f"{head}({', '.join(args)})"
    if len(one) <= 96 and "\n" not in one:
        return one
    pad = " " * (indent + 4)
    body = ",\n".join(f"{pad}{a}" for a in args)
    return f"{head}(\n{body},\n{' ' * indent})"


# ----------------------------------------------------------------------
# Code → graph
# ----------------------------------------------------------------------

def _find_workflow(namespace: dict) -> Workflow:
    if isinstance(namespace.get("wf"), Workflow):
        return namespace["wf"]
    found = [v for v in namespace.values() if isinstance(v, Workflow)]
    if len(found) == 1:
        return found[0]
    if callable(namespace.get("workflow")):
        wf = namespace["workflow"]()
        if isinstance(wf, Workflow):
            return wf
    raise DSLError("the program defines no workflow (assign it to `wf`)")


def exec_python(source: str, filename: str = "<workflow>") -> dict:
    """Run *source* as Python and return the spec of the workflow it built.

    Executes arbitrary code: only for trusted files (the CLI).  Use
    :func:`parse_python` for anything else.
    """
    from acai.tasks.flow_dsl import compile_code, is_code_form

    if is_code_form(source):
        return compile_code(source)  # the code form is compiled, never run
    namespace: dict[str, Any] = {"__name__": "__acai_workflow__", "Workflow": Workflow}
    exec(compile(source, filename, "exec"), namespace)  # noqa: S102 - trusted input
    return _find_workflow(namespace).to_spec()


class _Interp:
    """Evaluates the DSL subset of Python without running the program."""

    def __init__(self) -> None:
        self.env: dict[str, Any] = {"Workflow": Workflow}

    def run(self, tree: ast.Module) -> Workflow:
        for stmt in tree.body:
            self.stmt(stmt)
        return _find_workflow(self.env)

    def fail(self, node: ast.AST, msg: str) -> DSLError:
        return DSLError(msg, getattr(node, "lineno", None))

    def stmt(self, s: ast.stmt) -> None:
        if isinstance(s, (ast.Import, ast.ImportFrom)):
            mod = getattr(s, "module", "") or ""
            names = [a.name for a in s.names]
            if isinstance(s, ast.ImportFrom) and mod == "acai.tasks.dsl":
                return
            if isinstance(s, ast.Import) and names == ["acai.tasks.dsl"]:
                return
            raise self.fail(s, "only `from acai.tasks.dsl import ...` may be imported")
        if isinstance(s, ast.Expr):
            if isinstance(s.value, ast.Constant) and isinstance(s.value.value, str):
                return  # docstring
            self.expr(s.value)
            return
        if isinstance(s, ast.Assign):
            value = self.expr(s.value)
            for t in s.targets:
                self.assign(t, value)
            return
        if isinstance(s, ast.AnnAssign) and s.value is not None:
            self.assign(s.target, self.expr(s.value))
            return
        if isinstance(s, ast.Pass):
            return
        raise self.fail(s, f"{type(s).__name__} statements are not part of the workflow DSL "
                           "(run trusted code with exec_python)")

    def assign(self, target: ast.expr, value: Any) -> None:
        if isinstance(target, ast.Name):
            if target.id in ("Workflow",):
                raise self.fail(target, f"cannot rebind {target.id}")
            self.env[target.id] = value
            return
        if isinstance(target, (ast.Tuple, ast.List)):
            vals = list(value) if isinstance(value, (list, tuple)) else None
            if vals is None or len(vals) != len(target.elts):
                raise self.fail(target, "cannot unpack")
            for t, v in zip(target.elts, vals):
                self.assign(t, v)
            return
        raise self.fail(target, "only plain names can be assigned")

    def literal(self, e: ast.expr) -> Any:
        try:
            return ast.literal_eval(e)
        except (ValueError, SyntaxError, TypeError):
            raise self.fail(e, "expected a literal value") from None

    def expr(self, e: ast.expr) -> Any:  # noqa: C901
        if isinstance(e, ast.Name):
            if e.id in self.env:
                return self.env[e.id]
            if e.id in ("True", "False", "None"):
                return self.literal(e)
            raise self.fail(e, f"unknown name {e.id!r}")
        if isinstance(e, ast.Attribute):
            if e.attr.startswith("_"):
                raise self.fail(e, f"private attribute {e.attr!r}")
            base = self.expr(e.value)
            if not isinstance(base, (Workflow, Node)):
                raise self.fail(e, "attributes only of the workflow or its nodes")
            try:
                return getattr(base, e.attr)
            except (AttributeError, DSLError) as exc:
                raise self.fail(e, str(exc)) from None
        if isinstance(e, ast.BinOp) and isinstance(e.op, ast.RShift):
            left, right = self.expr(e.left), self.expr(e.right)
            if not isinstance(left, (Node, Out)):
                raise self.fail(e, "the left of >> must be a node or an exec output")
            try:
                return left >> right
            except DSLError as exc:
                raise self.fail(e, str(exc)) from None
        if isinstance(e, ast.Call):
            return self.call(e)
        if isinstance(e, ast.Subscript):
            base = self.expr(e.value)
            if not isinstance(base, (dict, list, tuple, str)):
                raise self.fail(e, "only literal values can be indexed")
            key = self.expr(e.slice)
            try:
                return base[key]
            except (KeyError, IndexError, TypeError) as exc:
                raise self.fail(e, f"bad index: {exc}") from None
        if isinstance(e, (ast.Tuple, ast.List)):
            vals = [self.expr(x) for x in e.elts]
            return tuple(vals) if isinstance(e, ast.Tuple) else vals
        if isinstance(e, ast.Dict):
            if any(k is None for k in e.keys):
                raise self.fail(e, "dict unpacking is not supported here")
            return {self.literal(k): self.expr(v) for k, v in zip(e.keys, e.values)}
        return self.literal(e)

    def call(self, e: ast.Call) -> Any:
        func = self.expr(e.func)
        allowed = func is Workflow or (
            callable(func) and getattr(func, "__self__", None) is not None
            and isinstance(func.__self__, (Workflow, Node))
            and func.__name__ in ("node", "connect", "wire", "pin", "to_spec")
        ) or (callable(func) and getattr(func, "__name__", "") and
              _is_node_factory(func))
        if not allowed:
            raise self.fail(e, "only workflow / node calls are allowed")
        args = [self.expr(a) for a in e.args if not isinstance(a, ast.Starred)]
        if any(isinstance(a, ast.Starred) for a in e.args):
            raise self.fail(e, "*args is not supported")
        kwargs: dict[str, Any] = {}
        for kw in e.keywords:
            if kw.arg is None:
                extra = self.expr(kw.value)
                if not isinstance(extra, dict):
                    raise self.fail(kw.value, "** needs a dict")
                kwargs.update(extra)
            else:
                kwargs[kw.arg] = self.expr(kw.value)
        try:
            return func(*args, **kwargs)
        except DSLError as exc:
            raise self.fail(e, str(exc)) from None
        except TypeError as exc:
            raise self.fail(e, str(exc)) from None


def _is_node_factory(func: Any) -> bool:
    return getattr(func, "__qualname__", "").startswith("Workflow.__getattr__")


def parse_python(source: str, base: dict | None = None) -> dict:
    """The spec described by *source* (code or builder form), without running it.

    *base*: the graph the code replaces; unchanged edges keep their ids and
    nodes without a position in the code keep theirs.  The source is kept in
    ``spec["source"]`` (see :func:`to_python`).
    """
    from acai.tasks.flow_dsl import compile_code, is_code_form, reuse_base

    if is_code_form(source):
        return compile_code(source, base)
    spec = _parse_builder(source)
    reuse_base(spec, base, {n["id"] for n in spec["nodes"]})
    spec["source"] = source
    return spec


def _parse_builder(source: str) -> dict:
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise DSLError(f"syntax error: {exc.msg}", exc.lineno) from None
    return _Interp().run(tree).to_spec()


# ----------------------------------------------------------------------
# Comparison
# ----------------------------------------------------------------------

def default_label(ntype: Any) -> str | None:
    """The label a node of *ntype* shows when its data has none."""
    from acai.tasks.nodes import get

    nt = get(str(ntype or ""))
    return getattr(nt, "label", None) if nt is not None else None


def without_default_label(ntype: Any, data: dict) -> dict:
    """*data* without a ``label`` equal to the type's own: the editor shows
    that label anyway, so the two graphs are the same."""
    if "label" in data and data["label"] == default_label(ntype):
        return {k: v for k, v in data.items() if k != "label"}
    return data


def normalize_spec(spec: dict) -> dict:
    """A spec with edge ids dropped and lists sorted (for comparing two specs)."""
    def pos(p: Any) -> Any:
        if not isinstance(p, dict):
            return p
        return {"x": _num(p.get("x", 0)), "y": _num(p.get("y", 0))}

    nodes = sorted(({"id": n["id"], "type": n.get("type"), "position": pos(n.get("position")),
                     "data": without_default_label(n.get("type"), n.get("data") or {})}
                    for n in spec.get("nodes") or []),
                   key=lambda n: n["id"])
    edges = sorted((e.get("source"), e.get("sourceHandle"), e.get("target"),
                    e.get("targetHandle"), e.get("type")) for e in spec.get("edges") or [])
    meta = {k: v for k, v in spec.items() if k not in ("nodes", "edges", "source")}
    meta.setdefault("description", "")
    meta.setdefault("name", meta.get("id"))
    return {**meta, "nodes": nodes, "edges": [list(e) for e in edges]}

