"""Workflow graph type checker.

Walks every node and edge in a workflow spec and reports diagnostics:

* **type_mismatch** — a data edge connects pins with incompatible types.
* **missing_input** — a required (non-optional) input pin has no edge
  and no inline default value.
* **unknown_node_type** — a node's ``type`` is not in the registry.
* **dangling_edge** — an edge references a node id that doesn't exist.
* **unknown_handle** — an edge starts or ends on a pin the node type does
  not have (renamed/removed pin), or on the wrong side of the node.
* **missing_exec** — a node that requires exec_in has none connected.
* **orphan_node** — a non-start node has no exec path reaching it.

Each diagnostic is a dict with at least ``severity``, ``code``,
``node_id``, and ``message``.  Edge-related diagnostics also carry
``edge_id``, ``source_node``, ``target_node``, ``source_pin``,
``target_pin``, ``source_type``, ``target_type``.
"""

from __future__ import annotations

import logging
from typing import Any

from acai.tasks.nodes import Pin, get as get_node_type, migrate_spec

log = logging.getLogger(__name__)

# ── helpers ──────────────────────────────────────────────────────


def _pin_name(handle_id: str) -> str:
    return handle_id.removeprefix("data_") if handle_id.startswith("data_") else handle_id


def _all_pins(
    nt: Any,
    node: dict,
    spec: dict,
    **ctx: Any,
) -> list[Pin]:
    """Return static + dynamic pins for a node type."""
    data = dict(node.get("data") or {})
    data["_node_id"] = node.get("id", "")
    from acai.tasks.nodes import node_pins
    return node_pins(nt, data, spec, **ctx)


def _find_pin(
    nt: Any,
    handle_id: str,
    node: dict,
    spec: dict,
    **ctx: Any,
) -> Pin | None:
    """Find a pin by handle id across static and dynamic pins."""
    pin = next((p for p in nt.pins if p.id == handle_id), None)
    if pin is not None:
        return pin
    data = dict(node.get("data") or {})
    data["_node_id"] = node.get("id", "")
    from acai.tasks.nodes import settings_pins
    for p in list(nt.dynamic_pins(data, spec, **ctx)) + settings_pins(data):
        if p.id == handle_id:
            return p
    return None


def _resolve_pin_type(
    node_type_name: str,
    handle_id: str,
    node: dict,
    spec: dict,
    **ctx: Any,
) -> str:
    """Return the pin type for *handle_id* on *node*."""
    nt = get_node_type(node_type_name)
    if nt is None:
        return "any"
    pin = _find_pin(nt, handle_id, node, spec, **ctx)
    return pin.pin_type if pin else "any"


def _pin_label(
    node_type_name: str,
    handle_id: str,
    node: dict,
    spec: dict,
    **ctx: Any,
) -> str:
    nt = get_node_type(node_type_name)
    if nt is not None:
        pin = _find_pin(nt, handle_id, node, spec, **ctx)
        if pin is not None:
            return pin.label or _pin_name(handle_id)
    return _pin_name(handle_id)


def _node_label(node: dict) -> str:
    return (node.get("data") or {}).get("label", node.get("id", "?"))


def _compatible(src_type: str, tgt_type: str) -> bool:
    if src_type == "any" or tgt_type == "any":
        return True
    return src_type == tgt_type


# ── main entry point ─────────────────────────────────────────────

def typecheck(
    spec: dict,
    *,
    tool_defs: list[dict] | None = None,
    agent_store: Any | None = None,
    workflow_dir: str = "",
) -> list[dict]:
    """Run all checks on *spec* and return a list of diagnostics.

    Parameters
    ----------
    spec:
        The workflow JSON (``{nodes, edges}``).
    tool_defs:
        Optional MCP tool definitions (as returned by the
        ``/workflows/tool-definitions`` endpoint).  Forwarded to
        each node's ``dynamic_pins()`` method.
    agent_store:
        Optional :class:`AgentStore` used to check agent templates.
    workflow_dir:
        Optional workflow directory path for resolving workflow-local agents.
    """
    migrate_spec(spec)
    nodes_list: list[dict] = spec.get("nodes", [])
    edges_list: list[dict] = spec.get("edges", [])
    nodes_by_id: dict[str, dict] = {n["id"]: n for n in nodes_list}

    ctx: dict[str, Any] = {}
    if tool_defs is not None:
        ctx["tool_defs"] = tool_defs

    diags: list[dict] = []

    # ── 1. unknown node types ────────────────────────────────────
    for node in nodes_list:
        ntype = node.get("type", "")
        if not get_node_type(ntype):
            diags.append({
                "severity": "error",
                "code": "unknown_node_type",
                "node_id": node["id"],
                "message": (
                    f"{_node_label(node)}: unknown node type '{ntype}'"
                ),
            })

    # ── 2. dangling edges ────────────────────────────────────────
    for edge in edges_list:
        eid = edge.get("id", "")
        src_id = edge.get("source", "")
        tgt_id = edge.get("target", "")
        if src_id not in nodes_by_id or tgt_id not in nodes_by_id:
            diags.append({
                "severity": "error",
                "code": "dangling_edge",
                "edge_id": eid,
                "node_id": src_id if src_id not in nodes_by_id else tgt_id,
                "message": (
                    f"Edge '{eid}' references missing node "
                    f"'{src_id if src_id not in nodes_by_id else tgt_id}'"
                ),
            })

    # ── 2b. edges on pins the node does not have ─────────────────
    for edge in edges_list:
        eid = edge.get("id", "")
        for end, side in (("source", "right"), ("target", "left")):
            node = nodes_by_id.get(edge.get(end, ""))
            if node is None:
                continue
            nt = get_node_type(node.get("type", ""))
            if nt is None:
                continue  # already reported as unknown_node_type
            handle = edge.get(f"{end}Handle", "") or ""
            pin = _find_pin(nt, handle, node, spec, **ctx)
            if pin is not None and pin.side == side:
                continue
            problem = (f"has no pin '{handle}'" if pin is None
                       else f"pin '{handle}' is an {'input' if pin.side == 'left' else 'output'}")
            diags.append({
                "severity": "error",
                "code": "unknown_handle",
                "edge_id": eid,
                "node_id": node["id"],
                "message": f"Edge '{eid}': {_node_label(node)} ({node.get('type')}) {problem}",
            })

    # ── 2c. variables: set once, read only what is set ───────────
    diags.extend(_variable_diags(spec, nodes_list, edges_list))
    diags.extend(_event_diags(nodes_list))

    # ── 3. type mismatches on data edges ─────────────────────────
    for edge in edges_list:
        if edge.get("type") != "data":
            continue
        eid = edge.get("id", "")
        src_id = edge.get("source", "")
        tgt_id = edge.get("target", "")
        src_handle = edge.get("sourceHandle", "")
        tgt_handle = edge.get("targetHandle", "")

        src_node = nodes_by_id.get(src_id)
        tgt_node = nodes_by_id.get(tgt_id)
        if not src_node or not tgt_node:
            continue

        src_type_name = src_node.get("type", "")
        tgt_type_name = tgt_node.get("type", "")

        src_pin_type = _resolve_pin_type(
            src_type_name, src_handle, src_node, spec, **ctx)
        tgt_pin_type = _resolve_pin_type(
            tgt_type_name, tgt_handle, tgt_node, spec, **ctx)

        if not _compatible(src_pin_type, tgt_pin_type):
            src_pl = _pin_label(src_type_name, src_handle, src_node, spec, **ctx)
            tgt_pl = _pin_label(tgt_type_name, tgt_handle, tgt_node, spec, **ctx)
            diags.append({
                "severity": "error",
                "code": "type_mismatch",
                "edge_id": eid,
                "node_id": tgt_id,
                "source_node": src_id,
                "target_node": tgt_id,
                "source_pin": src_pl,
                "target_pin": tgt_pl,
                "source_type": src_pin_type,
                "target_type": tgt_pin_type,
                "message": (
                    f"{_node_label(src_node)}.{src_pl} "
                    f"({src_pin_type}) \u2192 "
                    f"{_node_label(tgt_node)}.{tgt_pl} "
                    f"({tgt_pin_type}): incompatible types"
                ),
            })

    # ── 4. required inputs not connected and no inline default ───
    connected_inputs: set[tuple[str, str]] = set()
    for edge in edges_list:
        if edge.get("type") == "data":
            connected_inputs.add(
                (edge.get("target", ""), edge.get("targetHandle", "")))

    for node in nodes_list:
        ntype = node.get("type", "")
        nt = get_node_type(ntype)
        if nt is None:
            continue
        data = node.get("data") or {}
        all_pins = _all_pins(nt, node, spec, **ctx)
        for pin in all_pins:
            if pin.kind != "data" or pin.side != "left" or pin.optional:
                continue
            if (node["id"], pin.id) in connected_inputs:
                continue
            pin_key = _pin_name(pin.id)
            if pin_key in data and data[pin_key]:
                continue
            diags.append({
                "severity": "error",
                "code": "missing_input",
                "node_id": node["id"],
                "target_node": node["id"],
                "target_pin": pin.label or pin.id,
                "target_type": pin.pin_type,
                "message": (
                    f"{_node_label(node)}.{pin.label}: "
                    f"required input is not connected"
                ),
            })

    # ── 5. exec connectivity ─────────────────────────────────────
    exec_sources: dict[str, set[str]] = {}
    exec_targets: dict[str, set[str]] = {}
    for edge in edges_list:
        src_h = edge.get("sourceHandle", "")
        if not src_h.startswith("exec_"):
            continue
        src_id = edge.get("source", "")
        tgt_id = edge.get("target", "")
        exec_targets.setdefault(tgt_id, set()).add(src_id)
        exec_sources.setdefault(src_id, set()).add(tgt_id)

    for node in nodes_list:
        ntype = node.get("type", "")
        nt = get_node_type(ntype)
        if nt is None or ntype == "start":
            continue
        has_exec_in = any(
            p.kind == "exec" and p.side == "left" for p in nt.pins)
        if has_exec_in and node["id"] not in exec_targets:
            diags.append({
                "severity": "warning",
                "code": "missing_exec",
                "node_id": node["id"],
                "message": (
                    f"{_node_label(node)}: no exec input connected — "
                    f"node will never execute"
                ),
            })

    # ── 6. orphan detection (BFS from start nodes) ───────────────
    start_ids = {
        n["id"] for n in nodes_list if n.get("type") in ("start", "on_event")
    }
    reachable: set[str] = set(start_ids)
    frontier = list(start_ids)
    while frontier:
        nid = frontier.pop()
        for tgt in exec_sources.get(nid, ()):
            if tgt not in reachable:
                reachable.add(tgt)
                frontier.append(tgt)

    for node in nodes_list:
        if node["id"] in reachable:
            continue
        ntype = node.get("type", "")
        nt = get_node_type(ntype)
        if nt is None:
            continue
        has_exec_in = any(
            p.kind == "exec" and p.side == "left" for p in nt.pins)
        if not has_exec_in:
            continue
        diags.append({
            "severity": "warning",
            "code": "orphan_node",
            "node_id": node["id"],
            "message": (
                f"{_node_label(node)}: unreachable from any Start node"
            ),
        })

    # ── 7. missing agent templates ────────────────────────────────
    if agent_store is not None:
        import os

        _agent_node_types = {"agent_call", "simple_agent", "background_agent"}

        for node in nodes_list:
            ntype = node.get("type", "")
            if ntype not in _agent_node_types:
                continue
            agent_name = (node.get("data") or {}).get("agent", "")
            if not agent_name:
                continue

            has_tpl = False
            if workflow_dir:
                wf_tpl = os.path.join(
                    workflow_dir, "agents", agent_name, "system.j2")
                if os.path.isfile(wf_tpl):
                    has_tpl = True

            if not has_tpl:
                has_tpl = agent_store.has_template(agent_name)

            if not has_tpl:
                diags.append({
                    "severity": "warning",
                    "code": "missing_template",
                    "node_id": node["id"],
                    "message": (
                        f"{_node_label(node)}: agent '{agent_name}' has no "
                        f"system.j2 template — will fall back to the "
                        f"default agent prompt"
                    ),
                })

    # ── 8. a grammar feeding an agent that has tools ─────────────
    diags.extend(_grammar_with_tools(nodes_by_id, edges_list, agent_store, workflow_dir))

    return diags


_AGENT_TYPES_WITH_OPTIONS = {"agent_call", "simple_agent", "background_agent", "agent_loop"}


def _upstream_options_types(node_id: str, nodes_by_id: dict, edges: list[dict]) -> set[str]:
    """Node types on the ``options`` chain feeding *node_id*."""
    seen: set[str] = set()
    types: set[str] = set()
    stack = [node_id]
    while stack:
        nid = stack.pop()
        for e in edges:
            if e.get("target") != nid or e.get("targetHandle") != "data_options":
                continue
            src = e.get("source", "")
            if src in seen or src not in nodes_by_id:
                continue
            seen.add(src)
            types.add(nodes_by_id[src].get("type", ""))
            stack.append(src)
    return types


def _agent_has_tools(agent_store: Any, agent_name: str, workflow_dir: str) -> bool:
    import json
    import os

    if workflow_dir:
        path = os.path.join(workflow_dir, "agents", agent_name, "definition.json")
        if os.path.isfile(path):
            try:
                with open(path) as f:
                    return bool(json.load(f).get("tools"))
            except (OSError, ValueError):
                return False
    if agent_store is None:
        return False
    try:
        agent = agent_store.get(agent_name)
    except Exception:  # noqa: BLE001 — unknown agent: no warning
        return False
    return bool(getattr(agent, "tools", None))


def _grammar_with_tools(nodes_by_id: dict, edges: list[dict], agent_store: Any,
                        workflow_dir: str) -> list[dict]:
    out: list[dict] = []
    for nid, node in nodes_by_id.items():
        if node.get("type") not in _AGENT_TYPES_WITH_OPTIONS:
            continue
        if "grammar" not in _upstream_options_types(nid, nodes_by_id, edges):
            continue
        agent_name = (node.get("data") or {}).get("agent", "")
        if agent_name and _agent_has_tools(agent_store, agent_name, workflow_dir):
            out.append({
                "severity": "warning",
                "code": "grammar_with_tools",
                "node_id": nid,
                "message": (f"{_node_label(node)}: a grammar constrains every reply, tool "
                            f"calls included; agent '{agent_name}' has tools it may be "
                            f"unable to call"),
            })
    return out


def _variable_diags(spec: dict, nodes: list[dict], edges: list[dict]) -> list[dict]:
    from acai.tasks.nodes_flow import variable_name, variable_setters

    setters = variable_setters(spec)
    out: list[dict] = []

    def diag(node: dict, code: str, message: str) -> None:
        out.append({"severity": "error", "code": code, "node_id": node["id"],
                    "message": f"{_node_label(node)}: {message}"})

    for node in nodes:
        t = node.get("type")
        if t not in ("set_variable", "get_variable"):
            continue
        name = variable_name(node.get("data"))
        if not name:
            diag(node, "variable_unnamed", "no variable name")
        elif t == "set_variable" and len(setters.get(name, [])) > 1:
            others = ", ".join(i for i in setters[name] if i != node["id"])
            diag(node, "variable_set_twice",
                 f"variable '{name}' is also set by {others}: a variable is set once")
        elif t == "get_variable" and name not in setters:
            diag(node, "variable_not_set", f"no Set Variable names '{name}'")

    # a variable whose value reads itself (through Gets and pure nodes) never resolves
    by_id = {n["id"]: n for n in nodes}
    feeds: dict[str, list[str]] = {}
    for e in edges:
        if e.get("type", "data") != "exec":
            feeds.setdefault(e.get("target", ""), []).append(e.get("source", ""))

    def reads(nid: str, seen: set) -> set[str]:
        if nid in seen:
            return set()
        seen.add(nid)
        n = by_id.get(nid) or {}
        found: set[str] = set()
        if n.get("type") == "get_variable":
            name = variable_name(n.get("data"))
            found.add(name)
            for s in setters.get(name, []):
                found |= reads(s, seen)
            return found
        if n.get("type") in ("set_variable", "expression"):
            for src in feeds.get(nid, []):
                found |= reads(src, seen)
        return found

    for name, ids in setters.items():
        if name and len(ids) == 1 and name in reads(ids[0], set()) - set():
            # reads(ids[0]) includes the name only through a Get of it
            diag(by_id[ids[0]], "variable_cycle", f"variable '{name}' is computed from itself")
    return out


def _event_diags(nodes: list[dict]) -> list[dict]:
    """Event nodes: a known event, filters that apply to it."""
    from acai.tasks.events import EVENTS

    out: list[dict] = []
    for node in nodes:
        if node.get("type") != "on_event":
            continue
        d = node.get("data") or {}
        event = str(d.get("event") or "")
        nid = node["id"]
        if not event:
            out.append({"severity": "error", "code": "event_missing", "node_id": nid,
                        "message": f"{_node_label(node)}: choose the event it handles"})
            continue
        if event not in EVENTS:
            out.append({"severity": "error", "code": "event_unknown", "node_id": nid,
                        "message": f"{_node_label(node)}: unknown event {event!r} "
                                   f"(one of {', '.join(EVENTS)})"})
            continue
        if (d.get("tool") or d.get("path")) and not event.startswith("tool."):
            out.append({"severity": "warning", "code": "event_filter_unused", "node_id": nid,
                        "message": f"{_node_label(node)}: tool / path filters only apply "
                                   f"to tool events"})
        if d.get("node") and event != "node.error":
            out.append({"severity": "warning", "code": "event_filter_unused", "node_id": nid,
                        "message": f"{_node_label(node)}: the node filter only applies "
                                   f"to node.error"})
    return out
