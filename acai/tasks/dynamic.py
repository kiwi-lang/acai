"""DynamicGraph — execute a workflow defined by a JSON spec.

The spec uses **execution pins** (``exec_*``) to control traversal
order and **data pins** (``data_*``) to route typed JSON values
between nodes.

Node types are loaded from the :mod:`acai.tasks.nodes` registry.
See that module for the built-in set and instructions for adding
custom node types.
"""

from __future__ import annotations

import json
import logging
import traceback as _tb
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, AsyncIterator

from acai.tasks.graph import TaskGraph
from acai.tasks import nodes as node_registry
from acai.tasks.nodes import NodeContext

log = logging.getLogger(__name__)


@dataclass
class _ForEachFrame:
    """Call-stack frame for a ForEach node iteration."""
    node_id: str
    items: list
    index: int = 0


def _int_or_none(value: Any) -> int | None:
    if value in (None, ""):
        return None
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return None


def _float_or_zero(value: Any) -> float:
    try:
        return max(0.0, float(value or 0))
    except (TypeError, ValueError):
        return 0.0


def _jsonable(value: Any) -> bool:
    try:
        json.dumps(value)
        return True
    except (TypeError, ValueError):
        return False


#: Hard ceiling for "unbounded" workflows (max_steps 0) without a budget.
UNBOUNDED_STEP_CEILING = 100_000

#: Key of a paused workflow in the conversation checkpoint.
WORKFLOW_RESUME_KEY = "workflow_resume"


# ------------------------------------------------------------------
# WorkflowSpec
# ------------------------------------------------------------------

class WorkflowSpec:
    """Parsed and validated workflow specification."""

    __slots__ = ("id", "name", "description", "nodes", "edges", "max_steps",
                 "_node_map", "_adj", "_in_edges")

    def __init__(self, raw: dict):
        node_registry.migrate_spec(raw)  # renamed node types in old graphs
        self.id: str = raw.get("id", "")
        self.name: str = raw.get("name", self.id)
        self.description: str = raw.get("description", "")
        #: Step cap from the spec (``None``: the default formula; ``0``: unbounded).
        self.max_steps: int | None = _int_or_none(raw.get("max_steps"))

        nodes = raw.get("nodes") or []
        edges = raw.get("edges") or []

        if not nodes:
            raise ValueError("Workflow spec must contain at least one node")

        self.nodes: list[dict] = nodes
        self.edges: list[dict] = edges
        self._node_map: dict[str, dict] = {n["id"]: n for n in nodes}
        self._adj: dict[str, list[dict]] = defaultdict(list)
        self._in_edges: dict[str, list[dict]] = defaultdict(list)

        for edge in edges:
            self._adj[edge["source"]].append(edge)
            self._in_edges[edge["target"]].append(edge)

    def node(self, node_id: str) -> dict:
        return self._node_map[node_id]

    def outgoing(self, node_id: str, handle: str | None = None) -> list[dict]:
        edges = self._adj.get(node_id, [])
        if handle is not None:
            edges = [e for e in edges if e.get("sourceHandle") == handle]
        return edges

    def incoming(self, node_id: str, handle: str | None = None) -> list[dict]:
        edges = self._in_edges.get(node_id, [])
        if handle is not None:
            edges = [e for e in edges if e.get("targetHandle") == handle]
        return edges

    def exec_edges(self, node_id: str, handle: str = "exec_out") -> list[dict]:
        return [e for e in self._adj.get(node_id, [])
                if e.get("type") == "exec" and e.get("sourceHandle") == handle]

    def data_inputs(self, node_id: str) -> list[dict]:
        return [e for e in self._in_edges.get(node_id, [])
                if e.get("type") == "data"]

    def find_start(self) -> dict | None:
        for n in self.nodes:
            if n.get("type") == "start":
                return n
        return None

    @classmethod
    def from_json(cls, text: str) -> WorkflowSpec:
        return cls(json.loads(text))


# ------------------------------------------------------------------
# DynamicGraph
# ------------------------------------------------------------------

class DynamicGraph(TaskGraph):
    """Execute a workflow by following execution pins and resolving
    data pins.

    Node behaviour is delegated to :class:`~acai.tasks.nodes.NodeType`
    instances looked up from the node registry.  Streaming nodes (like
    ``agent``) yield SSE events in real time while the graph accumulates
    their final output for downstream data pins.
    """

    async def run(self, work: dict) -> AsyncIterator[dict]:  # noqa: C901
        raw = work.get("workflow_spec") or {}
        if not raw and work.get("workflow_spec_json"):
            try:
                raw = json.loads(work["workflow_spec_json"])
            except (json.JSONDecodeError, TypeError) as exc:
                yield self._error_event(f"Invalid workflow spec JSON: {exc}")
                return

        if not raw:
            yield self._error_event("No workflow_spec provided")
            return

        try:
            spec = WorkflowSpec(raw)
        except (KeyError, ValueError) as exc:
            yield self._error_event(f"Invalid workflow spec: {exc}")
            return

        start = spec.find_start()
        if start is None:
            yield self._error_event("Workflow has no start node")
            return

        resume = self._load_workflow_resume(spec)

        # Resume an interrupted tool loop (same behaviour as ConverseGraph).
        if resume is None and self.conversation and self._has_checkpoint():
            async for event in self._resume_from_checkpoint():
                yield event
                if event.get("event_type") == "error":
                    return
            self._save_response(self._last_acc)
            git = await self._finalize_git(work)
            yield self._done_event(git)
            return

        yield {
            "event_type": "workflow_start",
            "data": {"workflow_id": spec.id, "name": spec.name,
                     "node_count": len(spec.nodes)},
        }

        outputs: dict[str, dict[str, Any]] = {}
        #: step at which each node last produced its outputs (data edges in a
        #: loop take the most recent value when several feed one pin)
        produced_at: dict[str, int] = {}
        final_text = ""
        final_reasoning = ""
        # Nodes that own persistence (e.g. ``agent_loop``) report the exact
        # final answer, so pre-tool text streamed earlier isn't saved twice.
        final_override: tuple[str, str] | None = None
        final_saved = False  # the node already persisted its answer
        current_id: str | None = start["id"]
        start_data = start.get("data") or {}
        max_steps = spec.max_steps
        if max_steps is None:
            max_steps = _int_or_none(start_data.get("max_steps"))
        if max_steps is None:
            max_steps = len(spec.nodes) * 4 + 20
        unbounded = max_steps == 0
        if unbounded:
            max_steps = UNBOUNDED_STEP_CEILING
        budget_seconds = _float_or_zero(start_data.get("budget_seconds"))
        budget_tokens = int(_float_or_zero(start_data.get("budget_tokens")))
        import time as _time
        t0 = _time.monotonic()
        work["_started_at"] = t0
        foreach_stack: list[_ForEachFrame] = []

        if resume is not None:
            outputs = {k: dict(v) for k, v in (resume.get("outputs") or {}).items()}
            produced_at = {k: int(v) for k, v in (resume.get("produced_at") or {}).items()}
            work["_variables"] = dict(resume.get("variables") or {})
            foreach_stack = [_ForEachFrame(**f) for f in resume.get("foreach") or []]
            final_text = str(resume.get("final_text", ""))
            current_id = resume.get("node_id")
            yield {"event_type": "workflow_resume",
                   "data": {"workflow_id": spec.id, "node_id": current_id}}

        def _edge_event(edge: dict) -> dict:
            return {
                "event_type": "edge_traversed",
                "data": {
                    "edge_id": edge.get("id", ""),
                    "source": edge["source"],
                    "target": edge["target"],
                    "source_handle": edge.get("sourceHandle", ""),
                },
            }

        budget_hit = False
        for _step in range(max_steps):
            if budget_seconds and _time.monotonic() - t0 > budget_seconds:
                budget_hit = True
                yield {"event_type": "budget_limit", "data": {
                    "kind": "time", "limit": budget_seconds,
                    "elapsed": round(_time.monotonic() - t0, 2),
                }}
                break
            used_tokens = int(self.usage.get("input_tokens", 0)) + int(self.usage.get("output_tokens", 0))
            if budget_tokens and used_tokens > budget_tokens:
                budget_hit = True
                yield {"event_type": "budget_limit", "data": {
                    "kind": "tokens", "limit": budget_tokens, "used": used_tokens,
                }}
                break
            if current_id is None:
                # Dead end — check ForEach call stack
                if foreach_stack:
                    frame = foreach_stack[-1]
                    frame.index += 1
                    if frame.index < len(frame.items):
                        outputs[frame.node_id] = {
                            "item": frame.items[frame.index],
                            "index": frame.index,
                        }
                        produced_at[frame.node_id] = _step
                        nexts = spec.exec_edges(frame.node_id, "exec_body")
                        if nexts:
                            yield _edge_event(nexts[0])
                        current_id = nexts[0]["target"] if nexts else None
                        if current_id is None:
                            foreach_stack.pop()
                        continue
                    else:
                        foreach_stack.pop()
                        nexts = spec.exec_edges(frame.node_id, "exec_then")
                        if nexts:
                            yield _edge_event(nexts[0])
                        current_id = nexts[0]["target"] if nexts else None
                        continue
                break

            node = spec.node(current_id)
            ntype = node.get("type", "")
            data = node.get("data") or {}

            # -- resolve data-pin inputs from upstream outputs -----------
            resolved: dict[str, Any] = {}
            resolved_seq: dict[str, int] = {}
            for edge in spec.data_inputs(current_id):
                src_id = edge["source"]
                src_handle = edge.get("sourceHandle", "")
                tgt_handle = edge.get("targetHandle", "")
                pin_name = (tgt_handle.removeprefix("data_")
                            if tgt_handle.startswith("data_") else tgt_handle)
                src_pin = (src_handle.removeprefix("data_")
                           if src_handle.startswith("data_") else src_handle)
                if src_id in outputs and src_pin in outputs[src_id]:
                    seq = produced_at.get(src_id, -1)
                    if pin_name in resolved and seq < resolved_seq.get(pin_name, -1):
                        continue  # an older value from the other side of a loop
                    resolved[pin_name] = outputs[src_id][src_pin]
                    resolved_seq[pin_name] = seq

            # -- fill unconnected pins from inline node data ---------------
            connected_handles = {
                e.get("targetHandle", "")
                for e in spec.data_inputs(current_id)
            }
            connected_names = {
                (h.removeprefix("data_") if h.startswith("data_") else h)
                for h in connected_handles
            }
            for key, value in data.items():
                if key == "label" or key in resolved or key in connected_names:
                    continue
                resolved[key] = value

            # -- ForEach: handled by the executor, not the node ----------
            if ntype == "for_each":
                array = resolved.get("array", [])
                if not isinstance(array, list):
                    array = list(array) if array else []

                node_label = data.get("label", current_id)
                yield {
                    "event_type": "node_start",
                    "data": {"node_id": current_id, "type": ntype,
                             "label": node_label},
                }

                produced_at[current_id] = _step
                if not array:
                    outputs[current_id] = {"item": None, "index": 0}
                    self.audit.record(
                        "node.exec", phase="node",
                        node_id=current_id, node_type=ntype,
                        label=node_label, duration_ms=0,
                    )
                    yield {"event_type": "node_end", "data": {
                        "node_id": current_id, "type": ntype,
                        "output_preview": "(empty array)",
                    }}
                    nexts = spec.exec_edges(current_id, "exec_then")
                    if nexts:
                        yield _edge_event(nexts[0])
                    current_id = nexts[0]["target"] if nexts else None
                else:
                    outputs[current_id] = {
                        "item": array[0], "index": 0,
                    }
                    foreach_stack.append(_ForEachFrame(
                        node_id=current_id, items=array, index=0,
                    ))
                    self.audit.record(
                        "node.exec", phase="node",
                        node_id=current_id, node_type=ntype,
                        label=node_label, items=len(array), duration_ms=0,
                    )
                    yield {"event_type": "node_end", "data": {
                        "node_id": current_id, "type": ntype,
                        "output_preview": f"{len(array)} items",
                    }}
                    nexts = spec.exec_edges(current_id, "exec_body")
                    if nexts:
                        yield _edge_event(nexts[0])
                    current_id = nexts[0]["target"] if nexts else None
                continue

            # -- look up node type from registry -------------------------
            node_type = node_registry.get(ntype)
            if node_type is None:
                yield self._error_event(
                    f"Unknown node type '{ntype}' on node '{current_id}'",
                )
                return

            node_label = data.get("label", current_id)
            yield {
                "event_type": "node_start",
                "data": {"node_id": current_id, "type": ntype,
                         "label": node_label},
            }

            ctx = NodeContext(
                graph=self,
                node_id=current_id,
                data=data,
                inputs=resolved,
                work=work,
            )

            # Nodes that wait for the user (Ask User, Approve) can be resumed
            # after a disconnect: save where we are first.
            pauses = bool(getattr(node_type, "pauses", False))
            if pauses:
                self._save_workflow_resume(spec, current_id, outputs, produced_at,
                                           work, foreach_stack, final_text)

            # -- execute (iterate the async generator) --------------------
            node_out: dict[str, Any] = {}
            try:
                async with self.audit.aspan(
                    "node", phase="node",
                    node_id=current_id, node_type=ntype, label=node_label,
                ):
                    async for event in node_type.execute(ctx):
                        etype = event.get("type", "")
                        edata = event.get("data", {})
                        if etype == "output":
                            node_out.update(edata)
                        elif etype == "event":
                            evt = edata.get("event_type", "")
                            if evt == "token":
                                final_text += (edata.get("data", {})
                                               .get("token", ""))
                            elif evt == "reasoning":
                                final_reasoning += (edata.get("data", {})
                                                    .get("token", ""))
                            yield edata
                        elif etype == "warning":
                            yield {
                                "event_type": "warning",
                                "data": edata,
                            }
            except Exception as exc:
                log.exception("node %s failed", current_id)
                if foreach_stack:
                    yield {
                        "event_type": "warning",
                        "data": {
                            "message": (
                                f"Node '{current_id}' ({ntype}) failed "
                                f"during ForEach iteration: {exc}"
                            ),
                        },
                    }
                    current_id = None
                    continue
                yield self._error_event(
                    f"Node '{current_id}' ({ntype}) failed: {exc}",
                    _tb.format_exc(),
                )
                return

            outputs[current_id] = node_out
            produced_at[current_id] = _step
            if pauses:
                self._clear_workflow_resume()

            if "_final_text" in node_out:
                final_override = (
                    str(node_out.get("_final_text") or ""),
                    str(node_out.get("_final_reasoning") or ""),
                )
                final_saved = bool(node_out.get("_final_saved"))
            if node_out.get("_final_reset"):
                # Text streamed so far was saved by the node (e.g. the text
                # before a tool round); only what follows is the final reply.
                final_text, final_reasoning, final_override = "", "", None
                final_saved = False
            if node_out.get("_final_append"):
                # Add to the reply built so far (e.g. a summary after a report).
                prev_text, prev_reasoning = final_override or ("", "")
                final_override = (prev_text + str(node_out["_final_append"]), prev_reasoning)
                final_saved = False
            if node_out.get("_abort"):
                # The node already reported the error; stop without ``done``.
                return

            # -- build preview for node_end event ------------------------
            preview = ""
            for v in node_out.values():
                if isinstance(v, str):
                    preview = v[:200]
                    break
                if isinstance(v, (dict, list, int, float, bool)):
                    try:
                        preview = json.dumps(v, ensure_ascii=False)[:200]
                    except (TypeError, ValueError):
                        continue
                    break

            node_end_data: dict[str, Any] = {
                "node_id": current_id, "type": ntype,
                "output_preview": preview,
            }

            if ntype == "output":
                node_end_data["final_output"] = final_text

            yield {"event_type": "node_end", "data": node_end_data}

            # -- output node → stop execution --------------------------------
            if ntype == "output":
                break

            # -- follow exec edge to the next node -----------------------
            # A node picks its exec output with ``_exec`` (branch nodes);
            # ``_condition`` is the Condition node's older spelling.
            if node_out.get("_exec"):
                handle = str(node_out["_exec"])
            elif "_condition" in node_out:
                handle = "exec_true" if node_out.get("_condition", True) else "exec_false"
            else:
                handle = "exec_out"
            nexts = spec.exec_edges(current_id, handle)

            if nexts:
                yield _edge_event(nexts[0])
            current_id = nexts[0]["target"] if nexts else None
        else:
            if unbounded:
                yield self._error_event(
                    f"Workflow exceeded the step ceiling ({max_steps}) without a "
                    "budget. Set budget_seconds / budget_tokens on the Start node."
                )
            else:
                yield self._error_event(
                    f"Workflow exceeded max steps ({max_steps}). "
                    "This may indicate an infinite loop in the workflow; raise "
                    "max_steps (0 = unbounded) on the Start node for long loops."
                )
        if budget_hit:
            yield self._error_event("Workflow budget exhausted; stopping.")

        # -- persist final response to conversation ----------------------
        if final_override is not None:
            if not final_saved:
                from acai.tasks.graph import CompletedAcc
                self._save_response(CompletedAcc(
                    text=final_override[0], reasoning=final_override[1],
                ))
            final_text = final_override[0]
        elif final_text and self.conversation:
            msg: dict = {"role": "assistant", "content": final_text}
            if final_reasoning:
                msg["reasoning"] = final_reasoning
            if getattr(self.audit, "request_id", ""):
                msg["audit_id"] = self.audit.request_id  # for UI feedback
            self.chat.append(self.conversation, msg)

        yield {
            "event_type": "workflow_end",
            "data": {"workflow_id": spec.id, "output": final_text[:500]},
        }
        git = await self._finalize_git(work)
        yield self._done_event(git)


    # ------------------------------------------------------------------
    # Pause / resume at a node that waits for the user
    # ------------------------------------------------------------------

    def _save_workflow_resume(self, spec: WorkflowSpec, node_id: str, outputs: dict,
                              produced_at: dict, work: dict, foreach_stack: list,
                              final_text: str) -> None:
        """Save enough state to restart the workflow at *node_id* next turn.

        Only JSON values survive (streams and other live objects are
        dropped; nothing downstream of a pausing node may need them).
        """
        if not self.conversation or not self.chat:
            return
        outs = {nid: {k: v for k, v in vals.items() if _jsonable(v)}
                for nid, vals in outputs.items()}
        variables = {k: v for k, v in (work.get("_variables") or {}).items() if _jsonable(v)}
        self.chat.save_checkpoint(self.conversation, {WORKFLOW_RESUME_KEY: {
            "workflow_id": spec.id,
            "node_id": node_id,
            "outputs": outs,
            "produced_at": produced_at,
            "variables": variables,
            "foreach": [{"node_id": f.node_id, "items": f.items, "index": f.index}
                        for f in foreach_stack if _jsonable(f.items)],
            "final_text": final_text,
        }})

    def _clear_workflow_resume(self) -> None:
        if not self.conversation or not self.chat:
            return
        cp = self.chat.load_checkpoint(self.conversation)
        if isinstance(cp, dict) and WORKFLOW_RESUME_KEY in cp:
            self.chat.clear_checkpoint(self.conversation)

    def _load_workflow_resume(self, spec: WorkflowSpec) -> dict | None:
        """The paused state for this workflow, if the conversation has one."""
        if not self.conversation or not self.chat:
            return None
        cp = self.chat.load_checkpoint(self.conversation)
        if not isinstance(cp, dict) or WORKFLOW_RESUME_KEY not in cp:
            return None
        state = cp[WORKFLOW_RESUME_KEY]
        if not isinstance(state, dict) or state.get("workflow_id") != spec.id:
            log.info("dropping a paused state of another workflow (%s)", state.get("workflow_id")
                     if isinstance(state, dict) else "?")
            self.chat.clear_checkpoint(self.conversation)
            return None
        if state.get("node_id") not in {n["id"] for n in spec.nodes}:
            self.chat.clear_checkpoint(self.conversation)
            return None
        return state
