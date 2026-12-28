"""DynamicGraph — execute a workflow defined by a JSON spec.

The spec uses **execution pins** (``exec_*``) to control traversal
order and **data pins** (``data_*``) to route typed JSON values
between nodes.

Node types are loaded from the :mod:`acai.tasks.nodes` registry.
See that module for the built-in set and instructions for adding
custom node types.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import traceback as _tb
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

from acai.tasks.graph import TaskGraph
from acai.tasks import nodes as node_registry
from acai.tasks.nodes import NodeContext
from acai.tasks.nodes_flow import loop_start_of, loop_vars

log = logging.getLogger(__name__)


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


@dataclass
class _ForEachFrame:
    """Call-stack frame for a ForEach node iteration."""
    node_id: str
    items: list
    index: int = 0
    #: values of the ``result`` pin collected after each item
    results: list = field(default_factory=list)


class _Scope:
    """Node outputs visible to a walk.  A parallel branch gets its own scope
    on top of its parent's: it reads both, writes only its own."""

    __slots__ = ("outputs", "produced_at", "parent")

    def __init__(self, parent: "_Scope | None" = None):
        self.parent = parent
        self.outputs: dict[str, dict[str, Any]] = {}
        #: step at which each node last produced its outputs (data edges in a
        #: loop take the most recent value when several feed one pin)
        self.produced_at: dict[str, int] = {}

    def lookup(self, node_id: str) -> tuple[dict | None, int]:
        s: _Scope | None = self
        while s is not None:
            if node_id in s.outputs:
                return s.outputs[node_id], s.produced_at.get(node_id, -1)
            s = s.parent
        return None, -1

    def set(self, node_id: str, out: dict, step: int) -> None:
        self.outputs[node_id] = out
        self.produced_at[node_id] = step

    def flat(self) -> tuple[dict, dict]:
        chain: list[_Scope] = []
        s: _Scope | None = self
        while s is not None:
            chain.append(s)
            s = s.parent
        outs: dict = {}
        seqs: dict = {}
        for s in reversed(chain):
            outs.update(s.outputs)
            seqs.update(s.produced_at)
        return outs, seqs

    def merge_up(self) -> None:
        if self.parent is None:
            return
        for k, v in self.outputs.items():
            self.parent.set(k, v, self.produced_at.get(k, -1))


class _Sink:
    """Reply text streamed by a walk (each parallel branch has its own; they
    are appended in branch order at the join)."""

    __slots__ = ("text", "reasoning")

    def __init__(self) -> None:
        self.text = ""
        self.reasoning = ""


@dataclass
class _Run:
    """State shared by every walk of one workflow run."""
    spec: "WorkflowSpec"
    work: dict
    max_steps: int
    unbounded: bool
    budget_seconds: float
    budget_tokens: int
    t0: float
    has_pauses: bool = False
    step: int = 0
    #: why the run stopped: "" (still going / dead end), output, error,
    #: abort, steps, budget
    stop: str = ""
    final_override: tuple[str, str] | None = None
    final_saved: bool = False


#: Node settings any node accepts; the executor applies them, nodes never
#: see them.  See :class:`_RunSettings`.
RUN_SETTINGS = node_registry.RUN_SETTINGS


@dataclass
class _RunSettings:
    on_error: str = "stop"          # stop | continue | branch
    retries: int = 0
    retry_delay: float = 1.0
    fallback_providers: tuple[str, ...] = ()
    provider: str = ""              # side-task provider for this node
    provider_model: str = ""

    @classmethod
    def of(cls, values: dict) -> "_RunSettings":
        fb = values.get("fallback_providers") or ()
        if isinstance(fb, str):
            fb = [p.strip() for p in fb.split(",")]
        on_error = str(values.get("on_error") or "stop")
        delay = values.get("retry_delay")
        return cls(
            on_error=on_error if on_error in ("stop", "continue", "branch") else "stop",
            retries=min(10, _int_or_none(values.get("retries")) or 0),
            retry_delay=1.0 if delay in (None, "") else _float_or_zero(delay),
            fallback_providers=tuple(str(p) for p in fb if str(p).strip()),
            provider=str(values.get("provider") or ""),
            provider_model=str(values.get("provider_model") or ""),
        )

    def attempts(self) -> list[str]:
        """The provider of each attempt ("" = the run's own)."""
        return [self.provider] * (1 + self.retries) + list(self.fallback_providers)


def _work_for(work: dict, provider: str, model: str) -> dict:
    """The work dict a node sees: the run's, or a copy routed to *provider*."""
    if not provider:
        return work
    override = {"name": provider}
    if model:
        override["model"] = model
    return {**work, "provider_override": override}


def _merge_back(work: dict, node_work: dict) -> None:
    """Keys a node set on its routed copy of the work dict go back to the run."""
    if node_work is work:
        return
    for k, v in node_work.items():
        if k == "provider_override":
            continue
        if k not in work or work[k] is not v:
            work[k] = v


def _pin_name(handle: str) -> str:
    return handle.removeprefix("data_") if handle.startswith("data_") else handle


def _has_input(spec: "WorkflowSpec", node_id: str, pin: str) -> bool:
    return any(_pin_name(e.get("targetHandle", "")) == pin for e in spec.data_inputs(node_id))


def _branch_index(handle: str) -> int:
    try:
        return int(str(handle).rsplit("_", 1)[-1])
    except ValueError:
        return 0


def _truthy(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() not in ("", "false", "0", "no", "off", "none", "null")
    return bool(value) if value is not None else True


def _as_list(value: Any) -> list:
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (json.JSONDecodeError, TypeError):
            return [value] if value else []
        return parsed if isinstance(parsed, list) else [parsed]
    return list(value) if value else []


def _preview(node_out: dict) -> str:
    for v in node_out.values():
        if isinstance(v, str):
            return v[:200]
        if isinstance(v, (dict, list, int, float, bool)):
            try:
                return json.dumps(v, ensure_ascii=False)[:200]
            except (TypeError, ValueError):
                continue
    return ""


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

def _early_start_hooks(spec: Any) -> Any:
    """Hooks an *Accumulate* consults before starting a read-only tool call
    while the model still streams, or None for no early start: the workflow
    must run tool calls (*Run Tool Calls*), none of them asking before every
    tool or running calls one by one."""
    from acai.tasks.hooks import ApprovalHook, HookChain
    runners = [n for n in spec.nodes if n.get("type") == "run_tool_calls"]
    if not runners:
        return None
    for n in runners:
        d = n.get("data") or {}
        if str(d.get("approval", "none")) == "all" or d.get("parallel") is False:
            return None
    return HookChain([ApprovalHook({"mode": "risky"})]), None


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
            async for event in self._resume_from_checkpoint(work):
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

        start_data = start.get("data") or {}
        max_steps = spec.max_steps
        if max_steps is None:
            max_steps = _int_or_none(start_data.get("max_steps"))
        if max_steps is None:
            max_steps = len(spec.nodes) * 4 + 20
        unbounded = max_steps == 0
        if unbounded:
            max_steps = UNBOUNDED_STEP_CEILING
        t0 = time.monotonic()
        work["_started_at"] = t0
        run = _Run(
            spec=spec, work=work, max_steps=max_steps, unbounded=unbounded,
            budget_seconds=_float_or_zero(start_data.get("budget_seconds")),
            budget_tokens=int(_float_or_zero(start_data.get("budget_tokens"))),
            t0=t0,
            has_pauses=any(getattr(node_registry.get(n.get("type", "")), "pauses", False)
                           for n in spec.nodes),
        )
        scope = _Scope()
        sink = _Sink()
        foreach_stack: list[_ForEachFrame] = []
        current_id: str | None = start["id"]

        if resume is not None:
            scope.outputs = {k: dict(v) for k, v in (resume.get("outputs") or {}).items()}
            scope.produced_at = {k: int(v) for k, v in (resume.get("produced_at") or {}).items()}
            work["_variables"] = dict(resume.get("variables") or {})
            foreach_stack = [_ForEachFrame(**f) for f in resume.get("foreach") or []]
            sink.text = str(resume.get("final_text", ""))
            current_id = resume.get("node_id")
            # Answers given while the run was parked (Approvals page / chat).
            self.preset_answers.update(
                {str(k): str(v) for k, v in (resume.get("answers") or {}).items()})
            yield {"event_type": "workflow_resume",
                   "data": {"workflow_id": spec.id, "node_id": current_id}}

        from acai.tasks.events import Dispatcher, EventHook

        self._events = Dispatcher(self, spec, run, scope)
        self._git_result = None
        if any(self._events.any_for(e) for e in
               ("tool.before", "tool.after", "llm.before", "llm.after")):
            self._event_hook = EventHook(self._events)
        is_task = bool(work.get("task_id"))
        self._early_hooks = _early_start_hooks(spec)
        failure = ""
        try:
            if resume is None:
                for name, payload in (("workflow.start", {"message": work.get("message", "")}),
                                      ("task.start", self._task_payload(work))):
                    if name == "task.start" and not is_task:
                        continue
                    _, evs = await self._events.fire(name, payload)
                    for ev in evs:
                        yield ev
            async for event in self._walk(run, scope, current_id, sink,
                                          foreach_stack=foreach_stack):
                if event.get("event_type") == "error" and not failure:
                    failure = str((event.get("data") or {}).get("message", "") or "error")
                yield event
        finally:
            self._early_hooks = None
            self._event_hook = None
            self.cancel_early()

        if run.stop in ("error", "abort"):
            # The end handlers still run after an error (``ok`` false; a
            # Stop by the user runs none), then the run ends.
            if run.stop == "error":
                async for ev in self._fire_end(work, sink.text, False,
                                               failure or "the workflow failed"):
                    yield ev
            self._events = None
            return
        if run.stop == "steps":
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
        if run.stop == "budget":
            yield self._error_event("Workflow budget exhausted; stopping.")

        # -- persist final response to conversation ----------------------
        final_text = sink.text
        if run.final_override is not None:
            if not run.final_saved:
                from acai.tasks.graph import CompletedAcc
                self._save_response(CompletedAcc(
                    text=run.final_override[0], reasoning=run.final_override[1],
                ))
            final_text = run.final_override[0]
        elif final_text and self.conversation:
            msg: dict = {"role": "assistant", "content": final_text}
            if sink.reasoning:
                msg["reasoning"] = sink.reasoning
            if getattr(self.audit, "request_id", ""):
                msg["audit_id"] = self.audit.request_id  # for UI feedback
            self.chat.append(self.conversation, msg)

        self.final_text = final_text
        yield {
            "event_type": "workflow_end",
            "data": {"workflow_id": spec.id, "output": final_text[:500]},
        }
        ok = run.stop not in ("steps", "budget")
        async for ev in self._fire_end(work, final_text, ok,
                                       "" if ok else f"the workflow stopped ({run.stop})"):
            yield ev
        if is_task and self._events is not None and self._events.any_for("task.end"):
            git = self._git_result  # the workflow's own task.end handlers did it
        else:
            git = await self._finalize_git(work)
        self._events = None
        yield self._done_event(git)

    @staticmethod
    def _task_payload(work: dict) -> dict:
        wt = str(work.get("worktree", "") or "")
        branch = ""
        if wt:
            import subprocess
            try:
                branch = subprocess.run(["git", "branch", "--show-current"], cwd=wt,
                                        capture_output=True, text=True, timeout=5).stdout.strip()
            except (OSError, subprocess.SubprocessError):
                branch = ""
        return {"task_id": str(work.get("task_id", "") or ""),
                "title": str(work.get("title", "") or ""),
                "project": str(work.get("project", "") or ""),
                "worktree": wt, "branch": branch}

    async def _fire_end(self, work: dict, text: str, ok: bool, error: str):
        """Fire ``workflow.end`` (and ``task.end`` for a task run)."""
        events_ = getattr(self, "_events", None)
        if events_ is None:
            return
        _, evs = await events_.fire("workflow.end", {"text": text, "ok": ok, "error": error})
        for ev in evs:
            yield ev
        if work.get("task_id"):
            _, evs = await events_.fire("task.end", {**self._task_payload(work), "text": text,
                                                     "ok": ok, "error": error})
            for ev in evs:
                yield ev

    # ------------------------------------------------------------------
    # The walk: follow exec pins from a node until a dead end
    # ------------------------------------------------------------------

    @staticmethod
    def _source_outputs(spec: WorkflowSpec, scope: _Scope, node_id: str,
                        depth: int = 0) -> tuple[dict | None, int]:
        """Outputs of *node_id* as seen now: what it produced, or, for a pure
        node (Expression), its value computed from its current inputs (the
        newest step among them is its age)."""
        try:
            node = spec.node(node_id)
        except KeyError:
            return None, -1
        nt = node_registry.get(node.get("type", ""))
        if nt is None or not getattr(nt, "pure", False):
            return scope.lookup(node_id)
        if depth > 32:
            raise ValueError(f"pure nodes nest too deep (cycle at '{node_id}'?)")
        data = node.get("data") or {}
        if node.get("type") == "get_variable":  # the value its Set Variable is fed
            from acai.tasks.nodes_flow import variable_name, variable_setter
            name = variable_name(data)
            setter = variable_setter({"nodes": spec.nodes}, name)
            if setter is None:
                raise ValueError(f"variable '{name}' has no single Set Variable")
            return DynamicGraph._source_outputs(spec, scope, setter, depth + 1)
        inputs = DynamicGraph._resolve_inputs(spec, scope, node_id, data, _depth=depth + 1)
        seq = -1
        for edge in spec.data_inputs(node_id):
            _, s = DynamicGraph._source_outputs(spec, scope, edge["source"], depth + 1)
            seq = max(seq, s)
        try:
            return nt.evaluate(data, inputs), seq
        except Exception as exc:
            raise ValueError(f"{node.get('type')} '{node_id}': {type(exc).__name__}: {exc}") from None

    @staticmethod
    def _resolve_inputs(spec: WorkflowSpec, scope: _Scope, node_id: str,
                        data: dict, _depth: int = 0) -> dict[str, Any]:
        """Data-pin values for *node_id*: wired pins (newest value wins when
        several edges feed one pin), then the node's inline data."""
        resolved: dict[str, Any] = {}
        resolved_seq: dict[str, int] = {}
        connected: set[str] = set()
        for edge in spec.data_inputs(node_id):
            pin_name = _pin_name(edge.get("targetHandle", ""))
            connected.add(pin_name)
            out, seq = DynamicGraph._source_outputs(spec, scope, edge["source"], _depth)
            src_pin = _pin_name(edge.get("sourceHandle", ""))
            if out is None or src_pin not in out:
                continue
            if pin_name in resolved and seq < resolved_seq.get(pin_name, -1):
                continue  # an older value from the other side of a loop
            resolved[pin_name] = out[src_pin]
            resolved_seq[pin_name] = seq
        for key, value in data.items():
            if key == "label" or key in resolved or key in connected:
                continue
            resolved[key] = value
        return resolved

    async def _walk(  # noqa: C901
        self,
        run: _Run,
        scope: _Scope,
        current_id: str | None,
        sink: _Sink,
        *,
        foreach_stack: list[_ForEachFrame],
        branch: str = "",
    ) -> AsyncIterator[dict]:
        """Execute nodes from *current_id*, following exec edges, until a dead
        end (with For Each frames popped), an Output node, an error, the step
        cap or a budget.  Why it stopped is left in ``run.stop`` (empty for a
        dead end).  *branch* is set inside a Parallel branch: an Output node
        then only ends the branch, and pausing nodes save no resume point
        (the fork saved one at itself)."""
        spec, work = run.spec, run.work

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

        #: target handle of the exec edge that led to the current node
        #: (Loop End's ``exec_break``)
        entry = [""]

        def _follow(node_id: str, handle: str) -> tuple[str | None, dict | None]:
            nexts = spec.exec_edges(node_id, handle)
            if not nexts:
                entry[0] = ""
                return None, None
            entry[0] = str(nexts[0].get("targetHandle") or "")
            return nexts[0]["target"], _edge_event(nexts[0])

        while True:
            if run.stop:
                return
            if run.step >= run.max_steps:
                run.stop = "steps"
                return
            if run.budget_seconds and time.monotonic() - run.t0 > run.budget_seconds:
                run.stop = "budget"
                yield {"event_type": "budget_limit", "data": {
                    "kind": "time", "limit": run.budget_seconds,
                    "elapsed": round(time.monotonic() - run.t0, 2),
                }}
                return
            used_tokens = (int(self.usage.get("input_tokens", 0))
                           + int(self.usage.get("output_tokens", 0)))
            if run.budget_tokens and used_tokens > run.budget_tokens:
                run.stop = "budget"
                yield {"event_type": "budget_limit", "data": {
                    "kind": "tokens", "limit": run.budget_tokens, "used": used_tokens,
                }}
                return
            step = run.step
            run.step += 1

            if current_id is None:
                # Dead end: next item of the innermost For Each, or done.
                if not foreach_stack:
                    return
                frame = foreach_stack[-1]
                if _has_input(spec, frame.node_id, "result"):
                    frame.results.append(
                        self._resolve_inputs(spec, scope, frame.node_id, {}).get("result"))
                frame.index += 1
                if frame.index < len(frame.items):
                    scope.set(frame.node_id, {
                        "item": frame.items[frame.index], "index": frame.index,
                        "results": list(frame.results),
                    }, step)
                    current_id, ev = _follow(frame.node_id, "exec_body")
                    if ev:
                        yield ev
                    if current_id is None:
                        foreach_stack.pop()
                else:
                    foreach_stack.pop()
                    prev, _ = scope.lookup(frame.node_id)
                    scope.set(frame.node_id, {**(prev or {}), "results": list(frame.results)},
                              step)
                    current_id, ev = _follow(frame.node_id, "exec_then")
                    if ev:
                        yield ev
                continue

            node = spec.node(current_id)
            ntype = node.get("type", "")
            data = node.get("data") or {}
            node_label = data.get("label", current_id)
            try:
                resolved = self._resolve_inputs(spec, scope, current_id, data)
            except ValueError as exc:  # a pure node (Expression) feeding it failed
                yield self._error_event(f"Inputs of node '{current_id}': {exc}")
                run.stop = "error"
                return
            settings = _RunSettings.of(resolved)

            # -- For Each: handled by the executor, not the node ----------
            if ntype == "for_each":
                array = _as_list(resolved.get("array"))
                yield {"event_type": "node_start", "data": {
                    "node_id": current_id, "type": ntype, "label": node_label}}
                self.audit.record("node.exec", phase="node", node_id=current_id,
                                  node_type=ntype, label=node_label, items=len(array),
                                  duration_ms=0)
                if not array:
                    scope.set(current_id, {"item": None, "index": 0, "results": []}, step)
                    yield {"event_type": "node_end", "data": {
                        "node_id": current_id, "type": ntype,
                        "output_preview": "(empty array)"}}
                    current_id, ev = _follow(current_id, "exec_then")
                else:
                    scope.set(current_id, {"item": array[0], "index": 0, "results": []}, step)
                    foreach_stack.append(_ForEachFrame(node_id=current_id, items=array))
                    yield {"event_type": "node_end", "data": {
                        "node_id": current_id, "type": ntype,
                        "output_preview": f"{len(array)} items"}}
                    current_id, ev = _follow(current_id, "exec_body")
                if ev:
                    yield ev
                continue

            # -- Loop Start / Loop End: a loop with state -----------------
            if ntype in ("loop_start", "loop_end"):
                yield {"event_type": "node_start", "data": {
                    "node_id": current_id, "type": ntype, "label": node_label}}
                broke = entry[0] == "exec_break"
                if ntype == "loop_start":
                    state = {v: resolved.get(f"init_{v}") for v in loop_vars(data)}
                    scope.set(current_id, {**state, "index": 0}, step)
                    yield {"event_type": "node_end", "data": {
                        "node_id": current_id, "type": ntype,
                        "output_preview": _preview(state) if state else "iteration 1"}}
                    current_id, ev = _follow(current_id, "exec_body")
                    if ev:
                        yield ev
                    continue
                start = loop_start_of(current_id, data, {"nodes": spec.nodes})
                cur, _ = scope.lookup(start["id"]) if start else (None, 0)
                if start is None or cur is None:
                    yield self._error_event(
                        f"Loop End '{current_id}' has no Loop Start" if start is None else
                        f"Loop End '{current_id}' was reached before Loop Start '{start['id']}'")
                    run.stop = "error"
                    return
                sdata = start.get("data") or {}
                # an unwired next value, or one whose source has not run yet
                # (a break before it), keeps the current value
                nxt = {v: (resolved[f"next_{v}"] if f"next_{v}" in resolved
                           else cur.get(v)) for v in loop_vars(sdata)}
                index = int(cur.get("index") or 0) + 1
                try:
                    limit = max(1, int(sdata.get("max_iterations") or 10))
                except (TypeError, ValueError):
                    limit = 10
                go_on = not broke and _truthy(resolved.get("continue", True))
                if go_on and index < limit:
                    scope.set(start["id"], {**nxt, "index": index}, step)
                    yield {"event_type": "node_end", "data": {
                        "node_id": current_id, "type": ntype,
                        "output_preview": f"iteration {index + 1}"}}
                    current_id, ev = _follow(start["id"], "exec_body")
                else:
                    if go_on:
                        yield {"event_type": "warning", "data": {"node_id": current_id, "message": (
                            f"Loop '{start['id']}' stopped after max_iterations ({limit})")}}
                    scope.set(current_id, {**nxt, "iterations": index}, step)
                    yield {"event_type": "node_end", "data": {
                        "node_id": current_id, "type": ntype,
                        "output_preview": f"done after {index} iteration(s)"}}
                    current_id, ev = _follow(current_id, "exec_out")
                if ev:
                    yield ev
                continue

            # -- Parallel / Parallel For Each: branches run concurrently ---
            if ntype in ("parallel", "parallel_for_each"):
                yield {"event_type": "node_start", "data": {
                    "node_id": current_id, "type": ntype, "label": node_label}}
                save_point = run.has_pauses and not branch
                if save_point:
                    flat_out, flat_seq = scope.flat()
                    self._save_workflow_resume(spec, current_id, flat_out, flat_seq, work,
                                               foreach_stack, sink.text)
                async with self.audit.aspan("node", phase="node", node_id=current_id,
                                            node_type=ntype, label=node_label):
                    async for ev in self._fork(run, scope, node, resolved, sink, step,
                                               branch=branch):
                        yield ev
                if run.stop:
                    return
                if save_point:
                    self._clear_workflow_resume()
                out, _ = scope.lookup(current_id)
                yield {"event_type": "node_end", "data": {
                    "node_id": current_id, "type": ntype,
                    "output_preview": _preview(out or {})}}
                current_id, ev = _follow(current_id, "exec_then")
                if ev:
                    yield ev
                continue

            # -- look up node type from registry -------------------------
            node_type = node_registry.get(ntype)
            if node_type is None:
                yield self._error_event(
                    f"Unknown node type '{ntype}' on node '{current_id}'",
                )
                run.stop = "error"
                return

            yield {
                "event_type": "node_start",
                "data": {"node_id": current_id, "type": ntype,
                         "label": node_label},
            }

            # Nodes that wait for the user (Ask User, Approve) can be resumed
            # after a disconnect: save where we are first.
            pauses = bool(getattr(node_type, "pauses", False)) and not branch
            if pauses:
                flat_out, flat_seq = scope.flat()
                self._save_workflow_resume(spec, current_id, flat_out, flat_seq,
                                           work, foreach_stack, sink.text)

            inputs = {k: v for k, v in resolved.items() if k not in RUN_SETTINGS}
            attempts = settings.attempts()
            node_out: dict[str, Any] = {}
            error, trace = "", ""
            events_ = getattr(self, "_events", None)
            on_node_error = bool(events_ and events_.any_for("node.error"))
            route_override = ""
            handler_retries = 0
            while True:  # once, and again for each retry a node.error handler asks
                for attempt, provider in enumerate(attempts):
                    last = attempt == len(attempts) - 1
                    # Errors are caught (not shown) while another attempt, an
                    # error route or a node.error handler is left.
                    catch = not last or settings.on_error != "stop" or on_node_error
                    if attempt:
                        yield {"event_type": "node_retry", "data": {
                            "node_id": current_id, "attempt": attempt,
                            "provider": provider or "", "error": error[:500]}}
                        if provider == attempts[0] and settings.retry_delay:
                            await asyncio.sleep(settings.retry_delay * (2 ** (attempt - 1)))
                    node_work = _work_for(work, provider, settings.provider_model)
                    ctx = NodeContext(graph=self, node_id=current_id, data=data,
                                      inputs=dict(inputs), work=node_work)
                    mark = (len(sink.text), len(sink.reasoning))
                    node_out, error, trace = {}, "", ""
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
                                    if evt == "error" and catch:
                                        error = str((edata.get("data") or {}).get("message")
                                                    or "node reported an error")
                                        continue
                                    if evt == "token":
                                        sink.text += (edata.get("data", {}).get("token", ""))
                                    elif evt == "reasoning":
                                        sink.reasoning += (edata.get("data", {}).get("token", ""))
                                    yield edata
                                elif etype == "warning":
                                    yield {"event_type": "warning", "data": edata}
                    except Exception as exc:
                        log.exception("node %s failed", current_id)
                        error = f"{type(exc).__name__}: {exc}"
                        trace = _tb.format_exc()
                    finally:
                        _merge_back(work, node_work)
                    if node_out.get("_abort") and catch and not error:
                        error = "the node stopped the workflow"
                    if not error:
                        break
                    sink.text, sink.reasoning = sink.text[:mark[0]], sink.reasoning[:mark[1]]
                if error and on_node_error and handler_retries < 10:
                    changes, evs = await events_.fire("node.error", {
                        "node_id": current_id, "node_type": ntype, "error": error,
                        "attempt": handler_retries + 1})
                    for ev in evs:
                        yield ev
                    action = changes.get("action", "")
                    if action == "retry":
                        handler_retries += 1
                        delay = _float_or_zero(changes.get("delay"))
                        provider = str(changes.get("provider") or settings.provider or "")
                        yield {"event_type": "node_retry", "data": {
                            "node_id": current_id, "attempt": handler_retries,
                            "provider": provider, "error": error[:500], "by": "node.error"}}
                        if delay > 0:
                            await asyncio.sleep(min(delay, 3600.0))
                        attempts = [provider]
                        continue
                    if action in ("continue", "stop"):
                        route_override = action
                break

            if error:
                route = route_override or settings.on_error
                if route == "branch" and not spec.exec_edges(current_id, "exec_error"):
                    route = "stop"
                if route in ("branch", "continue"):
                    yield {"event_type": "warning", "data": {
                        "message": f"Node '{current_id}' ({ntype}) failed: {error}",
                        "node_id": current_id}}
                    scope.set(current_id, {"error": error}, step)
                    if pauses:
                        self._clear_workflow_resume()
                    yield {"event_type": "node_end", "data": {
                        "node_id": current_id, "type": ntype,
                        "output_preview": f"error: {error[:180]}", "error": error}}
                    current_id, ev = _follow(
                        current_id, "exec_error" if route == "branch" else "exec_out")
                    if ev:
                        yield ev
                    continue
                if trace or catch:
                    # An exception, or an error the retries swallowed.
                    if foreach_stack:
                        yield {"event_type": "warning", "data": {"message": (
                            f"Node '{current_id}' ({ntype}) failed "
                            f"during ForEach iteration: {error}")}}
                        current_id = None
                        continue
                    yield self._error_event(
                        f"Node '{current_id}' ({ntype}) failed: {error}", trace or None)
                    run.stop = "error"
                    return

            scope.set(current_id, node_out, step)
            if pauses:
                self._clear_workflow_resume()

            if "_final_text" in node_out:
                run.final_override = (
                    str(node_out.get("_final_text") or ""),
                    str(node_out.get("_final_reasoning") or ""),
                )
                run.final_saved = bool(node_out.get("_final_saved"))
            if node_out.get("_final_reset"):
                # Text streamed so far was saved by the node (e.g. the text
                # before a tool round); only what follows is the final reply.
                sink.text, sink.reasoning = "", ""
                run.final_override = None
                run.final_saved = False
            if node_out.get("_final_append"):
                # Add to the reply built so far (e.g. a summary after a report).
                prev_text, prev_reasoning = run.final_override or ("", "")
                run.final_override = (prev_text + str(node_out["_final_append"]),
                                      prev_reasoning)
                run.final_saved = False
            if node_out.get("_abort"):
                # The node already reported the error; stop without ``done``.
                run.stop = "abort"
                return

            node_end_data: dict[str, Any] = {
                "node_id": current_id, "type": ntype,
                "output_preview": _preview(node_out),
            }
            if ntype == "output":
                node_end_data["final_output"] = sink.text
            yield {"event_type": "node_end", "data": node_end_data}

            # -- output node → stop execution (a branch: end the branch) ---
            if ntype == "output":
                if not branch:
                    run.stop = "output"
                return

            # -- follow exec edge to the next node -----------------------
            # A node picks its exec output with ``_exec`` (branch nodes);
            # ``_condition`` is the Condition node's older spelling.
            if node_out.get("_exec"):
                handle = str(node_out["_exec"])
            elif "_condition" in node_out:
                handle = "exec_true" if node_out.get("_condition", True) else "exec_false"
            else:
                handle = "exec_out"
            current_id, ev = _follow(current_id, handle)
            if ev:
                yield ev

    # ------------------------------------------------------------------
    # Fork / join
    # ------------------------------------------------------------------

    async def _fork(self, run: _Run, scope: _Scope, node: dict, resolved: dict,
                    sink: _Sink, step: int, *, branch: str) -> AsyncIterator[dict]:
        """Run a Parallel node's branches (or a Parallel For Each body per item)
        at the same time, then join: branch outputs are merged into *scope*
        (Parallel) or collected from the ``result`` pin (Parallel For Each)."""
        spec = run.spec
        nid = node["id"]
        jobs: list[tuple[str, str, _Scope, _Sink]] = []
        if node.get("type") == "parallel":
            edges = [e for e in spec.outgoing(nid)
                     if e.get("type") == "exec"
                     and str(e.get("sourceHandle", "")).startswith("exec_branch_")]
            edges.sort(key=lambda e: _branch_index(e.get("sourceHandle", "")))
            for e in edges:
                tag = f"{branch}/{nid}:{_branch_index(e['sourceHandle'])}".lstrip("/")
                jobs.append((tag, e["target"], _Scope(scope), _Sink()))
            limit = max(1, len(jobs))
        else:
            items = _as_list(resolved.get("array"))
            body = spec.exec_edges(nid, "exec_body")
            limit = max(1, _int_or_none(resolved.get("concurrency")) or 4)
            if body:
                for i, item in enumerate(items):
                    child = _Scope(scope)
                    child.set(nid, {"item": item, "index": i}, step)
                    tag = f"{branch}/{nid}:{i}".lstrip("/")
                    jobs.append((tag, body[0]["target"], child, _Sink()))

        async for ev in self._run_branches(run, jobs, limit):
            yield ev
        if run.stop:
            return

        for _tag, _target, child, csink in jobs:
            sink.text += csink.text
            sink.reasoning += csink.reasoning
        if node.get("type") == "parallel":
            for _tag, _target, child, _ in jobs:
                child.merge_up()
            scope.set(nid, {"branches": len(jobs)}, run.step)
        else:
            results = [self._resolve_inputs(spec, child, nid, {}).get("result")
                       for _tag, _target, child, _ in jobs]
            scope.set(nid, {"results": results, "count": len(results),
                            "item": None, "index": len(results)}, run.step)

    async def _run_branches(self, run: _Run, jobs: list, limit: int) -> AsyncIterator[dict]:
        if not jobs:
            return
        queue: asyncio.Queue = asyncio.Queue()
        done = object()
        failures: list[BaseException] = []
        sem = asyncio.Semaphore(limit)

        async def go(tag: str, target: str, child: _Scope, csink: _Sink) -> None:
            try:
                async with sem:
                    if run.stop:
                        return
                    async for ev in self._walk(run, child, target, csink,
                                               foreach_stack=[], branch=tag):
                        queue.put_nowait(ev if "branch" in ev else {**ev, "branch": tag})
            except asyncio.CancelledError:
                raise
            except BaseException as exc:  # an error, or RunParked: re-raised after the join
                failures.append(exc)
            finally:
                queue.put_nowait(done)

        tasks = [asyncio.create_task(go(*job)) for job in jobs]
        remaining = len(tasks)
        try:
            while remaining:
                ev = await queue.get()
                if ev is done:
                    remaining -= 1
                    if failures or run.stop in ("error", "abort"):
                        for t in tasks:
                            if not t.done():
                                t.cancel()
                    continue
                yield ev
        finally:
            for t in tasks:
                if not t.done():
                    t.cancel()
        if failures:
            raise failures[0]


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
            "foreach": [{"node_id": f.node_id, "items": f.items, "index": f.index,
                         "results": [r for r in f.results if _jsonable(r)]}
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
