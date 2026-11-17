"""Conversation routes — CRUD, converse (SSE streaming), context stats."""

from __future__ import annotations

import json
import logging
import os
from typing import TYPE_CHECKING, Any, Callable

from fastapi import APIRouter, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

from acai.orchestrator import transport
from acai.queue.work import TaskStatus
from acai.tasks import get_graph, list_graphs

if TYPE_CHECKING:
    from acai.orchestrator.routes import RouterDeps
    from acai.provider import ProviderScheduler

log = logging.getLogger(__name__)

# Python graph kind -> built-in blueprint that replaces it (see AGENTS.md,
# "Blueprint parity").  Override per kind with ACAI_GRAPH_<KIND>.
_BLUEPRINT_GRAPHS = {"converse": "converse", "think": "think",
                     "converse_scribe": "converse-scribe"}


async def _json_body(request: Request) -> dict:
    try:
        return await request.json()
    except Exception:
        return {}


def create_conversations_router(
    deps: RouterDeps,
    *,
    scheduler: ProviderScheduler,
    make_audit: Callable[..., Any],
) -> APIRouter:
    """Build the /conversations/* and /converse routes."""

    router = APIRouter(tags=["conversations"])
    config = deps.config
    chat = deps.chat
    queue = deps.queue
    projects = deps.projects
    agent_store = deps.agent_store
    tool_registry = deps.tool_registry
    tracker = deps.tracker
    lb = deps.load_balancer
    workflows_dir = deps.workflows_dir
    _builtin_wf_dir = deps.builtin_wf_dir

    def _default_agent_for_project(proj_name: str) -> str:
        pn = (proj_name or "").strip()
        if not pn:
            return "default"
        p = projects.get(pn)
        if p is None:
            return "refiner"
        r = (getattr(p, "refiner", "") or "").strip()
        return r or "refiner"

    def _enrich_conversation_dict(meta: dict) -> dict:
        out = dict(meta)
        pn = (out.get("project") or "").strip()
        if pn:
            p = projects.get(pn)
            if p is not None:
                out["refiner"] = (getattr(p, "refiner", "") or "").strip() or "refiner"
        return out

    @router.get("/conversations")
    def list_conversations(request: Request):
        project = request.query_params.get("project", "")
        task_id = request.query_params.get("task_id", "")
        return [_enrich_conversation_dict(m) for m in chat.list(project=project, task_id=task_id)]

    @router.post("/conversations", status_code=201)
    async def create_conversation(request: Request):
        data = await _json_body(request)
        proj = data.get("project", "")
        task_id = data.get("task_id", "")
        default_agent = _default_agent_for_project(proj)
        meta = chat.create(
            title=data.get("title", ""),
            project=proj,
            task_id=task_id,
            provider=data.get("provider", "auto"),
            agent=data.get("agent", "") or default_agent,
        )
        return _enrich_conversation_dict(meta.to_dict())

    @router.patch("/conversations/{conv_id}")
    async def update_conversation(conv_id: str, request: Request):
        data = await _json_body(request)
        allowed = {"title", "description", "provider", "agent", "tags"}
        fields = {k: v for k, v in data.items() if k in allowed}
        if not fields:
            return JSONResponse({"error": "no updatable fields"}, status_code=400)
        if "tags" in fields and isinstance(fields["tags"], str):
            fields["tags"] = [t.strip() for t in fields["tags"].split(",") if t.strip()]
        updated = chat.update_meta(conv_id, **fields)
        if updated is None:
            return JSONResponse({"error": "not found"}, status_code=404)
        return _enrich_conversation_dict(updated)

    @router.get("/conversations/{conv_id}")
    def get_conversation(conv_id: str):
        meta = chat.get_meta(conv_id)
        if meta is None:
            return JSONResponse({"error": "not found"}, status_code=404)
        return _enrich_conversation_dict(meta)

    @router.delete("/conversations/{conv_id}")
    def delete_conversation(conv_id: str):
        chat.delete(conv_id)
        return {"deleted": True}

    @router.get("/graphs")
    def get_graphs():
        graphs = list_graphs(user_facing_only=True)
        for d in (workflows_dir, _builtin_wf_dir):
            if not os.path.isdir(d):
                continue
            for entry in os.listdir(d):
                defn = os.path.join(d, entry, "definition.json")
                if not os.path.isfile(defn):
                    continue
                wf_id = entry
                if any(g["kind"] == f"workflow:{wf_id}" for g in graphs):
                    continue
                try:
                    with open(defn) as f:
                        spec = json.load(f)
                    graphs.append({
                        "kind": f"workflow:{wf_id}",
                        "label": spec.get("name", wf_id),
                        "description": spec.get("description", "Custom workflow"),
                    })
                except Exception:
                    pass
        return graphs

    def _start_converse(data: dict):
        """Validate a converse request and build its event stream.

        Returns ``(events, conversation)`` or an error ``JSONResponse``.
        Shared by the HTTP (SSE / NDJSON) and WebSocket endpoints.
        """
        message = data.get("message", "")
        conversation = data.get("conversation", "")
        project = data.get("project", "")
        task_id = data.get("task_id", "")
        provider_name = data.get("provider", "auto")
        agent_name = data.get("agent", "") or _default_agent_for_project(project)
        graph_kind = data.get("graph", "converse")
        if graph_kind in _BLUEPRINT_GRAPHS:
            # Graphs with a built-in blueprint twin run as that blueprint
            # (viewable/editable in the workflow editor).  Set e.g.
            # ACAI_GRAPH_CONVERSE=converse to use the Python graph; it is
            # also the fallback when the blueprint is missing.
            env_key = f"ACAI_GRAPH_{graph_kind.upper()}"
            alias = (os.environ.get(env_key, f"workflow:{_BLUEPRINT_GRAPHS[graph_kind]}")
                     or graph_kind)
            if alias.startswith("workflow:"):
                alias_id = alias[len("workflow:"):]
                if any(
                    os.path.isfile(os.path.join(base, alias_id, "definition.json"))
                    for base in (workflows_dir, _builtin_wf_dir) if base
                ):
                    graph_kind = alias
            else:
                graph_kind = alias

        workflow_spec = None
        workflow_dir = None
        if graph_kind.startswith("workflow:"):
            wf_id = graph_kind[len("workflow:"):]
            wf_dir = os.path.join(workflows_dir, wf_id)
            wf_path = os.path.join(wf_dir, "definition.json")
            if not os.path.isfile(wf_path):
                wf_dir = os.path.join(_builtin_wf_dir, wf_id)
                wf_path = os.path.join(wf_dir, "definition.json")
            if os.path.isfile(wf_path):
                with open(wf_path) as f:
                    workflow_spec = json.load(f)
                workflow_dir = wf_dir
                graph_kind = "workflow"
            else:
                return JSONResponse({"error": f"workflow '{wf_id}' not found"}, status_code=404)

        ephemeral = data.get("ephemeral", False)

        if not message:
            return JSONResponse({"error": "message is required"}, status_code=400)

        if ephemeral:
            import uuid as _uuid
            conversation = conversation or f"ephemeral-{_uuid.uuid4().hex[:12]}"
        elif not conversation:
            meta = chat.create(
                title=message[:80], project=project,
                task_id=task_id,
                provider=provider_name, agent=agent_name,
            )
            conversation = meta.id

        # Check if there's a pending interaction checkpoint.
        # If so, the user's message is the answer to the pending question —
        # feed it into the checkpoint so the graph resumes correctly.
        _resolved_interaction = None
        _cp = chat.load_checkpoint(conversation)
        if isinstance(_cp, dict) and _cp.get("pending_interaction"):
            _pending = _cp["pending_interaction"]
            # Append tool result to the checkpoint payload
            _cp["payload"]["messages"].append({
                "role": "tool",
                "tool_call_id": _pending.get("call_id", ""),
                "content": message,
            })
            del _cp["pending_interaction"]
            chat.save_checkpoint(conversation, _cp)
            # Persist the tool_result to conversation history
            chat.append(conversation, {
                "role": "tool_result",
                "content": message,
                "name": _pending.get("tool_name", ""),
            })
            _resolved_interaction = _pending.get("tool_name", "")
        else:
            # No pending interaction — clear any stale checkpoint and start fresh.
            chat.clear_checkpoint(conversation)
            chat.append(conversation, {"role": "user", "content": message})

        model_slug = data.get("model", "")

        provider_override = None
        if provider_name and provider_name != "auto":
            prov = config.get_provider(provider_name)
            if prov:
                provider_override = {"name": prov.name}
                if model_slug:
                    provider_override["model"] = model_slug

        enable_thinking = data.get("enable_thinking")

        resolved_provider = (
            config.get_provider(provider_name) if provider_name and provider_name != "auto"
            else config.active_provider()
        ) or config.active_provider()

        work = {
            "message": message,
            "conversation": conversation,
            "agent": agent_name,
            "project": project,
            "spec_path": chat._msg_path(conversation),
            "stream_id": conversation,
            "provider_override": provider_override,
            "provider": provider_name,
            "model": model_slug or resolved_provider.model_slug,
            "enable_thinking": enable_thinking,
        }
        if task_id:
            work["task_id"] = task_id
        if workflow_spec:
            work["workflow_spec"] = workflow_spec
        if workflow_dir:
            work["workflow_dir"] = workflow_dir

        extra_ctx = data.get("context")
        if not isinstance(extra_ctx, dict):
            extra_ctx = {}
        if task_id:
            task_obj = queue.get(task_id)
            if task_obj:
                extra_ctx["current_task"] = {
                    "id": task_obj.id,
                    "title": task_obj.title,
                    "description": task_obj.description or "",
                    "kind": task_obj.kind,
                    "status": task_obj.status,
                    "priority": task_obj.priority,
                    "agent": task_obj.agent or "",
                }
        if extra_ctx:
            work["extra_context"] = extra_ctx

        audit = make_audit(
            "converse", conversation=conversation,
            agent=agent_name, project=project,
            graph=graph_kind,
        )

        preamble = [transport.event("meta", {"conversation": conversation})]
        # If we just resolved a pending interaction, tell the frontend
        # so it can mark the question widget as answered.
        if _resolved_interaction:
            preamble.append(transport.event("tool_end", {
                "conversation": conversation,
                "tool_name": _resolved_interaction,
                "result_preview": message[:2000],
            }))

        def _make_graph(worker):
            return get_graph(
                graph_kind, worker, work,
                agent_store=agent_store,
                chat=chat,
                config=config,
                tracker=tracker,
                projects=projects,
                tool_registry=tool_registry,
                audit=audit,
                task_runner=deps.task_runner,
                input_queue=deps.input_queue,
            )

        events = transport.graph_events(
            lb=lb, make_graph=_make_graph, work=work, audit=audit,
            preamble=preamble, label="converse",
        )
        return events, conversation

    @router.post("/converse")
    async def agent_converse(request: Request):
        started = _start_converse(await _json_body(request))
        if isinstance(started, JSONResponse):
            return started
        events, conversation = started
        return transport.stream_response(
            events, transport.negotiate(request),
            headers={"X-Conversation": conversation},
        )

    @router.websocket("/converse/ws")
    async def agent_converse_ws(websocket: WebSocket):
        """Converse over a WebSocket.

        Client → server JSON messages:
          ``{"type": "converse", ...same body as POST /converse}`` starts a turn;
          ``{"type": "cancel"}`` stops the running turn.
        Server → client: ``{"id", "event", "data"}`` per graph event (same
        events as the SSE stream), ``{"event": "keepalive"}`` during silence,
        and ``{"event": "cancelled"}`` after a cancel.  One turn at a time;
        the socket stays open for the next one.
        """
        import asyncio

        await websocket.accept()
        inbox: asyncio.Queue = asyncio.Queue()

        async def _reader():
            try:
                while True:
                    await inbox.put(await websocket.receive_json())
            except WebSocketDisconnect:
                await inbox.put(None)
            except Exception as exc:  # malformed JSON etc.
                await inbox.put({"type": "_invalid", "error": str(exc)})

        async def _send(evt: str, payload: dict):
            await websocket.send_text(json.dumps({"event": evt, "data": payload}))

        reader = asyncio.create_task(_reader())
        seq = 0
        nothing = object()
        pending: Any = nothing  # a message that arrived just as a turn finished
        try:
            while True:
                msg, pending = (pending if pending is not nothing else await inbox.get()), nothing
                if msg is None:
                    return
                kind = msg.get("type", "converse") if isinstance(msg, dict) else ""
                if kind == "cancel":
                    continue  # nothing running
                if kind != "converse":
                    await _send("error", {"message": f"unknown message type {kind!r}",
                                          "detail": msg.get("error", "") if isinstance(msg, dict) else ""})
                    continue
                started = _start_converse({k: v for k, v in msg.items() if k != "type"})
                if isinstance(started, JSONResponse):
                    await _send("error", json.loads(started.body))
                    continue
                events, _conv = started
                turn = asyncio.create_task(
                    transport.send_ws(websocket, events, seq_start=seq))
                while not turn.done():
                    getter = asyncio.create_task(inbox.get())
                    done, _ = await asyncio.wait({turn, getter},
                                                 return_when=asyncio.FIRST_COMPLETED)
                    if getter in done:
                        nxt = getter.result()
                        if turn.done() and not (isinstance(nxt, dict) and nxt.get("type") == "cancel"):
                            pending = nxt
                            break
                        if nxt is None or (isinstance(nxt, dict) and nxt.get("type") == "cancel"):
                            turn.cancel()
                            try:
                                await turn
                            except (asyncio.CancelledError, Exception):
                                pass
                            if nxt is None:
                                return
                            await _send("cancelled", {})
                            break
                        await _send("error", {"message": "a turn is already running"})
                    else:
                        getter.cancel()
                if turn.done() and not turn.cancelled() and turn.exception() is None:
                    seq = turn.result()
        finally:
            reader.cancel()

    @router.get("/conversations/{conv_id}/context-stats")
    def conversation_context_stats(conv_id: str):
        messages = chat.read(conv_id)
        total_chars = sum(len(m.get("content", "")) for m in messages)
        estimated_tokens = total_chars // 4
        active = scheduler.default() or config.active_provider()
        max_context = active.context_window
        return {
            "estimated_tokens": estimated_tokens,
            "max_context": max_context,
            "message_count": len(messages),
        }

    @router.post("/conversations/{conv_id}/input")
    async def conversation_input(conv_id: str, request: Request):
        """Submit the user's answer to a pending interaction tool."""
        data = await request.json()
        text = data.get("text", "").strip()
        if not text:
            return {"ok": False, "error": "empty response"}

        input_queue = deps.input_queue
        if not input_queue or not input_queue.has_pending(conv_id):
            return {"ok": False, "error": "no pending interaction"}

        input_queue.submit_input(conv_id, {"text": text})
        return {"ok": True}

    @router.get("/conversations/{conv_id}/inflight")
    def conversation_inflight(conv_id: str):
        active_statuses = (TaskStatus.PENDING, TaskStatus.READY, TaskStatus.IN_PROGRESS)
        for status in active_statuses:
            tasks = queue.list(status=status)
            for t in tasks:
                if t.spec_path and t.spec_path.endswith("conversation.json"):
                    conv_dir = os.path.dirname(t.spec_path)
                    if os.path.basename(conv_dir) == conv_id:
                        return {"inflight": True, "task_id": t.id, "status": t.status}
        return {"inflight": False}

    return router
