"""Conversation routes — CRUD, converse (SSE streaming), context stats."""

from __future__ import annotations

import json
import logging
import os
import time
from typing import TYPE_CHECKING, Any, Callable

from fastapi import APIRouter, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

from acai.orchestrator import inbox, transport
from acai.orchestrator.approvals import (
    ANSWERED, DISMISSED, FAILED, PENDING, RESUMED, ApprovalStore, apply_answer, pending_question,
)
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
    approvals = ApprovalStore(config.workspace)
    #: background resumes (kept so they aren't garbage collected)
    _resumes: set = set()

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

    def _start_converse(data: dict, *, resume: bool = False):
        """Validate a converse request and build its event stream.

        Returns ``(events, conversation)`` or an error ``JSONResponse``.
        Shared by the HTTP (SSE / NDJSON) and WebSocket endpoints.

        With *resume* the conversation continues from its checkpoint (an
        answered parked run): no message, nothing appended, and nobody
        connected (a new question parks again).
        """
        message = data.get("message", "")
        requested_graph = data.get("graph", "converse")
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

        if not message and not resume:
            return JSONResponse({"error": "message is required"}, status_code=400)

        # A turn of this conversation is still running and waits for the
        # user (they left and came back): the message is the answer.
        if (not resume and conversation and deps.input_queue is not None
                and deps.input_queue.has_pending(conversation) is True):
            deps.input_queue.submit_input(conversation, {"text": message})
            return None, conversation

        if ephemeral:
            import uuid as _uuid
            conversation = conversation or f"ephemeral-{_uuid.uuid4().hex[:12]}"
        elif not conversation:
            meta = chat.create(
                title=(data.get("title") or message)[:80], project=project,
                task_id=task_id,
                provider=provider_name, agent=agent_name,
            )
            conversation = meta.id

        # Check if there's a pending interaction checkpoint.
        # If so, the user's message is the answer to the pending question —
        # feed it into the checkpoint so the graph resumes correctly.
        _resolved_interaction = None
        _cp = chat.load_checkpoint(conversation) if not resume else None
        _parked = approvals.pending_for(conversation) if not resume else None
        _waiting = pending_question(chat, conversation) if not resume else None
        if resume:
            pass
        elif _waiting and _waiting.get("kind") in ("approval", "workflow"):
            # The message answers the question the run waits on (a tool
            # approval or an Ask User / Approve node): the graph runs the
            # approved tool, or continues the workflow, with this answer.
            apply_answer(chat, conversation, message, _waiting.get("request_id", ""))
            if _waiting.get("kind") == "workflow":
                # (an approved tool call's result row follows its call row:
                # no user row in between)
                chat.append(conversation, {"role": "user", "content": message})
            if _parked:
                approvals.update(_parked["id"], status=ANSWERED, answer=message,
                                 answered_at=time.time(),
                                 note="answered in the conversation")
                _parked = None
        elif isinstance(_cp, dict) and _cp.get("pending_interaction"):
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
        if _parked:
            # The conversation moved on: its parked question no longer applies.
            approvals.update(_parked["id"], status=(ANSWERED if _resolved_interaction else DISMISSED),
                             answer=message if _resolved_interaction else None,
                             note="answered in the conversation" if _resolved_interaction
                             else "the conversation continued without an answer")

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
            "graph": requested_graph,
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
                input_queue=None if resume else deps.input_queue,
            )

        events = transport.graph_events(
            lb=lb, make_graph=_make_graph, work=work, audit=audit,
            preamble=preamble, label="converse",
            on_parked=lambda parked, w: approvals.add(parked, w, route="converse"),
        )
        return events, conversation

    def _deliver(conversation: str, message: str, kind: str = "steer"):
        """Put *message* in the inbox of the running turn of *conversation*:
        ``steer`` goes into the turn, ``queue`` waits for it to end (see
        :mod:`acai.orchestrator.inbox`).  None when no turn runs."""
        if not (conversation and message and transport.run_active(conversation)):
            return None
        item = inbox.add(conversation, message, kind=kind)
        return {"conversation": conversation, "delivery": kind, "id": item["id"],
                "pending": inbox.pending(conversation)}

    def _busy_delivery(data: dict):
        """How /converse delivers a message while the conversation's turn
        runs: ``queue`` by default, ``steer`` when asked; None when no turn
        runs or the turn waits on a question (the message answers it)."""
        conversation = data.get("conversation") or ""
        if not (conversation and transport.run_active(conversation)):
            return None
        delivery = data.get("delivery") or "queue"
        if delivery not in inbox.KINDS:
            return None
        if delivery == "queue" and (
                pending_question(chat, conversation)
                or (deps.input_queue is not None
                    and deps.input_queue.has_pending(conversation) is True)):
            return None
        return delivery

    async def _then_queued(events, data: dict, conversation: str):
        """The turn's events, then one more turn for the messages queued
        while it ran (and steered ones it never reached)."""
        ended_ok = False
        async for ev in events:
            et = ev.get("event_type")
            if et == "done":
                ended_ok = not (ev.get("data") or {}).get("parked")
            elif et in ("error", "parked"):
                ended_ok = False
            yield ev
        left = inbox.drain(conversation)
        if not left:
            return
        if not ended_ok:  # the turn failed or parked: keep them for later
            inbox.restore(conversation, left)
            return
        text = "\n\n".join(str(i.get("text", "")) for i in left)
        started = _start_converse({**data, "message": text, "conversation": conversation,
                                   "delivery": "queue"})
        if isinstance(started, JSONResponse):
            inbox.restore(conversation, left)
            yield transport.event("error", {"message": "could not start the queued turn; "
                                            "the messages are still queued",
                                            "conversation": conversation})
            return
        if started[0] is None:  # the text answered the question a run waits on
            return
        yield transport.event("queue_start", {"conversation": conversation, "message": text,
                                              "ids": [i.get("id") for i in left]})
        async for ev in _then_queued(started[0], data, conversation):
            yield ev

    @router.get("/conversations/{conv_id}/inbox")
    def conversation_inbox(conv_id: str):
        """Messages waiting for the running turn (or left from before a restart)."""
        return {"conversation": conv_id, "running": transport.run_active(conv_id),
                "items": inbox.items(conv_id)}

    async def _post_inbox(conv_id: str, request: Request, kind: str):
        message = str((await _json_body(request)).get("message", "")).strip()
        if not message:
            return JSONResponse({"error": "message is required"}, status_code=400)
        delivered = _deliver(conv_id, message, kind)
        if delivered is None:
            return JSONResponse({"error": "no turn is running", "conversation": conv_id},
                                status_code=409)
        return delivered

    @router.post("/conversations/{conv_id}/steer")
    async def steer_conversation(conv_id: str, request: Request):
        """Send a message into the running turn (taken at its next tool round)."""
        return await _post_inbox(conv_id, request, "steer")

    @router.post("/conversations/{conv_id}/queue")
    async def queue_conversation(conv_id: str, request: Request):
        """Queue a message: it becomes the next turn once the running one ends."""
        return await _post_inbox(conv_id, request, "queue")

    @router.post("/conversations/{conv_id}/inbox/{item_id}/steer")
    def steer_queued(conv_id: str, item_id: str):
        """Send a queued message into the running turn now."""
        item = inbox.set_kind(conv_id, item_id, "steer")
        if item is None:
            return JSONResponse({"error": "message already taken", "id": item_id},
                                status_code=409)
        return {"conversation": conv_id, "item": item}

    @router.delete("/conversations/{conv_id}/inbox/{item_id}")
    def withdraw_queued(conv_id: str, item_id: str):
        """Withdraw a waiting message."""
        item = inbox.remove(conv_id, item_id)
        if item is None:
            return JSONResponse({"error": "message already taken", "id": item_id},
                                status_code=409)
        return {"conversation": conv_id, "item": item}

    @router.post("/converse")
    async def agent_converse(request: Request):
        data = await _json_body(request)
        kind = _busy_delivery(data)
        if kind is not None:
            delivered = _deliver(data.get("conversation", ""), str(data.get("message", "")), kind)
            if delivered is not None:
                return delivered
        started = _start_converse(data)
        if isinstance(started, JSONResponse):
            return started
        events, conversation = started
        if events is None:
            # The message answered the question a running turn waits on:
            # follow that turn.
            events = transport.follow(tracker, conversation)
        else:
            # The run outlives this response: leaving the conversation (or a
            # reload) only stops the streaming; /stream/{conversation} re-attaches.
            events = transport.detached(_then_queued(events, data, conversation),
                                        tracker=tracker, stream_id=conversation)
        return transport.stream_response(
            events, transport.negotiate(request),
            headers={"X-Conversation": conversation},
        )

    @router.post("/conversations/{conv_id}/cancel")
    def cancel_conversation_run(conv_id: str):
        """Stop the conversation's running turn."""
        stopped = transport.cancel_run(conv_id)
        if deps.input_queue is not None:
            deps.input_queue.cancel(conv_id, reason="stopped")
        return {"ok": stopped}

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
                if events is None:   # answered a waiting turn: follow it
                    events = transport.follow(tracker, _conv)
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
        if input_queue and input_queue.has_pending(conv_id):
            input_queue.submit_input(conv_id, {"text": text})
            return {"ok": True}
        # The run gave up waiting and parked: answer it and resume.
        parked = approvals.pending_for(conv_id)
        if parked is None:
            return {"ok": False, "error": "no pending interaction"}
        result = _answer_parked(parked, text, note="answered in the conversation")
        if isinstance(result, JSONResponse):
            return {"ok": False, "error": json.loads(result.body).get("error", "")}
        return {"ok": True, "resumed": True, "approval": result["id"]}

    # ------------------------------------------------------------------
    # Approvals: runs parked on a question nobody could answer
    # ------------------------------------------------------------------

    def _answer_parked(rec: dict, answer: str, note: str = ""):
        """Store *answer* in the parked run and resume it in the background."""
        import asyncio

        conv = rec.get("conversation", "")
        if rec.get("status") != PENDING:
            return JSONResponse({"error": f"approval is {rec.get('status')}"}, status_code=409)
        if transport.conversation_busy(conv):
            return JSONResponse({"error": "the conversation is running; try again when it stops"},
                                status_code=409)
        if not apply_answer(chat, conv, answer, rec.get("request_id", "")):
            approvals.update(rec["id"], status=FAILED,
                             note="the conversation is no longer waiting on this question")
            return JSONResponse({"error": "the conversation is no longer waiting on this question"},
                                status_code=409)
        origin = rec.get("origin") or {}
        started = _start_converse({
            "conversation": conv,
            "graph": origin.get("graph") or "converse",
            "agent": origin.get("agent", ""),
            "project": origin.get("project", ""),
            "provider": origin.get("provider") or "auto",
        }, resume=True)
        if isinstance(started, JSONResponse):
            approvals.update(rec["id"], status=FAILED, note="could not resume: "
                             + json.loads(started.body).get("error", ""))
            return started
        events, _ = started
        rec = approvals.update(rec["id"], status=ANSWERED, answer=answer,
                               answered_at=time.time(), note=note or "answered")

        async def _drain(aid: str):
            parked_again, error, audit_id = "", "", ""
            try:
                async for ev in events:
                    et, d = ev.get("event_type"), ev.get("data") or {}
                    if et == "parked":
                        parked_again = d.get("approval", "")
                    elif et == "error":
                        error = str(d.get("message", ""))[:500]
                    elif et == "audit_complete":
                        audit_id = d.get("request_id", "")
            except Exception as exc:  # noqa: BLE001
                error = f"{type(exc).__name__}: {exc}"
                log.exception("resume of %s failed", aid)
            if error:
                approvals.update(aid, status=FAILED, note=f"resume failed: {error}",
                                 resume_audit=audit_id)
            else:
                approvals.update(aid, status=RESUMED, resume_audit=audit_id,
                                 note=(f"resumed; waiting again ({parked_again})"
                                       if parked_again else "resumed"))

        task = asyncio.get_running_loop().create_task(_drain(rec["id"]))
        _resumes.add(task)
        task.add_done_callback(_resumes.discard)
        return rec

    @router.get("/approvals")
    def list_approvals(request: Request):
        q = request.query_params
        return approvals.list(q.get("status") or None, conversation=q.get("conversation", ""))

    @router.get("/approvals/summary")
    def approvals_summary():
        return {"pending": len(approvals.list(PENDING))}

    @router.get("/approvals/{aid}")
    def get_approval(aid: str):
        rec = approvals.get(aid)
        return rec if rec is not None else JSONResponse({"error": "not found"}, status_code=404)

    @router.post("/approvals/{aid}/answer")
    async def answer_approval(aid: str, request: Request):
        """Answer a parked question: ``{"answer": "yes"}`` (or ``{"approve": true}``)."""
        data = await _json_body(request)
        rec = approvals.get(aid)
        if rec is None:
            return JSONResponse({"error": "not found"}, status_code=404)
        answer = data.get("answer")
        if answer is None and "approve" in data:
            answer = "yes" if data.get("approve") else "no"
        answer = str(answer or "").strip()
        if not answer:
            return JSONResponse({"error": "answer is required"}, status_code=400)
        return _answer_parked(rec, answer[:4000], note=str(data.get("note") or "")[:300])

    @router.post("/approvals/{aid}/dismiss")
    async def dismiss_approval(aid: str, request: Request):
        """Drop a parked question without resuming its run."""
        data = await _json_body(request)
        rec = approvals.get(aid)
        if rec is None:
            return JSONResponse({"error": "not found"}, status_code=404)
        if rec.get("status") != PENDING:
            return JSONResponse({"error": f"approval is {rec.get('status')}"}, status_code=409)
        return approvals.update(aid, status=DISMISSED,
                                note=str(data.get("note") or "dismissed")[:300])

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

    # for the automation routes (triggers start turns the same way)
    router.start_converse = _start_converse  # type: ignore[attr-defined]
    router.then_queued = _then_queued  # type: ignore[attr-defined]
    return router
