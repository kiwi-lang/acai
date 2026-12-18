"""Triggers (scheduled / fired runs) and permission rules."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from acai.orchestrator import transport
from acai.orchestrator.permissions import ACTIONS, PermissionStore, Rule
from acai.orchestrator.routes import RouterDeps
from acai.orchestrator.triggers import Scheduler, TriggerStore, consume

log = logging.getLogger(__name__)


async def _json_body(request: Request) -> dict:
    try:
        body = await request.json()
    except (json.JSONDecodeError, ValueError):
        return {}
    return body if isinstance(body, dict) else {}


def create_automation_router(deps: RouterDeps, conversations_router) -> tuple[APIRouter, Scheduler]:
    router = APIRouter()
    workspace = deps.config.workspace
    triggers = TriggerStore(workspace)
    permissions = PermissionStore(workspace)
    tracker = deps.tracker

    def start(data: dict):
        started = conversations_router.start_converse(data)
        if not isinstance(started, tuple) or started[0] is None:
            return started
        events, conversation = started
        events = transport.detached(conversations_router.then_queued(events, data, conversation),
                                    tracker=tracker, stream_id=conversation)
        return events, conversation

    async def run(events, conversation: str) -> str:
        return await consume(events)

    scheduler = Scheduler(triggers, start, run)

    # -- triggers ---------------------------------------------------------
    @router.get("/triggers")
    async def list_triggers():
        scheduler.ensure_started()
        return [asdict(t) for t in triggers.list()]

    @router.get("/triggers/{tid}")
    def get_trigger(tid: str):
        t = triggers.get(tid)
        if t is None:
            return JSONResponse({"error": "not found"}, status_code=404)
        return asdict(t)

    @router.put("/triggers/{tid}")
    async def put_trigger(tid: str, request: Request):
        body = await _json_body(request)
        body["id"] = tid
        try:
            t = triggers.put(body)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        scheduler.ensure_started()
        return asdict(t)

    @router.delete("/triggers/{tid}")
    def delete_trigger(tid: str):
        return {"deleted": triggers.delete(tid)}

    @router.post("/triggers/{tid}/fire")
    async def fire_trigger(tid: str, request: Request):
        """Run a trigger now (a webhook): body ``{payload?, message?}``."""
        t = triggers.get(tid)
        if t is None:
            return JSONResponse({"error": "not found"}, status_code=404)
        body = await _json_body(request)
        result = scheduler.fire(t, payload=body.get("payload"), message=str(body.get("message", "")))
        if isinstance(result, dict):
            return JSONResponse(result, status_code=400)
        return {"conversation": result}

    # -- permission rules -------------------------------------------------
    @router.get("/permissions")
    def list_rules():
        return {"rules": [asdict(r) for r in permissions.rules()], "actions": list(ACTIONS)}

    @router.post("/permissions")
    async def add_rule(request: Request):
        rule = Rule.of(await _json_body(request), "user")
        if rule is None:
            return JSONResponse({"error": f"action must be one of {', '.join(ACTIONS)}"},
                                status_code=400)
        permissions.add(rule)
        return asdict(rule)

    @router.delete("/permissions/{index}")
    def delete_rule(index: int):
        return {"deleted": permissions.remove(index)}

    @router.post("/permissions/check")
    async def check_rule(request: Request):
        """Which rule decides a call: ``{tool, args, project?}``."""
        from acai.orchestrator.permissions import decide, subjects
        body = await _json_body(request)
        tool, args = str(body.get("tool", "")), body.get("args") or {}
        d = decide(permissions.rules(), tool, args, project=str(body.get("project", "")))
        return {"action": d.action or "default", "subject": d.subject,
                "subjects": subjects(tool, args)[1], "rule": asdict(d.rule) if d.rule else None}

    # -- MCP servers --------------------------------------------------------
    @router.get("/mcp/servers")
    def mcp_servers():
        from acai.orchestrator import mcp_client
        mgr = mcp_client.clients()
        return {"servers": mgr.status() if mgr else [],
                "config": f"{workspace}/mcp.json"}

    return router, scheduler
