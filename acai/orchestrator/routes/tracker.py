"""Ticket tracker routes: ``/tracker/...``.

Project workflows, the board, claiming a ticket for a role, notes,
transitions and publishing a ticket's branch (push + pull request).
The tracker MCP server (``acai tracker mcp``) is a client of these routes.
"""

from __future__ import annotations

import asyncio
import json

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from acai.tracker import forge
from acai.tracker import workflow as wfmod
from acai.tracker.service import TrackerError, TrackerService, note_json
from acai.tracker.workflow import WorkflowError


async def _body(request: Request) -> dict:
    raw = await request.body()
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _err(exc: Exception) -> JSONResponse:
    status = getattr(exc, "status", 400)
    return JSONResponse({"error": str(exc)}, status_code=status)


def create_tracker_router(service: TrackerService, task_json, chat=None,
                          dispatcher=None) -> APIRouter:
    router = APIRouter(prefix="/tracker", tags=["tracker"])

    @router.get("/dispatch")
    def dispatch_status():
        """The server's runs of ACAI roles (projects with auto_run on)."""
        if dispatcher is None:
            return {"enabled": False, "runs": [], "roles": [], "held": []}
        return {"enabled": dispatcher._main is not None, **dispatcher.status()}

    def tj(task) -> dict:
        d = task_json(task)
        ext = task.ext or {}
        d["ext"] = ext
        d["branch"] = ext.get("branch", "")
        d["pr_url"] = ext.get("pr_url", "")
        d["role"] = ext.get("role", "")
        d["labels"] = ext.get("labels", [])
        return d

    def wf_json(project: str, wf) -> dict:
        return {**wf.to_dict(), "stray_states": service.stray_states(project, wf)}

    @router.get("/projects/{project}/workflow")
    def get_workflow(project: str):
        try:
            return wf_json(project, service.workflow(project))
        except TrackerError as exc:
            return _err(exc)

    @router.put("/projects/{project}/workflow")
    async def put_workflow(project: str, request: Request):
        """``{"use": "<id>"}`` picks a library workflow (``project``: its own
        copy, ``""``: the default rule); ``{"workflow": {...}}`` saves the
        graph as the project's own copy and uses it."""
        data = await _body(request)
        try:
            if isinstance(data.get("workflow"), dict):
                wf = service.save_project_workflow(project, data["workflow"])
            elif "use" in data:
                wf = service.select_workflow(project, str(data.get("use") or ""))
            else:
                return JSONResponse({"error": "give use or workflow"}, status_code=400)
            return wf_json(project, wf)
        except TrackerError as exc:
            return _err(exc)

    @router.get("/projects/{project}/workflows")
    def workflow_choices(project: str):
        try:
            return service.workflow_choices(project)
        except TrackerError as exc:
            return _err(exc)

    # -- the workflow library (templates any project can pick) ---------------

    @router.get("/workflows")
    def list_workflows():
        return {"workflows": [wf.summary() for wf in wfmod.list_templates(service.workspace)]}

    @router.get("/workflows/{wf_id}")
    def get_template(wf_id: str):
        try:
            return wfmod.load_template(service.workspace, wf_id).to_dict()
        except WorkflowError as exc:
            return JSONResponse({"error": str(exc)}, status_code=404)

    @router.put("/workflows/{wf_id}")
    async def put_template(wf_id: str, request: Request):
        """Save a workspace template (overrides a built-in of the same id)."""
        data = await _body(request)
        try:
            return wfmod.save_template(service.workspace, wf_id, data.get("workflow") or data).to_dict()
        except WorkflowError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    @router.delete("/workflows/{wf_id}", status_code=204)
    def delete_template(wf_id: str):
        try:
            wfmod.delete_template(service.workspace, wf_id)
        except WorkflowError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        return None

    @router.post("/workflows/validate")
    async def validate(request: Request):
        data = await _body(request)
        try:
            wf = wfmod.parse(data.get("workflow") or data)
        except WorkflowError as exc:
            return {"ok": False, "error": str(exc)}
        warnings = []
        for r in wf.roles.values():
            if r.runner == "acai" and not r.takes:
                warnings.append(f"role {r.name} takes no state: no ticket reaches it")
        for st in wf.targets():
            if wf.owner(st) is None and not wf.states[st].terminal:
                warnings.append(f"state {st} has no role and is not final: tickets there wait "
                                f"for a person")
        for r in wf.roles.values():
            if r.runner == "acai" and r.takes and not r.next:
                warnings.append(f"role {r.name} has no next state: when its agent names none, "
                                f"tickets go to {wf.error_state}")
        return {"ok": True, "warnings": warnings}

    @router.get("/projects/{project}/board")
    def board(project: str, request: Request):
        """Tickets grouped by state, in workflow order."""
        try:
            wf = service.workflow(project)
        except TrackerError as exc:
            return _err(exc)
        brief = request.query_params.get("brief", "").lower() in ("1", "true", "yes")
        columns: dict[str, list] = {s: [] for s in wf.states}
        for t in service.queue.list(project=project):
            d = tj(t)
            if brief:
                d = {k: d[k] for k in ("id", "title", "status", "priority", "assigned_to",
                                        "branch", "pr_url", "labels")}
            columns.setdefault(t.status, []).append(d)
        return {"project": project, "workflow": wf.name, "columns": columns}

    @router.post("/projects/{project}/tasks", status_code=201)
    async def create(project: str, request: Request):
        data = await _body(request)
        if not data.get("title"):
            return JSONResponse({"error": "title is required"}, status_code=400)
        try:
            task = service.create(
                project, data["title"], data.get("description", ""),
                state=data.get("state", ""), priority=int(data.get("priority", 0)),
                labels=data.get("labels"), author=data.get("author", ""),
                depends_on=data.get("depends_on"), source=data.get("source", ""))
        except TrackerError as exc:
            return _err(exc)
        return tj(task)

    @router.post("/projects/{project}/claim")
    async def claim(project: str, request: Request):
        """Claim the next ticket for ``role`` (or ``task_id``).  204 when
        there is none; with ``wait`` (seconds, at most 3600) the call waits
        for a ticket to arrive first."""
        data = await _body(request)
        if not data.get("role") or not data.get("agent"):
            return JSONResponse({"error": "role and agent are required"}, status_code=400)
        try:
            wait = max(0.0, min(float(data.get("wait") or 0), 3600.0))
        except (TypeError, ValueError):
            return JSONResponse({"error": "wait is a number of seconds"}, status_code=400)
        loop = asyncio.get_running_loop()
        arrived = asyncio.Event()

        def _on_change(proj: str, _state: str) -> None:
            if proj == project:
                loop.call_soon_threadsafe(arrived.set)

        service.subscribe(_on_change)
        deadline = loop.time() + wait
        try:
            while True:
                arrived.clear()
                try:
                    task = await asyncio.to_thread(
                        service.claim, project, data["role"], data["agent"],
                        task_id=data.get("task_id", ""))
                except TrackerError as exc:
                    return _err(exc)
                except WorkflowError as exc:
                    return JSONResponse({"error": str(exc)}, status_code=400)
                if task is not None:
                    return tj(task)
                left = deadline - loop.time()
                if left <= 0 or await request.is_disconnected():
                    return JSONResponse(None, status_code=204)
                try:
                    # also look every 30 s: tickets moved outside the tracker
                    await asyncio.wait_for(arrived.wait(), min(left, 30.0))
                except asyncio.TimeoutError:
                    pass
        finally:
            service.unsubscribe(_on_change)

    @router.get("/tasks/{task_id}")
    async def view(task_id: str, request: Request):
        with_pr = request.query_params.get("pr", "").lower() in ("1", "true", "yes")
        try:
            out = await asyncio.to_thread(service.view, task_id, with_pr)
        except TrackerError as exc:
            return _err(exc)
        out["task"] = tj(out["task"])
        return out

    @router.get("/tasks/{task_id}/notes")
    def notes(task_id: str):
        return [note_json(n) for n in service.queue.notes(task_id)]

    @router.post("/tasks/{task_id}/notes", status_code=201)
    async def add_note(task_id: str, request: Request):
        data = await _body(request)
        if not data.get("body"):
            return JSONResponse({"error": "body is required"}, status_code=400)
        try:
            n = service.add_note(task_id, data["body"], author=data.get("author", ""),
                                 role=data.get("role", ""), kind=data.get("kind", "comment"),
                                 data=data.get("data"))
        except TrackerError as exc:
            return _err(exc)
        return note_json(n)

    @router.post("/tasks/{task_id}/transition")
    async def transition(task_id: str, request: Request):
        data = await _body(request)
        try:
            task = service.transition(
                task_id, outcome=data.get("state") or data.get("outcome", ""),
                to=data.get("to", ""),
                author=data.get("author", ""), comment=data.get("comment", ""),
                role_name=data.get("role", ""))
        except TrackerError as exc:
            return _err(exc)
        return tj(task)

    @router.post("/tasks/{task_id}/release")
    async def release(task_id: str, request: Request):
        data = await _body(request)
        try:
            task = service.release(task_id, author=data.get("author", ""),
                                   reason=data.get("reason", ""))
        except TrackerError as exc:
            return _err(exc)
        return tj(task)

    @router.post("/tasks/{task_id}/publish")
    async def publish(task_id: str, request: Request):
        data = await _body(request)
        try:
            return await asyncio.to_thread(service.publish, task_id, draft=data.get("draft"))
        except (TrackerError, forge.ForgeError) as exc:
            return _err(exc)

    @router.get("/tasks/{task_id}/conversation")
    def conversation(task_id: str, request: Request):
        """The agent conversation of a ticket: the live one while a run is
        going (``live: true``; follow it on ``/stream/{conversation}``), else
        the saved run ``run`` (1-based, default the last one)."""
        task = service.queue.get(task_id)
        if task is None:
            return JSONResponse({"error": "not found"}, status_code=404)
        if chat is None:
            return JSONResponse({"error": "no chat store"}, status_code=500)
        runs = chat.task_history(task.project, task_id) if task.project else []
        want = request.query_params.get("run", "")
        conv = task.conversation or ""
        if not want and conv:
            try:
                live = chat.read(conv) or []
            except Exception:
                live = []
            if live:
                return {"live": True, "conversation": conv, "runs": len(runs),
                        "run": len(runs) + 1, "messages": live}
        if not runs:
            return {"live": False, "conversation": "", "runs": 0, "run": 0, "messages": []}
        idx = int(want) if want.isdigit() and 1 <= int(want) <= len(runs) else len(runs)
        return {"live": False, "conversation": "", "runs": len(runs), "run": idx,
                "messages": chat.read_task_conversation(runs[idx - 1])}

    @router.get("/tasks/{task_id}/diff")
    async def diff(task_id: str, request: Request):
        """``git diff base...branch`` of the ticket in the project repo
        (``stat=1`` for the summary only)."""
        task = service.queue.get(task_id)
        if task is None:
            return JSONResponse({"error": "not found"}, status_code=404)
        ext = task.ext or {}
        if not ext.get("branch"):
            return JSONResponse({"error": "task has no branch"}, status_code=409)
        try:
            repo = service.project_path(task.project)
            base = ext.get("base") or service.base_branch(task.project)
            rng = f"{base}...{ext['branch']}"
            stat_only = request.query_params.get("stat", "").lower() in ("1", "true")
            stat = await asyncio.to_thread(forge.git, repo, "diff", "--stat", rng)
            log = await asyncio.to_thread(forge.git, repo, "log", "--oneline", f"{base}..{ext['branch']}")
            out = {"branch": ext["branch"], "base": base, "log": log, "stat": stat}
            if not stat_only:
                out["diff"] = await asyncio.to_thread(forge.git, repo, "diff", rng)
            return out
        except (TrackerError, forge.ForgeError) as exc:
            return _err(exc)

    return router
