"""Memory routes — hybrid memory index (see :mod:`acai.memory.service`).

``GET  /memory/stats``            index stats + settings
``GET  /memory/search?q=&k=&project=&mode=``
``POST /memory/remember``         ``{text, name, project?, title?}`` (deduplicated)
``POST /memory/sync``             ``{project?, force?}``
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from acai.memory import service as memory

if TYPE_CHECKING:
    from acai.orchestrator.routes import RouterDeps

log = logging.getLogger(__name__)


def _hit_dict(h) -> dict:
    c = h.chunk
    return {"doc_id": c.doc_id, "path": memory.doc_path(c.doc_id), "chunk_id": c.id, "title": c.title, "text": c.text,
            "source": c.source, "project": c.project, "kind": c.kind,
            "score": round(h.score, 6), "rank_fts": h.rank_fts, "rank_vec": h.rank_vec}


def create_memory_router(deps: RouterDeps) -> APIRouter:
    router = APIRouter(tags=["memory"])
    config = deps.config
    projects = deps.projects

    def _project_path(name: str) -> str:
        if not name or projects is None:
            return ""
        p = projects.get(name)
        path = getattr(p, "path", "") if p is not None else ""
        return path if isinstance(path, str) else ""

    @router.get("/memory/stats")
    def memory_stats():
        try:
            stats = memory.workspace_index(config.workspace).stats()
        except Exception as exc:  # e.g. EmbedderMismatch, missing optional backend
            return JSONResponse({"error": str(exc), "settings": memory.settings()}, status_code=500)
        return {**stats, "enabled": memory.enabled(), "settings": memory.settings()}

    @router.get("/memory/search")
    def memory_search(request: Request):
        q = request.query_params.get("q", "")
        if not q:
            return JSONResponse({"error": "q is required"}, status_code=400)
        try:
            k = max(1, min(50, int(request.query_params.get("k", "5"))))
        except ValueError:
            k = 5
        project = request.query_params.get("project", "")
        mode = request.query_params.get("mode", "hybrid")
        memory.sync(config.workspace, project=project, project_path=_project_path(project))
        idx = memory.workspace_index(config.workspace)
        if mode == "hybrid":
            hits = memory.search(config.workspace, q, k=k, project=project)
        else:
            try:
                hits = [h for h in idx.search(q, k * 3, mode=mode)
                        if h.chunk.project in ("", project)][:k]
            except ValueError as exc:
                return JSONResponse({"error": str(exc)}, status_code=400)
        return {"query": q, "mode": mode, "hits": [_hit_dict(h) for h in hits]}

    @router.post("/memory/remember")
    async def memory_remember(request: Request):
        try:
            data = await request.json()
        except Exception:
            data = {}
        text = (data.get("text") or "").strip()
        if not text:
            return JSONResponse({"error": "text is required"}, status_code=400)
        return memory.remember(config.workspace, text, data.get("name", ""),
                               project=data.get("project", ""), title=data.get("title", ""))

    @router.post("/memory/sync")
    async def memory_sync(request: Request):
        try:
            data = await request.json()
        except Exception:
            data = {}
        project = data.get("project", "")
        return memory.sync(config.workspace, project=project,
                           project_path=_project_path(project),
                           force=bool(data.get("force", True)))

    return router
