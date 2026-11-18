"""Self-improvement routes — run report and override proposals.

``GET  /improve/report?days=&agent=&model=``   scored runs (markdown + groups)
``GET  /improve/proposals?status=``            proposals, newest first
``GET  /improve/proposals/{id}``
``POST /improve/proposals/{id}/apply``         ``{force?}`` write the workspace override
``POST /improve/proposals/{id}/reject``        ``{note?}``

Applying needs an ``accepted`` proposal (passed the eval gate) unless
``force`` is set.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from acai.improve import format_report, iter_traces, score_trace, summarize
from acai.improve.candidate import CandidateError, apply_proposal
from acai.improve.proposals import ProposalStore

if TYPE_CHECKING:
    from acai.orchestrator.routes import RouterDeps

log = logging.getLogger(__name__)


async def _body(request: Request) -> dict:
    try:
        data = await request.json()
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def create_improve_router(deps: RouterDeps) -> APIRouter:
    router = APIRouter(tags=["improve"])
    config = deps.config

    def _store() -> ProposalStore:
        return ProposalStore(config.workspace)

    @router.get("/improve/report")
    def improve_report(request: Request):
        q = request.query_params
        try:
            days = float(q.get("days", "7"))
        except ValueError:
            days = 7.0
        traces = list(iter_traces(config.audit.dir, since=time.time() - days * 86400 if days > 0 else None,
                                  limit=1000, agent=q.get("agent", ""), model=q.get("model", "")))
        scored = [(t, score_trace(t)) for t in traces]
        groups = summarize(scored)
        return {"runs": len(scored), "groups": [g.as_dict() for g in groups],
                "markdown": format_report(groups, scored)}

    @router.get("/improve/proposals")
    def list_proposals(request: Request):
        status = request.query_params.get("status") or None
        return _store().list(status)

    @router.get("/improve/proposals/{pid}")
    def get_proposal(pid: str):
        p = _store().get(pid)
        return p if p is not None else JSONResponse({"error": "not found"}, status_code=404)

    @router.post("/improve/proposals/{pid}/apply")
    async def apply(pid: str, request: Request):
        data = await _body(request)
        store = _store()
        p = store.get(pid)
        if p is None:
            return JSONResponse({"error": "not found"}, status_code=404)
        if p.get("status") == "applied":
            return JSONResponse({"error": "already applied"}, status_code=409)
        if p.get("status") != "accepted" and not data.get("force"):
            return JSONResponse({"error": f"proposal is {p.get('status')}; it must pass the eval gate "
                                          "(accepted) or be applied with force"}, status_code=409)
        try:
            agent = apply_proposal(deps.agent_store, p)
        except CandidateError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        p = store.set_status(pid, "applied", note="applied by user" + (" (forced)" if data.get("force") else ""))
        return {"proposal": p, "agent": agent.to_dict()}

    @router.post("/improve/proposals/{pid}/reject")
    async def reject(pid: str, request: Request):
        data = await _body(request)
        p = _store().set_status(pid, "rejected", note=str(data.get("note") or "rejected by user")[:500])
        return p if p is not None else JSONResponse({"error": "not found"}, status_code=404)

    return router
