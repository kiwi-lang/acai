"""Inference hub routes: the milabench homelab catalog (read-only).

``GET  /catalog?category=&variants=``   entries (+ categories, report path, load errors)
``GET  /catalog/guard``                 is the GPU busy (benchmark queue, other servers)?
``GET  /catalog/{name}``                one entry, its variants, its activation plan
``POST /catalog/{name}/activate``       ``{save?, port?, name?}``: the provider + launch
                                        command (dry run); ``save`` adds or replaces the
                                        provider in providers.yaml, it never starts it

A saved provider starts like any other, on first use or ``/providers/{name}/activate``
+ a request, and :class:`acai.provider.server.LLMServer` refuses while the GPU is busy.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

import acai.catalog as catalog
from acai.catalog.activate import ActivationError, activation_plan, entry_kind, to_provider
from acai.catalog.guard import gpu_busy

if TYPE_CHECKING:
    from acai.orchestrator.config import AcaiConfig

log = logging.getLogger(__name__)

LIST_KEYS = ("name", "category", "file", "enabled", "tags", "group", "backend", "model",
             "url", "task", "variant_of", "variants", "results")


async def _body(request: Request) -> dict:
    try:
        data = await request.json()
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def create_catalog_router(config: AcaiConfig) -> APIRouter:
    router = APIRouter(tags=["catalog"])

    @router.get("/catalog")
    def list_catalog(category: str = "", variants: bool = False, refresh: bool = False):
        cat = catalog.load(refresh=refresh)
        return {
            "config_dir": cat.config_dir, "report": cat.report, "errors": cat.errors,
            "categories": cat.categories(),
            "entries": [{k: e.get(k) for k in LIST_KEYS}
                        | {"activatable": _activatable(e), "kind": entry_kind(e)}
                        for e in cat.list(category or None, include_variants=variants)],
        }

    @router.get("/catalog/guard")
    def guard():
        return gpu_busy().as_dict()

    @router.get("/catalog/{name}")
    def get_entry(name: str):
        cat = catalog.load()
        e = cat.entries.get(name)
        if e is None:
            return JSONResponse({"error": "not found"}, status_code=404)
        out = {**e, "activatable": _activatable(e), "kind": entry_kind(e),
               "variant_entries": [cat.entries[v] for v in e["variants"] if v in cat.entries]}
        try:
            out["plan"] = activation_plan(e, port=_free_port(config, e), workspace=config.workspace)
        except ActivationError as exc:
            out["plan"] = None
            out["plan_error"] = str(exc)
        return out

    @router.post("/catalog/{name}/activate")
    async def activate(name: str, request: Request):
        e = catalog.load().entries.get(name)
        if e is None:
            return JSONResponse({"error": "not found"}, status_code=404)
        body = await _body(request)
        try:
            pname = str(body.get("name") or "")
            port = int(body.get("port") or 0) or _free_port(config, e, pname)
            prov, _ = to_provider(e, port=port, name=pname, workspace=config.workspace)
            plan = activation_plan(e, port=port, name=prov.name, workspace=config.workspace)
        except (ActivationError, ValueError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        saved = False
        if body.get("save"):
            from acai.provider.config import save_providers

            config.providers = [p for p in config.providers if p.name != prov.name] + [prov]
            save_providers(config.workspace, config.providers)
            saved = True
            log.info("catalog: saved provider %s from %s (not started)", prov.name, name)
        return {**plan, "saved": saved, "guard": gpu_busy().as_dict()}

    return router


def _free_port(config, entry: dict, name: str = "") -> int:
    """A port no other provider uses: 9123 for chat (ACAI's historical port), 9200+ otherwise.

    Two servers on one port would make a dying start look healthy (the other answers /health)."""
    from acai.catalog.milabench import provider_name

    name = name or provider_name(entry["name"])
    used = {p.server_port for p in config.providers if p.name != name}
    port = 9123 if entry_kind(entry) == "chat" else 9200
    while port in used:
        port += 1
    return port


def _activatable(e: dict) -> bool:
    from acai.catalog.activate import SERVABLE_KINDS

    if e.get("group") == "comfyui":
        return bool(e.get("comfy") and e["comfy"].get("exists"))
    if e.get("backend") == "vllm-omni" and entry_kind(e) == "video":
        return False
    return entry_kind(e) in SERVABLE_KINDS and bool(e.get("model"))
