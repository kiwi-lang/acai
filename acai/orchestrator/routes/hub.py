"""Hub routes: running model services, on-demand start/stop, image and speech.

``GET  /hub/services``                    budget, used share, services (+ health), GPU guard
``POST /hub/providers/{name}/start``      start a non-chat provider's server (returns once launched)
``POST /hub/services/{name}/stop``        stop a service (any kind, including the chat server)
``POST /hub/services/{name}/pin``         ``{pinned}``: never evicted to make room, never idle-stopped
``GET|PUT /hub/settings``                 ``{idle_minutes (0 = off), idle_include_chat}``
``POST /hub/images``                      ``{prompt, provider?, size?, steps?, seed?, negative_prompt?}``
``POST /hub/speech``                      ``{text, provider?, voice?, language?}``
``POST /hub/comfy/run``                   ``{kind? | provider?, prompt?, image?, seed?, steps?, size?}``: run a
                                          ComfyUI workflow provider (image, image_edit, upscale, 3d, audio, video)
``POST /hub/upload``                      ``{name, data (base64)}`` → ``{path}`` (an input for edit/upscale/3D)
``GET  /hub/media/{kind}/{file}``         generated files (images, audio, video, 3d, files, uploads)
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import TYPE_CHECKING

import requests
from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, JSONResponse

from acai.catalog.guard import gpu_busy
from acai.hub import manager
from acai.hub.manager import Hub, HubError
from acai.hub.media import MEDIA_KINDS, generate_image, media_dir, pick_provider, synthesize_speech
from acai.provider.server import LLMServerError

if TYPE_CHECKING:
    from acai.orchestrator.config import AcaiConfig

log = logging.getLogger(__name__)


async def _body(request: Request) -> dict:
    try:
        data = await request.json()
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _healthy(endpoint: str) -> bool:
    try:
        return requests.get(f"{endpoint}/health", timeout=1).status_code < 500
    except requests.RequestException:
        return False


def create_hub_router(config: AcaiConfig, *, reaper: bool = True) -> APIRouter:
    router = APIRouter(tags=["hub"])
    if reaper:
        manager.start_reaper(config.workspace)

    def hub() -> Hub:
        return Hub.for_workspace(config.workspace)

    @router.get("/hub/services")
    def services():
        st = hub().status()
        for rec in st["services"]:
            rec["healthy"] = _healthy(rec.get("endpoint", "")) if rec.get("endpoint") else False
        st["guard"] = gpu_busy(ignore_pids=manager.own_pids(config.workspace)).as_dict()
        st["providers"] = [{"name": p.name, "kind": p.kind, "model": p.model, "managed": p.managed,
                            "backend": p.backend, "needs": list((p.extra or {}).get("needs") or []),
                            "gpu_memory": manager.gpu_fraction(p) if p.managed else 0.0}
                           for p in config.providers]
        return st

    @router.post("/hub/providers/{name}/start")
    def start(name: str):
        prov = config.get_provider(name)
        if prov is None:
            return JSONResponse({"error": "not found"}, status_code=404)
        try:
            hub().ensure(prov, wait=False)
        except (HubError, LLMServerError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=409)
        return {"started": True, "service": manager.get(config.workspace, name)}

    @router.post("/hub/services/{name}/stop")
    def stop(name: str):
        if not hub().stop(name):
            return JSONResponse({"error": "not running"}, status_code=404)
        return {"stopped": True}

    @router.post("/hub/services/{name}/pin")
    async def pin(name: str, request: Request):
        body = await _body(request)
        rec = manager.set_pinned(config.workspace, name, bool(body.get("pinned", True)))
        if rec is None:
            return JSONResponse({"error": "not running"}, status_code=404)
        return rec

    @router.get("/hub/settings")
    def get_settings():
        return manager.settings(config.workspace)

    @router.put("/hub/settings")
    async def put_settings(request: Request):
        body = await _body(request)
        try:
            minutes = body.get("idle_minutes")
            minutes = None if minutes is None else max(0.0, float(minutes))
        except (TypeError, ValueError):
            return JSONResponse({"error": "idle_minutes must be a number"}, status_code=400)
        chat = body.get("idle_include_chat")
        return manager.save_settings(config.workspace, idle_minutes=minutes,
                                     idle_include_chat=None if chat is None else bool(chat))

    @router.post("/hub/images")
    async def images(request: Request):
        body = await _body(request)
        try:
            prov = pick_provider(config.providers, "image", str(body.get("provider") or ""))
            return await asyncio.to_thread(
                generate_image, config.workspace, prov, str(body.get("prompt") or ""),
                size=str(body.get("size") or "1024x1024"), steps=body.get("steps"),
                seed=body.get("seed"), negative_prompt=str(body.get("negative_prompt") or ""))
        except (HubError, LLMServerError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=409)
        except requests.RequestException as exc:
            return JSONResponse({"error": f"image server: {exc}"}, status_code=502)

    @router.post("/hub/speech")
    async def speech(request: Request):
        body = await _body(request)
        try:
            prov = pick_provider(config.providers, "tts", str(body.get("provider") or ""))
            return await asyncio.to_thread(
                synthesize_speech, config.workspace, prov, str(body.get("text") or ""),
                voice=str(body.get("voice") or ""), language=str(body.get("language") or ""))
        except (HubError, LLMServerError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=409)
        except requests.RequestException as exc:
            return JSONResponse({"error": f"speech server: {exc}"}, status_code=502)

    @router.post("/hub/comfy/run")
    async def comfy_run(request: Request):
        from acai.hub import comfy

        body = await _body(request)
        name, kind = str(body.get("provider") or ""), str(body.get("kind") or "")
        try:
            if name:
                prov = config.get_provider(name)
                if prov is None:
                    raise HubError(f"no provider named {name!r}")
            else:
                prov = next((p for p in config.providers if p.backend == "comfyui" and p.kind == kind), None)
                if prov is None:
                    raise HubError(f"no ComfyUI provider of kind {kind or '?'}: save one from the Models page")
            if prov.backend != "comfyui":
                raise HubError(f"{prov.name} is not a ComfyUI workflow provider")
            return await asyncio.to_thread(
                comfy.run, config.workspace, prov, prompt=str(body.get("prompt") or ""),
                image=str(body.get("image") or ""), seed=body.get("seed"), steps=body.get("steps"),
                size=str(body.get("size") or ""))
        except (HubError, LLMServerError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=409)
        except requests.RequestException as exc:
            return JSONResponse({"error": f"ComfyUI: {exc}"}, status_code=502)

    @router.post("/hub/upload")
    async def upload(request: Request):
        import base64
        import binascii

        from acai.hub.media import save_file

        body = await _body(request)
        name = os.path.basename(str(body.get("name") or "upload"))
        try:
            data = base64.b64decode(str(body.get("data") or ""), validate=True)
        except (binascii.Error, ValueError):
            return JSONResponse({"error": "data must be base64"}, status_code=400)
        if not data:
            return JSONResponse({"error": "empty upload"}, status_code=400)
        if len(data) > 64 * 1024 * 1024:
            return JSONResponse({"error": "upload larger than 64 MB"}, status_code=413)
        stem, ext = os.path.splitext(name)
        return save_file(config.workspace, "uploads", stem, data, ext.lower())

    @router.get("/hub/media/{kind}/{file}")
    def media(kind: str, file: str):
        if kind not in MEDIA_KINDS or "/" in file or "\\" in file or file.startswith("."):
            return JSONResponse({"error": "not found"}, status_code=404)
        path = os.path.join(media_dir(config.workspace, kind), file)
        if not os.path.isfile(path):
            return JSONResponse({"error": "not found"}, status_code=404)
        return FileResponse(path)

    return router
