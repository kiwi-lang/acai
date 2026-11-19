"""Image and speech generation through the hub's providers.

Files land in ``<workspace>/media/{images,audio}/`` and are served by
``GET /agent/hub/media/<kind>/<file>``.  The provider's server is started on
demand (:meth:`acai.hub.Hub.ensure`: GPU guard, memory budget, eviction).
"""

from __future__ import annotations

import base64
import os
import re
import time
import uuid

import requests

from acai.hub.manager import Hub, HubError, touch
from acai.provider.config import ProviderConfig

MEDIA_KINDS = {"images": ".png", "audio": ".wav", "video": ".mp4", "3d": ".glb", "files": "", "uploads": ""}
TIMEOUT = 900


def pick_provider(providers: list[ProviderConfig], kind: str, name: str = "") -> ProviderConfig:
    if name:
        prov = next((p for p in providers if p.name == name), None)
        if prov is None:
            raise HubError(f"no provider named {name!r}")
        if prov.kind != kind:
            raise HubError(f"provider {name!r} is a {prov.kind} provider, not {kind}")
        return prov
    for p in providers:
        if p.kind == kind:
            return p
    raise HubError(f"no {kind} provider configured: save one from the Models page")


def media_dir(workspace: str, kind: str) -> str:
    return os.path.join(os.path.abspath(workspace), "media", kind)


def save_file(workspace: str, kind: str, stem: str, data: bytes, ext: str | None = None) -> dict:
    """Write *data* to ``media/<kind>/<time>-<slug><ext>`` → ``{file, path, url, bytes, kind}``."""
    if kind not in MEDIA_KINDS:
        kind = "files"
    d = media_dir(workspace, kind)
    os.makedirs(d, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", stem.lower()).strip("-")[:40] or kind
    ext = ext if ext is not None else MEDIA_KINDS[kind]
    ext = ext if re.fullmatch(r"(\.[A-Za-z0-9]{1,6})?", ext or "") else ""
    name = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}-{slug}{ext}"
    path = os.path.join(d, name)
    with open(path, "wb") as f:
        f.write(data)
    return {"file": name, "path": path, "url": f"/api/agent/hub/media/{kind}/{name}", "bytes": len(data),
            "kind": kind}


_save = save_file


def generate_image(workspace: str, prov: ProviderConfig, prompt: str, *, size: str = "1024x1024",
                   steps: int | None = None, seed: int | None = None, negative_prompt: str = "") -> dict:
    if not prompt.strip():
        raise HubError("empty prompt")
    if prov.backend == "comfyui":
        from acai.hub import comfy

        res = comfy.run(workspace, prov, prompt=prompt, seed=seed, steps=steps,
                        size=size if size and size != "1024x1024" else "")
        first = res["files"][0]
        return {**first, "provider": prov.name, "model": prov.model, "seconds": res["seconds"],
                "files": res["files"]}
    if not re.fullmatch(r"\d{2,4}x\d{2,4}", size or ""):
        raise HubError(f"size must look like 1024x1024, got {size!r}")
    endpoint = Hub.for_workspace(workspace).ensure(prov)
    body: dict = {"model": prov.model_slug or prov.model, "prompt": prompt, "size": size, "n": 1,
                  "response_format": "b64_json"}
    if steps:
        body["num_inference_steps"] = int(steps)
    if seed is not None:
        body["seed"] = int(seed)
    if negative_prompt:
        body["negative_prompt"] = negative_prompt
    t0 = time.monotonic()
    r = requests.post(f"{endpoint}/v1/images/generations", json=body, timeout=TIMEOUT)
    if r.status_code >= 400:
        raise HubError(f"image server answered {r.status_code}: {r.text[:300]}")
    item = (r.json().get("data") or [{}])[0]
    if not item.get("b64_json"):
        raise HubError("image server returned no image")
    touch(workspace, prov.name)
    out = _save(workspace, "images", prompt, base64.b64decode(item["b64_json"]))
    return {**out, "provider": prov.name, "model": prov.model, "seconds": round(time.monotonic() - t0, 2)}


def synthesize_speech(workspace: str, prov: ProviderConfig, text: str, *, voice: str = "",
                      language: str = "") -> dict:
    if not text.strip():
        raise HubError("empty text")
    endpoint = Hub.for_workspace(workspace).ensure(prov)
    body: dict = {"model": prov.model_slug or prov.model, "input": text, "response_format": "wav"}
    if voice:
        body["voice"] = voice
    if language:
        body["language"] = language
    t0 = time.monotonic()
    r = requests.post(f"{endpoint}/v1/audio/speech", json=body, timeout=TIMEOUT)
    if r.status_code >= 400:
        raise HubError(f"speech server answered {r.status_code}: {r.text[:300]}")
    touch(workspace, prov.name)
    out = _save(workspace, "audio", text, r.content)
    return {**out, "provider": prov.name, "model": prov.model, "seconds": round(time.monotonic() - t0, 2)}
