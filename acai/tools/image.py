"""Image tools: generate pictures with the workspace's image provider.

The image server (vLLM-Omni: FLUX, Z-Image, Qwen-Image, ...) is started on
demand by the hub, which may first stop another model to make room on the
GPU, and refuses while the GPU is busy with something else (benchmarks).
"""

from __future__ import annotations

import json
import logging

from acai.orchestrator.context import current_client
from acai.orchestrator.tools import tool

log = logging.getLogger(__name__)


@tool(permissions=("write",), resources=("media:write",))
def generate(prompt: str, size: str = "1024x1024", steps: int = 0, seed: int = -1,
             negative_prompt: str = "", provider: str = "") -> str:
    """Generate an image from a text prompt and save it as a PNG.

    The first call may take several minutes while the image model loads.

    Args:
        prompt: What the image shows, in detail (subject, style, lighting, composition).
        size: WIDTHxHEIGHT in pixels, e.g. "1024x1024" or "1280x768".
        steps: Denoising steps (0 = the model's default; turbo/schnell models need only 4-8).
        seed: Random seed for a reproducible image (-1 = random).
        negative_prompt: What to avoid (models with guidance only).
        provider: Image provider name (empty = the first image provider).
    """
    client = current_client()
    if client is None:
        return json.dumps({"error": "no orchestrator client in worker context"})
    payload = {"prompt": prompt, "size": size, "provider": provider, "negative_prompt": negative_prompt}
    if steps > 0:
        payload["steps"] = steps
    if seed >= 0:
        payload["seed"] = seed
    try:
        res = client.post("/hub/images", payload, timeout=1800)
    except Exception as exc:
        log.exception("image.generate failed")
        return json.dumps({"error": str(exc)})
    if "error" in res:
        return json.dumps({"error": res["error"]})
    return json.dumps({k: res.get(k) for k in ("path", "url", "model", "seconds")})


def _comfy(payload: dict) -> str:
    client = current_client()
    if client is None:
        return json.dumps({"error": "no orchestrator client in worker context"})
    try:
        res = client.post("/hub/comfy/run", payload, timeout=3600)
    except Exception as exc:
        log.exception("comfy run failed")
        return json.dumps({"error": str(exc)})
    if "error" in res:
        return json.dumps({"error": res["error"]})
    return json.dumps({"files": [{k: f.get(k) for k in ("path", "url", "kind")} for f in res.get("files", [])],
                       "model": res.get("model"), "seconds": res.get("seconds")})


@tool(permissions=("write",), resources=("media:write",))
def edit(instruction: str, image: str, seed: int = -1, provider: str = "") -> str:
    """Edit an existing image following an instruction (ComfyUI edit workflow) and save the result.

    The first call may take several minutes while the model loads.

    Args:
        instruction: The change to make, in English (e.g. "make the sky a sunset, keep everything else").
        image: Path of the input image, inside the workspace (e.g. a file image_generate returned).
        seed: Random seed (-1 = random).
        provider: Edit provider name (empty = the first image-edit provider).
    """
    payload = {"kind": "image_edit", "provider": provider, "prompt": instruction, "image": image}
    if seed >= 0:
        payload["seed"] = seed
    return _comfy(payload)


@tool(permissions=("write",), resources=("media:write",))
def upscale(image: str, provider: str = "") -> str:
    """Upscale an image (ComfyUI upscale workflow, typically 4x) and save the result.

    Args:
        image: Path of the input image, inside the workspace.
        provider: Upscale provider name (empty = the first upscale provider).
    """
    return _comfy({"kind": "upscale", "provider": provider, "image": image})
