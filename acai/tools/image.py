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
