"""Media tools: run any saved ComfyUI workflow provider (3D, audio, video, ...)."""

from __future__ import annotations

import json

from acai.orchestrator.tools import tool
from acai.tools.image import _comfy


@tool(permissions=("write",), resources=("media:write",))
def generate(kind: str, prompt: str = "", image: str = "", seed: int = -1, provider: str = "") -> str:
    """Generate media with a ComfyUI workflow: a 3D model from an image, music or sound effects
    from a prompt, a video from a prompt (and image), ...

    Each workflow needs a prompt, an input image, or both; the error says which is missing.

    Args:
        kind: "3d", "audio", "video", "image", "image_edit" or "upscale".
        prompt: Text prompt, for workflows that take one.
        image: Input image path inside the workspace, for workflows that take one.
        seed: Random seed (-1 = random).
        provider: Provider name (empty = the first ComfyUI provider of that kind).
    """
    if kind not in ("3d", "audio", "video", "image", "image_edit", "upscale"):
        return json.dumps({"error": f"unknown kind {kind!r}"})
    payload = {"kind": kind, "provider": provider, "prompt": prompt, "image": image}
    if seed >= 0:
        payload["seed"] = seed
    return _comfy(payload)
