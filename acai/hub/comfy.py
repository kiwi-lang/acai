"""ComfyUI workflows as hub services (image, edit, upscale, 3D, audio, video).

A ComfyUI provider (``backend: comfyui``, saved from a milabench ComfyUI
entry) runs milabench's ComfyUI checkout with every directory it writes to
under ``<workspace>/comfyui/`` (input, output, temp, user, models via
``extra_model_paths.yaml``).  Its ``extra`` holds the API-format
``workflow`` (path), ``models`` (``DEST:REPO:FILE``: linked from the HF cache
into ``comfyui/models/DEST/``), ``sets`` (placeholder values such as
``__UNET__``) and ``needs`` (``prompt`` / ``image``).

Placeholders, as in milabench's driver: ``"__SEED__"`` → the seed;
``__PROMPT__`` inside strings → the prompt; ``"__IMAGE__"`` / ``"__INPUT__"``
→ the uploaded input file; any other ``"__NAME__"`` → ``sets``.

:func:`run` starts the server through the hub (guard, budget), links the
models (downloading what the HF cache lacks: only after the guard said the
GPU is free), submits the graph to ``/prompt``, polls ``/history/<id>`` and
copies every output file into ``<workspace>/media/<kind>/``.
"""

from __future__ import annotations

import json
import os
import random
import re
import shutil
import time
import uuid

import requests

from acai.hub.manager import HubError, touch
from acai.provider.config import ProviderConfig

EXT_KIND = {".png": "images", ".jpg": "images", ".jpeg": "images", ".webp": "images",
            ".mp4": "video", ".webm": "video", ".gif": "video", ".mov": "video",
            ".wav": "audio", ".flac": "audio", ".mp3": "audio", ".ogg": "audio",
            ".glb": "3d", ".gltf": "3d", ".obj": "3d", ".ply": "3d", ".stl": "3d", ".splat": "3d"}
# ComfyUI model folder names (plus any DEST a provider uses)
FOLDERS = ("checkpoints", "diffusion_models", "unet", "text_encoders", "clip", "vae", "loras",
           "upscale_models", "clip_vision", "controlnet", "embeddings", "style_models", "model_patches")
RUN_TIMEOUT = 3600


def comfy_dir(workspace: str) -> str:
    return os.path.join(os.path.abspath(workspace), "comfyui")


def prepare_dirs(workspace: str, prov: ProviderConfig | None = None) -> None:
    """Create the directories ComfyUI needs before it starts (it exits on a
    missing ``--user-directory``) and the model-paths file."""
    root = comfy_dir(workspace)
    for d in ("input", "output", "temp", "user", "models"):
        os.makedirs(os.path.join(root, d), exist_ok=True)
    folders = set(FOLDERS)
    for spec in (prov.extra.get("models") if prov else None) or []:
        folders.add(spec.split(":", 1)[0])
    for f in folders:
        os.makedirs(os.path.join(root, "models", f), exist_ok=True)
    path = os.path.join(root, "extra_model_paths.yaml")
    lines = ["acai:", f"  base_path: {os.path.join(root, 'models')}"] + [f"  {f}: {f}/" for f in sorted(folders)]
    text = "\n".join(lines) + "\n"
    try:
        with open(path, encoding="utf-8") as fh:
            if fh.read() == text:
                return
    except OSError:
        pass
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


def _hf_cache() -> str | None:
    from acai.orchestrator.env import build_env

    return build_env().get("HF_HUB_CACHE") or None


def link_models(workspace: str, prov: ProviderConfig, *, download: bool) -> list[str]:
    """Symlink the provider's models into ``comfyui/models`` → the specs still missing."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    missing = []
    for spec in prov.extra.get("models") or []:
        try:
            dest, repo, filename = spec.split(":", 2)
        except ValueError:
            raise HubError(f"bad model spec {spec!r} (DEST:REPO:FILE)") from None
        target = os.path.join(comfy_dir(workspace), "models", dest, os.path.basename(filename))
        if os.path.islink(target) and not os.path.exists(target):
            os.unlink(target)                      # the cache entry it pointed to is gone
        if os.path.exists(target):
            continue
        try:
            cached = hf_hub_download(repo_id=repo, filename=filename, cache_dir=_hf_cache(),
                                     local_files_only=not download)
        except LocalEntryNotFoundError:
            missing.append(spec)
            continue
        except Exception as exc:  # noqa: BLE001 — network / auth / gated repo
            raise HubError(f"cannot fetch {repo}/{filename}: {exc}") from exc
        os.makedirs(os.path.dirname(target), exist_ok=True)
        os.symlink(cached, target)
    return missing


def patch(node, sets: dict, seed: int, prompt: str | None):
    if isinstance(node, dict):
        return {k: patch(v, sets, seed, prompt) for k, v in node.items()}
    if isinstance(node, list):
        return [patch(v, sets, seed, prompt) for v in node]
    if node == "__SEED__":
        return seed
    if isinstance(node, str) and node in sets:
        return sets[node]
    if isinstance(node, str) and "__PROMPT__" in node and prompt is not None:
        return node.replace("__PROMPT__", prompt)
    return node


def _size(graph: dict, size: str) -> None:
    m = re.fullmatch(r"(\d{2,4})x(\d{2,4})", size or "")
    if not m:
        raise HubError(f"size must look like 1024x1024, got {size!r}")
    w, h = int(m.group(1)), int(m.group(2))
    for node in graph.values():
        inputs = node.get("inputs") if isinstance(node, dict) else None
        if isinstance(inputs, dict) and "Latent" in str(node.get("class_type", "")) \
                and isinstance(inputs.get("width"), int) and isinstance(inputs.get("height"), int):
            inputs["width"], inputs["height"] = w, h


def _input_file(workspace: str, path: str) -> str:
    """Copy an input under ``comfyui/input`` → its name there.  Only files
    inside the workspace (projects, media, uploads) are accepted."""
    ws = os.path.realpath(workspace)
    real = os.path.realpath(path if os.path.isabs(path) else os.path.join(ws, path))
    if not (real == ws or real.startswith(ws + os.sep)):
        raise HubError(f"input must be a file inside the workspace ({ws}), got {path}")
    if not os.path.isfile(real):
        raise HubError(f"input file not found: {path}")
    name = f"acai-{uuid.uuid4().hex[:8]}-{re.sub(r'[^A-Za-z0-9_.-]+', '_', os.path.basename(real))}"
    shutil.copy2(real, os.path.join(comfy_dir(workspace), "input", name))
    return name


def _outputs(entry: dict) -> list[dict]:
    files = []
    for node in (entry.get("outputs") or {}).values():
        for items in node.values() if isinstance(node, dict) else []:
            for it in items if isinstance(items, list) else []:
                if isinstance(it, dict) and it.get("filename") and it.get("type", "output") == "output":
                    files.append(it)
    return files


def _error(entry: dict) -> str:
    status = entry.get("status") or {}
    if status.get("status_str") != "error":
        return ""
    for kind, data in status.get("messages") or []:
        if kind == "execution_error" and isinstance(data, dict):
            return f"{data.get('node_type', '?')}: {data.get('exception_message', '').strip()}"
    return "ComfyUI reported an error"


def run(workspace: str, prov: ProviderConfig, *, prompt: str = "", image: str = "",
        seed: int | None = None, steps: int | None = None, size: str = "",
        timeout: float = RUN_TIMEOUT) -> dict:
    """Run *prov*'s workflow once → ``{"files": [...], "provider", "model", "seconds"}``."""
    from acai.hub.manager import Hub
    from acai.hub.media import save_file

    extra = prov.extra or {}
    needs = extra.get("needs") or []
    if "prompt" in needs and not prompt.strip():
        raise HubError(f"{prov.name} needs a prompt")
    if "image" in needs and not image:
        raise HubError(f"{prov.name} needs an input image")
    try:
        with open(extra.get("workflow", ""), encoding="utf-8") as f:
            workflow = json.load(f)
    except (OSError, ValueError) as exc:
        raise HubError(f"{prov.name}: cannot read workflow {extra.get('workflow')}: {exc}") from exc

    base = Hub.for_workspace(workspace).ensure(prov)     # dirs, guard, budget, start, models
    sets = dict(extra.get("sets") or {})
    if image:
        name = _input_file(workspace, image)
        sets["__IMAGE__"] = sets["__INPUT__"] = name
    if steps:
        sets["__STEPS__"] = str(int(steps))
    seed = int(seed) if seed is not None and int(seed) >= 0 else random.randint(0, 2**31 - 1)
    graph = patch(workflow, sets, seed, prompt if "prompt" in needs else None)
    if size:
        _size(graph, size)

    t0 = time.monotonic()
    r = requests.post(f"{base}/prompt", json={"prompt": graph, "client_id": uuid.uuid4().hex}, timeout=60)
    if r.status_code >= 400:
        try:
            body = r.json()
            errs = [f"{nid}: {e.get('message', '')} {e.get('details', '')}".strip()
                    for nid, ne in (body.get("node_errors") or {}).items() for e in ne.get("errors", [])]
            msg = (body.get("error") or {}).get("message", "") + ("; " + "; ".join(errs) if errs else "")
        except ValueError:
            msg = r.text[:300]
        raise HubError(f"ComfyUI refused the workflow: {msg}")
    pid = r.json()["prompt_id"]
    deadline = time.monotonic() + timeout
    entry = None
    while time.monotonic() < deadline:
        h = requests.get(f"{base}/history/{pid}", timeout=30)
        entry = (h.json() or {}).get(pid) if h.status_code == 200 else None
        if entry:                                # ComfyUI adds a prompt to its history once finished
            break
        time.sleep(1.0)
        touch(workspace, prov.name)              # long generations count as use
    else:
        raise HubError(f"{prov.name}: no result after {timeout:.0f}s")
    err = _error(entry or {})
    if err:
        raise HubError(f"{prov.name} failed: {err}")
    files = []
    for it in _outputs(entry or {}):
        src = os.path.join(comfy_dir(workspace), "output", it.get("subfolder", ""), it["filename"])
        if not os.path.isfile(src):
            continue
        ext = os.path.splitext(src)[1].lower()
        with open(src, "rb") as f:
            files.append(save_file(workspace, EXT_KIND.get(ext, "files"), prompt or prov.name, f.read(), ext))
    if not files:
        raise HubError(f"{prov.name}: the workflow produced no output file")
    touch(workspace, prov.name)
    return {"files": files, "provider": prov.name, "model": prov.model, "kind": prov.kind,
            "seed": seed, "seconds": round(time.monotonic() - t0, 2)}
