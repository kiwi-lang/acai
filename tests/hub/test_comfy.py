"""ComfyUI workflow providers end to end, against a stand-in ComfyUI server (no GPU)."""

from __future__ import annotations

import json
import os
import socket
import sys
from unittest.mock import MagicMock, patch

import pytest

from acai.hub import comfy, manager
from acai.hub.manager import HubError
from acai.provider.config import ModelConfig, ProviderConfig

FAKE = os.path.join(os.path.dirname(__file__), "fake_comfyui.py")

WORKFLOW = {
    "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "__UNET__"}},
    "3": {"class_type": "KSampler", "inputs": {"seed": "__SEED__", "steps": "__STEPS__"}},
    "5": {"class_type": "EmptySD3LatentImage", "inputs": {"width": 1024, "height": 1024}},
    "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "a photo of __PROMPT__"}},
}
EDIT = {**WORKFLOW, "9": {"class_type": "LoadImage", "inputs": {"image": "__IMAGE__"}}}


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("ACAI_HUB_GPU_GUARD", "off")
    yield
    manager.Hub._instances.clear()


@pytest.fixture
def ws(tmp_path):
    yield tmp_path
    for rec in manager.records(str(tmp_path)):
        manager.kill(str(tmp_path), rec["name"], timeout=5)


def _prov(ws, name="flux", workflow=WORKFLOW, needs=("prompt",), kind="image", models=()):
    path = os.path.join(str(ws), f"{name}.json")
    with open(path, "w") as f:
        json.dump(workflow, f)
    w = comfy.comfy_dir(str(ws))
    tpl = (f"{sys.executable} {FAKE} --listen 127.0.0.1 --port {{server_port}} --disable-auto-launch "
           f"--output-directory {w}/output --input-directory {w}/input --temp-directory {w}/temp "
           f"--user-directory {w}/user --extra-model-paths-config {w}/extra_model_paths.yaml")
    return ProviderConfig(name=name, backend="comfyui", kind=kind, gpu_memory=0.2, server_port=_free_port(),
                          launch_template=tpl, models=[ModelConfig(name="org/model", slug=name)],
                          extra={"workflow": path, "models": list(models), "needs": list(needs),
                                 "sets": {"__UNET__": "unet.safetensors", "__STEPS__": "20"}})


class TestRun:
    def test_text_to_image(self, ws):
        prov = _prov(ws)
        res = comfy.run(str(ws), prov, prompt="a red fox", seed=7, steps=4, size="768x512")
        assert res["seed"] == 7 and res["kind"] == "image" and len(res["files"]) == 1
        f = res["files"][0]
        assert f["kind"] == "images" and f["url"].startswith("/api/agent/hub/media/images/")
        graph = json.load(open(f["path"]))                  # the fake server writes the graph it got
        assert graph["3"]["inputs"] == {"seed": 7, "steps": "4"}
        assert graph["6"]["inputs"]["text"] == "a photo of a red fox"
        assert graph["1"]["inputs"]["unet_name"] == "unet.safetensors"
        assert graph["5"]["inputs"] == {"width": 768, "height": 512}
        assert manager.get(str(ws), "flux")["kind"] == "image"
        assert open(os.path.join(comfy.comfy_dir(str(ws)), "extra_model_paths.yaml")).read().startswith("acai:")

    def test_edit_with_input_and_errors(self, ws):
        prov = _prov(ws, "edit", EDIT, needs=("prompt", "image"), kind="image_edit")
        with pytest.raises(HubError, match="needs an input image"):
            comfy.run(str(ws), prov, prompt="x")
        with pytest.raises(HubError, match="needs a prompt"):
            comfy.run(str(ws), prov, image="a.png")
        src = ws / "projects" / "p" / "cat.png"
        src.parent.mkdir(parents=True)
        src.write_bytes(b"png")
        res = comfy.run(str(ws), prov, prompt="make it blue", image=str(src))
        graph = json.load(open(res["files"][0]["path"]))
        name = graph["9"]["inputs"]["image"]
        assert name.startswith("acai-") and name.endswith("cat.png")
        assert os.path.isfile(os.path.join(comfy.comfy_dir(str(ws)), "input", name))
        with pytest.raises(HubError, match="inside the workspace"):
            comfy.run(str(ws), prov, prompt="x", image="/etc/hostname")
        with pytest.raises(HubError, match="refused the workflow.*bad value"):
            comfy.run(str(ws), prov, prompt="FAIL_VALIDATION", image=str(src))
        with pytest.raises(HubError, match="failed: KSampler: boom"):
            comfy.run(str(ws), prov, prompt="FAIL_RUN", image=str(src))

    def test_missing_workflow(self, ws):
        prov = _prov(ws)
        prov.extra["workflow"] = str(ws / "nope.json")
        with pytest.raises(HubError, match="cannot read workflow"):
            comfy.run(str(ws), prov, prompt="x")


class TestModels:
    def test_link_from_hf_cache(self, ws, monkeypatch):
        cache = ws / "hf"
        snap = cache / "models--Comfy-Org--flux" / "snapshots" / "abc"
        (snap / "split").mkdir(parents=True)
        (snap / "split" / "unet.safetensors").write_text("weights")
        (cache / "models--Comfy-Org--flux" / "refs").mkdir()
        (cache / "models--Comfy-Org--flux" / "refs" / "main").write_text("abc")
        monkeypatch.setattr(comfy, "_hf_cache", lambda: str(cache))
        prov = _prov(ws, models=["diffusion_models:Comfy-Org/flux:split/unet.safetensors",
                                 "vae:Comfy-Org/absent:vae.safetensors"])
        comfy.prepare_dirs(str(ws), prov)
        missing = comfy.link_models(str(ws), prov, download=False)
        assert missing == ["vae:Comfy-Org/absent:vae.safetensors"]
        link = os.path.join(comfy.comfy_dir(str(ws)), "models", "diffusion_models", "unet.safetensors")
        assert os.path.islink(link) and open(link).read() == "weights"
        assert comfy.link_models(str(ws), prov, download=False) == missing      # idempotent
        with pytest.raises(HubError, match="DEST:REPO:FILE"):
            comfy.link_models(str(ws), _prov(ws, models=["nocolons"]), download=False)


class TestRoutes:
    @pytest.fixture
    def client(self, ws):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from acai.orchestrator.routes.hub import create_hub_router

        config = MagicMock(workspace=str(ws))
        config.providers = [_prov(ws), _prov(ws, "edit", EDIT, needs=("prompt", "image"), kind="image_edit")]
        config.get_provider = lambda n: next((p for p in config.providers if p.name == n), None)
        app = FastAPI()
        app.include_router(create_hub_router(config, reaper=False))
        return TestClient(app)

    def test_upload_edit_and_images(self, client, ws):
        import base64

        up = client.post("/hub/upload", json={"name": "../../cat.PNG",
                                              "data": base64.b64encode(b"png").decode()}).json()
        assert up["kind"] == "uploads" and up["path"].startswith(str(ws)) and up["file"].endswith("-cat.png")
        assert client.post("/hub/upload", json={"name": "x", "data": "!!"}).status_code == 400
        r = client.post("/hub/comfy/run", json={"kind": "image_edit", "prompt": "blue", "image": up["path"]})
        assert r.status_code == 200 and r.json()["files"][0]["kind"] == "images"
        assert client.get(r.json()["files"][0]["url"].replace("/api/agent", "")).status_code == 200
        assert client.post("/hub/comfy/run", json={"kind": "3d"}).status_code == 409
        r = client.post("/hub/images", json={"prompt": "a fox"}).json()    # image provider is ComfyUI
        assert r["provider"] == "flux" and r["url"].startswith("/api/agent/hub/media/images/")


def test_catalog_comfy_entries(tmp_path):
    from acai.catalog.activate import activation_plan, entry_kind
    from acai.catalog.milabench import build_catalog

    bench = tmp_path / "benchmarks" / "comfyui" / "workflows"
    bench.mkdir(parents=True)
    (bench / "t2i.json").write_text(json.dumps(WORKFLOW))
    (bench / "edit.json").write_text(json.dumps(EDIT))
    (bench / "up.json").write_text(json.dumps({"1": {"inputs": {"image": "__INPUT__"}}}))
    cfg = tmp_path / "config" / "homelab"
    cfg.mkdir(parents=True)
    base = """
_comfyui:
  definition: ../../benchmarks/comfyui
  group: comfyui
"""
    (cfg / "image.yaml").write_text(base + """
homelab-comfyui-t2i:
  inherits: _comfyui
  argv:
    --workflow: workflows/t2i.json
    --model: diffusion_models:Org/X:unet.safetensors
    --set: UNET=unet.safetensors,STEPS=8
homelab-comfyui-missing:
  inherits: _comfyui
  argv:
    --workflow: workflows/missing.json
""")
    (cfg / "image-edit.yaml").write_text(base + """
homelab-comfyui-edit:
  inherits: _comfyui
  argv:
    --workflow: workflows/edit.json
    --set: [UNET=u.safetensors]
""")
    (cfg / "upscale.yaml").write_text(base + """
homelab-comfyui-up:
  inherits: _comfyui
  argv:
    --workflow: workflows/up.json
    --set: INPUT=sample.png
""")
    cat = build_catalog(str(cfg), None)
    t2i = cat.entries["homelab-comfyui-t2i"]
    assert t2i["model"] == "Org/X" and t2i["comfy"]["sets"] == {"__UNET__": "unet.safetensors", "__STEPS__": "8"}
    assert t2i["comfy"]["needs"] == ["prompt"] and entry_kind(t2i) == "image"
    assert entry_kind(cat.entries["homelab-comfyui-edit"]) == "image_edit"
    up = cat.entries["homelab-comfyui-up"]
    assert up["comfy"]["needs"] == ["image"] and entry_kind(up) == "upscale"
    plan = activation_plan(t2i, port=9300, workspace=str(tmp_path / "ws"))
    assert plan["provider"]["backend"] == "comfyui" and plan["kind"] == "image"
    assert plan["provider"]["extra"]["workflow"] == str(bench / "t2i.json")
    assert f"--output-directory {tmp_path / 'ws'}/comfyui/output" in plan["command"]
    assert "--listen 127.0.0.1" in plan["command"] and "--port 9300" in plan["command"]
    from acai.catalog.activate import ActivationError

    with pytest.raises(ActivationError, match="workflow file missing"):
        activation_plan(cat.entries["homelab-comfyui-missing"])
