"""Single-GPU service manager, provider kinds, embedder/image/speech through the hub.

Servers are stand-ins (``python -c 'sleep'``): nothing touches a GPU.
"""

from __future__ import annotations

import base64
import json
import os
import sys
import time
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import yaml

from acai.hub import manager
from acai.hub.manager import Hub, HubError, before_start, gpu_fraction
from acai.provider.config import ModelConfig, ProviderConfig, _provider_to_dict
from acai.provider.server import LLMServer, LLMServerError

SLEEP = f"{sys.executable} -c 'import time; time.sleep(120)'"


@pytest.fixture(autouse=True)
def no_guard(monkeypatch):
    monkeypatch.setenv("ACAI_HUB_GPU_GUARD", "off")
    monkeypatch.setenv("ACAI_HUB_GPU_MEMORY_BUDGET", "0.65")
    yield
    manager.Hub._instances.clear()


_PORTS: dict[str, int] = {}


def _prov(name, kind="embedding", frac=0.1, managed=True, port=0):
    port = port or _PORTS.setdefault(name, 19900 + len(_PORTS))
    return ProviderConfig(name=name, backend="vllm" if managed else "openai", kind=kind,
                          gpu_memory=frac, server_port=port,
                          launch_template=SLEEP if managed else "",
                          models=[ModelConfig(name=f"org/{name}", slug=name)])


def _start(ws, prov, service=None) -> LLMServer:
    srv = LLMServer(prov, workspace=str(ws), service_name=service or prov.name)
    srv.start_process()
    return srv


@pytest.fixture
def ws(tmp_path):
    yield tmp_path
    for rec in manager.records(str(tmp_path)):
        manager.kill(str(tmp_path), rec["name"], timeout=5)


class TestFraction:
    def test_sources(self):
        assert gpu_fraction(_prov("a", frac=0.2)) == 0.2
        p = ProviderConfig(name="v", backend="vllm", launch_template="vllm serve m --gpu-memory-utilization 0.4")
        assert gpu_fraction(p) == 0.4
        assert gpu_fraction(ProviderConfig(name="v", backend="vllm", launch_template="vllm serve m")) == 0.9
        assert gpu_fraction(ProviderConfig(name="l", backend="llamacpp", launch_template="llama-server -m x")) == 0.4

    def test_kind_roundtrip_and_chat_selection(self):
        from acai.orchestrator.config import AcaiConfig

        d = _provider_to_dict(_prov("e", frac=0.1))
        assert d["kind"] == "embedding" and d["gpu_memory"] == 0.1
        assert "kind" not in _provider_to_dict(ProviderConfig(name="c"))
        assert ProviderConfig.from_dict(d).kind == "embedding"
        cfg = AcaiConfig.__new__(AcaiConfig)
        cfg.providers = [_prov("e"), _prov("c", kind="chat")]
        cfg._active_name = "e"
        assert cfg.active_provider().name == "c" and cfg.local_provider().name == "c"


class TestBudget:
    def test_records_and_eviction_lru(self, ws):
        a = _start(ws, _prov("a", frac=0.3))
        time.sleep(0.01)
        b = _start(ws, _prov("b", frac=0.3))
        recs = {r["name"]: r for r in manager.records(str(ws))}
        assert set(recs) == {"a", "b"} and recs["a"]["pid"] == a.pid and recs["a"]["kind"] == "embedding"
        manager.touch(str(ws), "a")                        # b is now the least recently used
        _start(ws, _prov("c", frac=0.3))
        assert {r["name"] for r in manager.records(str(ws))} == {"a", "c"}
        assert b.process is None and b._log_file is None      # evicted through its own stop()

    def test_chat_is_evicted_last(self, ws):
        _start(ws, _prov("big", kind="chat", frac=0.4), service="chat")
        time.sleep(0.01)
        _start(ws, _prov("a", frac=0.2))
        manager.touch(str(ws), "a")
        time.sleep(0.01)
        manager.touch(str(ws), "a")                        # a is the most recently used, still evicted first
        _start(ws, _prov("b", frac=0.2))                   # 0.8 > 0.65: a goes, not chat
        assert {r["name"] for r in manager.records(str(ws))} == {"chat", "b"}

    def test_chat_wins_over_pins(self, ws):
        _start(ws, _prov("a", frac=0.3))
        manager.set_pinned(str(ws), "a", True)
        _start(ws, _prov("legacy", kind="chat", frac=0.9), service="chat")
        assert [r["name"] for r in manager.records(str(ws))] == ["chat"]

    def test_port_clash(self, ws):
        _start(ws, _prov("a", port=19950))
        with pytest.raises(LLMServerError, match="already used by service a"):
            _start(ws, _prov("b", port=19950))

    def test_port_in_use_by_someone_else(self, ws):
        import socket

        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        try:
            with pytest.raises(LLMServerError, match="already listens"):
                _start(ws, _prov("a", port=sock.getsockname()[1]))
        finally:
            sock.close()

    def test_reused_pid_record_is_dropped_not_killed(self, ws):
        rec = {"name": "ghost", "provider": "ghost", "kind": "image", "pid": os.getpid(),
               "pid_start": (manager.proc_start_time(os.getpid()) or 0) + 1, "fraction": 0.5,
               "endpoint": "http://127.0.0.1:1", "last_used": 0, "pinned": False}
        os.makedirs(manager.services_dir(str(ws)))
        with open(os.path.join(manager.services_dir(str(ws)), "ghost.json"), "w") as f:
            json.dump(rec, f)
        assert manager.records(str(ws)) == []              # we are alive, but not that process
        assert not os.path.exists(os.path.join(manager.services_dir(str(ws)), "ghost.json"))

    def test_start_lock_serialises(self, ws):
        import threading

        order = []

        def hold():
            with manager.start_lock(str(ws)):
                order.append("a-in")
                time.sleep(0.3)
                order.append("a-out")

        t = threading.Thread(target=hold)
        t.start()
        time.sleep(0.05)
        with manager.start_lock(str(ws)):
            order.append("b")
        t.join()
        assert order == ["a-in", "a-out", "b"]

    def test_idle_reaper(self, ws):
        _start(ws, _prov("a", frac=0.1))
        _start(ws, _prov("p", frac=0.1))
        _start(ws, _prov("c", kind="chat", frac=0.1), service="chat")
        manager.set_pinned(str(ws), "p", True)
        assert manager.settings(str(ws)) == {"idle_minutes": 0.0, "idle_include_chat": False}
        later = time.time() + 3600
        assert manager.reap_idle(str(ws), now=later) == []                 # off by default
        manager.save_settings(str(ws), idle_minutes=30)
        assert manager.reap_idle(str(ws), now=time.time()) == []           # not idle yet
        assert manager.reap_idle(str(ws), now=later) == ["a"]              # pinned and chat stay
        manager.save_settings(str(ws), idle_include_chat=True)
        assert manager.reap_idle(str(ws), now=later) == ["chat"]
        assert manager.settings(str(ws))["idle_minutes"] == 30

    def test_pinned_and_alone(self, ws):
        _start(ws, _prov("a", frac=0.3))
        manager.set_pinned(str(ws), "a", True)
        with pytest.raises(LLMServerError, match="pinned services use 0.30"):
            _start(ws, _prov("b", frac=0.5))
        manager.set_pinned(str(ws), "a", False)
        with pytest.raises(LLMServerError, match="pinned"):
            manager.set_pinned(str(ws), "a", True)
            _start(ws, _prov("huge", frac=0.9))           # over budget + pinned, not chat: refused
        manager.set_pinned(str(ws), "a", False)
        _start(ws, _prov("big", kind="chat", frac=0.9), service="chat")   # over budget: runs alone
        assert [r["name"] for r in manager.records(str(ws))] == ["chat"]
        assert os.path.isfile(os.path.join(str(ws), "llm_server.lock"))   # the chat slot's historical lock

    def test_dead_records_are_dropped_and_stop_forgets(self, ws):
        srv = _start(ws, _prov("a"))
        srv.stop()
        assert manager.records(str(ws)) == []
        srv = _start(ws, _prov("b"))
        srv.process.kill()
        srv.process.wait()
        assert manager.records(str(ws)) == []

    def test_guard_ignores_own_servers(self, ws, monkeypatch):
        monkeypatch.setenv("ACAI_HUB_GPU_GUARD", "on")
        monkeypatch.setenv("ACAI_HUB_QUEUE_PIDS", str(ws / "none" / "*.pids"))
        from acai.catalog import guard

        monkeypatch.setattr(guard, "_nvidia_pids", lambda: [])
        monkeypatch.setattr(guard, "DEFAULT_PATTERNS", (r"time\.sleep\(120\)",))
        _start(ws, _prov("a", frac=0.1))                  # nothing else matches
        _start(ws, _prov("b", frac=0.1))                  # a matches the pattern but is ours
        assert len(manager.records(str(ws))) == 2

    def test_busy_guard_refuses(self, ws, monkeypatch):
        from acai.catalog.guard import GuardResult

        with patch("acai.catalog.guard.gpu_busy", return_value=GuardResult(True, ["queue x.pids: pid 1"])):
            with pytest.raises(LLMServerError, match="GPU is busy.*x.pids"):
                _start(ws, _prov("a"))
        assert manager.records(str(ws)) == []


class TestHub:
    def test_ensure(self, ws):
        hub = Hub.for_workspace(str(ws))
        assert Hub.for_workspace(str(ws)) is hub
        with pytest.raises(HubError, match="chat provider"):
            hub.ensure(_prov("c", kind="chat"))
        assert hub.ensure(_prov("x", managed=False, port=19999)) == "http://127.0.0.1:19999"
        p = _prov("e")
        hub.ensure(p, wait=False)
        pid = manager.get(str(ws), "e")["pid"]
        hub.ensure(p, wait=False)                          # already running: same process
        assert manager.get(str(ws), "e")["pid"] == pid
        st = hub.status()
        assert st["budget"] == 0.65 and st["used"] == 0.1 and st["services"][0]["name"] == "e"
        assert hub.stop("e") and manager.records(str(ws)) == []
        assert not hub.stop("e")

    def test_stop_by_record_from_another_object(self, ws):
        _start(ws, _prov("a"))
        assert Hub.for_workspace(str(ws)).stop("a") and manager.records(str(ws)) == []


def _write_providers(ws, *provs):
    with open(os.path.join(str(ws), "acai.yaml"), "w") as f:
        yaml.safe_dump({"providers": [_provider_to_dict(p) for p in provs]}, f)


class TestEmbedder:
    def test_provider_spec(self, ws):
        from acai.memory.embed import ProviderEmbedder, make_embedder

        _write_providers(ws, _prov("emb", managed=False), _prov("chat", kind="chat", managed=False))
        with pytest.raises(ValueError, match="not an embedding"):
            make_embedder("provider:chat", str(ws))
        with pytest.raises(ValueError, match="no provider"):
            make_embedder("provider:nope", str(ws))
        emb = make_embedder("provider:emb", str(ws))
        assert isinstance(emb, ProviderEmbedder) and emb.name == "openai:org/emb"
        resp = MagicMock(status_code=200)
        resp.json.return_value = {"data": [{"index": 0, "embedding": [3.0, 4.0]}]}
        with patch("acai.provider.base.post_with_retry", return_value=resp) as post:
            out = emb.embed(["hello"])
        assert np.allclose(out, [[0.6, 0.8]]) and emb.dim == 2
        assert post.call_args.args[0] == f"http://127.0.0.1:{_PORTS['emb']}/v1/embeddings"
        assert post.call_args.kwargs["json"]["model"] == "emb"

    def test_managed_provider_starts_on_demand(self, ws):
        from acai.memory.embed import make_embedder

        _write_providers(ws, _prov("emb"))
        emb = make_embedder("provider:emb", str(ws))
        resp = MagicMock(status_code=200)
        resp.json.return_value = {"data": [{"index": 0, "embedding": [1.0]}]}
        with patch("acai.provider.base.post_with_retry", return_value=resp), \
                patch.object(LLMServer, "wait_healthy"):
            emb.embed(["x"])
        assert manager.get(str(ws), "emb") is not None


class TestMediaRoutes:
    @pytest.fixture
    def client(self, ws):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from acai.orchestrator.routes.hub import create_hub_router

        config = MagicMock(workspace=str(ws))
        config.providers = [_prov("img", kind="image", managed=False), _prov("tts", kind="tts", managed=False),
                            _prov("e", frac=0.1), _prov("c", kind="chat", managed=False)]
        config.get_provider = lambda n: next((p for p in config.providers if p.name == n), None)
        app = FastAPI()
        app.include_router(create_hub_router(config, reaper=False))
        return TestClient(app)

    def test_image_and_media(self, client, ws):
        png = b"\x89PNG fake"
        resp = MagicMock(status_code=200)
        resp.json.return_value = {"data": [{"b64_json": base64.b64encode(png).decode()}]}
        with patch("acai.hub.media.requests.post", return_value=resp) as post:
            r = client.post("/hub/images", json={"prompt": "A red fox, watercolor", "steps": 4, "seed": 1}).json()
        body = post.call_args.kwargs["json"]
        assert post.call_args.args[0] == f"http://127.0.0.1:{_PORTS['img']}/v1/images/generations"
        assert body["model"] == "img" and body["num_inference_steps"] == 4 and body["size"] == "1024x1024"
        assert r["file"].endswith("-a-red-fox-watercolor.png") and open(r["path"], "rb").read() == png
        got = client.get(f"/hub/media/images/{r['file']}")
        assert got.status_code == 200 and got.content == png
        assert client.get("/hub/media/images/..%2Fx").status_code == 404
        assert client.post("/hub/images", json={"prompt": "x", "size": "big"}).status_code == 409
        assert client.post("/hub/images", json={"prompt": "x", "provider": "tts"}).status_code == 409

    def test_speech(self, client):
        resp = MagicMock(status_code=200, content=b"RIFF....WAVE")
        with patch("acai.hub.media.requests.post", return_value=resp) as post:
            r = client.post("/hub/speech", json={"text": "Bonjour", "voice": "alba"}).json()
        assert post.call_args.kwargs["json"] == {"model": "tts", "input": "Bonjour",
                                                 "response_format": "wav", "voice": "alba"}
        assert r["url"].startswith("/api/agent/hub/media/audio/") and r["bytes"] == 12

    def test_services_start_stop_pin(self, client, ws):
        assert client.post("/hub/providers/c/start").status_code == 409        # chat: on demand only
        assert client.post("/hub/providers/nope/start").status_code == 404
        r = client.post("/hub/providers/e/start").json()
        assert r["started"] and r["service"]["name"] == "e"
        st = client.get("/hub/services").json()
        assert st["used"] == 0.1 and st["services"][0]["healthy"] is False and st["guard"]["busy"] is False
        assert {p["name"]: p["kind"] for p in st["providers"]}["img"] == "image"
        assert client.post("/hub/services/e/pin", json={"pinned": True}).json()["pinned"] is True
        assert client.post("/hub/services/e/stop").json() == {"stopped": True}
        assert client.post("/hub/services/e/stop").status_code == 404

    def test_settings(self, client):
        assert client.get("/hub/settings").json() == {"idle_minutes": 0.0, "idle_include_chat": False}
        r = client.put("/hub/settings", json={"idle_minutes": 20}).json()
        assert r == {"idle_minutes": 20.0, "idle_include_chat": False}
        assert client.put("/hub/settings", json={"idle_include_chat": True}).json()["idle_minutes"] == 20.0
        assert client.put("/hub/settings", json={"idle_minutes": "x"}).status_code == 400
        assert client.get("/hub/services").json()["settings"]["idle_include_chat"] is True
