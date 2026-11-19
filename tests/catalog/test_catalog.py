"""Read-only milabench catalog: loader, report join, activation, GPU guard, routes."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from unittest.mock import MagicMock

import pytest

from acai.catalog import guard as guard_mod
from acai.catalog.activate import ActivationError, activation_plan, launch_argv, to_provider
from acai.catalog.milabench import DELETE, assemble_options, build_catalog, load_configs, merge, server_model

BASE = """
_defaults:
  enabled: false
  tags: [homelab]
_serving:
  inherits: _defaults
  group: serving
  tags: [monogpu]
  server:
    backend: vllm
    argv:
      --served-model-name: model
      --gpu-memory-utilization: 0.90
      --max-model-len: 16384
      --no-enable-prefix-caching: true
      --max-logprobs: 64
      --kv-cache-dtype: fp8
_comfy:
  inherits: _defaults
  group: comfyui
"""

TEXT = """
include: [_base.yaml]
_h_gemma:
  inherits: _serving
  tags: [text]
  url: https://huggingface.co/org/Gemma-X
  server:
    argv:
      org/Gemma-X: true
      --speculative-config: '{"model": "org/drafter", "num_speculative_tokens": 3}'
homelab-vllm-gemma-x:
  inherits: _h_gemma
  enabled: true
homelab-vllm-nokv:
  inherits: _h_gemma
homelab-llamacpp-q:
  matrix:
    backend: [native, vulkan]
    concurrency: [1, 8]
  job:
    name: 'homelab-llamacpp-q-{backend}-conc{concurrency}'
    inherits: _defaults
    group: llamacpp
    server:
      argv:
        --repo: org/Q-GGUF
        --file: q.gguf
        --model: org/Q
        --backend: "{backend}"
        --n-gpu-layers: 999
        --parallel: "{concurrency}"
        --ctx-size: "expr({concurrency} * 8192)"
homelab-embed-x:
  inherits: _serving
  tags: [embeddings]
  server:
    argv:
      org/Embed-X: true
      --runner: pooling
      --gpu-memory-utilization: 0.3
"""

THINK = """
include: [text.yaml]
homelab-vllm-gemma-x-think:
  inherits: _h_gemma
  tags: [thinking]
"""

IMAGE = """
include: [_base.yaml]
_omni:
  inherits: _defaults
  group: omni
  server:
    backend: vllm-omni
homelab-omni-flux:
  inherits: _omni
  server:
    argv:
      bfl/flux-s: true
      --quantization: fp8
  client:
    argv:
      --task: t2i
homelab-omni-wan:
  inherits: _omni
  server:
    argv:
      wan/t2v: true
  client:
    argv:
      --task: t2v
homelab-tts-x:
  inherits: _omni
  group: tts
  server:
    argv:
      org/tts-x: true
      --stage-overrides: '{"0": {"gpu_memory_utilization": 0.6}, "1": {"gpu_memory_utilization": 0.2}}'
homelab-comfyui-flux:
  inherits: _comfy
  enabled: true
  argv:
    --model: bfl/flux
"""

REPORT = [
    {"bench": "homelab-vllm-gemma-x.single", "status": "ok", "output_throughput": 70.123,
     "tpot_ms_p50": 12.5, "ttft_ms_p50": 200.0, "mem_peak_gib": 50.0, "vllm.weights_gib": 18.9},
    {"bench": "homelab-vllm-gemma-x.conc32", "status": "ok", "output_throughput": 778.9},
    {"bench": "homelab-vllm-gemma-x.quality", "status": "ok",
     **{f"acc.qualitybench.{t}.think-off": v for t, v in
        [("gsm8k", 0.98), ("ifeval", 0.9), ("mmlu_pro", 0.75), ("lcb", 0.44)]},
     "acc.qualitybench.gsm8k.think-off.ci95": [0.9, 1.0]},
    {"bench": "homelab-vllm-gemma-x-think.quality", "status": "ok",
     **{f"acc.qualitybench.{t}.think-on": v for t, v in [("gsm8k", 0.9), ("ifeval", 0.7), ("lcb", 0.2)]}},
    {"bench": "homelab-comfyui-flux", "status": "ok", "rate_mean": 0.2, "rate_metric": "images/s"},
    {"bench": "homelab-llamacpp-q-native-conc1", "status": "failed", "error": "boom"},
    {"bench": "homelab-omni-flux", "status": "ok", "rate_mean": 0.2, "rate_metric": "images/s",
     "mem_peak_gib": 30.0, "mem_total_gib": 120.0},
    {"bench": "homelab-embed-x.single", "status": "ok", "output_throughput": 1.0,
     "vllm.weights_gib": 2.0, "mem_total_gib": 120.0},
]


@pytest.fixture
def mb(tmp_path):
    d = tmp_path / "homelab"
    d.mkdir()
    for name, text in [("_base.yaml", BASE), ("text.yaml", TEXT), ("thinking.yaml", THINK),
                       ("image.yaml", IMAGE), ("multigpu.yaml", "include: [text.yaml]\n")]:
        (d / name).write_text(text)
    report = tmp_path / "report.json"
    report.write_text(json.dumps(REPORT))
    return str(d), str(report)


class TestLoader:
    def test_merge(self):
        assert merge({"a": {"b": 1, "c": 2}, "l": [1]}, {"a": {"b": 3}, "l": [2]}) == \
            {"a": {"b": 3, "c": 2}, "l": [2]}
        assert merge([1], {"append": [2]}) == [1, 2]
        assert merge({"a": 1, "b": 2}, {"a": DELETE}) == {"b": 2}       # as milabench: across layers

    def test_delete_tag_overrides_an_earlier_layer(self, tmp_path):
        (tmp_path / "a.yaml").write_text("x:\n  argv: {--k: 1, --j: 2}\n")
        (tmp_path / "b.yaml").write_text("include: [a.yaml]\nx:\n  argv:\n    --k: !delete\n")
        assert load_configs(str(tmp_path / "b.yaml"))["x"]["argv"] == {"--j": 2}

    def test_inheritance_tags_matrix_delete(self, mb):
        cfg = load_configs(os.path.join(mb[0], "text.yaml"))
        g = cfg["homelab-vllm-gemma-x"]
        assert g["tags"] == ["homelab", "monogpu", "text"] and g["enabled"] is True
        assert g["server"]["argv"]["--max-model-len"] == 16384 and g["url"].endswith("Gemma-X")
        assert {n for n in cfg if n.startswith("homelab-llamacpp")} == {
            f"homelab-llamacpp-q-{b}-conc{c}" for b in ("native", "vulkan") for c in (1, 8)}
        assert cfg["homelab-llamacpp-q-vulkan-conc8"]["server"]["argv"]["--parallel"] == "8"

    def test_assemble(self):
        argv = assemble_options({"m/x": True, "--flag": True, "--n": 2, "--off": None, "--l": [1, 2]})
        assert argv == ["m/x", "--flag", "--n", "2", "--l", "1,2"]
        assert server_model(["--a", "1", "m/x", "--b"]) == "m/x"


class TestCatalog:
    def test_entries_and_results(self, mb):
        cat = build_catalog(*mb)
        assert cat.errors == []
        assert cat.categories() == {"image": 4, "text": 7}      # think is a variant, multigpu skipped
        g = cat.entries["homelab-vllm-gemma-x"]
        assert g["model"] == "org/Gemma-X" and g["category"] == "text" and g["backend"] == "vllm"
        assert g["variants"] == ["homelab-vllm-gemma-x-think"]
        assert cat.entries["homelab-vllm-gemma-x-think"]["variant_of"] == "homelab-vllm-gemma-x"
        r = g["results"]
        assert r["status"] == "ok" and r["perf"]["single"]["output_throughput"] == 70.12
        assert r["perf"]["conc32"]["output_throughput"] == 778.9
        assert r["quality"]["gsm8k.think-on"] == 0.9                 # folded from the variant
        assert r["quality_avg"] == {"think-off": 76.8, "think-on": 60.0}
        assert r["weights_gib"] == 18.9 and r["mem_peak_gib"] == 50.0
        assert cat.entries["homelab-comfyui-flux"]["results"]["rate"] == {"value": 0.2, "metric": "images/s"}
        q = cat.entries["homelab-llamacpp-q-native-conc1"]["results"]
        assert q["status"] == "failed" and "boom" in q["errors"][0]
        assert [e["name"] for e in cat.list("image")][0] == "homelab-comfyui-flux"
        assert len(cat.list(include_variants=True)) == 12

    def test_bad_file_does_not_hide_others(self, mb):
        with open(os.path.join(mb[0], "broken.yaml"), "w") as f:
            f.write("include: [missing.yaml]\n")
        cat = build_catalog(*mb)
        assert any("broken.yaml" in e for e in cat.errors) and "homelab-vllm-gemma-x" in cat.entries

    def test_report_names_with_dots(self, tmp_path):
        from acai.catalog.milabench import _bench_base, _match_entry

        names = {"homelab-embed-qwen3-0.6b", "homelab-x"}
        assert _match_entry("homelab-embed-qwen3-0.6b", names) == "homelab-embed-qwen3-0.6b"
        assert _match_entry("homelab-embed-qwen3-0.6b.single", names) == "homelab-embed-qwen3-0.6b"
        assert _bench_base("homelab-embed-qwen3-0.6b.conc8") == ("homelab-embed-qwen3-0.6b", "conc8")
        assert _bench_base("homelab-embed-qwen3-0.6b") == ("homelab-embed-qwen3-0.6b", "")

    def test_no_report(self, mb):
        assert build_catalog(mb[0], None).entries["homelab-vllm-gemma-x"]["results"] is None


class TestActivate:
    def test_launch_argv_cleanup(self):
        argv = launch_argv(["m", "--served-model-name", "model", "--gpu-memory-utilization", "0.9",
                            "--no-enable-prefix-caching", "--max-logprobs=64", "--port", "1"], cap=0.65)
        assert argv == ["m", "--gpu-memory-utilization", "0.65"]
        assert launch_argv(["m"], cap=0.5) == ["m", "--gpu-memory-utilization", "0.5"]
        assert launch_argv(["m", "--gpu-memory-utilization=0.3"], cap=0.65)[-1] == "0.3"

    def test_provider(self, mb, monkeypatch):
        monkeypatch.setenv("ACAI_HUB_VLLM_BIN", "/v/bin/vllm")
        e = build_catalog(*mb).entries["homelab-vllm-gemma-x"]
        prov, warnings = to_provider(e, port=9200)
        assert warnings == [] and prov.kind == "chat" and prov.gpu_memory == 0.55
        assert prov.name == "vllm-gemma-x" and prov.backend == "vllm" and prov.context_window == 16384
        assert prov.models[0].name == "org/Gemma-X" and prov.managed
        argv = shlex.split(prov.build_command())
        assert argv[:3] == ["/v/bin/vllm", "serve", "org/Gemma-X"]
        assert argv[argv.index("--port") + 1] == "9200"
        assert argv[argv.index("--served-model-name") + 1] == "vllm-gemma-x"
        assert json.loads(argv[argv.index("--speculative-config") + 1])["model"] == "org/drafter"
        assert argv[argv.index("--gpu-memory-utilization") + 1] == "0.55"
        assert "--no-enable-prefix-caching" not in argv and "--enable-auto-tool-choice" in argv
        assert argv.count("org/Gemma-X") == 1
        plan = activation_plan(e)
        assert plan["kind"] == "chat" and plan["provider"]["name"] == "vllm-gemma-x"

    def test_not_activatable(self, mb):
        cat = build_catalog(*mb)
        with pytest.raises(ActivationError, match="comfyui/comfyui entries cannot"):
            to_provider(cat.entries["homelab-comfyui-flux"])
        with pytest.raises(ActivationError, match="video generation"):
            to_provider(cat.entries["homelab-omni-wan"])

    def test_embedding(self, mb):
        prov, _ = to_provider(build_catalog(*mb).entries["homelab-embed-x"])
        argv = shlex.split(prov.build_command())
        assert prov.kind == "embedding" and prov.gpu_memory == 0.05        # (2 + 4) / 120
        assert argv[argv.index("--gpu-memory-utilization") + 1] == "0.05"
        assert "--enable-auto-tool-choice" not in argv and argv.count("--gpu-memory-utilization") == 1

    def test_image_and_tts(self, mb, monkeypatch):
        monkeypatch.setenv("ACAI_HUB_OMNI_BIN", "/o/vllm")
        cat = build_catalog(*mb)
        prov, _ = to_provider(cat.entries["homelab-omni-flux"])
        argv = shlex.split(prov.build_command())
        assert prov.kind == "image" and argv[:3] == ["/o/vllm", "serve", "bfl/flux-s"] and "--omni" in argv
        assert prov.gpu_memory == 0.275 and "--gpu-memory-utilization" not in argv   # 30 * 1.1 / 120
        prov, _ = to_provider(cat.entries["homelab-tts-x"])
        argv = shlex.split(prov.build_command())
        stages = json.loads(argv[argv.index("--stage-overrides") + 1])
        assert prov.kind == "tts" and prov.gpu_memory == 0.55                         # 0.8 scaled to the cap
        assert stages == {"0": {"gpu_memory_utilization": 0.412}, "1": {"gpu_memory_utilization": 0.138}}

    def test_llamacpp(self, mb, tmp_path, monkeypatch):
        root = tmp_path / "llama.cpp"
        (root / "build-cuda" / "bin").mkdir(parents=True)
        (root / "build-cuda" / "bin" / "llama-server").write_text("")
        snap = tmp_path / "hub" / "models--org--Q-GGUF" / "snapshots" / "abc"
        snap.mkdir(parents=True)
        (snap / "q.gguf").write_text("")
        monkeypatch.setenv("ACAI_HUB_LLAMACPP_ROOT", str(root))
        monkeypatch.setenv("ACAI_HUB_HF_CACHE", str(tmp_path / "hub"))
        cat = build_catalog(*mb)
        prov, warnings = to_provider(cat.entries["homelab-llamacpp-q-native-conc8"])
        argv = shlex.split(prov.build_command())
        assert warnings == [] and prov.backend == "llamacpp" and prov.kind == "chat"
        assert argv[0] == str(root / "build-cuda" / "bin" / "llama-server")
        assert argv[argv.index("--model") + 1] == str(snap / "q.gguf")
        assert argv[argv.index("--ctx-size") + 1] == "65536" and "--jinja" in argv
        assert argv[argv.index("--alias") + 1] == prov.name and prov.context_window == 8192
        for wrapper in ("--repo", "--file", "--backend"):
            assert wrapper not in argv
        assert prov.gpu_memory == 0.4                                                 # no measurement
        _, warnings = to_provider(cat.entries["homelab-llamacpp-q-vulkan-conc1"])
        assert any("llama-server not found" in w for w in warnings)


class TestGuard:
    def test_queue_pids(self, tmp_path, monkeypatch):
        monkeypatch.setattr(guard_mod, "_nvidia_pids", lambda: [])
        dead = subprocess.Popen([sys.executable, "-c", "pass"])
        dead.wait()
        (tmp_path / "chain.pids").write_text(f"{dead.pid}\n")
        res = guard_mod.gpu_busy(queue_pids=str(tmp_path / "*.pids"), patterns=())
        assert not res.busy
        (tmp_path / "live.pids").write_text(f"{os.getpid()}\n")
        res = guard_mod.gpu_busy(queue_pids=str(tmp_path / "*.pids"), patterns=())
        assert res.busy and "live.pids" in res.reasons[0]

    def test_patterns_and_ignore(self, monkeypatch):
        monkeypatch.setattr(guard_mod, "_nvidia_pids", lambda: [])
        p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)", "fake-vllm-serve-marker"])
        try:
            res = guard_mod.gpu_busy(queue_pids="", patterns=(r"fake-vllm-serve-marker",))
            assert res.busy and str(p.pid) in res.reasons[0]
            res = guard_mod.gpu_busy(queue_pids="", patterns=(r"fake-vllm-serve-marker",),
                                     ignore_pids={p.pid})
            assert not res.busy
        finally:
            p.kill()
            p.wait()

    def test_nvidia_and_off(self, monkeypatch):
        monkeypatch.setattr(guard_mod, "_nvidia_pids", lambda: [999999])
        assert guard_mod.gpu_busy(queue_pids="", patterns=()).busy
        monkeypatch.setenv("ACAI_HUB_GPU_GUARD", "off")
        assert not guard_mod.gpu_busy(queue_pids="", patterns=()).busy


class TestRoutes:
    @pytest.fixture
    def client(self, mb, tmp_path, monkeypatch):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        import acai.catalog as catalog
        from acai.orchestrator.routes.catalog import create_catalog_router

        monkeypatch.setenv("ACAI_HUB_MILABENCH_CONFIG", mb[0])
        monkeypatch.setenv("ACAI_HUB_MILABENCH_REPORT", mb[1])
        monkeypatch.setenv("ACAI_HUB_GPU_GUARD", "off")
        catalog._cache.clear()
        config = MagicMock(workspace=str(tmp_path / "ws"), providers=[])
        os.makedirs(config.workspace)
        app = FastAPI()
        app.include_router(create_catalog_router(config))
        return TestClient(app), config

    def test_list_get_activate(self, client):
        cl, config = client
        res = cl.get("/catalog").json()
        assert res["categories"]["text"] == 7 and res["report"].endswith("report.json")
        names = {e["name"]: e for e in res["entries"]}
        assert names["homelab-vllm-gemma-x"]["activatable"] and not names["homelab-comfyui-flux"]["activatable"]
        assert "homelab-vllm-gemma-x-think" not in names
        assert len(cl.get("/catalog?category=image").json()["entries"]) == 4
        assert cl.get("/catalog/guard").json() == {"busy": False, "reasons": []}

        e = cl.get("/catalog/homelab-vllm-gemma-x").json()
        assert e["plan"]["provider"]["name"] == "vllm-gemma-x" and e["variant_entries"][0]["name"].endswith("-think")
        assert cl.get("/catalog/homelab-comfyui-flux").json()["plan"] is None
        assert cl.get("/catalog/nope").status_code == 404

        r = cl.post("/catalog/homelab-vllm-gemma-x/activate", json={}).json()
        assert r["saved"] is False and "serve org/Gemma-X" in r["command"] and config.providers == []
        r = cl.post("/catalog/homelab-vllm-gemma-x/activate", json={"save": True, "port": 9300}).json()
        assert r["saved"] and [p.name for p in config.providers] == ["vllm-gemma-x"]
        assert config.providers[0].server_port == 9300
        assert os.path.isfile(os.path.join(config.workspace, "providers.yaml")) or \
            any(f.endswith(".yaml") for _, _, fs in os.walk(config.workspace) for f in fs)
        cl.post("/catalog/homelab-vllm-gemma-x/activate", json={"save": True})
        assert len(config.providers) == 1
        assert cl.post("/catalog/homelab-comfyui-flux/activate", json={}).status_code == 400


@pytest.mark.skipif(not os.path.isdir("/opt/work/benchdevenv/milabench/config/homelab"),
                    reason="no milabench checkout")
def test_real_homelab_suite_loads():
    from acai.catalog.milabench import latest_report

    cat = build_catalog("/opt/work/benchdevenv/milabench/config/homelab",
                        latest_report("/opt/milabench/runs"))
    assert cat.errors == [] and "text" in cat.categories()
    serving = [e for e in cat.entries.values() if e["group"] == "serving" and e["backend"] == "vllm"]
    for e in serving:
        assert e["model"], e["name"]
        to_provider(e)[0].build_command()       # every vLLM entry builds a valid template
