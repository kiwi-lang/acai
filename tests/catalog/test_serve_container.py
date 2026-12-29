"""Serving a milabench entry from ACAI: container commands, catalog lookup, argv overrides, memwatch."""

from __future__ import annotations

import shlex
import subprocess
from unittest.mock import MagicMock

import pytest

from acai.catalog.activate import container_command, container_env, to_provider
from acai.catalog.milabench import build_catalog
from acai.cli.serve import apply_server_args
from acai.provider import memwatch as mw

TEXT = """
_serving:
  group: serving
  server:
    backend: vllm
    argv:
      --served-model-name: model
      --gpu-memory-utilization: 0.90
      --max-model-len: 262144
      --max-num-seqs: 32
      --kv-cache-dtype: fp8
homelab-vllm-box-fp8:
  inherits: _serving
  enabled: true
  server:
    command: [podman, run, --rm, --replace, --name, milabench-box, --network=host, docker.io/vllm/vllm-openai:box]
    argv:
      org/Box-FP8: true
      --tool-call-parser: box
      --kv-cache-memory-bytes: 10737418240
homelab-vllm-box-nvfp4:
  inherits: homelab-vllm-box-fp8
  server:
    argv:
      org/Box-FP8: null
      org/Box-NVFP4: true
"""


@pytest.fixture
def cat(tmp_path):
    d = tmp_path / "homelab"
    d.mkdir()
    (d / "text.yaml").write_text(TEXT)
    return build_catalog(str(d), None), str(d)


def test_container_command_renames_and_keeps_rm(tmp_path):
    cmd, name = container_command(["podman", "run", "--replace", "--name", "milabench-x", "img"], "p")
    assert name == "acai-p" and cmd[:5] == ["podman", "run", "--name", "acai-p", "--rm"]
    assert "milabench-x" not in cmd and cmd[-1] == "img" and "--replace" in cmd
    cmd, name = container_command(["docker", "run", "--name=x", "--rm", "img"], "q")
    assert name == "acai-q" and cmd.count("--rm") == 1 and "--name=x" not in cmd
    assert container_command(["/usr/bin/server", "--flag"], "p") == (["/usr/bin/server", "--flag"], "")
    cmd, _ = container_command(["podman", "run", "img"], "p", cache_dir=str(tmp_path / "c"))
    assert cmd[-5:] == ["-v", f"{tmp_path / 'c'}:/root/.cache", "-e", "TRITON_CACHE_DIR=/root/.cache/triton", "img"]
    assert not (tmp_path / "c").exists()                 # made at launch, not by a plan
    cmd, _ = container_command(["podman", "run", "img"], "p", memory_gib=65)
    assert "--memory=65g" in cmd and "--memory-swap=65g" in cmd and cmd[-1] == "img"
    cmd, _ = container_command(["podman", "run", "--memory", "10g", "img"], "p", memory_gib=65)
    assert "--memory=65g" not in cmd


def test_container_entry_to_provider(cat, monkeypatch, tmp_path):
    catalog, _ = cat
    e = catalog.entries["homelab-vllm-box-nvfp4"]
    assert e["server_command"][0] == "podman" and e["model"] == "org/Box-NVFP4"
    monkeypatch.setattr("acai.catalog.activate._mem_total_gib", lambda: 120.0)
    monkeypatch.setenv("ACAI_HUB_CONTAINER_CACHE", str(tmp_path / "cc"))
    prov, warnings = to_provider(e, port=9300)
    argv = shlex.split(prov.build_command())
    image = argv.index("docker.io/vllm/vllm-openai:box")
    assert argv[:2] == ["podman", "run"] and "vllm" not in argv[:image]
    assert argv[argv.index("--name") + 1] == "acai-vllm-box-nvfp4" and "--memory=66g" in argv
    assert f"{tmp_path / 'cc' / 'vllm-openai_box'}:/root/.cache" in argv
    assert argv[image + 1] == "org/Box-NVFP4" and "org/Box-FP8" not in argv
    assert argv[argv.index("--port") + 1] == "9300"
    assert argv[argv.index("--gpu-memory-utilization") + 1] == "0.55"
    assert argv[argv.index("--kv-cache-memory-bytes") + 1] == "10737418240"
    assert prov.extra == {"source": "homelab-vllm-box-nvfp4", "container": "acai-vllm-box-nvfp4",
                          "container_runtime": "podman",
                          "container_cache": str(tmp_path / "cc" / "vllm-openai_box")}


def test_find(cat, monkeypatch):
    from acai import catalog as catalog_pkg

    _, folder = cat
    monkeypatch.setattr(catalog_pkg, "_paths", lambda: (folder, None))
    for name in ("homelab-vllm-box-nvfp4", "vllm-box-nvfp4", "VLLM-Box-NVFP4"):
        assert catalog_pkg.find(name, folder)["name"] == "homelab-vllm-box-nvfp4"
    assert catalog_pkg.find("vllm-box-nvfp4", folder + "/text.yaml")["name"] == "homelab-vllm-box-nvfp4"
    assert catalog_pkg.find("nope", folder) is None


def test_apply_server_args():
    argv = ["m", "--max-num-seqs", "32", "--enforce-eager", "--max-model-len=262144", "--kv-cache-dtype", "fp8"]
    out = apply_server_args(argv, "--max-num-seqs 8 --max-model-len 131072 --enforce-eager=! --x")
    assert out == ["m", "--kv-cache-dtype", "fp8", "--max-num-seqs", "8", "--max-model-len", "131072", "--x"]
    assert apply_server_args(argv, "") == argv
    with pytest.raises(ValueError):
        apply_server_args(argv, "positional")


def _mem(available_gb, free_gb=50.0, total_gb=120.0):
    g = 2**30
    return lambda: {"MemTotal": int(total_gb * g), "MemAvailable": int(available_gb * g),
                    "MemFree": int(free_gb * g), "Cached": 0, "SwapTotal": 0, "SwapFree": 0}


class TestMemWatch:
    def test_available_floor(self):
        w = mw.MemWatch(lambda r: None, min_available_gb=8, meminfo_fn=_mem(20), psi_fn=lambda: 0.0)
        assert w.check() is None
        w._meminfo = _mem(7.5)
        assert "MemAvailable 7.5" in w.check()
        assert w.peak_used_gb == pytest.approx(112.5)

    def test_pressure(self):
        w = mw.MemWatch(lambda r: None, meminfo_fn=_mem(60), psi_fn=lambda: 35.0, confined_fn=lambda p: None)
        assert "pressure" in w.check()

    def test_pressure_confined_to_a_cgroup(self):
        w = mw.MemWatch(lambda r: None, meminfo_fn=_mem(60), psi_fn=lambda: 35.0,
                        confined_fn=lambda p: "/sys/fs/cgroup/sandbox")
        assert w.check() is None                             # a sandbox at its cap: a warning only
        w._confined = lambda p: None
        assert w.check() is None                             # just killed: avg10 still decaying
        w._confined_seen -= 61
        assert "pressure" in w.check()

    def test_confined_pressure(self, tmp_path):
        def cg(path, limit, current, full):
            path.mkdir(parents=True)
            (path / "memory.max").write_text(f"{limit}\n")
            (path / "memory.current").write_text(f"{current}\n")
            (path / "memory.pressure").write_text(
                f"some avg10={full} avg60=0 avg300=0 total=1\nfull avg10={full} avg60=0 avg300=0 total=1\n")
        cg(tmp_path / "free", "max", 10, 60.0)               # no limit: not confined
        cg(tmp_path / "roomy", 100, 50, 60.0)                # far from its limit
        assert mw.confined_pressure(60.0, root=str(tmp_path)) is None
        cg(tmp_path / "box", 100, 99, 60.0)
        assert mw.confined_pressure(60.0, root=str(tmp_path)) == str(tmp_path / "box")
        assert mw.confined_pressure(200.0, root=str(tmp_path)) is None   # explains too little of it

    def test_driver_messages(self):
        w = mw.MemWatch(lambda r: None, meminfo_fn=_mem(60), psi_fn=lambda: None)
        oom = "NVRM: nvAssertOkFailedNoLog: Assertion failed: NV_ERR_NO_MEMORY"
        assert w.check([oom]) is None                        # plenty available: a warning only
        assert "Xid" in w.check(["NVRM: Xid (PCI:0000:01:00): 31, pid=1"])
        w._meminfo = _mem(20)
        assert "NV_ERR_NO_MEMORY" in w.check([oom])

    def test_evicts_model_cache_when_free_is_low(self, tmp_path, monkeypatch):
        (tmp_path / "w.safetensors").write_bytes(b"x" * 10)
        seen = []
        monkeypatch.setattr(mw, "evict_page_cache", lambda paths: seen.append(paths) or 10)
        w = mw.MemWatch(lambda r: None, evict_paths=[str(tmp_path), "/does/not/exist"], min_free_gb=8,
                        meminfo_fn=_mem(60, free_gb=2), psi_fn=lambda: None)
        assert w.check() is None and seen == [[str(tmp_path)]]
        w.check()
        assert len(seen) == 1 and w._evict_every == 300       # freed nothing: back off

    def test_thread_trips_once(self, tmp_path):
        trips = []
        w = mw.MemWatch(trips.append, interval=0.01, kernel_log=False, log_path=str(tmp_path / "m.jsonl"),
                        meminfo_fn=_mem(2), psi_fn=lambda: None).start()
        w._thread.join(timeout=5)
        w.stop()
        assert len(trips) == 1 and w.reason == trips[0]
        log = (tmp_path / "m.jsonl").read_text()
        assert '"trip"' in log and '"stop"' in log


def test_stop_container(monkeypatch):
    from acai.provider import server as srv

    calls = []
    monkeypatch.setattr(srv.subprocess, "run", lambda argv, **kw: calls.append(argv[1:]) or MagicMock())
    srv.stop_container("acai-x", "podman")
    assert calls == [["stop", "-t", "10", "acai-x"], ["rm", "-f", "acai-x"]]
    calls.clear()
    srv.stop_container("acai-x", "podman", kill=True)
    assert calls == [["kill", "acai-x"], ["rm", "-f", "acai-x"]]
    calls.clear()
    srv.stop_container("", "podman")
    assert calls == []
    monkeypatch.setattr(srv.subprocess, "run", MagicMock(side_effect=subprocess.TimeoutExpired("x", 1)))
    srv.stop_container("acai-x")                              # never raises


def test_llmserver_kill_now_and_stop_remove_the_container(monkeypatch, tmp_path):
    from acai.provider import server as srv
    from acai.provider.config import ProviderConfig

    stopped = []
    monkeypatch.setattr(srv, "stop_container", lambda name, rt="podman", **kw: stopped.append((name, kw)))
    prov = ProviderConfig(name="p", backend="vllm", launch_template="podman run img",
                          extra={"container": "acai-p", "container_runtime": "podman"})
    s = srv.LLMServer(prov, workspace=str(tmp_path))
    assert s.container == "acai-p"
    s.kill_now()
    assert stopped == [("acai-p", {"kill": True})]


def test_container_env():
    cmd = ["podman", "run", "-e", "A=1", "--env", "B=x=y", "--env=C=3", "-e", "NOVALUE", "-v", "a:b", "img"]
    assert container_env(cmd) == {"A": "1", "B": "x=y", "C": "3"}
    assert container_env([]) == {}


def test_memory_scope_argv(monkeypatch):
    from acai.provider import server as srv

    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/" + name)
    assert srv.memory_scope_argv(65) == ["/usr/bin/systemd-run", "--user", "--scope", "--quiet",
                                         "-p", "MemoryMax=65G", "-p", "MemorySwapMax=0", "--"]
    assert srv.memory_scope_argv(0) == [] and srv.memory_scope_argv(None) == []
    monkeypatch.setattr("shutil.which", lambda name: None)
    assert srv.memory_scope_argv(65) == []


def test_hub_removes_the_container_of_a_dead_record(tmp_path, monkeypatch):
    """A ``podman run`` client that died leaves its container running: the hub stops it when it
    drops the record."""
    import subprocess as sp

    from acai.hub import manager as hub
    from acai.provider import server as srv
    from acai.provider.config import ProviderConfig

    stopped = []
    monkeypatch.setattr(srv, "stop_container", lambda name, rt="podman", **kw: stopped.append((name, rt, kw)))
    proc = sp.Popen(["sleep", "30"])
    prov = ProviderConfig(name="p", backend="vllm", launch_template="podman run img",
                          extra={"container": "acai-p", "container_runtime": "podman"})
    hub.record(str(tmp_path), "p", prov, proc.pid, 0.4)
    assert [r["name"] for r in hub.records(str(tmp_path))] == ["p"] and stopped == []
    proc.kill()
    proc.wait()
    assert hub.records(str(tmp_path)) == []
    assert stopped == [("acai-p", "podman", {"kill": True})]
