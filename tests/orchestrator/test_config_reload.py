"""acai.orchestrator.config_reload: acai.yaml changes without a restart."""

from __future__ import annotations

import os
import time

import pytest
import yaml

from acai.orchestrator import config_reload
from acai.orchestrator.config import AcaiConfig, config_global, load_config, option


@pytest.fixture
def setup(tmp_path, monkeypatch):
    for k in list(os.environ):
        if k.startswith("ACAI_") and k not in ("ACAI_MACHINE",):
            monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("ACAI_MACHINE", "none")
    path = tmp_path / "acai.yaml"
    base = {"workspace": str(tmp_path / "ws"), "worker": {"max_sandboxes": 3, "concurrency": 2},
            "tracker": {"max_runs": 4}, "sandbox": {"memory_limit": "8G", "env": {"A": "1"}},
            "limits": {"agents": 4}}
    path.write_text(yaml.safe_dump(base))
    token = config_global.set(None)
    load_config(str(path))
    config = AcaiConfig()
    listeners = list(config_reload._listeners)
    config_reload._listeners.clear()
    config_reload.attach(config, str(path))
    yield path, base, config
    config_reload._listeners[:] = listeners
    config_global.reset(token)


def _write(path, data):
    path.write_text(yaml.safe_dump(data))
    st = os.stat(path)
    os.utime(path, (st.st_atime, st.st_mtime + 2))  # a distinct stamp even on coarse clocks


def test_reload_applies_values_sections_and_hooks(setup):
    path, base, config = setup
    seen = []
    config_reload.on_reload(lambda changed: seen.append(sorted(changed)))
    sandbox_obj = config.sandbox
    assert option("worker.max_sandboxes", int, 1) == 3

    base["worker"]["max_sandboxes"] = 4
    base["sandbox"]["env"]["B"] = "2"
    base["sandbox"]["memory_limit"] = "6G"
    _write(path, base)
    res = config_reload.reload()

    assert set(res["changed"]) == {"worker.max_sandboxes", "sandbox.env.B", "sandbox.memory_limit"}
    assert res["restart_needed"] == []
    assert option("worker.max_sandboxes", int, 1) == 4
    assert config.sandbox is sandbox_obj and sandbox_obj.memory_limit == "6G"
    assert sandbox_obj.env.get("B") == "2"
    assert seen == [sorted(res["changed"])]
    assert config_reload.reload() == {"changed": []}  # unchanged file: nothing to do


def test_broken_file_keeps_the_running_config(setup):
    path, base, config = setup
    path.write_text("worker: [unclosed\n")
    st = os.stat(path)
    os.utime(path, (st.st_atime, st.st_mtime + 2))
    res = config_reload.reload()
    assert "error" in res
    assert option("worker.max_sandboxes", int, 1) == 3


def test_restart_keys_are_reported(setup):
    path, base, config = setup
    base["worker"]["port"] = 6000
    base["queue"] = {"url": "sqlite:///x.db"}
    _write(path, base)
    res = config_reload.reload()
    assert res["restart_needed"] == ["queue.url", "worker.port"]


def test_dispatcher_and_proxy_take_new_limits(setup):
    from acai.tracker.dispatch import Dispatcher
    from acai.worker.sandbox_proxy import SandboxProxy

    path, base, config = setup
    d = Dispatcher(service=None, run_ticket=None)
    p = SandboxProxy(config.sandbox)
    fixed = SandboxProxy(config.sandbox, max_sandboxes=2)
    for fn in (d.apply_limits, p.apply_limits, fixed.apply_limits):
        config_reload.on_reload(fn)
    assert (d.max_runs, p.max_sandboxes) == (4, 3)

    base["tracker"]["max_runs"] = 6
    base["worker"]["max_sandboxes"] = 6
    base["limits"]["agents"] = 5
    _write(path, base)
    config_reload.reload()
    assert (d.max_runs, p.max_sandboxes, fixed.max_sandboxes) == (5, 5, 2)


def test_watcher_picks_up_a_change(setup, monkeypatch):
    path, base, config = setup
    monkeypatch.setattr(config_reload, "_watcher", None)
    config_reload.start_watcher(config, str(path), poll=0.05)
    base["worker"]["max_sandboxes"] = 7
    _write(path, base)
    deadline = time.time() + 10
    while time.time() < deadline and (config_reload.last() or {}).get("changed") != ["worker.max_sandboxes"]:
        time.sleep(0.05)
    assert config_reload.last()["changed"] == ["worker.max_sandboxes"]
    assert option("worker.max_sandboxes", int, 1) == 7


def test_changed_keys():
    assert config_reload.changed_keys({"a": {"b": 1, "c": [1]}}, {"a": {"b": 1, "c": [2]}, "d": 0}) == {"a.c", "d"}
