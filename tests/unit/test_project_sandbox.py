"""Per-project sandbox settings: Project.sandbox overrides of the system sandbox config."""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import pytest

from acai.orchestrator.config import SandboxConfig
from acai.orchestrator.projects import Project, ProjectStore, clean_sandbox_overrides
from acai.worker.sandbox.container import ContainerSandbox
from acai.worker.sandbox_proxy import SandboxProxy, config_key, effective_config


def _run(rc=0, stderr=""):
    m = MagicMock()
    m.returncode, m.stdout, m.stderr = rc, "", stderr
    return m


class TestCleanOverrides:
    def test_drops_unknown_and_empty(self):
        out = clean_sandbox_overrides({"image": " img ", "memory_limit": "", "type": "none",
                                       "env": {"A": "1", " ": "x"}, "readonly_paths": "/a\n\n/b",
                                       "network": "false", "gpu": True})
        assert out == {"image": "img", "env": {"A": "1"}, "readonly_paths": ["/a", "/b"],
                       "network": False, "gpu": True}

    def test_relative_paths_rejected(self):
        with pytest.raises(ValueError, match="not absolute"):
            clean_sandbox_overrides({"writable_paths": ["rel/path"]})
        with pytest.raises(ValueError, match="containerfile"):
            clean_sandbox_overrides({"containerfile": "Containerfile"})

    def test_project_round_trip(self, tmp_path):
        store = ProjectStore(str(tmp_path))
        store.save(Project(name="p", sandbox={"image": "x"}))
        assert store.get("p").sandbox == {"image": "x"}
        # definitions written before the field load with no overrides
        (tmp_path / "old").mkdir()
        (tmp_path / "old" / "definition.json").write_text('{"name": "old"}')
        assert store.get("old").sandbox == {}


class TestEffectiveConfig:
    base = SandboxConfig(type="podman", image="acai-sandbox", memory_limit="12G",
                         env={"PATH": "/bin", "A": "0"}, readonly_paths=["/tools"])

    def test_no_overrides_is_default(self):
        assert effective_config(self.base, None) is self.base
        assert effective_config(self.base, {}) is self.base

    def test_merge(self):
        cfg = effective_config(self.base, {"image": "localhost/lython-sb", "memory_limit": "16G",
                                           "env": {"A": "1"}, "readonly_paths": ["/tools", "/llvm"],
                                           "gpu": True})
        assert cfg.image == "localhost/lython-sb" and cfg.memory_limit == "16G" and cfg.gpu
        assert cfg.env == {"PATH": "/bin", "A": "1"}
        assert cfg.readonly_paths == ["/tools", "/llvm"]
        assert self.base.env == {"PATH": "/bin", "A": "0"}   # default untouched

    def test_containerfile_tag_follows_content(self, tmp_path):
        cf = tmp_path / "Containerfile"
        cf.write_text("FROM localhost/acai-sandbox\n")
        a = effective_config(self.base, {"containerfile": str(cf)}, "/w/.worktrees/LyThon")
        assert a.image.startswith("acai-sandbox-lython:") and a.containerfile == str(cf)
        cf.write_text("FROM localhost/acai-sandbox\nRUN true\n")
        b = effective_config(self.base, {"containerfile": str(cf)}, "/w/.worktrees/LyThon")
        assert a.image != b.image and config_key(a) != config_key(b)

    def test_invalid_overrides_fall_back(self):
        assert effective_config(self.base, {"writable_paths": ["rel"]}) is self.base


class TestProxyRecycles:
    def test_changed_settings_restart_the_sandbox(self):
        proxy = SandboxProxy(default_config=SandboxConfig(type="podman"))
        first, second = MagicMock(), MagicMock()
        first.running = second.running = True
        ctx = {"project_path": "/projects/a"}
        with patch("acai.worker.sandbox.create_sandbox", side_effect=[first, second]) as create:
            proxy._ensure_started(ctx)
            proxy._ensure_started(ctx)                      # same settings: reused
            assert create.call_count == 1
            proxy._ensure_started({**ctx, "sandbox": {"image": "other"}})
        assert create.call_count == 2
        first.stop.assert_called_once()
        assert create.call_args[0][0].image == "other"
        assert second.start.call_args.kwargs["sandbox_config"].image == "other"


class TestEnsureImage:
    def test_containerfile_builds_base_then_project_image(self, tmp_path):
        cf = tmp_path / "Containerfile"
        cf.write_text("FROM localhost/acai-sandbox\n")
        sb = ContainerSandbox(runtime="podman", image="acai-sandbox-p:abc", containerfile=str(cf))
        popen = MagicMock()
        popen.stdout, popen.wait.return_value = iter([]), 0
        with patch("subprocess.run", return_value=_run(1)), \
             patch("subprocess.Popen", return_value=popen) as p, \
             patch("acai.worker.sandbox.container._find_repo_root", return_value="/repo"):
            sb._ensure_image()
        tags = [c.args[0][c.args[0].index("-t") + 1] for c in p.call_args_list]
        assert tags == ["localhost/acai-sandbox", "localhost/acai-sandbox-p:abc"]
        assert p.call_args_list[1].args[0][-1] == str(tmp_path)

    def test_foreign_image_is_pulled_not_built(self):
        sb = ContainerSandbox(runtime="podman", image="ghcr.io/me/sb:1")
        with patch("subprocess.run", side_effect=[_run(1), _run(0)]) as run, \
             patch("subprocess.Popen") as popen:
            sb._ensure_image()
        assert run.call_args_list[1].args[0] == ["podman", "pull", "ghcr.io/me/sb:1"]
        popen.assert_not_called()

    def test_foreign_image_pull_failure_explains(self):
        sb = ContainerSandbox(runtime="podman", image="ghcr.io/me/sb:1")
        with patch("subprocess.run", side_effect=[_run(1), _run(125, "denied")]):
            with pytest.raises(RuntimeError, match="FROM localhost/acai-sandbox"):
                sb._ensure_image()
