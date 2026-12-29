"""Process-group kill on timeout, the orphan sandbox reaper and the global agent limit."""

import os
import subprocess
import time

import pytest

from acai.tools._lib import proc as _proc
from acai.worker.sandbox import container


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:
        with open(f"/proc/{pid}/stat") as f:      # a zombie is dead
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:                     # reaped between the two checks
        return False


class TestRunKillsGroup:
    def test_grandchild_dies_on_timeout(self, tmp_path):
        pidfile = tmp_path / "pid"
        # bash starts a grandchild (sleep) that outlives bash under subprocess.run
        cmd = ["bash", "-c", f"sleep 30 & echo $! > {pidfile}; wait"]
        with pytest.raises(subprocess.TimeoutExpired):
            _proc.run(cmd, capture_output=True, text=True, timeout=1)
        pid = int(pidfile.read_text())
        for _ in range(50):
            if not _alive(pid):
                break
            time.sleep(0.05)
        assert not _alive(pid)

    def test_output_and_returncode(self):
        r = _proc.run("echo hi; echo err >&2; exit 3", shell=True, capture_output=True, text=True, timeout=10)
        assert (r.stdout, r.stderr, r.returncode) == ("hi\n", "err\n", 3)

    def test_partial_output_on_timeout(self):
        with pytest.raises(subprocess.TimeoutExpired) as exc:
            _proc.run(["bash", "-c", "echo started; sleep 30"], capture_output=True, text=True, timeout=1)
        assert "started" in exc.value.output

    def test_bash_tool_reports_timeout(self):
        from acai.tools.shell import bash

        assert "timeout after 1s" in bash("sleep 5", timeout_s=1)


class TestReaper:
    def _ps(self, monkeypatch, listing):
        calls = []

        def run(args, **kw):
            calls.append(args)
            out = listing if args[1] == "ps" else ""
            return subprocess.CompletedProcess(args, 0, out, "")

        monkeypatch.setattr(container.subprocess, "run", run)
        return calls

    def test_removes_orphans_keeps_live(self, monkeypatch):
        me = container.owner_tag()
        listing = "\n".join([
            f"acai-sandbox-live\trunning\tmap[acai.owner:{me} io.buildah.version:1.33.7]",
            "acai-sandbox-dead\trunning\tmap[acai.owner:999999:12]",
            "acai-sandbox-legacy\trunning\tmap[io.buildah.version:1.33.7]",
            f"acai-sandbox-exited\texited\tmap[acai.owner:{me}]",
            "other-container\trunning\tmap[]",
        ])
        calls = self._ps(monkeypatch, listing)
        removed = container.reap_orphans("podman")
        assert removed == ["acai-sandbox-dead", "acai-sandbox-legacy", "acai-sandbox-exited"]
        assert all(c[:3] == ["podman", "rm", "-f"] for c in calls[1:])

    def test_docker_labels(self, monkeypatch):
        me = container.owner_tag()
        self._ps(monkeypatch, f"acai-sandbox-live\trunning\tacai.owner={me},x=y")
        assert container.reap_orphans("docker") == []

    def test_run_cmd_has_owner_label(self):
        sb = container.ContainerSandbox.__new__(container.ContainerSandbox)
        sb.runtime, sb.container_port, sb.rootless, sb.image = "podman", 9200, False, "img"
        cmd = sb._build_run_cmd("acai-sandbox-x", "/tmp", None)
        assert f"{container.OWNER_LABEL}={container.owner_tag()}" in cmd


class TestAgentLimit:
    def test_caps(self, monkeypatch):
        from acai.orchestrator import config

        monkeypatch.setenv("ACAI_LIMITS_AGENTS", "2")
        assert config.capped_by_agent_limit(4) == 2
        assert config.capped_by_agent_limit(1) == 1
        monkeypatch.setenv("ACAI_LIMITS_AGENTS", "0")
        assert config.capped_by_agent_limit(4) == 4
