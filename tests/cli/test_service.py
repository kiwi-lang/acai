"""`acai service`: the units it writes and the decisions of `acai service update`."""

from __future__ import annotations

import subprocess
from unittest.mock import patch

import pytest

from acai.cli.service import autoupdate, common, serve, update

PIP = {"kind": "uv-tool", "command": ["uv", "tool", "upgrade", "acai-swarm"], "hint": None}


class TestUnits:
    def test_serve_unit_restarts_on_exit_42(self):
        text = serve.render_unit(["/bin/acai", "uber"], {"ACAI_PORT": "5050", "PATH": "/a b"}, "/w", "http://x")
        assert "RestartForceExitStatus=42" in text
        assert "Restart=on-failure" in text
        assert 'Environment="PATH=/a b"' in text
        assert "ExecStart=/bin/acai uber" in text

    def test_timer(self):
        text = autoupdate.render_timer("weekly", "30m")
        assert "OnCalendar=weekly" in text and "Persistent=true" in text
        assert f"Unit={common.UPDATE_UNIT}.service" in text

    def test_quote_percent(self):
        assert common.quote("50%") == "50%%"

    def test_captured_env_drops_secrets(self, monkeypatch):
        monkeypatch.setenv("ACAI_API_KEY", "s3cret")
        monkeypatch.setenv("ACAI_WORKSPACE", "/w")
        env = common.captured_env(["X=1"], ACAI_PORT="1")
        assert "ACAI_API_KEY" not in env
        assert env["ACAI_WORKSPACE"] == "/w" and env["ACAI_PORT"] == "1" and env["X"] == "1"

    def test_service_path_drops_session_folders(self, monkeypatch, tmp_path):
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("PATH", f"{tmp_path}/.vscode-server/bin:/usr/bin:/usr/bin")
        path = common.service_path().split(":")
        assert "/usr/bin" in path and path.count("/usr/bin") == 1
        assert not any(".vscode-server" in p for p in path)


class TestPypiUpdate:
    def run(self, **kw):
        return update.run_update(url="http://127.0.0.1:1/agent", **kw)

    def test_up_to_date_server_current_no_restart(self):
        with patch.object(update.updater, "install_method", return_value=PIP), \
             patch.object(update.updater, "installed_version", return_value="0.1.0"), \
             patch.object(update.updater, "fetch_latest", return_value="0.1.0"), \
             patch.object(update, "running_version", return_value="0.1.0"), \
             patch.object(update, "restart_server") as rs, \
             patch("subprocess.run") as run:
            assert self.run() == 0
        run.assert_not_called()
        rs.assert_not_called()

    def test_newer_upgrades_and_restarts(self, tmp_path, monkeypatch):
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
        versions = iter(["0.1.0", "0.2.0"])
        with patch.object(update.updater, "install_method", return_value=PIP), \
             patch.object(update.updater, "installed_version", side_effect=lambda: next(versions)), \
             patch.object(update.updater, "fetch_latest", return_value="0.2.0"), \
             patch.object(update, "running_version", return_value="0.1.0"), \
             patch.object(update, "restart_server", return_value=0) as rs, \
             patch.object(update.subprocess, "run",
                          return_value=subprocess.CompletedProcess([], 0)) as run:
            assert self.run() == 0
        assert run.call_args[0][0] == PIP["command"]
        rs.assert_called_once()

    def test_check_changes_nothing(self):
        with patch.object(update.updater, "install_method", return_value=PIP), \
             patch.object(update.updater, "installed_version", return_value="0.1.0"), \
             patch.object(update.updater, "fetch_latest", return_value="0.2.0"), \
             patch.object(update, "restart_server") as rs, \
             patch.object(update.subprocess, "run") as run:
            assert self.run(check=True) == 0
        run.assert_not_called()
        rs.assert_not_called()

    def test_missed_restart_is_caught_up(self):
        """Installed is current but the server still runs the old version."""
        with patch.object(update.updater, "install_method", return_value=PIP), \
             patch.object(update.updater, "installed_version", return_value="0.2.0"), \
             patch.object(update.updater, "fetch_latest", return_value="0.2.0"), \
             patch.object(update, "running_version", return_value="0.1.0"), \
             patch.object(update, "restart_server", return_value=0) as rs:
            assert self.run() == 0
        rs.assert_called_once()


def git(cwd, *args):
    subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True)


@pytest.fixture
def checkout(tmp_path):
    """A clone of a bare origin with one commit, plus a new commit pushed to origin"""
    origin, work, other = tmp_path / "origin.git", tmp_path / "work", tmp_path / "other"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(origin)], check=True)
    subprocess.run(["git", "clone", "-q", str(origin), str(other)], check=True)
    for repo in (other,):
        git(repo, "config", "user.email", "t@t")
        git(repo, "config", "user.name", "t")
    (other / "pyproject.toml").write_text("[project]\nname='x'\n")
    git(other, "add", ".")
    git(other, "commit", "-qm", "one")
    git(other, "push", "-q", "origin", "main")
    subprocess.run(["git", "clone", "-q", str(origin), str(work)], check=True)
    (other / "README").write_text("two")
    git(other, "add", ".")
    git(other, "commit", "-qm", "two")
    git(other, "push", "-q", "origin", "main")
    return work


class TestSourceUpdate:
    def run(self, root, monkeypatch, tmp_path, **kw):
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
        with patch.object(update.updater, "source_root", return_value=str(root)), \
             patch.object(update, "restart_server", return_value=0) as rs:
            rc = update.run_source_update(url="http://127.0.0.1:1/agent", **kw)
        return rc, rs

    def test_clean_checkout_is_pulled_and_restarted(self, checkout, monkeypatch, tmp_path):
        rc, rs = self.run(checkout, monkeypatch, tmp_path)
        assert rc == 0
        assert (checkout / "README").exists()
        rs.assert_called_once()

    def test_local_changes_are_left_alone(self, checkout, monkeypatch, tmp_path):
        (checkout / "pyproject.toml").write_text("changed")
        rc, rs = self.run(checkout, monkeypatch, tmp_path)
        assert rc == 2
        assert not (checkout / "README").exists()
        rs.assert_not_called()

    def test_no_upstream_is_left_alone(self, checkout, monkeypatch, tmp_path):
        git(checkout, "checkout", "-qb", "feature")
        rc, rs = self.run(checkout, monkeypatch, tmp_path)
        assert rc == 2
        rs.assert_not_called()

    def test_check_does_not_pull(self, checkout, monkeypatch, tmp_path):
        rc, rs = self.run(checkout, monkeypatch, tmp_path, check=True)
        assert rc == 0
        assert not (checkout / "README").exists()
        rs.assert_not_called()


class TestRestart:
    """`acai service restart`: asks the server, then waits for a new process."""

    def opts(self, **kw):
        from acai.cli.service.restart import RestartArguments
        o = RestartArguments(url="http://s/agent")
        for k, v in kw.items():
            setattr(o, k, v)
        return o

    def test_round_restart_follows_to_the_new_pid(self):
        from acai.cli.service import restart
        pids = iter([10, 10, None, 11])
        calls = []

        def http(method, url, timeout=20.0):
            calls.append((method, url))
            if url.endswith("/version"):
                return {"pid": next(pids)}
            if url.endswith("/tracker/dispatch"):
                return {"runs": [{"task_id": "t1"}]}
            return {"restarting": True, "waiting_for": [{"task_id": "t1"}]}

        with patch.object(common, "http_json", side_effect=http), \
             patch.object(restart.time, "sleep"):
            assert restart.Restart.execute(self.opts()) == 0
        posted = [u for m, u in calls if m == "POST"]
        assert posted == ["http://s/agent/tracker/restart?wait=round&timeout=0"]

    def test_no_answer_falls_back_to_systemctl(self):
        from acai.cli.service import restart
        with patch.object(common, "http_json", side_effect=OSError("refused")), \
             patch.object(common, "is_active", return_value=True), \
             patch.object(common, "systemctl", return_value=0) as sc:
            assert restart.Restart.execute(self.opts(no_follow=True)) == 0
        sc.assert_called_once_with("restart", "acai.service", check=False)

    def test_cancel(self):
        from acai.cli.service import restart
        with patch.object(common, "http_json", return_value={"cancelled": True}) as h:
            assert restart.Restart.execute(self.opts(cancel=True)) == 0
        h.assert_called_once_with("DELETE", "http://s/agent/tracker/restart")

    def test_unit_lets_runs_stop_at_a_round(self):
        text = serve.render_unit(["acai", "uber"], {}, "/w", "http://x")
        assert "KillMode=mixed" in text and "TimeoutStopSec=720" in text


def test_captured_env_takes_argklass_append_lists(monkeypatch):
    monkeypatch.setenv("PATH", "/usr/bin")
    env = common.captured_env([["A=1"], ["B=x=y"]], ACAI_PORT="5050")
    assert env["A"] == "1" and env["B"] == "x=y" and env["ACAI_PORT"] == "5050"
