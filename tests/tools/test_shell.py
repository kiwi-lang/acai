"""Tests for acai.tools.shell — command execution tool."""

from __future__ import annotations

import json
from unittest.mock import patch, MagicMock

import pytest

from acai.tools.shell import run


class TestShellRun:

    def test_simple_command(self, tmp_path):
        result = json.loads(run("echo hello", cwd=str(tmp_path)))
        assert result["returncode"] == 0
        assert "hello" in result["stdout"]

    def test_captures_stderr(self, tmp_path):
        result = json.loads(run("echo err >&2", cwd=str(tmp_path)))
        assert result["returncode"] == 0
        assert "err" in result["stderr"]

    def test_nonzero_exit_code(self, tmp_path):
        result = json.loads(run("exit 42", cwd=str(tmp_path)))
        assert result["returncode"] == 42

    def test_timeout_returns_error(self):
        result = json.loads(run("sleep 10", timeout=1))
        assert result["error"] == "timeout"
        assert result["timeout"] == 1

    def test_cwd_is_respected(self, tmp_path):
        result = json.loads(run("pwd", cwd=str(tmp_path)))
        assert result["returncode"] == 0
        assert str(tmp_path) in result["stdout"]

    def test_multiline_output(self, tmp_path):
        result = json.loads(run("printf 'a\\nb\\nc'", cwd=str(tmp_path)))
        assert result["stdout"] == "a\nb\nc"

    def test_empty_command(self, tmp_path):
        result = json.loads(run("true", cwd=str(tmp_path)))
        assert result["returncode"] == 0
        assert result["stdout"] == ""


class TestRunScript:
    def test_bash_and_python(self, tmp_path):
        from acai.tools.shell import run_script

        r = json.loads(run_script("echo one\necho two >&2\nexit 3", cwd=str(tmp_path)))
        assert r["stdout"] == "one\n" and "two" in r["stderr"] and r["returncode"] == 3
        r = json.loads(run_script("print(6 * 7)", interpreter="python3"))
        assert r["stdout"].strip() == "42"

    def test_unknown_interpreter(self):
        from acai.tools.shell import run_script

        r = json.loads(run_script("x", interpreter="ruby"))
        assert "unknown interpreter" in r["error"] and "bash" in r["allowed"]

    def test_timeout_and_cleanup(self, tmp_path, monkeypatch):
        import tempfile

        from acai.tools.shell import run_script

        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
        r = json.loads(run_script("sleep 5", timeout=1))
        assert r == {"error": "timeout", "timeout": 1}
        assert list(tmp_path.iterdir()) == []  # temp script removed


class TestBash:
    def test_output_and_exit_code(self, tmp_path):
        from acai.tools.shell import bash

        out = bash(f"cd {tmp_path} && echo out && echo err >&2 && false")
        assert out.startswith("out\nerr\n") and out.endswith("[exit code: 1]")
        assert bash("true") == "[exit code: 0]"

    def test_timeout_keeps_partial_output(self):
        from acai.tools.shell import bash

        out = bash("echo started; sleep 5", timeout_s=1)
        assert out.endswith("[exit: timeout after 1s]")

    def test_timeout_clamped(self):
        import subprocess

        from acai.tools.shell import BASH_TIMEOUT_MAX, bash

        seen = []
        real = subprocess.run

        def spy(cmd, **kw):
            seen.append(kw["timeout"])
            return real(["true"], **{k: v for k, v in kw.items() if k != "timeout"})

        with patch("acai.tools.shell.subprocess.run", spy):
            bash("x", timeout_s=0)
            bash("x", timeout_s=10**9)
            bash("x", timeout_s="soon")
        assert seen == [1, BASH_TIMEOUT_MAX, 120]

    def test_timeout_bytes_output(self):
        import subprocess

        from acai.tools.shell import bash

        def raise_timeout(cmd, **kw):
            raise subprocess.TimeoutExpired(cmd, 1, output=b"partial")

        with patch("acai.tools.shell.subprocess.run", raise_timeout):
            assert bash("x", timeout_s=1) == "partial\n[exit: timeout after 1s]"
