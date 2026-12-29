"""Unit tests for acai.orchestrator.updater: PyPI check, install method, drained restart."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from acai.orchestrator import updater
from acai.orchestrator.updater import (
    _latest_cache,
    _sse,
    _stream_subprocess,
    check_and_update,
    get_latest_version,
    is_newer,
    stream_upgrade,
)

PIP = {"kind": "uv-tool", "command": ["uv", "tool", "upgrade", "acai-swarm"], "hint": None}
EDITABLE = {"kind": "editable", "command": None, "hint": "a source checkout"}


@pytest.fixture(autouse=True)
def reset_cache():
    original = _latest_cache.copy()
    _latest_cache.update(version=None, ts=0.0)
    updater.set_restart_hook(None)
    yield
    _latest_cache.update(original)
    updater.set_restart_hook(None)


def _resp(payload: bytes):
    resp = MagicMock()
    resp.read.return_value = payload
    resp.__enter__ = lambda s: s
    resp.__exit__ = MagicMock(return_value=False)
    return resp


class TestLatestVersion:
    def test_reads_pypi_and_caches(self):
        with patch("acai.orchestrator.updater.urlopen",
                   return_value=_resp(json.dumps({"info": {"version": "2.0.0"}}).encode())) as op:
            assert get_latest_version() == "2.0.0"
            assert get_latest_version() == "2.0.0"
        assert op.call_count == 1

    def test_none_on_error(self):
        with patch("acai.orchestrator.updater.urlopen", side_effect=OSError("down")):
            assert get_latest_version() is None


class TestIsNewer:
    @pytest.mark.parametrize("latest,current,expected", [
        ("0.2.0", "0.1.0", True),
        ("0.1.10", "0.1.9", True),
        ("0.1.0", "0.1.0", False),
        ("0.1.0", "0.2.0", False),
        ("0.2.0", "0.2.0rc1", True),   # int tuples used to crash on pre-releases
        (None, "0.1.0", False),
    ])
    def test_compare(self, latest, current, expected):
        assert is_newer(latest, current) is expected


class TestInstallMethod:
    def test_editable_detected(self):
        with patch("acai.orchestrator.updater._direct_url",
                   return_value={"dir_info": {"editable": True}, "url": "file:///src"}):
            assert updater.install_method()["kind"] == "editable"
            assert updater.install_method()["command"] is None

    def test_uv_tool(self, tmp_path):
        (tmp_path / "uv-receipt.toml").write_text("")
        with patch("acai.orchestrator.updater._direct_url", return_value={}), \
             patch("acai.orchestrator.updater.os.path.abspath",
                   return_value="/x/lib/python3.12/site-packages/acai/orchestrator/updater.py"), \
             patch("acai.orchestrator.updater.sys.prefix", str(tmp_path)), \
             patch("acai.orchestrator.updater.shutil.which", return_value="/usr/bin/uv"):
            method = updater.install_method()
        assert method == {"kind": "uv-tool", "command": ["/usr/bin/uv", "tool", "upgrade", "acai-swarm"],
                          "hint": None}


class TestRestart:
    def test_request_restart_uses_hook(self):
        hook = MagicMock()
        updater.set_restart_hook(hook)
        with patch("acai.orchestrator.updater.os._exit") as ex:
            updater.request_restart()
        hook.assert_called_once()
        ex.assert_not_called()

    def test_request_restart_without_hook_exits_42(self):
        with patch("acai.orchestrator.updater.os._exit") as ex:
            updater.request_restart()
        ex.assert_called_once_with(updater.RESTART_EXIT_CODE)


def test_sse_format():
    assert _sse("log", "hi") == "event: log\ndata: hi\n\n"


class TestStreamSubprocess:
    @pytest.mark.asyncio
    async def test_lines_then_status(self):
        events = [e async for e in _stream_subprocess(["sh", "-c", "echo a; echo b"])]
        assert events == ["a", "b", True]

    @pytest.mark.asyncio
    async def test_missing_command(self):
        events = [e async for e in _stream_subprocess(["/nonexistent-acai-cmd"])]
        assert events[-1] is False


async def _fake_stream(ok: bool):
    async def gen(cmd, timeout=0):
        yield "output"
        yield ok
    return gen


class TestStreamUpgrade:
    @pytest.mark.asyncio
    async def test_editable_refused(self):
        with patch("acai.orchestrator.updater.install_method", return_value=EDITABLE), \
             patch("acai.orchestrator.updater.request_restart") as rr:
            events = [e async for e in stream_upgrade()]
        assert '"status": "error"' in events[-1]
        rr.assert_not_called()

    @pytest.mark.asyncio
    async def test_upgrade_restarts_when_version_changed(self):
        with patch("acai.orchestrator.updater.install_method", return_value=PIP), \
             patch("acai.orchestrator.updater._stream_subprocess", side_effect=await _fake_stream(True)), \
             patch("acai.orchestrator.updater.installed_version", return_value="99.0.0"), \
             patch("acai.orchestrator.updater.asyncio.sleep"), \
             patch("acai.orchestrator.updater.request_restart") as rr:
            events = [e async for e in stream_upgrade()]
        assert '"status": "updated"' in events[-1]
        rr.assert_called_once()

    @pytest.mark.asyncio
    async def test_same_version_no_restart(self):
        with patch("acai.orchestrator.updater.install_method", return_value=PIP), \
             patch("acai.orchestrator.updater._stream_subprocess", side_effect=await _fake_stream(True)), \
             patch("acai.orchestrator.updater.installed_version", return_value=updater.RUNNING_VERSION), \
             patch("acai.orchestrator.updater.request_restart") as rr:
            events = [e async for e in stream_upgrade()]
        assert '"status": "up-to-date"' in events[-1]
        rr.assert_not_called()

    @pytest.mark.asyncio
    async def test_failure(self):
        with patch("acai.orchestrator.updater.install_method", return_value=PIP), \
             patch("acai.orchestrator.updater._stream_subprocess", side_effect=await _fake_stream(False)), \
             patch("acai.orchestrator.updater.request_restart") as rr:
            events = [e async for e in stream_upgrade()]
        assert '"status": "error"' in events[-1]
        rr.assert_not_called()


class TestCheckAndUpdate:
    @pytest.mark.asyncio
    async def test_editable_never_upgrades(self):
        with patch("acai.orchestrator.updater.install_method", return_value=EDITABLE), \
             patch("acai.orchestrator.updater._run") as run:
            assert (await check_and_update())["status"] == "error"
        run.assert_not_called()

    @pytest.mark.asyncio
    async def test_up_to_date(self):
        with patch("acai.orchestrator.updater.install_method", return_value=PIP), \
             patch("acai.orchestrator.updater.get_latest_version", return_value=updater.RUNNING_VERSION), \
             patch("acai.orchestrator.updater._run") as run:
            assert (await check_and_update())["status"] == "up-to-date"
        run.assert_not_called()

    @pytest.mark.asyncio
    async def test_upgrade_then_drained_restart(self):
        hook = MagicMock()
        updater.set_restart_hook(hook)
        with patch("acai.orchestrator.updater.install_method", return_value=PIP), \
             patch("acai.orchestrator.updater.get_latest_version", return_value="99.0.0"), \
             patch("acai.orchestrator.updater._run", return_value=(True, "ok")), \
             patch("acai.orchestrator.updater.installed_version", return_value="99.0.0"):
            result = await check_and_update()
        assert result["status"] == "updated" and result["to"] == "99.0.0"
        hook.assert_called_once()
