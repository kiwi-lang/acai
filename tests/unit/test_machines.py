"""Machine profiles (acai/machines/*.yaml)."""

import pytest

from acai import machines
from acai.orchestrator import config as cfg

GB10 = {"gpus": ["NVIDIA GB10"], "arch": "aarch64", "mem_gib": 119.6, "cpus": 20, "product": "Dell Pro Max with GB10"}
OTHER = {"gpus": ["NVIDIA RTX 4090"], "arch": "x86_64", "mem_gib": 62.0, "cpus": 16, "product": "x"}


def test_gb10_profile_ships_and_matches():
    prof = machines.select("auto", GB10)
    assert prof and prof["name"] == "gb10"
    c = prof["config"]
    assert c["limits"]["agents"] == 4 and c["sandbox"]["memory_limit"] == "8G"
    assert "--kv-cache-memory-bytes 17179869184" in c["serve"]["homelab-vllm-qwen4-35b-a3b-nvfp4-mtp"]["server_args"]
    assert machines.select("auto", OTHER) is None


def test_match_keys():
    assert machines.matches({"gpu": "gb10", "arch": "aarch64", "mem_gib_min": 100}, GB10)
    assert not machines.matches({"gpu": "GB10", "mem_gib_max": 64}, GB10)
    assert not machines.matches({"arch": "x86_64"}, GB10)
    assert not machines.matches({}, GB10)             # a profile without match is never auto-selected


def test_select_by_name_and_none():
    assert machines.select("gb10", OTHER)["name"] == "gb10"
    assert machines.select("none", GB10) is None
    with pytest.raises(ValueError):
        machines.select("no-such-machine", GB10)


def test_merge_under_keeps_user_values():
    out = machines.merge_under({"a": {"x": 1, "y": 2}, "b": 3}, {"a": {"y": 9}, "c": 4})
    assert out == {"a": {"x": 1, "y": 9}, "b": 3, "c": 4}


def test_load_config_puts_the_profile_under_the_file(tmp_path, monkeypatch):
    monkeypatch.setattr(machines, "facts", lambda: GB10)
    path = tmp_path / "acai.yaml"
    path.write_text("machine: auto\nsandbox:\n  memory_limit: 6G\n")
    loaded = cfg.load_config(str(path))
    assert loaded["_machine"] == "gb10"
    assert loaded["sandbox"]["memory_limit"] == "6G"          # the file wins
    assert loaded["limits"]["agents"] == 4                    # the profile fills in
    assert cfg.capped_by_agent_limit(8) == 4
    path.write_text("machine: none\n")
    assert "_machine" not in cfg.load_config(str(path))
    cfg.config_global.set(None)


def test_serve_takes_the_profiles_server_args(monkeypatch):
    from acai.cli.serve import profile_server_args

    cfg.config_global.set({"serve": {"e1": {"server_args": "--max-num-seqs 8"}}})
    try:
        assert profile_server_args("e1") == "--max-num-seqs 8"
        assert profile_server_args("other") == ""
    finally:
        cfg.config_global.set(None)
