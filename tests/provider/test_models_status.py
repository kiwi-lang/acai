"""GET /models/status: one probe per endpoint, states, vLLM load."""

import requests

from acai.provider import status as st
from acai.provider.config import ModelConfig, ProviderConfig

METRICS = """vllm:num_requests_running{model_name="qwen"} 2
vllm:num_requests_waiting{model_name="qwen"} 1
vllm:kv_cache_usage_perc{model_name="qwen"} 0.25
"""


class _Resp:
    def __init__(self, status=200, json=None, text=""):
        self.status_code, self._json, self.text = status, json, text

    def json(self):
        return self._json

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(response=self)


def _fake(calls):
    def get(url, headers=None, timeout=None):
        calls.append(url)
        if url.startswith("http://h:1/v1/models"):
            return _Resp(json={"data": [{"id": "qwen", "max_model_len": 262144}]})
        if url == "http://h:1/metrics":
            return _Resp(text=METRICS)
        if url.startswith("http://api/v1/models"):
            return _Resp(status=401)
        raise requests.ConnectionError("refused")
    return get


def _prov(name, endpoint, model, backend="vllm", **kw):
    return ProviderConfig(name=name, backend=backend, endpoint=endpoint,
                          models=[ModelConfig(name=model, slug=model)], **kw)


def test_states_and_shared_endpoint(monkeypatch):
    calls = []
    monkeypatch.setattr(st.requests, "get", _fake(calls))
    provs = [
        _prov("qwen", "http://h:1", "qwen"),
        _prov("coder", "http://h:1", "coder"),
        _prov("embed", "http://h:2", "bge", launch_template="vllm serve {model}"),
        _prov("ext", "http://h:3", "x"),
        _prov("cloud", "http://api", "gpt", backend="openai", api_key="k"),
    ]
    rows = {r["name"]: r for r in st.models_status(provs, active="qwen")["providers"]}
    assert rows["qwen"]["state"] == "up" and rows["qwen"]["active"]
    assert rows["qwen"]["served"][0]["max_model_len"] == 262144
    assert rows["qwen"]["load"] == {"running": 2.0, "waiting": 1.0, "kv_usage": 0.25}
    assert rows["coder"]["state"] == "other_model"
    assert rows["coder"]["shared_with"] == ["qwen"]
    assert rows["embed"]["state"] == "stopped"
    assert rows["ext"]["state"] == "down"
    assert rows["cloud"]["state"] == "error" and rows["cloud"]["error"] == "HTTP 401"
    # the shared endpoint was probed once
    assert calls.count("http://h:1/v1/models") == 1
