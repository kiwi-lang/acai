"""Live status of the configured model providers (``GET /models/status``).

For each provider: is its endpoint answering, how fast, which models it serves
right now and, for vLLM, how loaded it is (running / waiting requests, KV cache
use read from ``/metrics``).  Providers that share an endpoint (several local
models on port 9123, only one loaded at a time) are probed once; a provider
whose configured model is not among the served ones is reported as
``other_model``: the port answers, but for another provider.

States: ``up`` (serving its model), ``other_model``, ``stopped`` (a server acai
launches itself, not running), ``down`` (an external endpoint not answering),
``error`` (answered with an error, e.g. a bad key), ``unknown`` (backend with
no model listing).
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import requests

from acai.provider.registry import _FETCH_MAP

if TYPE_CHECKING:
    from acai.provider.config import ProviderConfig

OPENAI_LIKE = ("vllm", "llamacpp", "openai")


def _served_openai(prov: ProviderConfig, timeout: float) -> list[dict[str, Any]]:
    headers = {"Authorization": f"Bearer {prov.api_key}"} if prov.api_key else {}
    r = requests.get(f"{prov.endpoint.rstrip('/')}/v1/models", headers=headers, timeout=timeout)
    r.raise_for_status()
    return [{"id": m.get("id", ""), "max_model_len": m.get("max_model_len") or 0,
             "root": m.get("root") or ""}
            for m in r.json().get("data", [])]


def _served_other(prov: ProviderConfig) -> list[dict[str, Any]]:
    fetch = _FETCH_MAP.get(prov.backend)
    if fetch is None:
        raise LookupError(f"no model listing for backend {prov.backend!r}")
    return [{"id": m.get("slug") or m.get("name", ""), "max_model_len": m.get("context_window") or 0,
             "root": ""} for m in fetch(prov)]


def _load(endpoint: str, timeout: float) -> dict[str, Any]:
    """vLLM's running / waiting requests and KV cache use, or {} when the
    server has no Prometheus page."""
    from acai.utils.run_health import parse_vllm_metrics

    try:
        r = requests.get(f"{endpoint.rstrip('/')}/metrics", timeout=timeout)
        if r.status_code != 200:
            return {}
        m = parse_vllm_metrics(r.text)
    except requests.RequestException:
        return {}
    return {k: m[k] for k in ("running", "waiting", "kv_usage", "kv_tokens", "requests") if k in m}


def probe_endpoint(prov: ProviderConfig, timeout: float = 3.0) -> dict[str, Any]:
    """Answer of *prov*'s endpoint: reachable, latency, served models, load."""
    out: dict[str, Any] = {"reachable": False, "latency_ms": None, "served": [], "load": {}, "error": ""}
    if not prov.endpoint:
        out["error"] = "no endpoint"
        return out
    t0 = time.perf_counter()
    try:
        if prov.backend in OPENAI_LIKE:
            out["served"] = _served_openai(prov, timeout)
        else:
            out["served"] = _served_other(prov)
        out["reachable"] = True
    except LookupError as exc:
        out["error"] = str(exc)
        out["unknown"] = True
    except requests.HTTPError as exc:
        out["reachable"] = True
        out["error"] = f"HTTP {exc.response.status_code}" if exc.response is not None else str(exc)
    except (requests.RequestException, ValueError) as exc:
        out["error"] = type(exc).__name__ if isinstance(exc, requests.ConnectionError) else str(exc)[:200]
    out["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1) if out["reachable"] else None
    if out["reachable"] and prov.backend in ("vllm", "llamacpp"):
        out["load"] = _load(prov.endpoint, timeout)
    return out


def _state(prov: ProviderConfig, probe: dict[str, Any]) -> str:
    if probe.get("unknown"):
        return "unknown"
    if not probe["reachable"]:
        # a server acai starts itself (on first use or on activation) is just stopped
        return "stopped" if prov.launch_template else "down"
    if probe["error"]:
        return "error"
    if prov.backend not in ("vllm", "llamacpp"):
        return "up"
    wanted = {m.slug or m.name for m in prov.models} | {m.name for m in prov.models}
    served = {s["id"] for s in probe["served"]} | {s["root"] for s in probe["served"] if s["root"]}
    return "up" if not wanted or wanted & served else "other_model"


def _hub_services(workspace: str) -> dict[str, dict[str, Any]]:
    try:
        from acai.hub.manager import Hub

        return {s.get("provider", ""): s for s in Hub.for_workspace(workspace).status().get("services", [])}
    except Exception:
        return {}


def models_status(providers: list[ProviderConfig], active: str = "", workspace: str = "",
                  timeout: float = 3.0) -> dict[str, Any]:
    """One row per provider, plus when it was taken."""
    # one probe per (endpoint, backend, key): local providers share a port
    keys = {p.name: (p.endpoint.rstrip("/"), p.backend, p.api_key) for p in providers}
    unique = {}
    for p in providers:
        unique.setdefault(keys[p.name], p)
    with ThreadPoolExecutor(max_workers=max(1, min(8, len(unique)))) as pool:
        futures = {k: pool.submit(probe_endpoint, p, timeout) for k, p in unique.items()}
        probes = {k: f.result() for k, f in futures.items()}
    services = _hub_services(workspace) if workspace else {}

    rows = []
    for p in providers:
        probe = probes[keys[p.name]]
        svc = services.get(p.name)
        rows.append({
            "name": p.name,
            "kind": p.kind,
            "backend": p.backend,
            "endpoint": p.endpoint,
            "active": p.name == active,
            "configured": [m.slug or m.name for m in p.models],
            "context_window": p.context_window,
            "state": _state(p, probe),
            "latency_ms": probe["latency_ms"],
            "served": probe["served"],
            "load": probe["load"],
            "error": probe["error"],
            "service": {k: svc.get(k) for k in ("pid", "started", "last_used", "pinned", "fraction")}
            if svc else None,
            "shared_with": [q.name for q in providers if q.name != p.name and keys[q.name] == keys[p.name]],
        })
    return {"taken": time.time(), "providers": rows}
