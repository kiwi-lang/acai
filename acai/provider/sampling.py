"""Model options (sampling, grammar, LoRA) and how each backend receives them.

An agent's ``model_overrides`` and the workflow option nodes (*Sampling*,
*Grammar*, *LoRA*) produce one ``sampling`` dict that travels with the LLM
payload (orchestrator → worker → provider adapter).  :func:`apply_sampling`
turns it into the request fields each backend understands:

==================  ===========================  ==========================  ============
key                 vLLM                         llama.cpp (llama-server)    OpenAI
==================  ===========================  ==========================  ============
temperature, top_p  same                         same                        same
max_tokens          ``max_tokens``               ``max_tokens``              ``max_completion_tokens``
seed, stop          same                         same                        same
top_k, min_p        same                         same                        dropped
repeat_penalty      ``repetition_penalty``       ``repeat_penalty``          dropped
reasoning_effort    ``reasoning_effort``         ``reasoning_effort``        same
grammar (GBNF)      ``structured_outputs``       ``grammar``                 error
lora                ``model = <adapter>``        ``lora: [{id, scale}]``     error
==================  ===========================  ==========================  ============
"""

from __future__ import annotations

import logging
import os
from typing import Any

log = logging.getLogger(__name__)

#: Keys accepted in ``sampling`` / ``model_overrides`` / option nodes.
SAMPLING_KEYS: tuple[str, ...] = (
    "temperature", "top_p", "top_k", "min_p", "max_tokens", "seed", "stop",
    "repeat_penalty", "presence_penalty", "frequency_penalty",
    "reasoning_effort", "grammar", "grammar_root", "lora",
)

_NUMERIC = {
    "temperature": float, "top_p": float, "min_p": float, "repeat_penalty": float,
    "presence_penalty": float, "frequency_penalty": float,
    "top_k": int, "max_tokens": int, "seed": int,
}

REASONING_EFFORTS = ("low", "medium", "high")


class UnsupportedOption(ValueError):
    """The selected backend cannot honour a model option (grammar, LoRA)."""


def normalize_lora(value: Any) -> list[dict]:
    """Return LoRA selections as ``[{"name": str, "scale": float}]``.

    Accepts a name, ``{"name", "scale"}``, or a list of either.
    """
    if value in (None, "", []):
        return []
    items = value if isinstance(value, list) else [value]
    out: list[dict] = []
    for item in items:
        if isinstance(item, str) and item:
            out.append({"name": item, "scale": 1.0})
        elif isinstance(item, dict) and item.get("name"):
            try:
                scale = float(item.get("scale", 1.0))
            except (TypeError, ValueError):
                scale = 1.0
            out.append({"name": str(item["name"]), "scale": scale})
    return out


def filter_sampling(options: dict | None) -> dict:
    """Keep the known keys of *options*, coerce numbers, drop empty values."""
    out: dict = {}
    for key, value in (options or {}).items():
        if key not in SAMPLING_KEYS or value is None or value == "":
            continue
        if key in _NUMERIC:
            try:
                value = _NUMERIC[key](value)
            except (TypeError, ValueError):
                log.warning("ignoring model option %s=%r (not a number)", key, value)
                continue
        elif key == "lora":
            value = normalize_lora(value)
            if not value:
                continue
        elif key == "reasoning_effort":
            value = str(value).lower()
            if value not in REASONING_EFFORTS:
                log.warning("ignoring reasoning_effort=%r (want %s)", value, REASONING_EFFORTS)
                continue
        out[key] = value
    return out


def merge_sampling(*layers: dict | None) -> dict:
    """Merge option layers; later layers win key by key."""
    out: dict = {}
    for layer in layers:
        out.update(filter_sampling(layer))
    return out


def grammar_text(grammar: str, root: str = "") -> str:
    """Return GBNF text whose start rule is ``root`` (llama.cpp always starts at ``root``)."""
    text = grammar or ""
    if root and root != "root":
        text = f"root ::= {root}\n{text}"
    return text


_LORA_IDS: dict[str, dict[str, int]] = {}


def llamacpp_lora_ids(endpoint: str, *, refresh: bool = False) -> dict[str, int]:
    """Map adapter names to llama-server ids (``GET /lora-adapters``), cached per endpoint.

    The name is the adapter file's stem (``coder.gguf`` → ``coder``); the full
    path also maps, so either can be used.
    """
    if not refresh and endpoint in _LORA_IDS:
        return _LORA_IDS[endpoint]
    import requests

    ids: dict[str, int] = {}
    try:
        resp = requests.get(f"{endpoint.rstrip('/')}/lora-adapters", timeout=10)
        resp.raise_for_status()
        for entry in resp.json() or []:
            path = str(entry.get("path", ""))
            ident = int(entry.get("id", len(ids)))
            ids[path] = ident
            stem = os.path.splitext(os.path.basename(path))[0]
            if stem:
                ids[stem] = ident
    except Exception as exc:  # noqa: BLE001 — reported as UnsupportedOption by the caller
        log.warning("could not list LoRA adapters at %s: %s", endpoint, exc)
    _LORA_IDS[endpoint] = ids
    return ids


def apply_sampling(
    payload: dict,
    sampling: dict | None,
    *,
    backend: str = "vllm",
    endpoint: str = "",
    lora_ids: dict[str, int] | None = None,
) -> dict:
    """Write *sampling* into an OpenAI-style request *payload* (in place) for *backend*.

    Raises :class:`UnsupportedOption` for grammar / LoRA on a backend that
    has no way to honour them, so the caller can report a clear error
    instead of silently ignoring the option.
    """
    opts = filter_sampling(sampling)
    if not opts:
        return payload
    openai_like = backend in ("openai",)
    llamacpp = backend in ("llamacpp", "local")

    for key in ("temperature", "top_p", "seed", "stop", "presence_penalty",
                "frequency_penalty", "reasoning_effort"):
        if key in opts:
            payload[key] = opts[key]
    if "max_tokens" in opts:
        payload["max_completion_tokens" if openai_like else "max_tokens"] = opts["max_tokens"]

    if not openai_like:
        for key in ("top_k", "min_p"):
            if key in opts:
                payload[key] = opts[key]
        if "repeat_penalty" in opts:
            payload["repeat_penalty" if llamacpp else "repetition_penalty"] = opts["repeat_penalty"]
    else:
        dropped = [k for k in ("top_k", "min_p", "repeat_penalty") if k in opts]
        if dropped:
            log.info("OpenAI API has no %s; dropped", ", ".join(dropped))

    if opts.get("grammar"):
        if payload.get("tools"):
            log.warning("a grammar constrains every reply, tool calls included: "
                        "the model may be unable to call tools")
        text = grammar_text(opts["grammar"], opts.get("grammar_root", ""))
        if llamacpp:
            payload["grammar"] = text
        elif openai_like:
            raise UnsupportedOption("the OpenAI API does not accept a GBNF grammar")
        else:
            payload["structured_outputs"] = {"grammar": text}

    loras = opts.get("lora") or []
    if loras:
        if openai_like:
            raise UnsupportedOption("the OpenAI API does not serve LoRA adapters")
        if llamacpp:
            ids = lora_ids if lora_ids is not None else llamacpp_lora_ids(endpoint)
            sel = []
            for item in loras:
                if item["name"] not in ids:
                    raise UnsupportedOption(
                        f"LoRA adapter {item['name']!r} is not loaded on the llama.cpp server "
                        f"(loaded: {', '.join(sorted(k for k in ids if '/' not in k)) or 'none'})"
                    )
                sel.append({"id": ids[item["name"]], "scale": item["scale"]})
            payload["lora"] = sel
        else:
            if len(loras) > 1:
                log.warning("vLLM serves one adapter per request; using %s", loras[0]["name"])
            if loras[0]["scale"] != 1.0:
                log.warning("vLLM has no per-request LoRA scale; %s runs at 1.0", loras[0]["name"])
            payload["model"] = loras[0]["name"]
    return payload


def lora_launch_args(backend: str, loras: list[dict] | None, *, max_rank: int = 0) -> str:
    """Server flags that load *loras* (``[{name, path}]``) at start-up."""
    entries = [lo for lo in (loras or []) if isinstance(lo, dict) and lo.get("path")]
    if not entries:
        return ""
    if backend in ("llamacpp", "local"):
        parts = [f"--lora {lo['path']}" for lo in entries]
        # the scale is chosen per request (``lora`` field)
        parts.append("--lora-init-without-apply")
        return " ".join(parts)
    if backend == "vllm":
        mods = " ".join(f"{lo.get('name') or os.path.splitext(os.path.basename(lo['path']))[0]}={lo['path']}"
                        for lo in entries)
        out = f"--enable-lora --max-loras {len(entries)} --lora-modules {mods}"
        if max_rank:
            out += f" --max-lora-rank {int(max_rank)}"
        return out
    return ""
