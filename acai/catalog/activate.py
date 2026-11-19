"""Catalog entry → ACAI provider (dry run: build, show, optionally save).

Only vLLM serving entries (``group: serving``, backend ``vllm``) can be
turned into a provider for now.  The launch command is the benchmark's own
``vllm serve`` argv with what was only there for measuring removed
(``--no-enable-prefix-caching``, ``--max-logprobs``, the fixed served
name), the memory fraction capped for the machine (``hub.gpu_memory_max``,
0.65 on the Spark: 0.75 hung the GB10), and ACAI's host/port/name plus
tool-call and reasoning parsers added when the entry has none.

Nothing here starts a process: :class:`acai.provider.server.LLMServer`
does, behind :func:`acai.catalog.guard.gpu_busy`.
"""

from __future__ import annotations

import os
import shlex

from acai.catalog.milabench import flag, provider_name
from acai.provider.config import ModelConfig, ProviderConfig, _guess_reasoning_parser, _guess_tool_parser

# flags (with their value, or alone) that only make sense for the benchmark
DROP_WITH_VALUE = ("--served-model-name", "--max-logprobs", "--host", "--port")
DROP_ALONE = ("--no-enable-prefix-caching",)
MEMORY_FLAGS = ("--gpu-memory-utilization",)
DEFAULT_VLLM_BIN = "/opt/milabench/venv/homelab-serving/bin/vllm"


class ActivationError(ValueError):
    pass


def _vllm_bin() -> str:
    from acai.orchestrator.config import option

    exe = option("hub.vllm_bin", str, "") or ""
    if exe:
        return exe
    return DEFAULT_VLLM_BIN if os.path.isfile(DEFAULT_VLLM_BIN) else "vllm"


def _memory_cap() -> float:
    from acai.orchestrator.config import option

    return float(option("hub.gpu_memory_max", float, 0.65) or 0.65)


def launch_argv(server_argv: list[str], *, cap: float) -> list[str]:
    """The benchmark's server argv, cleaned for serving ACAI."""
    out: list[str] = []
    i = 0
    while i < len(server_argv):
        a = server_argv[i]
        name = a.split("=", 1)[0]
        if name in DROP_ALONE:
            i += 1
            continue
        if name in DROP_WITH_VALUE:
            i += 1 if "=" in a else 2
            continue
        if name in MEMORY_FLAGS:
            value = a.split("=", 1)[1] if "=" in a else (server_argv[i + 1] if i + 1 < len(server_argv) else "")
            try:
                value = str(min(float(value), cap))
            except ValueError:
                pass
            out += [name, value]
            i += 1 if "=" in a else 2
            continue
        out.append(a)
        i += 1
    if flag(out, "--gpu-memory-utilization") is None:
        out += ["--gpu-memory-utilization", str(cap)]
    return out


def _template_quote(arg: str) -> str:
    # launch_template is a str.format template and is shlex.split at launch
    return shlex.quote(arg).replace("{", "{{").replace("}", "}}")


def to_provider(entry: dict, *, port: int = 9123, name: str = "") -> ProviderConfig:
    if entry.get("group") != "serving" or entry.get("backend") != "vllm":
        raise ActivationError(
            f"{entry.get('name')}: only vLLM serving entries can be activated "
            f"(this one is {entry.get('group') or '?'}/{entry.get('backend') or '?'})")
    model = entry.get("model") or ""
    if not model:
        raise ActivationError(f"{entry.get('name')}: no model in the server argv")
    argv = launch_argv(entry.get("server_argv") or [], cap=_memory_cap())
    if model in argv:
        argv.remove(model)

    extra: list[str] = []
    if "--enable-auto-tool-choice" not in argv and flag(argv, "--runner") != "pooling":
        extra += ["--enable-auto-tool-choice"]
        if flag(argv, "--tool-call-parser") is None:
            extra += ["--tool-call-parser", _guess_tool_parser(model)]
    if flag(argv, "--reasoning-parser") is None and flag(argv, "--runner") != "pooling":
        rp = _guess_reasoning_parser(model)
        if rp:
            extra += ["--reasoning-parser", rp]

    pname = name or provider_name(entry["name"])
    template = " ".join(
        [_template_quote(_vllm_bin()), "serve", _template_quote(model),
         "--host {server_host}", "--port {server_port}", "--served-model-name {slug}"]
        + [_template_quote(a) for a in argv + extra])
    ctx = int(float(flag(argv, "--max-model-len", 0) or 0)) or 32768
    return ProviderConfig(
        name=pname, backend="vllm", server_port=port, launch_template=template,
        context_window=ctx, max_tokens=min(8192, ctx // 2),
        models=[ModelConfig(name=model, slug=pname, context_window=ctx)],
    )


def activation_plan(entry: dict, *, port: int = 9123, name: str = "") -> dict:
    """``{"provider": {...}, "command": str}`` for the UI / REST (no side effect)."""
    from acai.provider.config import _provider_to_dict

    prov = to_provider(entry, port=port, name=name)
    kind = "embedding" if flag(entry.get("server_argv") or [], "--runner") == "pooling" else "chat"
    return {"provider": _provider_to_dict(prov), "command": prov.build_command(), "kind": kind}
