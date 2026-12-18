"""Catalog entry → ACAI provider (dry run: build, show, optionally save).

Kinds of entry that can become a provider:

=========================  =========  ==============================================
entry                      kind       server
=========================  =========  ==============================================
vLLM serving               chat       ``vllm serve`` (the bench argv)
vLLM ``--runner pooling``  embedding  ``vllm serve`` (``/v1/embeddings``)
vLLM-Omni t2i / i2i        image      ``vllm serve --omni`` (``/v1/images/generations``)
vLLM-Omni TTS              tts        ``vllm serve --omni`` (``/v1/audio/speech``)
llama.cpp                  chat       ``llama-server`` (GGUF from the shared HF cache)
=========================  =========  ==============================================

The launch command is the benchmark's own argv with what only served the
measurement removed (``--no-enable-prefix-caching``, ``--max-logprobs``, the
fixed served name, llama.cpp's milabench wrapper flags) and ACAI's
host/port/name added.  Memory: ``--gpu-memory-utilization`` (and every
``--stage-overrides`` stage) is capped at ``hub.gpu_memory_max`` (0.55, so an
embedding server fits next to it in the 0.65 budget of the hub); embedding
servers get ``hub.embedding_memory_max`` (0.10: 0.55 + 0.10 = the 0.65 budget) at most, sized from the
measured weights.  ``ProviderConfig.gpu_memory`` records the share for the
hub's budget (from the flag, else the measured peak).

Nothing here starts a process.
"""

from __future__ import annotations

import ast
import json
import operator
import os
import shlex

from acai.catalog.milabench import flag, provider_name
from acai.provider.config import ModelConfig, ProviderConfig, _guess_reasoning_parser, _guess_tool_parser

DROP_WITH_VALUE = ("--served-model-name", "--max-logprobs", "--host", "--port")
DROP_ALONE = ("--no-enable-prefix-caching",)
# llama.cpp: flags of milabench's wrapper (benchmarks/llamacpp/main.py), not of llama-server
LLAMACPP_WRAPPER = ("--repo", "--file", "--model", "--backend", "--mode", "--device", "--llama-root",
                    "--port", "--host", "--max-steps", "--pp", "--tg", "--repetitions", "--alias")
LLAMACPP_WRAPPER_PREFIX = ("--quality-",)
DEFAULT_VLLM_BIN = "/opt/milabench/venv/homelab-serving/bin/vllm"
DEFAULT_OMNI_BIN = "/opt/milabench/venv/homelab-omni/bin/vllm"
DEFAULT_LLAMACPP_ROOT = "/opt/milabench/extra/llamacpp/llama.cpp"
DEFAULT_HF_CACHE = "/opt/milabench/data/hub"
DEFAULT_COMFY_ROOT = "/opt/milabench/extra/comfyui/ComfyUI"
DEFAULT_COMFY_PYTHON = "/opt/milabench/venv/comfyui/bin/python"
# ComfyUI catalog category → provider kind (edit = prompt + image in)
COMFY_KINDS = {"image": "image", "image-big": "image", "image-edit": "image_edit", "upscale": "upscale",
               "3d": "3d", "audio": "audio", "video": "video"}
SERVABLE_KINDS = ("chat", "embedding", "image", "tts", "image_edit", "upscale", "3d", "audio", "video")
VIDEO_TASKS = ("t2v", "i2v", "ti2v", "v2v")


class ActivationError(ValueError):
    pass


def _opt(name: str, etype, default):
    from acai.orchestrator.config import option

    v = option(name, etype, None)
    return default if v in (None, "") else v


def _bin(option_name: str, default: str, fallback: str) -> str:
    exe = _opt(option_name, str, "")
    return exe or (default if os.path.isfile(default) else fallback)


def memory_cap() -> float:
    return float(_opt("hub.gpu_memory_max", float, 0.55))


def embedding_cap() -> float:
    return float(_opt("hub.embedding_memory_max", float, 0.10))


# ── argv helpers ─────────────────────────────────────────────────────

def _split_flags(argv: list[str]):
    """Yield ``(name, value | None, raw_items)`` per flag; positionals as (arg, None, [arg])."""
    i = 0
    while i < len(argv):
        a = argv[i]
        if a.startswith("-"):
            if "=" in a:
                name, value = a.split("=", 1)
                yield name, value, [a]
                i += 1
            elif i + 1 < len(argv) and not argv[i + 1].startswith("--"):
                yield a, argv[i + 1], [a, argv[i + 1]]
                i += 2
            else:
                yield a, None, [a]
                i += 1
        else:
            yield a, None, [a]
            i += 1


def _cap_stages(value: str, cap: float) -> tuple[str, float]:
    """``--stage-overrides`` JSON with the stages' fractions scaled to fit *cap* → (json, total)."""
    try:
        stages = json.loads(value)
    except ValueError:
        return value, 0.0
    if not isinstance(stages, dict):
        return value, 0.0
    fr = [float(s.get("gpu_memory_utilization", 0)) for s in stages.values() if isinstance(s, dict)]
    total = sum(fr)
    if total > cap > 0:
        k = cap / total
        for s in stages.values():
            if isinstance(s, dict) and "gpu_memory_utilization" in s:
                s["gpu_memory_utilization"] = round(float(s["gpu_memory_utilization"]) * k, 3)
        total = cap
    return json.dumps(stages), round(total, 3)


def launch_argv(server_argv: list[str], *, cap: float, add_fraction: bool = True) -> list[str]:
    """The benchmark's vLLM argv, cleaned for serving ACAI, memory capped."""
    out: list[str] = []
    for name, value, raw in _split_flags(server_argv):
        if name in DROP_ALONE or name in DROP_WITH_VALUE:
            continue
        if name == "--gpu-memory-utilization" and value is not None:
            try:
                value = str(min(float(value), cap))
            except ValueError:
                pass
            out += [name, value]
        elif name == "--stage-overrides" and value is not None:
            out += [name, _cap_stages(value, cap)[0]]
        else:
            out += raw
    if add_fraction and flag(out, "--gpu-memory-utilization") is None and flag(out, "--stage-overrides") is None:
        out += ["--gpu-memory-utilization", str(cap)]
    return out


def argv_fraction(argv: list[str]) -> float:
    v = flag(argv, "--gpu-memory-utilization")
    if v is not None:
        try:
            return float(v)
        except ValueError:
            return 0.0
    stages = flag(argv, "--stage-overrides")
    return _cap_stages(stages, 10.0)[1] if stages else 0.0


def _measured_fraction(entry: dict, margin: float = 1.1) -> float:
    r = entry.get("results") or {}
    peak, total = r.get("mem_peak_gib"), r.get("mem_total_gib")
    if peak and total:
        return round(min(1.0, float(peak) * margin / float(total)), 3)
    return 0.0


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.FloorDiv: operator.floordiv, ast.Div: operator.truediv}


def _expr(value: str) -> str:
    """milabench's ``expr(1 * 8192)`` (matrix arithmetic) → ``8192``."""
    s = str(value)
    if not (s.startswith("expr(") and s.endswith(")")):
        return s

    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        raise ValueError(s)

    try:
        return str(int(ev(ast.parse(s[5:-1], mode="eval").body)))
    except (ValueError, SyntaxError, ZeroDivisionError):
        return s


def _q(arg: str) -> str:
    # launch_template is a str.format template and is shlex.split at launch
    return shlex.quote(str(arg)).replace("{", "{{").replace("}", "}}")


def _template(head: list[str], argv: list[str]) -> str:
    return " ".join([_q(a) for a in head[:2]] + head[2:] + [_q(a) for a in argv])


# ── kinds ────────────────────────────────────────────────────────────

def entry_kind(entry: dict) -> str:
    """chat | embedding | image | tts | image_edit | upscale | 3d | audio | video | '' (not servable).

    vLLM-Omni video is reported as ``video`` but not servable (its API differs);
    ComfyUI video workflows are."""
    group, backend = entry.get("group"), entry.get("backend")
    if group == "comfyui" and entry.get("comfy"):
        needs = entry["comfy"].get("needs", [])
        if "prompt" in needs and "image" in needs:
            return "image_edit"
        return COMFY_KINDS.get(entry.get("category", ""), "image")
    argv = entry.get("server_argv") or []
    if group == "serving" and backend == "vllm":
        return "embedding" if flag(argv, "--runner") == "pooling" else "chat"
    if backend == "vllm-omni":
        if group == "tts" or "tts" in entry.get("tags", []):
            return "tts"
        task = str(entry.get("task") or "")
        return "video" if task in VIDEO_TASKS or "video" in entry.get("tags", []) else "image"
    if group == "llamacpp":
        return "chat"
    return ""


CONTAINER_RUNTIMES = ("podman", "docker")


def _mem_total_gib() -> float:
    try:
        with open("/proc/meminfo") as f:
            return int(next(l for l in f if l.startswith("MemTotal")).split()[1]) / 2**20
    except (OSError, StopIteration, ValueError):
        return 0.0


def container_memory_gib() -> int:
    """The server's hard limit on *host* memory: ``hub.gpu_memory_max`` of the machine's RAM (0: none).

    Measured on the GB10 (2026-12-18): CUDA allocations (weights, KV cache) are NOT charged to the
    cgroup (4 GiB allocated under a 2 GiB MemoryMax). What is charged: the process's host memory
    (Qwen4's pinned n-gram table, ~31 GiB anon) and the page cache of what it reads (peak ~49 GiB
    while loading). The GPU side is bounded by the server's own sizing (weights + KV bytes), and
    memwatch watches the whole machine."""
    return int(memory_cap() * _mem_total_gib())


def container_cache_dir(image: str) -> str:
    """Host folder kept across runs for a container image's compile caches (``hub.container_cache``,
    default ``/opt/acai/.cache/containers``, one subfolder per image)."""
    root = _opt("hub.container_cache", str, "") or "/opt/acai/.cache/containers"
    slug = "".join(c if c.isalnum() or c in "-_." else "_" for c in image.rsplit("/", 1)[-1])
    return os.path.join(root, slug)


def container_env(command: list[str]) -> dict[str, str]:
    """The ``-e``/``--env K=V`` variables of a container command (to run its server without it)."""
    env, i = {}, 0
    while i < len(command):
        a, value = str(command[i]), None
        if a in ("-e", "--env") and i + 1 < len(command):
            value, i = str(command[i + 1]), i + 1
        elif a.startswith(("--env=", "-e=")):
            value = a.split("=", 1)[1]
        if value and "=" in value:
            k, v = value.split("=", 1)
            env[k] = v
        i += 1
    return env


def container_command(command: list[str], pname: str, memory_gib: int = 0,
                      cache_dir: str = "") -> tuple[list[str], str]:
    """A milabench ``server.command`` for ACAI: ``(command, container name)``.

    ``podman|docker run``: the container is renamed ``acai-<provider>`` (milabench's own name with
    ``--replace`` would stop a benchmark's server), always ``--rm``, and limited to *memory_gib*
    (``--memory``, no swap) unless the command sets its own, and *cache_dir* is mounted on the
    container's ``/root/.cache`` (FlashInfer JIT kernels and autotune results, Triton, torch.compile:
    ~1 min of every start otherwise, lost with ``--rm``). The image is the command's last item.
    Other commands: unchanged, no name."""
    cmd = [str(x) for x in command]
    if not cmd or os.path.basename(cmd[0]) not in CONTAINER_RUNTIMES or "run" not in cmd[1:2]:
        return cmd, ""
    name = "acai-" + pname
    out, i = cmd[:2], 2
    while i < len(cmd):
        a = cmd[i]
        if a == "--name" and i + 1 < len(cmd):
            i += 2
            continue
        if a.startswith("--name="):
            i += 1
            continue
        out.append(a)
        i += 1
    if "--rm" not in out:
        out.insert(2, "--rm")
    if cache_dir and len(out) > 2:          # created at launch (LLMServer), not here: plans have no side effect
        out[-1:-1] = ["-v", f"{cache_dir}:/root/.cache", "-e", "TRITON_CACHE_DIR=/root/.cache/triton"]
    if memory_gib > 0 and not any(a == "--memory" or a.startswith(("--memory=", "-m")) for a in out):
        out[2:2] = [f"--memory={memory_gib}g", f"--memory-swap={memory_gib}g"]
    out[2:2] = ["--name", name]
    return out, name


def _vllm(entry: dict, pname: str, kind: str) -> tuple[str, float, int, list[str]]:
    model = entry["model"]
    if kind == "embedding":
        weights = (entry.get("results") or {}).get("weights_gib")
        total = (entry.get("results") or {}).get("mem_total_gib")
        frac = min(embedding_cap(), max(0.05, round((weights + 4) / total, 3))) if weights and total else 0.1
        argv = launch_argv(entry.get("server_argv") or [], cap=frac)
        argv = [a for a in argv if a != model]
        argv = _set_flag(argv, "--gpu-memory-utilization", str(frac))
    else:
        argv = [a for a in launch_argv(entry.get("server_argv") or [], cap=memory_cap()) if a != model]
    extra: list[str] = []
    if kind == "chat":
        if "--enable-auto-tool-choice" not in argv:
            extra.append("--enable-auto-tool-choice")
            if flag(argv, "--tool-call-parser") is None:
                extra += ["--tool-call-parser", _guess_tool_parser(model)]
        if flag(argv, "--reasoning-parser") is None and (rp := _guess_reasoning_parser(model)):
            extra += ["--reasoning-parser", rp]
    tail = ["{model}", "--host {server_host}", "--port {server_port}", "--served-model-name {slug}"]
    if entry.get("server_command"):
        # the image's entrypoint is ``vllm serve``: the command is followed by the model and the flags
        cmd, _ = container_command(entry["server_command"], pname, container_memory_gib(),
                                   container_cache_dir(str(entry["server_command"][-1])))
        tpl = " ".join([_q(a) for a in cmd] + tail + [_q(a) for a in argv + extra])
    else:
        exe = _bin("hub.vllm_bin", DEFAULT_VLLM_BIN, "vllm")
        tpl = _template([exe, "serve"] + tail, argv + extra)
    ctx = int(float(flag(argv, "--max-model-len", 0) or 0)) or 32768
    return tpl, argv_fraction(argv), ctx, []


def _set_flag(argv: list[str], name: str, value: str) -> list[str]:
    out, skip = [], False
    for i, a in enumerate(argv):
        if skip:
            skip = False
            continue
        if a == name:
            skip = True
            continue
        if a.startswith(name + "="):
            continue
        out.append(a)
    return out + [name, value]


def _omni(entry: dict, pname: str, kind: str) -> tuple[str, float, int, list[str]]:
    model = entry["model"]
    argv = launch_argv(entry.get("server_argv") or [], cap=memory_cap(), add_fraction=False)
    argv = [a for a in argv if a != model]
    if "--omni" not in argv:
        argv.append("--omni")
    frac = argv_fraction(argv) or _measured_fraction(entry) or 0.5
    warnings = []
    if flag(argv, "--deploy-config"):
        warnings.append("uses a --deploy-config relative to the milabench bench directory: "
                        "copy it and give an absolute path before starting")
    exe = _bin("hub.omni_bin", DEFAULT_OMNI_BIN, "vllm")
    tpl = _template([exe, "serve", "{model}", "--host {server_host}", "--port {server_port}",
                     "--served-model-name {slug}"], argv)
    return tpl, frac, 0, warnings


def _gguf_path(repo: str, file: str) -> str | None:
    cache = _opt("hub.hf_cache", str, "") or os.environ.get("HF_HUB_CACHE") or DEFAULT_HF_CACHE
    snaps = os.path.join(cache, "models--" + repo.replace("/", "--"), "snapshots")
    if not os.path.isdir(snaps):
        return None
    for rev in sorted(os.listdir(snaps)):
        p = os.path.join(snaps, rev, file)
        if os.path.exists(p):
            return p
    return None


def _llamacpp(entry: dict, pname: str, kind: str) -> tuple[str, float, int, list[str]]:
    argv = [_expr(a) for a in entry.get("server_argv") or []]
    repo, file = flag(argv, "--repo"), flag(argv, "--file")
    if not repo or not file:
        raise ActivationError(f"{entry['name']}: llama.cpp entry without --repo/--file")
    backend = flag(argv, "--backend", "native")
    if backend in ("native", "auto"):
        backend = _opt("hub.llamacpp_backend", str, "cuda")
    root = _opt("hub.llamacpp_root", str, "") or os.environ.get("MILABENCH_LLAMACPP_ROOT") or DEFAULT_LLAMACPP_ROOT
    exe = os.path.join(root, f"build-{backend}", "bin", "llama-server")
    warnings = []
    if not os.path.isfile(exe):
        warnings.append(f"llama-server not found at {exe}")
    rest: list[str] = []
    for name, value, raw in _split_flags(argv):
        if name in LLAMACPP_WRAPPER or name.startswith(LLAMACPP_WRAPPER_PREFIX):
            continue
        if not name.startswith("-"):          # positionals of the wrapper
            continue
        rest += raw
    if "--jinja" not in rest:
        rest.append("--jinja")                 # the model's chat template: needed for tool calls
    path = _gguf_path(repo, file)
    if path:
        model_args = ["--model", path]
    else:
        model_args = ["--hf-repo", repo, "--hf-file", file]
        warnings.append(f"{repo}/{file} is not in the HF cache: llama-server will download it to its own cache")
    head =" ".join([_q(exe)] + [_q(a) for a in model_args]
                    + ["--host {server_host}", "--port {server_port}", "--alias {slug}"])
    tpl = head + (" " + " ".join(_q(a) for a in rest) if rest else "")
    ctx = int(flag(rest, "--ctx-size", 0) or 0)
    slots = int(flag(rest, "--parallel", 1) or 1)
    per_slot = ctx // max(1, slots) if ctx else 8192
    return tpl, _measured_fraction(entry) or 0.4, per_slot, warnings


def _comfy_workspace(workspace: str | None) -> str:
    ws = workspace or os.environ.get("ACAI_WORKSPACE") or "workspace"
    return os.path.join(os.path.abspath(ws), "comfyui")


def _comfy(entry: dict, pname: str, kind: str, workspace: str | None = None) -> tuple[str, float, int, list[str]]:
    spec = entry["comfy"]
    if not spec.get("exists"):
        raise ActivationError(f"{entry['name']}: workflow file missing ({spec.get('workflow')})")
    root = _opt("hub.comfy_root", str, "") or os.environ.get("MILABENCH_COMFY_ROOT") or DEFAULT_COMFY_ROOT
    py = _bin("hub.comfy_python", DEFAULT_COMFY_PYTHON, "python3")
    warnings = []
    if not os.path.isfile(os.path.join(root, "main.py")):
        warnings.append(f"ComfyUI not found at {root}")
    w = _comfy_workspace(workspace)
    # milabench's checkout and custom nodes, but every directory ComfyUI writes to is ACAI's;
    # 127.0.0.1 only: ComfyUI has no authentication
    head = [_q(py), _q(os.path.join(root, "main.py")), "--listen 127.0.0.1", "--port {server_port}",
            "--disable-auto-launch"]
    args = ["--output-directory", f"{w}/output", "--input-directory", f"{w}/input",
            "--temp-directory", f"{w}/temp", "--user-directory", f"{w}/user",
            "--extra-model-paths-config", f"{w}/extra_model_paths.yaml"]
    tpl = " ".join(head + [_q(a) for a in args])
    return tpl, _measured_fraction(entry) or 0.5, 0, warnings


def to_provider(entry: dict, *, port: int = 9123, name: str = "",
                workspace: str | None = None) -> tuple[ProviderConfig, list[str]]:
    kind = entry_kind(entry)
    if kind == "video" and entry.get("backend") == "vllm-omni" or kind == "":
        what = "video generation" if kind == "video" else f"{entry.get('group') or '?'}/{entry.get('backend') or '?'}"
        raise ActivationError(f"{entry.get('name')}: {what} entries cannot be served from ACAI yet")
    model = entry.get("model") or ""
    if not model:
        raise ActivationError(f"{entry.get('name')}: no model in the server argv")
    pname = name or provider_name(entry["name"])
    extra: dict = {}
    if entry.get("group") == "comfyui" and entry.get("comfy"):
        tpl, frac, ctx, warnings = _comfy(entry, pname, kind, workspace)
        backend = "comfyui"
        c = entry["comfy"]
        extra = {"workflow": c["workflow"], "models": list(c["models"]), "sets": dict(c["sets"]),
                 "needs": list(c["needs"]), "source": entry["name"]}
    else:
        builder = (_llamacpp if entry.get("group") == "llamacpp"
                   else _omni if entry.get("backend") == "vllm-omni" else _vllm)
        tpl, frac, ctx, warnings = builder(entry, pname, kind)
        backend = "llamacpp" if entry.get("group") == "llamacpp" else "vllm"
        if builder is _vllm and entry.get("server_command"):
            cmd, container = container_command(entry["server_command"], pname)
            extra = {"source": entry["name"]}
            if container:
                extra.update(container=container, container_runtime=cmd[0],
                             container_cache=container_cache_dir(str(entry["server_command"][-1])))
    ctx = ctx or 32768
    prov = ProviderConfig(
        name=pname, backend=backend,
        server_port=port, launch_template=tpl, kind=kind, gpu_memory=round(frac, 3),
        context_window=ctx, max_tokens=min(8192, max(512, ctx // 2)),
        models=[ModelConfig(name=model, slug=pname, context_window=ctx)], extra=extra,
    )
    return prov, warnings


def activation_plan(entry: dict, *, port: int = 9123, name: str = "", workspace: str | None = None) -> dict:
    """``{"provider", "command", "kind", "gpu_memory", "warnings"}`` (no side effect)."""
    from acai.provider.config import _provider_to_dict

    prov, warnings = to_provider(entry, port=port, name=name, workspace=workspace)
    return {"provider": _provider_to_dict(prov), "command": prov.build_command(), "kind": prov.kind,
            "gpu_memory": prov.gpu_memory, "warnings": warnings}
