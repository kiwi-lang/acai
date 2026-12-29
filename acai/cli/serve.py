"""Launch the LLM server (vLLM / llama.cpp) as a standalone process.

Usage::

    acai serve                            # use defaults from config
    acai serve --model Qwen/Qwen3-Coder-Next-FP8 --port 8000
    acai serve --host 127.0.0.1           # local only (default bind is 0.0.0.0)

    # a milabench homelab entry (its server argv, container included), by name:
    acai serve --milabench homelab-vllm-qwen4-35b-a3b-nvfp4-mtp
    acai serve --model vllm-qwen4-35b-a3b-nvfp4-mtp            # same: --model tries the catalog first
    acai serve --milabench vllm-qwen4-35b-a3b-nvfp4-mtp \
        --server_args "--max-num-seqs 8 --kv-cache-memory-bytes 6442450944" --dry_run 1

A memory watchdog (``acai.provider.memwatch``) runs next to the server and SIGKILLs it, and
its container, when the machine gets close to running out of memory (``--min_available_gb``,
``--psi_full``, NVIDIA Xid / driver out-of-memory). ``--memwatch 0`` turns it off.
"""

from __future__ import annotations

import os
import signal
import sys
import time
from dataclasses import dataclass

from argklass import argument
from argklass.command import Command

from acai.cli import CommonArguments, setup


@dataclass
class ServeArguments(CommonArguments):
    model: str = argument(default=None, help="override model name/path")
    backend: str = argument(default=None, help="override backend (vllm, llamacpp)")
    port: int = argument(default=None, help="override server port")
    host: str = argument(default=None, help="bind address for local server (default 0.0.0.0 = all interfaces)")
    launch_template: str = argument(
        default=None,
        help="provide an explicit launch command template instead of auto-generating one",
    )
    milabench: str = argument(
        default=None,
        help="serve a milabench homelab entry (e.g. homelab-vllm-qwen4-35b-a3b-nvfp4-mtp): its server argv "
             "and container, memory capped at hub.gpu_memory_max",
    )
    milabench_config: str = argument(
        default=None, help="milabench config folder (or one of its yaml files) instead of hub.milabench.config")
    server_args: str = argument(
        default=None,
        help="server flags replacing the entry's own (e.g. \"--max-num-seqs 8 --max-model-len 131072\"); "
             "'--flag=!' removes a flag")
    vllm_bin: str = argument(
        default=None,
        help="run the entry with this vllm executable instead of its container (the container's -e variables kept)")
    dry_run: bool = argument(default=False, help="print the launch command and exit")
    memwatch: bool = argument(default=True, help="kill the server when the machine runs out of memory")
    min_available_gb: float = argument(default=None, help="memwatch: kill below this MemAvailable (GiB); default: memwatch.min_available_gb of acai.yaml or the machine profile, else 4")
    psi_full: float = argument(default=20.0, help="memwatch: kill above this memory-pressure 'full' avg10 (%)")


def profile_server_args(entry_name: str) -> str:
    """``serve.<entry>.server_args`` of acai.yaml or the machine profile ('' when unset)."""
    from acai.orchestrator.config import config_global

    serve = (config_global.get() or {}).get("serve") or {}
    return str(((serve.get(entry_name) or {}) if isinstance(serve, dict) else {}).get("server_args") or "")


def apply_server_args(argv: list[str], overrides: str) -> list[str]:
    """*argv* with every flag of *overrides* replacing the same flag (appended when absent).

    ``--flag=!`` removes the flag; a flag without a value is a switch."""
    import shlex

    from acai.catalog.activate import _split_flags

    out = list(argv)
    for name, value, raw in _split_flags(shlex.split(overrides or "")):
        if not name.startswith("-"):
            raise ValueError(f"--server_args: {name!r} is not a flag")
        kept, i = [], 0
        while i < len(out):
            a = out[i]
            if a == name:
                has_value = i + 1 < len(out) and not out[i + 1].startswith("--")
                i += 2 if has_value else 1
                continue
            if a.startswith(name + "="):
                i += 1
                continue
            kept.append(a)
            i += 1
        out = kept
        if value != "!":
            out += [name] if value is None else [name, value]
    return out


def resolve_entry(name: str, config_dir: str | None = None, *, required: bool = True) -> dict | None:
    """The milabench catalog entry *name* (full name, without ``homelab-``, or provider name)."""
    from acai.catalog import find

    entry = find(name, config_dir)
    if entry is None and required:
        raise SystemExit(f"acai serve: no milabench entry {name!r}"
                         + (f" in {config_dir}" if config_dir else ""))
    return entry


def model_cache_dirs(model: str) -> list[str]:
    """The model's folders in the HF caches ACAI shares with milabench (for page-cache eviction)."""
    slug = "models--" + model.replace("/", "--")
    roots = [os.environ.get("HF_HUB_CACHE"), "/opt/milabench/data/hub",
             os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")]
    out = []
    for root in filter(None, roots):
        d = os.path.join(root, slug)
        if os.path.isdir(d) and d not in out:
            out.append(d)
    return out


def _resolve_model_source(model_name: str) -> str:
    """Figure out where the model weights live on disk (or will be downloaded)."""
    if os.path.isdir(model_name) or os.path.isfile(model_name):
        return os.path.abspath(model_name)

    try:
        from huggingface_hub import scan_cache_dir
        cache_info = scan_cache_dir()
        for repo in cache_info.repos:
            if repo.repo_id == model_name:
                revisions = sorted(repo.revisions, key=lambda r: r.last_modified, reverse=True)
                if revisions:
                    return str(revisions[0].snapshot_path)
    except Exception:
        pass

    hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    hub_dir = os.path.join(hf_home, "hub")
    slug = "models--" + model_name.replace("/", "--")
    candidate = os.path.join(hub_dir, slug)
    if os.path.isdir(candidate):
        snapshots = os.path.join(candidate, "snapshots")
        if os.path.isdir(snapshots):
            revs = sorted(os.listdir(snapshots))
            if revs:
                return os.path.join(snapshots, revs[-1])
        return candidate

    return f"{hub_dir}/{slug}  (will download)"


def _tail_log(path: str, file_pos: int = 0) -> int:
    """Print new lines from *path* since *file_pos*, return new position."""
    try:
        with open(path, errors="replace") as f:
            f.seek(file_pos)
            new = f.read()
            pos = f.tell()
    except OSError:
        return file_pos
    if new:
        for line in new.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            # Remove the vLLM "(APIServer pid=N) " prefix for readability
            if stripped.startswith("("):
                paren_end = stripped.find(") ")
                if paren_end != -1:
                    stripped = stripped[paren_end + 2:]
            print(f"  │ {stripped}", flush=True)
    return pos


class Serve(Command):
    """Launch the LLM server as a standalone process.

    The process runs in the foreground so that you can inspect logs
    directly.  Use ``acai uber --extern-llm`` in another terminal to
    run the agent stack against this instance.
    """

    name = "serve"

    Arguments = ServeArguments

    @staticmethod
    def execute(args) -> int:
        config, _ = setup(args)

        provider = config.local_provider() or config.active_provider()

        entry_name = getattr(args, "milabench", None)
        if not entry_name and args.model and not os.path.exists(args.model):
            # a catalog name given as --model (an HF repo id has a '/': never an entry name)
            if "/" not in args.model and resolve_entry(args.model, getattr(args, "milabench_config", None), required=False):
                entry_name = args.model

        if entry_name:
            from acai.catalog import ActivationError, to_provider

            entry = dict(resolve_entry(entry_name, getattr(args, "milabench_config", None)))
            server_args = getattr(args, "server_args", None) or profile_server_args(entry_name)
            if server_args:
                entry["server_argv"] = apply_server_args(entry["server_argv"], server_args)
            env = {}
            if getattr(args, "vllm_bin", None):
                from acai.catalog.activate import container_env

                env = container_env(entry.get("server_command") or [])
                entry["server_command"] = []
                os.environ["ACAI_HUB_VLLM_BIN"] = os.path.abspath(os.path.expanduser(args.vllm_bin))
            try:
                provider, warnings = to_provider(entry, port=args.port or 9123, workspace=config.workspace)
            except ActivationError as exc:
                print(f"  acai serve: {exc}", file=sys.stderr)
                return 1
            if getattr(args, "vllm_bin", None):
                from acai.catalog.activate import container_memory_gib

                # no container: the same hard memory cap, from a systemd scope
                provider.extra = {**(provider.extra or {}), "env": env, "memory_max_gib": container_memory_gib()}
            for w in warnings:
                print(f"  warning: {w}", file=sys.stderr)
        elif args.model:
            from acai.provider import _model_to_slug, ModelConfig
            provider.models = [ModelConfig(name=args.model, slug=_model_to_slug(args.model))]
        if args.backend:
            provider.backend = args.backend
        if args.port:
            provider.server_port = args.port
            provider.endpoint = f"http://127.0.0.1:{args.port}"
        if args.host:
            provider.server_host = args.host
        if args.launch_template:
            provider.launch_template = args.launch_template

        if getattr(args, "dry_run", False):
            print(provider.build_command())
            return 0

        from acai.provider import LLMServer, LLMServerError

        server = LLMServer(provider, workspace=config.workspace)
        watch = None

        def _shutdown(sig, frame):
            print(f"\n  Received signal {sig}, shutting down LLM server...")
            if watch is not None:
                watch.stop()
            server.stop()
            sys.exit(0)

        signal.signal(signal.SIGINT, _shutdown)
        signal.signal(signal.SIGTERM, _shutdown)

        model_source = _resolve_model_source(provider.model)

        print(f"\n  ╭─ LLM Server ─────────────────────────────────")
        print(f"  │ Model:    {provider.model}")
        print(f"  │ Source:   {model_source}")
        print(f"  │ Backend:  {provider.backend}")
        print(f"  │ Listen:   {provider.server_host}:{provider.server_port}  (use this host's IP from other machines)")
        print(f"  │ Local:    http://127.0.0.1:{provider.server_port}")
        print(f"  ├─ Starting ...")

        try:
            server.start_process()
        except LLMServerError as exc:
            print(f"  │ FAILED: {exc}", file=sys.stderr)
            print(f"  ╰─────────────────────────────────────────────\n")
            return 1

        log_path = server.latest_log_path()
        print(f"  │ PID:      {server.pid}")
        print(f"  │ Log:      {log_path}")
        if server.container:
            print(f"  │ Container: {server.container}")
        if getattr(args, "memwatch", False):
            from acai.provider.memwatch import MemWatch

            def _trip(reason):
                print(f"  │ MEMWATCH: {reason}: killing the server", flush=True)
                server.kill_now()

            if args.min_available_gb is None:
                from acai.provider.memwatch import min_available_gb
                args.min_available_gb = min_available_gb()
            watch = MemWatch(_trip, min_available_gb=args.min_available_gb, psi_full=args.psi_full,
                             evict_paths=model_cache_dirs(provider.model),
                             log_path=os.path.join(config.workspace, "logs",
                                                   f"memwatch_{time.strftime('%Y%m%d_%H%M%S')}.jsonl")).start()
            print(f"  │ Memwatch: kill below {args.min_available_gb:g} GiB available, "
                  f"pressure > {args.psi_full:g}%, NVIDIA Xid → {watch.log_path}")
        print(f"  ├─ Loading model (tailing log) ...", flush=True)

        file_pos = 0
        try:
            while not server.is_healthy():
                if server.process and server.process.poll() is not None:
                    if log_path:
                        file_pos = _tail_log(log_path, file_pos)
                    rc = server.process.returncode
                    print(f"  │ Process exited with code {rc}")
                    if watch is not None and watch.reason:
                        print(f"  │ Killed by memwatch: {watch.reason}")
                    print(f"  ╰─────────────────────────────────────────────\n")
                    if watch is not None:
                        watch.stop()
                    server.stop()
                    return rc or 1
                if log_path:
                    file_pos = _tail_log(log_path, file_pos)
                time.sleep(0.5)

            if log_path:
                _tail_log(log_path, file_pos)

        except LLMServerError as exc:
            if log_path:
                _tail_log(log_path, file_pos)
            print(f"  │ FAILED: {exc}", file=sys.stderr)
            print(f"  ╰─────────────────────────────────────────────\n")
            if watch is not None:
                watch.stop()
            server.stop()
            return 1

        print(f"  ├─ Server healthy ✓")
        print(f"  │ Press Ctrl+C to stop.")
        print(f"  ╰─────────────────────────────────────────────\n", flush=True)

        try:
            if server.process is not None:
                while server.process.poll() is None:
                    if log_path:
                        file_pos = _tail_log(log_path, file_pos)
                    time.sleep(1)
                if log_path:
                    _tail_log(log_path, file_pos)
            else:
                signal.pause()
        except KeyboardInterrupt:
            _shutdown(signal.SIGINT, None)

        rc = server.process.returncode if server.process else 0
        if watch is not None:
            if watch.reason:
                print(f"\n  Killed by memwatch: {watch.reason}", file=sys.stderr)
            watch.stop()
        server.stop()          # the container, the lock and the hub record
        return rc


COMMANDS = Serve
