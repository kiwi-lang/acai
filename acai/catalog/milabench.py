"""Read-only view of the milabench homelab suite: configs + latest report.

ACAI never writes to the milabench checkout or its runs.  The configs are
read with a small re-implementation of milabench's loader (``include``,
recursive ``merge``, ``inherits`` with tag union, ``matrix`` expansion), so
ACAI does not import milabench (its import pulls packages ACAI's venv does
not have).  Results come from ``<runs>/<run>/report/report.json``.

Catalog entry (one per enabled-or-not leaf bench)::

    {"name", "category", "file", "enabled", "tags", "group", "backend",
     "model", "url", "server_argv", "variant_of", "variants",
     "results": {"status", "perf": {pass: {...}}, "quality": {...},
                 "quality_avg": {mode: x}, "rate": {...}, "mem_peak_gib", ...}}
"""

from __future__ import annotations

import copy
import glob
import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any

import yaml

log = logging.getLogger(__name__)

# config files that only regroup others, or need several GPUs
SKIP_FILES = ("multigpu.yaml",)
# bench-name suffixes of the extra-quality configs (thinking.yaml, lcb-full.yaml)
VARIANT_SUFFIXES = ("-think-lcbfull", "-lcbfull", "-think")
PERF_PASSES = ("single", "fill4k", "conc8", "conc32")
PERF_KEYS = ("output_throughput", "tpot_ms_p50", "ttft_ms_p50", "output_tokens_per_joule",
             "completed", "failed")
QUALITY_PREFIX = "acc.qualitybench."
# tasks of the "quick avg" (lcb_full is its own, longer run)
QUICK_TASKS = ("gsm8k", "ifeval", "mmlu_pro", "humaneval", "mbpp", "lcb")


# ── milabench-compatible config loading ──────────────────────────────

class _Delete:
    pass


DELETE = _Delete()


class _Loader(yaml.SafeLoader):
    pass


_Loader.add_constructor("!delete", lambda loader, node: DELETE)


def _expand_dot(loader, node):
    out: dict = {}
    for k, v in loader.construct_mapping(node, deep=True).items():
        if isinstance(k, str) and "." in k:
            head, rest = k.split(".", 1)
            out = merge(out, {head: _expand_dot_value(rest, v)})
        else:
            out = merge(out, {k: v})
    return out


def _expand_dot_value(path: str, v):
    for part in reversed(path.split(".")):
        v = {part: v}
    return v


_Loader.add_constructor("!expand-dot", _expand_dot)


def _cleanup(v):
    if isinstance(v, dict):
        return {k: _cleanup(x) for k, x in v.items() if x is not DELETE}
    if isinstance(v, list):
        return [_cleanup(x) for x in v]
    return v


def merge(a, b):
    """milabench's merge: dicts recurse, ``b`` wins otherwise, a list
    merged with ``{"append": [...]}`` extends, ``!delete`` removes a key."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = {}
        for k, v in a.items():
            if k in b:
                if b[k] is not DELETE:
                    out[k] = merge(v, b[k])
            else:
                out[k] = v
        for k, v in b.items():
            if k not in a and v is not DELETE:
                out[k] = _cleanup(v)
        return out
    if isinstance(a, list) and isinstance(b, dict) and "append" in b:
        return a + list(b["append"])
    return _cleanup(b)


def _layers(path: str, seen: tuple = ()):
    path = os.path.abspath(path)
    if path in seen:
        return
    with open(path, encoding="utf-8") as f:
        data = yaml.load(f, Loader=_Loader) or {}
    includes = data.pop("include", []) or []
    if isinstance(includes, str):
        includes = [includes]
    for inc in includes:
        yield from _layers(os.path.join(os.path.dirname(path), inc), seen + (path,))
    for v in data.values():
        if isinstance(v, dict):
            v.setdefault("config_file", path)
    yield data


def _fmt(value, args: dict):
    if isinstance(value, str):
        try:
            return value.format(**args)
        except (KeyError, IndexError, ValueError):
            return value
    return value


def _expand_matrix(name: str, cfg: dict) -> list[tuple[str, dict]]:
    if "matrix" not in cfg or "job" not in cfg:
        return [(name, cfg)]
    keys = list(cfg["matrix"])
    combos: list[dict] = [{}]
    for k in keys:
        vals = cfg["matrix"][k] if isinstance(cfg["matrix"][k], list) else [cfg["matrix"][k]]
        combos = [{**c, k: v} for c in combos for v in vals]
    out = []
    for args in combos:
        job = copy.deepcopy(cfg["job"])
        job_name = str(job.pop("name", name)).format(**args)
        job["matrix"] = args
        job.setdefault("config_file", cfg.get("config_file"))
        for path in (("argv",), ("client", "argv"), ("server", "argv")):
            d = job
            for p in path:
                d = d.get(p) if isinstance(d, dict) else None
            if isinstance(d, dict):
                for k, v in list(d.items()):
                    d[k] = _fmt(v, args)
        out.append((job_name, job))
    return out


def load_configs(*files: str) -> dict[str, dict]:
    """All benches (including ``_`` bases) of *files*, inheritance resolved."""
    raw: dict = {}
    for f in files:
        for layer in _layers(f):
            raw = merge(raw, layer)
    expanded: dict[str, dict] = {}
    for name, cfg in raw.items():
        if isinstance(cfg, dict):
            for n, c in _expand_matrix(name, cfg):
                expanded[n] = c
    resolved = {}
    for name, cfg in expanded.items():
        cfg = copy.deepcopy(cfg)
        hops = 0
        while (parent := cfg.pop("inherits", None)) and hops < 32:
            hops += 1
            base = expanded.get(parent)
            if base is None:
                log.warning("milabench: %s inherits unknown %s", name, parent)
                break
            tags = {*base.get("tags", []), *cfg.get("tags", [])}
            base = {k: v for k, v in base.items() if k != "config_file"}
            cfg = merge(copy.deepcopy(base), cfg)
            cfg["tags"] = sorted(tags)
        cfg["name"] = name
        resolved[name] = cfg
    return resolved


def assemble_options(options) -> list[str]:
    """milabench's argv dict → list (``true`` = flag or positional)."""
    if isinstance(options, list):
        return [str(x) for x in options]
    positional, args = [], []
    for k, v in (options or {}).items():
        if v is None or v is False:
            continue
        if v is True:
            (args if str(k).startswith("-") else positional).append(str(k))
        elif k == "--":
            args.extend(str(x) for x in v)
        else:
            args += [str(k), ",".join(map(str, v)) if isinstance(v, list) else str(v)]
    return positional + args


def server_section(cfg: dict, arch: str = "cuda") -> dict:
    """The ``server`` section with the arch variant merged in (as benchfile.py)."""
    shared = dict(cfg.get("server") or {})
    variant = dict(((cfg.get("variants") or {}).get(arch) or {}).get("server") or {})
    out = merge(shared, variant)
    out["argv"] = merge(shared.get("argv") or {}, variant.get("argv") or {})
    return out


def server_model(argv: list[str]) -> str:
    """The positional model of a server argv (first arg not a flag value)."""
    skip = False
    for a in argv:
        if skip:
            skip = False
            continue
        if a.startswith("-"):
            skip = "=" not in a
            continue
        return a
    return ""


def flag(argv: list[str], name: str, default=None):
    for i, a in enumerate(argv):
        if a == name and i + 1 < len(argv):
            default = argv[i + 1]
        elif a.startswith(name + "="):
            default = a.split("=", 1)[1]
    return default


def _as_list(v) -> list[str]:
    if v is None or v is False:
        return []
    items = v if isinstance(v, list) else [v]
    out = []
    for it in items:
        out += [x for x in str(it).split(",") if x]
    return out


def comfy_spec(cfg: dict) -> dict | None:
    """A ComfyUI bench's workflow (absolute path), models (``DEST:REPO:FILE``),
    placeholder values (``{"__NAME__": value}``), inputs and the placeholders the
    workflow still needs from the caller (``prompt`` / ``image`` / ``input``)."""
    argv = cfg.get("argv") or {}
    wf = argv.get("--workflow")
    definition = cfg.get("definition")
    if not wf or not definition:
        return None
    base = os.path.dirname(os.path.abspath(cfg.get("config_file", "")))
    bench_dir = os.path.normpath(os.path.join(base, definition))
    path = os.path.normpath(os.path.join(bench_dir, str(wf)))
    sets = {}
    for kv in _as_list(argv.get("--set")):
        k, _, v = kv.partition("=")
        if k:
            sets[f"__{k}__"] = v
    needs = []
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
        for token, need in (("__PROMPT__", "prompt"), ("__IMAGE__", "image")):
            if token in text and token not in sets:
                needs.append(need)
        if "__INPUT__" in text:      # the bench sets a sample file here: the caller gives its own
            needs.append("image")
    except OSError:
        text = ""
    return {"workflow": path, "exists": bool(text), "models": _as_list(argv.get("--model")),
            "sets": sets, "inputs": _as_list(argv.get("--input")), "needs": needs}


# ── report ───────────────────────────────────────────────────────────

def latest_report(runs_dir: str) -> str | None:
    paths = glob.glob(os.path.join(runs_dir, "homelab.*", "report", "report.json"))
    return max(paths, key=os.path.getmtime) if paths else None


def load_report(path: str | None) -> list[dict]:
    if not path or not os.path.isfile(path):
        return []
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        log.warning("milabench: cannot read %s", path)
        return []
    return [r for r in data if isinstance(r, dict) and r.get("bench")] if isinstance(data, list) else []


def _bench_base(bench: str) -> tuple[str, str]:
    """``(bench, pass)``: the pass is what follows the last dot when it is a
    pass name (model versions such as ``qwen3-0.6b`` also contain dots)."""
    base, dot, pass_name = bench.rpartition(".")
    if dot and re.fullmatch(r"[a-z][a-z0-9_-]*", pass_name) and not re.match(r"\d", pass_name):
        return base, pass_name
    return bench, ""


def _match_entry(bench: str, entries) -> str:
    """The catalog entry a report row belongs to."""
    if bench in entries:
        return bench
    base, dot, _ = bench.rpartition(".")
    while dot:
        if base in entries:
            return base
        base, dot, _ = base.rpartition(".")
    return _bench_base(bench)[0]


def summarize_rows(rows: list[dict]) -> dict:
    out: dict[str, Any] = {"status": "", "perf": {}, "quality": {}, "quality_avg": {},
                           "rate": None, "errors": []}
    statuses = []
    for r in rows:
        _, pass_name = _bench_base(r["bench"])
        statuses.append(r.get("status", ""))
        if r.get("status") not in ("ok", None, ""):
            out["errors"].append(f"{r['bench']}: {r.get('status')}"
                                 + (f" ({str(r['error'])[:160]})" if r.get("error") else ""))
        if "output_throughput" in r:
            key = pass_name or r["bench"].rsplit("-", 1)[-1]
            out["perf"][key] = {k: round(r[k], 2) if isinstance(r[k], float) else r[k]
                                for k in PERF_KEYS if k in r}
        for k, v in r.items():
            if k.startswith(QUALITY_PREFIX) and not k.endswith(".ci95") and isinstance(v, (int, float)):
                out["quality"][k[len(QUALITY_PREFIX):]] = round(float(v), 4)
        if r.get("rate_mean") is not None and "output_throughput" not in r:
            out["rate"] = {"value": round(float(r["rate_mean"]), 4), "metric": r.get("rate_metric", "")}
        for k in ("mem_peak_gib", "mem_total_gib", "disk_gb", "vllm.weights_gib", "vllm.kv_cache_gib"):
            if r.get(k) is not None:
                out[k.replace("vllm.", "")] = max(out.get(k.replace("vllm.", ""), 0), r[k])
        out["gpu"] = r.get("gpu", out.get("gpu"))
        out["end"] = max(out.get("end", 0), r.get("end") or 0)
    if statuses:
        out["status"] = "ok" if all(s == "ok" for s in statuses) else (
            "partial" if any(s == "ok" for s in statuses) else statuses[-1])
    _quality_avg(out)
    return out


def _quality_avg(out: dict) -> None:
    by_mode: dict[str, list[float]] = {}
    for key, v in out["quality"].items():
        task, _, mode = key.partition(".")
        if task in QUICK_TASKS and mode:
            by_mode.setdefault(mode, []).append(v)
    out["quality_avg"] = {m: round(100 * sum(v) / len(v), 1) for m, v in by_mode.items()
                          if len(v) >= 3}


# ── catalog ──────────────────────────────────────────────────────────

@dataclass
class Catalog:
    entries: dict[str, dict] = field(default_factory=dict)
    report: str | None = None
    config_dir: str = ""
    errors: list[str] = field(default_factory=list)

    def list(self, category: str | None = None, *, include_variants: bool = False) -> list[dict]:
        out = [e for e in self.entries.values()
               if (category in (None, "", e["category"])) and (include_variants or not e["variant_of"])]
        return sorted(out, key=lambda e: (e["category"], e["name"]))

    def categories(self) -> dict[str, int]:
        cats: dict[str, int] = {}
        for e in self.entries.values():
            if not e["variant_of"]:
                cats[e["category"]] = cats.get(e["category"], 0) + 1
        return dict(sorted(cats.items()))


def _variant_base(name: str, names) -> str | None:
    for suffix in VARIANT_SUFFIXES:
        if name.endswith(suffix) and name[: -len(suffix)] in names:
            return name[: -len(suffix)]
    return None


def build_catalog(config_dir: str, report_path: str | None = None, *, arch: str = "cuda") -> Catalog:
    cat = Catalog(report=report_path, config_dir=config_dir)
    files = sorted(glob.glob(os.path.join(config_dir, "*.yaml")))
    for path in files:
        fname = os.path.basename(path)
        if fname in SKIP_FILES or fname.startswith("_"):
            continue
        try:
            configs = load_configs(path)
        except Exception as exc:  # noqa: BLE001 — one bad file must not hide the rest
            cat.errors.append(f"{fname}: {exc}")
            continue
        for name, cfg in configs.items():
            if name.startswith("_") or name == "*" or name in cat.entries:
                continue
            if os.path.abspath(cfg.get("config_file", "")) != os.path.abspath(path):
                continue
            server = server_section(cfg, arch)
            argv = assemble_options(server.get("argv") or {})
            backend = server.get("backend") or cfg.get("group") or ""
            model = server_model(argv) if (cfg.get("group") == "serving"
                                           or backend in ("vllm-omni", "sglang")) else ""
            comfy = comfy_spec(cfg) if cfg.get("group") == "comfyui" else None
            if comfy:
                model = comfy["models"][0].split(":")[1] if comfy["models"] else os.path.basename(comfy["workflow"])
            if not model:
                model = str((cfg.get("client") or {}).get("argv", {}).get("--model", "")
                            or flag(argv, "--model", "") or (cfg.get("argv") or {}).get("--model", ""))
            cat.entries[name] = {
                "name": name, "file": fname,
                "category": cfg.get("group") or "other" if fname == "all.yaml" else fname[:-5],
                "enabled": bool(cfg.get("enabled")), "tags": cfg.get("tags", []),
                "group": cfg.get("group", ""), "backend": backend, "model": model,
                "url": cfg.get("url", ""), "server_argv": argv,
                # a raw launch command (e.g. ``podman run ... <image>``) replacing the backend's own
                "server_command": [str(x) for x in (server.get("command") or [])],
                "task": str(((cfg.get("client") or {}).get("argv") or {}).get("--task", "") or ""),
                "variant_of": None, "variants": [], "results": None,
            }
            if comfy:
                cat.entries[name]["comfy"] = comfy

    rows_by_bench: dict[str, list[dict]] = {}
    for r in load_report(report_path):
        rows_by_bench.setdefault(_match_entry(r["bench"], cat.entries), []).append(r)
    for name, e in cat.entries.items():
        if name in rows_by_bench:
            e["results"] = summarize_rows(rows_by_bench[name])

    names = set(cat.entries)
    for name, e in cat.entries.items():
        base = _variant_base(name, names)
        if not base:
            continue
        e["variant_of"] = base
        b = cat.entries[base]
        b["variants"].append(name)
        if e["results"]:
            if b["results"] is None:
                b["results"] = summarize_rows([])
            b["results"]["quality"].update(
                {k: v for k, v in e["results"]["quality"].items() if k not in b["results"]["quality"]})
            _quality_avg(b["results"])
    return cat


_NAME_RE = re.compile(r"[^a-z0-9.-]+")


def provider_name(entry_name: str) -> str:
    return _NAME_RE.sub("-", entry_name.lower().removeprefix("homelab-")).strip("-")
