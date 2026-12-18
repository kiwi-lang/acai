"""Homelab inference hub: a read-only catalog of the milabench homelab suite.

``milabench``  configs + latest report → catalog entries (read-only)
``activate``   entry → ACAI provider (dry run; saving is opt-in, never starts)
``guard``      is the GPU held by the benchmark queue or another server?
"""

from acai.catalog.activate import ActivationError, activation_plan, to_provider
from acai.catalog.guard import GuardResult, gpu_busy
from acai.catalog.milabench import Catalog, build_catalog, latest_report

__all__ = ["ActivationError", "Catalog", "GuardResult", "activation_plan", "build_catalog",
           "find", "gpu_busy", "latest_report", "to_provider", "load"]

DEFAULT_MILABENCH = "/opt/work/benchdevenv/milabench"
DEFAULT_RUNS = "/opt/milabench/runs"
# the homelab project repo owns the configs (milabench's config/homelab is an older copy)
DEFAULT_HOMELAB_CONFIG = "/opt/work/benchdevenv/projects/homelab/configs/homelab"

_cache: dict = {}


def _paths() -> tuple[str, str | None]:
    import os

    from acai.orchestrator.config import option

    root = option("hub.milabench.dir", str, DEFAULT_MILABENCH) or DEFAULT_MILABENCH
    config_dir = option("hub.milabench.config", str, "") or (
        DEFAULT_HOMELAB_CONFIG if root == DEFAULT_MILABENCH and os.path.isdir(DEFAULT_HOMELAB_CONFIG)
        else os.path.join(root, "config", "homelab"))
    report = option("hub.milabench.report", str, "") or latest_report(
        option("hub.milabench.runs", str, DEFAULT_RUNS) or DEFAULT_RUNS)
    return config_dir, report


def load(*, refresh: bool = False) -> Catalog:
    """The catalog, rebuilt when a config file or the report changes."""
    import glob
    import os

    config_dir, report = _paths()
    files = glob.glob(os.path.join(config_dir, "*.yaml")) + ([report] if report else [])
    stamp = (config_dir, report, max((os.path.getmtime(f) for f in files if os.path.exists(f)), default=0))
    if refresh or _cache.get("stamp") != stamp:
        _cache["catalog"] = build_catalog(config_dir, report)
        _cache["stamp"] = stamp
    return _cache["catalog"]


def find(name: str, config_dir: str | None = None) -> dict | None:
    """The catalog entry called *name*: its full name (``homelab-vllm-x``), without the
    ``homelab-`` prefix, or its provider name; *config_dir* (a folder or one of its
    ``*.yaml``) instead of the configured catalog. ``None`` when nothing matches."""
    import os

    from acai.catalog.milabench import provider_name

    if config_dir:
        report = _paths()[1]
        folder = os.path.dirname(config_dir) if os.path.isfile(config_dir) else config_dir
        cat = build_catalog(folder, report)
    else:
        cat = load()
    for cand in (name, "homelab-" + name):
        if cand in cat.entries:
            return cat.entries[cand]
    pname = provider_name(name)
    return next((e for n, e in cat.entries.items() if provider_name(n) == pname), None)
