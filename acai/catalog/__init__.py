"""Homelab inference hub: a read-only catalog of the milabench homelab suite.

``milabench``  configs + latest report → catalog entries (read-only)
``activate``   entry → ACAI provider (dry run; saving is opt-in, never starts)
``guard``      is the GPU held by the benchmark queue or another server?
"""

from acai.catalog.activate import ActivationError, activation_plan, to_provider
from acai.catalog.guard import GuardResult, gpu_busy
from acai.catalog.milabench import Catalog, build_catalog, latest_report

__all__ = ["ActivationError", "Catalog", "GuardResult", "activation_plan", "build_catalog",
           "gpu_busy", "latest_report", "to_provider", "load"]

DEFAULT_MILABENCH = "/opt/work/benchdevenv/milabench"
DEFAULT_RUNS = "/opt/milabench/runs"

_cache: dict = {}


def _paths() -> tuple[str, str | None]:
    import os

    from acai.orchestrator.config import option

    root = option("hub.milabench.dir", str, DEFAULT_MILABENCH) or DEFAULT_MILABENCH
    config_dir = option("hub.milabench.config", str, "") or os.path.join(root, "config", "homelab")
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
