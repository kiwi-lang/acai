"""Machine profiles: default settings for a known kind of machine.

A profile (``acai/machines/<name>.yaml``) says which machines it is for (``match``) and the
settings that suit them (``config``, the same shape as ``acai.yaml``). At config load the
profile of the machine is merged *under* the workspace's ``acai.yaml``: a value set there wins,
the profile fills in the rest. So a third party with the same hardware gets the tuned agent,
sandbox and model-server settings without copying them.

Which profile:

* ``machine:`` in ``acai.yaml`` or env ``ACAI_MACHINE``: a profile name, ``auto`` (default:
  the first profile whose ``match`` fits this machine) or ``none`` (no profile);
* ``match`` keys (all must hold): ``gpu`` (a substring of an ``nvidia-smi`` GPU name),
  ``arch`` (``platform.machine()``), ``mem_gib_min`` / ``mem_gib_max`` (MemTotal).

``acai machine`` shows what was detected and the settings the profile brings.
"""

from __future__ import annotations

import functools
import glob
import os
import platform
import shutil
import subprocess
from typing import Any

PROFILE_DIR = os.path.dirname(os.path.abspath(__file__))


@functools.lru_cache(maxsize=1)
def facts() -> dict[str, Any]:
    """What the profiles match on: GPU names, CPU architecture, memory, product name."""
    gpus: list[str] = []
    exe = shutil.which("nvidia-smi")
    if exe:
        try:
            out = subprocess.run([exe, "--query-gpu=name", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=10).stdout
            gpus = [g.strip() for g in out.splitlines() if g.strip()]
        except (OSError, subprocess.SubprocessError):
            pass
    mem = 0
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    mem = int(line.split()[1]) * 1024
                    break
    except OSError:
        pass
    product = ""
    for path in ("/sys/class/dmi/id/product_name", "/proc/device-tree/model"):
        try:
            with open(path, "rb") as f:
                product = f.read().replace(b"\0", b"").decode(errors="replace").strip()
            if product:
                break
        except OSError:
            continue
    return {"gpus": gpus, "arch": platform.machine(), "mem_gib": round(mem / 2**30, 1),
            "cpus": os.cpu_count() or 0, "product": product}


def profiles(directory: str = PROFILE_DIR) -> list[dict[str, Any]]:
    import yaml

    out = []
    for path in sorted(glob.glob(os.path.join(directory, "*.yaml"))):
        with open(path, encoding="utf-8") as f:
            prof = yaml.safe_load(f) or {}
        prof.setdefault("name", os.path.splitext(os.path.basename(path))[0])
        prof.setdefault("match", {})
        prof.setdefault("config", {})
        prof["path"] = path
        out.append(prof)
    return out


def matches(match: dict[str, Any], f: dict[str, Any]) -> bool:
    if not match:
        return False
    gpu = match.get("gpu")
    if gpu and not any(str(gpu).lower() in g.lower() for g in f.get("gpus", [])):
        return False
    arch = match.get("arch")
    if arch and str(arch).lower() != str(f.get("arch", "")).lower():
        return False
    mem = float(f.get("mem_gib") or 0)
    if "mem_gib_min" in match and mem < float(match["mem_gib_min"]):
        return False
    if "mem_gib_max" in match and mem > float(match["mem_gib_max"]):
        return False
    return True


def select(choice: str | None = None, f: dict[str, Any] | None = None,
           directory: str = PROFILE_DIR) -> dict[str, Any] | None:
    """The profile for *choice* (a name, ``auto`` or ``none``; default: env ``ACAI_MACHINE``,
    else ``auto``), or None."""
    choice = (choice or os.environ.get("ACAI_MACHINE") or "auto").strip().lower()
    if choice in ("none", "off", "0", "false", "no"):
        return None
    profs = profiles(directory)
    if choice != "auto":
        found = next((p for p in profs if p["name"].lower() == choice), None)
        if found is None:
            raise ValueError(f"unknown machine profile {choice!r} "
                             f"(have: {', '.join(p['name'] for p in profs) or 'none'})")
        return found
    f = facts() if f is None else f
    return next((p for p in profs if matches(p["match"], f)), None)


def merge_under(profile_config: dict, config: dict) -> dict:
    """*config* with *profile_config* filling in what it does not set (dicts merged deeply)."""
    out = dict(profile_config)
    for k, v in config.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge_under(out[k], v)
        else:
            out[k] = v
    return out
