"""Is the GPU taken by someone else?  (the milabench queue, another server)

On the DGX Spark (GB10, unified memory) ``nvidia-smi`` reports no memory
use and often no compute apps, so the GPU alone cannot tell.  A launch is
refused when any of these holds:

* a PID listed in a ``*.pids`` file under ``hub.queue_pids`` (default
  ``/opt/milabench/runs/*.pids``: the homelab queue scripts) is alive;
* a process matches ``hub.busy_patterns`` (``milabench run``, ``vllm serve``,
  ``llama-server``, ``sglang``), other than ACAI's own server (*ignore_pids*);
* ``nvidia-smi`` lists a compute process not in *ignore_pids*.

``ACAI_HUB_GPU_GUARD=off`` disables the check (e.g. on a machine with
nothing else on its GPU).
"""

from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field

DEFAULT_QUEUE_PIDS = "/opt/milabench/runs/*.pids"
DEFAULT_PATTERNS = (r"milabench\s+(run|prepare)", r"vllm\s+serve", r"llama-server", r"sglang\.launch_server")


@dataclass
class GuardResult:
    busy: bool = False
    reasons: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"busy": self.busy, "reasons": self.reasons}


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _cmdline(pid: int) -> str:
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return f.read().replace(b"\0", b" ").decode(errors="replace").strip()
    except OSError:
        return ""


def _proc_pids() -> list[int]:
    try:
        return [int(d) for d in os.listdir("/proc") if d.isdigit()]
    except OSError:
        return []


def _nvidia_pids() -> list[int]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        out = subprocess.run([exe, "--query-compute-apps=pid", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [int(x) for x in re.findall(r"\d+", out)]


def _descendants(roots: set[int]) -> set[int]:
    """*roots* plus every process below them (a server's workers)."""
    parent: dict[int, int] = {}
    for pid in _proc_pids():
        try:
            with open(f"/proc/{pid}/stat", encoding="utf-8", errors="replace") as f:
                parent[pid] = int(f.read().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            continue
    out, todo = set(roots), list(roots)
    while todo:
        p = todo.pop()
        for child, pp in parent.items():
            if pp == p and child not in out:
                out.add(child)
                todo.append(child)
    return out


def gpu_busy(*, ignore_pids: set[int] | frozenset[int] = frozenset(),
             queue_pids: str | None = None, patterns: tuple[str, ...] | None = None,
             check_nvidia: bool = True) -> GuardResult:
    from acai.orchestrator.config import option

    res = GuardResult()
    if (option("hub.gpu_guard", str, "on") or "on").lower() in ("off", "0", "false", "no"):
        return res
    queue_pids = queue_pids if queue_pids is not None else (
        option("hub.queue_pids", str, DEFAULT_QUEUE_PIDS) or "")
    patterns = patterns if patterns is not None else DEFAULT_PATTERNS
    me = {os.getpid()}
    ignore = _descendants(set(ignore_pids)) | me if ignore_pids else me

    for path in sorted(glob.glob(queue_pids)) if queue_pids else []:
        try:
            with open(path, encoding="utf-8") as f:
                pids = [int(x) for x in re.findall(r"\d+", f.read())]
        except OSError:
            continue
        live = [p for p in pids if _alive(p)]
        if live:
            res.reasons.append(f"queue {os.path.basename(path)}: pid {', '.join(map(str, live))} running")

    regs = [re.compile(p) for p in patterns]
    for pid in _proc_pids():
        if pid in ignore:
            continue
        cmd = _cmdline(pid)
        if cmd and any(r.search(cmd) for r in regs):
            res.reasons.append(f"pid {pid}: {cmd[:120]}")

    if check_nvidia:
        others = [p for p in _nvidia_pids() if p not in ignore]
        if others:
            res.reasons.append(f"GPU compute processes: {', '.join(map(str, others))}")

    res.busy = bool(res.reasons)
    return res
