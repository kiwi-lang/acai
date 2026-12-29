"""memwatch: kill ACAI's own model server before it takes the machine down.

On unified-memory machines (DGX Spark / GB10) the GPU allocates from system RAM. A server that
overcommits does not get a CUDA out-of-memory error. It pushes the machine into swap and reclaim
until it freezes, and the kernel's OOM killer acts too late or not at all. This is the ACAI side
of milabench's ``benchmate.memguard`` (same triggers and defaults, stdlib only, not imported:
ACAI does not import milabench). It guards one server, the one ``acai serve`` started. When a
trigger fires, it calls ``on_trip(reason)`` once, which SIGKILLs the server and its container.

Triggers, checked every *interval* seconds:

* ``MemAvailable`` below *min_available_gb* (default :data:`MIN_AVAILABLE_GB`, 4 GiB since
  2026-12-29, was 8; milabench's memguard kills at 6, so while a benchmark runs it fires first);
* memory pressure: the "full" share of ``/proc/pressure/memory`` over 10 s above *psi_full* %
  (every task stalled on memory: what comes before a freeze), unless a cgroup at its own
  ``memory.max`` explains it (a sandbox thrashing at its cap stalls only itself: a warning);
* the NVIDIA driver logging an Xid (always), or ``NV_ERR_NO_MEMORY`` / ``Out of memory`` while
  ``MemAvailable`` is below *driver_oom_gb* (32 GiB: above it, a warning only, as in memguard).
  Read from ``journalctl -k -f``.

Page cache: the GB10 driver cannot reclaim the page cache for its own allocations, so after a
load the model files' cached pages count as "available" while the GPU cannot get them. When
``MemFree`` drops below *min_free_gb*, the cached pages of *evict_paths* (the model's folder)
are dropped (``posix_fadvise(DONTNEED)``, no root needed), at most every 15 s.

Every event is a JSON line in *log_path* and goes to the module logger.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import re
import shutil
import subprocess
import threading
import time
from typing import Callable

log = logging.getLogger(__name__)

GIB = 2**30
#: memwatch kills its server when MemAvailable drops below this (GiB); ``memwatch.min_available_gb``
#: in acai.yaml or the machine profile overrides it (see :func:`min_available_gb`)
MIN_AVAILABLE_GB = 4.0


def min_available_gb() -> float:
    from acai.orchestrator.config import option

    return float(option("memwatch.min_available_gb", float, MIN_AVAILABLE_GB) or MIN_AVAILABLE_GB)
DRIVER_OOM = re.compile(r"NVRM:.*(NV_ERR_NO_MEMORY|Out of memory)")
XID = re.compile(r"NVRM: Xid")


def meminfo(path: str = "/proc/meminfo") -> dict[str, int]:
    out: dict[str, int] = {}
    with open(path) as f:
        for line in f:
            key, value = line.split(":", 1)
            out[key] = int(value.split()[0]) * 1024
    return out


def psi_full_avg10(path: str = "/proc/pressure/memory") -> float | None:
    try:
        with open(path) as f:
            for line in f:
                if line.startswith("full"):
                    return float(dict(kv.split("=") for kv in line.split()[1:])["avg10"])
    except (OSError, KeyError, ValueError):
        return None
    return None


def confined_pressure(host_psi: float, root: str = "/sys/fs/cgroup", near_limit: float = 0.95,
                      max_cgroups: int = 2000) -> str | None:
    """The cgroup that explains *host_psi*, if the stall is confined to it: a cgroup with its own
    ``memory.max``, at that limit, whose ``full`` avg10 is at least half the host's. Such a cgroup
    (a sandbox container thrashing at its 12 GiB cap) shows up in ``/proc/pressure/memory`` while
    the rest of the machine has memory to spare; killing the model server would not help it."""
    seen = 0
    for folder, dirs, _ in os.walk(root):
        seen += 1
        if seen > max_cgroups:
            return None
        try:
            with open(os.path.join(folder, "memory.max")) as f:
                limit = f.read().strip()
            if limit == "max":
                continue
            with open(os.path.join(folder, "memory.current")) as f:
                current = int(f.read())
            if current < near_limit * int(limit):
                continue
            psi = psi_full_avg10(os.path.join(folder, "memory.pressure"))
        except (OSError, ValueError):
            continue
        if psi is not None and psi >= 0.5 * host_psi:
            dirs.clear()
            return folder
    return None


def evict_page_cache(paths: list[str]) -> int:
    """``posix_fadvise(DONTNEED)`` on every file below *paths* (symlinks followed once, as the HF
    cache's snapshots point at its blobs); returns the bytes advised."""
    advised, seen = 0, set()
    for root in paths:
        for folder, _, files in os.walk(root):
            for name in files:
                path = os.path.realpath(os.path.join(folder, name))
                if path in seen:
                    continue
                seen.add(path)
                try:
                    fd = os.open(path, os.O_RDONLY)
                except OSError:
                    continue
                try:
                    advised += os.fstat(fd).st_size
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass
                finally:
                    os.close(fd)
    return advised


class KernelLog:
    """New kernel log lines, read in a thread from ``journalctl -k -f``."""

    def __init__(self):
        self.lines: queue.Queue[str] = queue.Queue()
        self.proc = None
        if shutil.which("journalctl") is None:
            return
        try:
            self.proc = subprocess.Popen(["journalctl", "-k", "-f", "-n", "0", "-o", "cat"],
                                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except OSError:
            self.proc = None
            return
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            self.lines.put(line.rstrip())

    def alarms(self) -> list[str]:
        out = []
        while True:
            try:
                line = self.lines.get_nowait()
            except queue.Empty:
                return out
            if DRIVER_OOM.search(line) or XID.search(line):
                out.append(line)

    def close(self):
        if self.proc is not None:
            self.proc.terminate()


class MemWatch:
    """Watches the machine's memory in a thread and calls *on_trip(reason)* once."""

    def __init__(self, on_trip: Callable[[str], None], *, min_available_gb: float = MIN_AVAILABLE_GB,
                 psi_full: float = 20.0, driver_oom_gb: float = 32.0, min_free_gb: float | None = None,
                 evict_paths: list[str] | None = None, interval: float = 0.5, kernel_log: bool = True,
                 log_path: str | None = None, meminfo_fn=meminfo, psi_fn=psi_full_avg10,
                 confined_fn=confined_pressure):
        self.on_trip = on_trip
        self.min_available_gb = min_available_gb
        self.psi_full = psi_full
        self.driver_oom_gb = driver_oom_gb
        self.evict_paths = [p for p in (evict_paths or []) if p and os.path.isdir(p)]
        self.interval = interval
        self.kernel_log = kernel_log
        self.log_path = log_path
        self._meminfo = meminfo_fn
        self._psi = psi_fn
        self._confined = confined_fn
        self._last_confined = 0.0
        self._confined_seen = -1e9
        total = self._meminfo().get("MemTotal", 0) / GIB
        self.min_free_gb = min_free_gb if min_free_gb is not None else max(8.0, 0.07 * total)
        self.total_gb = total
        self.reason: str | None = None
        self.peak_used_gb = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._kernel: KernelLog | None = None
        self._last_evict = 0.0
        self._evict_every = 15.0

    # -- events -----------------------------------------------------------

    def event(self, kind: str, **fields) -> None:
        rec = {"time": time.time(), "event": kind, **fields}
        (log.warning if kind in ("trip", "warning") else log.info)("memwatch %s", json.dumps(rec))
        if self.log_path:
            try:
                with open(self.log_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
            except OSError:
                pass

    # -- checks -----------------------------------------------------------

    def check(self, driver_lines: list[str] | None = None) -> str | None:
        """One round: evict the page cache if needed, then the trip reason (or None)."""
        info = self._meminfo()
        free = info.get("MemFree", 0) / GIB
        if self.evict_paths and free < self.min_free_gb and time.time() - self._last_evict > self._evict_every:
            cached = info.get("Cached", 0) / GIB
            evict_page_cache(self.evict_paths)
            self._last_evict = time.time()
            info = self._meminfo()
            after = info.get("MemFree", 0) / GIB
            # nothing left to drop (the model's pages are mapped, the rest is someone else's): back off
            self._evict_every = 15 if after - free >= 1 else 300
            self.event("evict", free_gb=round(free, 2), cached_gb=round(cached, 2),
                       free_after_gb=round(after, 2))
        available = info.get("MemAvailable", 0) / GIB
        self.peak_used_gb = max(self.peak_used_gb, info.get("MemTotal", 0) / GIB - available)
        driver = list(driver_lines or [])
        if driver and available >= self.driver_oom_gb and not any(XID.search(d) for d in driver):
            self.event("warning", message=f"NVIDIA driver: {driver[0][:200]}", count=len(driver),
                       available_gb=round(available, 2),
                       action=f"none: MemAvailable >= {self.driver_oom_gb:g} GiB")
            driver = []
        if driver:
            return f"NVIDIA driver: {driver[0][:200]}"
        if available < self.min_available_gb:
            return f"MemAvailable {available:.1f} GiB < {self.min_available_gb:.1f} GiB"
        psi = self._psi()
        if psi is not None and psi > self.psi_full:
            confined = self._confined(psi)
            if confined is not None:
                self._confined_seen = time.time()
            elif time.time() - self._confined_seen < 60:
                # avg10 lags: when the cgroup that explained it is gone (killed), it still reads high
                # for a while
                confined = "(gone: avg10 still decaying)"
            else:
                return f"memory pressure full avg10 {psi:.0f}% > {self.psi_full:.0f}%"
            if time.time() - self._last_confined > 300:
                self._last_confined = time.time()
                self.event("warning", message=f"memory pressure {psi:.0f}% comes from a cgroup at its own limit",
                           cgroup=confined, available_gb=round(available, 2), action="none")
        return None

    # -- thread -----------------------------------------------------------

    def start(self) -> "MemWatch":
        if self.kernel_log:
            self._kernel = KernelLog()
            if self._kernel.proc is None:
                self.event("warning", message="kernel log unavailable (journalctl): driver errors are not watched")
        self.event("start", min_available_gb=self.min_available_gb, psi_full=self.psi_full,
                   driver_oom_gb=self.driver_oom_gb, min_free_gb=round(self.min_free_gb, 1),
                   evict_paths=self.evict_paths, mem_total_gb=round(self.total_gb, 1))
        self._thread = threading.Thread(target=self._run, name="memwatch", daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                reason = self.check(self._kernel.alarms() if self._kernel else None)
            except OSError as exc:
                reason = None
                log.debug("memwatch: %s", exc)
            if reason:
                self.reason = reason
                info = self._meminfo()
                self.event("trip", reason=reason,
                           available_gb=round(info.get("MemAvailable", 0) / GIB, 2),
                           swap_used_gb=round((info.get("SwapTotal", 0) - info.get("SwapFree", 0)) / GIB, 2))
                try:
                    self.on_trip(reason)
                finally:
                    self._stop.set()
                break
            self._stop.wait(self.interval)
        if self._kernel is not None:
            self._kernel.close()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=5)
        self.event("stop", peak_used_gb=round(self.peak_used_gb, 1), reason=self.reason)
