"""Where the machine's memory goes, in one sample (for the Run health page).

On the DGX Spark (GB10, unified memory) the GPU allocates from system RAM, and those allocations
are charged to no cgroup. So a sample splits ``used`` (MemTotal - MemAvailable) into:

* ``sandboxes``: the running ``acai-sandbox-*`` containers (their cgroups);
* ``acai``: this process's cgroup (acai.service, with the hub's servers it started);
* ``llm_host``: the host side of the other model servers (vLLM, llama.cpp, SGLang processes);
* ``other``: everything else charged to a cgroup (editors, sessions, desktop);
* ``gpu``: the rest, charged to no cgroup: GPU allocations (the model weights and KV cache)
  and kernel memory outside cgroups.

A cgroup's charge is its ``anon + shmem + kernel`` from ``memory.stat`` (page cache left out, as
MemAvailable counts it as free). Limits ride along: the memwatch floor (``used`` above
``total - min_available`` kills the model server) and the sandboxes' worst case (slots x
their memory limit).
"""

from __future__ import annotations

import os
import re
import subprocess

GIB = 2**30
ROOT = "/sys/fs/cgroup"
SERVER_PATTERNS = re.compile(r"vllm\s+serve|VLLM::|llama-server|sglang\.launch_server")


def meminfo(path: str = "/proc/meminfo") -> dict[str, int]:
    out: dict[str, int] = {}
    with open(path) as f:
        for line in f:
            key, value = line.split(":", 1)
            out[key] = int(value.split()[0]) * 1024
    return out


def charged(cgroup_dir: str) -> int:
    """anon + shmem + kernel bytes of a cgroup (0 if unreadable)."""
    try:
        with open(os.path.join(cgroup_dir, "memory.stat")) as f:
            stat = dict(line.split() for line in f if line.strip())
    except (OSError, ValueError):
        return 0
    kernel = int(stat["kernel"]) if "kernel" in stat else (
        int(stat.get("slab", 0)) + int(stat.get("kernel_stack", 0)) + int(stat.get("pagetables", 0)))
    return int(stat.get("anon", 0)) + int(stat.get("shmem", 0)) + kernel


def cgroup_of(pid: int | str = "self", root: str = ROOT) -> str:
    try:
        with open(f"/proc/{pid}/cgroup") as f:
            for line in f:
                if line.startswith("0::"):
                    return os.path.normpath(root + line[3:].strip())
    except OSError:
        pass
    return ""


def psi_full(path: str = "/proc/pressure/memory") -> float | None:
    try:
        with open(path) as f:
            for line in f:
                if line.startswith("full"):
                    return float(dict(kv.split("=") for kv in line.split()[1:])["avg10"])
    except (OSError, KeyError, ValueError):
        pass
    return None


def sandbox_cgroups(runtime: str = "podman", root: str = ROOT) -> list[str]:
    """The cgroup folders of the running ``acai-sandbox-*`` containers."""
    try:
        ids = subprocess.run(
            [runtime, "ps", "--no-trunc", "--filter", "name=acai-sandbox-", "--format", "{{.ID}}"],
            capture_output=True, text=True, timeout=20).stdout.split()
    except (OSError, subprocess.SubprocessError):
        return []
    if not ids:
        return []
    found: list[str] = []
    want = set(ids)
    for base in (os.path.join(root, "user.slice"), os.path.join(root, "system.slice"),
                 os.path.join(root, "machine.slice")):
        for folder, dirs, _ in os.walk(base):
            name = os.path.basename(folder)
            cid = name.removeprefix("libpod-").removesuffix(".scope")
            if cid in want:
                found.append(folder)
                want.discard(cid)
                dirs.clear()
            if not want:
                return found
    return found


def server_cgroups(skip: set[str]) -> set[str]:
    """Cgroups of model-server processes, other than those in *skip*."""
    out: set[str] = set()
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/cmdline", "rb") as f:
                cmd = f.read().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        if SERVER_PATTERNS.search(cmd):
            cg = cgroup_of(d)
            if cg and cg not in skip:
                out.add(cg)
    return out


def _nested(dirs: list[str] | set[str]) -> list[str]:
    """*dirs* without the ones inside another of them (no double counting)."""
    s = sorted(set(dirs))
    return [d for d in s if not any(d != o and d.startswith(o + "/") for o in s)]


def parse_size(text: str) -> int:
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([kKmMgGtT]?)i?[bB]?\s*", str(text or ""))
    if not m:
        return 0
    mult = {"": 1, "k": 2**10, "m": 2**20, "g": 2**30, "t": 2**40}[m.group(2).lower()]
    return int(float(m.group(1)) * mult)


# -- CPU ------------------------------------------------------------------
#: the previous reading, to turn counters into a rate: (time, host busy jiffies, host total
#: jiffies, {sandbox cgroup: usage_usec})
_cpu_prev: dict = {}


def host_cpu_jiffies(path: str = "/proc/stat") -> tuple[int, int]:
    """(busy, total) jiffies over all cores since boot (busy = total - idle - iowait)."""
    try:
        with open(path) as f:
            parts = f.readline().split()
    except OSError:
        return 0, 0
    vals = [int(x) for x in parts[1:9]]  # user nice system idle iowait irq softirq steal
    total = sum(vals)
    return total - vals[3] - vals[4], total


def cgroup_cpu_usec(cgroup_dir: str) -> int | None:
    try:
        with open(os.path.join(cgroup_dir, "cpu.stat")) as f:
            for line in f:
                if line.startswith("usage_usec "):
                    return int(line.split()[1])
    except (OSError, ValueError):
        pass
    return None


def cpu_sample(sandbox_dirs: list[str], now: float | None = None) -> dict[str, float | None]:
    """CPU use since the previous call, in % of all cores: ``cpu_all`` (the whole host) and
    ``cpu_sandboxes`` (the sandbox containers: what the agents' tool calls run), plus
    ``cpu_cores``. None on the first call (no interval yet)."""
    import time as _time

    now = _time.time() if now is None else now
    busy, total = host_cpu_jiffies()
    usage = {d: u for d in _nested(sandbox_dirs) if (u := cgroup_cpu_usec(d)) is not None}
    cores = os.cpu_count() or 1
    prev = dict(_cpu_prev)
    _cpu_prev.clear()
    _cpu_prev.update(t=now, busy=busy, total=total, usage=usage)
    out: dict[str, float | None] = {"cpu_all": None, "cpu_sandboxes": None, "cpu_cores": cores}
    if not prev or now <= prev["t"] or total <= prev["total"]:
        return out
    out["cpu_all"] = round(100.0 * (busy - prev["busy"]) / (total - prev["total"]), 1)
    # a sandbox started since the last sample counts from its start
    used_usec = sum(u - prev["usage"].get(d, 0) for d, u in usage.items()
                    if u >= prev["usage"].get(d, 0))
    out["cpu_sandboxes"] = round(min(100.0, 100.0 * used_usec / 1e6 / (now - prev["t"]) / cores), 1)
    return out


def sample(*, runtime: str = "podman", sandbox_slots: int = 0, sandbox_limit: int = 0,
           min_available: int = 8 * GIB, root: str = ROOT) -> dict[str, float]:
    """One breakdown, in GiB."""
    info = meminfo()
    total, available = info.get("MemTotal", 0), info.get("MemAvailable", 0)
    used = total - available
    root_charged = charged(root)

    sb_dirs = sandbox_cgroups(runtime, root)
    me = cgroup_of("self", root)
    sandboxes = sum(charged(d) for d in _nested(sb_dirs))
    acai = charged(me) if me and me != root else 0
    skip = {me, *sb_dirs}
    llm_host = sum(charged(d) for d in _nested(server_cgroups(skip))
                   if not (me and d.startswith(me + "/")))
    other = max(0, root_charged - sandboxes - acai - llm_host)
    gpu = max(0, used - root_charged)
    g = lambda b: round(b / GIB, 2)   # noqa: E731
    return {
        "total": g(total), "used": g(used), "available": g(available),
        "cached": g(info.get("Cached", 0)),
        "swap_used": g(info.get("SwapTotal", 0) - info.get("SwapFree", 0)),
        "psi_full": psi_full(),
        "gpu": g(gpu), "llm_host": g(llm_host), "acai": g(acai), "sandboxes": g(sandboxes),
        "sandbox_count": len(sb_dirs), "other": g(other),
        "floor": g(total - min_available),
        "sandbox_cap": g(sandbox_slots * sandbox_limit),
        **cpu_sample(sb_dirs),
    }
