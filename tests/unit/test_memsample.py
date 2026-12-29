"""Memory breakdown sampler and its Run health report."""

import time

from acai.utils import memsample, run_health


def _cg(path, anon, shmem=0, kernel=0):
    path.mkdir(parents=True, exist_ok=True)
    (path / "memory.stat").write_text(f"anon {anon}\nfile 999\nshmem {shmem}\nkernel {kernel}\n")


def test_charged_and_nesting(tmp_path):
    _cg(tmp_path / "a", 100, 10, 5)
    assert memsample.charged(str(tmp_path / "a")) == 115
    assert memsample.charged(str(tmp_path / "missing")) == 0
    assert memsample._nested(["/x/a", "/x/a/b", "/x/c"]) == ["/x/a", "/x/c"]


def test_parse_size():
    assert memsample.parse_size("12G") == 12 * 2**30
    assert memsample.parse_size("512m") == 512 * 2**20
    assert memsample.parse_size("") == 0


def test_sample_parts_add_up_to_used(monkeypatch, tmp_path):
    G = 2**30
    _cg(tmp_path, 30 * G)                                   # root: all charged memory
    _cg(tmp_path / "user.slice" / "sb1", 10 * G)
    _cg(tmp_path / "system.slice" / "acai.service", 2 * G)
    monkeypatch.setattr(memsample, "meminfo", lambda: {"MemTotal": 120 * G, "MemAvailable": 30 * G,
                                                       "Cached": 5 * G, "SwapTotal": 0, "SwapFree": 0})
    monkeypatch.setattr(memsample, "sandbox_cgroups", lambda rt, root: [str(tmp_path / "user.slice" / "sb1")])
    monkeypatch.setattr(memsample, "cgroup_of", lambda pid="self", root=None: str(tmp_path / "system.slice" / "acai.service"))
    monkeypatch.setattr(memsample, "server_cgroups", lambda skip: set())
    s = memsample.sample(sandbox_slots=2, sandbox_limit=12 * G, root=str(tmp_path))
    assert s["used"] == 90 and s["gpu"] == 60 and s["sandboxes"] == 10 and s["acai"] == 2 and s["other"] == 18
    assert s["gpu"] + s["llm_host"] + s["sandboxes"] + s["acai"] + s["other"] == s["used"]
    assert s["floor"] == 112 and s["sandbox_cap"] == 24 and s["sandbox_count"] == 1


def test_memory_report_keeps_peaks(tmp_path):
    run_health.configure(str(tmp_path))
    now = time.time()
    start = (now - 120) // 60 * 60 + 1   # three samples inside one 60 s bucket, whatever the clock
    base = {c: 1.0 for c in run_health._MEM_COLS}
    for i, used in enumerate([50, 80, 60]):
        run_health.record_memory({**base, "used": used}, ts=start + i)   # one bucket
    mem = run_health.report(hours=1)["memory"]
    assert [s["used"] for s in mem["samples"]] == [80]
    assert mem["peak"]["used"] == 80 and mem["latest"]["used"] == 60


def test_kv_series_keeps_peaks():
    rows = [{"ts": 1000.0 + i, "kv_usage": u, "kv_tokens": 100, "running": i, "waiting": 0}
            for i, u in enumerate([0.1, 0.4, 0.2])] + [{"ts": 5000.0, "kv_usage": None, "kv_tokens": 0,
                                                          "running": 0, "waiting": 0}]
    out = run_health._kv_series(rows, since=0, now=3600)
    assert [(p["usage"], p["running"]) for p in out] == [(0.4, 1)]


def test_cpu_sample_rates(monkeypatch):
    memsample._cpu_prev.clear()
    jiffies = iter([(1000, 4000), (2000, 6000)])          # busy, total
    usage = iter([{"/sb/a": 10_000_000}, {"/sb/a": 40_000_000, "/sb/b": 5_000_000}])
    monkeypatch.setattr(memsample, "host_cpu_jiffies", lambda: next(jiffies))
    cur: dict = {}
    monkeypatch.setattr(memsample, "cgroup_cpu_usec", lambda d: cur.get(d))
    monkeypatch.setattr(memsample.os, "cpu_count", lambda: 20)
    cur.update(next(usage))
    first = memsample.cpu_sample(["/sb/a"], now=100.0)
    assert first["cpu_all"] is None and first["cpu_cores"] == 20
    cur.clear(); cur.update(next(usage))
    s = memsample.cpu_sample(["/sb/a", "/sb/b"], now=110.0)
    assert s["cpu_all"] == 50.0                            # 1000 busy of 2000 jiffies
    # 30 s of a's CPU + 5 s of the new b over 10 s on 20 cores = 3.5 cores = 17.5 %
    assert s["cpu_sandboxes"] == 17.5


def test_memory_report_averages_cpu(tmp_path):
    run_health.configure(str(tmp_path))
    now = time.time()
    start = (now - 120) // 60 * 60 + 1
    base = {c: 1.0 for c in run_health._MEM_COLS}
    for i, (used, cpu) in enumerate([(50, 10.0), (80, 20.0), (60, None)]):
        run_health.record_memory({**base, "used": used, "cpu_all": cpu, "cpu_sandboxes": cpu},
                                 ts=start + i)
    mem = run_health.report(hours=1)["memory"]
    assert len(mem["samples"]) == 1
    assert mem["samples"][0]["used"] == 80 and mem["samples"][0]["cpu_all"] == 15.0
