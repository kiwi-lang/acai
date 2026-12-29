"""Run health: what goes wrong in agent runs, recorded as it happens.

``tool_stats`` folds a run in when it finishes, so a run killed by a restart
is never counted, and it does not see the loop guard or the sandboxes.  This
module writes events the moment they happen, into the same SQLite file
(``{audit_dir}/tool_stats.db``):

* ``health_events`` — one row per event: ``tool_error``, ``loop_repeat`` (the
  2nd identical call with the same result), ``loop_block`` (a repeat the loop
  guard refused), ``loop_cap`` (refused after ``max_same`` runs of one call),
  ``loop_stop`` (the guard stopped the run), ``limit`` (the tool-round cap),
  ``context_overflow``, ``run_error``, ``sandbox_evict``, ``run_released``
  (a restart took the run away), ``give_up`` and ``split`` (tracker).
* ``live_runs`` / ``live_tools`` — calls and errors per run and per tool,
  updated on every tool result; a run still ``running`` when the server
  starts again is marked ``interrupted``.  ``live_runs`` also sums the run's
  LLM calls (:func:`llm_call`): prompt tokens, the tokens the prefix cache
  served (``cached_tokens``, when the server says), the prompt prefix the call
  shared with the run's previous call (``reused_tokens``: what a cache could
  have served) and the size of its last prompt (``context_tokens``).
* ``llm_hourly`` — the same LLM sums per hour and project.
* ``server_samples`` — the inference servers' own counters (vLLM
  ``/metrics``: prefix cache queries / hits, prompt and generated tokens,
  preemptions, KV cache use and size), sampled by :class:`ServerSampler`.

:func:`report` aggregates them for ``GET /run-health`` (the Run health page).
Recording never raises: a broken database must not break a run.
"""

from __future__ import annotations

import logging
import os
import re
import sqlite3
import threading
import time
from typing import Any

log = logging.getLogger(__name__)

DB_NAME = "tool_stats.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS health_events (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    ts       REAL,
    kind     TEXT,
    run_id   TEXT,
    project  TEXT,
    task_id  TEXT,
    agent    TEXT,
    tool     TEXT,
    detail   TEXT
);
CREATE INDEX IF NOT EXISTS health_events_ts ON health_events(ts);
CREATE TABLE IF NOT EXISTS live_runs (
    run_id      TEXT PRIMARY KEY,
    started_at  REAL,
    last_at     REAL,
    endpoint    TEXT,
    project     TEXT,
    task_id     TEXT,
    agent       TEXT,
    calls       INTEGER DEFAULT 0,
    errors      INTEGER DEFAULT 0,
    status      TEXT
);
CREATE INDEX IF NOT EXISTS live_runs_last ON live_runs(last_at);
CREATE TABLE IF NOT EXISTS llm_hourly (
    hour     INTEGER,
    project  TEXT,
    calls    INTEGER DEFAULT 0,
    prompt   INTEGER DEFAULT 0,
    cached   INTEGER DEFAULT 0,
    known    INTEGER DEFAULT 0,
    reused   INTEGER DEFAULT 0,
    output   INTEGER DEFAULT 0,
    PRIMARY KEY (hour, project)
);
CREATE TABLE IF NOT EXISTS server_samples (
    ts          REAL,
    endpoint    TEXT,
    model       TEXT,
    queries     REAL,
    hits        REAL,
    prompt      REAL,
    generated   REAL,
    preemptions REAL,
    requests    REAL,
    running     REAL,
    waiting     REAL,
    kv_usage    REAL,
    kv_tokens   REAL
);
CREATE INDEX IF NOT EXISTS server_samples_ts ON server_samples(ts);
CREATE TABLE IF NOT EXISTS live_tools (
    run_id  TEXT,
    tool    TEXT,
    calls   INTEGER DEFAULT 0,
    errors  INTEGER DEFAULT 0,
    last_at REAL,
    PRIMARY KEY (run_id, tool)
);
"""

#: event kinds, in the order the page shows them
KINDS = ("tool_error", "loop_repeat", "loop_block", "loop_cap", "loop_stop", "limit",
         "context_overflow", "run_error", "sandbox_evict", "run_released", "give_up", "split")

#: LLM columns of ``live_runs`` (added to an older database)
_LLM_COLS = ("llm_calls", "prompt_tokens", "cached_tokens", "cached_known", "reused_tokens",
             "output_tokens", "context_tokens")

_lock = threading.Lock()
_dir = ""
_ready: set[str] = set()


def configure(audit_dir: str, *, server_start: bool = False) -> None:
    """Where the database lives.  At server start, runs left ``running`` by
    the last process are marked ``interrupted``."""
    global _dir
    _dir = audit_dir or _dir
    if server_start and _dir:
        try:
            with _conn() as conn:
                conn.execute("UPDATE live_runs SET status = 'interrupted' "
                             "WHERE status = 'running'")
        except Exception:
            log.warning("run_health: could not mark interrupted runs", exc_info=True)


def _path() -> str:
    return os.path.join(_dir, DB_NAME) if _dir else ""


class _conn:
    """A short-lived connection under the module lock (one writer per process)."""

    def __enter__(self) -> sqlite3.Connection:
        path = _path()
        if not path:
            raise RuntimeError("run_health is not configured")
        _lock.acquire()
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            self.c = sqlite3.connect(path, timeout=10)
            if path not in _ready:
                self.c.executescript(_SCHEMA)
                have = {r[1] for r in self.c.execute("PRAGMA table_info(live_runs)")}
                for col in _LLM_COLS:
                    if col not in have:
                        self.c.execute(f"ALTER TABLE live_runs ADD COLUMN {col} INTEGER DEFAULT 0")
                _ready.add(path)
        except Exception:
            _lock.release()
            raise
        return self.c

    def __exit__(self, exc_type, *_a) -> None:
        try:
            if exc_type is None:
                self.c.commit()
            self.c.close()
        finally:
            _lock.release()


def record(kind: str, *, run_id: str = "", project: str = "", task_id: str = "",
           agent: str = "", tool: str = "", detail: str = "") -> None:
    """One event (never raises; a no-op until :func:`configure`)."""
    if not _dir:
        return
    try:
        with _conn() as conn:
            if task_id and len(task_id) < 12:
                # a short id (a clone path names task-<id8>): the ticket's full id
                row = conn.execute("SELECT task_id, project FROM live_runs WHERE task_id LIKE ? "
                                   "ORDER BY last_at DESC LIMIT 1", (task_id + "%",)).fetchone()
                if row:
                    task_id, project = row[0], project or row[1]
            conn.execute(
                "INSERT INTO health_events (ts, kind, run_id, project, task_id, agent, tool, "
                "detail) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (time.time(), kind, run_id, project or "", task_id or "", agent or "",
                 tool or "", (detail or "")[:600]))
    except Exception:
        log.debug("run_health: record %s failed", kind, exc_info=True)


def tool_result(run: dict[str, Any], tool: str, failed: bool) -> None:
    """Count one tool result of a run (*run*: run_id, endpoint, project, task_id, agent)."""
    if not _dir or not run.get("run_id"):
        return
    now = time.time()
    err = 1 if failed else 0
    try:
        with _conn() as conn:
            conn.execute(
                "INSERT INTO live_runs (run_id, started_at, last_at, endpoint, project, task_id, "
                "agent, calls, errors, status) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, 'running') "
                "ON CONFLICT(run_id) DO UPDATE SET last_at = excluded.last_at, "
                "calls = calls + 1, errors = errors + excluded.errors, status = 'running', "
                "agent = CASE WHEN excluded.agent != '' THEN excluded.agent ELSE agent END",
                (run["run_id"], run.get("started_at") or now, now, run.get("endpoint", ""),
                 run.get("project", ""), run.get("task_id", ""), run.get("agent", ""), err))
            conn.execute(
                "INSERT INTO live_tools (run_id, tool, calls, errors, last_at) "
                "VALUES (?, ?, 1, ?, ?) ON CONFLICT(run_id, tool) DO UPDATE SET "
                "calls = calls + 1, errors = errors + excluded.errors, last_at = excluded.last_at",
                (run["run_id"], tool, err, now))
    except Exception:
        log.debug("run_health: tool result failed", exc_info=True)


def llm_call(run: dict[str, Any], *, prompt: int, cached: int | None, reused: int,
             output: int) -> None:
    """Count one LLM call of a run: *prompt* tokens, of which *cached* came from
    the server's prefix cache (``None``: the server did not say) and *reused*
    were a prefix of the run's previous prompt; *output* tokens generated."""
    if not _dir or not run.get("run_id"):
        return
    now = time.time()
    known = 0 if cached is None else 1
    cached = int(cached or 0)
    try:
        with _conn() as conn:
            conn.execute(
                "INSERT INTO live_runs (run_id, started_at, last_at, endpoint, project, task_id, "
                "agent, status, llm_calls, prompt_tokens, cached_tokens, cached_known, "
                "reused_tokens, output_tokens, context_tokens) VALUES "
                "(?, ?, ?, ?, ?, ?, ?, 'running', 1, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(run_id) DO UPDATE SET last_at = excluded.last_at, "
                "status = 'running', llm_calls = llm_calls + 1, "
                "prompt_tokens = prompt_tokens + excluded.prompt_tokens, "
                "cached_tokens = cached_tokens + excluded.cached_tokens, "
                "cached_known = cached_known + excluded.cached_known, "
                "reused_tokens = reused_tokens + excluded.reused_tokens, "
                "output_tokens = output_tokens + excluded.output_tokens, "
                "context_tokens = excluded.context_tokens",
                (run["run_id"], run.get("started_at") or now, now, run.get("endpoint", ""),
                 run.get("project", ""), run.get("task_id", ""), run.get("agent", ""),
                 prompt, cached, known, reused, output, prompt))
            conn.execute(
                "INSERT INTO llm_hourly (hour, project, calls, prompt, cached, known, reused, "
                "output) VALUES (?, ?, 1, ?, ?, ?, ?, ?) ON CONFLICT(hour, project) DO UPDATE "
                "SET calls = calls + 1, prompt = prompt + excluded.prompt, "
                "cached = cached + excluded.cached, known = known + excluded.known, "
                "reused = reused + excluded.reused, output = output + excluded.output",
                (int(now // 3600), run.get("project", ""), prompt, cached, known, reused,
                 output))
    except Exception:
        log.debug("run_health: llm call failed", exc_info=True)


# ---------------------------------------------------------------------------
# Inference server counters
# ---------------------------------------------------------------------------

#: vLLM metric -> server_samples column (counters, except running..kv_usage)
_VLLM_METRICS = {
    "vllm:prefix_cache_queries_total": "queries",
    "vllm:prefix_cache_hits_total": "hits",
    "vllm:prompt_tokens_total": "prompt",
    "vllm:generation_tokens_total": "generated",
    "vllm:num_preemptions_total": "preemptions",
    "vllm:request_success_total": "requests",
    "vllm:num_requests_running": "running",
    "vllm:num_requests_waiting": "waiting",
    "vllm:kv_cache_usage_perc": "kv_usage",
}
_METRIC_RE = re.compile(r"^([A-Za-z_:][\w:]*)(?:\{(.*)\})?\s+(\S+)")
_SAMPLE_COLS = ("queries", "hits", "prompt", "generated", "preemptions", "requests",
                "running", "waiting", "kv_usage", "kv_tokens")


def parse_vllm_metrics(text: str) -> dict[str, Any]:
    """The counters of a vLLM ``/metrics`` page (summed over label sets) and
    the KV cache size in tokens (``num_gpu_blocks`` x ``block_size``)."""
    out: dict[str, Any] = {}
    model = ""
    for line in text.splitlines():
        m = _METRIC_RE.match(line)
        if not m:
            continue
        name, labels, value = m.group(1), m.group(2) or "", m.group(3)
        if name == "vllm:cache_config_info":
            lab = dict(re.findall(r'(\w+)="([^"]*)"', labels))
            try:
                out["kv_tokens"] = int(lab.get("num_gpu_blocks", 0)) * int(lab.get("block_size", 0))
            except ValueError:
                pass
            continue
        col = _VLLM_METRICS.get(name)
        if not col:
            continue
        if not model:
            mm = re.search(r'model_name="([^"]*)"', labels)
            model = mm.group(1) if mm else ""
        try:
            out[col] = out.get(col, 0.0) + float(value)
        except ValueError:
            continue
    if out:
        out["model"] = model
    return out


def record_sample(endpoint: str, sample: dict[str, Any], ts: float | None = None) -> None:
    if not _dir or not sample:
        return
    try:
        with _conn() as conn:
            conn.execute(
                f"INSERT INTO server_samples (ts, endpoint, model, {', '.join(_SAMPLE_COLS)}) "
                f"VALUES (?, ?, ?, {', '.join('?' for _ in _SAMPLE_COLS)})",
                (ts or time.time(), endpoint, sample.get("model", ""),
                 *(sample.get(c) for c in _SAMPLE_COLS)))
            conn.execute("DELETE FROM server_samples WHERE ts < ?", (time.time() - 14 * 86400,))
    except Exception:
        log.debug("run_health: sample failed", exc_info=True)


class ServerSampler:
    """Reads the ``/metrics`` of the inference servers every *interval* seconds
    (vLLM; an endpoint without them is skipped) into ``server_samples``."""

    def __init__(self, endpoints: Any, interval: float = 60.0):
        self.endpoints = endpoints          # a list, or a callable giving one
        self.interval = interval
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _urls(self) -> list[str]:
        eps = self.endpoints() if callable(self.endpoints) else self.endpoints
        out: list[str] = []
        for e in eps or ():
            base = str(e or "").rstrip("/")
            for suffix in ("/v1/chat/completions", "/chat/completions", "/v1"):
                if base.endswith(suffix):
                    base = base[: -len(suffix)]
            if base and base not in out:
                out.append(base)
        return out

    def sample_once(self) -> int:
        import requests
        n = 0
        for base in self._urls():
            try:
                r = requests.get(base + "/metrics", timeout=5)
                if r.status_code != 200:
                    continue
                sample = parse_vllm_metrics(r.text)
            except Exception:
                continue
            if sample.get("queries") is not None or sample.get("prompt") is not None:
                record_sample(base, sample)
                n += 1
        return n

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.sample_once()
            except Exception:
                log.debug("run_health: sampler failed", exc_info=True)
            self._stop.wait(self.interval)

    def start(self) -> "ServerSampler":
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="run-health-sampler",
                                            daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()


def _server_report(conn: sqlite3.Connection, since: float,
                   live_context: int) -> list[dict[str, Any]]:
    """Per endpoint: the counters' deltas per hour (hit rate, prefill, decode,
    preemptions) and the latest state (KV use and size vs the live contexts)."""
    out = []
    for (endpoint,) in conn.execute("SELECT DISTINCT endpoint FROM server_samples WHERE ts >= ?",
                                    (since,)).fetchall():
        rows = conn.execute("SELECT * FROM server_samples WHERE endpoint = ? AND ts >= ? "
                            "ORDER BY ts", (endpoint, since)).fetchall()
        if not rows:
            continue
        hourly: dict[int, dict[str, float]] = {}
        recent: dict[str, float] = {}
        cut = rows[-1]["ts"] - 600
        for a, b in zip(rows, rows[1:]):
            d = {c: (b[c] or 0) - (a[c] or 0) for c in ("queries", "hits", "prompt",
                                                        "generated", "preemptions", "requests")}
            if any(v < 0 for v in d.values()):
                continue                    # the server restarted: counters reset
            h = hourly.setdefault(int(b["ts"] // 3600), {k: 0.0 for k in d})
            for k, v in d.items():
                h[k] += v
            if b["ts"] >= cut:
                for k, v in d.items():
                    recent[k] = recent.get(k, 0.0) + v
        last = rows[-1]

        def rate(d: dict[str, float]) -> float | None:
            return round(d["hits"] / d["queries"], 4) if d.get("queries") else None

        out.append({
            "endpoint": endpoint, "model": last["model"], "at": last["ts"],
            "running": last["running"], "waiting": last["waiting"],
            "kv_usage": last["kv_usage"], "kv_tokens": last["kv_tokens"],
            "live_context": live_context,
            "recent": {**recent, "hit_rate": rate(recent), "minutes": 10} if recent else None,
            "hourly": [{"hour": h * 3600, **{k: int(v) for k, v in d.items()},
                        "hit_rate": rate(d)} for h, d in sorted(hourly.items())],
        })
    return out


def run_finished(run_id: str, status: str) -> None:
    if not _dir or not run_id:
        return
    try:
        with _conn() as conn:
            conn.execute("UPDATE live_runs SET status = ? WHERE run_id = ?", (status, run_id))
    except Exception:
        log.debug("run_health: finish failed", exc_info=True)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def report(*, hours: float = 24.0, project: str = "", events: int = 200,
           titles: dict[str, str] | None = None) -> dict[str, Any]:
    """Everything the Run health page shows, for the last *hours*."""
    since = time.time() - hours * 3600
    out: dict[str, Any] = {"since": since, "hours": hours, "kinds": list(KINDS),
                           "totals": {k: 0 for k in KINDS}, "hourly": [], "tickets": [],
                           "tools": [], "runs": [], "events": [], "calls": 0, "errors": 0,
                           "llm": {}, "servers": []}
    if not _dir or not os.path.isfile(_path()):
        return out
    pfilter, pargs = ("AND project = ?", [project]) if project else ("", [])
    with _conn() as conn:
        conn.row_factory = sqlite3.Row
        for r in conn.execute(f"SELECT kind, COUNT(*) n FROM health_events WHERE ts >= ? "
                              f"{pfilter} GROUP BY kind", [since, *pargs]):
            out["totals"][r["kind"]] = r["n"]
        row = conn.execute(f"SELECT COALESCE(SUM(calls),0) c, COALESCE(SUM(errors),0) e "
                           f"FROM live_runs WHERE last_at >= ? {pfilter}",
                           [since, *pargs]).fetchone()
        out["calls"], out["errors"] = row["c"], row["e"]

        hourly: dict[int, dict[str, int]] = {}
        for r in conn.execute(f"SELECT CAST(ts / 3600 AS INTEGER) h, kind, COUNT(*) n "
                              f"FROM health_events WHERE ts >= ? {pfilter} GROUP BY h, kind",
                              [since, *pargs]):
            hourly.setdefault(r["h"], {})[r["kind"]] = r["n"]
        calls_h: dict[int, int] = {}
        # tool calls per hour, from the per-run tool rows (last_at: when last used)
        for r in conn.execute(
                "SELECT CAST(t.last_at / 3600 AS INTEGER) h, SUM(t.calls) n FROM live_tools t "
                f"JOIN live_runs r USING (run_id) WHERE t.last_at >= ? "
                f"{pfilter.replace('project', 'r.project')} GROUP BY h", [since, *pargs]):
            calls_h[r["h"]] = r["n"]
        first, last = int(since // 3600), int(time.time() // 3600)
        out["hourly"] = [{"hour": h * 3600, "calls": calls_h.get(h, 0), **hourly.get(h, {})}
                         for h in range(first, last + 1)]

        tickets: dict[str, dict[str, Any]] = {}
        for r in conn.execute(
                f"SELECT task_id, MAX(project) project, COUNT(*) runs, SUM(calls) calls, "
                f"SUM(errors) errors, MAX(last_at) last_at, "
                f"SUM(status = 'interrupted') interrupted, SUM(status = 'running') running "
                f"FROM live_runs WHERE last_at >= ? AND task_id != '' {pfilter} "
                f"GROUP BY task_id", [since, *pargs]):
            tickets[r["task_id"]] = {**dict(r), **{k: 0 for k in KINDS}}
        for r in conn.execute(f"SELECT task_id, MAX(project) project, kind, COUNT(*) n, "
                              f"MAX(ts) last FROM health_events WHERE ts >= ? AND task_id != '' "
                              f"{pfilter} GROUP BY task_id, kind", [since, *pargs]):
            t = tickets.setdefault(r["task_id"], {
                "task_id": r["task_id"], "project": r["project"], "runs": 0, "calls": 0,
                "errors": 0, "last_at": r["last"], "interrupted": 0, "running": 0,
                **{k: 0 for k in KINDS}})
            t[r["kind"]] = r["n"]
            t["last_at"] = max(t["last_at"] or 0, r["last"] or 0)
        for t in tickets.values():
            t["title"] = (titles or {}).get(t["task_id"], "")
        out["tickets"] = sorted(tickets.values(), key=lambda t: -(t["last_at"] or 0))

        tools: dict[str, dict[str, Any]] = {}
        for r in conn.execute(
                "SELECT t.tool, SUM(t.calls) calls, SUM(t.errors) errors FROM live_tools t "
                "JOIN live_runs r USING (run_id) WHERE t.last_at >= ? "
                f"{pfilter.replace('project', 'r.project')} GROUP BY t.tool", [since, *pargs]):
            tools[r["tool"]] = {**dict(r), "loop_repeat": 0, "loop_block": 0, "loop_cap": 0}
        for r in conn.execute(f"SELECT tool, kind, COUNT(*) n FROM health_events WHERE ts >= ? "
                              f"AND tool != '' AND kind IN ('loop_repeat','loop_block',"
                              f"'loop_cap') {pfilter} GROUP BY tool, kind", [since, *pargs]):
            t = tools.setdefault(r["tool"], {"tool": r["tool"], "calls": 0, "errors": 0,
                                             "loop_repeat": 0, "loop_block": 0, "loop_cap": 0})
            t[r["kind"]] = r["n"]
        out["tools"] = sorted(tools.values(), key=lambda t: -(t["errors"] + t["loop_block"]
                                                              + t["loop_cap"]))

        llm = conn.execute(
            f"SELECT COALESCE(SUM(calls),0) calls, COALESCE(SUM(prompt),0) prompt, "
            f"COALESCE(SUM(cached),0) cached, COALESCE(SUM(known),0) known, "
            f"COALESCE(SUM(reused),0) reused, COALESCE(SUM(output),0) output "
            f"FROM llm_hourly WHERE hour >= ? {pfilter}", [first, *pargs]).fetchone()
        out["llm"] = dict(llm)
        llm_h = {r["hour"]: dict(r) for r in conn.execute(
            f"SELECT hour, SUM(calls) calls, SUM(prompt) prompt, SUM(cached) cached, "
            f"SUM(known) known, SUM(reused) reused, SUM(output) output FROM llm_hourly "
            f"WHERE hour >= ? {pfilter} GROUP BY hour", [first, *pargs])}
        for h in out["hourly"]:
            row = llm_h.get(h["hour"] // 3600)
            if row:
                h["llm"] = {k: row[k] for k in ("calls", "prompt", "cached", "known",
                                                "reused", "output")}
        live_ctx = conn.execute(
            "SELECT COALESCE(SUM(context_tokens),0) FROM live_runs WHERE status = 'running' "
            "AND last_at >= ?", (time.time() - 1800,)).fetchone()[0]
        out["servers"] = _server_report(conn, since, int(live_ctx or 0))

        out["runs"] = [dict(r) for r in conn.execute(
            f"SELECT * FROM live_runs WHERE last_at >= ? {pfilter} "
            f"ORDER BY last_at DESC LIMIT 60", [since, *pargs])]
        out["events"] = [dict(r) for r in conn.execute(
            f"SELECT * FROM health_events WHERE ts >= ? {pfilter} ORDER BY id DESC LIMIT ?",
            [since, *pargs, events])]
    for r in out["runs"]:
        r["title"] = (titles or {}).get(r.get("task_id") or "", "")
    return out
