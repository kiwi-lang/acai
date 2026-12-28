"""Tool usage statistics per agent.

Every finished run (its audit ``outcome``) is folded into a small SQLite
database next to the audit directory (``{audit_dir}/tool_stats.db``), so the
numbers outlive ``acai audit clear``.  Two tables:

* ``runs`` — one row per run: agent, project, model, status, totals.
* ``run_tools`` — one row per (run, agent, tool): whether the tool was
  *offered* (in the agent's tool list for that run) and how it was used
  (calls, errors, calls refused because the agent lacks the tool, time,
  result size, calls made inside a ``code_batch``).

Offered-but-unused rows are what make the report useful: a tool an agent
carries in every prompt and never calls costs prompt tokens and choice.
:func:`report` turns the tables into per-agent rows with *suggestions*:

* ``defer`` — offered in many runs, (almost) never called: move it out of
  the agent's default list into an on-demand set rather than deleting it.
* ``fix`` — called often, fails often: the description or arguments
  mislead the model.
* ``add`` — the agent asked for it but does not have it.
* ``trim`` — results are large on average: they eat the context.

Ingesting is idempotent (keyed by run id): :meth:`AuditTrail.finalize` may
run more than once, and :func:`backfill` can re-read every ``outcome.json``.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import time
from typing import Any

log = logging.getLogger(__name__)

DB_NAME = "tool_stats.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id      TEXT PRIMARY KEY,
    started_at  REAL,
    endpoint    TEXT,
    agent       TEXT,
    project     TEXT,
    role        TEXT,
    task_id     TEXT,
    model       TEXT,
    status      TEXT,
    tool_calls  INTEGER,
    tool_errors INTEGER,
    duration_ms REAL,
    has_offers  INTEGER
);
CREATE TABLE IF NOT EXISTS run_tools (
    run_id       TEXT,
    agent        TEXT,
    tool         TEXT,
    offered      INTEGER,
    calls        INTEGER,
    errors       INTEGER,
    blocked      INTEGER,
    ms           REAL,
    result_chars INTEGER,
    in_batch     INTEGER,
    PRIMARY KEY (run_id, agent, tool)
);
CREATE INDEX IF NOT EXISTS run_tools_agent ON run_tools(agent, tool);
CREATE INDEX IF NOT EXISTS runs_started ON runs(started_at);
"""

_lock = threading.Lock()


def db_path(audit_dir: str) -> str:
    return os.path.join(audit_dir, DB_NAME)


def connect(path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(path, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(_SCHEMA)
    return conn


# ----------------------------------------------------------------------
# Ingest
# ----------------------------------------------------------------------

def _per_agent(outcome: dict[str, Any]) -> tuple[dict[str, dict], dict[str, list]]:
    """``(tools_by_agent, offered)`` of an outcome, old outcomes included."""
    meta = outcome.get("meta") or {}
    by_agent = outcome.get("tools_by_agent")
    if not isinstance(by_agent, dict):
        # outcomes written before per-agent tallies: all calls → meta agent
        by_agent = {str(meta.get("agent") or "?"): outcome.get("tools") or {}}
    offered = outcome.get("offered")
    return by_agent, offered if isinstance(offered, dict) else {}


def ingest(conn: sqlite3.Connection, outcome: dict[str, Any], started_at: float | None = None) -> None:
    """Store (or replace) one run's outcome."""
    run_id = str(outcome.get("request_id") or "")
    if not run_id:
        return
    meta = outcome.get("meta") or {}
    by_agent, offered = _per_agent(outcome)
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    for agent, names in offered.items():
        for name in names or ():
            rows[(agent, name)] = {"offered": 1}
    for agent, tools in by_agent.items():
        for name, s in (tools or {}).items():
            if not isinstance(s, dict):
                continue
            row = rows.setdefault((agent, name), {"offered": 0})
            row.update(calls=int(s.get("calls", 0)), errors=int(s.get("errors", 0)),
                       blocked=int(s.get("blocked", 0)), ms=float(s.get("ms", 0.0)),
                       result_chars=int(s.get("result_chars", 0)),
                       in_batch=int(s.get("in_batch", 0)))
    with _lock, conn:
        conn.execute("DELETE FROM run_tools WHERE run_id = ?", (run_id,))
        conn.execute(
            "INSERT OR REPLACE INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (run_id, started_at or outcome.get("started_at") or time.time(),
             str(meta.get("endpoint", "")), str(meta.get("agent", "")),
             str(meta.get("project", "")), str(meta.get("role", "")),
             str(meta.get("task_id", "")), str(meta.get("model", "")),
             str(outcome.get("status", "")), int(outcome.get("tool_calls", 0) or 0),
             int(outcome.get("tool_errors", 0) or 0),
             float(outcome.get("total_duration_ms", 0) or 0), 1 if offered else 0),
        )
        conn.executemany(
            "INSERT INTO run_tools VALUES (?,?,?,?,?,?,?,?,?,?)",
            [(run_id, agent, name, r.get("offered", 0), r.get("calls", 0), r.get("errors", 0),
              r.get("blocked", 0), r.get("ms", 0.0), r.get("result_chars", 0), r.get("in_batch", 0))
             for (agent, name), r in rows.items()],
        )


def ingest_safe(audit_dir: str, outcome: dict[str, Any], started_at: float | None = None) -> None:
    """:func:`ingest` that never raises (called from ``AuditTrail.finalize``)."""
    try:
        conn = connect(db_path(audit_dir))
        try:
            ingest(conn, outcome, started_at)
        finally:
            conn.close()
    except Exception:  # noqa: BLE001 - statistics must never fail a run
        log.warning("tool stats: could not ingest %s", outcome.get("request_id"), exc_info=True)


def backfill(audit_dir: str) -> int:
    """Ingest every ``{audit_dir}/*/outcome.json``; returns the number of runs."""
    from acai.utils.audit import read_outcome

    conn = connect(db_path(audit_dir))
    n = 0
    try:
        for name in sorted(os.listdir(audit_dir)):
            req = os.path.join(audit_dir, name)
            if name == "latest" or not os.path.isdir(req):
                continue
            outcome = read_outcome(req)
            if not outcome:
                continue
            started = None
            try:
                started = os.path.getmtime(os.path.join(req, "outcome.json"))
                with open(os.path.join(req, "audit.json")) as fh:
                    started = json.load(fh).get("started_at") or started
            except (OSError, json.JSONDecodeError):
                pass
            outcome.setdefault("request_id", name)
            ingest(conn, outcome, started)
            n += 1
    finally:
        conn.close()
    return n


# ----------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------

#: thresholds of the suggestions (see the module docstring)
MIN_OFFERED_RUNS = 10   # a tool needs this many offered runs before "defer"
RARE_SHARE = 0.05       # used in fewer than 5 % of the runs offering it
ERROR_MIN_CALLS = 20
ERROR_RATE = 0.2
TRIM_CHARS = 8000


def report(conn: sqlite3.Connection, *, agent: str = "", project: str = "",
           days: float = 0, ignore_runs: int = 0) -> dict[str, Any]:
    """Per-agent tool statistics with suggestions.

    Returns ``{"agents": {agent: {"runs", "runs_with_offers", "calls",
    "statuses", "tools": [row, ...]}}}``; rows are sorted by calls.  A row:
    ``tool, offered_runs, used_runs, calls, errors, blocked, error_rate,
    avg_ms, avg_result_chars, call_share, in_batch, suggestion, why``.
    """
    where, params = ["1=1"], []
    if agent:
        where.append("t.agent = ?")
        params.append(agent)
    if project:
        where.append("r.project = ?")
        params.append(project)
    if days:
        where.append("r.started_at >= ?")
        params.append(time.time() - days * 86400)
    w = " AND ".join(where)
    rows = conn.execute(f"""
        SELECT t.agent, t.tool,
               SUM(t.offered) AS offered_runs,
               SUM(CASE WHEN t.calls > t.blocked THEN 1 ELSE 0 END) AS used_runs,
               SUM(t.calls) AS calls, SUM(t.errors) AS errors, SUM(t.blocked) AS blocked,
               SUM(t.ms) AS ms, SUM(t.result_chars) AS chars, SUM(t.in_batch) AS in_batch,
               MAX(r.started_at) AS last_seen
        FROM run_tools t JOIN runs r ON r.run_id = t.run_id
        WHERE {w} GROUP BY t.agent, t.tool""", params).fetchall()
    run_rows = conn.execute(f"""
        SELECT t.agent, r.run_id, r.status, r.has_offers
        FROM runs r JOIN (SELECT DISTINCT run_id, agent FROM run_tools) t ON t.run_id = r.run_id
        WHERE {w}""", params).fetchall()
    # runs with no tool rows at all (agents without tools) still count
    if not agent:
        extra = conn.execute(f"""
            SELECT r.agent, r.run_id, r.status, r.has_offers FROM runs r
            WHERE NOT EXISTS (SELECT 1 FROM run_tools t WHERE t.run_id = r.run_id)
            AND {w.replace('t.agent', 'r.agent')}""", params).fetchall()
        run_rows = list(run_rows) + list(extra)

    agents: dict[str, dict[str, Any]] = {}
    for r in run_rows:
        a = agents.setdefault(r["agent"] or "?", {"runs": 0, "runs_with_offers": 0, "calls": 0,
                                                  "statuses": {}, "tools": []})
        a["runs"] += 1
        a["runs_with_offers"] += int(r["has_offers"] or 0)
        a["statuses"][r["status"]] = a["statuses"].get(r["status"], 0) + 1
    for r in rows:
        a = agents.setdefault(r["agent"] or "?", {"runs": 0, "runs_with_offers": 0, "calls": 0,
                                                  "statuses": {}, "tools": []})
        a["calls"] += int(r["calls"] or 0)
    for r in rows:
        a = agents[r["agent"] or "?"]
        calls = int(r["calls"] or 0)
        real = calls - int(r["blocked"] or 0)
        row = {
            "tool": r["tool"],
            "offered_runs": int(r["offered_runs"] or 0),
            "used_runs": int(r["used_runs"] or 0),
            "calls": calls,
            "errors": int(r["errors"] or 0),
            "blocked": int(r["blocked"] or 0),
            "error_rate": round((r["errors"] or 0) / real, 3) if real else 0.0,
            "avg_ms": round((r["ms"] or 0) / real, 1) if real else 0.0,
            "avg_result_chars": round((r["chars"] or 0) / real) if real else 0,
            "call_share": round(calls / a["calls"], 4) if a["calls"] else 0.0,
            "in_batch": int(r["in_batch"] or 0),
            "last_seen": r["last_seen"],
        }
        row["suggestion"], row["why"] = _suggest(row, ignore_runs)
        a["tools"].append(row)
    for a in agents.values():
        a["tools"].sort(key=lambda t: (-t["calls"], -t["offered_runs"], t["tool"]))
    return {"agents": agents}


def _suggest(row: dict[str, Any], ignore_runs: int = 0) -> tuple[str, str]:
    min_runs = max(MIN_OFFERED_RUNS, ignore_runs)
    off, used = row["offered_runs"], row["used_runs"]
    if row["blocked"] and not off:
        return "add", f"asked for {row['blocked']}× but not in the agent's tools"
    real = row["calls"] - row["blocked"]
    if real >= ERROR_MIN_CALLS and row["error_rate"] >= ERROR_RATE:
        return "fix", f"{row['error_rate']:.0%} of {real} calls fail"
    if off >= min_runs and used == 0:
        return "defer", f"offered in {off} runs, never called"
    if off >= min_runs and used / off < RARE_SHARE:
        return "defer", f"called in {used} of {off} runs"
    if real >= 5 and row["avg_result_chars"] >= TRIM_CHARS:
        return "trim", f"results average {row['avg_result_chars']} chars"
    return "", ""


def format_report(rep: dict[str, Any], *, limit: int = 0) -> str:
    """Plain-text table of :func:`report` for the CLI."""
    out: list[str] = []
    for name, a in sorted(rep["agents"].items(), key=lambda kv: -kv[1]["calls"]):
        statuses = ", ".join(f"{k or '?'} {v}" for k, v in sorted(a["statuses"].items()))
        out.append(f"{name}: {a['runs']} runs ({a['runs_with_offers']} with tool lists), "
                   f"{a['calls']} calls  [{statuses}]")
        tools = a["tools"][:limit] if limit else a["tools"]
        if not tools:
            out.append("")
            continue
        out.append(f"  {'tool':34s} {'offered':>7s} {'used':>5s} {'calls':>6s} {'share':>6s} "
                   f"{'err%':>5s} {'avg ms':>8s} {'chars':>6s}  suggestion")
        for t in tools:
            sug = f"{t['suggestion']}: {t['why']}" if t["suggestion"] else ""
            out.append(f"  {t['tool']:34s} {t['offered_runs']:7d} {t['used_runs']:5d} "
                       f"{t['calls']:6d} {t['call_share']:6.1%} {t['error_rate']:5.0%} "
                       f"{t['avg_ms']:8.0f} {t['avg_result_chars']:6d}  {sug}")
        out.append("")
    return "\n".join(out)
