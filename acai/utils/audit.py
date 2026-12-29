"""Request-level audit trail for the orchestrator.

Records events, timing, and payloads throughout the lifecycle of a
single request.  Each request gets a UUID that follows it from the
server endpoint through the ``TaskGraph`` and back.

**Filesystem layout** (when using the default filesystem backend)::

    {audit_dir}/
        {request_id}/
            audit.json         # event timeline + summary
            payload-{label}.json   # saved message payloads
        latest -> {request_id}     # symlink to most recent run

Toggle via ``AuditConfig.enabled`` or the ``ACAI_AUDIT_ENABLED`` env
var.  When disabled, callers receive a ``NullAuditTrail`` whose methods
are all no-ops — no ``if audit:`` guards needed anywhere.
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager, contextmanager
from typing import Any, AsyncIterator, Iterator

log = logging.getLogger(__name__)


# ------------------------------------------------------------------
# NullAuditTrail — zero-cost no-op (used when auditing is disabled)
# ------------------------------------------------------------------

class NullAuditTrail:
    """Drop-in replacement for ``AuditTrail`` that does nothing.

    Every public method is a no-op so callers can use it without
    any conditional checks.
    """

    request_id: str = ""

    def set_meta(self, **kwargs: Any) -> None: ...
    def offer(self, agent: str, tools: Any) -> None: ...
    def record(self, event: str, *, phase: str = "", **data: Any) -> None: ...
    def llm_call(self, agent: str, **kw: Any) -> None: ...
    def llm_time(self, agent: str, **kw: Any) -> None: ...
    def save_payload(self, label: str, payload: Any) -> None: ...
    def observe(self, event: dict) -> None: ...
    def set_feedback(self, rating: int, comment: str = "") -> None: ...
    def outcome(self) -> dict[str, Any]:
        return {}
    def finalize(self) -> None: ...

    @contextmanager
    def span(self, name: str, *, phase: str = "", **data: Any) -> Iterator[None]:
        yield

    @asynccontextmanager
    async def aspan(
        self, name: str, *, phase: str = "", **data: Any,
    ) -> AsyncIterator[None]:
        yield

    def client_summary(self) -> dict[str, Any]:
        """Empty summary when auditing is disabled."""
        return {}


# ------------------------------------------------------------------
# AuditTrail — the real implementation
# ------------------------------------------------------------------

class AuditTrail:
    """Collects timestamped events for a single request.

    Parameters
    ----------
    request_id:
        Unique identifier for this request.  Generated if omitted.
    output_dir:
        Filesystem directory where audit artefacts are written.
        When empty, events are collected in-memory only.
    """

    def __init__(
        self,
        request_id: str | None = None,
        *,
        output_dir: str = "",
    ):
        self.request_id: str = request_id or uuid.uuid4().hex[:16]
        self.output_dir: str = output_dir
        self.events: list[dict[str, Any]] = []
        self._t0: float = time.monotonic()
        self._wall_start: float = time.time()
        self._meta: dict[str, Any] = {}
        self._tally: dict[str, Any] = {
            "tool_calls": 0,
            "tool_errors": 0,
            "tools": {},
            "errors": [],
            "limit": None,
            "done": False,
            "compressed": 0,
            "git": None,
            "nodes": [],
            "waiting": False,
            # tool statistics per agent (acai.utils.tool_stats)
            "agent": "",
            "offered": {},
            "by_agent": {},
        }
        self._starts: dict[str, float] = {}
        self._feedback: dict[str, Any] | None = None
        if output_dir:
            from acai.utils import run_health
            run_health.configure(output_dir)

    def _health_run(self, agent: str = "") -> dict[str, Any]:
        m = self._meta
        return {"run_id": self.request_id, "started_at": self._wall_start,
                "endpoint": str(m.get("endpoint") or ""), "project": str(m.get("project") or ""),
                "task_id": str(m.get("task_id") or ""),
                "agent": agent or str(self._tally["agent"] or m.get("agent") or "")}

    def llm_call(self, agent: str, *, prompt: int, cached: int | None, reused: int,
                 output: int) -> None:
        """One LLM call of the run, for the Run health page's context / cache stats."""
        if not self.output_dir:
            return
        from acai.utils import run_health
        run_health.llm_call(self._health_run(agent), prompt=prompt, cached=cached,
                            reused=reused, output=output)

    def llm_time(self, agent: str, *, first_token: float, generating: float) -> None:
        """One LLM call's seconds to its first token and generating, for the
        Run health page's time split."""
        if not self.output_dir:
            return
        from acai.utils import run_health
        run_health.time_spent(self._health_run(agent), first_token=first_token,
                              generating=generating)

    def _health(self, kind: str, *, tool: str = "", detail: str = "", agent: str = "") -> None:
        from acai.utils import run_health
        run = self._health_run(agent)
        run_health.record(kind, run_id=run["run_id"], project=run["project"],
                          task_id=run["task_id"], agent=run["agent"], tool=tool, detail=detail)

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------

    def set_meta(self, **kwargs: Any) -> None:
        """Attach top-level metadata (conversation, agent, endpoint, …)."""
        self._meta.update(kwargs)

    def offer(self, agent: str, tools: Any) -> None:
        """Note the tools *agent* was given (tool statistics; no event row)."""
        names = sorted({str(t) for t in tools or () if t})
        prev = self._tally["offered"].get(agent)
        self._tally["offered"][agent] = sorted(set(prev) | set(names)) if prev else names
        self._tally["agent"] = agent

    # ------------------------------------------------------------------
    # Event recording
    # ------------------------------------------------------------------

    def record(self, event: str, *, phase: str = "", **data: Any) -> None:
        """Append a single timestamped event."""
        if event == "prepare.start" and data.get("agent"):
            self._tally["agent"] = str(data["agent"])
        if event == "error" and len(self._tally["errors"]) < 20:
            self._tally["errors"].append(str(data.get("error", ""))[:500])
        if event == "turn.loop_stop" and self.output_dir:
            self._health("loop_stop", detail=str(data.get("reason") or ""))
        self.events.append({
            "ts": time.time(),
            "elapsed_ms": round((time.monotonic() - self._t0) * 1000, 2),
            "event": event,
            "phase": phase,
            **data,
        })

    # ------------------------------------------------------------------
    # Outcome tracking (feeds the self-improvement loop)
    # ------------------------------------------------------------------

    def observe(self, event: dict) -> None:
        """Tally a streamed graph event (``{"event_type", "data"}``).

        Called by the server for every event a graph yields, so the
        outcome summary reflects what the client actually saw.
        """
        if not isinstance(event, dict):
            return
        etype = str(event.get("event_type", ""))
        data = event.get("data") or {}
        if not isinstance(data, dict):
            data = {}
        t = self._tally
        if etype == "tool_start" or etype.endswith("_tool_start"):
            if data.get("call_id"):
                self._starts[str(data["call_id"])] = time.monotonic()
        elif etype == "tool_end" or etype.endswith("_tool_end"):
            t["tool_calls"] += 1
            name = str(data.get("tool_name", "") or "?")
            stats = t["tools"].setdefault(name, {"calls": 0, "errors": 0})
            stats["calls"] += 1
            preview = str(data.get("result_preview", "") or "")
            failed = preview.startswith("[Tool error]")
            t0 = self._starts.get(str(data.get("call_id") or ""))   # popped by the tally
            self._tally_agent_tool(data, name, preview, failed)
            if self.output_dir:
                from acai.utils import run_health
                agent = str(data.get("agent") or "")
                run_health.tool_result(self._health_run(agent), name, failed)
                if t0 is not None:
                    run_health.time_spent(self._health_run(agent),
                                          tool=time.monotonic() - t0)
                if failed:
                    self._health("tool_error", tool=name, detail=preview[:400], agent=agent)
            if failed:
                t["tool_errors"] += 1
                stats["errors"] += 1
                if data.get("node_id"):
                    for node in reversed(t["nodes"]):
                        if node["node_id"] == data["node_id"]:
                            node["tool_errors"] = node.get("tool_errors", 0) + 1
                            break
        elif etype == "node_start":
            if len(t["nodes"]) < 200:
                t["nodes"].append({"node_id": data.get("node_id", ""), "type": data.get("type", "")})
        elif etype == "tool_limit" or etype.endswith("_tool_limit"):
            t["limit"] = data.get("max_iterations")
            if self.output_dir:
                self._health("limit", detail=f"tool-round cap {data.get('max_iterations')}")
        elif etype == "warning" and self.output_dir and str(data.get("kind", "")).startswith("loop_"):
            kind = {"loop_detected": "loop_block"}.get(str(data["kind"]), str(data["kind"]))
            if data.get("capped"):
                kind = "loop_cap"
            self._health(kind, tool=str(data.get("tool") or ""),
                         detail=str(data.get("message") or ""))
        elif etype == "error":
            msg = str(data.get("message", "") or "")[:500]
            if self.output_dir and msg:
                low = msg.lower()
                self._health("context_overflow" if ("context length" in low
                                                     or "context window" in low) else "run_error",
                              detail=msg)
            if len(t["errors"]) < 20:
                t["errors"].append(msg)
        elif etype == "done":
            t["done"] = True
        elif etype == "waiting_for_input":
            t["waiting"] = True
        elif etype == "context_compressed":
            t["compressed"] += 1
        elif etype in ("git_finalize", "git"):
            t["git"] = data

    def _tally_agent_tool(self, data: dict, name: str, preview: str, failed: bool) -> None:
        """Per-agent tool statistics of one ``tool_end`` (see :mod:`acai.utils.tool_stats`)."""
        t = self._tally
        agent = str(data.get("agent") or t["agent"] or self._meta.get("agent") or "?")
        name = str(data.get("resolved") or name)
        s = t["by_agent"].setdefault(agent, {}).setdefault(name, {
            "calls": 0, "errors": 0, "blocked": 0, "ms": 0.0, "result_chars": 0,
            "in_batch": 0, "aliased": 0})
        s["calls"] += 1
        if "is not permitted for this agent" in preview[:200]:
            s["blocked"] += 1
        elif failed:
            s["errors"] += 1
        t0 = self._starts.pop(str(data.get("call_id") or ""), None)
        if t0 is not None:
            s["ms"] = round(s["ms"] + (time.monotonic() - t0) * 1000, 1)
        s["result_chars"] += int(data.get("result_chars") or len(preview))
        if data.get("batch"):
            s["in_batch"] += 1
        if data.get("resolved"):
            s["aliased"] += 1

    def set_feedback(self, rating: int, comment: str = "") -> None:
        """Attach user feedback (+1 / -1) to this run."""
        self._feedback = {"rating": int(rating), "comment": comment, "ts": time.time()}

    def outcome(self) -> dict[str, Any]:
        """Summarise the run: ``status`` is ok / limit / error / waiting / incomplete.

        ``waiting`` means the turn paused on a question to the user.
        """
        t = self._tally
        if t["limit"] is not None:
            status = "limit"
        elif t["errors"]:
            status = "error"
        elif t["done"]:
            status = "ok"
        elif t.get("waiting"):
            status = "waiting"
        else:
            status = "incomplete"
        out = {
            "request_id": self.request_id,
            "status": status,
            "tool_calls": t["tool_calls"],
            "tool_errors": t["tool_errors"],
            "tools": t["tools"],
            "errors": t["errors"],
            "max_iterations_hit": t["limit"],
            "compressed": t["compressed"],
            "git": t["git"],
            "nodes": t["nodes"],
            "meta": self._meta,
            "offered": t["offered"],
            "tools_by_agent": t["by_agent"],
            "started_at": self._wall_start,
        }
        if self._feedback is not None:
            out["feedback"] = self._feedback
        return out

    # ------------------------------------------------------------------
    # Context managers for tracking spans
    # ------------------------------------------------------------------

    @contextmanager
    def span(self, name: str, *, phase: str = "", **data: Any) -> Iterator[None]:
        """Synchronous context manager that records *name*.start / .end."""
        self.record(f"{name}.start", phase=phase, **data)
        t0 = time.monotonic()
        try:
            yield
        except Exception as exc:
            dur = round((time.monotonic() - t0) * 1000, 2)
            self.record(
                f"{name}.error", phase=phase, duration_ms=dur, error=str(exc),
                **data,
            )
            raise
        else:
            dur = round((time.monotonic() - t0) * 1000, 2)
            self.record(f"{name}.end", phase=phase, duration_ms=dur, **data)

    @asynccontextmanager
    async def aspan(
        self, name: str, *, phase: str = "", **data: Any,
    ) -> AsyncIterator[None]:
        """Async context manager that records *name*.start / .end."""
        self.record(f"{name}.start", phase=phase, **data)
        t0 = time.monotonic()
        try:
            yield
        except Exception as exc:
            dur = round((time.monotonic() - t0) * 1000, 2)
            self.record(
                f"{name}.error", phase=phase, duration_ms=dur, error=str(exc),
                **data,
            )
            raise
        else:
            dur = round((time.monotonic() - t0) * 1000, 2)
            self.record(f"{name}.end", phase=phase, duration_ms=dur, **data)

    # ------------------------------------------------------------------
    # Payload snapshots
    # ------------------------------------------------------------------

    def save_payload(self, label: str, payload: Any) -> None:
        """Persist an arbitrary JSON-serialisable object to a file.

        Also records a ``payload.saved`` event in the timeline.
        """
        self.record("payload.saved", label=label)
        if not self.output_dir:
            return
        req_dir = self._ensure_dir()
        path = os.path.join(req_dir, f"payload-{label}.json")
        try:
            with open(path, "w") as fh:
                json.dump(payload, fh, indent=2, ensure_ascii=False, default=str)
        except Exception:
            log.debug("audit: failed to write payload %s", path, exc_info=True)

    # ------------------------------------------------------------------
    # Finalisation
    # ------------------------------------------------------------------

    def finalize(self) -> None:
        """Write the event log to disk and update the ``latest`` symlink.

        Safe to call multiple times — subsequent calls overwrite the
        previous log.  Does nothing when *output_dir* is unset.
        """
        if not self.output_dir:
            return

        total_ms = round((time.monotonic() - self._t0) * 1000, 2)
        self.record("finalize", phase="audit", total_duration_ms=total_ms)

        summary: dict[str, Any] = {
            "request_id": self.request_id,
            "started_at_iso": time.strftime(
                "%Y-%m-%dT%H:%M:%S", time.localtime(self._wall_start),
            ),
            "started_at": self._wall_start,
            "total_duration_ms": total_ms,
            "meta": self._meta,
            "events": self.events,
        }

        outcome = self.outcome()
        outcome["total_duration_ms"] = total_ms
        summary["outcome"] = outcome

        req_dir = self._ensure_dir()
        log_path = os.path.join(req_dir, "audit.json")
        try:
            with open(log_path, "w") as fh:
                json.dump(summary, fh, indent=2, ensure_ascii=False, default=str)
            write_outcome(req_dir, outcome)
        except Exception:
            log.warning("audit: failed to write %s", log_path, exc_info=True)
            return

        from acai.utils import tool_stats

        tool_stats.ingest_safe(self.output_dir, outcome, self._wall_start)
        from acai.utils import run_health
        run_health.run_finished(self.request_id, str(outcome.get("status") or ""))

        self._update_latest_symlink()

    def client_summary(self) -> dict[str, Any]:
        """JSON-serialisable summary for ``audit_complete`` SSE payloads.

        Call after :meth:`finalize` so the timeline includes the ``finalize``
        row with ``total_duration_ms``. When ``finalize`` skipped early
        (no ``output_dir``), fall back to elapsed monotonic time.
        """
        total_ms = 0.0
        for ev in reversed(self.events):
            if ev.get("event") == "finalize" and ev.get("phase") == "audit":
                total_ms = float(ev.get("total_duration_ms") or 0)
                break
        else:
            total_ms = round((time.monotonic() - self._t0) * 1000, 2)
        return {
            "request_id": self.request_id,
            "total_duration_ms": total_ms,
            "events": list(self.events),
            "meta": dict(self._meta),
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ensure_dir(self) -> str:
        req_dir = os.path.join(self.output_dir, self.request_id)
        os.makedirs(req_dir, exist_ok=True)
        return req_dir

    def _update_latest_symlink(self) -> None:
        latest = os.path.join(self.output_dir, "latest")
        try:
            tmp = latest + f".{os.getpid()}"
            os.symlink(self.request_id, tmp)
            os.replace(tmp, latest)
        except OSError:
            log.debug("audit: could not update latest symlink", exc_info=True)


# ----------------------------------------------------------------------
# Outcome files
# ----------------------------------------------------------------------

def write_outcome(req_dir: str, outcome: dict[str, Any]) -> None:
    """Write ``outcome.json``, keeping feedback already on disk."""
    path = os.path.join(req_dir, "outcome.json")
    existing = read_outcome(req_dir)
    if existing and "feedback" in existing and "feedback" not in outcome:
        outcome = {**outcome, "feedback": existing["feedback"]}
    tmp = path + f".{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(outcome, fh, indent=2, ensure_ascii=False, default=str)
    os.replace(tmp, path)


def read_outcome(req_dir: str) -> dict[str, Any] | None:
    path = os.path.join(req_dir, "outcome.json")
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None


def record_feedback(audit_dir: str, request_id: str, rating: int, comment: str = "") -> dict[str, Any]:
    """Attach user feedback to a finished run's ``outcome.json``.

    Raises ``FileNotFoundError`` when the run does not exist.
    """
    if not request_id or os.sep in request_id or request_id in (".", "..", "latest"):
        raise FileNotFoundError(request_id)
    req_dir = os.path.join(audit_dir, request_id)
    if not os.path.isdir(req_dir):
        raise FileNotFoundError(request_id)
    outcome = read_outcome(req_dir) or {"request_id": request_id}
    outcome["feedback"] = {"rating": int(rating), "comment": comment, "ts": time.time()}
    write_outcome(req_dir, outcome)
    return outcome
