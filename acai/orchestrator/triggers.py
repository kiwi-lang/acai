"""Triggers: start a conversation turn on a schedule or from an HTTP call.

A trigger lives in ``<workspace>/triggers/<id>.json``::

    {"id": "daily-digest", "name": "Daily digest", "enabled": true,
     "schedule": {"cron": "0 8 * * 1-5"},        # or {"every": 3600} or {"at": "2026-12-20T09:00"}
     "target": {"graph": "workflow:converse", "agent": "default", "project": "",
                "provider": "auto", "message": "Summarise what changed today",
                "conversation": ""}}               # "" = a new conversation per run

A schedule without ``cron`` / ``every`` / ``at`` only fires from
``POST /triggers/{id}/fire`` (webhooks, other tools).  Runs are headless: an
approval or question parks the run on the Approvals page.  ``{{date}}``,
``{{time}}``, ``{{trigger}}`` and ``{{payload}}`` (the fire request's JSON)
are filled in the message.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Awaitable, Callable

log = logging.getLogger(__name__)

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
#: Seconds between scheduler checks.
TICK = 15.0


@dataclass
class Trigger:
    id: str
    name: str = ""
    enabled: bool = True
    schedule: dict = field(default_factory=dict)
    target: dict = field(default_factory=dict)
    last_run: float = 0.0
    next_run: float = 0.0
    last_status: str = ""
    last_conversation: str = ""
    last_error: str = ""
    runs: int = 0

    @classmethod
    def of(cls, raw: dict) -> "Trigger":
        known = {k: raw[k] for k in cls.__dataclass_fields__ if k in raw}
        t = cls(**known)
        t.schedule = dict(t.schedule or {})
        t.target = dict(t.target or {})
        return t


_NAMES = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6, "jul": 7, "aug": 8,
          "sep": 9, "oct": 10, "nov": 11, "dec": 12,
          "sun": 0, "mon": 1, "tue": 2, "wed": 3, "thu": 4, "fri": 5, "sat": 6}
_MACROS = {"@hourly": "0 * * * *", "@daily": "0 0 * * *", "@midnight": "0 0 * * *",
           "@weekly": "0 0 * * 0", "@monthly": "0 0 1 * *", "@yearly": "0 0 1 1 *",
           "@annually": "0 0 1 1 *"}


def _cron_field(text: str, lo: int, hi: int) -> set[int]:
    out: set[int] = set()
    for part in text.lower().split(","):
        step = 1
        if "/" in part:
            part, step_s = part.split("/", 1)
            step = int(step_s)
            if step < 1:
                raise ValueError(f"bad step in {text!r}")
        if part in ("*", ""):
            a, b = lo, hi
        elif "-" in part:
            a_s, b_s = part.split("-", 1)
            a, b = int(_NAMES.get(a_s, a_s)), int(_NAMES.get(b_s, b_s))
        else:
            a = int(_NAMES.get(part, part))
            b = hi if step > 1 else a
        if not (lo <= a <= hi and lo <= b <= hi) or a > b:
            raise ValueError(f"{text!r} out of range {lo}-{hi}")
        out.update(range(a, b + 1, step))
    return out


def cron_next(expr: str, after: float) -> float:
    """The next time after *after* matching a 5-field cron expression
    (``min hour day-of-month month day-of-week``; ``*``, ``a-b``, ``*/n``,
    lists, month/day names, ``@daily``-style macros; 7 = Sunday)."""
    fields = _MACROS.get(expr.strip().lower(), expr).split()
    if len(fields) != 5:
        raise ValueError("a cron expression has 5 fields: min hour dom month dow")
    minutes = _cron_field(fields[0], 0, 59)
    hours = _cron_field(fields[1], 0, 23)
    doms = _cron_field(fields[2], 1, 31)
    months = _cron_field(fields[3], 1, 12)
    dows = {d % 7 for d in _cron_field(fields[4], 0, 7)}
    dom_any, dow_any = fields[2] == "*", fields[4] == "*"
    from datetime import timedelta

    t = datetime.fromtimestamp(after).replace(second=0, microsecond=0) + timedelta(minutes=1)
    limit = t + timedelta(days=366 * 5)
    while t < limit:
        if t.month not in months:
            t = (t.replace(day=1, hour=0, minute=0) + timedelta(days=32)).replace(day=1)
            continue
        dom_ok, dow_ok = t.day in doms, (t.isoweekday() % 7) in dows
        day_ok = (dom_ok and dow_ok) if (dom_any or dow_any) else (dom_ok or dow_ok)
        if not day_ok:
            t = t.replace(hour=0, minute=0) + timedelta(days=1)
            continue
        if t.hour not in hours:
            t = t.replace(minute=0) + timedelta(hours=1)
            continue
        if t.minute not in minutes:
            t += timedelta(minutes=1)
            continue
        return t.timestamp()
    raise ValueError(f"cron {expr!r} never fires")


def next_time(schedule: dict, after: float) -> float:
    """When *schedule* fires next after *after* (0 = never on its own)."""
    if not schedule:
        return 0.0
    if schedule.get("cron"):
        return cron_next(str(schedule["cron"]), after)
    if schedule.get("every"):
        every = max(60.0, float(schedule["every"]))
        return after + every
    if schedule.get("at"):
        at = schedule["at"]
        ts = float(at) if isinstance(at, (int, float)) else datetime.fromisoformat(str(at)).timestamp()
        return ts if ts > after else 0.0
    return 0.0


def validate(raw: dict) -> str:
    """An error message for a bad trigger definition, or ""."""
    tid = str(raw.get("id", ""))
    if not _ID_RE.match(tid):
        return "id: letters, digits, '_', '-', '.' (max 64)"
    sched = raw.get("schedule") or {}
    if not isinstance(sched, dict):
        return "schedule must be an object"
    try:
        next_time(sched, time.time())
    except Exception as exc:  # noqa: BLE001 - reported to the user
        return f"schedule: {exc}"
    target = raw.get("target") or {}
    if not isinstance(target, dict) or not str(target.get("message", "")).strip():
        return "target.message is required"
    return ""


class TriggerStore:
    _lock = threading.Lock()

    def __init__(self, workspace: str):
        self.dir = os.path.join(workspace, "triggers")

    def _path(self, tid: str) -> str:
        if not _ID_RE.match(tid):
            raise ValueError(f"bad trigger id {tid!r}")
        return os.path.join(self.dir, f"{tid}.json")

    def list(self) -> list[Trigger]:
        if not os.path.isdir(self.dir):
            return []
        out = []
        for name in sorted(os.listdir(self.dir)):
            if name.endswith(".json"):
                t = self.get(name[:-5])
                if t is not None:
                    out.append(t)
        return out

    def get(self, tid: str) -> Trigger | None:
        try:
            path = self._path(tid)
        except ValueError:
            return None
        if not os.path.isfile(path):
            return None
        try:
            with open(path, encoding="utf-8") as f:
                return Trigger.of(json.load(f))
        except (OSError, json.JSONDecodeError, TypeError) as exc:
            log.warning("trigger %s unreadable: %s", tid, exc)
            return None

    def save(self, t: Trigger) -> Trigger:
        with self._lock:
            os.makedirs(self.dir, exist_ok=True)
            path = self._path(t.id)
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(asdict(t), f, indent=2, ensure_ascii=False)
            os.replace(tmp, path)
        return t

    def delete(self, tid: str) -> bool:
        try:
            path = self._path(tid)
        except ValueError:
            return False
        if os.path.isfile(path):
            os.remove(path)
            return True
        return False

    def put(self, raw: dict) -> Trigger:
        """Create or replace a trigger from user input (keeps run history)."""
        err = validate(raw)
        if err:
            raise ValueError(err)
        old = self.get(raw["id"])
        t = Trigger.of(raw)
        if old is not None:
            t.last_run, t.last_status, t.runs = old.last_run, old.last_status, old.runs
            t.last_conversation, t.last_error = old.last_conversation, old.last_error
        t.next_run = next_time(t.schedule, time.time()) if t.enabled else 0.0
        return self.save(t)


def render_message(template: str, trigger: Trigger, payload: Any = None) -> str:
    now = datetime.now()
    values = {"date": now.strftime("%Y-%m-%d"), "time": now.strftime("%H:%M"),
              "trigger": trigger.name or trigger.id,
              "payload": json.dumps(payload, ensure_ascii=False) if payload is not None else ""}
    return re.sub(r"\{\{\s*(\w+)\s*\}\}", lambda m: values.get(m.group(1), m.group(0)), template)


#: ``start(data) -> events or error`` — the converse route's turn starter.
Starter = Callable[[dict], Any]


class Scheduler:
    """Fires due triggers (one asyncio task; started with the server)."""

    def __init__(self, store: TriggerStore, start: Starter,
                 run: Callable[[Any, str], Awaitable[str]]):
        self.store = store
        self.start = start
        self.run = run
        self._task: asyncio.Task | None = None
        self._running: dict[str, asyncio.Task] = {}

    def ensure_started(self) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:  # called outside the server's loop
            return
        if self._task is None or self._task.done():
            self._task = loop.create_task(self._loop())

    async def _loop(self) -> None:
        while True:
            try:
                await self.tick()
            except Exception:  # noqa: BLE001 - keep the scheduler alive
                log.exception("trigger scheduler tick failed")
            await asyncio.sleep(TICK)

    async def tick(self, now: float | None = None) -> list[str]:
        now = time.time() if now is None else now
        fired = []
        for t in self.store.list():
            if not t.enabled:
                continue
            if not t.next_run:
                nxt = next_time(t.schedule, now)
                if nxt:
                    t.next_run = nxt
                    self.store.save(t)
                continue
            if now >= t.next_run:
                if t.id in self._running and not self._running[t.id].done():
                    # still running: skip this slot
                    t.next_run = next_time(t.schedule, now)
                    self.store.save(t)
                    continue
                self.fire(t)
                fired.append(t.id)
        return fired

    def fire(self, t: Trigger, payload: Any = None, message: str = "") -> str | dict:
        """Start a run for *t*; returns its conversation id (or an error dict)."""
        target = dict(t.target)
        data = {
            "graph": target.get("graph", "converse"),
            "agent": target.get("agent", ""),
            "project": target.get("project", ""),
            "provider": target.get("provider", "auto"),
            "model": target.get("model", ""),
            "conversation": target.get("conversation", ""),
            "title": f"⏱ {t.name or t.id}",
            "message": message or render_message(str(target.get("message", "")), t, payload),
        }
        started = self.start(data)
        now = time.time()
        t.last_run, t.runs = now, t.runs + 1
        t.next_run = next_time(t.schedule, now) if t.enabled else 0.0
        if not isinstance(started, tuple):
            t.last_status, t.last_error = "failed", _error_text(started)
            self.store.save(t)
            return {"error": t.last_error}
        events, conversation = started
        t.last_status, t.last_conversation, t.last_error = "running", conversation, ""
        self.store.save(t)
        if events is not None:
            self._running[t.id] = asyncio.get_running_loop().create_task(
                self._finish(t.id, events, conversation))
        return conversation

    async def _finish(self, tid: str, events: Any, conversation: str) -> None:
        status = await self.run(events, conversation)
        t = self.store.get(tid)
        if t is not None:
            t.last_status = status
            self.store.save(t)


def _error_text(resp: Any) -> str:
    body = getattr(resp, "body", b"")
    try:
        return str(json.loads(body).get("error", body))
    except (TypeError, ValueError, AttributeError):
        return str(resp)


async def consume(events: Any) -> str:
    """Drive a run nobody watches; its final status (ok / error / parked)."""
    status = "ok"
    async for ev in events:
        et = ev.get("event_type")
        if et == "error":
            status = "error"
        elif et == "parked" or (et == "done" and (ev.get("data") or {}).get("parked")):
            status = "parked"
    return status
