"""Fold finished runs into ticket contexts, in run order, and retry the ones that failed.

Each ACAI run on a ticket is condensed into the ticket's context
(:mod:`acai.tracker.context`) by a model call. That call fails when the model
server is down or restarting; before this updater the run was then left out of
the context for good (17 of 576 runs on 2026-12-29). Now a run waits in the
ticket's ``ext.context_pending`` list (it survives a restart) until one worker
thread has folded it in, oldest first, so a later run never lands before an
earlier one. An unreachable model is retried every :attr:`ContextUpdater.retry_s`
seconds for as long as it takes; any other error gives up after
:attr:`ContextUpdater.max_attempts` tries.

Every outcome leaves a ``context`` note on the ticket, so its timeline shows when
the context changed (or why it did not).
"""

from __future__ import annotations

import logging
import os
import re
import threading
from typing import Callable

log = logging.getLogger(__name__)

PENDING_KEY = "context_pending"
NOTE_KIND = "context"
NOTE_AUTHOR = "acai:context"

#: exception names of an unreachable server that are not OSError subclasses (httpx, aiohttp)
_UNREACHABLE_NAMES = ("ConnectError", "ConnectTimeout", "ReadTimeout", "PoolTimeout",
                      "RemoteProtocolError", "ServerDisconnectedError",
                      "ClientConnectorError", "APIConnectionError", "APITimeoutError")


def is_unreachable(exc: BaseException) -> bool:
    """True when *exc* (or what caused it) says the model server could not be reached."""
    seen = 0
    e: BaseException | None = exc
    while e is not None and seen < 10:
        if isinstance(e, (OSError, TimeoutError)):      # ConnectionError, requests' errors
            return True
        if type(e).__name__ in _UNREACHABLE_NAMES:
            return True
        text = str(e)
        if "Connection refused" in text or "Failed: 50" in text:
            return True
        e = e.__cause__ or e.__context__
        seen += 1
    return False


class ContextUpdater:
    """One thread that folds runs into ticket contexts (see the module doc).

    *service*: the TrackerService (``queue``, ``distill_run``, ``add_note``,
    ``projects_dir``); *chat*: the ChatStore holding the saved runs;
    *llm_factory*: builds the model client for one pass.
    """

    retry_s = 60.0
    max_attempts = 5

    def __init__(self, service, chat, llm_factory: Callable[[], object],
                 unreachable: Callable[[BaseException], bool] = is_unreachable):
        self.service = service
        self.chat = chat
        self.llm_factory = llm_factory
        self.unreachable = unreachable
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._tickets: set[str] = set()
        self._thread: threading.Thread | None = None

    # -- queueing ---------------------------------------------------------

    def submit(self, task_id: str, run: int, *, role: str = "", end_state: str = "") -> None:
        """Queue run *run* of *task_id* (its ``conv_<run>.json``) and wake the worker."""
        entry = {"run": int(run), "role": role, "end_state": end_state, "attempts": 0}
        with self._lock:
            pending = self._pending(task_id)
            if not any(p.get("run") == entry["run"] for p in pending):
                pending.append(entry)
                self.service.queue.merge_ext(task_id, **{PENDING_KEY: pending})
            self._tickets.add(task_id)
        self._wake.set()

    def pending(self, task_id: str) -> list[dict]:
        with self._lock:
            return self._pending(task_id)

    def _pending(self, task_id: str) -> list[dict]:
        task = self.service.queue.get(task_id)
        return list(((task.ext or {}) if task else {}).get(PENDING_KEY) or [])

    def _save(self, task_id: str, pending: list[dict]) -> None:
        self.service.queue.merge_ext(task_id, **{PENDING_KEY: pending or None})

    # -- worker -----------------------------------------------------------

    def start(self) -> None:
        """Pick up the runs left pending by an earlier server, then work in the background."""
        if self._thread is not None:
            return
        try:
            for t in self.service.queue.list():
                if (t.ext or {}).get(PENDING_KEY):
                    self._tickets.add(t.id)
        except Exception:
            log.exception("context updater: scan for pending runs failed")
        self._thread = threading.Thread(target=self._loop, name="context-updater", daemon=True)
        self._thread.start()
        if self._tickets:
            log.info("context updater: %d ticket(s) with pending runs", len(self._tickets))
            self._wake.set()

    def _loop(self) -> None:
        while True:
            self._wake.wait(timeout=self.retry_s)
            self._wake.clear()
            try:
                self.process_once()
            except Exception:
                log.exception("context updater pass failed")

    def process_once(self) -> bool:
        """Work every pending run once, in run order per ticket. False when the
        model could not be reached (the rest waits for the next pass)."""
        with self._lock:
            tickets = sorted(self._tickets)
        if not tickets:
            return True
        llm = None
        for task_id in tickets:
            while True:
                pending = self.pending(task_id)
                if not pending:
                    with self._lock:
                        self._tickets.discard(task_id)
                    break
                if llm is None:
                    llm = self.llm_factory()
                status = self._fold(task_id, pending[0], llm)
                if status == "unreachable":
                    return False
                if status == "retry":
                    break       # keep the order: this ticket's later runs wait for it
        return True

    def _fold(self, task_id: str, entry: dict, llm) -> str:
        """Fold one run: ``done``, ``retry`` (failed, tried again later) or ``unreachable``."""
        from acai.tracker import context as ctxmod
        run = int(entry.get("run") or 0)
        task = self.service.queue.get(task_id)
        if task is None:
            self._drop(task_id, run, None)
            return "done"
        path = self._run_path(task.project, task_id, run)
        if path is None:
            self._drop(task_id, run, f"Context update of run {run} skipped: the run was not saved.")
            return "done"
        old = ctxmod.read(self.service.projects_dir, task.project, task_id)
        try:
            new = self.service.distill_run(
                task_id, llm, self.chat.read_task_conversation(path), run=run,
                role=entry.get("role", ""), end_state=entry.get("end_state", ""))
        except Exception as exc:
            return self._failed(task_id, entry, exc)
        what = (f"Context updated from run {run}" if new.strip() != old.strip()
                else f"Context unchanged by run {run}")
        how = ", ".join(x for x in (entry.get("role", ""),
                                    f"ended {entry['end_state']}" if entry.get("end_state") else "") if x)
        body = f"{what}{f' ({how})' if how else ''}: {len(old.strip())} → {len(new.strip())} chars."
        if entry.get("attempts"):
            body += f" Retried after {entry['attempts']} failed attempt(s)."
        self._drop(task_id, run, body)
        log.info("context of %s: run %s folded in", task_id, run)
        return "done"

    def _failed(self, task_id: str, entry: dict, exc: Exception) -> str:
        run = int(entry.get("run") or 0)
        down = self.unreachable(exc)
        error = f"{type(exc).__name__}: {exc}"[:300]
        with self._lock:
            pending = self._pending(task_id)
            for p in pending:
                if p.get("run") == run:
                    p["attempts"] = int(p.get("attempts") or 0) + 1
                    p["error"] = error
                    attempts = p["attempts"]
                    break
            else:
                return "done"
            give_up = not down and attempts >= self.max_attempts
            if give_up:
                pending = [p for p in pending if p.get("run") != run]
            self._save(task_id, pending)
        if give_up:
            log.error("context of %s: run %s given up after %d attempts: %s",
                      task_id, run, attempts, error)
            self._note(task_id, f"Context update of run {run} given up after {attempts} "
                                f"attempts: {error}. Rebuild the context to fold it in.", run)
            return "done"
        if attempts == 1:
            log.warning("context of %s: run %s failed (%s), retrying later", task_id, run, error)
            self._note(task_id, f"Context update of run {run} failed: {error}. "
                                + ("It is retried once the model answers again."
                                   if down else "It is retried."), run)
        return "unreachable" if down else "retry"

    def _drop(self, task_id: str, run: int, note: str | None) -> None:
        with self._lock:
            pending = [p for p in self._pending(task_id) if p.get("run") != run]
            self._save(task_id, pending)
        if note:
            self._note(task_id, note, run)

    def _note(self, task_id: str, body: str, run: int) -> None:
        try:
            self.service.add_note(task_id, body, author=NOTE_AUTHOR, kind=NOTE_KIND,
                                  data={"run": run})
        except Exception:
            log.exception("context note on %s failed", task_id)

    def _run_path(self, project: str, task_id: str, run: int) -> str | None:
        want = re.compile(rf"(^|{re.escape(os.sep)})conv_{run}\.json$")
        for p in self.chat.task_history(project, task_id) if project else []:
            if want.search(p):
                return p
        return None
