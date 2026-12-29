"""Software roles: workflow roles played by ACAI's own code, not by a model.

A ``runner: software`` role takes tickets like any role, but nobody claims
them: the dispatcher looks at the tickets in the role's ``takes`` states on
each pass and moves them when there is something to decide.  What is
checkable by a program is not left to an agent (lython, 2026-12-28: about a
third of the review rounds were red CI or conflicts a program could see).

Actions (``action:``):

``ci``
    Wait for the CI checks of the ticket's pull request, on the commit that
    was pushed.  All green: the role's ``next`` (the reviewer).  A check
    failed: ``fail`` (back to the solver) with the failing jobs and the error
    lines of their logs as a note.  No checks after a few minutes, or still
    running after ``wait`` minutes: ``next`` with a note saying so.

``conflicts``
    Watch the tickets in its state (``done``: approved, waiting for the
    maintainer) whose pull request is still open.  When GitHub reports a
    conflict with the base branch: ``fail`` (back to the solver) with the
    files.  The solver's next run starts with the base branch merged in by
    ACAI and only resolves the conflict markers.

``children``
    Hold the tickets a planner split into parts (one child ticket per part,
    ``TrackerService.split``).  When every child is finished (its pull
    request merged, or done with nothing to merge): ``next``.  A child sent
    to the error state: ``fail`` (a person looks), once.

Base sync (every ``SYNC_EVERY`` seconds, :meth:`SoftwareRoles.sync_bases`)
    Not a role: for every project with a branch role, fetch the forge and
    fast-forward the base branch, then bring each open pull request nobody is
    working on up to date with it, so branches never drift far from master.
    A clean merge is made by ACAI (no model) and pushed; a ticket waiting for
    the reviewer goes back through the CI gate first.  A conflict sends the
    ticket to the solver right away (the conflicts role's ``fail`` state),
    instead of after the review.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone

from acai.tracker import forge

log = logging.getLogger(__name__)

AUTHOR = "acai-software"
#: no check reported this long after the push: CI is not configured / not triggered
NO_CHECKS_AFTER = 10 * 60
#: how often one ticket is looked at (gh calls)
POLL = 60.0
#: how often the base sync runs (seconds)
SYNC_EVERY = 15 * 60


def _since(service, task_id: str, state: str) -> float:
    """When the ticket last entered *state* (epoch seconds; now when unknown)."""
    for n in reversed(service.queue.notes(task_id)):
        if n.kind == "transition" and (n.data or {}).get("to") == state:
            ts = n.created_at
            if isinstance(ts, str):
                try:
                    ts = datetime.fromisoformat(ts)
                except ValueError:
                    break
            if isinstance(ts, datetime):
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=timezone.utc)
                return ts.timestamp()
            break
    return time.time()


class SoftwareRoles:
    """Plays the ``runner: software`` roles of every project (``auto: false`` turns one off)."""

    def __init__(self, service, *, poll: float = POLL, sync_every: float = SYNC_EVERY):
        self.service = service
        self.poll = poll
        self.sync_every = sync_every
        self._last: dict[str, float] = {}       # task id -> last look
        self._synced = 0.0                      # last base sync

    def roles(self) -> list[tuple[str, object, object]]:
        """(project, workflow, role) of every software role to play.  Projects
        whose ``auto_run`` is off are played too: a solver run by hand still
        finishes into the CI gate, and nobody else would move it on."""
        out = []
        for p in self.service.projects.list():
            try:
                wf = self.service.workflow(p.name)
            except Exception:
                continue
            for r in wf.roles.values():
                if r.runner == "software" and r.auto and r.takes:
                    out.append((p.name, wf, r))
        return out

    def tick(self) -> list[dict]:
        """One pass (blocking: run it in a thread).  Returns the moves made."""
        moves = []
        now = time.time()
        for project, wf, role in self.roles():
            tickets = [t for t in self.service.queue.list(project=project)
                       if t.status in role.takes and not (t.ext or {}).get("archived")]
            if role.action in ("conflicts", "children") and tickets:
                try:
                    self.service.sync_prs(project)
                except Exception:
                    log.exception("software: PR sync of %s failed", project)
            for t in tickets:
                if now - self._last.get(t.id, 0) < self.poll:
                    continue
                self._last[t.id] = now
                try:
                    move = getattr(self, f"_{role.action}")(project, wf, role, t)
                except Exception:
                    log.exception("software %s on %s failed", role.action, t.id)
                    continue
                if move:
                    moves.append(move)
        if self.sync_every and now - self._synced >= self.sync_every:
            self._synced = now
            moves.extend(self.sync_bases())
        return moves

    # ------------------------------------------------------------------
    # Base sync
    # ------------------------------------------------------------------

    def sync_bases(self) -> list[dict]:
        """One base sync of every project (blocking).  Returns what it did."""
        out = []
        for p in self.service.projects.list():
            try:
                wf = self.service.workflow(p.name)
            except Exception:
                continue
            if not any(r.git == "branch" and r.publish != "none" for r in wf.roles.values()):
                continue
            try:
                out.extend(self._sync_project(p.name, wf))
            except Exception:
                log.exception("base sync of %s failed", p.name)
        return out

    @staticmethod
    def _idle_states(wf) -> set[str]:
        """States whose tickets wait with an open PR and nobody on them: not a
        state a model or a person works in, not the CI gate (a push there would
        race the checks it waits for), not the error or split states."""
        busy = {r.working for r in wf.roles.values() if r.runner in ("acai", "external")}
        busy |= {s for r in wf.roles.values() if r.action == "ci" for s in r.takes}
        busy |= {wf.error_state, wf.split_state()}
        return {s for s in wf.states if s not in busy}

    def _sync_project(self, project: str, wf) -> list[dict]:
        svc = self.service
        repo = svc.project_path(project)
        base = svc.base_branch(project, wf)
        with svc._git_lock:
            forge.sync_base(repo, base)
        try:
            svc.sync_prs(project, max_age=0)
        except Exception:
            log.exception("base sync: PR sync of %s failed", project)
        idle = self._idle_states(wf)
        ci_role = next((r for r in wf.roles.values() if r.action == "ci" and r.takes), None)
        conflicts = next((r for r in wf.roles.values() if r.action == "conflicts"), None)
        fail = (conflicts.fail if conflicts and conflicts.fail else "") or next(
            (r.fail for r in wf.roles.values() if r.action == "ci" and r.fail), "") or wf.error_state
        solver_takes = {s for r in wf.roles.values()
                        if r.runner == "acai" and r.git == "branch" for s in r.takes}
        done = []
        for t in svc.queue.list(project=project):
            ext = t.ext or {}
            branch = ext.get("branch")
            if (not branch or ext.get("archived") or ext.get("pr_state") != "OPEN"
                    or t.status not in idle):
                continue
            try:
                with svc._git_lock:
                    forge.sync_branch(repo, branch)        # the forge's own new commits first
                    res = forge.merge_into(repo, branch, f"origin/{base}",
                                           f"Merge {base} into {branch} (base sync by ACAI)")
                    if res["merged"]:
                        forge.push_branch(repo, branch)
            except forge.BranchConflict as exc:
                if t.status in solver_takes:
                    continue          # the solver's next run merges the base and resolves it
                files = "\n".join(f"- {f}" for f in exc.files[:30]) or "- (see git merge-tree)"
                svc.transition(t.id, to=fail, author=f"{AUTHOR}:sync", comment=(
                    f"{base} moved and no longer merges into this branch. Conflicting files:\n"
                    f"{files}\n\nACAI merges {base} into the branch when the next run starts "
                    "and leaves the conflict markers in these files: resolve each one keeping "
                    f"what both sides meant (do not drop {base}'s changes), build, run the "
                    "tests, and finish. Change nothing else."))
                log.info("base sync: %s conflicts with %s -> %s", t.id, base, fail)
                done.append({"task": t.id, "action": "sync", "to": fail, "conflict": exc.files})
                continue
            except Exception as exc:
                log.warning("base sync of %s (%s) failed: %s", t.id, branch, exc)
                continue
            if not res["merged"]:
                continue
            svc.queue.add_note(t.id, f"ACAI merged {base} into the branch ({res['head']}) and "
                               "pushed it, to keep it close to the base (base sync).",
                               author=f"{AUTHOR}:sync", kind="publish", data=res)
            move = {"task": t.id, "action": "sync", "head": res["head"]}
            if ci_role is not None and ci_role.next == t.status:
                # waiting for the reviewer: the new commit goes through the CI gate first
                svc.transition(t.id, to=ci_role.takes[0], author=f"{AUTHOR}:sync",
                               comment=f"merged {base} into the branch: CI runs again before "
                                       "the review")
                move["to"] = ci_role.takes[0]
            done.append(move)
        return done

    # ------------------------------------------------------------------

    def _move(self, task, role, to: str, comment: str) -> dict:
        self.service.transition(task.id, to=to, author=f"{AUTHOR}:{role.name}",
                                role_name=role.name, comment=comment)
        log.info("software %s: %s -> %s", role.action, task.id, to)
        return {"task": task.id, "action": role.action, "to": to}

    def _ci(self, project: str, wf, role, task) -> dict | None:
        ext = task.ext or {}
        branch = ext.get("branch")
        ok_state = role.next or wf.error_state
        fail_state = role.fail or wf.error_state
        if not branch:
            return self._move(task, role, ok_state, "No branch: no CI to wait for.")
        repo = self.service.project_path(project)
        pr = forge.pr_status(repo, branch)
        if not pr or pr.get("state") != "OPEN":
            return self._move(task, role, ok_state,
                              "No open pull request for the branch: no CI to wait for.")
        head = pr.get("headRefOid") or ""
        local = forge.git(repo, "rev-parse", f"refs/heads/{branch}", check=False)
        since = _since(self.service, task.id, task.status)
        waited = time.time() - since
        if local and head and local != head and waited < NO_CHECKS_AFTER:
            return None                       # the forge has not seen the push yet
        checks = pr.get("checks") or []
        if not checks:
            if waited < NO_CHECKS_AFTER:
                return None
            return self._move(task, role, ok_state,
                              f"CI: no check was reported on {head[:8]} after "
                              f"{waited / 60:.0f} min; nothing to wait for.")
        pending = [c for c in checks if (c.get("status") or "").upper() != "COMPLETED"]
        failed = [c for c in checks if (c.get("status") or "").upper() == "COMPLETED"
                  and (c.get("conclusion") or "").upper() not in forge.CHECK_OK]
        limit = (role.wait or 90) * 60
        if failed and not pending or failed and waited >= limit:
            parts = [f"CI failed on {head[:8]} (PR #{pr.get('number')}): "
                     + ", ".join(c["name"] for c in failed)
                     + ". The lines that matter of each failed job are below; fix the cause "
                       "and finish again (CI runs again on the new push).", ""]
            budget = 7000
            for c in failed[:4]:
                logtext = forge.failed_log(repo, c.get("url", ""))
                block = f"### {c['name']} ({c.get('conclusion', '').lower()})\n```\n{logtext}\n```"
                parts.append(block[:max(500, budget // max(1, min(len(failed), 4)))])
            return self._move(task, role, fail_state, "\n".join(parts))
        if pending:
            if waited < limit:
                return None
            names = ", ".join(c["name"] for c in pending)
            return self._move(task, role, ok_state,
                              f"CI: still running after {waited / 60:.0f} min on {head[:8]} "
                              f"({names}); handed on. Check CI before approving.")
        names = ", ".join(c["name"] for c in checks
                          if (c.get("conclusion") or "").upper() == "SUCCESS")
        return self._move(task, role, ok_state, f"CI green on {head[:8]}: {names}.")

    def _conflicts(self, project: str, wf, role, task) -> dict | None:
        ext = task.ext or {}
        branch = ext.get("branch")
        if not branch or ext.get("pr_state") != "OPEN":
            return None
        repo = self.service.project_path(project)
        pr = forge.pr_status(repo, branch)
        if not pr or pr.get("state") != "OPEN" or pr.get("mergeable") != "CONFLICTING":
            return None
        base = pr.get("baseRefName") or ext.get("base") or self.service.base_branch(project, wf)
        files = forge.conflicting_files(repo, base, branch)
        listed = "\n".join(f"- {f}" for f in files[:30]) or "- (see the pull request)"
        return self._move(task, role, role.fail or wf.error_state,
                          f"PR #{pr.get('number')} conflicts with {base} (master moved since "
                          f"the approval). Conflicting files:\n{listed}\n\nACAI merges {base} "
                          "into the branch when the next run starts and leaves the conflict "
                          "markers in these files: resolve each one keeping what both sides "
                          "meant (do not drop master's changes, keep blank lines around "
                          "headings), build, run the tests, and finish. Change nothing else.")

    def _children(self, project: str, wf, role, task) -> dict | None:
        kids = self.service.children(task.id)
        if not kids:
            return self._move(task, role, role.fail or wf.error_state,
                              "Split, but no child ticket exists.")
        def finished(k) -> bool:
            ext = k.ext or {}
            st = wf.states.get(k.status)
            return bool(ext.get("pr_state") == "MERGED" or ext.get("resolved")
                        or (st is not None and st.terminal and not ext.get("pr_url")))
        stuck = [k for k in kids if k.status == wf.error_state]
        if stuck and role.fail and role.fail != task.status:
            listed = "\n".join(f"- {k.id}: {k.title}" for k in stuck)
            return self._move(task, role, role.fail,
                              f"A part of this split is {wf.error_state}:\n{listed}")
        if all(finished(k) for k in kids):
            listed = "\n".join(f"- {k.id}: {k.title}"
                               + (f" ({(k.ext or {}).get('pr_url')})"
                                  if (k.ext or {}).get("pr_url") else "") for k in kids)
            return self._move(task, role, role.next or wf.error_state,
                              f"All {len(kids)} parts are finished:\n{listed}")
        return None
