"""Ticket tracker: tasks + a project workflow + git/forge publishing.

Used by the REST routes (``orchestrator/routes/tracker.py``), the task runner
(``POST /tasks/{id}/run`` finishes tracker tasks through :meth:`finish`) and,
over HTTP, by the tracker MCP server that outside agents (Claude Code) use.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from datetime import datetime, timezone

from acai.queue.work import WorkQueue
from acai.tracker import context as ctxmod
from acai.tracker import forge
from acai.tracker import workflow as wfmod
from acai.tracker.workflow import Role, Workflow, WorkflowError
from acai.utils import run_health

log = logging.getLogger(__name__)


class TrackerError(ValueError):
    """A request the workflow does not allow (HTTP 400/409)."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


class NoChanges(TrackerError):
    """The ticket's branch has no commit over its base (or was never pushed)."""

    def __init__(self, message: str):
        super().__init__(message, 409)


class BranchConflict(TrackerError):
    """The forge's copy of the ticket's branch conflicts with the local one."""

    def __init__(self, message: str):
        super().__init__(message, 409)


_STATE_LINE = re.compile(r"^[\s>*_`#-]*STATE[*_`]*\s*[:=][\s*_`]*([A-Za-z0-9_-]+)", re.M | re.I)


def picked_state(reply: str) -> str:
    """The state named by the last ``STATE: <name>`` line of an agent's reply."""
    found = _STATE_LINE.findall(reply or "")
    return found[-1].strip().lower() if found else ""


_DEPENDS_LINE = re.compile(r"^[\s>*_`#-]*DEPENDS(?:[\s_-]*ON)?[*_`]*\s*[:=](.*)$", re.M | re.I)
_TICKET_ID = re.compile(r"\b[0-9a-f]{6,32}\b", re.I)


def depends_ids(reply: str) -> list[str]:
    """The ticket ids (or id prefixes, 6+ hex digits) named on the
    ``DEPENDS: <id>, <id>`` lines of an agent's reply, in order, once each.
    ``DEPENDS: none`` names none."""
    out: list[str] = []
    for line in _DEPENDS_LINE.findall(reply or ""):
        for tid in _TICKET_ID.findall(line):
            tid = tid.lower()
            if tid not in out:
                out.append(tid)
    return out


_PART_LINE = re.compile(r"^[\s>*_`#-]*PART[*_`]*\s*(\([^)\n]*\))?\s*(\d*)\s*[:.][\s*_]*(.+?)[\s*_]*$",
                        re.M | re.I)
_PARALLEL = re.compile(r"parallel|independent", re.I)


def split_parts(reply: str) -> tuple[str, list[dict]]:
    """The parts of a split, from ``PART: <title>`` lines in an agent's reply.

    Returns (the text before the first part, [{title, body, after_previous}]).
    A part's body runs to the next ``PART:`` line (or the ``STATE:`` line).
    ``PART (parallel): <title>`` does not wait for the part before it; any other
    note in brackets (``PART (needs the part before): ...``) is read as waiting.

    A reply often drafts the split before writing it (``PART 1: ...`` lines in
    its thinking, then the real ``PART: ...`` sections): the parts are the
    trailing run of PART lines written the same way as the last one, and a
    PART line with nothing under it is dropped when two parts are left."""
    text = reply or ""
    marks = list(_PART_LINE.finditer(text))
    if not marks:
        return text.strip(), []
    plain = [m for m in marks if not m.group(1)]     # "PART (...)" says nothing of the style
    start = 0
    if plain:
        numbered = bool(plain[-1].group(2))
        for i, m in enumerate(marks):
            if not m.group(1) and bool(m.group(2)) != numbered:
                start = i + 1
            elif numbered and m.group(2) == "1":
                start = i                           # the numbering starts again
    marks = marks[start:]
    spans = []
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        body = _STATE_LINE.sub("", text[m.end():end]).strip()
        title = m.group(3).strip().strip("*_").strip()
        if title.count("`") % 2:
            title = title.strip("`").strip()
        if title:
            spans.append((m, title, body))
    full = [x for x in spans if x[2]]
    if len(full) >= 2:
        spans = full
    if not spans:
        return text.strip(), []
    preamble = text[:spans[0][0].start()].strip()
    parts = [{"title": title[:200], "body": body,
              "after_previous": not (m.group(1) and _PARALLEL.search(m.group(1)))}
             for m, title, body in spans]
    return preamble, parts


def note_json(n) -> dict:
    return {
        "id": n.id, "task_id": n.task_id, "author": n.author, "role": n.role,
        "kind": n.kind, "body": n.body, "data": n.data,
        "created_at": str(n.created_at) if n.created_at else "",
    }


class TrackerService:
    def __init__(self, queue: WorkQueue, projects, projects_dir: str, workspace: str = ""):
        self.queue = queue
        self.projects = projects            # ProjectStore
        self.projects_dir = projects_dir
        self.workspace = workspace or os.path.dirname(os.path.abspath(projects_dir))
        self._pr_synced: dict[str, float] = {}   # project → last sync_prs
        # fn(task) called (in a thread) when a ticket enters a terminal state
        self.on_terminal: list = []
        self._git_lock = threading.Lock()   # one git/gh operation per project repo at a time
        #: called with (project, state) when a ticket lands in a state
        #: (dispatcher wake-ups, MCP waits); any thread
        self._listeners: list = []

    def subscribe(self, fn) -> None:
        self._listeners.append(fn)

    def unsubscribe(self, fn) -> None:
        if fn in self._listeners:
            self._listeners.remove(fn)

    def _changed(self, project: str, state: str) -> None:
        for fn in list(self._listeners):
            try:
                fn(project, state)
            except Exception:
                log.exception("tracker listener failed")

    # ------------------------------------------------------------------
    # Lookups
    # ------------------------------------------------------------------

    def workflow(self, project: str) -> Workflow:
        proj = self.projects.get(project) if project else None
        try:
            return wfmod.load(self.projects_dir, project, workspace=self.workspace,
                              selected=getattr(proj, "workflow", "") or "")
        except WorkflowError as exc:
            raise TrackerError(f"workflow of {project!r}: {exc}") from exc

    # ------------------------------------------------------------------
    # Workflow library and project selection
    # ------------------------------------------------------------------

    def _proj(self, project: str):
        proj = self.projects.get(project) if project else None
        if proj is None:
            raise TrackerError(f"unknown project {project!r}", 404)
        return proj

    def workflow_choices(self, project: str) -> dict:
        """What the project page offers: the library, the project's own copy,
        which one is used, and the states its tickets are in that it lacks."""
        proj = self._proj(project)
        choices = [wf.summary() for wf in wfmod.list_templates(self.workspace)]
        try:
            own = wfmod.load_project_copy(self.projects_dir, project)
        except (WorkflowError, OSError) as exc:
            own, own_error = None, str(exc)
        else:
            own_error = ""
        if own is not None:
            choices.insert(0, own.summary())
        return {"project": project, "selected": proj.workflow or "",
                "used": wfmod.selected_id(self.projects_dir, project, proj.workflow or ""),
                "has_project_copy": own is not None or bool(own_error),
                "project_copy_error": own_error, "choices": choices}

    def stray_states(self, project: str, wf: Workflow) -> dict[str, int]:
        """Statuses of the project's tickets that *wf* has no state for."""
        out: dict[str, int] = {}
        for t in self.queue.list(project=project):
            if t.status not in wf.states:
                out[t.status] = out.get(t.status, 0) + 1
        return out

    def select_workflow(self, project: str, wf_id: str) -> Workflow:
        """Make *project* use library workflow *wf_id* (or ``project``, its own
        copy; empty resets to the default rule)."""
        proj = self._proj(project)
        wf_id = (wf_id or "").strip()
        try:
            if wf_id == wfmod.PROJECT:
                if wfmod.load_project_copy(self.projects_dir, project) is None:
                    raise TrackerError(f"{project!r} has no workflow of its own yet: save one")
            elif wf_id:
                wfmod.load_template(self.workspace, wf_id)
        except WorkflowError as exc:
            raise TrackerError(str(exc), 404) from exc
        proj.workflow = wf_id
        self.projects.save(proj)
        return self.workflow(project)

    def save_project_workflow(self, project: str, data: dict) -> Workflow:
        """Save *data* as the project's own workflow and use it."""
        proj = self._proj(project)
        try:
            wfmod.save_project_copy(self.projects_dir, project, data)
        except WorkflowError as exc:
            raise TrackerError(str(exc)) from exc
        proj.workflow = wfmod.PROJECT
        self.projects.save(proj)
        return self.workflow(project)

    def checks_of(self, project: str, role: Role) -> str:
        """The command that checks *role*'s work: the role's, else the project's."""
        if role.checks.strip():
            return role.checks.strip()
        proj = self.projects.get(project) if project else None
        return (getattr(proj, "checks", "") or "").strip()

    def project_path(self, project: str) -> str:
        proj = self.projects.get(project) if project else None
        if proj is None:
            raise TrackerError(f"unknown project {project!r}", 404)
        return proj.path

    def _task(self, task_id: str):
        task = self.queue.get(task_id)
        if task is None:
            raise TrackerError(f"unknown task {task_id!r}", 404)
        return task

    def base_branch(self, project: str, wf: Workflow | None = None) -> str:
        wf = wf or self.workflow(project)
        return wf.base_branch or forge.default_branch(self.project_path(project))

    def role_of(self, task) -> Role | None:
        """The workflow role a task is being worked by (``ext.role``)."""
        name = (task.ext or {}).get("role", "")
        if not name or not task.project:
            return None
        wf = self.workflow(task.project)
        return wf.roles.get(name)

    # ------------------------------------------------------------------
    # Tickets
    # ------------------------------------------------------------------

    def create(self, project: str, title: str, description: str = "", *,
               state: str = "", priority: int = 0, labels: list[str] | None = None,
               author: str = "", depends_on: list[str] | None = None,
               source: str = "", parent: str = "") -> object:
        wf = self.workflow(project)
        self.project_path(project)
        state = state or wf.default_state
        if state not in wf.states:
            raise TrackerError(f"unknown state {state!r} (states: {', '.join(wf.states)})")
        task = self.queue.push(title=title, description=description, priority=priority,
                               project=project, kind="ticket", depends_on=depends_on,
                               parent_task=parent)
        ext = {"labels": labels or []}
        if source:
            ext["source"] = source
        self.queue.update(task.id, status=state)
        self.queue.merge_ext(task.id, **ext)
        self.queue.add_note(task.id, f"created in {state}", author=author, kind="transition",
                            data={"to": state})
        self._changed(project, state)
        return self.queue.get(task.id)

    def view(self, task_id: str, with_pr: bool = False) -> dict:
        task = self._task(task_id)
        notes = [note_json(n) for n in self.queue.notes(task_id)]
        out = {"task": task, "notes": notes}
        ext = task.ext or {}
        if task.project:
            wf = self.workflow(task.project)
            out["next_roles"] = [r.name for r in wf.roles_taking(task.status)]
            # where the ticket can go: every state an agent may pick, and its owner
            out["targets"] = {st: (wf.owner(st).name if wf.owner(st) else "")
                              for st in wf.targets_for(wf.roles.get(ext.get("role", "")))}
            role = wf.roles.get(ext.get("role", ""))
            if role is not None and task.status == role.working:
                out["next"] = role.next
        waiting = []
        for dep_id in self._dep_list(task):
            dep = self.queue.get(dep_id)
            if dep is None or not self._settled(dep):
                waiting.append({"id": dep_id, "title": dep.title if dep else "(missing)",
                                "state": dep.status if dep else ""})
        if waiting:
            # no role claims the ticket until these are merged or done
            out["waiting_for"] = waiting
        if with_pr and ext.get("branch") and task.project:
            try:
                out["pr"] = forge.pr_status(self.project_path(task.project), ext["branch"])
            except Exception as exc:     # gh missing, offline, ...
                out["pr_error"] = str(exc)
        return out

    def add_note(self, task_id: str, body: str, *, author: str = "", role: str = "",
                 kind: str = "comment", data: dict | None = None):
        self._task(task_id)
        return self.queue.add_note(task_id, body, author=author, role=role, kind=kind, data=data)

    # ------------------------------------------------------------------
    # Workflow moves
    # ------------------------------------------------------------------

    def claim(self, project: str, role_name: str, agent: str, *,
              task_id: str = "") -> object | None:
        """Take the next ticket *role_name* works on (or *task_id*), move it
        to the role's working state and record the claim.  For ``git:
        branch`` roles the branch is named now (kept across reworks) and the
        project repo's base branch is synced with the forge."""
        wf = self.workflow(project)
        role = wf.role(role_name)
        if not role.takes:
            raise TrackerError(f"role {role_name!r} takes no tickets")
        if role.runner == "software":
            raise TrackerError(f"role {role_name!r} is ACAI's own code ({role.action}); "
                               "nobody claims its tickets")
        if task_id:
            task = self._task(task_id)
            if task.project != project:
                raise TrackerError(f"task {task_id} is not in project {project!r}")
            if task.status not in role.takes:
                raise TrackerError(
                    f"task {task_id} is {task.status!r}; {role_name} takes {role.takes}", 409)
        ext = {"role": role.name, "claimed_by": agent,
               "claimed_at": datetime.now(timezone.utc).isoformat()}
        takes = list(role.takes)
        if role.wip and not task_id:
            open_now = self.queue.count(project, role.wip_open)
            if open_now >= role.wip:
                # enough open work: finish it (reworks) before starting new tickets
                takes = [st for st in takes if st not in role.wip_new]
                if not takes:
                    return None
        claimed = self.queue.claim(project, takes, assignee=agent,
                                   working_state=role.working, ext=ext, task_id=task_id)
        if claimed is None:
            if task_id:
                raise TrackerError(f"task {task_id} is not eligible (dependencies?)", 409)
            return None
        if claimed.error_log:
            # a new run starts: the last run's error stays in the history notes
            self.queue.update(claimed.id, error_log="")
        if role.git == "branch" and not (claimed.ext or {}).get("branch"):
            self.queue.merge_ext(claimed.id,
                                 branch=wfmod.branch_name(role, claimed.id, claimed.title))
        if role.git != "none":
            # clones start from the project repo: bring its base branch up to
            # date with the forge first (merged PRs), planners included
            try:
                with self._git_lock:
                    base = self.base_branch(project, wf)
                    head = forge.sync_base(self.project_path(project), base)
                self.queue.merge_ext(claimed.id, base=base, base_commit=head)
            except Exception as exc:
                log.warning("sync of %s before %s failed: %s", project, claimed.id, exc)
        self.queue.add_note(claimed.id, f"{role.name} claimed by {agent}", author=agent,
                            role=role.name, kind="transition",
                            data={"from": None, "to": role.working})
        return self.queue.get(claimed.id)

    def transition(self, task_id: str, *, outcome: str = "", to: str = "",
                   author: str = "", comment: str = "", role_name: str = "") -> object:
        """Move the ticket.  *outcome* is the choice of the role working on it
        (a state, ``ok`` = the role's ``next``, ``error`` = the error state;
        the ticket must be in the role's working state); *to* is a move by
        hand to any state."""
        task = self._task(task_id)
        if not task.project:
            raise TrackerError("task has no project")
        wf = self.workflow(task.project)
        frm = task.status
        role_name = role_name or (task.ext or {}).get("role", "")
        if outcome:
            role = wf.roles.get(role_name)
            if role is None:
                raise TrackerError(f"task {task_id} is not being worked by a role; pass to=")
            if task.status != role.working:
                raise TrackerError(
                    f"task {task_id} is {task.status!r}, not in {role.name}'s working "
                    f"state {role.working!r}", 409)
            try:
                to = wf.resolve(role, outcome)
            except WorkflowError as exc:
                raise TrackerError(str(exc)) from exc
            if wf.working_only(to):
                raise TrackerError(f"{to!r} only holds tickets a role works on; pick one of "
                                   f"{', '.join(wf.targets_for(role))}")
            if not role.allows(to, wf.error_state):
                raise TrackerError(f"{role.name} may not send a ticket to {to!r}; pick one of "
                                   f"{', '.join(wf.targets_for(role))}")
        if not to:
            raise TrackerError("pass outcome= (the next state) or to=")
        role = wf.roles.get(role_name)
        if (role is not None and role.max_returns and to == role.returns
                and frm == role.working):
            # count this role's earlier sends back (the history, so tickets from before
            # the cap count too)
            sent = sum(1 for n in self.queue.notes(task_id, kind="transition")
                       if n.role == role.name and (n.data or {}).get("from") == role.working
                       and (n.data or {}).get("to") == role.returns)
            if sent >= role.max_returns:
                esc = role.escalate or wf.error_state
                comment = "\n".join(x for x in [comment, (
                    f"{role.name} sent this ticket back {sent + 1} times (cap {role.max_returns}): "
                    f"it goes to {esc} instead of {to}. A person decides: solve it another "
                    "way, re-scope or split it, or move it back to retry.")] if x)
                run_health.record("escalated", project=task.project, task_id=task_id,
                                  agent=role.name, detail=f"{sent + 1} returns to {to}")
                to = esc
        if to not in wf.states:
            raise TrackerError(f"unknown state {to!r}")
        if wf.working_only(to) and to != frm:
            # only a claim puts a ticket there: moved by hand nobody would pick it up
            owners = [r for r in wf.roles.values() if r.working == to and r.takes]
            hint = (f"; to have {owners[0].name} work it, move it to {owners[0].takes[0]!r}"
                    if owners else "")
            raise TrackerError(f"{to!r} only holds tickets a role works on{hint}", 409)
        self.queue.update(task_id, status=to, assigned_to="")
        self.queue.merge_ext(task_id, role=None, claimed_by=None, claimed_at=None,
                             claimed_from=None)
        body = f"{frm} → {to}"
        self.queue.add_note(task_id, body, author=author, role=role_name, kind="transition",
                            data={"from": frm, "to": to})
        if comment:
            self.queue.add_note(task_id, comment, author=author, role=role_name,
                                kind="review" if role_name.startswith("review") else "comment")
        self._changed(task.project, to)
        done = self.queue.get(task_id)
        st_to, st_from = wf.states.get(to), wf.states.get(frm)
        if st_to is not None and st_to.terminal and not (st_from is not None and st_from.terminal):
            self._mark_ready(done, wf)
            if not (done.ext or {}).get("pr_url"):
                # nothing to merge: tickets that depend on it may start (with a
                # pull request they wait for the merge, ext.pr_state MERGED)
                self.queue.merge_ext(task_id, resolved=True)
                done = self.queue.get(task_id)
            self._run_terminal_hooks(done)
        return done

    def _mark_ready(self, task, wf: Workflow) -> None:
        """A ticket whose PR a ``publish: draft_pr`` role opened as a draft
        reached a final state (the review approved it): mark the PR ready for
        review.  A failure is noted on the ticket, never raised."""
        ext = task.ext or {}
        branch = ext.get("branch")
        # the last role on the ticket is the reviewer: ask the workflow's branch roles
        drafts = any(r.git == "branch" and r.publish == "draft_pr" for r in wf.roles.values())
        if not (branch and ext.get("pr_url") and drafts):
            return
        try:
            with self._git_lock:
                forge.set_draft(self.project_path(task.project), branch, False)
        except Exception as exc:
            log.warning("marking the PR of %s ready failed: %s", task.id, exc)
            self.queue.add_note(task.id, f"could not mark the pull request ready for review: {exc}",
                                author="tracker", kind="comment")
            return
        self.queue.add_note(task.id, f"marked the pull request ready for review: {ext['pr_url']}",
                            author="tracker", kind="publish")

    def _run_terminal_hooks(self, task) -> None:
        def run():
            for fn in list(self.on_terminal):
                try:
                    fn(task)
                except Exception:
                    log.exception("terminal hook failed for %s", task.id)
        if self.on_terminal:
            threading.Thread(target=run, name=f"terminal-{task.id[:8]}", daemon=True).start()

    def terminal_tasks(self, project: str) -> list:
        """The tickets of *project* in a terminal state."""
        wf = self.workflow(project)
        return [t for t in self.queue.list(project=project)
                if (st := wf.states.get(t.status)) is not None and st.terminal]

    def release(self, task_id: str, author: str = "", reason: str = "") -> object:
        """Give a claimed ticket back (to the first state its role takes)."""
        task = self._task(task_id)
        role = self.role_of(task)
        if role is None or task.status != role.working:
            raise TrackerError(f"task {task_id} is not claimed", 409)
        back = (task.ext or {}).get("claimed_from") or role.takes[0]
        return self.transition(task_id, to=back, author=author,
                               comment=reason and f"released: {reason}")

    # ------------------------------------------------------------------
    # Publishing
    # ------------------------------------------------------------------

    def publish(self, task_id: str, *, draft: bool | None = None) -> dict:
        """Push the ticket's branch from the project repo to the forge and,
        for ``publish: pr``/``draft_pr`` roles, open its pull request."""
        task = self._task(task_id)
        ext = task.ext or {}
        branch = ext.get("branch")
        if not branch:
            raise TrackerError(f"task {task_id} has no branch")
        repo = self.project_path(task.project)
        wf = self.workflow(task.project)
        role = wf.roles.get(ext.get("role", "")) or next(
            (r for r in wf.roles.values() if r.git == "branch"), None)
        mode = role.publish if role else "push"
        base = ext.get("base") or self.base_branch(task.project, wf)
        with self._git_lock:
            if not forge.branch_exists(repo, branch):
                raise NoChanges(f"branch {branch} is not in {repo} (nothing committed)")
            ahead = forge.commits_ahead(repo, base, branch)
            if ahead == 0:
                raise NoChanges(f"branch {branch} has no commit over {base}")
            result: dict = {"branch": branch, "base": base, "commits": ahead}
            if mode == "none":
                return result
            # commits pushed to the forge's copy of the branch meanwhile ("Update
            # branch" on the PR): merge them in so the push is a fast-forward
            try:
                synced = forge.sync_branch(repo, branch)
            except forge.BranchConflict as exc:
                raise BranchConflict(str(exc)) from exc
            if synced.get("merged"):
                result["synced"] = synced
                result["commits"] = forge.commits_ahead(repo, base, branch)
            forge.push_branch(repo, branch)
            result["pushed"] = True
            if mode in ("pr", "draft_pr"):
                body = self._pr_body(task)
                want_draft = (mode == "draft_pr") if draft is None else draft
                pr = forge.open_pr(repo, branch, base, task.title, body, draft=want_draft)
                if want_draft and not pr.get("created") and pr.get("isDraft") is False:
                    # an approved PR came back for more work (a conflict, a late
                    # change): a draft again until the next approval
                    forge.set_draft(repo, branch, True)
                    pr = {**pr, "isDraft": True}
                    result["redrafted"] = True
                result["pr"] = pr
                self.queue.merge_ext(task_id, pr_url=pr.get("url"), pr_number=pr.get("number"),
                                     pr_state=pr.get("state") or "OPEN")
        if result.get("synced"):
            self.queue.add_note(task_id, f"merged the forge's new commits on {branch} "
                                f"before pushing ({result['synced']['head']})",
                                author="tracker", kind="publish", data=result["synced"])
        ahead = result["commits"]
        self.queue.add_note(task_id, f"published {branch} ({ahead} commit(s))"
                            + (f": {result['pr']['url']}" if result.get("pr") else ""),
                            author="tracker", kind="publish", data=result)
        return result

    def sync_prs(self, project: str, *, max_age: float = 60.0) -> dict:
        """Record on each ticket of *project* the state of its pull request
        (``ext.pr_state``: OPEN, MERGED or CLOSED), read from the forge in one
        call.  Calls within *max_age* seconds of the last one are skipped."""
        now = time.monotonic()
        last = self._pr_synced.get(project)
        if last is not None and now - last < max_age:
            return {"skipped": True, "changed": 0}
        self._pr_synced[project] = now
        tickets = [t for t in self.queue.list(project=project)
                   if (t.ext or {}).get("branch") or (t.ext or {}).get("pr_number")]
        if not tickets:
            return {"changed": 0}
        with self._git_lock:
            prs = forge.list_prs(self.project_path(project))
        by_number = {p.get("number"): p for p in prs}
        by_branch: dict[str, dict] = {}
        for p in prs:   # gh lists newest first: keep a branch's newest PR
            by_branch.setdefault(p.get("headRefName", ""), p)
        changed = 0
        for t in tickets:
            ext = t.ext or {}
            pr = by_number.get(ext.get("pr_number")) or by_branch.get(ext.get("branch", ""))
            if not pr:
                continue
            values = {"pr_state": pr.get("state"), "pr_number": pr.get("number"),
                      "pr_url": pr.get("url")}
            if any(ext.get(k) != v for k, v in values.items()):
                self.queue.merge_ext(t.id, **values)
                changed += 1
        return {"changed": changed, "prs": len(prs)}

    def set_archived(self, task_id: str, archived: bool = True) -> object:
        """Hide a ticket from the board UI (``ext.archived``), or show it again."""
        self._task(task_id)
        self.queue.merge_ext(task_id, archived=True if archived else None)
        return self.queue.get(task_id)

    def archive_merged(self, project: str) -> list[str]:
        """Archive every ticket of *project* whose pull request is merged."""
        ids = [t.id for t in self.queue.list(project=project)
               if (t.ext or {}).get("pr_state") == "MERGED" and not (t.ext or {}).get("archived")]
        for tid in ids:
            self.queue.merge_ext(tid, archived=True)
        return ids

    def _pr_body(self, task) -> str:
        runs = [n for n in self.queue.notes(task.id) if n.kind == "run"]
        summary = runs[-1].body if runs else ""
        parts = [task.description or "", ""]
        if summary:
            parts += ["## Agent summary", "", summary, ""]
        parts.append(f"Tracker ticket `{task.id}` (project `{task.project}`).")
        return "\n".join(parts).strip()

    # ------------------------------------------------------------------
    # Task runs (ACAI runner roles)
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Ticket context (what the agent runs learned, see acai.tracker.context)
    # ------------------------------------------------------------------

    def context(self, task_id: str) -> dict:
        task = self._task(task_id)
        ext = task.ext or {}
        return {"text": ctxmod.read(self.projects_dir, task.project, task_id),
                "updated_at": ext.get("context_updated_at", ""),
                "run": ext.get("context_run", 0),
                # a rebuild releases the lock between runs: still busy then
                "busy": ctxmod.lock_for(task_id).locked() or ctxmod.progress(task_id) is not None,
                "progress": ctxmod.progress(task_id)}

    def set_context(self, task_id: str, text: str, author: str = "") -> dict:
        task = self._task(task_id)
        with ctxmod.lock_for(task_id):
            ctxmod.write(self.projects_dir, task.project, task_id, text)
            self.queue.merge_ext(task_id, context_updated_at=datetime.now(timezone.utc).isoformat(),
                                 context_by=author or "person")
        return self.context(task_id)

    def distill_run(self, task_id: str, llm, messages: list[dict], *, run: int = 0,
                    role: str = "", end_state: str = "") -> str:
        """Fold one run's conversation into the ticket's context (blocking:
        call it from a thread).  Returns the new context."""
        task = self._task(task_id)
        with ctxmod.lock_for(task_id):
            current = ctxmod.read(self.projects_dir, task.project, task_id)
            new = ctxmod.distill(llm, title=task.title, description=task.description or "",
                                 current=current, role=role, end_state=end_state,
                                 messages=messages)
            if new != current:
                ctxmod.write(self.projects_dir, task.project, task_id, new)
            self.queue.merge_ext(task_id, context_updated_at=datetime.now(timezone.utc).isoformat(),
                                 context_run=run, context_by="distill")
        log.info("context of %s: run %s distilled (%d -> %d chars)", task_id, run,
                 len(current), len(new))
        return new

    def children(self, task_id: str) -> list:
        """The tickets a split made of *task_id* (oldest first)."""
        task = self._task(task_id)
        kids = [t for t in self.queue.list(project=task.project)
                if getattr(t, "parent_task", None) == task_id]
        return sorted(kids, key=lambda t: t.created_at)

    def split(self, task_id: str, parts: list[dict], *, preamble: str = "", state: str = "",
              author: str = "", depends_on: list[str] | None = None) -> list:
        """Make child tickets of *task_id*, one per part, in *state*.  Each part
        waits for the one before it (merged, or done without a PR) unless it
        is marked parallel, and every part waits for *depends_on* (the tickets
        the parent waited for).  The shared plan text goes on each child as a note."""
        task = self._task(task_id)
        wf = self.workflow(task.project)
        state = state or wf.default_state
        ext = task.ext or {}
        prefix = ""
        m = re.match(r"^\s*(\[[^\]]{1,40}\])", task.title or "")
        if m:
            prefix = m.group(1) + " "
        made, prev = [], ""
        n = len(parts)
        for i, part in enumerate(parts, 1):
            title = part["title"]
            if prefix and not title.startswith("["):
                title = prefix + title
            desc = (f"{part['body']}\n\n" if part.get("body") else "") + (
                f"Part {i} of {n} of ticket {task.id} ({task.title}). The other parts are "
                "separate tickets: do only this one.")
            deps = [*(depends_on or []), *([prev] if prev and part.get("after_previous", True)
                                           else [])] or None
            child = self.create(task.project, title, desc, state=state,
                                priority=task.priority or 0,
                                labels=[*(ext.get("labels") or []), "split"],
                                author=author, depends_on=deps, parent=task.id)
            if preamble:
                self.queue.add_note(child.id, preamble, author=author, kind="plan")
            made.append(child)
            prev = child.id
        listed = "\n".join(f"- {c.id}: {c.title}" + (f" (after {c.depends_on})"
                                                       if c.depends_on else "") for c in made)
        self.queue.add_note(task.id, f"split into {len(made)} tickets:\n{listed}",
                            author=author, kind="comment", data={"children": [c.id for c in made]})
        self.queue.merge_ext(task.id, children=[c.id for c in made])
        return made

    # ------------------------------------------------------------------
    # Dependencies between tickets (ticket.depends_on: the claim waits for
    # each one to be merged, or finished with nothing to merge)
    # ------------------------------------------------------------------

    @staticmethod
    def plans(wf: Workflow, role: Role) -> bool:
        """*role* plans tickets (takes new ones, works off the branch): it
        names what a ticket depends on."""
        return wf.default_state in role.takes and role.git != "branch"

    @staticmethod
    def _dep_list(task) -> list[str]:
        return [d.strip() for d in (getattr(task, "depends_on", "") or "").split(",") if d.strip()]

    @staticmethod
    def _settled(task) -> bool:
        # as WorkQueue._deps_resolved: what the claim waits for
        ext = task.ext or {}
        return (task.status == "completed" or ext.get("pr_state") == "MERGED"
                or bool(ext.get("resolved")))

    def open_tickets(self, project: str, exclude: str = "") -> list:
        """The tickets of *project* other work may still depend on: not merged,
        not resolved, not archived (oldest first)."""
        out = [t for t in self.queue.list(project=project)
               if t.id != exclude and getattr(t, "kind", "ticket") == "ticket"
               and not self._settled(t) and not (t.ext or {}).get("archived")]
        return sorted(out, key=lambda t: t.created_at)

    def set_depends(self, task_id: str, ids: list[str], *, author: str = "") -> dict:
        """Make *task_id* wait for the tickets *ids* (full ids or prefixes of
        6+ characters, of the same project), on top of what it already waits
        for.  Unknown, ambiguous, settled and cycle-making ids are skipped and
        reported.  Returns ``{"added": [ids], "skipped": [reasons]}``."""
        task = self._task(task_id)
        tickets = self.queue.list(project=task.project)
        by_id = {t.id: t for t in tickets}
        current = self._dep_list(task)
        added: list[str] = []
        skipped: list[str] = []

        def reaches(start: str, goal: str) -> bool:
            seen, todo = set(), [start]
            while todo:
                cur = todo.pop()
                if cur == goal:
                    return True
                if cur in seen or cur not in by_id:
                    continue
                seen.add(cur)
                todo.extend(self._dep_list(by_id[cur]))
            return False

        for ref in ids:
            ref = ref.strip().lower()
            matches = [t for t in tickets if t.id.lower().startswith(ref)] if len(ref) >= 6 else []
            if len(matches) != 1:
                skipped.append(f"{ref}: {'no' if not matches else 'more than one'} ticket "
                               f"of {task.project} has that id")
                continue
            dep = matches[0]
            if dep.id == task.id:
                skipped.append(f"{ref}: the ticket itself")
            elif dep.id in current or dep.id in added:
                continue
            elif self._settled(dep):
                skipped.append(f"{dep.id[:12]}: already merged or done")
            elif reaches(dep.id, task.id):
                skipped.append(f"{dep.id[:12]}: it waits for this ticket (a cycle)")
            else:
                added.append(dep.id)
                # the graph the next cycle check walks includes this edge
                by_id[task.id] = task
                task.depends_on = ",".join(current + added)
        if added:
            self.queue.update(task_id, depends_on=",".join(current + added))
            listed = "\n".join(f"- {d[:12]}: {by_id[d].title}" for d in added)
            self.queue.add_note(task_id, "waits for these tickets to be merged before it is "
                                f"worked on:\n{listed}", author=author or "tracker",
                                kind="comment", data={"depends_on": added})
        if skipped:
            self.queue.add_note(task_id, "dependencies not recorded:\n"
                                + "\n".join(f"- {s}" for s in skipped),
                                author="tracker", kind="comment")
        return {"added": added, "skipped": skipped}

    def _depends_section(self, task, limit: int = 80) -> list[str]:
        """The planner's part of the prompt on dependencies: the other open
        tickets and how to name the ones this ticket needs merged first."""
        others = self.open_tickets(task.project, exclude=task.id)
        current = set(self._dep_list(task))
        lines = ["", "## Tickets this one depends on", "",
                 "Several tickets are worked on at the same time, each on its own branch from "
                 "master. If this ticket builds on code another open ticket adds or changes "
                 "(a function, a type, a file it creates, behavior it fixes), it must wait "
                 "for that ticket to be merged. Name each such ticket on a line "
                 "`DEPENDS: <ticket id>` (several: `DEPENDS: <id>, <id>`), before the STATE "
                 "line. ACAI holds this ticket until they are merged. Name only real code "
                 "dependencies, not tickets that merely touch the same area; leave the line "
                 "out when there are none."]
        if current:
            lines += ["", "It already waits for: " + ", ".join(d[:12] for d in current) + "."]
        if others:
            lines += ["", "The other open tickets (id, state, title):", ""]
            for t in others[:limit]:
                waits = self._dep_list(t)
                lines.append(f"- {t.id[:12]} [{t.status}] {t.title}"
                             + (" (waits for " + ", ".join(d[:12] for d in waits) + ")"
                                if waits else ""))
            if len(others) > limit:
                lines.append(f"- … and {len(others) - limit} more")
        else:
            lines += ["", "There are no other open tickets."]
        return lines

    def run_prompt(self, task, role: Role, worktree: str) -> str:
        """The user message of an ACAI agent working *role* on *task*."""
        ext = task.ext or {}
        lines = [f"# Ticket {task.id}: {task.title}", ""]
        if task.description:
            lines += [task.description, ""]
        labels = ext.get("labels") or []
        if labels:
            lines += [f"Labels: {', '.join(labels)}", ""]
        lines += [f"## Your role: {role.name}", "", role.goal.strip(), ""]
        context = ctxmod.read(self.projects_dir, task.project, task.id)
        if context.strip():
            lines += ["## What earlier runs on this ticket learned", "",
                      "Notes kept from the earlier agent runs (facts, decisions, what is done, "
                      "dead ends, what is open). Trust them, but check a fact before you "
                      "build on it if the code may have moved.", "", context.strip(), ""]
        history = [n for n in self.queue.notes(task.id)
                   if n.kind in ("comment", "plan", "review", "run")]
        if history:
            lines += ["## Ticket history (oldest first)", ""]
            # with a context, the latest notes are enough (reviews, the last summary)
            for n in history[-(6 if context.strip() else 12):]:
                who = n.author or "?"
                lines += [f"### {n.kind} by {who}" + (f" ({n.role})" if n.role else ""), "",
                          n.body.strip(), ""]
        if role.git == "branch":
            lines += ["## Where you work", "",
                      f"You are in a clone of the project at `{worktree}`, on branch "
                      f"`{ext.get('branch', '')}` (based on `{ext.get('base', '')}`, which ACAI "
                      "merged in before this run). Edit the files and leave your changes in "
                      "the working tree: when you finish, ACAI commits them (your final "
                      "summary is the commit message), pushes the branch, opens or updates "
                      "the pull request and waits for CI. Do not run git commit, merge, "
                      "rebase, checkout, stash, reset or push, and do not switch branches.", ""]
            conflicts = ext.get("merge_conflicts") or []
            if conflicts:
                lines += ["## Merge conflicts to resolve first", "",
                          f"Merging `{ext.get('base', '')}` into the branch conflicted. These "
                          "files hold conflict markers (`<<<<<<<`, `=======`, `>>>>>>>`):", "",
                          *[f"- `{f}`" for f in conflicts[:30]], "",
                          "Resolve each conflict by editing the file: keep what both sides "
                          "meant (never drop the base branch's changes; keep the blank lines "
                          "around headings and between sections), remove every marker, then "
                          "build and run the tests. ACAI concludes the merge when it commits; "
                          "it refuses while a marker is left.", ""]
        elif worktree:
            lines += ["## Where you work", "",
                      f"You are in a scratch clone of the project at `{worktree}`. "
                      "Changes there are discarded: your reply is what is kept.", ""]
        checks = self.checks_of(task.project, role) if role.git == "branch" else ""
        if checks:
            lines += ["## Checks", "",
                      "The work is checked with this command, run from the clone (run it "
                      "yourself before you finish; when it fails you get its output back):",
                      "", "```", checks, "```", ""]
        wf = self.workflow(task.project)
        lines += ["## Where the ticket goes next", "",
                  "You decide. The states (and the role that takes tickets there):", ""]
        for st in wf.targets_for(role):
            owner = wf.owner(st)
            desc = wf.states[st].description
            lines.append(f"- `{st}`" + (f": {desc}" if desc else "")
                         + (f" (taken by {owner.name})" if owner else
                            " (final)" if wf.states[st].terminal else " (no role: a person)"))
        default = role.next or wf.error_state
        split_at = wf.split_state()
        if split_at and split_at in wf.targets_for(role):
            nxt = role.next or wf.default_state
            lines += ["", "## Splitting a ticket that is too big", "",
                      "A ticket is too big when one focused pull request cannot do it, or when "
                      "a solver already failed on it (see the history). Then split it: write "
                      "the plan that all parts share first, then one section per part, each "
                      "starting with a line `PART: <short title>` followed by that part's own "
                      "plan (files, approach, tests). Each part must build, pass the tests and "
                      "be useful on its own; 2 to 5 parts. A part waits for the part before it "
                      "to be merged; write `PART (parallel): <title>` for one that does not "
                      "need it. End with `STATE: " + split_at + "`. ACAI makes one ticket per "
                      f"part (in `{nxt}`) and closes this one when they are all done."]
        if self.plans(wf, role):
            lines += self._depends_section(task)
        if role.give_up and role.give_up in wf.targets_for(role):
            lines += ["", f"If the ticket is too big to finish in this run, stop early: pick "
                      f"`{role.give_up}` and write what you learned, what works, what is left "
                      "and how you would split it. The planner then splits it into smaller "
                      "tickets."]
        lines += ["", f"If you cannot do the work, pick `{wf.error_state}` and say why.", "",
                  "When you are done, reply with a short summary: what you did, how you "
                  "verified it, and anything left open. End the reply with one line "
                  f"`STATE: <state>` naming where the ticket goes (without it: `{default}`)."]
        return "\n".join(lines)

    def finish(self, task_id: str, ok: bool, *, summary: str = "", error: str = "",
               agent: str = "", state: str = "", note: str = "", outcome: str = "") -> dict:
        """End an ACAI run of a tracker task: record its summary, publish the
        branch (``git: branch``) and move the ticket to the state the agent
        picked: *state* (from the run graph's Ticket Outcome node), else the
        last ``STATE: <name>`` line of *summary*, else the role's ``next``.
        A failed run, a failed publish or an unusable pick go to the error
        state.  *outcome* is the old name of *state*."""
        task = self._task(task_id)
        role = self.role_of(task)
        if role is None:
            return {}
        wf = self.workflow(task.project)
        if summary:
            kind = "plan" if role.name.startswith("plan") else "run"
            self.queue.add_note(task_id, summary, author=agent, role=role.name, kind=kind)
        if note:
            self.queue.add_note(task_id, note, author=agent, role=role.name, kind="comment")
        problems: list[str] = []
        picked = state or outcome or picked_state(summary)
        ext = task.ext or {}
        gave_up = int(ext.get("gave_up") or 0)
        if not ok and role.give_up and not gave_up:
            # first failure (cap, context, crash): back to re-plan / split
            target = role.give_up
            problems.append(f"the run failed{': ' + error if error else ''}; sent to "
                            f"{role.give_up} to be re-planned or split (once)")
            run_health.record("give_up", project=task.project, task_id=task_id,
                              agent=role.name, detail=f"failed run: {error}"[:300])
            error = ""
            self.queue.merge_ext(task_id, gave_up=gave_up + 1)
        elif not ok:
            target = wf.error_state
        elif picked:
            try:
                target = wf.resolve(role, picked)
                if wf.working_only(target):
                    raise WorkflowError(f"{target!r} only holds tickets a role works on")
                if not role.allows(target, wf.error_state):
                    raise WorkflowError(f"{role.name} may only pick "
                                        f"{', '.join(wf.targets_for(role))}")
            except WorkflowError as exc:
                problems.append(f"the agent picked {picked!r}: {exc}")
                target = role.next if role.next and role.allows(role.next) else wf.error_state
        else:
            target = role.next or wf.error_state
            if not role.next:
                problems.append("the agent named no next state and the role has no `next`")
        if ok and role.give_up and target in (role.give_up, wf.error_state) \
                and target != role.next:
            # the solver gives the ticket back: once to be re-planned, then a person
            if gave_up:
                if target == role.give_up:
                    problems.append(f"already sent back to {role.give_up} once: a person "
                                    "decides now")
                target = wf.error_state
            else:
                if target == wf.error_state:
                    problems.append(f"sent to {role.give_up} to be re-planned or split "
                                    "first (a second give-up goes to "
                                    f"{wf.error_state})")
                target = role.give_up
                self.queue.merge_ext(task_id, gave_up=1)
                run_health.record("give_up", project=task.project, task_id=task_id,
                                  agent=role.name, detail=f"picked {picked or target}")
        if ok and self.plans(wf, role) and target != wf.error_state:
            refs = depends_ids(summary)
            if refs:
                self.set_depends(task_id, refs, author=agent or role.name)
        split_at = wf.split_state()
        if ok and split_at and target == split_at:
            preamble, parts = split_parts(summary)
            if len(parts) < 2:
                problems.append(f"the agent picked {split_at} but wrote {len(parts)} "
                                "`PART: <title>` section(s); a split needs at least 2")
                target = role.next if role.next and role.allows(role.next) else wf.error_state
            else:
                child_state = role.next if role.next in wf.states else wf.default_state
                kids = self.split(task_id, parts[:8], preamble=preamble, state=child_state,
                                  author=agent or role.name,
                                  depends_on=self._dep_list(self._task(task_id)))
                run_health.record("split", project=task.project, task_id=task_id,
                                  agent=role.name,
                                  detail=", ".join(f"{k.id[:8]} {k.title}" for k in kids)[:500])
        result: dict = {}
        if (ok and target not in (wf.error_state, role.give_up, split_at) and role.git == "branch"
                and role.publish != "none"):
            try:
                result = self.publish(task_id)
            except TrackerError as exc:
                result = {"error": str(exc)}
                target = wf.error_state
            except Exception as exc:
                log.exception("publish of %s failed", task_id)
                result = {"error": f"{type(exc).__name__}: {exc}"}
                target = wf.error_state
        comment = "\n".join(x for x in [error, result.get("error", ""), *problems] if x)
        self.transition(task_id, to=target, author=agent, role_name=role.name, comment=comment)
        return {"state": target, **result}
