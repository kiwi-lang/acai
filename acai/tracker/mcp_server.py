"""Tracker MCP server (stdio): the ACAI ticket tracker for outside agents.

Claude Code (or any MCP client) uses it to read a project's workflow and
board, claim tickets for a role, read a ticket's branch diff and pull
request, leave notes and finish its role by naming the ticket's next state.

    claude mcp add acai-tracker -- /opt/acai/.venv/bin/acai tracker mcp
    claude mcp add lython-reviewer -- /opt/acai/.venv/bin/acai tracker mcp --project lython --role reviewer

Without --project/--role it exposes the whole tracker (admin).  With them it is
one agent's endpoint: only that role's queue and goal.

It talks to the ACAI server over HTTP (``--url`` / ``ACAI_URL``, default
``http://127.0.0.1:5050/agent``).
"""

from __future__ import annotations

import json
import os

from acai.tracker.client import TrackerClient, TrackerClientError

INSTRUCTIONS = """\
ACAI ticket tracker. Each project has a workflow: ticket states and roles
(planner, solver, reviewer, ...). Some roles are played by ACAI agents (local
models), others by you. To work a role: tracker_workflow(project) to read the
roles and their goals, tracker_claim(project, role) to take the next ticket,
do the role's goal, then tracker_finish(task_id, state, comment) naming the
state the ticket goes to next (workflow "targets"). A reviewer reads tracker_diff and tracker_task(pr=true)
(CI checks) and comments on what must change. Leave findings as notes
(tracker_note) so the next agent sees them."""


def _dump(obj) -> str:
    return json.dumps(obj, indent=1, ensure_ascii=False, default=str)


def build_server(url: str = "", agent: str = ""):
    from mcp.server.mcpserver import MCPServer

    client = TrackerClient(url)
    me = agent or os.environ.get("ACAI_TRACKER_AGENT", "claude-code")
    server = MCPServer("acai-tracker", instructions=INSTRUCTIONS)

    def call(fn, *a, **kw) -> str:
        try:
            return _dump(fn(*a, **kw))
        except TrackerClientError as exc:
            return _dump({"error": str(exc)})
        except Exception as exc:   # connection refused, ...
            return _dump({"error": f"{type(exc).__name__}: {exc}"})

    @server.tool()
    def tracker_projects() -> str:
        """List the projects of the ACAI tracker (name, repo, local path)."""
        def go():
            return [{k: p.get(k) for k in ("name", "repo_url", "path", "language")}
                    for p in client.projects()]
        return call(go)

    @server.tool()
    def tracker_workflow(project: str) -> str:
        """The project's workflow: its states and its roles (goal, who runs
        it, the states it takes tickets from, where it can send them)."""
        return call(client.workflow, project)

    @server.tool()
    def tracker_board(project: str) -> str:
        """The project's tickets grouped by state (id, title, priority,
        assignee, branch, pull request)."""
        return call(client.board, project, True)

    @server.tool()
    def tracker_task(task_id: str, pr: bool = False) -> str:
        """A ticket with its history (notes: plans, run summaries, reviews,
        transitions). pr=true adds the pull request state and its CI checks."""
        return call(client.view, task_id, pr)

    @server.tool()
    def tracker_create(project: str, title: str, description: str,
                       state: str = "", priority: int = 0,
                       labels: list[str] | None = None) -> str:
        """Create a ticket. state defaults to the workflow's default state.
        Higher priority is claimed first. Write a description another agent
        can act on: the problem, where it is, how to verify."""
        return call(client.create, project, title, description, state=state,
                    priority=priority, labels=labels or [], author=me)

    @server.tool()
    def tracker_claim(project: str, role: str, task_id: str = "") -> str:
        """Claim the next ticket for a role (or the given task_id): it moves
        to the role's working state and is assigned to you. Returns null
        when no ticket is waiting for that role."""
        return call(client.claim, project, role, me, task_id)

    @server.tool()
    def tracker_diff(task_id: str, stat_only: bool = False) -> str:
        """The ticket branch's commits and diff against its base branch."""
        return call(client.diff, task_id, stat_only)

    @server.tool()
    def tracker_note(task_id: str, body: str, kind: str = "comment") -> str:
        """Add a note to a ticket (kind: comment | plan | review)."""
        return call(client.note, task_id, body, me, "", kind)

    @server.tool()
    def tracker_finish(task_id: str, state: str, comment: str = "") -> str:
        """Finish your role on a claimed ticket: *state* is where it goes next
        (any of the workflow's "targets"; "error" = its error state). The
        comment is stored as a note (a review's findings: be specific)."""
        return call(client.transition, task_id, outcome=state, author=me, comment=comment)

    @server.tool()
    def tracker_move(task_id: str, state: str, comment: str = "") -> str:
        """Move a ticket to a state by hand (triage, unblocking)."""
        return call(client.transition, task_id, to=state, author=me, comment=comment)

    @server.tool()
    def tracker_release(task_id: str, reason: str = "") -> str:
        """Give back a ticket you claimed without finishing it."""
        return call(client.release, task_id, me, reason)

    @server.tool()
    def tracker_publish(task_id: str) -> str:
        """Push the ticket's branch to the forge and open its pull request
        (done automatically when an ACAI solver finishes)."""
        return call(client.publish, task_id)

    @server.tool()
    def tracker_update(task_id: str, title: str = "", description: str = "",
                       priority: int = -1) -> str:
        """Edit a ticket's title, description or priority."""
        fields: dict = {}
        if title:
            fields["title"] = title
        if description:
            fields["description"] = description
        if priority >= 0:
            fields["priority"] = priority
        return call(client.update, task_id, **fields)

    return server


def build_role_server(project: str, role: str, url: str = "", agent: str = ""):
    """An MCP server for one agent: one project, one workflow role.  It only
    shows that role's queue, its goal and the states it can send tickets to."""
    from mcp.server.mcpserver import MCPServer

    client = TrackerClient(url)
    me = agent or os.environ.get("ACAI_TRACKER_AGENT", f"claude:{role}")
    wf = client.workflow(project)
    if role not in wf["roles"]:
        raise SystemExit(f"no role {role!r} in {project}'s workflow ({', '.join(wf['roles'])})")
    r = wf["roles"][role]
    targets: dict = wf.get("targets") or {s: "" for s in wf["states"]}
    allowed = r.get("targets") or []
    if allowed:   # the role may only send tickets to these (and the error state)
        targets = {st: o for st, o in targets.items()
                   if st in allowed or st == wf.get("error_state")}
    takes = r.get("takes") or []
    target_doc = "; ".join(
        f"{st}" + (f" ({wf['states'][st].get('description')})" if wf["states"][st].get("description") else "")
        + (f" → {owner}" if owner else "") for st, owner in targets.items())

    instructions = (
        f"You are the {role} of project {project} (workflow {wf['name']}).\n\n"
        f"Your goal:\n{r.get('goal', '').strip()}\n\n"
        + (f"You take tickets in state(s) {', '.join(takes)}. my_queue shows what waits for you; "
           f"next_ticket claims one (state → {r.get('working')}). Finish each claimed ticket with "
           f"finish(task_id, state, comment), naming where it goes next: {target_doc}. "
           f"Leave findings as notes. To keep working as tickets arrive, loop: "
           f"wait_for_ticket (blocks until one is there and claims it) → work it → finish → "
           f"wait_for_ticket again; stop when it returns null twice in a row or when asked to."
           if takes else
           "You take no tickets: you file new ones with create_ticket (they start in "
           f"{wf['default_state']}).")
    )
    server = MCPServer(f"acai-{project}-{role}", instructions=instructions)

    def call(fn, *a, **kw) -> str:
        try:
            return _dump(fn(*a, **kw))
        except TrackerClientError as exc:
            return _dump({"error": str(exc)})
        except Exception as exc:
            return _dump({"error": f"{type(exc).__name__}: {exc}"})

    def _mine(t: dict) -> bool:
        return (t.get("ext") or {}).get("claimed_by") == me and \
            (t.get("ext") or {}).get("role") == role

    @server.tool()
    def my_role() -> str:
        """Your role in this project: goal, the states you take tickets from, and
        the states you can send a ticket to (with the role that takes each)."""
        return _dump({"project": project, "role": role, "agent": me, **r,
                      "targets": targets, "error_state": wf.get("error_state")})

    if takes:
        @server.tool()
        def my_queue(limit: int = 20) -> str:
            """Tickets for you: the ones you claimed and have not finished, then
            the ones waiting for your role (highest priority first)."""
            def go():
                cols = client.board(project, brief=False)["columns"]
                brief = lambda t: {k: t.get(k) for k in (  # noqa: E731
                    "id", "title", "status", "priority", "branch", "pr_url", "labels")}
                mine = [brief(t) for t in cols.get(r["working"], []) if _mine(t)]
                waiting = [brief(t) for s in takes for t in cols.get(s, [])]
                waiting.sort(key=lambda t: -t["priority"])
                return {"claimed_by_you": mine, "waiting": waiting[:limit],
                        "waiting_total": len(waiting)}
            return call(go)

        @server.tool()
        def next_ticket(task_id: str = "") -> str:
            """Claim the next ticket waiting for you (or task_id). Returns it,
            or null when nothing waits."""
            def go():
                t = client.claim(project, role, me, task_id)
                return client.view(t["id"], pr=True) if t else None
            return call(go)

        @server.tool()
        async def wait_for_ticket(minutes: float = 10) -> str:
            """Wait for a ticket to reach you, then claim it (same as next_ticket,
            but blocks up to *minutes*, at most 60). Returns the ticket, or null
            when none arrived in that time (call it again to keep waiting)."""
            import asyncio

            secs = max(1.0, min(float(minutes or 10), 60.0)) * 60

            def go():
                t = client.claim(project, role, me, wait=secs)
                return client.view(t["id"], pr=True) if t else None
            return await asyncio.to_thread(call, go)

        @server.tool()
        def finish(task_id: str, state: str, comment: str = "") -> str:
            """Finish a ticket you claimed: *state* is where it goes next (one of
            my_role's targets). Put your findings in the comment: specific and
            actionable."""
            if state not in targets and state != "error":
                return _dump({"error": f"state must be one of {list(targets)}"})
            return call(client.transition, task_id, outcome=state, author=me,
                        comment=comment, role=role)

        @server.tool()
        def release(task_id: str, reason: str = "") -> str:
            """Give back a ticket you claimed without finishing it."""
            return call(client.release, task_id, me, reason)

    @server.tool()
    def ticket(task_id: str, pr: bool = True) -> str:
        """A ticket with its history (plans, run summaries, reviews) and, with
        pr=true, its pull request and CI checks."""
        return call(client.view, task_id, pr)

    @server.tool()
    def diff(task_id: str, stat_only: bool = False) -> str:
        """The ticket branch's commits and diff against its base branch."""
        return call(client.diff, task_id, stat_only)

    @server.tool()
    def note(task_id: str, body: str) -> str:
        """Add a note to a ticket (seen by the next agent working on it)."""
        return call(client.note, task_id, body, me, role, "comment")

    @server.tool()
    def create_ticket(title: str, description: str, priority: int = 0,
                      labels: list[str] | None = None) -> str:
        """File a new ticket in this project: the problem, where it is, how to verify."""
        return call(client.create, project, title, description, priority=priority,
                    labels=labels or [], author=me)

    return server


def main(url: str = "", agent: str = "", project: str = "", role: str = "") -> None:
    if project and role:
        build_role_server(project, role, url, agent).run("stdio")
    else:
        build_server(url, agent).run("stdio")
