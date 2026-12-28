"""Project-learning nodes: turn what ticket runs keep rediscovering into the project guide.

``project_digest`` reads the project's saved ticket runs that the guide has not
seen yet and its tracker notes (:mod:`acai.improve.project_guide`), and gives a
digest of what repeats across tickets plus the current guide, as the context of
a *librarian* agent. ``save_project_guide`` takes the agent's reply (the whole
updated guide), checks it and writes ``workspace/projects/<p>/AGENTS.md``,
keeping the previous version and the diff. Blueprint: ``project-learn``.
"""

from __future__ import annotations

import asyncio
import os

from acai.tasks.nodes import Colors, NodeContext, NodeType, Pin, register

LEARN_COLOR = Colors.purple

_INSTRUCTIONS = """\
Update the project guide below from this digest. Keep what is still right, fix what the runs
contradict, and add what several tickets had to rediscover. Check facts in the code (cwd: {master})
before writing them. Reply with the whole updated guide in one ```markdown block."""


def _project(ctx: NodeContext) -> str:
    p = ctx.inputs.get("project") or ctx.data.get("project") or ""
    if not p:
        ticket = ctx.work.get("ticket") or {}
        p = ticket.get("project", "") if isinstance(ticket, dict) else ""
    if not p:
        p = ctx.work.get("project", "") or ""
    if not p:
        # a trigger's message: "lython" or "project: lython"
        msg = str(ctx.work.get("message", "") or "").strip()
        p = msg.split(":", 1)[-1].strip().split()[0] if msg else ""
    return str(p).strip()


def _queue(ctx: NodeContext):
    try:
        from acai.queue.work import WorkQueue

        return WorkQueue(ctx.graph.config.queue.url)
    except Exception:  # noqa: BLE001 - notes are optional
        return None


@register
class ProjectDigestNode(NodeType):
    """What repeats across a project's ticket runs: files, searches, commands, errors, notes.

    Config: ``project`` (or the pin, or the run's ticket / message), ``new_only``
    (default on: only runs the guide has not read yet), ``min_tickets`` (2),
    ``min_runs`` (3: fewer new runs give ``count`` 0 so the blueprint can stop).
    """

    type = "project_digest"
    label = "Project Digest"
    accent = LEARN_COLOR
    category = "Improve"
    description = "Digest a project's ticket runs for the guide"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_project", "project", Colors.amber, "left", pin_type="string"),
        Pin.data("data_context", "context", Colors.blue, "right", pin_type="message_list"),
        Pin.data("data_digest", "digest", Colors.green, "right", pin_type="string"),
        Pin.data("data_guide", "guide", Colors.green, "right", pin_type="string"),
        Pin.data("data_runs", "runs", Colors.green, "right", pin_type="json"),
        Pin.data("data_count", "count", Colors.pink, "right", pin_type="any"),
        Pin.data("data_project_out", "project_name", Colors.amber, "right", pin_type="string"),
    ]

    async def execute(self, ctx: NodeContext):
        from acai.improve import project_guide as pg

        project = _project(ctx)
        workspace = getattr(ctx.graph.config, "workspace", "") or ""
        empty = {"context": [], "digest": "", "guide": "", "runs": [], "count": 0,
                 "project_name": project}
        if not project or not workspace:
            yield {"type": "warning", "data": {"node_id": ctx.node_id,
                                               "message": "Project Digest: no project given"}}
            yield {"type": "output", "data": empty}
            return
        new_only = ctx.data.get("new_only", True) not in (False, "false", 0)
        min_runs = int(ctx.data.get("min_runs", 3) or 0)
        min_tickets = int(ctx.data.get("min_tickets", 2) or 2)
        queue = _queue(ctx)

        def build():
            state = pg.load_state(workspace, project) if new_only else {}
            runs = pg.iter_runs(workspace, project, skip=state.get("runs_seen", []))
            notes = pg.ticket_notes(queue, sorted({r.ticket for r in runs}))
            return pg.build_digest(runs, project, notes, min_tickets=min_tickets)

        digest = await asyncio.to_thread(build)
        guide = pg.load_guide(workspace, project, max_chars=10 ** 7)
        proj = None
        try:
            from acai.orchestrator.projects import ProjectStore

            proj = ProjectStore(os.path.join(workspace, "projects")).get(project)
        except Exception:  # noqa: BLE001
            pass
        master = getattr(proj, "path", "") or ""
        text = pg.format_digest(digest, master)
        if digest.runs < min_runs:
            why = (f"{digest.runs} new ticket run(s) of {project} since the last pass "
                   f"(at least {min_runs} needed): guide unchanged.")
            yield {"type": "event", "data": {"event_type": "token", "data": {"token": why}}}
            yield {"type": "output", "data": {**empty, "digest": text, "guide": guide,
                                              "runs": digest.run_keys, "_final_text": why,
                                              "_final_reasoning": ""}}
            return
        current = guide.strip() or "(no guide yet: write the first one)"
        message = (f"{_INSTRUCTIONS.format(master=master or '(unknown)')}\n\n{text}\n\n"
                   f"# Current guide ({pg.guide_path(workspace, project)})\n\n{current}")
        yield {"type": "output", "data": {
            "context": [{"role": "user", "content": message}], "digest": text, "guide": guide,
            "runs": digest.run_keys, "count": digest.runs, "project_name": project}}


@register
class SaveProjectGuideNode(NodeType):
    """Write the librarian's guide to ``workspace/projects/<p>/AGENTS.md``.

    Refused (the old guide stays, a warning says why) when the reply is not a
    guide: too short, no heading, or less than half the old one. Each save keeps
    the previous guide and the diff under ``guide-history/``. The runs read are
    remembered either way unless the save was refused, so they are not digested twice.
    """

    type = "save_project_guide"
    label = "Save Project Guide"
    accent = LEARN_COLOR
    category = "Improve"
    description = "Save the updated project guide (with history)"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_reply", "reply", Colors.blue, "left", pin_type="message", optional=False),
        Pin.data("data_project", "project", Colors.amber, "left", pin_type="string"),
        Pin.data("data_runs", "runs", Colors.green, "left", pin_type="json"),
        Pin.data("data_result", "result", Colors.green, "right", pin_type="json"),
    ]

    async def execute(self, ctx: NodeContext):
        from acai.improve import project_guide as pg

        reply = ctx.inputs.get("reply", "")
        text = reply.get("content", "") if isinstance(reply, dict) else str(reply or "")
        project = _project(ctx)
        workspace = getattr(ctx.graph.config, "workspace", "") or ""
        guide = pg.extract_guide(text)
        source = getattr(getattr(ctx.graph, "audit", None), "request_id", "") or ""
        res = await asyncio.to_thread(pg.save_guide, workspace, project, guide,
                                      ctx.inputs.get("runs") or [], source)
        if res["status"] == "rejected":
            yield {"type": "warning", "data": {"node_id": ctx.node_id,
                                               "message": f"Save Project Guide: {res['reason']}"}}
            summary = f"Guide of {project} not changed: {res['reason']}."
        elif res["status"] == "unchanged":
            summary = f"Guide of {project}: nothing to change."
        else:
            summary = (f"Guide of {project} updated (+{res['added']} / -{res['removed']} lines). "
                       f"Diff: {res['diff']}")
        yield {"type": "event", "data": {"event_type": "project_guide", "data": {
            "node_id": ctx.node_id, "project": project, **res}}}
        yield {"type": "event", "data": {"event_type": "token", "data": {"token": summary}}}
        yield {"type": "output", "data": {"result": res, "_final_text": summary,
                                          "_final_reasoning": ""}}
