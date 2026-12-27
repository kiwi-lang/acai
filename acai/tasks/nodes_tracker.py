"""Tracker nodes: what a ticket role's run graph (its ``blueprint``) knows.

The task runner (``POST /tasks/{id}/run``) puts the ticket of a tracker
role run in ``work["ticket"]``: id, title, description, project, role, the
clone it works in (``worktree``), its ``branch`` and ``base``, and the
``checks`` command (the role's, else the project's).  Outside a tracker run
every output is empty, so a blueprint that uses it still runs in the editor.
"""

from __future__ import annotations

from acai.tasks.nodes import Colors, NodeContext, NodeType, Pin, register

TRACKER_COLOR = "#2f855a"
#: where a Ticket Outcome node leaves its result for the task runner
TICKET_RESULT_KEY = "ticket_result"

_FIELDS = (
    ("id", Colors.amber), ("title", Colors.amber), ("description", Colors.amber),
    ("project", Colors.amber), ("role", Colors.amber), ("worktree", Colors.green),
    ("branch", Colors.green), ("base", Colors.green), ("checks", Colors.green),
)


@register
class TicketNode(NodeType):
    type = "ticket"
    label = "Ticket"
    accent = TRACKER_COLOR
    category = "Tracker"
    description = ("The ticket this run works on: its clone, branch and the checks "
                   "command (empty outside a tracker run)")
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        *[Pin.data(f"data_{name}", name, color, "right", pin_type="string")
          for name, color in _FIELDS],
        Pin.data("data_has_checks", "has_checks", Colors.cyan, "right", pin_type="bool"),
    ]

    async def execute(self, ctx: NodeContext):
        ticket = ctx.work.get("ticket") or {}
        out = {name: str(ticket.get(name, "") or "") for name, _ in _FIELDS}
        out["has_checks"] = bool(out["checks"].strip())
        yield {"type": "output", "data": out}


@register
class TicketOutcomeNode(NodeType):
    """Pick the state the ticket goes to after this run (any state of the
    workflow; ``error`` = the workflow's error state, ``ok`` = the role's
    ``next``), with a note for the ticket history.  It wins over the
    ``STATE:`` line of the agent's reply."""

    type = "ticket_outcome"
    label = "Ticket Outcome"
    accent = TRACKER_COLOR
    category = "Tracker"
    description = "Pick the ticket's next state (error = the error state) and leave a note"
    pins = [
        Pin.exec_in(),
        Pin.exec_out(),
        Pin.data("data_state", "state", Colors.amber, "left", pin_type="string"),
        Pin.data("data_note", "note", Colors.amber, "left", pin_type="string"),
    ]

    async def execute(self, ctx: NodeContext):
        state = str(ctx.inputs.get("state") or ctx.data.get("state")
                    or ctx.data.get("outcome") or "").strip()     # outcome: before 12-28
        note = str(ctx.inputs.get("note") or ctx.data.get("note") or "")
        if state:
            ctx.work[TICKET_RESULT_KEY] = {"state": state, "note": note}
        yield {"type": "event", "data": {"event_type": "info", "data": {
            "message": f"ticket goes to: {state or '(the agent picks)'}"}}}
        yield {"type": "output", "data": {}}
