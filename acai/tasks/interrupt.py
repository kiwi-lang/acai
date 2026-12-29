"""Stop ticket runs at their next tool round, so a server restart loses nothing.

A ticket run saves a checkpoint at the start of every tool round (the model's
reply and the tool calls it asked for, before they run). When a restart is
requested, :func:`request_stop` is set; the next ticket run to reach that point
raises :class:`RunInterrupted` right after the checkpoint is written. The server
then keeps the run's conversation and checkpoint and gives the ticket back; the
next run of it, after the restart, resumes there (the tool calls run then).

The flag is per process: a new server starts with it cleared.
"""

from __future__ import annotations

import threading

_stop = threading.Event()


class RunInterrupted(BaseException):
    """Unwinds a ticket run stopped at a round boundary for a restart.

    A ``BaseException`` (like ``CancelledError`` and ``RunParked``) so the
    ``except Exception`` blocks between the tool loop and the server (node
    failure handlers, tool error handlers) let it through.
    """

    def __init__(self, conversation: str = "", tool_round: int = 0):
        super().__init__(f"stopped at tool round {tool_round} for a restart ({conversation})")
        self.conversation = conversation
        self.tool_round = tool_round


def request_stop() -> None:
    """Ticket runs stop at their next tool round (after its checkpoint is saved)."""
    _stop.set()


def clear() -> None:
    """Let runs go on again (a cancelled restart)."""
    _stop.clear()


def requested() -> bool:
    return _stop.is_set()
