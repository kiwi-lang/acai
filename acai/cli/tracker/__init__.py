"""Ticket tracker: project workflows, ACAI role agents, the MCP server.

Usage::

    acai tracker board --project lython
    acai tracker agent --project lython --role solver [--once]
    acai tracker import_todo --project lython --file TODO [--state backlog]
    acai tracker mcp                       # stdio MCP server for Claude Code
"""

from __future__ import annotations

from argklass.command import ParentCommand


class TrackerCmd(ParentCommand):
    """Tickets, workflows and role agents."""

    name: str = "tracker"

    @staticmethod
    def module():
        import acai.cli.tracker
        return acai.cli.tracker


COMMANDS = TrackerCmd
