"""Run the tracker MCP server on stdio (for Claude Code and other MCP clients)."""

from __future__ import annotations

from dataclasses import dataclass

from argklass import argument
from argklass.command import Command


@dataclass
class McpArgs:
    url: str = argument(default="", help="ACAI API base (default $ACAI_URL or http://127.0.0.1:5050/agent)")
    agent: str = argument(default="", help="name recorded on claims and notes (default claude-code / claude:<role>)")
    project: str = argument(default="", help="scope to one project (with --role)")
    role: str = argument(default="", help="scope to one workflow role: only its queue and goal")


class TrackerMcp(Command):
    """Tracker MCP server (stdio)."""

    name = "mcp"
    Arguments = McpArgs

    @staticmethod
    def execute(args) -> int:
        from acai.tracker.mcp_server import main
        main(args.url, args.agent, args.project, args.role)
        return 0


COMMANDS = TrackerMcp
