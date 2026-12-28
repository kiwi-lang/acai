"""Tool usage statistics per agent, with suggestions.

Usage::

    acai audit tool-stats                       # every agent
    acai audit tool-stats --agent coder --days 7
    acai audit tool-stats --backfill            # re-read every outcome.json first
    acai audit tool-stats --json
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

from argklass import argument
from argklass.command import Command

from acai.cli import CommonArguments, setup


@dataclass
class ToolStatsArguments(CommonArguments):
    agent: str = argument(default="", help="only this agent")
    project: str = argument(default="", help="only runs of this project")
    days: float = argument(default=0, help="only runs of the last N days (0 = all)")
    limit: int = argument(default=0, help="rows per agent (0 = all)")
    backfill: bool = argument(default=False, action="store_true", help="ingest every outcome.json in the audit dir first")
    json: bool = argument(default=False, action="store_true", help="print JSON")


class ToolStats(Command):
    """Which tools each agent is given, uses, fails with or lacks."""

    name = "tool-stats"

    Arguments = ToolStatsArguments

    @staticmethod
    def execute(args) -> int:
        from acai.utils import tool_stats

        config, _ = setup(args)
        audit_dir = config.audit.dir
        if not os.path.isdir(audit_dir):
            print(f"No audit directory at {audit_dir}.")
            return 1
        if args.backfill:
            n = tool_stats.backfill(audit_dir)
            print(f"ingested {n} runs")
        conn = tool_stats.connect(tool_stats.db_path(audit_dir))
        try:
            rep = tool_stats.report(conn, agent=args.agent, project=args.project, days=args.days)
        finally:
            conn.close()
        if args.json:
            print(json.dumps(rep, indent=2))
        else:
            print(tool_stats.format_report(rep, limit=args.limit))
        return 0


COMMANDS = ToolStats
