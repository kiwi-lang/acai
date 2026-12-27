"""Print a project's board."""

from __future__ import annotations

from dataclasses import dataclass

from argklass import argument
from argklass.command import Command


@dataclass
class BoardArgs:
    project: str = argument(default="", help="project name")
    url: str = argument(default="", help="ACAI API base")
    all: bool = argument(default=False, action="store_true", help="list every ticket (default: 10 per state)")


class TrackerBoard(Command):
    """Tickets of a project, by state."""

    name = "board"
    Arguments = BoardArgs

    @staticmethod
    def execute(args) -> int:
        from acai.tracker.client import TrackerClient
        board = TrackerClient(args.url).board(args.project)
        for state, tasks in board["columns"].items():
            print(f"{state} ({len(tasks)})")
            for t in tasks if args.all else tasks[:10]:
                extra = "  " + t["pr_url"] if t.get("pr_url") else ""
                who = f"  @{t['assigned_to']}" if t.get("assigned_to") else ""
                print(f"  {t['id']}  p{t['priority']:<3} {t['title'][:90]}{who}{extra}")
            if not args.all and len(tasks) > 10:
                print(f"  ... {len(tasks) - 10} more")
        return 0


COMMANDS = TrackerBoard
