"""Play an ACAI role of a project's workflow: claim tickets and run them."""

from __future__ import annotations

from dataclasses import dataclass

from argklass import argument
from argklass.command import Command


@dataclass
class AgentArgs:
    project: str = argument(default="", help="project name")
    role: str = argument(default="solver", help="workflow role (runner: acai)")
    task: str = argument(default="", help="claim this ticket first")
    once: bool = argument(default=False, action="store_true", help="work one ticket and stop")
    max_tasks: int = argument(default=0, help="stop after N tickets (0: no limit)")
    poll: float = argument(default=60.0, help="seconds each claim waits for a ticket to arrive")
    name: str = argument(default="", help="assignee name (default acai-<role>@<host>)")
    url: str = argument(default="", help="ACAI API base")
    verbose: bool = argument(default=False, action="store_true", help="print tool results too")


class TrackerAgent(Command):
    """Claim tickets for a role and run them with its ACAI agent."""

    name = "agent"
    Arguments = AgentArgs

    @staticmethod
    def execute(args) -> int:
        from acai.tracker.agent import work
        if not args.project:
            print("error: --project is required")
            return 1
        return work(args.project, args.role, url=args.url, name=args.name, once=args.once,
                    max_tasks=args.max_tasks, poll=args.poll, task_id=args.task,
                    verbose=args.verbose)


COMMANDS = TrackerAgent
