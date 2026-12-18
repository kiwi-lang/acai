"""Print a workflow as Python (DSL code).

Usage::

    acai workflow export --id plan-code-verify [--output plan.py] [--style code|builder]
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

from argklass import argument
from argklass.command import Command

from acai.cli import CommonArguments


@dataclass
class ExportArgs(CommonArguments):
    id: str = argument(default=None, help="workflow id (workspace first, then built-ins)")
    output: str = argument(default=None, help="write the code here instead of stdout")
    style: str = argument(default="auto", help="auto (code form when possible) | code | builder")


class Export(Command):
    """Print a workflow as Python."""

    name = "export"
    Arguments = ExportArgs

    @staticmethod
    def execute(args) -> int:
        from acai.cli import setup
        from acai.cli.workflow import load_spec
        from acai.tasks.dsl import to_python
        from acai.tasks.nodes import migrate_spec

        if not args.id:
            print("error: --id is required", file=sys.stderr)
            return 1
        config, _ = setup(args)
        spec = load_spec(config.workspace, args.id)
        if spec is None:
            print(f"error: workflow {args.id!r} not found", file=sys.stderr)
            return 1
        migrate_spec(spec)
        from acai.tasks.dsl import DSLError
        try:
            code = to_python(spec, style=args.style)
        except DSLError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(code)
            print(f"wrote {args.output}", file=sys.stderr)
        else:
            sys.stdout.write(code)
        return 0


COMMANDS = Export
