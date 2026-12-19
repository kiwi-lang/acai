"""Turn a Python (DSL) file into a workflow graph.

Usage::

    acai workflow import --file plan.py [--id new-id] [--trusted] [--dry_run]

Without ``--trusted`` the file is interpreted, not run: only DSL statements
are accepted.  ``--trusted`` runs it as Python (loops, helpers), so use it
only on your own files.  The graph is saved to
``<workspace>/workflows/<id>/definition.json`` (``--dry_run`` prints it).
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass

from argklass import argument
from argklass.command import Command

from acai.cli import CommonArguments


@dataclass
class ImportArgs(CommonArguments):
    file: str = argument(default=None, help="the Python file")
    id: str = argument(default=None, help="save under this id (default: the code's id)")
    trusted: bool = argument(default=False, action="store_true",
                             help="run the file as Python instead of interpreting the DSL")
    dry_run: bool = argument(default=False, action="store_true",
                             help="print the graph JSON, save nothing")


class Import(Command):
    """Turn a Python (DSL) file into a workflow graph."""

    name = "import"
    Arguments = ImportArgs

    @staticmethod
    def execute(args) -> int:
        from acai.cli import setup
        from acai.tasks.dsl import DSLError, exec_python, parse_python
        from acai.tasks.typecheck import typecheck

        if not args.file:
            print("error: --file is required", file=sys.stderr)
            return 1
        with open(args.file, encoding="utf-8") as f:
            source = f.read()
        config, _ = setup(args)
        base = None
        if args.id:
            # the graph this replaces: unchanged edges keep their ids
            from acai.cli.workflow import load_spec
            base = load_spec(config.workspace, args.id)
        try:
            spec = exec_python(source, args.file) if args.trusted else parse_python(source, base=base)
        except DSLError as exc:
            print(f"{args.file}: {exc}", file=sys.stderr)
            return 2
        if args.id:
            spec["id"] = args.id
        diags = typecheck(spec)
        for d in diags:
            print(f"{d.get('severity', '?')}: {d.get('message', d)}", file=sys.stderr)
        if any(d.get("severity") == "error" for d in diags):
            return 3
        if args.dry_run:
            print(json.dumps(spec, indent=2, ensure_ascii=False))
            return 0
        wf_dir = os.path.join(config.workspace, "workflows", spec["id"])
        os.makedirs(wf_dir, exist_ok=True)
        path = os.path.join(wf_dir, "definition.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(spec, f, indent=2, ensure_ascii=False)
        print(f"saved {path}", file=sys.stderr)
        return 0


COMMANDS = Import
