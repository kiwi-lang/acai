"""Create tickets from the checkbox items of a TODO file."""

from __future__ import annotations

import os
from dataclasses import dataclass

from argklass import argument
from argklass.command import Command


@dataclass
class ImportArgs:
    project: str = argument(default="", help="project name")
    file: str = argument(default="TODO", help="TODO file, relative to the project path")
    state: str = argument(default="", help="state of the new tickets (default: workflow default)")
    label: str = argument(default="todo", help="label added to every ticket")
    dry_run: bool = argument(default=False, action="store_true", help="print the tickets, create nothing")
    url: str = argument(default="", help="ACAI API base")


class ImportTodo(Command):
    """Tickets from a TODO file (open ``* [ ]`` items; skips ones already imported)."""

    name = "import_todo"
    Arguments = ImportArgs

    @staticmethod
    def execute(args) -> int:
        from acai.tracker.client import TrackerClient
        from acai.tracker.todo import description, parse

        client = TrackerClient(args.url)
        proj = next((p for p in client.projects() if p["name"] == args.project), None)
        if proj is None:
            print(f"error: no project {args.project!r}")
            return 1
        path = args.file if os.path.isabs(args.file) else os.path.join(proj["path"], args.file)
        rel = os.path.relpath(path, proj["path"])
        with open(path, encoding="utf-8") as f:
            items = [i for i in parse(f.read()) if not i.done]
        existing = set()
        for tasks in client.board(args.project, brief=False)["columns"].values():
            for t in tasks:
                src = (t.get("ext") or {}).get("source", "")
                if src:
                    existing.add(src)
        made = skipped = 0
        for it in items:
            source = f"{rel}:{it.section}:{' '.join(it.text.split())[:80]}"
            if source in existing:
                skipped += 1
                continue
            labels = [args.label, it.section.split(" (")[0].lower()] if args.label else []
            if args.dry_run:
                print(f"- {it.title}")
                made += 1
                continue
            client.create(args.project, it.title, description(it, rel), state=args.state,
                          labels=labels, author="import_todo", source=source)
            made += 1
        verb = "would be created" if args.dry_run else "created"
        print(f"{len(items)} open items, {made} tickets {verb}, {skipped} already there")
        return 0


COMMANDS = ImportTodo
