"""Workflows as Python: export a graph as code, import code as a graph.

Usage::

    acai workflow export --id plan-code-verify [--output plan.py]
    acai workflow import --file plan.py [--id new-id] [--trusted] [--dry_run]

See :mod:`acai.tasks.dsl` for the DSL.
"""

from __future__ import annotations

import json
import os

from argklass.command import ParentCommand


class WorkflowCmd(ParentCommand):
    """Export workflows as Python and import them back."""

    name: str = "workflow"

    @staticmethod
    def module():
        import acai.cli.workflow
        return acai.cli.workflow


def workflow_dirs(workspace: str) -> list[str]:
    import acai.workflows
    return [os.path.join(workspace, "workflows"), os.path.dirname(acai.workflows.__file__)]


def load_spec(workspace: str, wf_id: str) -> dict | None:
    for root in workflow_dirs(workspace):
        path = os.path.join(root, wf_id, "definition.json")
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                return json.load(f)
    return None


COMMANDS = WorkflowCmd
