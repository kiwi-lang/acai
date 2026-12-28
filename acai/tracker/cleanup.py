"""Hard clean-up of a finished ticket.

A ticket that reaches a terminal state (``done``) no longer needs anything
it ran in: its task clones (``<repo parent>/.task-clones/task-<id8>-*``), its
sandbox container (``acai-sandbox-ephemeral-task-<id>``) and the checkpoint of
its run conversation.  The work itself is on the ticket's branch and in its
pull request, which are kept.
"""

from __future__ import annotations

import glob
import logging
import os
import shutil
import subprocess

log = logging.getLogger(__name__)


def _runtime() -> str:
    for candidate in ("podman", "docker"):
        if shutil.which(candidate):
            return candidate
    return ""


def leftovers(task_id: str, project_path: str) -> dict:
    """What a ticket left behind: its clone directories and its container."""
    clones: list[str] = []
    if project_path:
        base = os.path.join(os.path.dirname(os.path.abspath(project_path)), ".task-clones")
        clones = sorted(p for p in glob.glob(os.path.join(base, f"task-{task_id[:8]}*"))
                        if os.path.isdir(p))
    container = ""
    rt = _runtime()
    if rt:
        name = f"acai-sandbox-ephemeral-task-{task_id}"
        res = subprocess.run([rt, "container", "exists", name] if rt == "podman"
                             else [rt, "inspect", name],
                             capture_output=True, text=True, timeout=30)
        if res.returncode == 0:
            container = name
    return {"clones": clones, "container": container}


def hard_clean(task_id: str, project_path: str, chat=None) -> dict:
    """Remove the clones, container and run checkpoint of *task_id*.
    Returns what was removed."""
    found = leftovers(task_id, project_path)
    removed: dict = {"clones": [], "container": ""}
    if found["container"]:
        rt = _runtime()
        subprocess.run([rt, "rm", "-f", found["container"]],
                       capture_output=True, text=True, timeout=60)
        removed["container"] = found["container"]
    for path in found["clones"]:
        try:
            shutil.rmtree(path)
            removed["clones"].append(path)
        except Exception as exc:
            log.warning("could not remove clone %s of %s: %s", path, task_id, exc)
    if chat is not None:
        try:
            conv = f"ephemeral-task-{task_id}"
            if chat.load_checkpoint(conv) is not None:
                chat.clear_checkpoint(conv)
                removed["checkpoint"] = conv
        except Exception:
            log.exception("checkpoint clean-up of %s", task_id)
    if removed["clones"] or removed["container"]:
        log.info("hard clean of %s: %s", task_id, removed)
    return removed
