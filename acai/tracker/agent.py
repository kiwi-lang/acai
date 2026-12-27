"""Play an ACAI role of a project workflow: claim a ticket, run it, repeat.

The run itself happens in the server (``POST /tasks/{id}/run``): a task
clone on the ticket's branch, the role's agent and goal, then publish and
the workflow transition.  This loop only claims and follows the events.
"""

from __future__ import annotations

import socket
import sys

from acai.tracker.client import TrackerClient


def _print(*a) -> None:
    print(*a, flush=True)


def follow(events, out=_print, verbose: bool = False) -> dict:
    """Print a compact trace of a run's events; returns the last task_status."""
    status: dict = {}
    for ev in events:
        kind, data = ev.get("event", ""), ev.get("data") or {}
        if kind.endswith("tool_start"):
            out(f"  · {data.get('tool_name', '')} {str(data.get('args', ''))[:140]}")
        elif kind.endswith("tool_end") and verbose:
            out(f"    → {str(data.get('result_preview', ''))[:200]}")
        elif kind in ("error", "info", "warning"):
            out(f"  [{kind}] {data.get('message', data)}")
        elif kind == "task_status":
            status = data
    return status


def work(project: str, role: str, *, url: str = "", name: str = "", once: bool = False,
         max_tasks: int = 0, poll: float = 60, task_id: str = "",
         verbose: bool = False) -> int:
    client = TrackerClient(url)
    wf = client.workflow(project)
    r = wf["roles"].get(role)
    if r is None:
        _print(f"error: no role {role!r} in {project}'s workflow ({', '.join(wf['roles'])})")
        return 1
    if r["runner"] != "acai":
        _print(f"error: role {role!r} is played by an external agent (runner: {r['runner']})")
        return 1
    name = name or f"acai-{role}@{socket.gethostname()}"
    done = 0
    while True:
        # looping: the server holds the claim until a ticket arrives (or poll s)
        task = client.claim(project, role, name, task_id=task_id,
                            wait=0 if (once or task_id) else poll)
        task_id = ""
        if task is None:
            if once:
                _print(f"no ticket waiting for {role} in {project}")
                return 0
            continue
        _print(f"[{role}] {task['id']} {task['title']}  (branch {task.get('branch') or '-'})")
        try:
            status = follow(client.run(task["id"]), verbose=verbose)
        except KeyboardInterrupt:
            _print("interrupted: the server marks the run failed")
            return 130
        except Exception as exc:
            _print(f"  run failed: {exc}")
            status = {}
        view = client.view(task["id"])
        t = view["task"]
        tr = status.get("tracker") or {}
        _print(f"  → {t['status']}" + (f"  PR {t['pr_url']}" if t.get("pr_url") else "")
               + (f"  ({tr['error']})" if tr.get("error") else ""))
        done += 1
        if once or (max_tasks and done >= max_tasks):
            return 0


if __name__ == "__main__":       # python -m acai.tracker.agent <project> <role>
    sys.exit(work(sys.argv[1], sys.argv[2], once=True))
