"""Git on a ticket's branch, done by ACAI and not by the agent.

A ``git: branch`` role works in a task clone on the ticket's branch.  The
agent only edits files: ACAI brings the base branch in before the run starts
(:func:`merge_base`), and commits the work with the agent's summary as the
message when the run is over (:func:`commit_work`).  Agents got git wrong
often enough to cost whole review rounds (lython, 2026-12-28: lost blank
lines in merges, a status change instead of a commit, merges asked for by
the maintainer); none of it needs a model.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess

log = logging.getLogger(__name__)

#: git tools a branch-role run is not offered (ACAI commits, pushes and merges)
EXCLUDED_TOOLS = ("git_commit", "git_push", "git_worktree_add", "git_worktree_remove",
                  "ci_trigger", "ci_rerun", "ci_cancel")

_MARKER = re.compile(r"^(<<<<<<<|>>>>>>>)( |$)", re.M)


def _git(cwd: str, *args: str, timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True,
                          timeout=timeout)


def merging(clone: str) -> bool:
    """A merge is in progress in *clone* (MERGE_HEAD exists)."""
    return _git(clone, "rev-parse", "-q", "--verify", "MERGE_HEAD").returncode == 0


def unmerged(clone: str) -> list[str]:
    out = _git(clone, "diff", "--name-only", "--diff-filter=U").stdout
    return [x for x in out.splitlines() if x]


def merge_base(clone: str, base: str) -> dict:
    """Merge ``origin/<base>`` (the project repo's base branch, synced with the
    forge when the ticket was claimed) into the clone's branch.

    Returns ``{"merged": bool, "conflicts": [files], "error": str}``.  A clean
    merge is committed.  On a conflict the merge is left in progress with its
    markers: the agent resolves them by editing the files, and
    :func:`commit_work` concludes the merge.  A merge already in progress (a
    run that stopped half way) is left as it is."""
    if not clone or not base or not os.path.isdir(os.path.join(clone, ".git")):
        return {"merged": False, "conflicts": [], "error": ""}
    if merging(clone):
        return {"merged": False, "conflicts": unmerged(clone) or conflict_files(clone),
                "error": "", "in_progress": True}
    wip = ""
    if _git(clone, "status", "--porcelain").stdout.strip():
        # a reused clone holds what a killed run left uncommitted: commit it (ACAI
        # would have at the end of that run) whether or not the base moved, so a
        # run always starts on a clean tree that matches the branch
        done = commit_work(clone, "Work left by an interrupted run (committed by ACAI)")
        if done["error"]:
            return {"merged": False, "conflicts": [], "error": done["error"]}
        wip = done["commit"]
    extra: dict = {"wip": wip} if wip else {}
    # the project repo's copy of the branch may be ahead of this reused clone:
    # ACAI merged the base into it between runs (base sync), or the forge's
    # "Update branch" came in on a publish. Take it first, or the push that
    # ends the run is refused and the run's work never reaches the PR.
    branch = _git(clone, "branch", "--show-current").stdout.strip()
    if branch and _git(clone, "fetch", "--quiet", "origin", branch, timeout=300).returncode == 0 \
            and _git(clone, "merge-base", "--is-ancestor", "FETCH_HEAD", "HEAD").returncode != 0:
        up = _git(clone, "merge", "--no-edit", "-m",
                  f"Merge the project's copy of {branch} (by ACAI)", "FETCH_HEAD")
        if up.returncode != 0:
            files = unmerged(clone)
            if files:
                return {"merged": False, "conflicts": files, "error": "", **extra}
            _git(clone, "merge", "--abort")
            return {"merged": False, "conflicts": [], "error":
                    f"git merge origin/{branch}: {(up.stderr or up.stdout).strip()[:500]}", **extra}
        extra["synced"] = _git(clone, "rev-parse", "--short", "HEAD").stdout.strip()
    fetch = _git(clone, "fetch", "--quiet", "origin", base, timeout=300)
    if fetch.returncode != 0:
        return {"merged": False, "conflicts": [], "error": f"git fetch: {fetch.stderr.strip()}",
                **extra}
    ref = f"origin/{base}"
    if _git(clone, "merge-base", "--is-ancestor", ref, "HEAD").returncode == 0:
        return {"merged": False, "conflicts": [], "error": "", **extra}     # already contains it
    res = _git(clone, "merge", "--no-edit", "--no-ff", "-m",
               f"Merge {base} into the ticket branch (by ACAI)", ref)
    if res.returncode == 0:
        head = _git(clone, "rev-parse", "--short", "HEAD").stdout.strip()
        return {"merged": True, "conflicts": [], "error": "", "head": head, **extra}
    files = unmerged(clone)
    if files:
        return {"merged": False, "conflicts": files, "error": "", **extra}
    _git(clone, "merge", "--abort")
    return {"merged": False, "conflicts": [],
            "error": f"git merge {ref}: {(res.stderr or res.stdout).strip()[:500]}"}


def conflict_files(clone: str, files: list[str] | None = None) -> list[str]:
    """Files (of *files*, else of the changes in the clone) still holding conflict markers."""
    if files is None:
        out = _git(clone, "diff", "--name-only", "HEAD").stdout
        files = [x for x in out.splitlines() if x]
    left = []
    for f in files:
        path = os.path.join(clone, f)
        try:
            with open(path, encoding="utf-8", errors="replace") as fh:
                if _MARKER.search(fh.read()):
                    left.append(f)
        except OSError:
            continue
    return left


def commit_message(title: str, summary: str, task_id: str) -> str:
    """``<title>`` + the agent's summary (without its STATE line) + the ticket id."""
    head = (title or "ticket work").strip().splitlines()[0]
    if len(head) > 72:
        head = head[:69].rstrip() + "..."
    lines = [ln.rstrip() for ln in (summary or "").splitlines()
             if not re.match(r"^[\s>*_`#-]*STATE[*_`]*\s*[:=]", ln, re.I)]
    body = "\n".join(lines).strip()
    if len(body) > 4000:
        body = body[:4000].rstrip() + "\n[...]"
    parts = [head, ""]
    if body:
        parts += [body, ""]
    parts.append(f"Ticket: {task_id}")
    return "\n".join(parts)


def commit_work(clone: str, message: str) -> dict:
    """Commit everything the run changed (and conclude a merge in progress).

    Returns ``{"commit": sha|"", "error": str}``.  Refuses while conflict
    markers are left in the files the merge touched or the run changed."""
    if not clone or not os.path.isdir(os.path.join(clone, ".git")):
        return {"commit": "", "error": ""}
    in_merge = merging(clone)
    left = conflict_files(clone, unmerged(clone) if in_merge else None)
    if in_merge and not left:
        left = conflict_files(clone)
    if left:
        return {"commit": "", "error": "conflict markers are left in " + ", ".join(left[:10])}
    status = _git(clone, "status", "--porcelain").stdout.strip()
    if not status and not in_merge:
        return {"commit": "", "error": ""}
    add = _git(clone, "add", "-A")
    if add.returncode != 0:
        return {"commit": "", "error": f"git add: {add.stderr.strip()}"}
    res = _git(clone, "commit", "--no-verify", "-m", message)
    if res.returncode != 0 and "nothing to commit" not in res.stdout + res.stderr:
        return {"commit": "", "error": f"git commit: {(res.stderr or res.stdout).strip()[:500]}"}
    sha = _git(clone, "rev-parse", "--short", "HEAD").stdout.strip()
    return {"commit": sha, "error": ""}
