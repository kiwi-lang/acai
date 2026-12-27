"""Forge side of a ticket: push its branch and open its pull request.

The project repository (``Project.path``) is a clone whose ``origin`` is the
forge (GitHub).  Task clones push their branch into that repository; the
tracker then pushes the branch on to ``origin`` and opens the pull request
with the ``gh`` CLI, which uses the machine's GitHub login.
"""

from __future__ import annotations

import json
import logging
import subprocess

log = logging.getLogger(__name__)


class ForgeError(RuntimeError):
    pass


def _run(args: list[str], cwd: str, timeout: int = 120, check: bool = True) -> str:
    res = subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    if check and res.returncode != 0:
        raise ForgeError(f"{' '.join(args[:3])} failed: {(res.stderr or res.stdout).strip()}")
    return res.stdout.strip()


def git(repo: str, *args: str, timeout: int = 120, check: bool = True) -> str:
    return _run(["git", *args], repo, timeout=timeout, check=check)


def default_branch(repo: str) -> str:
    ref = git(repo, "symbolic-ref", "--quiet", "refs/remotes/origin/HEAD", check=False)
    if ref:
        return ref.rsplit("/", 1)[-1]
    return git(repo, "branch", "--show-current", check=False) or "main"


def sync_base(repo: str, base: str) -> str:
    """Fetch ``origin`` and fast-forward the local *base* branch, so new
    task clones start from the forge's latest commit.  Returns the base
    commit.  Leaves the working tree alone when it is on another branch
    or dirty (the ref is still updated when it can be fast-forwarded)."""
    git(repo, "fetch", "--quiet", "origin", timeout=300)
    current = git(repo, "branch", "--show-current", check=False)
    if current == base:
        if not git(repo, "status", "--porcelain", "--untracked-files=no", check=False):
            git(repo, "merge", "--ff-only", "--quiet", f"origin/{base}", check=False)
    else:
        git(repo, "fetch", "--quiet", "origin", f"{base}:{base}", check=False)
    return git(repo, "rev-parse", "--short", base, check=False)


def branch_exists(repo: str, branch: str) -> bool:
    return bool(git(repo, "branch", "--list", branch, check=False))


def commits_ahead(repo: str, base: str, branch: str) -> int:
    out = git(repo, "rev-list", "--count", f"{base}..{branch}", check=False)
    return int(out) if out.isdigit() else 0


def push_branch(repo: str, branch: str, remote: str = "origin") -> None:
    git(repo, "push", "--quiet", "-u", remote, f"{branch}:{branch}", timeout=300)


def find_pr(repo: str, branch: str) -> dict | None:
    out = _run(["gh", "pr", "list", "--head", branch, "--state", "all",
                "--json", "number,url,state,isDraft", "--limit", "1"], repo, check=False)
    try:
        prs = json.loads(out or "[]")
    except ValueError:
        return None
    return prs[0] if prs else None


def open_pr(repo: str, branch: str, base: str, title: str, body: str,
            draft: bool = False) -> dict:
    """Open (or find) the pull request of *branch*.  Returns
    ``{number, url, state, isDraft, created}``."""
    pr = find_pr(repo, branch)
    if pr and pr.get("state") == "OPEN":
        return {**pr, "created": False}
    args = ["gh", "pr", "create", "--head", branch, "--base", base,
            "--title", title, "--body", body]
    if draft:
        args.append("--draft")
    url = _run(args, repo).splitlines()[-1].strip()
    pr = find_pr(repo, branch) or {"url": url}
    return {**pr, "created": True}


def pr_status(repo: str, branch: str) -> dict | None:
    """State, review decision and CI checks of the branch's pull request."""
    out = _run(["gh", "pr", "view", branch, "--json",
                "number,url,state,isDraft,reviewDecision,mergeable,statusCheckRollup"],
               repo, check=False)
    if not out:
        return None
    try:
        pr = json.loads(out)
    except ValueError:
        return None
    checks = []
    for c in pr.pop("statusCheckRollup", None) or []:
        checks.append({
            "name": c.get("name") or c.get("context", ""),
            "status": c.get("status", ""),
            "conclusion": c.get("conclusion") or c.get("state", ""),
            "url": c.get("detailsUrl") or c.get("targetUrl", ""),
        })
    pr["checks"] = checks
    return pr


def comment_pr(repo: str, branch: str, body: str) -> None:
    _run(["gh", "pr", "comment", branch, "--body", body], repo)
