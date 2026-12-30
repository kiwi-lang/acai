"""Forge side of a ticket: push its branch and open its pull request.

The project repository (``Project.path``) is a clone whose ``origin`` is the
forge (GitHub).  Task clones push their branch into that repository; the
tracker then pushes the branch on to ``origin`` and opens the pull request
with the ``gh`` CLI, which uses the machine's GitHub login.
"""

from __future__ import annotations

import json
import logging
import os
import re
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


class BranchConflict(ForgeError):
    """The forge's copy of a branch has commits that do not merge cleanly
    into the local branch."""

    def __init__(self, branch: str, files: list[str]):
        self.branch, self.files = branch, files
        listed = ", ".join(files[:10]) + (" ..." if len(files) > 10 else "")
        super().__init__(f"the forge's {branch} has commits that conflict with the local "
                         f"branch ({listed or 'see git merge-tree'}): merge them by hand")


def _rc(args: list[str], cwd: str, env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=120, env=env)


def sync_branch(repo: str, branch: str, remote: str = "origin") -> dict:
    """Bring into the local *branch* the commits the forge has on it and the
    local branch lacks (someone pressed "Update branch" on the pull request,
    or pushed to it), so the push that follows is a fast-forward.

    The merge is done without a working tree (``git merge-tree``), so the
    project repo's checkout is never touched.  Returns ``{"remote": bool,
    "merged": bool, ...}``; raises :class:`BranchConflict` when the two
    sides do not merge cleanly (nothing is changed then)."""
    if not git(repo, "ls-remote", "--heads", remote, f"refs/heads/{branch}", timeout=120):
        return {"remote": False, "merged": False}
    tracking = f"refs/remotes/{remote}/{branch}"
    git(repo, "fetch", "--quiet", remote, f"+refs/heads/{branch}:{tracking}", timeout=300)
    local = git(repo, "rev-parse", f"refs/heads/{branch}")
    theirs = git(repo, "rev-parse", tracking)
    if _rc(["git", "merge-base", "--is-ancestor", theirs, local], repo).returncode == 0:
        return {"remote": True, "merged": False}        # nothing new on the forge
    res = merge_into(repo, branch, theirs, f"Merge {remote}/{branch} into {branch}", local=local)
    return {"remote": True, **res}


def merge_into(repo: str, branch: str, theirs: str, message: str, *, local: str = "") -> dict:
    """Merge the commit *theirs* into the local *branch* without a working
    tree (``git merge-tree``): the project repo's checkout is never touched.
    Returns ``{"merged": bool, "fast_forward": bool, "head": sha8}``
    (``merged`` False: *branch* already contains it); raises
    :class:`BranchConflict` when the two sides do not merge cleanly (nothing
    is changed then)."""
    local = local or git(repo, "rev-parse", f"refs/heads/{branch}")
    theirs = git(repo, "rev-parse", theirs)
    if _rc(["git", "merge-base", "--is-ancestor", theirs, local], repo).returncode == 0:
        return {"merged": False, "fast_forward": False, "head": local[:8]}
    checked_out = f"branch refs/heads/{branch}" in git(repo, "worktree", "list", "--porcelain",
                                                       check=False).splitlines()
    if checked_out:
        raise ForgeError(f"{branch} is checked out in {repo}: merge {theirs[:8]} there by hand")
    if _rc(["git", "merge-base", "--is-ancestor", local, theirs], repo).returncode == 0:
        git(repo, "update-ref", f"refs/heads/{branch}", theirs, local)
        return {"merged": True, "fast_forward": True, "head": theirs[:8]}
    res = _rc(["git", "merge-tree", "--write-tree", "--name-only", "--no-messages",
               local, theirs], repo)
    lines = res.stdout.splitlines()
    if res.returncode == 1:
        raise BranchConflict(branch, [x for x in lines[1:] if x])
    if res.returncode != 0 or not lines:
        raise ForgeError(f"git merge-tree failed: {(res.stderr or res.stdout).strip()}")
    env = dict(os.environ)
    if not git(repo, "config", "user.name", check=False):
        env.setdefault("GIT_AUTHOR_NAME", "acai tracker")
        env.setdefault("GIT_COMMITTER_NAME", "acai tracker")
    if not git(repo, "config", "user.email", check=False):
        env.setdefault("GIT_AUTHOR_EMAIL", "tracker@acai.local")
        env.setdefault("GIT_COMMITTER_EMAIL", "tracker@acai.local")
    res = _rc(["git", "commit-tree", lines[0], "-p", local, "-p", theirs, "-m", message],
              repo, env=env)
    if res.returncode != 0:
        raise ForgeError(f"git commit-tree failed: {res.stderr.strip()}")
    merge = res.stdout.strip()
    git(repo, "update-ref", f"refs/heads/{branch}", merge, local)
    return {"merged": True, "fast_forward": False, "head": merge[:8]}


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


def list_prs(repo: str, limit: int = 500) -> list[dict]:
    """Every pull request of the repo (open, merged and closed) as
    ``{number, url, state, headRefName}``: one ``gh`` call for a whole board."""
    out = _run(["gh", "pr", "list", "--state", "all", "--limit", str(limit),
                "--json", "number,url,state,headRefName"], repo, check=False)
    try:
        prs = json.loads(out or "[]")
    except ValueError:
        return []
    return prs if isinstance(prs, list) else []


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


def set_draft(repo: str, branch: str, draft: bool) -> None:
    """Turn the branch's pull request into a draft (*draft*) or mark it ready
    for review (``gh pr ready [--undo]``)."""
    _run(["gh", "pr", "ready", branch, *(["--undo"] if draft else [])], repo)


def pr_status(repo: str, branch: str) -> dict | None:
    """State, review decision and CI checks of the branch's pull request."""
    out = _run(["gh", "pr", "view", branch, "--json",
                "number,url,state,isDraft,reviewDecision,mergeable,headRefOid,baseRefName,"
                "statusCheckRollup"],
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


#: check conclusions that do not fail a pull request
CHECK_OK = ("SUCCESS", "SKIPPED", "NEUTRAL")


def _job_log(repo: str, job_id: str) -> str:
    """The raw log of a GitHub Actions job. ``gh run view --log-failed`` gives
    nothing for the jobs of a reusable workflow ("build / build-wasm"), so it
    falls back to the jobs API, which serves every job's log."""
    out = _run(["gh", "run", "view", "--job", job_id, "--log-failed"], repo,
               timeout=180, check=False)
    if out.strip():
        return out
    return _run(["gh", "api", f"repos/{{owner}}/{{repo}}/actions/jobs/{job_id}/logs"], repo,
                timeout=180, check=False)


#: lines that say why a job failed, best first
_FAIL_KEYS = [
    re.compile(r"(\berror:|\bError \d+|fatal error|undefined reference|FAILED:|\*\*\*Failed|"
               r"\*\*\*Exception|Timeout\b|SUMMARY: \w+Sanitizer|ERROR: \w+Sanitizer|"
               r"WARNING: ThreadSanitizer|runtime error:|Segmentation|SIGSEGV|SIGABRT|"
               r"terminate called|Traceback|REQUIRE|CHECK\(|assert|Assertion|The following tests FAILED)"),
    re.compile(r"(error|Error|ERROR|FAILED|Failed|failed|FAIL)"),
]
#: lines that look like failures but are a program's own log output or noise
_NOISE = re.compile(r"^(\[[A-Z]\] |\[\d+/\d+\] |In file included from|\s*from /|##\[warning\]|"
                    r".*\bsystem_error\b|.*Deprecation Warning|\s*Compatibility with CMake|"
                    r".*\.\.\.+\s+Passed\b|\s*Start\s+\d+: )")
#: a sanitizer report: keep its first frames, they name the leak or the bad access
_SANITIZER = re.compile(r"(ERROR: \w+Sanitizer|WARNING: ThreadSanitizer|runtime error:|^(Direct|Indirect) leak of)")


def failed_log(repo: str, url: str, max_lines: int = 60) -> str:
    """The lines that matter of a failed GitHub Actions job (its URL ends in
    ``/job/<id>``): compiler errors, failed tests and sanitizer reports first
    (with a line of context after each), then other error lines, each once,
    then the end of the log."""
    m = re.search(r"/job/(\d+)", url or "")
    if not m:
        return ""
    out = _job_log(repo, m.group(1))
    lines = []
    for raw in out.splitlines():
        # "<job>\t<step>\t<timestamp> <text>" (gh run view) or "<timestamp> <text>" (API)
        text = raw.split("\t", 2)[-1]
        text = re.sub(r"^\ufeff?\d{4}-\d\d-\d\dT[\d:.]+Z\s?", "", text)
        lines.append(text.rstrip())
    if not any(ln.strip() for ln in lines):
        return "(the job log could not be read)"
    hits, seen = [], set()
    for keys in _FAIL_KEYS:
        for i, ln in enumerate(lines):
            if len(hits) >= max_lines:
                break
            if _NOISE.match(ln) or not keys.search(ln) or ln.strip() in seen:
                continue
            seen.add(ln.strip())
            hits.append(ln)
            if keys is not _FAIL_KEYS[0]:
                continue
            # context after a strong hit: one line, or a sanitizer report's frames
            more = 14 if _SANITIZER.search(ln) else 1
            for nxt in lines[i + 1:i + 1 + more]:
                if not nxt.strip() or _NOISE.match(nxt) or nxt.strip() in seen:
                    if more == 1:
                        break
                    continue
                seen.add(nxt.strip())
                hits.append(nxt)
    rest = sum(1 for ln in lines if not _NOISE.match(ln) and _FAIL_KEYS[1].search(ln)
               and ln.strip() not in seen)
    if rest:
        hits.append(f"[... {rest} more matching lines]")
    # the API log goes on past the failure (post-job cleanup): end at the last ##[error]
    end = max((i for i, ln in enumerate(lines) if ln.startswith("##[error]")), default=len(lines) - 1)
    tail = lines[max(0, end - 14):end + 1]
    return "\n".join(hits + ["-- end of the log --"] + tail)


def conflicting_files(repo: str, base: str, branch: str) -> list[str]:
    """Files *branch* conflicts in when merged with ``origin/<base>`` (after a fetch)."""
    git(repo, "fetch", "--quiet", "origin", timeout=300, check=False)
    res = _rc(["git", "merge-tree", "--write-tree", "--name-only", "--no-messages",
               f"origin/{base}", f"origin/{branch}"], repo)
    if res.returncode != 1:
        return []
    return [x for x in res.stdout.splitlines()[1:] if x]
