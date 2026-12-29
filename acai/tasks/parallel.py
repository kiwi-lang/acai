"""Which command-running tool calls of one round may run at the same time.

A model often sends several independent commands in one reply (two test programs, a
test and a grep). They used to run one after the other, like every ``execute`` tool:
on lython (2026-12-29) about 1.5 tool calls were in flight for ~3.7 agents, most of
them single-threaded test binaries on a 20-core box.

:func:`exec_kind` sorts a call:

* ``""`` — not a command tool, or one that may change files (heredocs, ``sed -i``,
  ``cp``/``mv``/``rm``, redirections into the tree, mutating ``git``, installs,
  ``kill``...), or a script: it runs alone, in its place, as before.
* ``"build"`` — a direct build-tool invocation (``make``, ``ninja``, ``cmake --build``,
  ``cargo build``, ``code_build``...): it may run next to commands, but not next to
  another build (two ``ninja`` in one build dir break it). A wrapper script that
  builds (lython-build.sh) takes its own lock and counts as a plain command.
* ``"run"`` — anything else that runs: may share a batch with other runs, reads and
  one build.

The planner (:meth:`acai.tasks.graph.TaskGraph.plan_tool_batches`) keeps writes and
commands apart, so an edit followed by a build in one reply keeps its order.

:class:`SerialRunNudge` notices rounds that each ran one command with no edit between
and tells the model, a few times per run, that it could send them together.
"""

from __future__ import annotations

import json
import re

#: commands of one round run at most this many at a time (each may use several cores,
#: and the sandbox memory cap is shared)
EXEC_PARALLEL_LIMIT = 4

#: tools that run a command given in ``command`` (shell) or picked by the tool (code_*)
_COMMAND_TOOLS = {"shell_bash", "shell_run", "code_run_tests", "code_lint", "code_typecheck"}
_BUILD_TOOLS = {"code_build"}

_WRITE_RES = [
    re.compile(r"<<"),                                           # heredoc: file or stdin script
    re.compile(r"\bsed\b[^|;&]*\s-[a-zA-Z]*i"),                 # sed -i
    re.compile(r"\bperl\b[^|;&]*\s-[a-zA-Z]*i"),
    re.compile(r"(^|[;&|(\s])(cp|mv|rm|rmdir|mkdir|touch|chmod|chown|ln|truncate|patch|"
               r"install|dd|unzip|tar|kill|pkill|killall|rsync|shred)\s"),
    re.compile(r"\bgit\s+(-C\s+\S+\s+)?(add|commit|checkout|switch|reset|restore|stash|apply|am|"
               r"rebase|merge|cherry-pick|rm|mv|clean|pull|fetch|push|tag|worktree|submodule|"
               r"branch\s+-[dDmMf]|config)\b"),
    re.compile(r"\b(pip3?|uv|npm|yarn|pnpm|conan|apt|apt-get|cargo)\s+(install|uninstall|ci|add|"
               r"remove|update|upgrade)\b"),
    re.compile(r"\bpython[0-9.]*\s+(-\w+\s+)*-c\s"),             # python -c: may write anything
    re.compile(r"\bpython[0-9.]*\s+-\s"),                        # python - (script on stdin)
]
#: a redirection target: > file, >> file, &> file, 1> file (not >&2, 2>&1)
_REDIRECT_RE = re.compile(r"(?:^|[^<>&0-9])(?:[0-9]?|&)>>?\s*([^\s;&|()<>]+)")
_TEE_RE = re.compile(r"\btee\s+(?:-a\s+)?([^\s;&|]+)")
_SCRATCH = ("/dev/", "/tmp/", "/proc/")

_BUILD_RE = re.compile(r"(^|[;&|(\s])(make|ninja|gmake)(\s|$)|\bcmake\s+--build\b|"
                       r"\bcargo\s+build\b|\bgo\s+build\b|\b(npm|yarn|pnpm)\s+(run\s+)?build\b|"
                       r"\bmeson\s+compile\b|\bbazel\s+build\b")


def command_writes(command: str) -> bool:
    """True when *command* may change files outside the scratch folders (or other
    processes): it then runs alone."""
    c = command or ""
    if any(r.search(c) for r in _WRITE_RES):
        return True
    for m in _REDIRECT_RE.finditer(c):
        target = m.group(1)
        if target.startswith("&"):
            continue
        if not target.startswith(_SCRATCH):
            return True
    for m in _TEE_RE.finditer(c):
        if not m.group(1).startswith(_SCRATCH):
            return True
    return False


def is_build_command(command: str) -> bool:
    return bool(_BUILD_RE.search(command or ""))


def _args_of(args: object) -> dict:
    if isinstance(args, dict):
        return args
    if isinstance(args, str):
        try:
            v = json.loads(args)
            return v if isinstance(v, dict) else {}
        except ValueError:
            return {}
    return {}


def exec_kind(name: str, args: object) -> str:
    """``"run"``, ``"build"`` or ``""`` (runs alone) for a call of tool *name*."""
    a = _args_of(args)
    if name in _BUILD_TOOLS:
        return "build"
    if name not in _COMMAND_TOOLS:
        return ""
    command = str(a.get("command") or "")
    if name.startswith("shell_") and not command.strip():
        return ""
    if command and command_writes(command):
        return ""
    return "build" if is_build_command(command) else "run"


# -- the nudge -----------------------------------------------------------

#: a command that runs tests or the program under work (the calls worth sending together)
_RUN_RE = re.compile(r"ctest|_test\b|\btests?\b|pytest|\brvm\b|/bin/|\./\S+|lython-check|"
                     r"lython-test|npm\s+test|cargo\s+test|go\s+test")

NUDGE_TEXT = (
    "[harness] Your last {n} rounds each ran one command, with no edit between them. "
    "Commands that don't depend on each other run at the same time when you send them "
    "in the same reply (several shell_bash calls, or one `ctest -R 'a|b|c'` / "
    "lython-test.sh with several targets), and a long suite can run with "
    "shell_bash(background=true) while you keep reading. Group them from now on.")


class SerialRunNudge:
    """Counts consecutive rounds of exactly one test/run command (no write between);
    :meth:`after_round` returns the note when a streak reaches *streak*, at most
    *max_notes* times per run."""

    def __init__(self, streak: int = 3, max_notes: int = 2) -> None:
        self.streak = streak
        self.max_notes = max_notes
        self.count = 0
        self.notes = 0

    def after_round(self, calls: list[tuple[str, object]]) -> str:
        if self.notes >= self.max_notes:
            return ""
        lone_run = False
        if len(calls) == 1:
            name, args = calls[0]
            a = _args_of(args)
            command = str(a.get("command") or "")
            lone_run = (exec_kind(name, a) == "run" and name != "shell_wait"
                        and (name == "code_run_tests" or bool(_RUN_RE.search(command))))
        if not lone_run:
            self.count = 0
            return ""
        self.count += 1
        if self.count < self.streak:
            return ""
        self.count = 0
        self.notes += 1
        return NUDGE_TEXT.format(n=self.streak)
