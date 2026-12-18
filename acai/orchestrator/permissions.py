"""Permission rules: allow / ask / deny per tool and per argument.

A rule is ``{"tool": glob, "match": glob, "action": allow|ask|deny}`` plus
optional ``project`` (only in that project) and ``reason``.  ``tool`` is
matched against the tool name, ``match`` against the call's *subjects*:

* shell-like tools (an argument named ``command`` / ``cmd`` / ``script``):
  each sub-command of the command line, split on ``;``, ``&&``, ``||``,
  ``|``, newlines and ``$(...)`` / backticks, so ``ls && rm -rf /`` is
  checked as ``ls`` and ``rm -rf /``;
* file tools (``path``, ``file_path``, ``directory``, ...): the path;
* ``url`` arguments: the URL;
* anything else: the empty subject (only ``match: "*"`` matches it).

For each subject the **last** matching rule wins (so a later specific rule
overrides an earlier broad one); over all subjects the strictest result
wins (deny > ask > allow).  No matching rule → the hook's default.

Rules come from the hook config, then ``<workspace>/permissions.json``
(where "Always allow" / "Never" answers are saved).
"""

from __future__ import annotations

import fnmatch
import json
import logging
import os
import re
import shlex
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable

log = logging.getLogger(__name__)

ACTIONS = ("allow", "ask", "deny")
_STRICTNESS = {"allow": 0, "ask": 1, "deny": 2}

_SHELL_ARGS = ("command", "cmd", "script", "commands")
_PATH_ARGS = ("path", "file_path", "filepath", "file", "directory", "dir", "cwd", "target",
              "dest", "destination", "src", "source")
_URL_ARGS = ("url", "uri", "endpoint")

#: CLIs whose second word is a sub-command (``git push``): remembered rules
#: keep both words.
_SUBCOMMAND_CLIS = {"git", "npm", "pnpm", "yarn", "pip", "pip3", "uv", "docker", "podman",
                    "cargo", "go", "kubectl", "systemctl", "apt", "apt-get", "brew", "gh",
                    "conda", "poetry", "make", "terraform", "helm"}


@dataclass
class Rule:
    tool: str = "*"
    match: str = "*"
    action: str = "ask"
    project: str = ""
    reason: str = ""
    source: str = ""
    created: float = field(default_factory=time.time)

    @classmethod
    def of(cls, raw: Any, source: str = "") -> "Rule | None":
        if isinstance(raw, Rule):
            return raw
        if not isinstance(raw, dict):
            return None
        action = str(raw.get("action", "ask")).lower()
        if action not in ACTIONS:
            log.warning("permission rule with unknown action %r ignored", action)
            return None
        return cls(tool=str(raw.get("tool") or "*"), match=str(raw.get("match") or "*"),
                   action=action, project=str(raw.get("project") or ""),
                   reason=str(raw.get("reason") or ""),
                   source=str(raw.get("source") or source),
                   created=float(raw.get("created") or time.time()))

    def matches(self, tool: str, subject: str, project: str = "") -> bool:
        if self.project and self.project != project:
            return False
        if not fnmatch.fnmatchcase(tool, self.tool):
            return False
        if self.match in ("*", ""):
            return True
        return fnmatch.fnmatchcase(subject, self.match)


# ------------------------------------------------------------------
# Subjects
# ------------------------------------------------------------------

_SPLIT_RE = re.compile(r"\|\||&&|[;|\n&]")
_SUBST_RE = re.compile(r"\$\(([^()]*)\)|`([^`]*)`")


def split_commands(command: str) -> list[str]:
    """Sub-commands of a shell command line (normalised whitespace)."""
    if not command:
        return []
    parts: list[str] = []
    # command substitutions are commands too
    for m in _SUBST_RE.finditer(command):
        inner = m.group(1) if m.group(1) is not None else m.group(2)
        parts.extend(split_commands(inner))
    stripped = _SUBST_RE.sub(" ", command)
    for chunk in _split_outside_quotes(stripped):
        words = chunk.strip()
        if not words:
            continue
        try:
            tokens = shlex.split(words, posix=True)
        except ValueError:
            tokens = words.split()
        # leading VAR=value assignments and sudo-like wrappers don't change the command
        while tokens and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", tokens[0]):
            tokens.pop(0)
        while tokens and tokens[0] in ("sudo", "env", "nohup", "time", "exec", "command"):
            tokens.pop(0)
        if tokens:
            parts.append(" ".join(tokens))
    return parts


def _split_outside_quotes(command: str) -> list[str]:
    out, buf, quote, i = [], [], "", 0
    while i < len(command):
        ch = command[i]
        if quote:
            buf.append(ch)
            if ch == "\\" and quote == '"' and i + 1 < len(command):
                buf.append(command[i + 1])
                i += 2
                continue
            if ch == quote:
                quote = ""
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
            i += 1
            continue
        m = _SPLIT_RE.match(command, i)
        if m:
            out.append("".join(buf))
            buf = []
            i = m.end()
            continue
        buf.append(ch)
        i += 1
    out.append("".join(buf))
    return out


def subjects(tool: str, args: dict | None) -> tuple[str, list[str]]:
    """``(kind, subjects)`` of a tool call: kind is shell, path, url or none."""
    args = args if isinstance(args, dict) else {}
    for key in _SHELL_ARGS:
        if isinstance(args.get(key), str) and args[key].strip():
            return "shell", split_commands(args[key]) or [args[key].strip()]
    for key in _PATH_ARGS:
        if isinstance(args.get(key), str) and args[key]:
            return "path", [os.path.normpath(args[key])]
    for key in _URL_ARGS:
        if isinstance(args.get(key), str) and args[key]:
            return "url", [args[key]]
    return "none", [""]


def command_prefix(command: str) -> str:
    """The rule pattern an "always" answer saves for a sub-command:
    ``git push origin main`` → ``git push*``, ``ls -la`` → ``ls*``."""
    try:
        tokens = shlex.split(command)
    except ValueError:
        tokens = command.split()
    if not tokens:
        return "*"
    words = [tokens[0]]
    if (tokens[0] in _SUBCOMMAND_CLIS and len(tokens) > 1
            and not tokens[1].startswith("-")):
        words.append(tokens[1])
    return " ".join(words) + "*"


# ------------------------------------------------------------------
# Decisions
# ------------------------------------------------------------------

@dataclass
class Decision:
    action: str            # allow | ask | deny | "" (no rule matched)
    rule: Rule | None = None
    subject: str = ""

    @property
    def matched(self) -> bool:
        return bool(self.action)


def decide(rules: Iterable[Rule], tool: str, args: dict | None, *,
           project: str = "") -> Decision:
    """The decision of *rules* for one call (see the module docstring)."""
    rules = list(rules)
    _, subs = subjects(tool, args)
    worst: Decision | None = None
    unmatched = False
    for subject in subs:
        hit: Rule | None = None
        for rule in rules:
            if rule.matches(tool, subject, project):
                hit = rule
        if hit is None:
            unmatched = True
            continue
        d = Decision(hit.action, hit, subject)
        if worst is None or _STRICTNESS[d.action] > _STRICTNESS[worst.action]:
            worst = d
    if worst is None:
        return Decision("")
    if unmatched and worst.action == "allow":
        # some sub-command has no rule: let the default decide for it
        return Decision("")
    return worst


# ------------------------------------------------------------------
# Saved rules
# ------------------------------------------------------------------

class PermissionStore:
    """Rules saved in ``<workspace>/permissions.json`` (``{"rules": [...]}``)."""

    _lock = threading.Lock()

    def __init__(self, workspace: str):
        self.path = os.path.join(workspace, "permissions.json") if workspace else ""

    def rules(self) -> list[Rule]:
        if not self.path or not os.path.isfile(self.path):
            return []
        try:
            with open(self.path, encoding="utf-8") as f:
                raw = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            log.warning("permissions file unreadable (%s): %s", self.path, exc)
            return []
        items = raw.get("rules", []) if isinstance(raw, dict) else raw
        return [r for r in (Rule.of(x, "workspace") for x in items or []) if r is not None]

    def save(self, rules: list[Rule]) -> None:
        if not self.path:
            return
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"rules": [asdict(r) for r in rules]}, f, indent=2, ensure_ascii=False)
        os.replace(tmp, self.path)

    def add(self, rule: Rule) -> Rule:
        with self._lock:
            rules = [r for r in self.rules()
                     if (r.tool, r.match, r.project) != (rule.tool, rule.match, rule.project)]
            rules.append(rule)
            self.save(rules)
        return rule

    def remove(self, index: int) -> bool:
        with self._lock:
            rules = self.rules()
            if not 0 <= index < len(rules):
                return False
            rules.pop(index)
            self.save(rules)
            return True


def remembered_rules(tool: str, args: dict | None, action: str, *,
                     project: str = "") -> list[Rule]:
    """The rules an "always" / "never" answer to this call saves."""
    kind, subs = subjects(tool, args)
    if kind == "shell":
        pats = sorted({command_prefix(s) for s in subs})
    elif kind == "path" and action == "allow":
        pats = [os.path.join(os.path.dirname(subs[0]) or ".", "*")]
    else:
        pats = ["*"]
    return [Rule(tool=tool, match=p, action=action, project=project, source="answer")
            for p in pats]


#: Answers that approve and save an allow rule / deny and save a deny rule.
ALWAYS_ANSWERS = {"always", "always allow", "allow always", "yes always", "approve always"}
NEVER_ANSWERS = {"never", "always deny", "deny always", "never allow"}


def answer_kind(answer: Any) -> str:
    """``always``, ``never`` or "" for a user's answer to an approval."""
    a = str(answer or "").strip().lower().rstrip(".!")
    if a in ALWAYS_ANSWERS:
        return "always"
    if a in NEVER_ANSWERS:
        return "never"
    return ""
