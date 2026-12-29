"""Find-and-replace that forgives what models get wrong, and says why when it can't.

Used by ``filesystem.edit_file`` and ``filesystem.apply_patch``. Ideas from
opencode (``tool/plugin/edit.ts``: closest-lines hint on a miss) and hermes-agent
(``tools/builtin/files/fuzzy.py``, ``escapes.py``: tiers of looser matching,
double-escaped strings, "already applied").

The tiers, tried in order until one finds the text:

1. exact
2. trailing whitespace ignored on every line
3. escapes undone once (the model wrote ``\\n`` where the file has ``\n``,
   lython 0522a526 2026-12-28)
4. indentation ignored (each line compared stripped); the replacement is
   re-indented by the difference of the first line

A match must be unique unless ``replace_all``: several matches is an error that
lists their lines, never a silent pick of the first.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class Span:
    start: int          # offsets in the content
    end: int


@dataclass
class Found:
    spans: list[Span]
    strategy: str
    new_string: str     # the replacement adapted to the tier (unescaped, re-indented)


def line_of(content: str, offset: int) -> int:
    return content.count("\n", 0, offset) + 1


def _exact(content: str, old: str) -> list[Span]:
    out, i = [], content.find(old)
    while i != -1 and old:
        out.append(Span(i, i + len(old)))
        i = content.find(old, i + len(old))
    return out


def _line_offsets(content: str) -> list[int]:
    offs, pos = [], 0
    for line in content.split("\n"):
        offs.append(pos)
        pos += len(line) + 1
    return offs


def _window(content: str, old: str, key) -> list[Span]:
    """Line windows of *content* whose lines equal *old*'s lines under *key*."""
    lines = content.split("\n")
    want = old.split("\n")
    # an old_string ending with a newline: its last (empty) line is not a line to match
    if len(want) > 1 and want[-1] == "":
        want = want[:-1]
        trail = True
    else:
        trail = False
    wk = [key(w) for w in want]
    if not any(wk):
        return []
    offs = _line_offsets(content)
    out = []
    for i in range(0, len(lines) - len(want) + 1):
        if all(key(lines[i + j]) == wk[j] for j in range(len(want))):
            start = offs[i]
            last = i + len(want) - 1
            end = offs[last] + len(lines[last]) + (1 if trail and last + 1 < len(lines) else 0)
            out.append(Span(start, end))
    return out


_ESCAPES = {"n": "\n", "t": "\t", '"': '"', "'": "'", "\\": "\\"}


def unescape_once(text: str) -> str:
    """``\\n`` → newline, ``\\"`` → ``"``, ``\\\\`` → ``\\`` (one level of escaping)."""
    return re.sub(r"\\([nt\"'\\])", lambda m: _ESCAPES[m.group(1)], text)


def _indent(line: str) -> str:
    return line[: len(line) - len(line.lstrip())]


def reindent(new: str, gave: str, have: str) -> str:
    """*new* written for the indentation *gave*, moved to *have* (the
    indentation of the text actually found): lines starting with *gave* keep
    their relative indentation, other non-blank lines get *have*."""
    if have == gave:
        return new
    out = []
    for l in new.split("\n"):
        if l.startswith(gave):
            out.append(have + l[len(gave):])
        elif l.strip():
            out.append(have + l.lstrip())
        else:
            out.append(l)
    return "\n".join(out)


def find(content: str, old: str, new: str) -> Found | None:
    """The spans of *old* in *content* under the first tier that finds any."""
    spans = _exact(content, old)
    if spans:
        return Found(spans, "exact", new)
    spans = _window(content, old, lambda s: s.rstrip())
    if spans:
        return Found(spans, "trailing whitespace ignored", new)
    if "\\" in old:
        u_old, u_new = unescape_once(old), unescape_once(new)
        if u_old != old:
            spans = _exact(content, u_old) or _window(content, u_old, lambda s: s.rstrip())
            if spans:
                return Found(spans, "escapes undone (\\n read as a newline)", u_new)
    spans = _window(content, old, lambda s: s.strip())
    if spans:
        # re-indent the replacement like the text found
        first_found = content[spans[0].start:].split("\n", 1)[0]
        first_old = next((l for l in old.split("\n") if l.strip()), "")
        adapted = reindent(new, _indent(first_old), _indent(first_found))
        return Found(spans, "indentation ignored", adapted)
    return None


def closest_lines(content: str, old: str, max_lines: int = 12) -> str:
    """The lines of *content* most like *old*, numbered, for a miss (opencode ``missHint``).

    The lines of *old* vote for where it starts (matching ignoring whitespace);
    at least half must agree.
    """
    def key(s: str) -> str:
        return re.sub(r"\s+", " ", s).strip()

    lines = content.split("\n")
    want = [key(l) for l in old.split("\n")]
    pos: dict[str, list[int]] = {}
    for i, l in enumerate(lines):
        k = key(l)
        if re.search(r"\w", k):
            pos.setdefault(k, []).append(i)
    votes: dict[int, int] = {}
    wanted = 0
    for off, k in enumerate(want):
        if not re.search(r"\w", k):
            continue
        wanted += 1
        for i in pos.get(k, []):
            votes[i - off] = votes.get(i - off, 0) + 1
    if not votes:
        # no line matches whole: the line sharing the longest word run with old's first line
        first = next((k for k in want if re.search(r"\w", k)), "")
        words = set(re.findall(r"\w{3,}", first))
        if not words:
            return ""
        scored = sorted(((len(words & set(re.findall(r"\w{3,}", l))), i)
                         for i, l in enumerate(lines)), reverse=True)
        if not scored or scored[0][0] == 0:
            return ""
        start = max(scored[0][1] - 2, 0)
    else:
        start, count = max(votes.items(), key=lambda kv: kv[1])
        if count * 2 < max(wanted, 1):
            return ""
        start = max(start, 0)
    end = min(start + max(len(want), 3) + 2, len(lines), start + max_lines)
    return "\n".join(f"{i + 1}: {lines[i][:200]}" for i in range(start, end))


def numbered(content: str, first: int, last: int, context: int = 3, cap: int = 40) -> str:
    """Lines *first*..*last* (1-based) of *content* with *context* around, numbered."""
    lines = content.split("\n")
    a = max(first - context, 1)
    b = min(last + context, len(lines))
    if b - a + 1 > cap:
        head = [f"{i}: {lines[i - 1]}" for i in range(a, a + cap // 2)]
        tail = [f"{i}: {lines[i - 1]}" for i in range(b - cap // 2 + 1, b + 1)]
        return "\n".join(head + [f"... ({b - a + 1 - cap} lines) ..."] + tail)
    return "\n".join(f"{i}: {lines[i - 1]}" for i in range(a, b + 1))


class EditError(Exception):
    def __init__(self, message: str, **info):
        super().__init__(message)
        self.info = {"error": message, **info}


def apply_one(content: str, old: str, new: str, replace_all: bool = False
              ) -> tuple[str, Found, list[tuple[int, int]]]:
    """*content* with *old* replaced; the changed line ranges (1-based, in the result)."""
    if old == new:
        raise EditError("old_string and new_string are the same")
    if old == "":
        raise EditError("old_string is empty: use write_file to create a file")
    found = find(content, old, new)
    if found is None:
        info = {}
        if new.strip() and (new in content or (len(new.strip()) >= 20 and new.strip() in content)):
            info["hint"] = "new_string is already in the file: this edit may already be applied"
        else:
            near = closest_lines(content, old)
            if near:
                info["closest_lines"] = near
        raise EditError("old_string not found", **info)
    if len(found.spans) > 1 and not replace_all:
        raise EditError(
            f"old_string matches {len(found.spans)} places: add surrounding lines to make it "
            f"unique, or set replace_all",
            lines=[line_of(content, s.start) for s in found.spans[:20]])
    spans = found.spans if replace_all else found.spans[:1]
    out, last, ranges, shift = [], 0, [], 0
    for s in spans:
        out.append(content[last:s.start])
        start_line = line_of(content, s.start) + shift
        out.append(found.new_string)
        n_new = found.new_string.count("\n")
        shift += n_new - content.count("\n", s.start, s.end)
        ranges.append((start_line, start_line + n_new))
        last = s.end
    out.append(content[last:])
    return "".join(out), found, ranges


# ---------------------------------------------------------------------------
# The patch format of opencode / codex ``apply_patch``
# ---------------------------------------------------------------------------

PATCH_HELP = """\
*** Begin Patch
*** Update File: src/a.cpp
@@ int f(int x) {
-    return x;
+    return x + 1;
*** Add File: src/new.h
+#pragma once
*** Delete File: src/old.h
*** Update File: src/b.cpp
*** Move to: src/c.cpp
@@
 context line (starts with a space)
-removed line
+added line
*** End Patch"""


@dataclass
class FileOp:
    kind: str                 # add | delete | update
    path: str
    move_to: str = ""
    lines: list[str] = None   # add: the content lines; update: the hunk lines


def parse_patch(text: str) -> list[FileOp]:
    lines = text.replace("\r\n", "\n").split("\n")
    # tolerate a fenced block and missing envelope
    lines = [l for l in lines if not l.startswith("```")]
    while lines and not lines[0].strip():
        lines.pop(0)
    if lines and lines[0].strip() == "*** Begin Patch":
        lines.pop(0)
    ops: list[FileOp] = []
    cur: FileOp | None = None
    for raw in lines:
        l = raw
        if l.strip() == "*** End Patch":
            break
        m = re.match(r"\*\*\* (Add|Delete|Update) File:\s*(.+?)\s*$", l)
        if m:
            cur = FileOp(m.group(1).lower(), m.group(2), lines=[])
            ops.append(cur)
            continue
        m = re.match(r"\*\*\* Move to:\s*(.+?)\s*$", l)
        if m and cur is not None:
            cur.move_to = m.group(1)
            continue
        if l.strip() == "*** End of File":
            continue
        if cur is None:
            if l.strip():
                raise EditError(f"patch line outside a file section: {l[:120]!r}",
                                format=PATCH_HELP)
            continue
        cur.lines.append(l)
    if not ops:
        raise EditError("no file section in the patch", format=PATCH_HELP)
    return ops


def _hunks(lines: list[str]) -> list[tuple[str, list[str]]]:
    """(anchor, hunk lines) per ``@@`` section."""
    out: list[tuple[str, list[str]]] = []
    anchor, cur = "", []
    for l in lines:
        if l.startswith("@@"):
            if cur:
                out.append((anchor, cur))
            anchor, cur = l[2:].strip().rstrip("@").strip(), []
            continue
        cur.append(l)
    if cur:
        out.append((anchor, cur))
    return out


def apply_update(content: str, lines: list[str], path: str) -> tuple[str, list[tuple[int, int]]]:
    """Apply the hunks of an ``Update File`` section to *content*."""
    file_lines = content.split("\n")
    cursor = 0
    ranges = []
    for n, (anchor, hunk) in enumerate(_hunks(lines), 1):
        while hunk and not hunk[-1].strip():
            hunk.pop()
        old, new = [], []
        for l in hunk:
            if l.startswith("+"):
                new.append(l[1:])
            elif l.startswith("-"):
                old.append(l[1:])
            else:
                t = l[1:] if l.startswith(" ") else l
                old.append(t)
                new.append(t)
        if anchor:
            idx = next((i for i in range(cursor, len(file_lines)) if anchor in file_lines[i]), None)
            if idx is None:
                idx = next((i for i in range(cursor, len(file_lines))
                            if anchor.strip() in file_lines[i].strip()), None)
            if idx is None:
                raise EditError(f"{path}: hunk {n}: the @@ line {anchor!r} is not in the file",
                                closest_lines=closest_lines(content, anchor))
            cursor = idx   # the hunk's lines are looked for from the anchor line on
        if not old:
            # pure insertion: after the anchor line (or at the end of the file)
            at = cursor + 1 if anchor else len(file_lines)
            file_lines[at:at] = new
            ranges.append((at + 1, at + len(new)))
            cursor = at + len(new)
            continue
        pos = None
        for tier, key in enumerate((lambda s: s, lambda s: s.rstrip(), lambda s: s.strip())):
            ko = [key(x) for x in old]
            for i in range(cursor, len(file_lines) - len(old) + 1):
                if all(key(file_lines[i + j]) == ko[j] for j in range(len(old))):
                    pos = i
                    break
            if pos is not None:
                break
        if pos is None:
            raise EditError(f"{path}: hunk {n}: its context and - lines are not in the file "
                            f"(after line {cursor + 1})",
                            closest_lines=closest_lines(content, "\n".join(old)))
        if tier == 2:
            # matched ignoring indentation (the hunk's lines were off by some spaces):
            # write the new lines with the file's indentation, as edit_file does
            j = next((k for k, x in enumerate(old) if x.strip()), 0)
            new = reindent("\n".join(new), _indent(old[j]), _indent(file_lines[pos + j])
                           ).split("\n")
        file_lines[pos:pos + len(old)] = new
        ranges.append((pos + 1, pos + max(len(new), 1)))
        cursor = pos + len(new)
    return "\n".join(file_lines), ranges
