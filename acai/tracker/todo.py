"""Parse a TODO file of checkbox items into tickets.

Understands the common plain-text layout::

    Section
    -------
    Optional paragraph about the section.

    * [ ] First item, possibly continued
          on indented lines
    * [x] A done item (skipped)

Markdown headings (``# Section``) and ``-``/``*`` bullets work too.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_ITEM = re.compile(r"^(\s*)[*-]\s+\[([ xX])\]\s+(.*)$")
_UNDERLINE = re.compile(r"^\s*(-{3,}|={3,})\s*$")
_MD_HEADING = re.compile(r"^#{1,6}\s+(.*)$")


@dataclass
class TodoItem:
    section: str
    text: str
    done: bool
    line: int
    context: list[str] = field(default_factory=list)   # section paragraph(s)

    @property
    def title(self) -> str:
        """First sentence-ish chunk of the item, at most ~90 characters."""
        flat = " ".join(self.text.split())
        cut = re.split(r"(?<=[.;:])\s", flat, maxsplit=1)[0].rstrip(".;: ")
        if len(cut) > 90:
            cut = cut[:87].rsplit(" ", 1)[0] + "..."
        section = self.section.split(" (")[0].strip()
        return f"[{section}] {cut}" if section else cut


def parse(text: str) -> list[TodoItem]:
    lines = text.splitlines()
    items: list[TodoItem] = []
    section = ""
    context: list[str] = []
    para: list[str] = []
    cur: TodoItem | None = None
    cur_indent = 0

    def close():
        nonlocal cur
        if cur is not None:
            items.append(cur)
            cur = None

    for i, line in enumerate(lines):
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if line.strip() and _UNDERLINE.match(nxt) and not _ITEM.match(line):
            close()
            section, context, para = line.strip(), [], []
            continue
        if _UNDERLINE.match(line):
            continue
        m = _MD_HEADING.match(line)
        if m:
            close()
            section, context, para = m.group(1).strip(), [], []
            continue
        m = _ITEM.match(line)
        if m:
            close()
            if para:
                context.append(" ".join(para))
                para = []
            cur = TodoItem(section=section, text=m.group(3).strip(),
                           done=m.group(2) != " ", line=i + 1, context=list(context))
            cur_indent = len(m.group(1))
            continue
        if cur is not None and line.strip() and (len(line) - len(line.lstrip())) > cur_indent:
            cur.text += "\n" + line.strip()
            continue
        if cur is not None and line.strip() and (len(line) - len(line.lstrip())) <= cur_indent:
            # an indented "- sub item" list under the item stays in it
            close()
        if not line.strip():
            if para:
                context.append(" ".join(para))
                para = []
            continue
        if cur is None:
            para.append(line.strip())
    close()
    return items


def description(item: TodoItem, source: str) -> str:
    parts = [item.text.strip(), ""]
    if item.context:
        parts += ["Section notes:", ""] + [f"> {c}" for c in item.context] + [""]
    parts.append(f"From `{source}` line {item.line}, section \"{item.section}\".")
    return "\n".join(parts)
