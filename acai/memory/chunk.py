"""Markdown / reStructuredText aware chunking.

Splits a document into heading sections, then packs each section's blocks
(paragraphs; fenced code kept whole when it fits) into chunks of at most
``max_chars``.  Every chunk text starts with its heading path so both the
keyword and the vector side see the context ("Tests > Line endings").
"""

from __future__ import annotations

import hashlib
import re

from acai.memory.types import Chunk

DEFAULT_MAX_CHARS = 1200
DEFAULT_OVERLAP_CHARS = 150

_MD_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_RST_UNDERLINE = re.compile(r"^([=\-~^\"'`#*+])\1{2,}\s*$")
_RST_LEVELS = "=-~^\"'`#*+"


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _sections(text: str) -> list[tuple[list[str], list[str]]]:
    """Return ``[(heading_path, body_lines)]`` in document order."""
    lines = text.splitlines()
    sections: list[tuple[list[str], list[str]]] = []
    path: list[tuple[int, str]] = []
    body: list[str] = []
    in_fence = False
    rst_levels: list[str] = []

    def flush():
        if any(line.strip() for line in body):
            sections.append(([t for _, t in path], list(body)))
        body.clear()

    i = 0
    while i < len(lines):
        line = lines[i]
        if line.lstrip().startswith(("```", "~~~")):
            in_fence = not in_fence
            body.append(line)
            i += 1
            continue
        if not in_fence:
            m = _MD_HEADING.match(line)
            level = title = None
            if m:
                level, title = len(m.group(1)), m.group(2).strip()
            elif (
                i + 1 < len(lines) and line.strip()
                and _RST_UNDERLINE.match(lines[i + 1])
                and len(lines[i + 1].strip()) >= len(line.strip())
                and not line.startswith((" ", "\t"))
            ):
                ch = lines[i + 1].strip()[0]
                if ch not in rst_levels:
                    rst_levels.append(ch)
                level, title = rst_levels.index(ch) + 1, line.strip()
                i += 1  # skip underline
            if level is not None:
                flush()
                while path and path[-1][0] >= level:
                    path.pop()
                path.append((level, title))
                i += 1
                continue
        body.append(line)
        i += 1
    flush()
    return sections


def _blocks(lines: list[str]) -> list[str]:
    """Paragraphs separated by blank lines; a fenced block stays one block."""
    blocks: list[str] = []
    cur: list[str] = []
    in_fence = False
    for line in lines:
        if line.lstrip().startswith(("```", "~~~")):
            in_fence = not in_fence
            cur.append(line)
            if not in_fence:
                blocks.append("\n".join(cur))
                cur = []
            continue
        if not in_fence and not line.strip():
            if cur:
                blocks.append("\n".join(cur))
                cur = []
            continue
        cur.append(line)
    if cur:
        blocks.append("\n".join(cur))
    return [b for b in blocks if b.strip()]


def _hard_split(block: str, max_chars: int) -> list[str]:
    out: list[str] = []
    cur = ""
    for line in block.splitlines():
        while len(line) > max_chars:
            if cur:
                out.append(cur)
                cur = ""
            out.append(line[:max_chars])
            line = line[max_chars:]
        if cur and len(cur) + len(line) + 1 > max_chars:
            out.append(cur)
            cur = line
        else:
            cur = f"{cur}\n{line}" if cur else line
    if cur:
        out.append(cur)
    return out


def chunk_document(
    text: str,
    doc_id: str,
    *,
    title: str = "",
    source: str = "",
    project: str = "",
    kind: str = "doc",
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
    meta: dict | None = None,
) -> list[Chunk]:
    """Chunk *text* into :class:`Chunk` records for ``doc_id``."""
    doc_hash = content_hash(text)
    chunks: list[Chunk] = []
    for heads, body in _sections(text) or [([], text.splitlines())]:
        path = [h for h in ([title] if title else []) + heads if h]
        head = " > ".join(path)
        budget = max(200, max_chars - len(head) - 1)
        pieces: list[str] = []
        cur = ""
        for block in _blocks(body):
            parts = [block] if len(block) <= budget else _hard_split(block, budget)
            for part in parts:
                if cur and len(cur) + len(part) + 2 > budget:
                    pieces.append(cur)
                    tail = cur[-overlap_chars:] if overlap_chars else ""
                    # start the overlap at a word boundary
                    tail = tail[tail.find(" ") + 1:] if " " in tail else tail
                    cur = f"{tail}\n\n{part}" if tail and len(tail) + len(part) + 2 <= budget else part
                else:
                    cur = f"{cur}\n\n{part}" if cur else part
        if cur:
            pieces.append(cur)
        for piece in pieces:
            body_text = f"{head}\n{piece}" if head else piece
            chunks.append(Chunk(
                id=f"{doc_id}#{len(chunks)}", doc_id=doc_id, text=body_text,
                title=head, source=source, project=project, kind=kind,
                doc_hash=doc_hash, meta=dict(meta or {}),
            ))
    return chunks
