"""Ingestion: incremental directory sync and deduplicating writes."""

from __future__ import annotations

import fnmatch
import logging
import os
from dataclasses import dataclass, field

from acai.memory.chunk import chunk_document, content_hash
from acai.memory.index import MemoryIndex
from acai.memory.types import Hit

log = logging.getLogger(__name__)

DEFAULT_PATTERNS = ("*.md", "*.rst", "*.txt")
DEFAULT_DUP_THRESHOLD = 0.92


@dataclass
class SyncReport:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    unchanged: int = 0
    chunks: int = 0

    def as_dict(self) -> dict:
        return {"added": len(self.added), "updated": len(self.updated),
                "removed": len(self.removed), "unchanged": self.unchanged,
                "chunks": self.chunks}


def _iter_files(root: str, patterns) -> list[str]:
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not d.startswith(".")
                       and d not in ("node_modules", "__pycache__", "_build")]
        for name in filenames:
            if not name.startswith(".") and any(fnmatch.fnmatch(name, p) for p in patterns):
                out.append(os.path.join(dirpath, name))
    return sorted(out)


def sync_dir(index: MemoryIndex, root: str, *, source: str, project: str = "",
             kind: str = "doc", patterns=DEFAULT_PATTERNS, files: list[str] | None = None,
             prune: bool = True, max_chars: int | None = None) -> SyncReport:
    """Mirror text files under *root* into *index* (doc id ``source:relpath``).

    Only changed files are re-chunked and re-embedded.  With ``prune``,
    documents of this source that no longer exist are removed.
    """
    report = SyncReport()
    known = {d: h for d, h in index.doc_hashes().items() if d.startswith(f"{source}:")}
    seen: set[str] = set()
    for path in files if files is not None else _iter_files(root, patterns):
        rel = os.path.relpath(path, root)
        doc_id = f"{source}:{rel}"
        seen.add(doc_id)
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                text = f.read()
        except OSError:
            log.warning("memory sync: cannot read %s", path)
            continue
        if known.get(doc_id) == content_hash(text):
            report.unchanged += 1
            continue
        kwargs = {"max_chars": max_chars} if max_chars else {}
        chunks = chunk_document(text, doc_id, title=rel, source=source, project=project,
                                kind=kind, meta={"path": path}, **kwargs)
        if not chunks:
            continue
        index.upsert(chunks)
        report.chunks += len(chunks)
        (report.updated if doc_id in known else report.added).append(doc_id)
    if prune:
        for doc_id in set(known) - seen:
            index.delete(doc_id)
            report.removed.append(doc_id)
    return report


def _body(hit: Hit) -> str:
    """Chunk text without its heading-path prefix line."""
    c = hit.chunk
    if c.title and c.text.startswith(c.title + "\n"):
        return c.text[len(c.title) + 1:]
    return c.text


def find_duplicate(index: MemoryIndex, text: str, *, threshold: float = DEFAULT_DUP_THRESHOLD,
                   where: dict | None = None, candidates: int = 5) -> Hit | None:
    """The stored chunk whose body is most similar to *text*, if cosine ≥ *threshold*.

    Candidates come from vector search; they are re-scored on their body
    (heading path stripped) so a note's title/file name does not hide an
    otherwise identical text.  The returned hit's ``score`` is that cosine.
    """
    hits = index.search(text, candidates, mode="vector", where=where)
    if not hits:
        return None
    vecs = index.embedder.embed([text] + [_body(h) for h in hits])
    sims = vecs[1:] @ vecs[0]
    best = int(sims.argmax())
    hit = hits[best]
    hit.score = float(sims[best])
    return hit if hit.score >= threshold else None


def write_note(index: MemoryIndex, text: str, doc_id: str, *, source: str = "note",
               project: str = "", kind: str = "note", title: str = "",
               threshold: float = DEFAULT_DUP_THRESHOLD, meta: dict | None = None) -> dict:
    """Store a short memory, unless a near-duplicate already exists.

    Returns ``{"status": "stored"|"duplicate", "doc_id", "duplicate_of", "score"}``.
    Re-writing the same ``doc_id`` updates it (no duplicate check against itself).
    """
    dup = find_duplicate(index, text, threshold=threshold,
                         where={"project": project} if project else None)
    if dup is not None and dup.doc_id != doc_id:
        return {"status": "duplicate", "doc_id": doc_id,
                "duplicate_of": dup.doc_id, "score": round(dup.score, 4)}
    chunks = chunk_document(text, doc_id, title=title, source=source, project=project,
                            kind=kind, meta=meta)
    index.upsert(chunks)
    return {"status": "stored", "doc_id": doc_id, "duplicate_of": "",
            "score": round(dup.score, 4) if dup else 0.0, "chunks": len(chunks)}
