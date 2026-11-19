"""``MemoryIndex`` — one interface, several storage backends.

Backends store chunks with their text, filter columns
(:data:`~acai.memory.types.FILTER_COLUMNS`) and an embedding, and answer
keyword (FTS/BM25) and vector (cosine) queries.  Hybrid search is fused
here, with reciprocal rank fusion, so every backend is compared on equal
terms: the only difference is storage and the two primitive searches.

Backends: ``sqlite`` (FTS5 + sqlite-vec, numpy fallback) and ``lance``
(LanceDB).  :func:`open_index` picks one by name.
"""

from __future__ import annotations

import os
import re
from abc import ABC, abstractmethod
from typing import Any

from acai.memory.embed import _STOP, Embedder
from acai.memory.types import FILTER_COLUMNS, Chunk, Hit

RRF_K = 60
_QUERY_WORD = re.compile(r"[A-Za-z0-9_]+")


class EmbedderMismatch(RuntimeError):
    """The index was built with a different embedder (name or dimension)."""


def query_terms(query: str, limit: int = 32) -> list[str]:
    """Keyword-search terms: punctuation/operators and stop words removed.

    Terms are OR-ed by the backends, so stop words ("how", "the") would
    otherwise match nearly every chunk and dilute BM25.  If the query is
    only stop words, they are kept.
    """
    words: list[str] = []
    for t in _QUERY_WORD.findall(query or ""):
        t = t.lower()
        if len(t) > 1 and t not in words:
            words.append(t)
    content = [t for t in words if t not in _STOP]
    return (content or words)[:limit]


def check_where(where: dict | None) -> dict:
    where = dict(where or {})
    bad = set(where) - set(FILTER_COLUMNS)
    if bad:
        raise ValueError(f"unsupported filter column(s) {sorted(bad)}; use {FILTER_COLUMNS}")
    return where


def rrf_fuse(fts: list[Hit], vec: list[Hit], k: int, rrf_k: int = RRF_K) -> list[Hit]:
    """Reciprocal rank fusion of two ranked hit lists (by chunk id)."""
    fused: dict[str, Hit] = {}
    for rank, h in enumerate(fts, 1):
        cur = fused.setdefault(h.chunk.id, Hit(chunk=h.chunk, score=0.0))
        cur.score += 1.0 / (rrf_k + rank)
        cur.rank_fts = rank
    for rank, h in enumerate(vec, 1):
        cur = fused.setdefault(h.chunk.id, Hit(chunk=h.chunk, score=0.0))
        cur.score += 1.0 / (rrf_k + rank)
        cur.rank_vec = rank
    return sorted(fused.values(), key=lambda h: h.score, reverse=True)[:k]


class MemoryIndex(ABC):
    """Chunk store with keyword, vector and hybrid search."""

    backend: str = ""

    def __init__(self, path: str, embedder: Embedder):
        self.path = path
        self.embedder = embedder

    # -- primitives each backend implements -----------------------------
    @abstractmethod
    def _insert(self, chunks: list[Chunk], vectors) -> None: ...

    @abstractmethod
    def delete(self, doc_id: str) -> int:
        """Remove every chunk of *doc_id*; returns the number removed."""

    @abstractmethod
    def _fts(self, terms: list[str], k: int, where: dict) -> list[Hit]: ...

    @abstractmethod
    def _knn(self, vector, k: int, where: dict) -> list[Hit]: ...

    @abstractmethod
    def doc_hashes(self) -> dict[str, str]:
        """``{doc_id: doc_hash}`` for incremental sync."""

    @abstractmethod
    def count(self) -> int: ...

    @abstractmethod
    def _rows(self, doc_id: str | None = None) -> list[dict]:
        """Chunk rows (``id, doc_id, source, project, kind, title, text``), all or one document's."""

    def documents(self) -> list[dict]:
        """One row per document: ``doc_id, source, project, kind, title, chunks, chars``."""
        docs: dict[str, dict] = {}
        for r in self._rows():
            d = docs.setdefault(r["doc_id"], {"doc_id": r["doc_id"], "source": r["source"],
                                              "project": r["project"], "kind": r["kind"],
                                              "title": r["title"], "chunks": 0, "chars": 0})
            d["chunks"] += 1
            d["chars"] += len(r["text"] or "")
        return sorted(docs.values(), key=lambda d: d["doc_id"])

    def doc_chunks(self, doc_id: str) -> list[dict]:
        return [{"id": r["id"], "title": r["title"], "text": r["text"]} for r in self._rows(doc_id)]

    def size_bytes(self) -> int:
        total = 0
        if os.path.isfile(self.path):
            return os.path.getsize(self.path)
        for root, _dirs, files in os.walk(self.path):
            total += sum(os.path.getsize(os.path.join(root, f)) for f in files)
        return total

    def close(self) -> None:
        pass

    # -- public API ------------------------------------------------------
    def upsert(self, chunks: list[Chunk]) -> int:
        """Insert *chunks*, replacing all existing chunks of their documents."""
        if not chunks:
            return 0
        for doc_id in dict.fromkeys(c.doc_id for c in chunks):
            self.delete(doc_id)
        vectors = self.embedder.embed([c.text for c in chunks])
        self._insert(chunks, vectors)
        return len(chunks)

    def search(self, query: str, k: int = 5, *, mode: str = "hybrid",
               where: dict | None = None, candidates: int | None = None) -> list[Hit]:
        """Search by ``mode``: ``hybrid`` (default), ``fts`` or ``vector``."""
        where = check_where(where)
        n = candidates or max(k * 4, 20)
        fts: list[Hit] = []
        vec: list[Hit] = []
        if mode in ("hybrid", "fts"):
            terms = query_terms(query)
            fts = self._fts(terms, n, where) if terms else []
            for rank, h in enumerate(fts, 1):
                h.rank_fts = rank
        if mode in ("hybrid", "vector"):
            qv = self.embedder.embed([query])[0]
            # an all-zero query vector (no usable features) has no direction
            vec = self._knn(qv, n, where) if float((qv * qv).sum()) > 0 else []
            for rank, h in enumerate(vec, 1):
                h.rank_vec = rank
        if mode == "fts":
            return fts[:k]
        if mode == "vector":
            return vec[:k]
        if mode != "hybrid":
            raise ValueError(f"unknown search mode {mode!r}")
        return rrf_fuse(fts, vec, k)

    def nearest(self, text: str, *, where: dict | None = None) -> Hit | None:
        """Closest chunk by cosine similarity (``score`` is the cosine)."""
        hits = self.search(text, 1, mode="vector", where=where)
        return hits[0] if hits else None

    def stats(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "path": self.path,
            "embedder": self.embedder.name,
            "dim": self.embedder.dim,
            "chunks": self.count(),
            "documents": len(self.doc_hashes()),
            "bytes": self.size_bytes(),
        }


BACKENDS = ("sqlite", "lance")


def open_index(backend: str, path: str, embedder: Embedder) -> MemoryIndex:
    """Open (or create) an index.  ``path`` is a file for sqlite, a dir for lance."""
    if backend == "sqlite":
        from acai.memory.sqlite_index import SqliteIndex
        return SqliteIndex(path, embedder)
    if backend == "lance":
        from acai.memory.lance_index import LanceIndex
        return LanceIndex(path, embedder)
    raise ValueError(f"unknown memory backend {backend!r}; choose from {BACKENDS}")
