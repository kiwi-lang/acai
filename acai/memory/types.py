"""Shared record types for the memory index."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Columns every backend stores and can filter on with ``where=``.
FILTER_COLUMNS = ("doc_id", "source", "project", "kind")


@dataclass
class Chunk:
    """One retrievable piece of a document.

    ``doc_id`` groups chunks: upserting a document replaces all its chunks.
    ``doc_hash`` is the content hash of the whole document (incremental sync).
    """

    id: str
    doc_id: str
    text: str
    title: str = ""            # heading path, e.g. "Tests > Line endings"
    source: str = ""           # e.g. "knowledge", "project", "lesson"
    project: str = ""
    kind: str = ""             # e.g. "doc", "lesson", "summary"
    doc_hash: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Hit:
    """A search result."""

    chunk: Chunk
    score: float               # higher is better (RRF score, cosine or bm25-derived)
    rank_fts: int | None = None
    rank_vec: int | None = None

    @property
    def doc_id(self) -> str:
        return self.chunk.doc_id

    @property
    def text(self) -> str:
        return self.chunk.text
