"""Hybrid memory: chunked documents in a keyword + vector index.

Entry points::

    from acai.memory import open_index, make_embedder, sync_dir, write_note

    index = open_index("sqlite", "workspace/memory/sqlite.db", make_embedder("hash"))
    sync_dir(index, "workspace/knowledge", source="knowledge")
    hits = index.search("how do I run the tests?", k=5)

Backends (``sqlite`` / ``lance``) share :class:`MemoryIndex`; compare them
with ``python -m acai.memory.bench``.  See AGENTS.md, "Memory".
"""

from acai.memory.chunk import chunk_document, content_hash
from acai.memory.embed import HashingEmbedder, OpenAIEmbedder, make_embedder
from acai.memory.index import BACKENDS, EmbedderMismatch, MemoryIndex, open_index, rrf_fuse
from acai.memory.ingest import SyncReport, find_duplicate, sync_dir, write_note
from acai.memory.types import FILTER_COLUMNS, Chunk, Hit

__all__ = [
    "BACKENDS", "FILTER_COLUMNS", "Chunk", "EmbedderMismatch", "HashingEmbedder", "Hit",
    "MemoryIndex", "OpenAIEmbedder", "SyncReport", "chunk_document", "content_hash",
    "find_duplicate", "make_embedder", "open_index", "rrf_fuse", "sync_dir", "write_note",
]
