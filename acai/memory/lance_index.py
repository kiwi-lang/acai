"""LanceDB backend: Lance table with vectors + native full-text index.

Layout: a directory with one ``chunks`` table (columns = the chunk fields,
``meta`` as JSON text, ``vector`` fixed-size float32) and a ``memory_meta``
table recording the embedder.  The FTS index is rebuilt lazily before the
first keyword search after a write.  Vector search is exact (flat) until
the table is big enough for an ANN index to pay off.
"""

from __future__ import annotations

import json
import os
import threading

import numpy as np

from acai.memory.embed import Embedder
from acai.memory.index import EmbedderMismatch, MemoryIndex
from acai.memory.types import Chunk, Hit

_FIELDS = ("id", "doc_id", "source", "project", "kind", "title", "text", "meta", "doc_hash")


def _quote(v: str) -> str:
    return "'" + str(v).replace("'", "''") + "'"


class LanceIndex(MemoryIndex):
    backend = "lance"

    def __init__(self, path: str, embedder: Embedder):
        super().__init__(path, embedder)
        import lancedb
        import pyarrow as pa

        os.makedirs(path, exist_ok=True)
        self._pa = pa
        self._lock = threading.RLock()
        self.db = lancedb.connect(path)
        dim = self.embedder.dim
        self.schema = pa.schema(
            [pa.field(f, pa.string()) for f in _FIELDS]
            + [pa.field("vector", pa.list_(pa.float32(), dim))]
        )
        names = set(self._table_names())
        if "memory_meta" in names:
            meta = {r["key"]: r["value"] for r in self.db.open_table("memory_meta").to_arrow().to_pylist()}
            if meta.get("embedder") != self.embedder.name or int(meta.get("dim", 0)) != dim:
                raise EmbedderMismatch(
                    f"{path} was built with {meta.get('embedder')} (dim {meta.get('dim')}), "
                    f"not {self.embedder.name} (dim {dim}); rebuild the index")
        else:
            self.db.create_table("memory_meta", data=[
                {"key": "embedder", "value": self.embedder.name},
                {"key": "dim", "value": str(dim)},
            ])
        if "chunks" in names:
            self.table = self.db.open_table("chunks")
        else:
            self.table = self.db.create_table("chunks", schema=self.schema)
        self._fts_dirty = True

    def _table_names(self) -> list[str]:
        try:
            res = self.db.list_tables()
            return list(getattr(res, "tables", res))
        except AttributeError:
            return list(self.db.table_names())

    # -- writes ----------------------------------------------------------
    def _insert(self, chunks: list[Chunk], vectors) -> None:
        vectors = np.asarray(vectors, dtype=np.float32)
        rows = [
            {"id": c.id, "doc_id": c.doc_id, "source": c.source, "project": c.project,
             "kind": c.kind, "title": c.title, "text": c.text, "meta": json.dumps(c.meta),
             "doc_hash": c.doc_hash, "vector": v.tolist()}
            for c, v in zip(chunks, vectors)
        ]
        with self._lock:
            self.table.add(self._pa.Table.from_pylist(rows, schema=self.schema))
            self._fts_dirty = True

    def delete(self, doc_id: str) -> int:
        with self._lock:
            n = self.table.count_rows(f"doc_id = {_quote(doc_id)}")
            if n:
                self.table.delete(f"doc_id = {_quote(doc_id)}")
                self._fts_dirty = True
            return n

    # -- reads -----------------------------------------------------------
    @staticmethod
    def _where_sql(where: dict) -> str | None:
        if not where:
            return None
        return " AND ".join(f"{k} = {_quote(v)}" for k, v in where.items())

    @staticmethod
    def _row_chunk(r: dict) -> Chunk:
        return Chunk(id=r["id"], doc_id=r["doc_id"], text=r["text"], title=r["title"] or "",
                     source=r["source"] or "", project=r["project"] or "", kind=r["kind"] or "",
                     doc_hash=r["doc_hash"] or "", meta=json.loads(r["meta"]) if r["meta"] else {})

    def _ensure_fts(self):
        if self._fts_dirty and self.table.count_rows():
            from lancedb.index import FTS
            self.table.create_index("text", config=FTS(stem=True, remove_stop_words=True),
                                    replace=True)
            self._fts_dirty = False

    def _fts(self, terms: list[str], k: int, where: dict) -> list[Hit]:
        with self._lock:
            if not self.table.count_rows():
                return []
            self._ensure_fts()
            q = self.table.search(" ".join(terms), query_type="fts", fts_columns="text")
            w = self._where_sql(where)
            if w:
                q = q.where(w, prefilter=True)
            rows = q.limit(k).to_list()
        return [Hit(chunk=self._row_chunk(r), score=float(r.get("_score", 0.0))) for r in rows]

    def _knn(self, vector, k: int, where: dict) -> list[Hit]:
        with self._lock:
            if not self.table.count_rows():
                return []
            q = self.table.search(np.asarray(vector, dtype=np.float32).tolist(),
                                  vector_column_name="vector").distance_type("cosine")
            w = self._where_sql(where)
            if w:
                q = q.where(w, prefilter=True)
            rows = q.limit(k).to_list()
        return [Hit(chunk=self._row_chunk(r), score=1.0 - float(r["_distance"])) for r in rows]

    def doc_hashes(self) -> dict[str, str]:
        with self._lock:
            if not self.table.count_rows():
                return {}
            tbl = self.table.to_arrow().select(["doc_id", "doc_hash"]).to_pylist()
        return {r["doc_id"]: r["doc_hash"] for r in tbl}

    def _rows(self, doc_id: str | None = None) -> list[dict]:
        cols = ["id", "doc_id", "source", "project", "kind", "title", "text"]
        with self._lock:
            if not self.table.count_rows():
                return []
            rows = self.table.to_arrow().select(cols).to_pylist()
        return [r for r in rows if doc_id is None or r["doc_id"] == doc_id]

    def count(self) -> int:
        with self._lock:
            return self.table.count_rows()

    def compact(self) -> None:
        """Merge small fragments and drop old versions (call after big syncs)."""
        with self._lock:
            try:
                self.table.optimize()
            except Exception:
                pass
