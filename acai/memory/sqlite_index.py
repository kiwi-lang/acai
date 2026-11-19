"""SQLite backend: FTS5 (BM25) + sqlite-vec KNN, numpy fallback.

One file holds everything::

    chunks      (rowid, id, doc_id, source, project, kind, title, text, meta, doc_hash, vec BLOB)
    chunks_fts  FTS5 over title + text (rowid = chunks.rowid)
    chunks_vec  sqlite-vec vec0(embedding float[dim], cosine)   -- when the extension loads
    memory_meta (key, value): embedder name + dim

Without ``sqlite-vec`` the vector side scans the stored BLOBs with numpy,
which is fine for the few-thousand-chunk homelab corpus.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading

import numpy as np

from acai.memory.embed import Embedder
from acai.memory.index import EmbedderMismatch, MemoryIndex
from acai.memory.types import Chunk, Hit

_COLS = "id, doc_id, source, project, kind, title, text, meta, doc_hash"


def _load_vec(conn: sqlite3.Connection) -> bool:
    try:
        import sqlite_vec
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
        return True
    except Exception:
        return False


class SqliteIndex(MemoryIndex):
    backend = "sqlite"

    def __init__(self, path: str, embedder: Embedder, *, use_vec_extension: bool = True):
        super().__init__(path, embedder)
        if os.path.dirname(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.has_vec = use_vec_extension and _load_vec(self.conn)
        self._init_schema()

    def _init_schema(self):
        c = self.conn
        c.executescript("""
            CREATE TABLE IF NOT EXISTS memory_meta (key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE IF NOT EXISTS chunks (
                rowid INTEGER PRIMARY KEY,
                id TEXT UNIQUE, doc_id TEXT, source TEXT, project TEXT, kind TEXT,
                title TEXT, text TEXT, meta TEXT, doc_hash TEXT, vec BLOB);
            CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(doc_id);
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                title, text, content='', tokenize='porter unicode61');
        """)
        dim = self.embedder.dim
        row = dict(c.execute("SELECT key, value FROM memory_meta").fetchall())
        if row:
            if row.get("embedder") != self.embedder.name or int(row.get("dim", 0)) != dim:
                raise EmbedderMismatch(
                    f"{self.path} was built with {row.get('embedder')} (dim {row.get('dim')}), "
                    f"not {self.embedder.name} (dim {dim}); rebuild the index")
        else:
            c.executemany("INSERT INTO memory_meta VALUES (?, ?)",
                          [("embedder", self.embedder.name), ("dim", str(dim))])
        if self.has_vec:
            c.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vec USING vec0("
                      f"embedding float[{dim}] distance_metric=cosine)")
        c.commit()

    # -- writes ----------------------------------------------------------
    def _insert(self, chunks: list[Chunk], vectors) -> None:
        vectors = np.asarray(vectors, dtype=np.float32)
        with self._lock:
            c = self.conn
            for chunk, vec in zip(chunks, vectors):
                blob = vec.tobytes()
                cur = c.execute(
                    f"INSERT OR REPLACE INTO chunks ({_COLS}, vec) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (chunk.id, chunk.doc_id, chunk.source, chunk.project, chunk.kind,
                     chunk.title, chunk.text, json.dumps(chunk.meta), chunk.doc_hash, blob))
                rid = cur.lastrowid
                c.execute("INSERT INTO chunks_fts(rowid, title, text) VALUES (?,?,?)",
                          (rid, chunk.title, chunk.text))
                if self.has_vec:
                    c.execute("INSERT INTO chunks_vec(rowid, embedding) VALUES (?, ?)", (rid, blob))
            c.commit()

    def delete(self, doc_id: str) -> int:
        with self._lock:
            c = self.conn
            rows = c.execute("SELECT rowid, title, text FROM chunks WHERE doc_id = ?",
                             (doc_id,)).fetchall()
            for rid, title, text in rows:
                # contentless FTS5: delete needs the original values
                c.execute("INSERT INTO chunks_fts(chunks_fts, rowid, title, text) "
                          "VALUES ('delete', ?, ?, ?)", (rid, title, text))
                if self.has_vec:
                    c.execute("DELETE FROM chunks_vec WHERE rowid = ?", (rid,))
            c.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            c.commit()
            return len(rows)

    # -- reads -----------------------------------------------------------
    @staticmethod
    def _where_sql(where: dict, alias: str = "c") -> tuple[str, list]:
        if not where:
            return "", []
        parts = [f"{alias}.{k} = ?" for k in where]
        return " AND " + " AND ".join(parts), list(where.values())

    def _row_chunk(self, row) -> Chunk:
        cid, doc_id, source, project, kind, title, text, meta, doc_hash = row
        return Chunk(id=cid, doc_id=doc_id, text=text, title=title or "", source=source or "",
                     project=project or "", kind=kind or "", doc_hash=doc_hash or "",
                     meta=json.loads(meta) if meta else {})

    def _fts(self, terms: list[str], k: int, where: dict) -> list[Hit]:
        match = " OR ".join(f'"{t}"' for t in terms)
        wsql, wargs = self._where_sql(where)
        sql = (f"SELECT {', '.join('c.' + x.strip() for x in _COLS.split(','))}, "
               f"bm25(chunks_fts) AS s FROM chunks_fts JOIN chunks c ON c.rowid = chunks_fts.rowid "
               f"WHERE chunks_fts MATCH ?{wsql} ORDER BY s LIMIT ?")
        with self._lock:
            rows = self.conn.execute(sql, [match, *wargs, k]).fetchall()
        # bm25() is lower-is-better (negative); expose higher-is-better
        return [Hit(chunk=self._row_chunk(r[:-1]), score=-float(r[-1])) for r in rows]

    def _knn(self, vector, k: int, where: dict) -> list[Hit]:
        vector = np.asarray(vector, dtype=np.float32)
        cols = ", ".join("c." + x.strip() for x in _COLS.split(","))
        wsql, wargs = self._where_sql(where)
        with self._lock:
            if self.has_vec:
                # KNN first, filter after: oversample when filtering
                n = k * 8 if where else k
                rows = self.conn.execute(
                    f"SELECT {cols}, v.distance FROM (SELECT rowid, distance FROM chunks_vec "
                    f"WHERE embedding MATCH ? AND k = ?) v JOIN chunks c ON c.rowid = v.rowid "
                    f"WHERE 1=1{wsql} ORDER BY v.distance LIMIT ?",
                    [vector.tobytes(), n, *wargs, k]).fetchall()
                return [Hit(chunk=self._row_chunk(r[:-1]), score=1.0 - float(r[-1])) for r in rows]
            rows = self.conn.execute(
                f"SELECT {cols}, c.vec FROM chunks c WHERE 1=1{wsql}", wargs).fetchall()
        if not rows:
            return []
        mat = np.frombuffer(b"".join(r[-1] for r in rows), dtype=np.float32).reshape(len(rows), -1)
        sims = mat @ vector
        order = np.argsort(-sims)[:k]
        return [Hit(chunk=self._row_chunk(rows[i][:-1]), score=float(sims[i])) for i in order]

    def doc_hashes(self) -> dict[str, str]:
        with self._lock:
            return dict(self.conn.execute(
                "SELECT doc_id, MAX(doc_hash) FROM chunks GROUP BY doc_id").fetchall())

    def _rows(self, doc_id: str | None = None) -> list[dict]:
        cols = ("id", "doc_id", "source", "project", "kind", "title", "text")
        sql = f"SELECT {', '.join(cols)} FROM chunks"
        args: tuple = ()
        if doc_id is not None:
            sql += " WHERE doc_id = ?"
            args = (doc_id,)
        with self._lock:
            return [dict(zip(cols, row)) for row in self.conn.execute(sql + " ORDER BY rowid", args)]

    def count(self) -> int:
        with self._lock:
            return self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

    def size_bytes(self) -> int:
        return sum(os.path.getsize(p) for p in (self.path, self.path + "-wal")
                   if os.path.isfile(p))

    def close(self) -> None:
        with self._lock:
            self.conn.close()
