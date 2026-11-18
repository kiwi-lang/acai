"""Retrieval benchmark: compare memory backends × embedders × search modes.

    python -m acai.memory.bench                      # sqlite + lance, hash embedder
    python -m acai.memory.bench --embedders hash,openai:http://127.0.0.1:8000|BAAI/bge-m3
    python -m acai.memory.bench --json out.json

Corpus and labels: ``tests/memory/data/retrieval_queries.json`` (repo docs).
A query counts as answered at rank r when the r-th hit comes from the
labeled document and its heading path contains the labeled section.

Reports recall@1, recall@k, MRR@10, p50/p95 query latency, ingest time
and index size.  CPU only; never downloads a model.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import tempfile
import time
from dataclasses import asdict, dataclass

from acai.memory.embed import make_embedder
from acai.memory.index import open_index
from acai.memory.ingest import sync_dir

_REPO = os.path.normpath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
DEFAULT_QUERIES = os.path.join(_REPO, "tests", "memory", "data", "retrieval_queries.json")


@dataclass
class BenchRow:
    backend: str
    embedder: str
    mode: str
    recall_1: float
    recall_k: float
    mrr: float
    p50_ms: float
    p95_ms: float
    ingest_s: float
    chunks: int
    size_kib: int
    misses: list[str]


def load_labels(path: str = DEFAULT_QUERIES) -> dict:
    with open(path) as f:
        return json.load(f)


def _corpus_files(repo: str, entries: list[str]) -> list[tuple[str, str]]:
    """``[(abs_path, rel_path)]`` for the corpus entries (dirs or files)."""
    out = []
    for entry in entries:
        p = os.path.join(repo, entry)
        if os.path.isdir(p):
            for root, _d, files in os.walk(p):
                for f in sorted(files):
                    if f.endswith((".md", ".rst")):
                        fp = os.path.join(root, f)
                        out.append((fp, os.path.relpath(fp, repo)))
        elif os.path.isfile(p):
            out.append((p, entry))
    return out


def _answered_rank(hits, doc: str, section: str) -> int | None:
    want_doc = f"corpus:{doc}"
    for rank, h in enumerate(hits, 1):
        if h.doc_id == want_doc and section.lower() in h.chunk.title.lower():
            return rank
    return None


def run(backends=("sqlite", "lance"), embedders=("hash",), modes=("hybrid", "fts", "vector"),
        k: int = 5, labels_path: str = DEFAULT_QUERIES, repo: str = _REPO,
        workdir: str | None = None) -> list[BenchRow]:
    labels = load_labels(labels_path)
    files = _corpus_files(repo, labels["corpus"])
    queries = labels["queries"]
    rows: list[BenchRow] = []
    tmp = workdir or tempfile.mkdtemp(prefix="acai-membench-")
    try:
        for espec in embedders:
            embedder = make_embedder(espec)
            for backend in backends:
                path = os.path.join(tmp, f"{backend}-{embedder.name.replace('/', '_')}")
                path += ".db" if backend == "sqlite" else ""
                try:
                    index = open_index(backend, path, embedder)
                except ImportError as exc:
                    print(f"skip {backend}: {exc}")
                    continue
                t0 = time.perf_counter()
                sync_dir(index, repo, source="corpus", files=[a for a, _ in files])
                ingest_s = time.perf_counter() - t0
                index.search("warm up", k)  # build lazy indexes (lance FTS)
                for mode in modes:
                    lat, ranks, misses = [], [], []
                    for q in queries:
                        t = time.perf_counter()
                        hits = index.search(q["q"], max(k, 10), mode=mode)
                        lat.append((time.perf_counter() - t) * 1000)
                        r = _answered_rank(hits, q["doc"], q["section"])
                        ranks.append(r)
                        if r is None or r > k:
                            misses.append(q["q"])
                    n = len(queries)
                    lat.sort()
                    rows.append(BenchRow(
                        backend=backend, embedder=embedder.name, mode=mode,
                        recall_1=sum(1 for r in ranks if r == 1) / n,
                        recall_k=sum(1 for r in ranks if r and r <= k) / n,
                        mrr=sum(1.0 / r for r in ranks if r) / n,
                        p50_ms=statistics.median(lat),
                        p95_ms=lat[min(len(lat) - 1, int(0.95 * len(lat)))],
                        ingest_s=ingest_s, chunks=index.count(),
                        size_kib=index.size_bytes() // 1024, misses=misses,
                    ))
                index.close()
    finally:
        if workdir is None:
            shutil.rmtree(tmp, ignore_errors=True)
    return rows


def format_table(rows: list[BenchRow], k: int = 5) -> str:
    head = (f"| backend | embedder | mode | R@1 | R@{k} | MRR | p50 ms | p95 ms | ingest s | chunks | KiB |\n"
            "|---|---|---|---|---|---|---|---|---|---|---|")
    lines = [head]
    for r in rows:
        lines.append(
            f"| {r.backend} | {r.embedder} | {r.mode} | {r.recall_1:.2f} | {r.recall_k:.2f} | "
            f"{r.mrr:.3f} | {r.p50_ms:.2f} | {r.p95_ms:.2f} | {r.ingest_s:.2f} | {r.chunks} | {r.size_kib} |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--backends", default="sqlite,lance")
    ap.add_argument("--embedders", default="hash")
    ap.add_argument("--modes", default="hybrid,fts,vector")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--queries", default=DEFAULT_QUERIES)
    ap.add_argument("--json", default="", help="write rows (with misses) to this file")
    ap.add_argument("--show-misses", action="store_true")
    args = ap.parse_args(argv)
    rows = run(args.backends.split(","), args.embedders.split(","), args.modes.split(","),
               args.k, args.queries)
    print(format_table(rows, args.k))
    if args.show_misses:
        for r in rows:
            if r.misses:
                print(f"\n{r.backend}/{r.embedder}/{r.mode} misses:")
                for q in r.misses:
                    print("  -", q)
    if args.json:
        with open(args.json, "w") as f:
            json.dump([asdict(r) for r in rows], f, indent=2)


if __name__ == "__main__":
    main()
