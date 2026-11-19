"""Memory: chunker, embedders, the backend contract, ingestion, service."""

from __future__ import annotations

import json
import os
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from acai.memory import (
    EmbedderMismatch, HashingEmbedder, chunk_document, make_embedder, open_index,
    rrf_fuse, sync_dir, write_note,
)
from acai.memory.index import query_terms
from acai.memory.types import Chunk, Hit

# ----------------------------------------------------------------------
# backends under test: every one must pass the same contract
# ----------------------------------------------------------------------

def _lance_available() -> bool:
    try:
        import lancedb  # noqa: F401
        return True
    except ImportError:
        return False


BACKENDS = [
    "sqlite",
    "sqlite-numpy",
    pytest.param("lance", marks=pytest.mark.skipif(
        not _lance_available(), reason="lancedb not installed (pip install acai-swarm[memory])")),
]


def _open(kind: str, tmp_path, embedder=None):
    embedder = embedder or HashingEmbedder(256)
    if kind == "sqlite":
        return open_index("sqlite", str(tmp_path / "m.db"), embedder)
    if kind == "sqlite-numpy":
        from acai.memory.sqlite_index import SqliteIndex
        return SqliteIndex(str(tmp_path / "n.db"), embedder, use_vec_extension=False)
    return open_index("lance", str(tmp_path / "lance"), embedder)


DOCS = {
    "gpu": "# GPU rules\n\nNever start a model server while the benchmark queue owns the GPU.\n\n"
           "## Memory cap\n\nCap the GPU memory fraction at 0.65 on the Spark.",
    "tests": "# Tests\n\nThe production venv has no pytest. Install it into a separate target "
             "directory and put it on PYTHONPATH.",
    "ui": "# Frontend\n\nThe UI uses React, Vite and Chakra with React Flow for the editor.",
}


def _chunks(doc_id, text, **kw):
    return chunk_document(text, doc_id, **kw)


@pytest.fixture(params=BACKENDS)
def index(request, tmp_path):
    idx = _open(request.param, tmp_path)
    yield idx
    idx.close()


# ----------------------------------------------------------------------
# chunker
# ----------------------------------------------------------------------

class TestChunker:
    def test_heading_paths(self):
        cs = chunk_document("# A\n\nintro\n\n## B\n\nbody b\n\n### C\n\nbody c\n\n## D\n\nd", "doc")
        assert [c.title for c in cs] == ["A", "A > B", "A > B > C", "A > D"]
        assert cs[1].text.startswith("A > B\n")
        assert [c.id for c in cs] == ["doc#0", "doc#1", "doc#2", "doc#3"]

    def test_rst_headings(self):
        cs = chunk_document("Title\n=====\n\ntext\n\nSub\n---\n\nmore", "r")
        assert [c.title for c in cs] == ["Title", "Title > Sub"]

    def test_heading_inside_code_fence_is_not_a_heading(self):
        cs = chunk_document("# Real\n\n```bash\n# not a heading\nls\n```\n", "d")
        assert len(cs) == 1 and "# not a heading" in cs[0].text

    def test_long_sections_split_with_budget(self):
        text = "# H\n\n" + "\n\n".join(f"paragraph {i} " + "word " * 60 for i in range(20))
        cs = chunk_document(text, "d", max_chars=500)
        assert len(cs) > 3
        assert all(len(c.text) <= 500 + len("H\n") for c in cs)

    def test_metadata_and_hash(self):
        cs = chunk_document("hello world text", "d", source="s", project="p", kind="k")
        assert cs[0].source == "s" and cs[0].project == "p" and cs[0].kind == "k"
        assert cs[0].doc_hash and cs[0].doc_hash == chunk_document("hello world text", "x")[0].doc_hash

    def test_empty(self):
        assert chunk_document("", "d") == []


# ----------------------------------------------------------------------
# embedders
# ----------------------------------------------------------------------

class TestEmbedders:
    def test_hashing_deterministic_and_normalised(self):
        e = HashingEmbedder(128)
        a = e.embed(["the gpu memory cap", ""])
        b = HashingEmbedder(128).embed(["the gpu memory cap", ""])
        assert a.shape == (2, 128) and a.dtype == np.float32
        assert np.allclose(a, b)
        assert abs(np.linalg.norm(a[0]) - 1) < 1e-5
        assert np.linalg.norm(a[1]) == 0  # empty text stays zero, no NaN

    def test_hashing_similarity_ordering(self):
        e = HashingEmbedder(512)
        q, near, far = e.embed(["gpu memory fraction", "cap the gpu memory fraction", "react vite ui"])
        assert q @ near > q @ far

    @pytest.mark.parametrize("spec,name", [("hash", "hash-512"), ("hash:64", "hash-64")])
    def test_make_embedder(self, spec, name):
        assert make_embedder(spec).name == name

    def test_make_embedder_errors(self):
        with pytest.raises(ValueError):
            make_embedder("nope")
        with pytest.raises(ValueError):
            make_embedder("openai:http://x")

    def test_openai_embedder_batches_and_normalises(self):
        from acai.memory.embed import OpenAIEmbedder

        def fake_post(url, json=None, **kw):
            assert url == "http://e/v1/embeddings"
            resp = MagicMock()
            resp.json.return_value = {"data": [
                {"index": i, "embedding": [float(i + 1), 0.0, 0.0]}
                for i in reversed(range(len(json["input"])))]}
            return resp

        e = OpenAIEmbedder("http://e/v1", "m", batch_size=2)
        with patch("acai.provider.base.post_with_retry", side_effect=fake_post) as p:
            out = e.embed(["a", "b", "c"])
        assert p.call_count == 2
        assert out.shape == (3, 3) and np.allclose(out[:, 0], 1.0)
        assert e.dim == 3


# ----------------------------------------------------------------------
# backend contract
# ----------------------------------------------------------------------

class TestContract:
    def _load(self, index):
        for doc_id, text in DOCS.items():
            index.upsert(_chunks(doc_id, text, source="test", project="p" if doc_id == "ui" else ""))

    def test_empty_index(self, index):
        assert index.count() == 0
        assert index.search("anything at all", 3) == []
        assert index.doc_hashes() == {}

    @pytest.mark.parametrize("mode", ["hybrid", "fts", "vector"])
    def test_finds_the_right_doc(self, index, mode):
        self._load(index)
        hits = index.search("install pytest into the production venv", 3, mode=mode)
        assert hits and hits[0].doc_id == "tests"

    def test_scores_sorted_and_k_respected(self, index):
        self._load(index)
        hits = index.search("gpu memory", 2)
        assert len(hits) <= 2
        assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)

    def test_upsert_replaces_document(self, index):
        self._load(index)
        before = index.count()
        index.upsert(_chunks("tests", "# Tests\n\nUse tox instead."))
        assert index.count() == before - 1 + 1
        hits = index.search("tox", 5, mode="fts")
        assert [h.doc_id for h in hits] == ["tests"]
        assert index.search("PYTHONPATH target directory", 5, mode="fts") == [] or \
            all(h.doc_id != "tests" for h in index.search("PYTHONPATH target directory", 5, mode="fts"))

    def test_delete(self, index):
        self._load(index)
        n = index.count()
        assert index.delete("gpu") == 2
        assert index.count() == n - 2
        assert all(h.doc_id != "gpu" for h in index.search("gpu memory fraction", 5))
        assert index.delete("missing") == 0

    def test_where_filter(self, index):
        self._load(index)
        hits = index.search("react vite gpu tests", 5, where={"project": "p"})
        assert hits and {h.doc_id for h in hits} == {"ui"}
        with pytest.raises(ValueError):
            index.search("x", 1, where={"bogus": 1})

    def test_doc_hashes(self, index):
        self._load(index)
        hashes = index.doc_hashes()
        assert set(hashes) == set(DOCS)
        assert hashes["gpu"] == chunk_document(DOCS["gpu"], "gpu")[0].doc_hash

    def test_roundtrip_fields(self, index):
        index.upsert([Chunk(id="d#0", doc_id="d", text="alpha beta gamma", title="T",
                            source="s", project="p", kind="k", doc_hash="h",
                            meta={"path": "/x", "n": 1})])
        c = index.search("alpha", 1, mode="fts")[0].chunk
        assert (c.id, c.title, c.source, c.project, c.kind, c.doc_hash, c.meta) == \
            ("d#0", "T", "s", "p", "k", "h", {"path": "/x", "n": 1})

    def test_quotes_and_operators_in_query_are_safe(self, index):
        self._load(index)
        for q in ['"unbalanced', "a OR b AND NOT c", "gpu' OR 1=1 --", "NEAR(x y)", "*"]:
            index.search(q, 3)

    def test_documents_and_chunks(self, index):
        index.upsert(chunk_document("# A\n\nalpha text\n\n# B\n\nbeta text", "doc:x", title="x",
                                    source="s", project="p", kind="note"))
        docs = {d["doc_id"]: d for d in index.documents()}
        assert docs["doc:x"]["chunks"] == len(index.doc_chunks("doc:x")) >= 1
        assert docs["doc:x"]["project"] == "p" and docs["doc:x"]["kind"] == "note" and docs["doc:x"]["chars"] > 0
        assert "alpha" in " ".join(c["text"] for c in index.doc_chunks("doc:x"))
        assert index.doc_chunks("nope") == []

    def test_nearest_is_cosine(self, index):
        self._load(index)
        hit = index.nearest(DOCS["ui"])
        assert hit.doc_id == "ui" and 0.5 < hit.score <= 1.0001

    def test_reopen_persists_and_checks_embedder(self, index, tmp_path):
        self._load(index)
        n = index.count()
        index.close()
        path, kind = index.path, index.backend
        if kind == "sqlite":
            from acai.memory.sqlite_index import SqliteIndex
            again = SqliteIndex(path, HashingEmbedder(256), use_vec_extension=index.has_vec)
        else:
            again = open_index(kind, path, HashingEmbedder(256))
        assert again.count() == n
        again.close()
        with pytest.raises(EmbedderMismatch):
            open_index(kind, path, HashingEmbedder(128))

    def test_stats(self, index):
        self._load(index)
        st = index.stats()
        assert st["chunks"] == index.count() and st["documents"] == 3
        assert st["embedder"] == "hash-256" and st["bytes"] > 0


class TestFusion:
    def test_rrf_prefers_agreement(self):
        def h(i):
            return Hit(chunk=Chunk(id=i, doc_id=i, text=i), score=0.0)
        fused = rrf_fuse([h("a"), h("b"), h("c")], [h("b"), h("d")], k=3)
        assert fused[0].chunk.id == "b"
        assert fused[0].rank_fts == 2 and fused[0].rank_vec == 1

    def test_query_terms_drop_stop_words_and_operators(self):
        assert query_terms('how is the "GPU" cap OR NOT x') == ["gpu", "cap"]
        assert query_terms("how is the") == ["how", "is", "the"]


# ----------------------------------------------------------------------
# ingestion
# ----------------------------------------------------------------------

class TestIngest:
    def _tree(self, root):
        (root / "a").mkdir(parents=True)
        (root / "a" / "one.md").write_text(DOCS["gpu"])
        (root / "two.rst").write_text("Tests\n=====\n\n" + DOCS["tests"])
        (root / "skip.py").write_text("print('no')")
        (root / ".hidden").mkdir()
        (root / ".hidden" / "x.md").write_text("hidden")

    def test_incremental_sync(self, index, tmp_path):
        root = tmp_path / "kb"
        self._tree(root)
        r1 = sync_dir(index, str(root), source="kb")
        assert sorted(r1.added) == ["kb:a/one.md", "kb:two.rst"]
        r2 = sync_dir(index, str(root), source="kb")
        assert r2.unchanged == 2 and not r2.added and not r2.updated
        (root / "two.rst").write_text("Tests\n=====\n\nchanged body text")
        (root / "a" / "one.md").unlink()
        r3 = sync_dir(index, str(root), source="kb")
        assert r3.updated == ["kb:two.rst"] and r3.removed == ["kb:a/one.md"]
        assert set(index.doc_hashes()) == {"kb:two.rst"}

    def test_prune_only_touches_its_source(self, index, tmp_path):
        root = tmp_path / "kb"
        self._tree(root)
        index.upsert(_chunks("other:x", "unrelated content here"))
        sync_dir(index, str(root), source="kb")
        assert "other:x" in index.doc_hashes()

    def test_write_note_dedupes(self, index):
        r1 = write_note(index, "Qwen emits bad JSON for edits with tabs; use write_file.", "n1")
        r2 = write_note(index, "Qwen emits bad JSON for edits with tabs; use write_file!", "n2")
        r3 = write_note(index, "Gemma needs thinking off for tool calls.", "n3")
        assert r1["status"] == "stored" and r3["status"] == "stored"
        assert r2["status"] == "duplicate" and r2["duplicate_of"] == "n1"
        # rewriting the same note id updates it instead of reporting a duplicate
        assert write_note(index, "Qwen emits bad JSON for edits with tabs; use write_file.", "n1")["status"] == "stored"


# ----------------------------------------------------------------------
# workspace service, node, routes
# ----------------------------------------------------------------------

@pytest.fixture
def workspace(tmp_path, monkeypatch):
    from acai.memory import service

    monkeypatch.setenv("ACAI_MEMORY_SYNC_INTERVAL", "0")
    service.reset_cache()
    kb = tmp_path / "knowledge" / "infra" / "gpu"
    kb.mkdir(parents=True)
    (kb / "rules.md").write_text(DOCS["gpu"])
    proj = tmp_path / "proj"
    (proj / "docs").mkdir(parents=True)
    (proj / "AGENTS.md").write_text(DOCS["tests"])
    (proj / "docs" / "ui.md").write_text(DOCS["ui"])
    yield tmp_path, proj
    service.reset_cache()


class TestService:
    def test_knowledge_context_syncs_and_searches(self, workspace):
        from acai.memory import service
        ws, proj = workspace
        ctx = service.knowledge_context(str(ws), "what is the gpu memory cap on the spark")
        assert "0.65" in ctx and ctx.startswith("### ")
        ctx = service.knowledge_context(str(ws), "where do I install pytest", project="p",
                                        project_path=str(proj))
        assert "PYTHONPATH" in ctx

    def test_project_docs_do_not_leak_to_other_projects(self, workspace):
        from acai.memory import service
        ws, proj = workspace
        service.sync(str(ws), project="p", project_path=str(proj), force=True)
        hits = service.search(str(ws), "react vite chakra frontend", k=5, project="other")
        assert all(h.chunk.project in ("", "other") for h in hits)
        hits = service.search(str(ws), "react vite chakra frontend", k=5, project="p")
        assert any(h.chunk.project == "p" for h in hits)

    def test_stop_word_only_query_returns_empty(self, workspace):
        from acai.memory import service
        assert service.knowledge_context(str(workspace[0]), "what is it that you do") == ""

    def test_disabled_returns_none(self, workspace, monkeypatch):
        from acai.memory import service
        monkeypatch.setenv("ACAI_MEMORY_ENABLED", "false")
        assert service.knowledge_context(str(workspace[0]), "gpu memory cap") is None

    def test_remember_writes_file_dedupes_and_survives_rebuild(self, workspace):
        from acai.memory import service
        ws, _ = workspace
        r = service.remember(str(ws), "Prefer Gemma4 26B for coding agents.", "coding-model",
                             project="p", title="Model choice")
        assert r["status"] == "stored" and (ws / "memory" / "notes" / "p" / "coding-model.md").is_file()
        dup = service.remember(str(ws), "Prefer Gemma4 26B for coding agents.", "other", project="p")
        assert dup["status"] == "duplicate" and dup["duplicate_of"] == r["doc_id"]
        # a fresh index (e.g. new embedder) rebuilds notes from their files
        idx = service.workspace_index(str(ws), embedder="hash:128")
        service.sync(str(ws), force=True, index=idx)
        assert r["doc_id"] in idx.doc_hashes()
        # and the regular sync sees the note as unchanged
        rep = service.sync(str(ws), force=True)
        assert rep["notes/p"]["unchanged"] == 1

    def test_auto_knowledge_context_uses_memory(self, workspace):
        from acai.tasks.converse import _auto_knowledge_context
        ws, _ = workspace
        out = _auto_knowledge_context(str(ws), [{"role": "user", "content": "gpu memory fraction cap?"}])
        assert "0.65" in out


class TestWriteMemoryNode:
    @pytest.mark.asyncio
    async def test_stores_then_reports_duplicate(self, workspace):
        from acai.tasks.nodes import NodeContext, get
        ws, _ = workspace
        node = get("write_memory")
        graph = MagicMock()
        graph.config.workspace = str(ws)

        async def run(text, name):
            ctx = NodeContext(graph=graph, node_id="w", data={}, inputs={"text": text, "name": name},
                              work={"project": ""})
            return [e async for e in node.execute(ctx)]

        out1 = await run("The scribe should update, not duplicate, documents.", "scribe-rule")
        out2 = await run({"role": "assistant",
                          "content": "The scribe should update, not duplicate, documents."}, "again")
        assert out1[-1]["data"]["status"] == "stored"
        assert out1[0]["data"]["event_type"] == "memory_write"
        assert out2[-1]["data"]["status"] == "duplicate"
        empty = await run("", "x")
        assert empty[0]["type"] == "warning" and empty[-1]["data"]["status"] == "empty"


class TestRoutes:
    def _client(self, ws):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from acai.orchestrator.routes import RouterDeps
        from acai.orchestrator.routes.memory import create_memory_router

        deps = MagicMock(spec=RouterDeps)
        deps.config = MagicMock(workspace=str(ws))
        deps.projects = MagicMock()
        deps.projects.get.return_value = None
        app = FastAPI()
        app.include_router(create_memory_router(deps))
        return TestClient(app)

    def test_search_remember_sync_stats(self, workspace):
        ws, _ = workspace
        cl = self._client(ws)
        assert cl.get("/memory/search").status_code == 400
        res = cl.get("/memory/search", params={"q": "gpu memory cap", "k": "2"}).json()
        assert res["hits"] and res["hits"][0]["doc_id"].startswith("knowledge:")
        assert cl.get("/memory/search", params={"q": "gpu", "mode": "bogus"}).status_code == 400
        r = cl.post("/memory/remember", json={"text": "note body here", "name": "n"}).json()
        assert r["status"] == "stored"
        assert cl.post("/memory/remember", json={}).status_code == 400
        assert "knowledge" in cl.post("/memory/sync", json={}).json()
        st = cl.get("/memory/stats").json()
        assert st["backend"] == "sqlite" and st["chunks"] >= 3 and st["enabled"]


    def test_documents_and_notes(self, workspace):
        ws, _ = workspace
        cl = self._client(ws)
        cl.post("/memory/sync", json={})
        docs = cl.get("/memory/documents").json()["documents"]
        assert any(d["path"] == "infra/gpu/rules" for d in docs)
        doc_id = docs[0]["doc_id"]
        assert cl.get("/memory/document", params={"id": doc_id}).json()["chunks"]
        assert cl.get("/memory/document", params={"id": "nope"}).status_code == 404

        cl.post("/memory/remember", json={"text": "The zebra quota is seven.", "name": "zebra"})
        notes = cl.get("/memory/notes").json()["notes"]
        assert [(n["scope"], n["name"]) for n in notes] == [("_global", "zebra.md")]
        assert cl.get("/memory/documents", params={"kind": "note"}).json()["documents"][0]["doc_id"] == \
            "note:_global:zebra.md"
        assert "zebra" in cl.get("/memory/notes/_global/zebra").json()["text"]
        r = cl.put("/memory/notes/_global/zebra.md", json={"text": "The yak quota is three."}).json()
        assert r["doc_id"] == "note:_global:zebra.md"
        hits = cl.get("/memory/search", params={"q": "yak quota"}).json()["hits"]
        assert hits[0]["doc_id"] == "note:_global:zebra.md"
        assert cl.put("/memory/notes/_global/nope", json={"text": "x"}).status_code == 404
        assert cl.put("/memory/notes/_global/zebra", json={}).status_code == 400
        from acai.memory import service
        for scope, name in (("..", "x"), ("_global", ".."), ("_global", ".hidden")):
            with pytest.raises(ValueError):
                service.read_note(str(ws), scope, name)
        assert cl.delete("/memory/notes/_global/zebra").json() == {"deleted": True}
        assert cl.get("/memory/notes").json()["notes"] == []
        assert not cl.get("/memory/documents", params={"kind": "note"}).json()["documents"]
        assert cl.delete("/memory/notes/_global/zebra").status_code == 404

    def test_search_hits_carry_knowledge_path(self, workspace):
        ws, _ = workspace
        hits = self._client(ws).get("/memory/search", params={"q": "gpu memory cap"}).json()["hits"]
        assert hits[0]["path"] == "infra/gpu/rules"


class TestStaleness:
    def test_doc_path(self):
        from acai.memory.service import doc_path
        assert doc_path("knowledge:a/b/c.md") == "a/b/c"
        assert doc_path("note:_global:x.md") == ""
        assert doc_path("project:p:AGENTS.md") == ""

    def test_mark_stale_forces_resync(self, workspace, monkeypatch):
        from acai.memory import service
        ws, _ = workspace
        monkeypatch.setenv("ACAI_MEMORY_SYNC_INTERVAL", "3600")
        service.sync(str(ws))
        doc = ws / "knowledge" / "infra" / "gpu" / "new.md"
        doc.write_text("# Zebra\n\nThe zebra quota is seven.\n")
        assert service.sync(str(ws)) == {"skipped": True}
        service.mark_stale()
        assert service.sync(str(ws))["knowledge"]["added"] == 1

    def test_knowledge_writes_mark_memory_stale(self, tmp_path):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from acai.knowledge import KnowledgeDB, KnowledgeStore
        from acai.memory import service
        from acai.orchestrator.routes import RouterDeps
        from acai.orchestrator.routes.knowledge import create_knowledge_router

        kdir = tmp_path / "knowledge"
        deps = MagicMock(spec=RouterDeps)
        deps.knowledge = KnowledgeStore(str(kdir))
        deps.knowledge_db = KnowledgeDB(str(kdir / ".knowledge.db"))
        deps.config = MagicMock(workspace=str(tmp_path))
        app = FastAPI()
        app.include_router(create_knowledge_router(deps))
        cl = TestClient(app)
        with patch.object(service, "mark_stale") as stale:
            r = cl.post("/knowledge", json={"subject": "s", "subsubject": "ss",
                                            "title": "t", "content": "body"})
            assert r.status_code == 201
            assert cl.patch("/knowledge/s/ss/t", json={"content": "b2"}).status_code == 200
            assert cl.post("/knowledge/s/ss/t/append", json={"content": "b3"}).status_code == 200
            assert cl.post("/knowledge/s/ss/t/delete").status_code == 200
        assert stale.call_count == 4


class TestAgentWiring:
    def test_memory_search_tool_returns_path(self):
        from acai.tools import memory as mem_tools

        client = MagicMock()
        client.get.return_value = {"hits": [
            {"doc_id": "knowledge:a/b/c.md", "path": "a/b/c", "title": "c", "text": "x"},
            {"doc_id": "note:_global:n.md", "path": "", "title": "n", "text": "y"},
        ]}
        with patch.object(mem_tools, "current_client", return_value=client), \
                patch.object(mem_tools, "current_context", return_value=None):
            hits = json.loads(mem_tools.search("q"))["hits"]
        assert hits[0]["path"] == "a/b/c" and "path" not in hits[1]

    @pytest.mark.parametrize("agent", ["scribe", "curator"])
    def test_scribe_and_curator_get_memory_search(self, agent):
        from acai.orchestrator.tools import discover_tools

        root = os.path.join(os.path.dirname(__file__), "..", "..", "acai", "workflows",
                            "converse-scribe", "agents", agent, "definition.json")
        with open(root) as f:
            d = json.load(f)
        defs = discover_tools().mcp_definitions(
            namespaces=d["tools"], allowed_permissions=set(d["tool_permissions"]),
            allowed_resources=set(d["resource_permissions"]))
        names = {x["function"]["name"] for x in defs}
        assert "memory_search" in names and "memory_remember" not in names


# ----------------------------------------------------------------------
# benchmark smoke (also a regression gate for the offline baseline)
# ----------------------------------------------------------------------

def test_bench_baseline(tmp_path):
    from acai.memory import bench
    rows = bench.run(backends=("sqlite",), embedders=("hash",), modes=("hybrid", "fts"),
                     workdir=str(tmp_path))
    by_mode = {r.mode: r for r in rows}
    assert by_mode["hybrid"].recall_k >= 0.9
    assert by_mode["fts"].recall_k >= 0.85
    table = bench.format_table(rows)
    assert "| sqlite | hash-512 | hybrid |" in table
    json.dumps([r.__dict__ for r in rows])
