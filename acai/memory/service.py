"""Workspace memory: the index the harness reads and writes during turns.

Configuration (env ``ACAI_MEMORY_<KEY>`` > ``acai.yaml`` ``memory:`` > default):

==================  =========  ===============================================
key                 default    meaning
==================  =========  ===============================================
``enabled``         ``true``   use this index for ``knowledge_context``
``backend``         ``sqlite`` ``sqlite`` or ``lance``
``embedder``        ``hash``   embedder spec (see :func:`make_embedder`)
``sync_interval``   ``60``     seconds between incremental syncs
``context_chars``   ``6000``   budget for the injected ``knowledge_context``
``dup_threshold``   ``0.92``   cosine above which a new note is a duplicate
==================  =========  ===============================================

Files live in ``<workspace>/memory/<backend>-<embedder>[.db]`` so switching
backend or embedder never corrupts an index; the new one is built on the
next sync.  Sources synced: ``<workspace>/knowledge`` (source
``knowledge``), notes written by agents in ``<workspace>/memory/notes/
<project|_global>/*.md`` (source ``note``; files, so a rebuild keeps them)
and, when a project is given, its ``AGENTS.md`` / ``CLAUDE.md`` /
``README.md`` / ``docs/`` (source ``project:<name>``).
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time

from acai.memory.embed import make_embedder
from acai.memory.index import MemoryIndex, open_index
from acai.memory.chunk import chunk_document
from acai.memory.ingest import DEFAULT_DUP_THRESHOLD, find_duplicate, sync_dir
from acai.memory.types import Hit

log = logging.getLogger(__name__)

_PROJECT_FILES = ("AGENTS.md", "CLAUDE.md", "README.md")
_GLOBAL = "_global"
_lock = threading.Lock()
_indexes: dict[tuple, MemoryIndex] = {}
_last_sync: dict[tuple, float] = {}


def _opt(key: str, etype, default):
    try:
        from acai.orchestrator.config import option
        val = option(f"memory.{key}", etype, default)
    except Exception:
        val = default
    return default if val is None else val


def enabled() -> bool:
    v = _opt("enabled", str, "true")
    return str(v).lower() not in ("0", "false", "no", "off")


def settings() -> dict:
    return {
        "backend": _opt("backend", str, "sqlite"),
        "embedder": _opt("embedder", str, "hash"),
        "sync_interval": _opt("sync_interval", float, 60.0),
        "context_chars": _opt("context_chars", int, 6000),
        "dup_threshold": _opt("dup_threshold", float, DEFAULT_DUP_THRESHOLD),
    }


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)[:80]


def workspace_index(workspace: str, *, backend: str | None = None,
                    embedder: str | None = None) -> MemoryIndex:
    """The (cached) memory index of *workspace*."""
    cfg = settings()
    backend = backend or cfg["backend"]
    espec = embedder or cfg["embedder"]
    key = (os.path.abspath(workspace), backend, espec)
    with _lock:
        idx = _indexes.get(key)
    if idx is not None:
        return idx
    # build the embedder and learn its width outside the lock: a provider embedder may have
    # to start its server first (minutes), and other memory calls must not wait on that
    emb = make_embedder(espec, workspace)
    _ = emb.dim
    with _lock:
        idx = _indexes.get(key)
        if idx is None:
            name = f"{backend}-{_slug(emb.name)}"
            path = os.path.join(workspace, "memory", name + (".db" if backend == "sqlite" else ""))
            idx = open_index(backend, path, emb)
            _indexes[key] = idx
        return idx


def reset_cache() -> None:
    """Close cached indexes (tests, config changes)."""
    with _lock:
        for idx in _indexes.values():
            try:
                idx.close()
            except Exception:
                pass
        _indexes.clear()
        _last_sync.clear()


def mark_stale() -> None:
    """Force the next :func:`sync` to run (e.g. after a knowledge write)."""
    with _lock:
        _last_sync.clear()


def doc_path(doc_id: str) -> str:
    """The knowledge-tool path (``subject/subsubject/title``) of a knowledge
    doc id, ``""`` for other sources."""
    if not doc_id.startswith("knowledge:"):
        return ""
    rel = doc_id[len("knowledge:"):].replace(os.sep, "/")
    return rel[:-3] if rel.endswith(".md") else rel


def _project_files(path: str) -> list[str]:
    files = [os.path.join(path, f) for f in _PROJECT_FILES if os.path.isfile(os.path.join(path, f))]
    docs = os.path.join(path, "docs")
    if os.path.isdir(docs):
        for root, dirs, names in os.walk(docs):
            dirs[:] = [d for d in dirs if not d.startswith((".", "_"))]
            files += [os.path.join(root, n) for n in sorted(names) if n.endswith((".md", ".rst"))]
    return files


def sync(workspace: str, *, project: str = "", project_path: str = "",
         force: bool = False, index: MemoryIndex | None = None) -> dict:
    """Incrementally sync the workspace knowledge (and a project's docs)."""
    idx = index or workspace_index(workspace)
    key = (id(idx), project)
    now = time.monotonic()
    if not force and now - _last_sync.get(key, -1e9) < settings()["sync_interval"]:
        return {"skipped": True}
    _last_sync[key] = now
    out: dict = {}
    kdir = os.path.join(workspace, "knowledge")
    if os.path.isdir(kdir):
        out["knowledge"] = sync_dir(idx, kdir, source="knowledge", kind="doc").as_dict()
    ndir = _notes_dir(workspace)
    if os.path.isdir(ndir):
        for scope in sorted(os.listdir(ndir)):
            if os.path.isdir(os.path.join(ndir, scope)):
                out[f"notes/{scope}"] = sync_dir(
                    idx, os.path.join(ndir, scope), source=f"note:{scope}",
                    project="" if scope == _GLOBAL else scope, kind="note",
                ).as_dict()
    sdir = _summaries_dir(workspace)
    if os.path.isdir(sdir):
        for scope in sorted(os.listdir(sdir)):
            if os.path.isdir(os.path.join(sdir, scope)):
                out[f"summaries/{scope}"] = sync_dir(
                    idx, os.path.join(sdir, scope), source=f"summary:{scope}",
                    project="" if scope == _GLOBAL else scope, kind="summary",
                ).as_dict()
    if project and project_path and os.path.isdir(project_path):
        out["project"] = sync_dir(
            idx, project_path, source=f"project:{project}", project=project,
            kind="doc", files=_project_files(project_path),
        ).as_dict()
    return out


def search(workspace: str, query: str, *, k: int = 5, project: str = "",
           index: MemoryIndex | None = None) -> list[Hit]:
    """Hybrid search; keeps global memories plus those of *project*."""
    idx = index or workspace_index(workspace)
    hits = idx.search(query, k * 3)
    keep = [h for h in hits if h.chunk.project in ("", project)]
    return keep[:k]


def format_context(hits: list[Hit], budget: int | None = None) -> str:
    """Render hits as the ``knowledge_context`` template variable."""
    budget = budget or settings()["context_chars"]
    parts: list[str] = []
    used = 0
    for h in hits:
        title = h.chunk.title or h.chunk.doc_id
        body = h.chunk.text[len(h.chunk.title) + 1:] if h.chunk.title and \
            h.chunk.text.startswith(h.chunk.title) else h.chunk.text
        block = f"### {title}\n\n{body.strip()}"
        if parts and used + len(block) > budget:
            break
        parts.append(block[:budget])
        used += len(block)
    return "\n\n---\n\n".join(parts)


def knowledge_context(workspace: str, query: str, *, limit: int = 5, project: str = "",
                      project_path: str = "") -> str | None:
    """Sync if due, search, format.  ``None`` when memory is disabled/broken
    (callers fall back to the legacy knowledge lookup)."""
    if not enabled() or not isinstance(workspace, str) or not workspace \
            or not query or len(query.strip()) < 5:
        return None
    from acai.memory.embed import _STOP
    from acai.memory.index import query_terms
    if all(t in _STOP for t in query_terms(query)):
        return ""  # nothing to look up ("I am the one who is")
    project = project if isinstance(project, str) else ""
    project_path = project_path if isinstance(project_path, str) else ""
    try:
        sync(workspace, project=project, project_path=project_path)
        hits = search(workspace, query, k=limit, project=project)
        return format_context(hits)
    except Exception:
        log.warning("memory lookup failed; falling back", exc_info=True)
        return None


def _notes_dir(workspace: str) -> str:
    return os.path.join(workspace, "memory", "notes")


def remember(workspace: str, text: str, name: str, *, project: str = "",
             title: str = "", overwrite: bool = True) -> dict:
    """Store a note unless a near-duplicate exists.

    The note is a markdown file ``memory/notes/<project|_global>/<name>.md``
    (durable, editable, rebuildable) and is indexed immediately.  Returns
    ``{"status": "stored"|"duplicate"|"exists", "doc_id", "path",
    "duplicate_of", "score"}``.
    """
    text = (text or "").strip()
    if not text:
        raise ValueError("empty note")
    scope = _slug(project) if project else _GLOBAL
    fname = _slug(name or text[:40]).strip("._") or "note"
    if not fname.endswith(".md"):
        fname += ".md"
    path = os.path.join(_notes_dir(workspace), scope, fname)
    doc_id = f"note:{scope}:{fname}"
    idx = workspace_index(workspace)
    dup = find_duplicate(idx, text, threshold=settings()["dup_threshold"],
                         where={"project": project} if project else None)
    if dup is not None and dup.doc_id != doc_id:
        return {"status": "duplicate", "doc_id": doc_id, "path": "",
                "duplicate_of": dup.doc_id, "score": round(dup.score, 4)}
    if os.path.exists(path) and not overwrite:
        return {"status": "exists", "doc_id": doc_id, "path": path,
                "duplicate_of": "", "score": 0.0}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    body = f"# {title}\n\n{text}\n" if title else text + "\n"
    with open(path, "w", encoding="utf-8") as f:
        f.write(body)
    idx.upsert(chunk_document(body, doc_id, title=fname, source=f"note:{scope}",
                              project=project, kind="note", meta={"path": path}))
    return {"status": "stored", "doc_id": doc_id, "path": path,
            "duplicate_of": "", "score": round(dup.score, 4) if dup else 0.0}


# ── notes (memory page) ─────────────────────────────────────────────

def _note_file(workspace: str, scope: str, name: str) -> str:
    scope, name = _slug(scope), _slug(name)
    if not scope or not name or scope.startswith(".") or name.startswith("."):
        raise ValueError("bad note scope or name")
    if not name.endswith(".md"):
        name += ".md"
    return os.path.join(_notes_dir(workspace), scope, name)


def note_doc_id(scope: str, name: str) -> str:
    name = _slug(name)
    return f"note:{_slug(scope)}:{name if name.endswith('.md') else name + '.md'}"


def list_notes(workspace: str) -> list[dict]:
    """Every note file: ``scope`` (``_global`` or a project), ``name``, ``doc_id``, size, mtime, preview."""
    out = []
    root = _notes_dir(workspace)
    for scope in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        d = os.path.join(root, scope)
        if not os.path.isdir(d):
            continue
        for name in sorted(os.listdir(d)):
            if not name.endswith(".md"):
                continue
            path = os.path.join(d, name)
            try:
                with open(path, encoding="utf-8") as f:
                    text = f.read()
            except OSError:
                continue
            out.append({"scope": scope, "project": "" if scope == _GLOBAL else scope, "name": name,
                        "doc_id": f"note:{scope}:{name}", "bytes": len(text.encode()),
                        "mtime": os.path.getmtime(path), "preview": text[:200]})
    return out


def read_note(workspace: str, scope: str, name: str) -> str | None:
    try:
        with open(_note_file(workspace, scope, name), encoding="utf-8") as f:
            return f.read()
    except OSError:
        return None


def write_note(workspace: str, scope: str, name: str, text: str) -> dict:
    """Replace an existing note's text (no dedupe: an explicit edit) and re-index it."""
    path = _note_file(workspace, scope, name)
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    body = text if text.endswith("\n") else text + "\n"
    with open(path, "w", encoding="utf-8") as f:
        f.write(body)
    scope, fname = os.path.basename(os.path.dirname(path)), os.path.basename(path)
    doc_id = f"note:{scope}:{fname}"
    idx = workspace_index(workspace)
    idx.delete(doc_id)
    idx.upsert(chunk_document(body, doc_id, title=fname, source=f"note:{scope}",
                              project="" if scope == _GLOBAL else scope, kind="note", meta={"path": path}))
    return {"doc_id": doc_id, "path": path}


def delete_note(workspace: str, scope: str, name: str) -> bool:
    path = _note_file(workspace, scope, name)
    if not os.path.isfile(path):
        return False
    os.remove(path)
    scope, fname = os.path.basename(os.path.dirname(path)), os.path.basename(path)
    workspace_index(workspace).delete(f"note:{scope}:{fname}")
    return True


# ── conversation summaries ──────────────────────────────────────────

SUMMARY_MARKER = "[Conversation summary"


def _summaries_dir(workspace: str) -> str:
    return os.path.join(workspace, "memory", "summaries")


def summary_of(messages: list[dict]) -> str:
    """The text of the compaction summary in *messages* ("" when there is none)."""
    for m in messages or []:
        content = m.get("content") if isinstance(m, dict) else None
        if isinstance(content, str) and content.startswith(SUMMARY_MARKER):
            _, _, body = content.partition("\n\n")
            return body.strip()
    return ""


def remember_summary(workspace: str, conversation: str, summary: str, *, project: str = "",
                     title: str = "") -> dict | None:
    """Index the compaction summary of *conversation* (one document per
    conversation, replaced as the summary grows) → ``{"doc_id", "path"}``.

    The file ``memory/summaries/<project|_global>/<conversation>.md`` keeps it
    across index rebuilds.  ``None`` when there is nothing to store."""
    summary = (summary or "").strip()
    if not summary or not conversation:
        return None
    scope = _slug(project) if project else _GLOBAL
    fname = _slug(conversation) + ".md"
    path = os.path.join(_summaries_dir(workspace), scope, fname)
    head = f"# {title}\n\n" if title else ""
    body = f"{head}Summary of conversation {conversation}.\n\n{summary}\n"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(body)
    doc_id = f"summary:{scope}:{fname}"
    workspace_index(workspace).upsert(chunk_document(
        body, doc_id, title=title or fname, source=f"summary:{scope}", project=project,
        kind="summary", meta={"path": path, "conversation": conversation}))
    return {"doc_id": doc_id, "path": path}
