"""Memory tools — search and add to the hybrid memory index.

Memory holds chunked knowledge documents, project docs (AGENTS.md, docs/)
and short notes written by agents.  Search is hybrid (keyword + semantic).
Notes are deduplicated: storing something that is already known returns
the existing entry instead of a copy.
"""

from __future__ import annotations

import json
import logging

from acai.orchestrator.context import current_client, current_context
from acai.orchestrator.tools import tool

log = logging.getLogger(__name__)


def _client():
    client = current_client()
    if client is None:
        raise RuntimeError("no orchestrator client in worker context")
    return client


def _project() -> str:
    ctx = current_context()
    return getattr(ctx, "project", "") or ""


@tool(permissions=("read",), resources=("memory:read",))
def search(query: str, k: int = 5) -> str:
    """Search memory (knowledge, notes, project docs) for passages relevant to a query.

    Hits from the knowledge base carry a ``path`` (``subject/subsubject/title``)
    that the knowledge tools accept.

    Args:
        query: What you are looking for, in natural language.
        k: Number of passages to return (1-20).
    """
    try:
        res = _client().get("/memory/search", {"q": query, "k": str(max(1, min(20, k))),
                                               "project": _project()})
        hits = []
        for h in res.get("hits", []):
            hit = {"source": h["doc_id"], "section": h["title"], "text": h["text"][:1500]}
            if h.get("path"):  # knowledge doc: usable with knowledge_get/update/append
                hit["path"] = h["path"]
            hits.append(hit)
        return json.dumps({"hits": hits})
    except Exception as exc:
        log.exception("memory.search failed")
        return json.dumps({"error": str(exc)})


@tool(permissions=("write",), resources=("memory:write",))
def remember(text: str, name: str = "", title: str = "") -> str:
    """Store a short, durable note (a fact, decision or lesson) for future turns.

    Keep notes small and self-contained.  If a near-identical note already
    exists the call returns ``status: duplicate`` and stores nothing.

    Args:
        text: The note itself, in markdown.
        name: Short file-name style identifier (e.g. "qwen-json-tabs").  Reusing a
            name updates that note.
        title: Optional heading for the note.
    """
    try:
        return json.dumps(_client().post("/memory/remember", {
            "text": text, "name": name, "title": title, "project": _project(),
        }))
    except Exception as exc:
        log.exception("memory.remember failed")
        return json.dumps({"error": str(exc)})
