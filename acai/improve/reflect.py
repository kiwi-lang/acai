"""Reflection: failing runs → a digest for the ``reflector`` agent → validated
lessons and override proposals.

The agent's reply is untrusted model output, so :func:`parse_reflection`
keeps only well-formed items that cite at least one run from the digest
(``evidence``), caps their number and size, and restricts proposals to
known kinds and whitelisted config keys.
"""

from __future__ import annotations

import json
import re
from typing import Any

MAX_LESSONS = 5
MAX_PROPOSALS = 3
PROPOSAL_KINDS = ("system_append", "model_overrides")
OVERRIDE_KEYS = ("temperature", "top_p", "max_tokens", "enable_thinking", "max_iterations")
_SLUG = re.compile(r"[^a-z0-9]+")


def slug(text: str, limit: int = 48) -> str:
    return _SLUG.sub("-", str(text).lower()).strip("-")[:limit] or "x"


def _clip(text: Any, n: int) -> str:
    s = " ".join(str(text or "").split())
    return s if len(s) <= n else s[: n - 1] + "…"


def failure_digest(failures: list[dict], summary: list[dict] | None = None, *,
                   max_runs: int = 10, max_chars: int = 400) -> str:
    """Markdown digest of the worst runs (``{"trace", "score"}`` items)."""
    lines: list[str] = []
    if summary:
        lines += ["## Groups (agent / model)", ""]
        for g in summary:
            lines.append(f"- {g.get('agent')} / {g.get('model')}: {g.get('runs')} runs, "
                         f"mean {g.get('mean_score')}, labels {g.get('labels')}, "
                         f"failing tools {g.get('failing_tools') or {}}")
        lines.append("")
    lines += [f"## Lowest-scoring runs ({min(len(failures), max_runs)} of {len(failures)})", ""]
    for item in failures[:max_runs]:
        t, s = item.get("trace") or {}, item.get("score") or {}
        lines.append(f"### run `{t.get('request_id')}` (score {s.get('value')}, {s.get('label')})")
        lines.append(f"- agent: {t.get('agent') or '?'}; model: {t.get('model') or '?'}; "
                     f"graph: {t.get('graph') or '?'}; status: {t.get('status')}")
        if s.get("reasons"):
            lines.append("- why: " + "; ".join(_clip(r, max_chars) for r in s["reasons"]))
        failing = {n: st for n, st in (t.get("tools") or {}).items() if st.get("errors")}
        if failing:
            lines.append(f"- failing tools: {failing}")
        for err in (t.get("errors") or [])[:3]:
            lines.append(f"- error: {_clip(err, max_chars)}")
        if t.get("feedback_comment"):
            lines.append(f"- user comment: {_clip(t['feedback_comment'], max_chars)}")
        if t.get("user_text"):
            lines.append(f"- user asked: {_clip(t['user_text'], max_chars)}")
        if t.get("response_text"):
            lines.append(f"- agent replied: {_clip(t['response_text'], max_chars)}")
        lines.append("")
    return "\n".join(lines).strip()


def _extract_json(text: str) -> Any:
    text = (text or "").strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    start = min((i for i in (text.find("{"), text.find("[")) if i >= 0), default=-1)
    if start < 0:
        return None
    try:
        return json.loads(text[start:])
    except ValueError:
        try:
            obj, _ = json.JSONDecoder().raw_decode(text[start:])
            return obj
        except ValueError:
            return None


def _evidence(item: dict, known: set[str]) -> list[str]:
    ev = item.get("evidence") or []
    if isinstance(ev, str):
        ev = [ev]
    return [str(e) for e in ev if str(e) in known][:10]


def parse_reflection(text: str, known_ids: set[str]) -> tuple[list[dict], list[dict], list[str]]:
    """Validate a reflector reply → ``(lessons, proposals, warnings)``."""
    data = _extract_json(text)
    warnings: list[str] = []
    if not isinstance(data, dict):
        return [], [], ["reflector reply is not a JSON object"]

    lessons: list[dict] = []
    for item in data.get("lessons") or []:
        if not isinstance(item, dict):
            continue
        body = str(item.get("text") or "").strip()
        ev = _evidence(item, known_ids)
        if not body:
            continue
        if not ev:
            warnings.append(f"lesson {item.get('name')!r} dropped: cites no known run")
            continue
        lessons.append({
            "name": slug(item.get("name") or item.get("title") or body[:40]),
            "title": _clip(item.get("title") or "", 120),
            "text": body[:1500],
            "model": _clip(item.get("model") or "", 80),
            "agent": _clip(item.get("agent") or "", 80),
            "evidence": ev,
        })
    if len(lessons) > MAX_LESSONS:
        warnings.append(f"{len(lessons) - MAX_LESSONS} extra lessons dropped")
        lessons = lessons[:MAX_LESSONS]

    proposals: list[dict] = []
    for item in data.get("proposals") or []:
        if not isinstance(item, dict):
            continue
        kind, agent = item.get("kind"), str(item.get("agent") or "").strip()
        ev = _evidence(item, known_ids)
        if kind not in PROPOSAL_KINDS or not agent or not ev:
            warnings.append(f"proposal for {agent or '?'} dropped: needs kind in {PROPOSAL_KINDS}, "
                            "an agent and evidence")
            continue
        content = item.get("content")
        if kind == "system_append":
            content = str(content or "").strip()[:2000]
            if not content:
                continue
        else:
            if not isinstance(content, dict):
                continue
            bad = sorted(set(content) - set(OVERRIDE_KEYS))
            content = {k: v for k, v in content.items() if k in OVERRIDE_KEYS}
            if bad:
                warnings.append(f"proposal for {agent}: ignored keys {bad}")
            if not content:
                continue
        proposals.append({
            "agent": slug(agent, 64), "model": _clip(item.get("model") or "", 80),
            "kind": kind, "content": content,
            "rationale": _clip(item.get("rationale") or "", 600), "evidence": ev,
        })
    if len(proposals) > MAX_PROPOSALS:
        warnings.append(f"{len(proposals) - MAX_PROPOSALS} extra proposals dropped")
        proposals = proposals[:MAX_PROPOSALS]
    return lessons, proposals, warnings


def lesson_note(lesson: dict) -> tuple[str, str, str]:
    """``(name, title, markdown)`` for :func:`acai.memory.service.remember`."""
    scope = " / ".join(x for x in (lesson.get("agent"), lesson.get("model")) if x) or "all agents"
    name = f"lesson-{slug(lesson.get('model') or 'any', 32)}-{lesson['name']}"
    title = lesson.get("title") or lesson["name"].replace("-", " ")
    body = (f"{lesson['text']}\n\n"
            f"_Lesson for {scope}; from runs {', '.join(lesson['evidence'])}._")
    return name, title, body
