"""Messages sent to a conversation while its turn is running.

Each message has a *kind*:

``queue`` (the default in the UI)
    waits for the turn to end, then becomes the next turn;
``steer``
    goes into the running turn at its next safe point (before the next
    model call of a tool loop, or an **Inbox** node in a workflow), as a
    user message.  A steered message the turn never reached becomes the
    next turn too.

A queued message can be promoted to steer, or withdrawn, while it waits.

Process-wide: the orchestrator and the graphs it runs share one process.
With :func:`configure` the boxes are also kept on disk (one JSON file per
conversation, written atomically), so a restart does not lose them.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
import uuid

from acai.utils.atomic import atomic_write_json

log = logging.getLogger(__name__)

KINDS = ("queue", "steer")

_lock = threading.Lock()
_boxes: dict[str, list[dict]] = {}
_dir: str | None = None


def configure(directory: str | None) -> None:
    """Keep the boxes under *directory* (None: memory only) and load the
    messages a previous process left there."""
    global _dir
    with _lock:
        _dir = directory
        _boxes.clear()
        if not directory:
            return
        os.makedirs(directory, exist_ok=True)
        for name in sorted(os.listdir(directory)):
            if not name.endswith(".json"):
                continue
            path = os.path.join(directory, name)
            try:
                with open(path, encoding="utf-8") as f:
                    data = json.load(f)
            except (OSError, ValueError) as exc:
                log.warning("inbox: cannot read %s (%s); kept as is", path, exc)
                continue
            conv = data.get("conversation") if isinstance(data, dict) else None
            items = data.get("items") if isinstance(data, dict) else None
            if conv and isinstance(items, list) and items:
                _boxes[conv] = [i for i in items if isinstance(i, dict) and i.get("text")]


def _path(conversation: str) -> str | None:
    if not _dir:
        return None
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", conversation)[:120] or "_"
    return os.path.join(_dir, safe + ".json")


def _save(conversation: str) -> None:
    """Write the box of *conversation* (under ``_lock``)."""
    path = _path(conversation)
    if not path:
        return
    box = _boxes.get(conversation)
    try:
        if box:
            atomic_write_json(path, {"conversation": conversation, "items": box})
        elif os.path.exists(path):
            os.unlink(path)
    except OSError as exc:  # the message stays in memory
        log.warning("inbox: cannot write %s: %s", path, exc)


def add(conversation: str, text: str, *, source: str = "user",
        kind: str = "steer") -> dict | None:
    """Queue *text* for *conversation*; return the stored item."""
    if not conversation or not text:
        return None
    if kind not in KINDS:
        raise ValueError(f"unknown inbox kind {kind!r}")
    item = {"id": uuid.uuid4().hex[:12], "text": text, "source": source,
            "kind": kind, "at": time.time()}
    with _lock:
        _boxes.setdefault(conversation, []).append(item)
        _save(conversation)
    return dict(item)


def push(conversation: str, text: str, *, source: str = "user", kind: str = "steer") -> int:
    """Queue *text* for *conversation*; return how many are waiting."""
    add(conversation, text, source=source, kind=kind)
    return pending(conversation)


def drain(conversation: str, kind: str | None = None) -> list[dict]:
    """Take the queued messages of *conversation* (only those of *kind*
    when given), oldest first."""
    if not conversation:
        return []
    with _lock:
        box = _boxes.get(conversation, [])
        taken = [i for i in box if kind is None or i.get("kind", "steer") == kind]
        if not taken:
            return []
        rest = [i for i in box if not (kind is None or i.get("kind", "steer") == kind)]
        if rest:
            _boxes[conversation] = rest
        else:
            _boxes.pop(conversation, None)
        _save(conversation)
        return taken


def restore(conversation: str, items: list[dict]) -> None:
    """Put *items* (taken by :func:`drain`) back at the front of the box."""
    if not (conversation and items):
        return
    with _lock:
        _boxes[conversation] = [*items, *_boxes.get(conversation, [])]
        _save(conversation)


def items(conversation: str) -> list[dict]:
    with _lock:
        return [dict(i) for i in _boxes.get(conversation, ())]


def pending(conversation: str, kind: str | None = None) -> int:
    with _lock:
        return sum(1 for i in _boxes.get(conversation, ())
                   if kind is None or i.get("kind", "steer") == kind)


def set_kind(conversation: str, item_id: str, kind: str) -> dict | None:
    """Change the kind of a waiting message (queue → steer); None when it
    is gone (already taken)."""
    if kind not in KINDS:
        raise ValueError(f"unknown inbox kind {kind!r}")
    with _lock:
        for item in _boxes.get(conversation, ()):
            if item.get("id") == item_id:
                item["kind"] = kind
                _save(conversation)
                return dict(item)
    return None


def remove(conversation: str, item_id: str) -> dict | None:
    """Withdraw a waiting message; None when it is gone (already taken)."""
    with _lock:
        box = _boxes.get(conversation, [])
        for n, item in enumerate(box):
            if item.get("id") == item_id:
                del box[n]
                if not box:
                    _boxes.pop(conversation, None)
                _save(conversation)
                return item
    return None


def clear(conversation: str) -> None:
    with _lock:
        _boxes.pop(conversation, None)
        _save(conversation)
