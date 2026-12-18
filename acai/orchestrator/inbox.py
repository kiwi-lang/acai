"""Messages sent to a conversation while its turn is running.

A user can *steer* a running turn: the message is queued here and the run
picks it up at its next safe point (before the next model call of a tool
loop, or an **Inbox** node in a workflow), as a user message.  Messages
still queued when the turn ends become the next turn (queue delivery).

Process-wide: the orchestrator and the graphs it runs share one process.
"""

from __future__ import annotations

import threading
import time

_lock = threading.Lock()
_boxes: dict[str, list[dict]] = {}


def push(conversation: str, text: str, *, source: str = "user") -> int:
    """Queue *text* for *conversation*; return how many are waiting."""
    if not conversation or not text:
        return pending(conversation)
    with _lock:
        box = _boxes.setdefault(conversation, [])
        box.append({"text": text, "source": source, "at": time.time()})
        return len(box)


def drain(conversation: str) -> list[dict]:
    """Take every queued message of *conversation*."""
    if not conversation:
        return []
    with _lock:
        return _boxes.pop(conversation, [])


def pending(conversation: str) -> int:
    with _lock:
        return len(_boxes.get(conversation, ()))


def clear(conversation: str) -> None:
    with _lock:
        _boxes.pop(conversation, None)
