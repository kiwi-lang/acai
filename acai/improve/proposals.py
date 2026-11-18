"""Override proposals: ``<workspace>/improve/proposals/<id>.json``.

A proposal is a candidate change to an agent (``system_append``: text
added to its system prompt; ``model_overrides``: sampling/limit keys).
Nothing here applies a proposal: they wait as ``pending`` until the eval
gate (or a person) accepts or rejects them.  Identical pending proposals
are stored once (``fingerprint``).
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from typing import Any

STATUSES = ("pending", "accepted", "rejected", "applied")
_lock = threading.Lock()


def fingerprint(p: dict) -> str:
    key = json.dumps({k: p.get(k) for k in ("agent", "model", "kind", "content")}, sort_keys=True)
    return hashlib.sha1(key.encode()).hexdigest()[:12]


class ProposalStore:
    def __init__(self, workspace: str):
        self.dir = os.path.join(workspace, "improve", "proposals")

    def _path(self, pid: str) -> str:
        if not pid or "/" in pid or "\\" in pid or pid.startswith("."):
            raise ValueError(f"bad proposal id {pid!r}")
        return os.path.join(self.dir, f"{pid}.json")

    def list(self, status: str | None = None) -> list[dict[str, Any]]:
        if not os.path.isdir(self.dir):
            return []
        out = []
        for name in sorted(os.listdir(self.dir)):
            if not name.endswith(".json"):
                continue
            try:
                with open(os.path.join(self.dir, name), encoding="utf-8") as f:
                    p = json.load(f)
            except (OSError, ValueError):
                continue
            if status is None or p.get("status") == status:
                out.append(p)
        return sorted(out, key=lambda p: p.get("created", 0), reverse=True)

    def get(self, pid: str) -> dict | None:
        try:
            with open(self._path(pid), encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

    def add(self, proposal: dict, *, source: str = "") -> tuple[dict, bool]:
        """Store a pending proposal → ``(proposal, created)``."""
        fp = fingerprint(proposal)
        with _lock:
            for p in self.list("pending"):
                if p.get("fingerprint") == fp:
                    merged = sorted(set(p.get("evidence", [])) | set(proposal.get("evidence", [])))
                    if merged != p.get("evidence"):
                        p["evidence"] = merged
                        self._write(p)
                    return p, False
            now = time.time()
            pid = f"{time.strftime('%Y%m%d-%H%M%S', time.localtime(now))}-{proposal['agent']}-{fp[:6]}"
            p = {**proposal, "id": pid, "fingerprint": fp, "status": "pending",
                 "created": now, "updated": now, "source": source}
            self._write(p)
            return p, True

    def update(self, pid: str, **fields: Any) -> dict | None:
        """Merge *fields* into a proposal (not ``id``/``fingerprint``/``status``)."""
        with _lock:
            p = self.get(pid)
            if p is None:
                return None
            for k, v in fields.items():
                if k not in ("id", "fingerprint", "status"):
                    p[k] = v
            p["updated"] = time.time()
            self._write(p)
            return p

    def set_status(self, pid: str, status: str, *, note: str = "") -> dict | None:
        if status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}")
        with _lock:
            p = self.get(pid)
            if p is None:
                return None
            p["status"], p["updated"] = status, time.time()
            if note:
                p["note"] = note
            self._write(p)
            return p

    def _write(self, p: dict) -> None:
        os.makedirs(self.dir, exist_ok=True)
        path = self._path(p["id"])
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(p, f, indent=2, ensure_ascii=False)
        os.replace(tmp, path)
