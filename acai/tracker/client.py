"""HTTP client of the tracker routes (``/agent/tracker/...``)."""

from __future__ import annotations

import json
import os
from typing import Iterator

import requests

DEFAULT_URL = os.environ.get("ACAI_URL", "http://127.0.0.1:5050/agent")


class TrackerClientError(RuntimeError):
    pass


class TrackerClient:
    def __init__(self, base_url: str = "", timeout: float = 120):
        self.base = (base_url or DEFAULT_URL).rstrip("/")
        self.timeout = timeout

    def _req(self, method: str, path: str, body: dict | None = None,
             params: dict | None = None):
        r = requests.request(method, f"{self.base}{path}", json=body, params=params,
                             timeout=self.timeout)
        if r.status_code == 204:
            return None
        try:
            data = r.json()
        except ValueError:
            data = {"error": r.text}
        if r.status_code >= 400:
            msg = data.get("error") if isinstance(data, dict) else data
            raise TrackerClientError(f"{method} {path}: {r.status_code} {msg}")
        return data

    # projects / workflow
    def projects(self) -> list[dict]:
        return self._req("GET", "/projects")

    def workflow(self, project: str) -> dict:
        return self._req("GET", f"/tracker/projects/{project}/workflow")

    def board(self, project: str, brief: bool = True) -> dict:
        return self._req("GET", f"/tracker/projects/{project}/board",
                         params={"brief": "1" if brief else "0"})

    # tickets
    def create(self, project: str, title: str, description: str = "", **kw) -> dict:
        return self._req("POST", f"/tracker/projects/{project}/tasks",
                         {"title": title, "description": description, **kw})

    def claim(self, project: str, role: str, agent: str, task_id: str = "",
              wait: float = 0) -> dict | None:
        """Claim a ticket; *wait* seconds for one to arrive when none waits."""
        body = {"role": role, "agent": agent, "task_id": task_id}
        if not wait:
            return self._req("POST", f"/tracker/projects/{project}/claim", body)
        old = self.timeout
        self.timeout = wait + 60
        try:
            return self._req("POST", f"/tracker/projects/{project}/claim",
                             {**body, "wait": wait})
        finally:
            self.timeout = old

    def view(self, task_id: str, pr: bool = False) -> dict:
        return self._req("GET", f"/tracker/tasks/{task_id}", params={"pr": "1" if pr else "0"})

    def note(self, task_id: str, body: str, author: str = "", role: str = "",
             kind: str = "comment") -> dict:
        return self._req("POST", f"/tracker/tasks/{task_id}/notes",
                         {"body": body, "author": author, "role": role, "kind": kind})

    def transition(self, task_id: str, *, outcome: str = "", to: str = "",
                   author: str = "", comment: str = "", role: str = "") -> dict:
        return self._req("POST", f"/tracker/tasks/{task_id}/transition",
                         {"outcome": outcome, "to": to, "author": author,
                          "comment": comment, "role": role})

    def release(self, task_id: str, author: str = "", reason: str = "") -> dict:
        return self._req("POST", f"/tracker/tasks/{task_id}/release",
                         {"author": author, "reason": reason})

    def publish(self, task_id: str) -> dict:
        return self._req("POST", f"/tracker/tasks/{task_id}/publish", {})

    def diff(self, task_id: str, stat_only: bool = False) -> dict:
        return self._req("GET", f"/tracker/tasks/{task_id}/diff",
                         params={"stat": "1" if stat_only else "0"})

    def update(self, task_id: str, **fields) -> dict:
        return self._req("PATCH", f"/tasks/{task_id}", fields)

    # runs
    def run(self, task_id: str, timeout: float = 4 * 3600) -> Iterator[dict]:
        """Run a claimed ticket (ACAI role) and yield its events (NDJSON)."""
        with requests.post(f"{self.base}/tasks/{task_id}/run", params={"transport": "ndjson"},
                           json={}, stream=True, timeout=(30, timeout)) as r:
            if r.status_code >= 400:
                raise TrackerClientError(f"run {task_id}: {r.status_code} {r.text[:500]}")
            for line in r.iter_lines(decode_unicode=True):
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except ValueError:
                    continue
