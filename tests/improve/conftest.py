"""Fixture audit runs in both formats (with outcome.json, and legacy events only)."""

from __future__ import annotations

import json
import os
import time

import pytest


def _write(d, name, obj):
    with open(os.path.join(d, name), "w") as f:
        json.dump(obj, f)


def make_run(root, rid, *, outcome=None, events=None, meta=None, user="", reply="",
             age=0.0):
    d = os.path.join(root, rid)
    os.makedirs(d)
    _write(d, "audit.json", {"request_id": rid, "started_at": time.time() - age,
                             "total_duration_ms": 1234.0, "meta": meta or {},
                             "events": events or []})
    if outcome is not None:
        _write(d, "outcome.json", {"request_id": rid, **outcome})
    if user:
        _write(d, "payload-prepare-default.json",
               {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": user}]})
    if reply:
        _write(d, "payload-response.json", {"text": reply, "reasoning": ""})
    t = time.time() - age
    os.utime(d, (t, t))
    return d


@pytest.fixture
def audit_dir(tmp_path):
    root = str(tmp_path / ".audit")
    os.makedirs(root)
    m = {"agent": "coder", "model": "qwen", "provider": "vllm"}
    make_run(root, "ok-clean", meta=m, user="write a parser", reply="done",
             outcome={"status": "ok", "tool_calls": 4, "tool_errors": 0,
                      "tools": {"filesystem_write": {"calls": 4, "errors": 0}}}, age=60)
    make_run(root, "ok-toolerr", meta=m, user="fix the bug",
             outcome={"status": "ok", "tool_calls": 4, "tool_errors": 2,
                      "tools": {"filesystem_edit": {"calls": 3, "errors": 2},
                                "make_test": {"calls": 1, "errors": 0}}}, age=50)
    make_run(root, "rated-down", meta=m, user="explain",
             outcome={"status": "ok", "tool_calls": 0, "tool_errors": 0,
                      "feedback": {"rating": -1, "comment": "wrong file"}}, age=40)
    make_run(root, "hit-limit", meta={"agent": "default", "model": "gemma"},
             outcome={"status": "limit", "max_iterations_hit": 8, "tool_calls": 8}, age=30)
    make_run(root, "legacy-wait", meta={"agent": "default", "graph": "converse"},
             user="ask me something",
             events=[{"event": "dispatch.end"},
                     {"event": "tool.end", "tool": "interaction_ask_user"},
                     {"event": "finalize"}], age=20)
    make_run(root, "legacy-ok", meta={"agent": "default"},
             events=[{"event": "tool.end", "tool": "web_search"},
                     {"event": "tool.error", "tool": "web_fetch", "error": "timeout"},
                     {"event": "response.saved"}], age=10)
    make_run(root, "legacy-err", meta={"agent": "default"},
             events=[{"event": "dispatch.error", "error": "worker died"}], age=5)
    os.symlink(os.path.join(root, "legacy-err"), os.path.join(root, "latest"))
    with open(os.path.join(root, "stray.txt"), "w") as f:
        f.write("x")
    os.makedirs(os.path.join(root, "empty-dir"))
    return root
