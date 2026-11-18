"""Trace store, deterministic scoring, summaries and the report CLI."""

from __future__ import annotations

import json
import os
import time

from acai.improve import (
    Trace, format_report, iter_traces, load_trace, score_trace, summarize,
)
from acai.improve.__main__ import main


def _by_id(audit_dir):
    return {t.request_id: t for t in iter_traces(audit_dir)}


class TestTraces:
    def test_outcome_format(self, audit_dir):
        t = load_trace(os.path.join(audit_dir, "ok-toolerr"))
        assert (t.agent, t.model, t.provider, t.status) == ("coder", "qwen", "vllm", "ok")
        assert t.tool_errors == 2 and t.tools["filesystem_edit"]["errors"] == 2
        assert t.user_text == "fix the bug" and not t.derived

    def test_feedback_and_reply(self, audit_dir):
        t = load_trace(os.path.join(audit_dir, "rated-down"))
        assert t.feedback == -1 and t.feedback_comment == "wrong file"
        assert load_trace(os.path.join(audit_dir, "ok-clean")).response_text == "done"

    def test_legacy_runs_are_derived(self, audit_dir):
        ts = _by_id(audit_dir)
        assert ts["legacy-wait"].status == "waiting" and ts["legacy-wait"].derived
        ok = ts["legacy-ok"]
        assert ok.status == "ok" and ok.tool_calls == 2 and ok.tool_errors == 1
        assert ok.tools["web_fetch"] == {"calls": 1, "errors": 1}
        err = ts["legacy-err"]
        assert err.status == "error" and err.errors == ["worker died"]

    def test_iter_order_filters_and_skips(self, audit_dir):
        ids = [t.request_id for t in iter_traces(audit_dir)]
        assert ids[0] == "legacy-err" and ids[-1] == "ok-clean"
        assert "latest" not in ids and "empty-dir" not in ids and len(ids) == 7
        assert [t.request_id for t in iter_traces(audit_dir, limit=2)] == ["legacy-err", "legacy-ok"]
        assert {t.request_id for t in iter_traces(audit_dir, agent="coder")} == \
            {"ok-clean", "ok-toolerr", "rated-down"}
        assert {t.request_id for t in iter_traces(audit_dir, model="gemma")} == {"hit-limit"}
        recent = {t.request_id for t in iter_traces(audit_dir, since=time.time() - 25)}
        assert recent == {"legacy-wait", "legacy-ok", "legacy-err"}

    def test_missing_dir(self, tmp_path):
        assert list(iter_traces(str(tmp_path / "nope"))) == []
        assert list(iter_traces("")) == []
        assert load_trace(str(tmp_path)) is None

    def test_corrupt_json_is_skipped(self, audit_dir):
        d = os.path.join(audit_dir, "corrupt")
        os.makedirs(d)
        with open(os.path.join(d, "audit.json"), "w") as f:
            f.write("{not json")
        assert "corrupt" not in _by_id(audit_dir)


class TestScore:
    def test_rules(self, audit_dir):
        s = {rid: score_trace(t) for rid, t in _by_id(audit_dir).items()}
        assert s["ok-clean"].value == 0.9 and s["ok-clean"].label == "good"
        assert s["ok-toolerr"].value == 0.6 and s["ok-toolerr"].label == "mixed"
        assert "filesystem_edit" in s["ok-toolerr"].reasons[0]
        assert s["rated-down"].value == 0.0 and "wrong file" in s["rated-down"].reasons[0]
        assert s["hit-limit"].label == "bad" and "limit (8)" in s["hit-limit"].reasons[0]
        assert s["legacy-wait"].label == "pending"
        assert s["legacy-err"].value == 0.1 and "worker died" in s["legacy-err"].reasons[0]

    def test_thumbs_up_wins(self):
        t = Trace("r", status="error", feedback=1)
        assert score_trace(t).value == 1.0

    def test_failing_test_tool(self):
        t = Trace("r", status="ok", tool_calls=2, tool_errors=1,
                  tools={"make_test": {"calls": 1, "errors": 1}, "x": {"calls": 1, "errors": 0}})
        s = score_trace(t)
        assert s.value == 0.4 and any("make_test" in r for r in s.reasons)


class TestSummary:
    def test_groups_worst_first_and_pending_excluded(self, audit_dir):
        traces = list(iter_traces(audit_dir))
        scored = [(t, score_trace(t)) for t in traces]
        groups = summarize(scored)
        assert [(g.agent, g.model) for g in groups][0] == ("default", "gemma")
        coder = next(g for g in groups if g.agent == "coder")
        assert coder.runs == 3 and coder.mean_score == round((0.9 + 0.6 + 0.0) / 3, 3)
        assert coder.feedback == {"down": 1} and coder.failing_tools == {"filesystem_edit": 2}
        assert coder.worst == ["rated-down", "ok-toolerr"]
        legacy = next(g for g in groups if (g.agent, g.model) == ("default", "?"))
        assert legacy.labels.get("pending") == 1 and legacy.runs == 3
        assert legacy.mean_score == round((0.6 + 0.1) / 2, 3)  # pending not averaged

    def test_report(self, audit_dir):
        scored = [(t, score_trace(t)) for t in iter_traces(audit_dir)]
        md = format_report(summarize(scored), scored)
        assert md.startswith("**7 runs**") and "| coder | qwen | 3 |" in md
        assert "`rated-down` 0.00" in md and "legacy-wait" not in md
        assert format_report([], []) == "No runs found in the audit directory."


def test_cli(audit_dir, capsys):
    assert main(["--dir", audit_dir, "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert len(out["runs"]) == 7 and out["groups"][0]["agent"] == "default"
    assert main(["--dir", audit_dir, "--agent", "coder"]) == 0
    assert "| coder | qwen | 3 |" in capsys.readouterr().out


def test_audit_trail_waiting_status():
    from acai.utils.audit import AuditTrail

    a = AuditTrail()
    a.observe({"event_type": "waiting_for_input", "data": {}})
    assert a.outcome()["status"] == "waiting"
    a.observe({"event_type": "done", "data": {}})
    assert a.outcome()["status"] == "ok"
