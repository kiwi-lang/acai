"""Candidates, eval checks, the gate decision and the proposal routes."""

from __future__ import annotations

import json
import os
from unittest.mock import MagicMock

import pytest

from acai.improve import evals
from acai.improve.candidate import CandidateError, apply_proposal, apply_to_def, candidate_store
from acai.improve.evals import CaseResult, EvalCase, RunOutput, evaluate, gate
from acai.improve.proposals import ProposalStore
from acai.orchestrator.agent_store import AgentDef, AgentStore, hydrate_task

APPEND = {"agent": "default", "kind": "system_append", "content": "Multiply carefully.",
          "evidence": ["r1"]}
OVERRIDES = {"agent": "default", "kind": "model_overrides",
             "content": {"temperature": 0.1, "max_iterations": 500}, "evidence": ["r1"]}


@pytest.fixture
def store(tmp_path):
    return AgentStore(str(tmp_path / "agents"))


class TestCandidate:
    def test_apply_to_def(self):
        base = AgentDef(name="a", model_overrides={"max_tokens": 10})
        a = apply_to_def(base, {**APPEND, "agent": "a"})
        assert a.system_append == "Multiply carefully." and base.system_append == ""
        assert apply_to_def(a, {**APPEND, "agent": "a"}).system_append == "Multiply carefully."
        o = apply_to_def(base, {**OVERRIDES, "agent": "a"})
        assert o.model_overrides == {"max_tokens": 10, "temperature": 0.1} and o.max_iterations == 100
        for bad in ({"kind": "rewrite"}, {"kind": "system_append", "content": " "},
                    {"kind": "model_overrides", "content": "x"}):
            with pytest.raises(CandidateError):
                apply_to_def(base, bad)

    def test_candidate_store_is_private(self, store, tmp_path):
        cand = candidate_store(store, APPEND, str(tmp_path / "cand"))
        assert cand.get("default").system_append == "Multiply carefully."
        assert store.get("default").system_append == ""          # shared store untouched
        assert cand.read_template("default") == store.read_template("default")
        assert cand.get("coder") is not None                     # others resolve as before
        assert not os.path.exists(os.path.join(store.workspace_dir, "default"))

    def test_unknown_agent(self, store, tmp_path):
        with pytest.raises(CandidateError, match="not found"):
            candidate_store(store, {**APPEND, "agent": "ghost"}, str(tmp_path / "c"))

    def test_apply_writes_workspace_override(self, store):
        apply_proposal(store, APPEND)
        assert os.path.isfile(os.path.join(store.workspace_dir, "default", "definition.json"))
        assert store.get("default").system_append == "Multiply carefully."

    def test_system_append_is_rendered(self, store):
        agent = apply_to_def(store.get("default"), APPEND)
        msgs = hydrate_task(agent, store, {"messages": [{"role": "user", "content": "hi"}]})
        system = [m for m in msgs if m["role"] == "system"]
        assert system and system[0]["content"].endswith("## Learned guidance\n\nMultiply carefully.")
        msgs = hydrate_task(AgentDef(name="t", output_format="text", system_append="X"), MagicMock(
            read_template=MagicMock(return_value="")), {"messages": []}, template_src="")
        assert msgs[0]["content"].endswith("X")


class TestChecks:
    @pytest.mark.parametrize("check,out,ok", [
        ({"type": "contains", "value": "Tokyo"}, RunOutput(reply="tokyo."), True),
        ({"type": "not_contains", "value": "sorry"}, RunOutput(reply="Sorry"), False),
        ({"type": "regex", "value": r"^\s*READY\s*$"}, RunOutput(reply=" READY\n"), True),
        ({"type": "regex", "value": "("}, RunOutput(reply="x"), False),
        ({"type": "json"}, RunOutput(reply='```json\n{"a": 1}\n```'), True),
        ({"type": "json"}, RunOutput(reply="{a: 1}"), False),
        ({"type": "max_tool_calls", "value": 1}, RunOutput(tool_calls=2), False),
        ({"type": "no_tool_errors"}, RunOutput(tool_errors=0), True),
        ({"type": "no_error"}, RunOutput(error="boom"), False),
        ({"type": "nope"}, RunOutput(), False),
    ])
    def test_check(self, check, out, ok):
        assert evaluate(EvalCase("c", "m", checks=[check]), out).passed is ok

    def test_partial_score_and_run_error(self):
        case = EvalCase("c", "m", checks=[{"type": "contains", "value": "a"},
                                          {"type": "contains", "value": "b"}])
        r = evaluate(case, RunOutput(reply="a"))
        assert r.score == 0.5 and not r.passed
        r = evaluate(case, RunOutput(reply="ab", error="worker died"))
        assert not r.passed and any("worker died" in f for f in r.failures)


def _res(*passed):
    return [CaseResult(f"c{i}", 1.0 if p else 0.0, p) for i, p in enumerate(passed)]


class TestGate:
    def test_decisions(self):
        assert gate(_res(True, False), _res(True, True))[0] == "accepted"
        d, why = gate(_res(True, True), _res(True, True))
        assert d == "accepted" and "no regression" in why
        d, why = gate(_res(True, True), _res(False, True))
        assert d == "rejected" and "c0" in why
        assert gate(_res(False, False), _res(False, False))[0] == "inconclusive"
        assert gate([], _res(True))[0] == "inconclusive"

    def test_mean_drop_and_tolerance(self):
        base = [CaseResult("a", 1.0, False), CaseResult("b", 1.0, True)]
        cand = [CaseResult("a", 0.5, False), CaseResult("b", 1.0, True)]
        assert gate(base, cand)[0] == "rejected"
        assert gate(base, cand, tolerance=0.3)[0] == "accepted"


class TestCases:
    def test_builtin_suite_and_overrides(self, tmp_path):
        builtin = evals.load_cases(evals.BUILTIN_EVALS)
        assert len(builtin) >= 6 and all(c.checks for c in builtin)
        (tmp_path / "mine.json").write_text(json.dumps([
            {"id": "arith-mul", "message": "override", "agent": "coder"},
            {"id": "x", "message": "m"}, {"id": "", "message": "skip"}]))
        (tmp_path / "bad.json").write_text("{nope")
        cases = {c.id: c for c in evals.load_cases(evals.BUILTIN_EVALS, str(tmp_path))}
        assert cases["arith-mul"].message == "override" and "x" in cases and "" not in cases
        assert "arith-mul" not in {c.id for c in evals.cases_for(list(cases.values()), "default")}

    @pytest.mark.asyncio
    async def test_run_suite_with_candidate(self, store, tmp_path):
        """A fake model that only multiplies correctly when told to: the gate accepts."""
        async def runner(case, agent_store):
            careful = "carefully" in agent_store.get(case.agent).system_append
            return RunOutput(reply="391" if careful else "390")

        cases = [EvalCase("mul", "17*23?", "*", [{"type": "contains", "value": "391"}]),
                 EvalCase("other", "hi", "coder", [])]
        mine = evals.cases_for(cases, "default")
        base = await evals.run_suite(runner, mine, store, agent="default")
        cand = await evals.run_suite(runner, mine, candidate_store(store, APPEND, str(tmp_path / "c")),
                                     agent="default")
        assert [r.passed for r in base] == [False] and [r.passed for r in cand] == [True]
        assert gate(base, cand)[0] == "accepted"


class TestRoutes:
    def _client(self, tmp_path, store):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from acai.orchestrator.routes import RouterDeps
        from acai.orchestrator.routes.improve import create_improve_router

        deps = MagicMock(spec=RouterDeps)
        deps.config = MagicMock(workspace=str(tmp_path))
        deps.config.audit.dir = str(tmp_path / ".audit")
        deps.agent_store = store
        app = FastAPI()
        app.include_router(create_improve_router(deps))
        return TestClient(app)

    def test_proposal_lifecycle(self, tmp_path, store):
        cl = self._client(tmp_path, store)
        ps = ProposalStore(str(tmp_path))
        p, _ = ps.add(APPEND)
        assert [x["id"] for x in cl.get("/improve/proposals?status=pending").json()] == [p["id"]]
        assert cl.get("/improve/proposals/nope").status_code == 404
        assert cl.post(f"/improve/proposals/{p['id']}/apply", json={}).status_code == 409
        ps.set_status(p["id"], "accepted")
        r = cl.post(f"/improve/proposals/{p['id']}/apply", json={})
        assert r.status_code == 200 and r.json()["agent"]["system_append"] == "Multiply carefully."
        assert store.get("default").system_append == "Multiply carefully."
        assert cl.post(f"/improve/proposals/{p['id']}/apply", json={}).status_code == 409
        q, _ = ps.add(OVERRIDES)
        assert cl.post(f"/improve/proposals/{q['id']}/apply", json={"force": True}).status_code == 200
        r, _ = ps.add({**APPEND, "agent": "ghost"})
        assert cl.post(f"/improve/proposals/{r['id']}/apply", json={"force": True}).status_code == 400
        assert cl.post(f"/improve/proposals/{r['id']}/reject", json={"note": "no"}).json()["status"] == "rejected"

    def test_report(self, tmp_path, store):
        d = tmp_path / ".audit" / "r1"
        d.mkdir(parents=True)
        (d / "outcome.json").write_text(json.dumps({"request_id": "r1", "status": "error", "errors": ["x"]}))
        res = self._client(tmp_path, store).get("/improve/report?days=0").json()
        assert res["runs"] == 1 and "**1 runs**" in res["markdown"]
