"""Proposals → candidate agent definitions.

A candidate is evaluated through a **private** :class:`AgentStore` layered
as *candidate dir → real workspace agents → built-ins*, so the server's
shared store (and live conversations) never see it.  Applying an accepted
proposal writes a normal copy-on-write workspace override, exactly like an
edit made in the agents page.
"""

from __future__ import annotations

import os

from acai.orchestrator.agent_store import AgentDef, AgentStore

MODEL_KEYS = ("temperature", "top_p", "max_tokens", "enable_thinking")


class CandidateError(ValueError):
    pass


def apply_to_def(agent: AgentDef, proposal: dict) -> AgentDef:
    """A copy of *agent* with *proposal* applied."""
    new = AgentDef.from_dict(agent.to_dict())
    new.builtin = False
    kind, content = proposal.get("kind"), proposal.get("content")
    if kind == "system_append":
        text = str(content or "").strip()
        if not text:
            raise CandidateError("empty system_append")
        if text not in new.system_append:
            new.system_append = (new.system_append.rstrip() + "\n" + text).strip()
    elif kind == "model_overrides":
        if not isinstance(content, dict) or not content:
            raise CandidateError("model_overrides needs a dict")
        mo = dict(new.model_overrides or {})
        for k, v in content.items():
            if k == "max_iterations":
                new.max_iterations = max(1, min(100, int(v)))
            elif k in MODEL_KEYS:
                mo[k] = v
        new.model_overrides = mo
    else:
        raise CandidateError(f"unknown proposal kind {kind!r}")
    return new


def base_agent(store: AgentStore, name: str) -> AgentDef:
    agent = store.get(name)
    if agent is None:
        raise CandidateError(f"agent {name!r} not found (workflow-local agents are not supported yet)")
    return agent


def candidate_store(base: AgentStore, proposal: dict, root: str) -> AgentStore:
    """An AgentStore where *proposal*'s agent is the candidate; everything
    else resolves as in *base*."""
    name = proposal["agent"]
    cand = apply_to_def(base_agent(base, name), proposal)
    store = AgentStore(root, builtin_dir=base.workspace_dir)
    for d in base._builtin_dirs:
        store.add_builtin_dir(d)
    d = os.path.join(root, name)
    os.makedirs(d, exist_ok=True)
    store.save(cand)
    store.save_template(name, base.read_template(name))
    return store


def apply_proposal(store: AgentStore, proposal: dict) -> AgentDef:
    """Write the proposal as a workspace override of its agent."""
    name = proposal["agent"]
    new = apply_to_def(base_agent(store, name), proposal)
    store.save(new)
    return new
