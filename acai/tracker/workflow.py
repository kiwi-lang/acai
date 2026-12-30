"""Project workflows: how agents cooperate on a project's tickets.

A workflow is a flat state machine: ticket **states**, and **roles** that
own some of them.  The project page draws it as one Entry node listing every
state, each wired to the role that takes tickets in it (at most one role per
state).  When a role is done with a ticket, the agent playing it picks the
next state, any state of the workflow.  Workflows come from a library:

* built-in templates, ``acai/tracker/workflows/<id>.yaml`` (``codebase`` is
  the default of a project that picks none);
* workspace templates, ``workspace/tracker/workflows/<id>.yaml`` (they
  override a built-in of the same id);
* the project's own copy, ``workspace/projects/<project>/workflow.yaml``
  (id :data:`PROJECT`).

A project picks one with ``workflow`` in its ``definition.json``; with none,
its own copy when it has one, else ``codebase``.

A workflow names
the ticket **states** and the **roles**.  A role is a goal (planner, solver,
reviewer, ...) played by an ACAI agent (``runner: acai``) or by an outside
agent such as Claude Code through the tracker MCP (``runner: external``).

An agent working a role *claims* the next ticket in one of the role's
``takes`` states (no other role takes them).  The ticket moves to the role's
``working`` state while it works; then the agent names the next state: an
outside agent with ``finish(state)``, an ACAI agent with a ``STATE: <name>``
line ending its reply (or its run graph's Ticket Outcome node).  Without a
choice the ticket goes to the role's ``next``; a failed run sends it to the
workflow's ``error_state``.  ``git: branch`` roles work in a task clone on a
branch named by ``branch``; ``publish: pr`` pushes that branch to the forge
and opens a pull request when the run succeeds, unless the ticket goes to the
error state.

Example::

    name: solve-and-review
    default_state: backlog
    error_state: blocked
    states:
      backlog: {description: Imported, not planned yet}
      ready: {}
      in_progress: {}
      review: {}
      blocked: {}
      done: {terminal: true}
    roles:
      solver:
        runner: acai
        agent: coder
        takes: [ready]
        working: in_progress
        git: branch
        branch: "agent/{id8}-{slug}"
        publish: pr
        goal: Implement the ticket.
        next: review

Files written before the flat model (roles with ``outcomes``) still load:
``outcomes.ok`` (or ``approve``) becomes ``next`` and ``outcomes.error``
the ``error_state``.

How an ACAI role does its run is itself a node graph: ``blueprint`` names a
workflow of the workflow library (``acai/workflows``, edited in the
Workflows editor; empty runs the task default, ``converse``).  ``checks`` is
the command a blueprint such as ``codebase-solve`` runs in the clone to check
the work (build + tests); empty uses the project's ``checks``.
"""

from __future__ import annotations

import os
import re
import shutil
from dataclasses import dataclass, field

import yaml

WORKFLOW_FILE = "workflow.yaml"
#: id of a project's own workflow (``projects/<p>/workflow.yaml``)
PROJECT = "project"
#: workflow of a project that picks none and has no copy of its own
DEFAULT_ID = "codebase"
BUILTIN_DIR = os.path.join(os.path.dirname(__file__), "workflows")
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")

RUNNERS = ("acai", "external", "software")
#: what a ``runner: software`` role does (no model: ACAI's own code, acai.tracker.software)
SOFTWARE_ACTIONS = ("ci", "conflicts", "children")
GIT_MODES = ("none", "scratch", "branch")
PUBLISH_MODES = ("none", "push", "pr", "draft_pr")


class WorkflowError(ValueError):
    pass


@dataclass
class State:
    name: str
    description: str = ""
    terminal: bool = False


@dataclass
class Role:
    name: str
    goal: str = ""
    runner: str = "acai"              # acai | external
    agent: str = ""                   # ACAI agent (runner: acai)
    model: str = ""                   # provider/model slug hint, informative for external
    takes: list[str] = field(default_factory=list)
    working: str = "in_progress"
    git: str = "none"                 # none | scratch | branch
    branch: str = "acai/{id8}-{slug}"
    publish: str = "none"             # none | push | pr | draft_pr
    next: str = ""                    # next state when the agent names none
    max_iterations: int = 0           # tool rounds per run (0: the agent's own cap)
    blueprint: str = ""               # run graph (acai/workflows id); "": task default
    checks: str = ""                  # command checking the work; "": the project's
    #: the server's dispatcher runs this (acai) role by itself when the
    #: project's ``auto_run`` is on; False: only by hand / ``acai tracker agent``
    auto: bool = True
    #: states this role may send a ticket to ([]: any state).  The error
    #: state is always allowed (a failed run goes there).
    targets: list[str] = field(default_factory=list)
    #: ``runner: software``: what ACAI does with the tickets in ``takes``
    #: (``ci``: wait for the pull request's CI checks; ``conflicts``: watch
    #: approved pull requests for conflicts with the base branch)
    action: str = ""
    #: ``runner: software``: the state a ticket goes to when the action finds
    #: a problem (red CI, a conflict); "": the workflow's error state
    fail: str = ""
    #: ``action: ci``: minutes to wait for the checks before handing the
    #: ticket on anyway (0: 90)
    wait: int = 0
    #: ``runner: acai``: where a failed run (the cap, the context, an error;
    #: not an outage) sends the ticket the first time, instead of the error
    #: state: e.g. ``backlog``, back to the planner to split it.  A second
    #: failure goes to the error state.
    give_up: str = ""
    #: work in progress cap: the role claims nothing from ``wip_new`` (new work,
    #: e.g. ``ready``) while ``wip`` tickets of the project are in ``wip_open``
    #: (open work: in progress, waiting for CI or review, sent back). 0: no cap.
    #: Reworks (the other states it takes) are always claimed.
    wip: int = 0
    wip_new: list[str] = field(default_factory=list)
    wip_open: list[str] = field(default_factory=list)
    #: a role that sends tickets back (a reviewer): after ``max_returns`` moves to
    #: ``returns`` from its working state, the next one goes to ``escalate``
    #: (empty: the error state) instead: a person decides. 0: no cap.
    max_returns: int = 0
    returns: str = ""
    escalate: str = ""

    def allows(self, state: str, error_state: str = "") -> bool:
        """This role may send a ticket to *state*."""
        return not self.targets or state in self.targets or (bool(error_state)
                                                              and state == error_state)


ROLE_FIELDS = ("goal", "runner", "agent", "model", "takes", "working", "git", "branch",
               "publish", "next", "max_iterations", "blueprint", "checks", "auto",
               "targets", "action", "fail", "wait", "give_up", "wip", "wip_new", "wip_open",
               "max_returns", "returns", "escalate")


@dataclass
class Workflow:
    name: str = "default"
    description: str = ""
    default_state: str = "backlog"
    #: where a ticket goes when a run fails (or publishing does)
    error_state: str = ""
    base_branch: str = ""             # empty: the project's default branch
    states: dict[str, State] = field(default_factory=dict)
    roles: dict[str, Role] = field(default_factory=dict)
    #: graph view positions: ``state:<name>`` / ``role:<name>`` -> {x, y}
    layout: dict = field(default_factory=dict)
    path: str = ""
    id: str = ""                      # library id, or PROJECT
    source: str = ""                  # builtin | workspace | project

    def role(self, name: str) -> Role:
        try:
            return self.roles[name]
        except KeyError:
            raise WorkflowError(
                f"no role {name!r} in workflow {self.name!r} "
                f"(roles: {', '.join(self.roles)})") from None

    def roles_taking(self, state: str) -> list[Role]:
        return [r for r in self.roles.values() if state in r.takes]

    def owner(self, state: str) -> Role | None:
        """The role that takes tickets in *state* (at most one)."""
        return next((r for r in self.roles.values() if state in r.takes), None)

    def split_state(self) -> str:
        """The state a ticket split into parts waits in (taken by a software
        role with ``action: children``); "" when the workflow has none."""
        return next((r.takes[0] for r in self.roles.values()
                     if r.runner == "software" and r.action == "children" and r.takes), "")

    def working_only(self, state: str) -> bool:
        """*state* only holds tickets a role is working on: nobody takes it,
        it is not the start, and agents do not move tickets there."""
        return (state != self.default_state and self.owner(state) is None
                and any(r.takes and r.working == state for r in self.roles.values()))

    def targets(self) -> list[str]:
        """States an agent may move a ticket to (not the working-only ones)."""
        return [s for s in self.states if not self.working_only(s)]

    def targets_for(self, role: Role | None) -> list[str]:
        """The states *role* may send a ticket to (its ``targets``, the error state)."""
        if role is None:
            return self.targets()
        return [s for s in self.targets() if role.allows(s, self.error_state)]

    def resolve(self, role: Role | None, word: str) -> str:
        """The state *word* names when finishing *role*: a state, ``ok`` (the
        role's ``next``) or ``error`` (the error state)."""
        word = (word or "").strip()
        if word in self.states:
            return word
        if word.lower() == "error":
            return self.error_state
        if word.lower() == "ok" and role is not None and role.next:
            return role.next
        raise WorkflowError(f"unknown state {word!r} (states: {', '.join(self.targets())})")

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "source": self.source,
            "name": self.name,
            "description": self.description,
            "default_state": self.default_state,
            "error_state": self.error_state,
            "base_branch": self.base_branch,
            "path": self.path,
            "states": {k: {"description": v.description, "terminal": v.terminal}
                       for k, v in self.states.items()},
            "roles": {k: {f: getattr(v, f) for f in ROLE_FIELDS}
                      for k, v in self.roles.items()},
            "layout": self.layout,
            # states an agent may move a ticket to, with the role taking each
            "targets": {st: (self.owner(st).name if self.owner(st) else "")
                        for st in self.targets()},
        }

    def to_file(self) -> dict:
        """What is saved: no defaults, no library bookkeeping."""
        out: dict = {"name": self.name}
        if self.description:
            out["description"] = self.description
        out["default_state"] = self.default_state
        out["error_state"] = self.error_state
        if self.base_branch:
            out["base_branch"] = self.base_branch
        out["states"] = {}
        for k, v in self.states.items():
            st: dict = {}
            if v.description:
                st["description"] = v.description
            if v.terminal:
                st["terminal"] = True
            out["states"][k] = st
        blank = Role(name="")
        out["roles"] = {}
        for k, r in self.roles.items():
            rd: dict = {}
            for f in ROLE_FIELDS:
                val = getattr(r, f)
                if f in ("runner", "takes") or val != getattr(blank, f):
                    rd[f] = val
            out["roles"][k] = rd
        if self.layout:
            out["layout"] = self.layout
        return out

    def summary(self) -> dict:
        return {"id": self.id, "source": self.source, "name": self.name,
                "description": self.description, "states": list(self.states),
                "roles": {k: {"runner": r.runner, "agent": r.agent, "model": r.model}
                          for k, r in self.roles.items()}}


def parse(data: dict, path: str = "") -> Workflow:
    """Build and validate a :class:`Workflow` from its YAML/JSON form."""
    if not isinstance(data, dict):
        raise WorkflowError("a workflow is a mapping")
    states_raw = data.get("states") or {}
    if isinstance(states_raw, list):
        states_raw = {s: {} for s in states_raw}
    states = {
        name: State(name=name, description=(v or {}).get("description", ""),
                    terminal=bool((v or {}).get("terminal", False)))
        for name, v in states_raw.items()
    }
    if not states:
        raise WorkflowError("a workflow needs states")

    roles: dict[str, Role] = {}
    legacy_error: list[str] = []
    for name, v in (data.get("roles") or {}).items():
        v = dict(v or {})
        takes = v.pop("takes", [])
        if isinstance(takes, str):
            takes = [takes]
        if "outcomes" in v:                 # before the flat model
            outcomes = v.pop("outcomes") or {}
            if not v.get("next"):
                v["next"] = outcomes.get("ok") or outcomes.get("approve") or ""
            if outcomes.get("error"):
                legacy_error.append(outcomes["error"])
        known = set(Role.__dataclass_fields__) - {"name", "takes"}
        unknown = set(v) - known
        if unknown:
            raise WorkflowError(f"role {name!r}: unknown keys {sorted(unknown)}")
        targets = v.pop("targets", None) or []
        if isinstance(targets, str):
            targets = [t.strip() for t in targets.split(",") if t.strip()]
        for key in ("wip_new", "wip_open"):
            if isinstance(v.get(key), str):
                v[key] = [t.strip() for t in v[key].split(",") if t.strip()]
        role = Role(name=name, takes=list(takes), targets=list(targets), **v)
        if role.wip and not (role.wip_new and role.wip_open):
            raise WorkflowError(f"role {name!r}: wip needs wip_new (new-work states) and "
                                "wip_open (states counted as open)")
        if role.max_returns and not role.returns:
            raise WorkflowError(f"role {name!r}: max_returns needs returns (the state counted)")
        role.auto = role.auto not in (False, "false", "no", 0, "0", "off")
        if role.runner == "software":
            if role.action not in SOFTWARE_ACTIONS:
                raise WorkflowError(f"role {name!r}: a software role needs an action, one of "
                                    f"{SOFTWARE_ACTIONS}")
            if not role.takes:
                raise WorkflowError(f"role {name!r}: a software role needs states it takes")
            # never claimed: the tickets stay in the state it takes while it works
            role.working = role.takes[0]
            role.git, role.publish = "none", "none"
        elif role.action:
            raise WorkflowError(f"role {name!r}: action is for runner: software")
        if role.runner not in RUNNERS:
            raise WorkflowError(f"role {name!r}: runner must be one of {RUNNERS}")
        if role.git not in GIT_MODES:
            raise WorkflowError(f"role {name!r}: git must be one of {GIT_MODES}")
        if role.publish not in PUBLISH_MODES:
            raise WorkflowError(f"role {name!r}: publish must be one of {PUBLISH_MODES}")
        if role.publish != "none" and role.git != "branch":
            raise WorkflowError(f"role {name!r}: publish needs git: branch")
        if role.blueprint and not re.match(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$", role.blueprint):
            raise WorkflowError(f"role {name!r}: bad blueprint id {role.blueprint!r}")
        if role.runner == "acai" and not role.agent:
            raise WorkflowError(f"role {name!r}: an acai role needs an agent")
        for s in [*role.takes, role.working, *([role.next] if role.next else []),
                  *role.targets, *([role.fail] if role.fail else []),
                  *([role.give_up] if role.give_up else []), *role.wip_new, *role.wip_open,
                  *([role.returns] if role.returns else []),
                  *([role.escalate] if role.escalate else [])]:
            if s not in states:
                raise WorkflowError(f"role {name!r}: unknown state {s!r}")
        roles[name] = role

    # a state belongs to one role at most, and nobody takes another's working state
    owner: dict[str, str] = {}
    for r in roles.values():
        for st in r.takes:
            if st in owner and owner[st] != r.name:
                raise WorkflowError(f"state {st!r} is taken by both {owner[st]!r} and {r.name!r}"
                                    " (a state has one owner)")
            owner[st] = r.name
    for r in roles.values():
        if r.takes and r.working in owner and owner[r.working] != r.name:
            raise WorkflowError(f"role {r.name!r} works in {r.working!r}, which "
                                f"{owner[r.working]!r} takes")

    error_state = data.get("error_state") or next(
        (s for s in [*legacy_error, "blocked", "failed"] if s in states), "")
    layout = data.get("layout") or {}
    if not isinstance(layout, dict):
        raise WorkflowError("layout is a mapping of node -> {x, y}")
    wf = Workflow(
        name=data.get("name", "default"),
        description=data.get("description", ""),
        default_state=data.get("default_state", next(iter(states))),
        error_state=error_state or data.get("default_state", next(iter(states))),
        base_branch=data.get("base_branch", ""),
        states=states,
        roles=roles,
        layout={k: {"x": float(v.get("x", 0)), "y": float(v.get("y", 0))}
                for k, v in layout.items() if isinstance(v, dict)},
        path=path,
    )
    if wf.default_state not in states:
        raise WorkflowError(f"default_state {wf.default_state!r} is not a state")
    if wf.error_state not in states:
        raise WorkflowError(f"error_state {wf.error_state!r} is not a state")
    return wf


def workflow_path(projects_dir: str, project: str) -> str:
    return os.path.join(projects_dir, project, WORKFLOW_FILE)


def _read(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


class _Dumper(yaml.SafeDumper):
    pass


def _str_repr(dumper, value: str):
    style = "|" if "\n" in value else None
    if style:
        value = "\n".join(line.rstrip() for line in value.splitlines()) + "\n"
    return dumper.represent_scalar("tag:yaml.org,2002:str", value, style=style)


_Dumper.add_representer(str, _str_repr)


def dump(wf: Workflow) -> str:
    return yaml.dump(wf.to_file(), Dumper=_Dumper, sort_keys=False, allow_unicode=True,
                     width=100)


def _write(path: str, wf: Workflow, header: str = "") -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        if header:
            f.write(header)
        f.write(dump(wf))
    os.replace(tmp, path)


def check_id(wf_id: str) -> str:
    if wf_id == PROJECT or not _ID_RE.match(wf_id or ""):
        raise WorkflowError(f"bad workflow id {wf_id!r}: lowercase letters, digits, - and _"
                            f" (and not {PROJECT!r})")
    return wf_id


def templates_dir(workspace: str) -> str:
    return os.path.join(workspace, "tracker", "workflows")


def _template_paths(workspace: str) -> dict[str, tuple[str, str]]:
    """id -> (path, source); a workspace template overrides a built-in."""
    out: dict[str, tuple[str, str]] = {}
    for root, source in ((BUILTIN_DIR, "builtin"),
                         (templates_dir(workspace) if workspace else "", "workspace")):
        if not root or not os.path.isdir(root):
            continue
        for fname in sorted(os.listdir(root)):
            stem, ext = os.path.splitext(fname)
            if ext in (".yaml", ".yml") and _ID_RE.match(stem):
                out[stem] = (os.path.join(root, fname), source)
    return out


def load_template(workspace: str, wf_id: str) -> Workflow:
    found = _template_paths(workspace).get(wf_id)
    if found is None:
        raise WorkflowError(f"no workflow {wf_id!r} in the library")
    path, source = found
    wf = parse(_read(path), path=path)
    wf.id, wf.source = wf_id, source
    return wf


def list_templates(workspace: str) -> list[Workflow]:
    out = []
    for wf_id in _template_paths(workspace):
        try:
            out.append(load_template(workspace, wf_id))
        except (WorkflowError, OSError, yaml.YAMLError):
            continue
    return out


def save_template(workspace: str, wf_id: str, data: dict) -> Workflow:
    check_id(wf_id)
    wf = parse(data)
    path = os.path.join(templates_dir(workspace), f"{wf_id}.yaml")
    _write(path, wf)
    return load_template(workspace, wf_id)


def delete_template(workspace: str, wf_id: str) -> None:
    found = _template_paths(workspace).get(wf_id)
    if found is None or found[1] != "workspace":
        raise WorkflowError(f"{wf_id!r} is not a workspace workflow (built-ins stay)")
    os.remove(found[0])


def load_project_copy(projects_dir: str, project: str) -> Workflow | None:
    path = workflow_path(projects_dir, project)
    if not os.path.isfile(path):
        return None
    wf = parse(_read(path), path=path)
    wf.id, wf.source = PROJECT, "project"
    return wf


def save_project_copy(projects_dir: str, project: str, data: dict) -> Workflow:
    """Validate and save the project's own workflow (the first save keeps the
    hand-written file as ``workflow.yaml.orig``)."""
    wf = parse(data)
    path = workflow_path(projects_dir, project)
    orig = path + ".orig"
    if os.path.isfile(path) and not os.path.exists(orig):
        shutil.copy2(path, orig)
    _write(path, wf, header=f"# Workflow of {project}: edited on the project page.\n")
    return load_project_copy(projects_dir, project)


def selected_id(projects_dir: str, project: str, selected: str = "") -> str:
    """The workflow id a project uses (see the module doc)."""
    if selected:
        return selected
    return PROJECT if os.path.isfile(workflow_path(projects_dir, project)) else DEFAULT_ID


def load(projects_dir: str, project: str, *, workspace: str = "",
         selected: str = "") -> Workflow:
    """The workflow *project* uses.  *selected* is its ``definition.json``
    ``workflow`` (empty: its own copy, else :data:`DEFAULT_ID`)."""
    workspace = workspace or os.path.dirname(os.path.abspath(projects_dir))
    wf_id = selected_id(projects_dir, project, selected)
    if wf_id == PROJECT:
        wf = load_project_copy(projects_dir, project)
        if wf is None:
            raise WorkflowError(f"project {project!r} selects its own workflow but has no "
                                f"{WORKFLOW_FILE}")
        return wf
    return load_template(workspace, wf_id)


def slugify(text: str, max_len: int = 40) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:max_len].rstrip("-") or "task"


def branch_name(role: Role, task_id: str, title: str) -> str:
    return role.branch.format(id=task_id, id8=task_id[:8], slug=slugify(title),
                              role=role.name)
