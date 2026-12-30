# AGENTS.md: notes for agents working on ACAI

ACAI ("Açaí", package `acai-swarm`) is an agent harness with sandboxing. It runs on a DGX Spark homelab: a FastAPI
orchestrator plus HTTP workers, an OpenAI-compatible LLM backend, and tools that run either in-process or in a Podman
sandbox. The goal is for it to become the single place for homelab inference: agents, image generation, LoRA, TTS and
embeddings.

## Layout (paths relative to `acai/`)

| Area | Where | Notes |
|---|---|---|
| CLI | `cli/` (argklass, auto-discovered) | `acai uber` = orchestrator + in-process worker (the production entry). Also `orchestrator`, `worker`, `serve`, `mcp`, `knowledge`, `audit` |
| Server / REST | `orchestrator/server.py` `routes()`, `orchestrator/routes/*` | `POST /agent/converse` → `lb.acquire()` → `tasks.registry.get_graph(kind).run(work)` → event stream |
| Event transport | `orchestrator/transport.py` | Graphs yield transport-free `{"event_type","data"}` dicts. `graph_events()` (meta/error/audit_complete, audit) + `stream_response()` (SSE default, NDJSON via `?transport=ndjson` or `Accept`, sequence `id`s, keepalive every `ACAI_STREAM_KEEPALIVE`=15 s) + `send_ws()`; WebSocket turn endpoint `/agent/converse/ws` (`{"type":"converse",...}` / `{"type":"cancel"}`). Never hand-write SSE in a route |
| Agent loop | `tasks/graph.py` `TaskGraph` | `prepare()` → `dispatch()` → `_run_with_tools()` (capped by `_MAX_TOOL_ROUNDS=20`), checkpoint/resume, subagent tools, `_try_compress_conversation()` |
| Graphs | `tasks/{converse,think,converse_scribe,uber}.py`, `tasks/dynamic.py` + `tasks/nodes.py` (JSON workflows) | registry in `tasks/registry.py` |
| Agent-loop nodes | `tasks/nodes_agent.py` (options, tool steps, shell), `nodes_context.py` (context engineering, Freehand transcript), `nodes_hitl.py` (ask/approve/notify, memory), `nodes_hooks.py` (hook workflows); `tasks/hooks.py` (`LoopHooks`); `provider/sampling.py` | see roadmap item 6 |
| Agents (data) | `agents/<name>/{definition.json,system.j2}` | `AgentDef` in `orchestrator/agent_store.py`. Copy-on-write overrides go in `workspace/agents/`. Workflow-local agents live in `workflows/<wf>/agents/` |
| Prompt build | `orchestrator/agent_store.py` `resolve_task()` / `hydrate_task()` / `compress_messages()` | see `docs/agent-resolution.md` |
| Tools | `tools/*.py`, discovered by `orchestrator/tools.py` | each public function becomes a tool named `<module>_<fn>`, with a schema built from type hints and the docstring. `@tool(permissions, resources, sandbox, scope)` |
| Skills (data) | `workspace/skills/<ns>/<name>/{tool.json,run.py,README.md}` | `orchestrator/skill_store.py`. Agents can edit them via `tools/skills.py` |
| Providers | `provider/{config,registry,base,server}.py` | `vllm` / `llamacpp` / unknown → `VLLMAdapter` (OpenAI-compatible); also `openai`, `anthropic`. Tool calling is native only. The tool-call parser is guessed from the model name (`_MODEL_PARSER_MAP`) |
| Sandbox | `worker/sandbox/{base,container}.py`, `worker/sandbox_proxy.py`, `Containerfile` | rootless Podman `acai-sandbox` image, entrypoint `acai mcp`. bubblewrap/nsjail are stubs |
| Memory (retrieval) | `memory/` (`index.py` `MemoryIndex`, `sqlite_index.py`, `lance_index.py`, `embed.py`, `chunk.py`, `ingest.py`, `service.py`, `bench.py`), `orchestrator/routes/memory.py`, `tools/memory.py` | Chunked hybrid index (keyword + vector, RRF) over `workspace/knowledge`, agent notes (`workspace/memory/notes/`) and the current project's AGENTS.md/README/docs. Used for every `knowledge_context` (`_auto_knowledge_context` → `memory.service.knowledge_context`, legacy lookup as fallback) |
| Self-improvement | `improve/` (`traces.py` `Trace`/`iter_traces`, `score.py` `score_trace`/`summarize`/`format_report`, `__main__.py`), nodes `load_traces`/`score_traces`, `workflows/self-improve/` | Audit runs → normalised traces (runs without `outcome.json` are derived from events) → rule-based scores per (agent, model). `python -m acai.improve --dir $ACAI_WORKSPACE/.audit [--days N] [--json]` |
| Knowledge (documents) | `knowledge/{store,db,vectors}.py`, `tools/knowledge.py` | Markdown files + SQLite tags/PMEST + FTS5 + legacy `VectorStore`. The documents memory indexes; the scribe/curator edit them |
| Audit | `utils/audit.py` `AuditTrail` | `{audit_dir}/{request_id}/audit.json` + `payload-*.json`. This is the trace source for self-improvement |
| Queue | `queue/work.py` | SQLAlchemy, `workspace/work.db`. `TaskNote` = ticket history; `claim()` atomic |
| Ticket tracker | `tracker/{workflow,service,forge,client,mcp_server,agent,todo}.py`, `orchestrator/routes/tracker.py`, `cli/tracker/` | Project workflows (states + roles), claims, notes, branch → PR. See "Ticket tracker" below |
| UI | `ui/` | React + Vite + Chakra v3 + React Flow |
| Legacy (broken) | `server/`, `models/`, `retired/` | old Flask model server: wrong imports, many empty files. Don't build on it |

### Event transport rules

- The producer (the graph) runs in **one dedicated task** feeding a bounded queue (`transport.pumped`). Never drive a
  graph generator with per-step `ensure_future(__anext__())`: steps would run in different tasks, which breaks aiohttp
  timeouts and contextvars.
- Never `yield` inside a `finally` of a streaming generator: on client disconnect it raises `RuntimeError` (async
  generator ignored GeneratorExit). Finalise in `finally`, yield after it.
- A client disconnect cancels the run. Tool loops resume from their checkpoint on the next turn; task runs are marked
  failed ("Client disconnected") with partial work committed.
- Worker ↔ orchestrator (`/llm/complete`, `/tools/call`, sandbox proxy) is still SSE parsed by
  `orchestrator/iterator.py`. That is an internal protocol, separate from the client transport.

## Ticket tracker

- Workflows are flat FSMs of ticket **states** (stored in `Task.status`) and **roles** (`tracker/workflow.py`),
  kept in a library: built-in templates `acai/tracker/workflows/<id>.yaml` (`codebase` = default, `simple`),
  workspace templates `workspace/tracker/workflows/<id>.yaml` (override a built-in of the same id) and a
  project's own copy `workspace/projects/<p>/workflow.yaml` (id `project`). `Project.workflow` (definition.json)
  picks one; empty = its own copy if it has one, else `codebase`. The first UI save over a hand-written copy
  keeps it as `workflow.yaml.orig`. `layout` holds the graph positions (`entry` / `role:<r>`).
- Ownership: a state is taken by at most one role (validated), and a role's `working` state can't be taken
  by another. The **agent picks the next state**: ACAI agents end their reply with `STATE: <state>`
  (`TrackerService.picked_state`) or a run graph's Ticket Outcome names it; external roles call
  `finish(state=...)`. No pick → the role's `next`; a failed run, failed publish or no pick without `next` →
  the workflow's `error_state`. Agents may move a ticket to any state except working-only ones. Old files
  with `outcomes` convert on load (`ok`/`approve` → `next`, `error` → `error_state`).
- A role: `goal`, `runner` (`acai` = an ACAI agent, `external` = Claude Code through the MCP or a person,
  `software` = ACAI's own code: `action`, `fail`, `wait`), `targets` (states it may pick),
  `agent`, `takes` (states it claims from), `working`, `git` (`none` | `scratch` | `branch`), `branch` template
  (`{id8}`, `{slug}`), `publish` (`none` | `push` | `pr` | `draft_pr`), `next` (default next state),
  `max_iterations`, `blueprint` (the run graph: an `acai/workflows` id, edited in the Workflows editor; empty =
  `converse`) and `checks` (empty = `Project.checks`, the project's build + test command).
- `codebase-solve` (blueprint of the `codebase` solver, source in its `workflow.py`): agent works, then the
  Ticket node's `checks` run in the clone (Shell node); failures go back to the agent, at most 4 rounds; still
  failing → Ticket Outcome `state="error"` (→ `error_state`). Tracker nodes (`tasks/nodes_tracker.py`): **Ticket** reads
  `work["ticket"]` (set by `run_task`), **Ticket Outcome** sets `work["ticket_result"]`, which `finish()` applies.
- UI: project page → **Workflow** (`?view=workflow`, `ProjectWorkflowView.tsx`, drawn like the Workflows
  editor with its exported `C` palette and `PinHandle`): pick / use a library workflow, inspect nodes, edit,
  save as the project's workflow or as a template; also the project `checks` command. One **Entry** node lists
  every ticket state as an output pin (start / on error / final pills, amber = no owner, `+ state`); wiring a
  state pin to a role's `takes` pin assigns it (rewiring moves it: one owner per state). A state used only as
  a role's `working` state is not a pin: it is the ⏵ badge after the role's name (set in the inspector).
  TrackerPanel's "finish → state" picker moves a worked ticket by hand.
- Flow: `claim(project, role)` takes the best eligible ticket (priority, then age; deps resolved) and moves
  it to `working` (`ext.role`, `ext.claimed_from`; `git: branch` also names `ext.branch` once, kept across
  reworks, and syncs the project repo's base branch with the forge). ACAI roles then run through
  `POST /tasks/{id}/run`: the role's agent, `TrackerService.run_prompt` (ticket, goal, last notes, where it
  works), a clone in `<project>/../.task-clones/` on the ticket branch (`scratch`: origin removed). On
  success the branch is pushed to the project repo even when the agent committed everything itself, then
  `finish()` stores the reply as a `run`/`plan` note, publishes (project repo → `origin` + `gh pr create`)
  and moves the ticket to the picked state (publishing unless the target is `error_state`; a branch
  without commits goes to `error_state` with a note). External roles end with `finish(state=...)` /
  `transition(state=...)`; the ticket must be in the role's working state.
- Dispatcher (`tracker/dispatch.py`, started with the app; `ACAI_TRACKER_DISPATCH=0` disables it): for
  projects with `auto_run` (definition.json, project page Workflow inspector) it claims tickets for every
  `runner: acai` role with `auto` (default true) and runs them in the server (`run_ticket_in_server` →
  `_prepare_task_run`, the body shared with `POST /tasks/{id}/run`): `tracker.per_role` runs per role and `tracker.max_runs` in all (acai.yaml or `ACAI_TRACKER_*`, both default 1; lython runs 2/2 since 2026-12-28), roles further down the `next` chain first (`role_depths`), a role's `takes` in listed order (`WorkQueue.claim`). More than one run needs `worker.max_sandboxes` ≥ runs: `SandboxProxy` keeps one sandbox per project path up to that limit (default 1 = the old behaviour, where a call for another clone stopped the running sandbox, so two runs restarted each other's mid-command); beyond it, sandboxes whose clone is gone go first, then the least recently used,
  every 30 s and on each ticket move (`TrackerService.subscribe`). A failed run pauses the role 5 min
  (`run_ticket_in_server` raises on a failed/released run). A run that loses its LLM / worker
  (`server._is_infra_error`) releases the ticket back with its partial work pushed, instead of `error_state`.
  A final reply cut by the output-token limit (`finish_reason: length` → `truncated` event, `Acc.truncated`)
  gets up to 3 continuation turns (`graph._MAX_CONTINUATIONS`), then the run fails. A turn's folded `<tool_history>` is capped at `ACAI_HISTORY_TOOL_BLOCK_CHARS` (40000; newest calls kept),
  and `enforce_context_limit` cuts the middle of the largest messages when few huge ones overflow (`_shrink_largest`):
  a ~500-call solver turn once folded into 9 messages of ~259k tokens and the worker rejected it. A run released
  by a restart resumes from its checkpoint: `_resume_from_checkpoint(work)` restores the work dict that `prepare()`
  sets (without it the tool calls lost `project_path` and ran in the workspace, and the role's `max_iterations`
  fell back to 20); a loop stopped at its limit clears the checkpoint before yielding the error (callers stop
  there, and the role's wrap-up turn then resumed the loop); a fresh task clone drops the ticket's old checkpoint.
  Sandboxes get
  `--memory-swap` = `memory_limit`: a runaway is OOM-killed in its container, not swap-thrashing the host
  (system PSI trips the LLM server's memwatch). Claims
  are signed `acai-dispatch:<role>`; on startup those left in a working state (server killed) are released
  back, and a shutdown mid-run releases too. `GET /tracker/dispatch` = what it runs.
- `POST projects/{p}/claim` takes `wait` (s, ≤ 3600): long-poll until a ticket arrives (woken by the same
  hook). The role MCP's `wait_for_ticket(minutes)` and `acai tracker agent`'s loop use it.
- Routes `/agent/tracker/...`: `projects/{p}/workflow` (GET; PUT `{"use": id}` or `{"workflow": {...}}`),
  `projects/{p}/workflows` (choices), `projects/{p}/board|tasks|claim`, `workflows[/{id}]` (library; PUT/DELETE
  workspace templates), `workflows/validate`, `tasks/{id}` (`?pr=1` adds CI checks),
  `tasks/{id}/notes|transition|release|publish|diff`.
- CLI: `acai tracker board|agent|import_todo|mcp`. `acai tracker agent --project P --role R [--once]` claims
  and runs tickets for an ACAI role. `acai tracker mcp` is the stdio MCP server (registered for Claude Code
  at user scope as `acai-tracker`; it calls the HTTP API, `ACAI_URL`).
- Per-agent MCP: `acai tracker mcp --project P --role R` serves one role only (instructions = its goal;
  tools `my_role`, `my_queue`, `next_ticket`, `wait_for_ticket`, `finish(task_id, state, comment)` (state ∈ the workflow's targets or `error`), `release`,
  `ticket`, `diff`, `note`, `create_ticket`; roles that take nothing get no queue tools). Registered:
  `lython-reviewer`, `lython-refiner`. Claims/notes are signed `claude:<role>` (`--agent` overrides).
- lython (test project, `workspace/projects/lython/`, repo clone in `workspace/.worktrees/lython`):
  planner (Qwen, scratch) → solver (Qwen, branch `acai/{id8}-{slug}`, PR) → reviewer (Claude). Its build
  runs in the sandbox with `/opt/acai/workspace/tools/lython-build.sh <clone> [target]`
  (`sandbox-venv` in the container, `lython-venv` on the host; both need conan, `libclang==18.1.1` and
  `argklass` for `lython/header/header.py`, which generates `src/generated.cpp`; shared `CONAN_HOME=tools/conan`; acai.yaml
  sandbox mounts `tools/` read-only and `tools/conan` writable, memory 12G). Until arm64 is fixed upstream,
  the script compiles through `tools/cxx-noavx` (drops `-mavx2`).
- The sandbox proxy's 300 s cap per tool call grows with the tool's own `timeout`/`timeout_s` argument.
- lython checks (`Project.checks`) = `tools/lython-check.sh <clone>`: build (all compiler errors listed) + ctest
  (failed tests rerun with output), run by the solver's `codebase-solve` blueprint. Builds use the shared
  `tools/ccache` (`CCACHE_BASEDIR` = the clones' parent, so a new clone hits master's objects); static `ccache`
  and `rg` live in `tools/bin`, on the sandbox PATH via acai.yaml `sandbox.env` (container backends pass it
  as `-e`). `POST /agent/tracker/restart[?now=1&timeout=s]` stops dispatching, waits for the runs in flight,
  then restarts the service (`DELETE` cancels).
- Project guide (`acai/improve/project_guide.py`, blueprint `project-learn`, nodes in `tasks/nodes_learn.py`):
  `project_digest` reads the saved ticket runs (`workspace/projects/<p>/<ticket>/conv_N.json`) not yet in
  `guide-state.json` plus review notes / comments / plans, and counts per ticket what repeats (files read,
  searches, non-generic commands, errors of commands that ran something); the workflow-local `librarian`
  agent (read-only code tools) checks it in the main checkout and replies with the whole updated guide;
  `save_project_guide` writes `workspace/projects/<p>/AGENTS.md` (refused if < 200 chars, no heading, or
  under half the old one), keeping `guide-history/<stamp>.before.md` + `.diff`. `resolve_task` loads the
  guide into every agent's project instructions (before the repo's AGENTS.md; `context_sources: ["-"]`
  turns both off). Trigger `workspace/triggers/lython-learn.json`: nightly 05:30 UTC; fewer than 3 new runs
  = no model call.
- Agent tools for fewer turns (from the 2026-12-28 run review, ~660 calls per ticket): `code_show_symbol`
  (definition by name via the brace scanner `tools/_lib/cscan.py`, also behind `code_file_outline`'s line
  ranges), `code_batch` (a list of calls expanded by `TaskGraph._run_batch`: each inner call goes through
  `execute_tool_call`, so allow-list, hooks and sandbox apply; no conversation rows of its own),
  `filesystem_edit_file(edits=[...])` / `filesystem_apply_patch` (`tools/_lib/textedit.py`: tolerant match
  tiers, closest-lines hint, numbered result), `code_build` / `code_run_tests` (`tools/_lib/diagnostics.py`:
  every compiler / link error, ctest failures, gdb backtrace of a crashed test; gdb is in the sandbox image
  since 2026-12-28). A run that ends on an unfinished reply (no `STATE:` line, short or ending with ":") gets
  up to 2 nudges (`graph._MAX_NUDGES`) instead of finishing. Every tool loop with a cap of 6+ gets one
  "[harness] N tool rounds left" user message 3 rounds (2 under a cap of 10) before it (`_rounds_left_note`).
- `tracker_file_ticket` (`tools/tracker.py`, coder + planner, resource `tracker:create`): an agent files a
  problem off its ticket as a new ticket (default state, label `found-by-agent`, `ext.source` = the ticket
  worked, a note on that ticket). Ticket id and role reach it through the tool context (`ticket`, `role`,
  set in `TaskGraph` from `work["ticket"]`). Open tickets with a similar title are not filed twice; at most
  3 per source ticket.
- Tool usage statistics per agent (`utils/tool_stats.py`): `AuditTrail` tallies, per agent, the tools it was
  offered (`audit.offer`, called from `_resolve_tools`) and each call's errors, refusals ("not permitted"), time,
  result size (`tool_end.result_chars`), batch membership and aliases (`tool_end.resolved`). `finalize` folds the
  outcome into `{audit_dir}/tool_stats.db` (survives `acai audit clear`; idempotent by run id). Read it with
  `acai audit tool-stats [--agent coder --days 7 --json --backfill]` or `GET /tool-stats`. Suggestions: `defer`
  (offered in ≥10 runs, called in <5 %: move it to an on-demand set, don't delete it), `fix` (≥20 calls,
  ≥20 % fail), `add` (asked for, not offered), `trim` (results ≥8000 chars on average). Runs before 2026-12-28
  (backfilled) have no offered lists or timing.
- Per-project sandbox (`Project.sandbox`, Edit Project modal → Sandbox): overrides of the system `sandbox:`
  config, keys `image`, `containerfile`, `memory_limit`, `network`, `gpu`, `env` (merged over the system env),
  `readonly_paths` / `writable_paths` (added to the system mounts); validated by
  `projects.clean_sandbox_overrides` (PATCH /projects/{name} → 400 on bad input). The graph sends them as
  `ctx["sandbox"]`; `sandbox_proxy.effective_config` merges them and a config change recycles that project's
  sandbox. A project image must be `FROM localhost/acai-sandbox` (the container runs ACAI's tool server). A
  `containerfile` alone is built as `acai-sandbox-<dir>:<sha10 of the file>` (rebuilt when it changes; the
  base image is built first if missing). An image that is neither the default nor from a containerfile is pulled,
  never built from acai's Containerfile.

- Less trial and error, from the 2026-12-28 review of a full lython day (18.5k calls, 2.2 review rounds per PR,
  18 % of calls the 6th+ identical repeat). What a program can check is not left to an agent:
  - **Role `targets`**: the states a role may send a ticket to (empty = any; the error state always). Enforced in
    `finish()` (a bad pick falls back to `next`, with a note), in `transition(outcome=)` (TrackerError) and the role
    MCP; `run_prompt` lists only those. Before it, the lython solver approved its own PRs (`STATE: done`, #36, #39).
  - **`runner: software`** roles (`tracker/software.py`, played by the dispatcher every pass, `SoftwareRoles.tick`
    in a thread; never claimed: `working` = `takes[0]`; all projects, `auto: false` turns one off). `action: ci`
    waits for the PR's checks on the pushed head (`forge.pr_status` + `headRefOid`): green → `next`, a failure →
    `fail` with the error lines of each failed job (`forge.failed_log`, `gh run view --job --log-failed`), no checks
    after 10 min or still running after `wait` min (default 90) → `next` with a note. `action: conflicts` watches
    tickets in its state (`done`) with an open PR: `mergeable == CONFLICTING` → `fail` with the files
    (`forge.conflicting_files`). `codebase` and lython: solver → `ci` (software) → `review`; `done` watched.
  - **Git by ACAI** (`tracker/branchwork.py`): a `git: branch` run starts with `origin/<base>` merged into the
    ticket branch (`merge_base`; conflicts are left in progress with their markers, listed in `ext.merge_conflicts`
    and in the prompt's "Merge conflicts to resolve first"); the agent only edits; at the end ACAI commits with the
    agent's summary as the message (`commit_work` + `commit_message`, refuses while a marker is left, concludes a
    merge) and pushes. `_finalize_git` skips ticket runs; partial-work commits skip a merge in progress. Branch-role
    runs are not offered `branchwork.EXCLUDED_TOOLS` (`work["exclude_tools"]`, filtered in `_resolve_tools`).
  - **Loop guard** (`hooks.LoopGuardHook`, on every tool loop): remembers every (tool, args) of the loop, per
    *epoch* (a call that may write starts a new one: edit tools, shell commands matching `_SHELL_WRITE_RE`). Within
    an epoch the 2nd identical call with the same result gets a note, the 3rd+ is not run (the earlier result comes
    back with the note), and after `stop_after` (12) refused calls the loop stops like at its cap
    (`ctx.state["loop_guard"]["stop"]`, audit `turn.loop_stop`) and a ticket run gets its wrap-up turn.
  - **Text tool calls**: a reply whose calls came back as text (`<tool_call><function=…>` or Hermes JSON) and no
    parsed call has them recovered (`graph.recover_text_tool_calls`, in `Acc`) and run.
  - **lython review checks** (`workspace/tools/lython-review.py`, run by `lython-check.sh` after ctest passes; report
    in `<clone>/.git/acai-review.md`, attached to the ticket as an `acai-checks` note with `.git/acai-allow`):
    conflict markers, `# > ` case headers, deleted `# >> error::` expectations, `#if`/`#endif` balance, blank line
    before RST titles, `lython lint --quiet` over tests/rvm vs master, code change without a test, and the
    branch's tests run on master's code (must fail somewhere). Master is one tree, `tools/lython-base/tree`, synced
    in place to the merge base (only changed files rewritten) and built with `CCACHE_BASEDIR=tools/lython-base`
    (warm: about a minute), under a flock. An intended finding is acknowledged by the agent with
    `<check>: <why>` in `.git/acai-allow` (reviewer sees it). `LYTHON_CHECK_NO_REVIEW=1` or a ctest regex skips them.
  - **Splitting tickets** (2026-12-28: tickets too big for one run burned a day). A planner may end with
    `STATE: <split state>` and `PART: <title>` sections (`PART (parallel): …` does not wait for the part before
    it); `TrackerService.split` makes one child ticket per part (`parent_task`, priority/labels copied, `split`
    label, the shared plan as a `plan` note, in the planner's `next`), each depending on the previous one. A
    dependency is resolved when its PR is merged (`ext.pr_state`) or it reached a terminal state with no PR
    (`ext.resolved`, set by `transition`; `WorkQueue._deps_resolved`). The split state is taken by a software
    role `action: children` (`software._children`): all parts finished → `next`. Fewer than 2 parts falls back to
    the planner's `next`. Role `give_up` (lython solver: `backlog`): the first failed run (cap, context, crash)
    or the first pick of the error state / `give_up` goes there to be re-planned or split (`ext.gave_up`); the
    second goes to the error state. No publish on a give-up or split.
  - **Loop guard results** are compared after `hooks.stable_result` (temp script names, pids, addresses, clock
    times, durations removed), and `max_same` (10) runs of one call in an epoch are refused whatever the result
    (flaky tests): lython 5957e84a ran one script 400+ times because each result carried a new pid.
  - **Run health** (`acai/utils/run_health.py`, `GET /run-health?hours=&project=`, UI page `/health`): events
    written as they happen into `tool_stats.db` (`health_events`, `live_runs`, `live_tools`), so runs killed by a
    restart still count. Fed by `AuditTrail.observe/record/finalize` (tool errors, loop-guard `loop_repeat` /
    `loop_detected` (+`capped`) warnings, `turn.loop_stop`, tool-round cap, error text with "context length"),
    `sandbox_proxy` (eviction of a sandbox whose clone still exists), `dispatch.recover` (`run_released`) and
    `TrackerService.finish` (`give_up`, `split`). Server start marks `running` rows `interrupted`.
  - **Commands in parallel** (2026-12-29 review: tools took 20 h vs ~2.3 h of LLM, 1.5 calls in flight for 3.7
    agents on 20 cores, 1.03 calls per round). `plan_tool_batches` lets commands that change no file
    (`acai/tasks/parallel.py` `exec_kind`: `shell_bash`/`shell_run`/`code_run_tests`/`code_lint`/`code_typecheck`
    whose command has no heredoc, `sed -i`, `cp`/`mv`/`rm`, redirect outside /tmp, mutating git, install, kill…)
    run together with reads, at most `EXEC_PARALLEL_LIMIT` (4) per batch and one direct build (`make`, `ninja`,
    `cmake --build`, `code_build`); writes and commands never share a batch, so edit → build keeps its order.
    Wrapper scripts that build take their own lock (`lython-build.sh`: flock on `build/.lython-build.lock`). The
    write test is narrower than the loop guard's `_SHELL_WRITE_RE` (that one only starts a new epoch).
    `SerialRunNudge`: three rounds in a row of one test/run command with no edit between → a `[harness]` note
    (max 2 per run, audit `turn.serial_nudge`). **Background jobs**: `shell_bash`/`shell_run(background=true)`
    start a job (`tools/_lib/jobs.py`, in the process that runs the shell tools: the task's sandbox; owned by the
    run's conversation/task id; max 4 running; default timeout 1 h, group-killed), every later shell result lists
    the jobs that ended, `shell_wait(job, timeout_s, tail_lines)` collects them. lython: `tools/lython-test.sh
    <repo> sema vm:"filter" --ctest REGEX` builds once and runs the programs at once in Catch2 shards with
    ctest's filters (a bare `rvm_test` runs the program cases: 100 s vs 3 s); sandbox env `CTEST_PARALLEL_LEVEL=8`.
  - **Flow limits (2026-12-30 review: 12 lython tickets open for 4 solvers, PRs at review round 4, 488 empty
    runs while the LLM was down)**. Role `wip` / `wip_new` / `wip_open`: no claim from the new-work states while
    `wip` tickets sit in the open states (reworks are always claimed; a claim by id is not capped;
    `WorkQueue.count`). Role `max_returns` / `returns` / `escalate`: after N moves of the role to `returns`
    from its working state (counted from the transition notes), the next goes to `escalate` (default the error
    state), checked in `TrackerService.transition`. The dispatcher's `llm_ready` (server: GET
    `<active provider>/v1/models`, 5 s) gates every claim; `GET /tracker/dispatch` shows `llm_down`.
    `forge.failed_log` falls back to the jobs API (`gh run view --log-failed` is empty for reusable-workflow jobs
    such as "build / build-wasm"), ranks compiler errors / failed tests / sanitizer reports (with their frames)
    first and drops program log lines (`[E] `). Run files are numbered max+1 (count+1 overwrote a run once one was
    removed). lython since 12-30: solver → review (Claude) → ci (software) → done, solver `wip: 6`, reviewer
    `max_returns: 3` → blocked; an external `unblocker` role (Claude, MCP `lython-unblocker`) takes `blocked`.
    lython-review.py also checks `debug-prints` (DBG / fprintf(stderr) / std::cerr added under src/).
## Runtime

- systemd `acai.service`: `/opt/acai/.venv/bin/acai uber --host 0.0.0.0 --port 5050 --extern_llm 1` with
  `ACAI_WORKSPACE=/opt/acai/workspace`.
- Workspace contents: `acai.yaml` (absent, so the default provider is used: vLLM `Qwen/Qwen3-Coder-Next-FP8` at
  127.0.0.1:9123), `conversations/`, `projects/<p>/`, `knowledge/`, `agents/`, `skills/`, `logs/llm_server_*.log`,
  `work.db`, `.audit/`.
- Config precedence: env `ACAI_<SECTION>_<KEY>` > YAML > default (`orchestrator/config.py::option`).
- `orchestrator/env.py` points the HF and flashinfer caches at `/opt/milabench/...` when that directory exists, so it
  shares the model cache with milabench.

## Tests

- The production venv `/opt/acai/.venv` has **no pytest**. Don't install dev tools into it. Instead, install them
  into a separate directory and put that on `PYTHONPATH`:
  `uv pip install --python /opt/acai/.venv/bin/python --target <dir> pytest pytest-timeout pytest-asyncio pytest-xdist`,
  then `PYTHONPATH=<dir> /opt/acai/.venv/bin/python -m pytest tests/<area>`.
- `tox.ini` addopts use `-n auto --dist loadfile` (xdist required) and `xfail_strict`.
- Graph tests use the mock worker in `tests/tasks/conftest.py`. They need no GPU or model, so new agent-loop code
  should be tested this way.
- **Line endings: LF only.** `.gitattributes` (`* text=auto eol=lf`), `.editorconfig`, a pre-commit `mixed-line-ending --fix=lf`
  hook and local `core.autocrlf=input` / `core.eol=lf` enforce it. Never write CRLF.
- Integration tests live in `tests/integrations/` and need a live model and/or Podman.
- The memory tests run the Lance backend only when `lancedb` is importable. Install the optional deps into a separate
  `--target` dir as well, then **delete the copies of packages the venv already has** (numpy, pydantic, …) so they
  don't shadow the production versions.
- Never use `patch.dict("sys.modules", {})` in tests: on exit it unloads modules first imported inside the block, and
  a second import of `acai.knowledge.db` breaks SQLAlchemy in later tests (it only fails under some xdist orderings).

## Homelab rules (shared machine: read before running anything)

- **The GPU belongs to the milabench homelab queue**, run by a separate Claude session (see `/opt/milabench/runs/QUEUE.md`).
  Never start a model server, download or GPU job on the Spark from ACAI work while that queue is running. Develop
  against mocks, recorded traces and CPU-only embeddings.
- **The milabench config is read-only from ACAI.** `/opt/work/benchdevenv/milabench/config/homelab/*.yaml` is edited
  live by the runner session. ACAI only *reads* it (model catalog).
- Spark GB10 unified memory: cap GPU memory fraction at **0.65**. At 0.75 the driver hit `NV_ERR_NO_MEMORY` and froze
  the machine. memguard kills jobs below 6 GiB free. Use `MAX_JOBS=4` for FlashInfer JIT.
- The 2 TB USB SSD crashed the machine on 2026-11-16. Put nothing ACAI or queue related on it.
- Deleting anything under `/opt/milabench/data/hub` (shared model cache) needs the user's explicit OK.

## Milabench as a model catalog

- Configs: `/opt/work/benchdevenv/projects/homelab/configs/homelab/` (the homelab repo, the catalog default since
  2026-12-18; `milabench/config/homelab/` is an older copy) (`_base.yaml` bases, plus text, toolcall, coding-agent,
  thinking, embeddings, image, image-edit, tts, finetune, finetune-diffusion, vision, ocr, …). An entry has
  `inherits`, `definition` (bench dir), `server.backend` (vllm / vllm-omni / sglang / trtllm / raw command),
  `server.argv` (the model as a bare key, plus engine flags) and `client.argv.--model`.
- Server launch code: `milabench/commands/serving.py` (`InferenceServer`, `VLLMServer`, `OmniServer`, …,
  `cap_memory_fraction`, `kv_cache_budget`). The machine-wide environment is in `scripts/homelab/run.sh`.
- Results: `/opt/milabench/runs/homelab.2026-11-11_00-11-41/report/{report.md,report.json,report.csv}`. Quarantine
  list: `/opt/milabench/homelab-quarantine.json`.
- **ACAI's catalog (`acai/catalog/`, read-only):** `milabench.py` re-implements milabench's loader (`include`,
  `merge` with `!delete`/`append`, `inherits` with tag union, `matrix`) instead of importing milabench (its import
  needs `pathspec`, `omegaconf`, `ovld`, … that the ACAI venv lacks). One entry per leaf bench of each `*.yaml`
  (`multigpu.yaml` skipped; `all.yaml` contributes only its own entries, filed under their `group`), joined with the
  newest `<runs>/homelab.*/report/report.json`. `-think`, `-lcbfull` and `-think-lcbfull` entries are variants:
  their quality scores fold into the base entry. `activate.py` turns an entry into a `ProviderConfig` with a
  `kind` (`entry_kind`):

  | entry | kind | server |
  |---|---|---|
  | vLLM serving | `chat` | `vllm serve` from `/opt/milabench/venv/homelab-serving` (`hub.vllm_bin`) |
  | vLLM `--runner pooling` | `embedding` | same; memory sized from the measured weights, at most `hub.embedding_memory_max` (0.15) |
  | vLLM-Omni t2i/i2i | `image` | `vllm serve --omni` from `venv/homelab-omni` (`hub.omni_bin`) |
  | vLLM-Omni TTS | `tts` | same; `--stage-overrides` fractions scaled down to the cap |
  | llama.cpp | `chat` (backend `llamacpp`) | `llama-server` from `/opt/milabench/extra/llamacpp/llama.cpp/build-cuda` (`hub.llamacpp_root`), the GGUF from the shared HF cache (else `--hf-repo`/`--hf-file` + a warning); milabench wrapper flags dropped, `expr()` evaluated, `--jinja` added |

  | ComfyUI (`group: comfyui`) | `image` / `image_edit` / `upscale` / `3d` / `audio` / `video` (backend `comfyui`) | milabench's `/opt/milabench/extra/comfyui/ComfyUI/main.py` with `venv/comfyui` (`hub.comfy_root`, `hub.comfy_python`), `--listen 127.0.0.1`, every written directory under `workspace/comfyui/` |

  vLLM-Omni video entries are not servable (other API); ComfyUI entries whose workflow file is missing from the
  checkout (11 image-big ones) are listed but not activatable. vLLM argv drops `--no-enable-prefix-caching`,
  `--max-logprobs` and the fixed served name, caps memory at `hub.gpu_memory_max` (**0.55**, so an embedding server
  fits next to it in the 0.65 hub budget), and adds tool/reasoning parsers for chat. `ProviderConfig.gpu_memory`
  holds the share (flag, else measured peak × 1.1, else 0.4). Routes: `GET /catalog[?category=&variants=&refresh=]`,
  `GET /catalog/guard`, `GET /catalog/{name}` (with `plan`: command, kind, gpu_memory, warnings),
  `POST /catalog/{name}/activate {save?, port?, name?}` (`save` writes the provider into `acai.yaml`, never starts).
  `guard.py` `gpu_busy()` is busy when a PID in `/opt/milabench/runs/*.pids` is alive, when a `milabench run`,
  `vllm serve`, `llama-server` or `sglang` process exists, or when `nvidia-smi` lists compute apps (the GB10 reports
  no memory use); `ignore_pids` skips ACAI's own servers and their children. `ACAI_HUB_GPU_GUARD=off` disables it.
  Options: `hub.milabench.dir|config|runs|report`.
- **`acai serve --milabench <entry>`** (or `--model <entry>` without a `/`): serves a catalog entry (`catalog.find`:
  full name, without `homelab-`, or provider name; `--milabench_config` for another folder). `--server_args "--flag v"`
  replaces the entry's flags (`--flag=!` removes one), `--dry_run 1` prints the command. A `server.command` entry
  (podman image, e.g. Qwen4) keeps its container, renamed `acai-<provider>` (never milabench's name: `--replace`
  would kill a bench), `--rm`, and `--memory` = `hub.gpu_memory_max` × RAM. That caps **host** memory only: CUDA
  allocations are not charged to the cgroup (tested 2026-12-18: 4 GiB on the GPU under a 2 GiB MemoryMax). Charged:
  anon (Qwen4's pinned n-gram table, ~31 GiB) and page cache (peak ~49 GiB while loading). GPU memory is bounded by
  the sizing flags (weights + `--kv-cache-memory-bytes`) and memwatch. `LLMServer.stop`/`kill_now` and
  `hub.kill` also `podman stop|kill` + `rm -f` the container (a SIGKILLed `podman run` client leaves it running).
  `provider/memwatch.py` (memguard's triggers, ACAI-side) runs next to the server: SIGKILL below
  `--min_available_gb` (8, above memguard's 6), memory pressure full > `--psi_full` (20 %), NVIDIA Xid (or driver
  OOM below 32 GiB available); drops the model files' page cache when MemFree is low. Log:
  `workspace/logs/memwatch_*.jsonl`. `make vllm-qwen4` = Qwen4-35B-A3B NVFP4 + MTP, 8 seqs, 6 GiB KV: ~78 GiB of the
  Spark in all (50 GB in the container), ~35 GiB left available (2026-12-18).
  The container's `/root/.cache` is `/opt/acai/.cache/containers/<image>` (`hub.container_cache`; made at launch):
  FlashInfer JIT/autotune and Triton caches survive `--rm`, engine init 91 s → 26 s, start 271 s → 192 s.
  `--load-format fastsafetensors` loads the weights in 10 s instead of 95 s but stages them on the GPU: driver
  `NV_ERR_NO_MEMORY`, machine at 96 GiB used, memwatch killed it. Don't use it on the Spark.
  `--vllm_bin PATH` runs the entry without its container (its `-e` variables kept in `extra.env`) under
  `systemd-run --user --scope -p MemoryMax=` (same host-memory cap). `/opt/acai/.venv-vllm035` = vLLM nightly
  0.36.0rc1.dev384 (torch 2.14.0+cu130 from PyPI: the driver is CUDA 13.0, no cu132; flashinfer 0.7.7). 0.35.0
  only registers `Qwen4Exp*`; the nightly knows `Qwen4MoeForConditionalGeneration`. Qwen4 NVFP4 from it: 167 s start
  (MTP head no longer re-reads the checkpoint), 51 GB MemAvailable left (container: 35), tool calls OK, 38 tok/s.
  A hub record whose process is gone but which names a container gets that container killed when `records()` drops
  it (a dead `podman run` client leaves the container running under conmon). `acai` exits with the command's int
  return code (`acai serve`: 247 = SIGKILLed by memwatch). In `--extern_llm` mode the worker follows
  `config.active_provider()` per request (`POST /agent/providers/{name}/activate` takes effect without a restart).
- **Provider kinds:** `ProviderConfig.kind` = `chat` (default) | `embedding` | `image` | `tts`. Only `chat` providers
  are picked by `active_provider()` / `local_provider()` / `GET /models`.
- **Service manager (`acai/hub/manager.py`):** every managed server is recorded in `workspace/services/<name>.json`
  (pid, kind, fraction, last_used, pinned). `LLMServer.start_process` calls `before_start` (guard, then stop unpinned
  services least recently used first until the new one fits `hub.gpu_memory_budget`, 0.65; a server larger than the
  budget runs alone instead of being refused) and `record`. The worker's chat server is the `chat` service (lock
  `workspace/llm_server.lock`); other services lock `workspace/services/<name>.lock`. `Hub.for_workspace(ws).ensure(prov)`
  starts non-chat providers on demand (chat providers start the usual way). Production runs `--extern_llm 1`, so
  there the hub only manages embedding/image/TTS servers.
- **ComfyUI (`acai/hub/comfy.py`):** a ComfyUI provider's `extra` holds `workflow` (API-format JSON in the
  milabench checkout), `models` (`DEST:REPO:FILE`, symlinked from the HF cache into `workspace/comfyui/models/DEST/`,
  listed in `extra_model_paths.yaml`; missing files are downloaded only after the guard let the server start),
  `sets` (`__NAME__` values) and `needs` (`prompt`, `image`). `run()` fills `__SEED__`, `__PROMPT__`,
  `__IMAGE__`/`__INPUT__` (the input is copied into `workspace/comfyui/input/`; only files inside the workspace),
  optional `__STEPS__` and latent width/height, posts `/prompt`, polls `/history/<id>` (present = finished),
  and copies every output into `workspace/media/<images|video|audio|3d|files>/`. One ComfyUI process per provider.
  Tests run against `tests/hub/fake_comfyui.py` (same flags and API).
- **Idle shutdown:** `workspace/services/hub.json` (`idle_minutes`, 0 = off; `idle_include_chat`), or
  `hub.idle_minutes`; a reaper thread started with the hub router stops unpinned servers unused that long
  (`GET|PUT /hub/settings`, toggle in the services panel). The worker touches the chat service on each request.
- **Safety details (from the 2026-11-19 review):** starts run under `services/.start.lock` (flock), refuse a port
  another service records or anything listens on, records carry the pid start time (a reused pid is dropped,
  never killed; the chat lock file pid is checked against the record or the command line), eviction stops
  in-process servers via their own `stop()`, chat is evicted last and beats pins when it must run alone.
- **Consumers:** memory embedder spec `provider:<name>` (`memory/embed.py` `ProviderEmbedder`: ensures the server,
  then `/v1/embeddings`; index keyed by the model; width read from the HF cache config so opening the index does
  not start the server; a refused start is not retried for 60 s); tools `image_generate` (vLLM-Omni or ComfyUI),
  `image_edit`, `image_upscale`, `media_generate` (3d/audio/video/...), `speech_synthesize` → `POST /hub/images`,
  `/hub/comfy/run`, `/hub/speech` (`hub/media.py`, files in `workspace/media/<kind>/`, served at
  `GET /hub/media/{kind}/{file}`; `POST /hub/upload` takes base64 inputs). Other hub routes: `GET /hub/services`, `POST /hub/providers/{name}/start`,
  `POST /hub/services/{name}/stop|pin`. UI: the Models page (`/#/models`: `CatalogPage.tsx`, `HubPanel.tsx` with the
  budget bar, services, start buttons and image/speech boxes).

### Current best models (2026-11-17, from report.md; quick-tier scores are small samples)

- Agent/coding: **Gemma4-26B-A4B NVFP4+MTP** (LiveCodeBench 69.1, 779 tok/s at 32 users) or **Gemma4-31B NVFP4+MTP**
  (LiveCodeBench 70.3, IFEval 92.7).
- Fast single user: **Qwen3.6-35B-A3B NVFP4+MTP** (113 tok/s, TTFT 183 ms).
- Reasoning (thinking on): **Qwen3.8-27B NVFP4+DFlash2** (quick average 83).
- Image: FLUX schnell fp8 (vLLM-Omni 0.20 img/s), Z-Image-Turbo.
- Not yet benchmarked: tool calling (BFCL), SWE-bench, Terminal-Bench, embeddings, TTS, LoRA. Re-pick once those run.

## Known issues / roadmap

The plan is: foundations → **blueprint parity** → hybrid memory → self-improvement loop → inference hub.
Full plan: `~/.claude/plans/alright-so-opt-acai-source-acai-unified-jellyfish.md`.

**Design rule: harness logic lives in node graphs (blueprints).** It should be possible to display and tweak it in the
React Flow editor. New behaviour (memory retrieval, compaction, git finalize, the self-improvement loop) ships as
node types in `tasks/nodes.py` plus workflow JSON in `acai/workflows/`, not as new hard-coded Python graphs. The Python
graphs (`converse`, `think`, `converse_scribe`, `uber`) are legacy and are to be replaced by built-in blueprints with
event-sequence parity tests.

1. **Foundations** (done 2026-11-17)
   - Tool-loop caps everywhere, with a `tool_limit` event.
   - `fold_tool_history` keeps earlier tool results as `<tool_history>` text.
   - `context_sources` / AGENTS.md loading (`load_context_sources`).
   - `post_with_retry`.
   - `outcome.json` per run plus `POST /audit/{id}/feedback`, and run meta (provider/model/prompt_hash).
   - Saved assistant messages carry `audit_id`; the chat UI shows 👍/👎 on them, posting
     `{rating, conversation}` so the rating lands in `outcome.json` and on the message (`feedback`).
     `audit_id`/`feedback` are UI-only keys: `fold_tool_history` and the OpenAI/vLLM payloads strip them.
   - Other open issues:
     - The README mentions `scheduler/` and `agent-server`, which don't exist.
     - `tests/utils/test_utils.py::test_load_state_dict` was already failing.
     - `tests/unit/test_sandbox_e2e.py` is flaky under xdist but passes when run serially.
2. **Blueprint parity** (done 2026-11-17, except `uber`)
   - `TaskGraph.tool_loop()` in `tasks/graph.py` is the **only** tool-loop implementation. `_run_with_tools` and the
     `tool_followup_loop` / `background_agent` / `agent_loop` nodes all call it. Options: `persist`, `initial_acc`
     (`CompletedAcc`), `event_prefix`, `token_event_type`, `silent_followups`, `follow_up`.
   - New nodes: `agent_loop` (Agent + Tools, with a `system_message` input), `compress_context`, `retrieve_memory`.
   - `compress_context`: wire a `conversation` in to get it back compressed on `context` (saved only with
     `persist`); unwired it compresses and saves the run's stored conversation. Config `threshold`,
     `keep_recent`, `force`, `persist`. The LLM call runs in a thread (`TaskGraph.compress_message_list`).
     The converse/think/converse-scribe blueprints wire it explicitly: Start.history → Compress
     (`persist: true`) → context → Append Message (+ Start.message) → Agent + Tools.history
     (`prepare(messages=...)` renders that history instead of the stored one). With `persist`, stored
     messages after the input (this turn's message) are kept after the summary; an input that is not the
     start of the stored conversation is not saved.
   - Start outputs `conversation` (everything stored, including this turn's message, which the route saves
     before the graph runs) and `history` (the turns before it). Append `message` to `history`, never to
     `conversation` (that sent the message twice in plan-code-verify, branch-by-length, multi-source-merge,
     new-workflow and think-then-reply until 2026-11-18).
   - Graph validity: `typecheck` also reports `unknown_handle` (edge on a pin the node no longer has, or on the
     wrong side). Renamed node types are rewritten on load by `nodes.migrate_spec` (`NODE_TYPE_ALIASES`, e.g.
     `agent` → `simple_agent`). `tests/tasks/test_builtin_workflows.py` type-checks and runs every built-in graph,
     so a pin change that breaks a saved graph fails CI.
     `agent_loop` with `persist` saves its answer right away (later nodes such as a scribe see it in history).
     `simple_agent` aborts the workflow on a dispatch error (`abort_on_error`, default on). `read_reply` warns when
     the reply is not JSON.
   - `DynamicGraph` supports checkpoint resume and the `_final_text` / `_final_saved` / `_abort` outputs.
   - Built-in blueprints with parity tests (`tests/tasks/test_blueprint_parity.py`: same client events, same
     persisted messages as the Python graph, on plain / tool / error turns):

     | `graph` kind | Blueprint | Revert with |
     |---|---|---|
     | `converse` | `workflows/converse` | `ACAI_GRAPH_CONVERSE=converse` |
     | `think` | `workflows/think` (own `agents/thinker`) | `ACAI_GRAPH_THINK=think` |
     | `converse_scribe` | `workflows/converse-scribe` (own `agents/curator`, `agents/scribe`) | `ACAI_GRAPH_CONVERSE_SCRIBE=converse_scribe` |

     Mapping: `_BLUEPRINT_GRAPHS` in `orchestrator/routes/conversations.py`. A missing blueprint falls back to
     the Python graph.
   - `uber` stays Python: it is a single routing call (no tool loop), not a conversation turn.
   - Workflow overrides: `workspace/workflows/<id>/` shadows the built-in with the same id.
   - Outcomes record the node path and which node each tool error came from.
   - To do: delete the Python graphs after the blueprints have run in production for a while.
3. **Memory** (first cut done 2026-11-17; `acai/memory/`)
   - One `MemoryIndex` interface (`upsert` replaces a document's chunks, `delete`, `search(mode=hybrid|fts|vector,
     where=…)`, `doc_hashes`, `stats`). Hybrid fusion (RRF) and stop-word handling live in the base class, so
     backends differ only in storage plus their two primitive searches.
   - Backends: `sqlite`, the **default** (FTS5 porter + sqlite-vec KNN, numpy fallback without the extension;
     needs no extra dependency), and `lance` (LanceDB native FTS + vectors; `pip install acai-swarm[memory]`).
   - Embedders: `hash[:dim]` (deterministic feature hashing, no model; the offline baseline),
     `openai:<endpoint>|<model>` (vLLM pooling / any `/v1/embeddings`), `local:<model-id>` (transformers from the
     local cache only, never downloads). Each index records its embedder; a mismatch raises `EmbedderMismatch`.
     The service keeps one index file per backend+embedder in `workspace/memory/`.
   - Config: `ACAI_MEMORY_{ENABLED,BACKEND,EMBEDDER,SYNC_INTERVAL,CONTEXT_CHARS,DUP_THRESHOLD}` or `memory:` in
     `acai.yaml`. Sync is incremental by content hash (at most every `sync_interval` s, on retrieval).
   - Nodes: `retrieve_memory` (via `_auto_knowledge_context`), `write_memory` (deduplicated note; `status`
     `stored|duplicate`, event `memory_write`). Tools: `memory_search`, `memory_remember`. REST: `/agent/memory/
     {stats,search,remember,sync}`.
   - Benchmark: `python -m acai.memory.bench [--embedders hash,openai:…] [--show-misses]`. It uses the 48 labeled
     queries in `tests/memory/data/retrieval_queries.json` over the repo docs. Results on 2026-11-17 with `hash-512`:
     both backends reach R@5 0.98 for hybrid and FTS. SQLite answers in about 1 ms against 10–25 ms for Lance;
     Lance's index is about 9× smaller (0.8 MB vs 6.7 MB; sqlite-vec preallocates). With the hashing embedder,
     vector-only search gets R@5 0.83, and that number says nothing about semantic quality. **Re-run with a real
     embedder (bge-m3 / Qwen3-Embedding) once the GPU is free**, then pick the default embedder.
   - `tests/memory/test_memory.py` runs one contract suite against `sqlite`, `sqlite-numpy` and `lance` (skipped
     without lancedb). `test_bench_baseline` is a recall regression gate.
   - Known limit: dedupe (cosine ≥ 0.92 on note bodies) catches near-identical notes only. A short summary and a
     long document on the same topic (e.g. the two UNO docs in the live knowledge store) need a semantic
     embedder. The converse-scribe `scribe` and `curator` agents call `memory_search` first (hits from the
     knowledge base carry a `path` for the knowledge tools); the scribe is told to update the matching doc
     instead of creating a new one. Knowledge writes call `memory.mark_stale()` so the next search re-syncs.
   - Conversation summaries: *Compress Context* has a `summary` output; the *Remember Summary* node (wired in the
     converse/think/converse-scribe blueprints; the Python graphs do the same in `_try_compress_conversation`)
     indexes it as a `summary` document, one per conversation (`memory/summaries/<scope>/<conv>.md`, replaced as it
     grows, re-synced on rebuild).
   - Memory page (`/#/memory`, `MemoryPage.tsx`): stats + re-sync, search with fts/vector ranks, notes (edit/delete/
     add), documents and their chunks. Routes `/memory/documents`, `/memory/document?id=`, `/memory/notes[/{scope}/{name}]`.
   - To do: a real-embedder bench run.
4. **Self-improvement** (itself a blueprint; first stage done 2026-11-18)
   - Done: `acai/improve/` trace store and scorer; `load_traces` → `score_traces` nodes (category
     Improve) in the `self-improve` blueprint, whose reply is the markdown report.
   - Score rules: 👍 → 1.0, 👎 → 0.0; status `error` 0.1, `limit` 0.2, `incomplete` 0.3; `ok` = 0.9 −
     0.6 × tool-error ratio − 0.2 if a test/CI tool errored. `good` ≥ 0.7, `bad` ≤ 0.3. Status `waiting`
     (turn paused on `interaction_*`, from the `waiting_for_input` event) is `pending` and not averaged.
   - The running service writes no audits until it is restarted on this code (the June runs in
     `/opt/work/acai/workspace/.audit` are the only real data: 44 good, 8 pending, 1 bad).
   - Stage 2 done: when runs score low, the blueprint branches to `format_failures` → `reflector` agent
     (workflow-local, read-only `memory_search`) → `save_reflection`. Lessons and proposals must cite runs
     from the digest (`evidence`) or are dropped; proposal kinds are `system_append` and `model_overrides`
     (whitelisted keys). Lessons are saved with `memory.remember` as `lesson-<model>-<name>`; proposals wait
     as `pending` in `workspace/improve/proposals/` (`acai/improve/proposals.py`), deduplicated by fingerprint.
   - Stage 3 done (eval gate): `eval_gate` node on both branches of `self-improve`. For each pending proposal
     the eval cases for its agent (`acai/improve/evals/*.json` + `<workspace>/improve/evals/*.json`) run through
     the `converse` workflow twice, current agent vs candidate. The candidate lives in a private `AgentStore`
     (`improve/candidate.py`: candidate dir → workspace agents → built-ins), so live conversations never see it.
     Eval runs use a throwaway chat store, no audit trail, tools off (`use_tools` to enable).
     Decision (`evals.gate`): rejected if a passing case regresses or the mean drops more than `tolerance`;
     inconclusive (stays pending) if nothing passes either way, which is what the mock worker gives;
     else accepted. Nothing is applied unless `auto_apply: model_overrides` (accepted `model_overrides` only).
     Prompt proposals become `AgentDef.system_append` (appended to the rendered system prompt under
     "Learned guidance") via `POST /improve/proposals/{id}/apply` (needs `accepted`, or `force`).
     Routes: `GET /improve/report`, `GET /improve/proposals[?status=]`, apply, reject.
   - Real gate results need a real model: with the mock worker every built-in case fails before and after.
   - UI: the Improve page (`ui/src/components/ImprovePage.tsx`, `/#/improve`) shows the run report (1/7/30
     days/all) and proposals by status, with content, rationale, evidence, the eval table (before/after
     per case) and Apply / Reject (Apply on a proposal that did not pass the gate asks to force).
   - Next: run the loop on real traces once the service is restarted and a model is up; then a reflector that writes per-model lessons and proposes overrides to agents, model profiles and workflow JSON.
   - Gate each proposal on an offline eval set before promoting it.
5. **Inference hub**
   - Done (2026-11-19): read-only milabench catalog + Models page; providers of kind chat / embedding / image / tts
     from vLLM, vLLM-Omni and llama.cpp entries; the single-GPU service manager (guard, budget, LRU eviction, pins);
     `provider:<name>` memory embedder; `image_generate` / `speech_synthesize` tools. All mock-tested: nothing has
     been started on the GPU yet (the queue is running).
   - Done the same day: review fixes, idle shutdown, ComfyUI workflow providers (48 entries) with edit/upscale/3D/
     audio/video, the Memory page.
   - Next: first real start once the queue is done (bge-m3 embedding, then the real-embedder memory bench; FLUX
     schnell through vLLM-Omni and ComfyUI); LoRA jobs; a KV budget like milabench's `kv_cache_budget`.
6. **Build-your-own agent loop** (done 2026-12-07; live-tested on Qwen4 vLLM 2026-12-18, see below)
   - Every agent-loop capability is a node, so a loop can be wired by hand in the editor. The packaged
     `agent_loop` still works and gets hooks.
   - Executor (`tasks/dynamic.py`):
     - Any node can branch by returning `_exec: "<handle>"`.
     - `max_steps` on the spec or the Start node (default `nodes*4+20`; `0` = unbounded, with a 100k ceiling).
     - Start `budget_seconds` / `budget_tokens` emit `budget_limit` and stop the run.
     - A pin fed by several edges takes the **newest** value, so loop back-edges work.
     - `_final_reset` drops earlier reply text.
     - Nodes with `pauses = True` (Ask User, Approve) save a `workflow_resume` checkpoint, so a disconnect resumes at
       that node.
   - Model options: an `options` pin (dict). Precedence is node options > agent `model_overrides` > provider default.
     **`model_overrides` now reach the model**: they used to be ignored, so agents that set them (e.g.
     `temperature 0.7, max_tokens 4096`) now behave differently.
     - The payload carries `sampling`; `provider/sampling.py::apply_sampling` maps it per backend.
     - Grammar: llama.cpp `grammar`, vLLM `structured_outputs.grammar`. OpenAI and Anthropic raise `UnsupportedOption`.
     - LoRA: llama.cpp `lora:[{id,scale}]`, with ids from `GET /lora-adapters` (cached). vLLM uses
       `model=<adapter>`.
     - Provider `loras:` / `lora_max_rank` turn into launch flags.
     - `typecheck` warns `grammar_with_tools`.
   - Nodes:
     - Options: Sampling, Grammar, LoRA.
     - Tool steps: Has Tool Calls, Assistant Message, Run Tool Calls, Split Tool Calls, Run Tool Call, Tool Result,
       Loop Guard, Shell.
     - Context: Trim Context, Fold Tool History, Filter Messages, Insert Message, Count Tokens.
     - Freehand transcript: Load / Save / Sync Transcript, Status Footer.
     - HITL: Ask User, Approve, Notify.
     - Memory: Memory Search, Forget Memory, Memory Sync.
     - Hooks: Hook Input, Hook Return.
   - `TaskGraph.execute_tool_call` (one tool call, shared by `tool_loop` and the nodes) and `TaskGraph.ask_user`
     (show a widget and wait).
   - Hooks (`tasks/hooks.py`):
     - Callbacks: `before/after_agent_loop`, `before/after_llm_call`, `before/after_tool_execution`.
     - `before_tool_execution` returns allow, skip, deny or ask.
     - Built-ins: `approval`, `context_window`, `workflow`. `workflow` runs a hook blueprint ending in Hook Return,
       e.g. `hook-approve-risky-tools` or `hook-trim-before-llm`.
     - Set on `AgentDef.hooks` or on the `agent_loop` node's `hooks` / `approval` config. `approval_required`
       adds the approval hook.
   - Blueprints: `freehand`, `custom-agent-loop`, `grammar-demo`, `multi-agent-lora`, `shell-hitl`.
   - **Freehand** (arXiv 2612.02442, prompt verbatim from microsoft/FreeHand, MIT):
     - One tool, `shell_bash` (`tools/shell.py::bash`, timeout 1–86400 s).
     - The agent can edit `transcript.json`, at `<project|workspace>/.freehand/<conversation>/`.
     - After each tool round: if the file's hash changed, the edit is validated. Valid → adopted. Malformed →
       reverted, and the reason is appended to the last tool result.
     - The footer is `[harness] turn N | context T tokens | total in I out O | $C | M min elapsed`.
     - `reasoning_effort=high`. No step cap; the budget is 1 h.
     - Differences from upstream: the tool is named `shell_bash`, edits are checked before the next call (no API
       rejection round-trip), and there is no `description` argument.
   - Tests: `tests/tasks/test_{hooks,nodes_agent,nodes_context,nodes_hitl,dynamic_loops,freehand,graph_tools}.py`,
     `tests/provider/test_sampling.py`. Coverage of the new modules is 95–100%.
   - To do (needs the GPU, after the queue):
     - llama-server + 2 LoRAs on `multi-agent-lora`.
     - `grammar-demo` on vLLM and on llama.cpp.
     - `shell-hitl` from the UI.
     - Freehand vs `converse` on Terminal-Bench, with local models.
   - Live checks on Qwen4 NVFP4 (vLLM nightly, 2026-12-18):
     - `shell-hitl` approve and deny, `hook-approve-risky-tools` (asks, then `shell_bash` runs in the sandbox),
       `custom-agent-loop` (back-edge loop), `freehand` smoke, `grammar-demo` on vLLM, `think`, `converse-scribe`,
       `self-improve` (feedback → report → reflector → lessons + proposals → eval gate): all work.
     - HITL needs a connected user, i.e. the converse route: `POST /agent/converse` with
       `graph: "workflow:<id>"`, answers via `POST /agent/conversations/{id}/input`. The workflow-run route
       builds the graph without `input_queue`, so approvals there are always denied ("no user is connected"), and
       it always uses the `default` agent (Start `data_agent` wins over the node's agent).
     - Fixed: the sandbox image bakes in acai and is only built when missing, so it served June's tools
       (`shell_bash` → 404). `ContainerSandbox` now mounts the host package read-only over `/opt/acai/acai`.
     - Fixed: `trim_messages` could drop the latest user message, so one turn with more than `keep_last/2` tool
       calls left the model without its task (it looped). The latest user message is now always kept.
     - Open: sandbox containers (`acai-sandbox-<conversation>`) are never reaped, not even on service restart.
     - Open: the eval gate accepted both proposals at mean 1.00 → 1.00: the offline suite doesn't separate them.
     - Not run: `multi-agent-lora` (needs llama-server + LoRAs), `grammar-demo` on llama.cpp.
7. **Concurrency, parked approvals, detached runs** (2026-12-18, live-tested on Qwen4)
   - Concurrency: a worker used to run one graph at a time (idle/busy flag in `LoadBalancer`), so every
     conversation, workflow run and task queued behind the others (the "worker timeout" runs). Workers now have
     slots: `worker.concurrency` (default 8, Settings → Worker → Concurrent runs, 1–32; `PATCH /config` applies it
     live), or a worker's own `concurrency` capability. 6 parallel conversations: 6.7 s at 8 vs 17.5 s at 1.
     `transport.conversation_turn` keeps one run per conversation (a second waits, without holding a slot).
   - Parked runs (`orchestrator/approvals.py`): an approval or question with nobody connected, a user who doesn't
     answer within the input timeout (300 s), or one who disconnects while asked, *parks* the run instead of
     denying: state stays in the checkpoint, `RunParked` (a `BaseException`) unwinds to `transport.graph_events`,
     the route records `<workspace>/approvals/<id>.json`, the run ends `waiting` and frees its slot. Answer on the
     Approvals page (`GET /approvals`, `POST /approvals/{id}/answer|dismiss`), with
     `POST /conversations/{id}/input`, or by typing the answer in the conversation; the run then resumes in the
     background (`_start_converse(resume=True)`, headless) and picks the answer up from
     `TaskGraph.preset_answers` / `pending_interaction["answer"]`.
     - Approve's `headless` is now `park` (default) | `deny` | `approve`; Ask User parks unless it has a `default`.
       `shell-hitl` uses `park`.
     - Can't park (keep the old answers): conversations without a stored transcript (`ephemeral-*`, which
       includes task runs), hook graphs, eval replays. Task runs would need their own resume (clone setup).
     - Fixed on the way: answering a pending tool approval with a chat message used to make "yes" the tool's
       *output* (the tool never ran); calls after the parked one in the same round now get a "[Not run]" result.
   - Detached runs: a converse run used to live in its HTTP response, so switching conversation in the UI (which
     closes the stream) cancelled it and the reply was lost. `POST /converse` now runs the turn in the background
     (`transport.detached`), registered with the tracker: leaving only stops the streaming, `/history` reports it
     as `streaming` and `/stream/{conv}` re-attaches; the reply is saved. Stop a run with
     `POST /conversations/{id}/cancel` (the chat's Stop button). A message sent while the turn waits for
     input answers it (`transport.follow`). The WebSocket route keeps its own cancel semantics.
   - UI: `npm run build` stops on the pre-existing `tsc` errors (ChatPanel, Home, DepthEstimation, …); build the
     bundle with `npx vite build` in `acai/ui` (the live `dist/` was from 2026-11-26 until this rebuild).
8. **Harness parity: flow, steering, permissions, triggers, MCP, DSL** (2026-12-18, live-tested on Qwen4)
   From the gap analysis of the hermes-agent and opencode harnesses (`/opt/acai/dependencies`).
   - Parallel flow (`tasks/nodes_flow.py`, run by `DynamicGraph._walk` / `_fork` / `_run_branches`):
     - `parallel` (`branch_count` up to 16, dynamic `exec_branch_N` pins) runs its branches as asyncio tasks;
       each branch writes to its own `_Scope` and reply `_Sink`, merged in branch order at the join.
     - `parallel_for_each` maps a body over a list (`concurrency`, default 4); each item's `result` pin is
       collected. `for_each` collects `result` into `results` too.
     - An Output node inside a branch only ends that branch. A pause node in a branch parks the whole run
       (the resume point is the fork).
   - Parallel tool calls: `TaskGraph.run_tool_round` runs the batches of `plan_tool_batches` one after the
     other, the calls of a batch at the same time (at most `PARALLEL_TOOL_LIMIT`, 8). A batch holds read-only
     tools (`@tool(permissions=("read",))`) and write tools aimed at one file each (`path`/`notebook_path`)
     when no write shares a file or folder with another call (`_paths_overlap`). Execute tools, writes
     without a path, unknown tools and any call a hook would ask about (`LoopHooks.preview`) run alone.
     Events carry `call_id`. Off with `parallel_tools=False` / the node's `parallel`.
   - Variables (`nodes_flow.py`): Set Variable and Get Variable are pure (no exec pins). A name is set once
     (typecheck `variable_set_twice` / `variable_not_set` / `variable_unnamed` / `variable_cycle`); a Get reads
     what feeds its Set, as a direct link would (`DynamicGraph._source_outputs`), so a far value needs no long
     wire. Types follow the Set's source (`variable_type`, mirrored in the editor). Code form:
     `size = variable(value)`, then plain `size` reads (one Get `<reader>_<pin>` each); other layouts use
     `set_variable(...)` / `get_variable(name=...)`. Nothing is stored in `work["_variables"]`.
   - Early start: `Acc(stream, on_tool_call=graph.start_early)` hands each tool call over once the next one
     begins in the stream, and read-only calls start then, while the model still writes (opencode-style);
     `execute_tool_call` takes the result if name and args are unchanged (`tool.early_start` /
     `tool.early_used` in the audit), else it is cancelled. Only where hooks preview `allow`; on in
     `tool_loop` (with parallel tools) and in workflows whose Run Tool Calls nodes don't use approval `all`
     (`_early_start_hooks`). Leftovers are cancelled at the end of the round, loop or workflow.
     Live (Qwen4, coder, 2026-12-19): of 3 `filesystem_read_file` calls, 2 started early, 0.4 s before the reply ended.
   - Run settings on every node (Properties → Run settings; `RUN_SETTINGS` in `tasks/nodes.py`):
     - `on_error` stop | continue | branch (`settings_pins` adds `exec_error` / `data_error`);
     - `retries`, `retry_delay` (doubles each retry), `fallback_providers`;
     - `provider` / `provider_model`: a side-task model for that node only.
   - `call_workflow` runs another workflow as a child graph (no conversation, depth up to 8). The child reads
     its inputs with `workflow_inputs` and answers with `workflow_return`; `stream` forwards its tokens.
   - Queue and steer (`orchestrator/inbox.py`). A message sent while a turn runs is one of two kinds:
     - **queue** (the default): it waits, then becomes the next turn. Endpoints:
       `POST /conversations/{id}/queue`, or `POST /converse` with no `delivery`.
     - **steer**: it goes into the running turn. Endpoints: `POST /conversations/{id}/steer`, or
       `delivery: "steer"`.
     - Both return 409 when no turn runs.
     - A message sent while the turn waits on a question still answers that question.
     - The inbox is saved on disk, one atomic JSON file per conversation under `<workspace>/inbox/`, so a
       restart keeps it.
     - Waiting messages: `GET /conversations/{id}/inbox` lists them. `POST .../inbox/{item}/steer`
       promotes one to steer. `DELETE .../inbox/{item}` withdraws one.
   - `tool_loop` takes only steer messages, after each tool round (a `steered` event; the user message is
     saved with `steered: true`). The `inbox` node does the same.
   - When the turn ends, everything left (queued messages, and steered ones the turn never reached)
     becomes one follow-up turn on the same stream, announced by a `queue_start` event. If the turn fails or
     parks, or the follow-up can't start, the messages stay queued.
   - UI: while a turn runs, Enter queues. The **Steer** button or Ctrl+Enter steers. Waiting messages show
     above the composer with **Steer now** and **✕** buttons, or **Send** for messages left from before a
     restart.
   - Permissions (`orchestrator/permissions.py`, applied by `ApprovalHook`):
     - Rules `{tool, match, action: allow|ask|deny, project}` come from hook config `rules` plus
       `<workspace>/permissions.json`. The last matching rule wins.
     - A shell command is split into sub-commands (`;` `&&` `||` `|`, `$()`, backticks), and the
       strictest answer counts.
     - "Always allow" / "Never" answers save a rule (e.g. `shell_bash` `uname*`).
     - REST: `/permissions`, `/permissions/check`.
   - Triggers (`orchestrator/triggers.py`, `<workspace>/triggers/`):
     - Schedules: `cron` (own parser, checked equal to croniter on 390 cases), `every`, `at`, or none
       (webhook only: `POST /triggers/{id}/fire`).
     - The message template takes `{{date}}`, `{{time}}`, `{{trigger}}`, `{{payload}}`.
     - The scheduler ticks every 15 s. Runs are headless: approvals park.
   - MCP client (`orchestrator/mcp_client.py`):
     - Servers are read from `<workspace>/mcp.json` at startup (stdio or http).
     - Tools are registered as `mcp_<server>_<tool>` in namespace `mcp.<server>`; `dispatch_tool` routes
       the calls.
     - Works with mcp 1.x (test venv) and 2.x (prod).
   - UI page `/automation` lists and edits triggers and permission rules, and shows MCP server status.
   - Context curation (`nodes_context.py`): three nodes.
     - **Render Transcript**: messages → numbered text.
     - **Edit Messages**: applies an edit list by those numbers: `drop`, `replace`, `summarize` a range
       into one message, `insert`, `messages` (rewrite everything), and `note`. Rules:
       - `protect` (system / first / last_user / last; default system + last_user) is never touched;
       - a tool call and its results go or stay together; a tool row left without its call is dropped;
       - a rewrite keeps the protected messages.
     - **Curate Context**: renders the transcript, asks a model (`instructions`, `mode` edit | rewrite,
       `provider` / `model`, JSON-schema reply, silent) for the edits, and applies them. It emits
       `context_curated` (tokens before/after). A failed call or unreadable answer passes the input through
       with a warning. `min_tokens` skips small contexts.
     - For an agent with tools as curator: Render Transcript → your agent → Edit Messages.
     - Live (Qwen4, 2026-12-19): a 10-message debugging transcript went to 4 messages (375 → 157 tokens)
       in edit mode, and to 4 messages in rewrite mode. Both kept the bug, the fix plan and the user's
       requests.
   - Event handlers (`tasks/events.py`; nodes in `nodes_hooks.py`): prologues and epilogues drawn in the
     workflow itself.
     - An **Event** node (`on_event`) has no exec input. It is a second entry point: when its `event`
       happens during a run of that workflow, the chain wired from it runs. Its output pins are the event's
       values (`EVENTS`). A **Hook Return** at the end of the chain changes the step.
     - Events:
       - `workflow.start` / `workflow.end`;
       - `task.start` / `task.end` (task runs only);
       - `tool.before` (Hook Return: allow / skip / deny / ask, or new `args`);
       - `tool.after` (a new `result`);
       - `llm.before` / `llm.after` (new `messages`, or new `text` / `tool_calls`);
       - `node.error`: a node failed after its own retries. Hook Return `retry` (on `provider`, after
         `delay` s, at most 10), `continue` or `stop`.
     - Filters: `tool` / `path` globs (`|` separated) for tool events; `node` (id or type glob) for
       `node.error`; `when` ok / error / any for end events and `tool.after`. `enabled: false` turns a
       handler off.
     - Several handlers of one event run in canvas order, each seeing the previous one's changes.
     - Handlers read main-flow values through a child scope, write no reply text and fire no events
       themselves. A handler that fails is a warning, never a run failure.
     - The end handlers also run after a failed run (`ok` false), but not after a user Stop.
     - Tool and llm handlers join every agent loop and tool call of the run (`TaskGraph._with_events`). A
       matching `tool.before` handler turns off early start for that call.
     - Tasks run the `converse` blueprint (`_task_graph_kind` in `server.py`; `ACAI_GRAPH_CONVERSE`
       overrides). Its "On Task End (ok) → Git Commit & Push" (`git_commit_push`: `message`, `push`) is
       the commit that used to be hard-coded. A workflow with no `task.end` handler keeps the built-in
       `_finalize_git`.
     - The task branch is still created by the server at pickup.
     - Typecheck: `event_missing`, `event_unknown`, `event_filter_unused`. Nodes reached from an Event
       node are not orphans.
     - Live (Qwen4, 2026-12-19): a `tool.after` handler on `filesystem_read_file` rewrote the result, the
       model quoted it, and `workflow.end` fired after the reply.
   - Loops with state: **Loop Start / Loop End** (`nodes_flow.py`, run by `_walk`).
     - Loop Start names the loop variables (`vars`). It takes their start values on `init_<v>` and gives
       the current values on `<v>` and `index`.
     - Its Loop End (`loop` = the start's id) takes `next_<v>` (the t+1 values; unwired keeps the value)
       and `continue`. It runs the body again while `continue` is true (and under `max_iterations`).
       Otherwise, or when entered through `exec_break`, it outputs the final `<v>` and goes on to `done`.
     - No exec edge goes back up. The old back-edge loops still run.
   - **Expression** node: a Python expression whose free names are its input pins (restricted eval: no
     builtins beyond a safe list, no `_` attributes). It is *pure*: `_resolve_inputs` computes it when a pin
     it feeds is read (`_source_outputs`), so it needs no exec wiring.
   - Python DSL, two forms (`dsl.to_python(spec, style=auto|code|builder)`, `dsl.parse_python` detects which
     form it got):
     - **Code form** (`tasks/flow_dsl.py`, names from `acai.tasks.flow`):
       - a `@workflow("id")` function whose statements run in order;
       - `x = node_type(...)` adds a node, `x.pin` is one of its outputs;
       - other expressions become Expression nodes;
       - `if` becomes a Condition, or any two-way node via `if (g := loop_guard(...)):`;
       - `for r in loop(a, b, max_iterations=N):` becomes Loop Start/End: reassign `a` / `b` in the body;
         `break` / `continue` work;
       - `for item in each(xs):` + `collect(v)` becomes For Each; `return` ends the run;
       - `LAYOUT = {...}` gives editor positions.
       - `compile_code` interprets the AST and never runs the code. `decompile` writes structured code and
         keeps it only if it compiles back to the same graph; otherwise it returns None and the builder
         form is used (Parallel, back-edge loops: `freehand`, `parallel-review`).
       - 17 of the 20 builtins have a code form (not `converse`, `freehand`, `parallel-review`).
       - An input fed from both branches of an if (a For Each result from Run Tool Call or the
         denial) is written as a variable set at the end of each branch (`message = run.message` /
         `message = gate.message`) and read after it: the compiler gives the input both edges.
       - The four `workflow.py` files of the builtins were regenerated with the generator
         (2026-12-19); regenerate them the same way when the generator changes (decompile with the
         old file as `source` keeps its docstring and comments).
       - Readable output: nodes whose id makes a poor Python name get a code name. That covers editor ids
         (`n_<n>_<time>`), ids that are not Python names, and ids that shadow a node function such as
         `append`. The name comes from the label, else the type (`simple_agent_1`), and Output becomes
         `end`. A module-level `IDS = {name: id}` keeps the real ids, and the compiler applies it
         (`rename_nodes`), so the round trip stays exact.
         Ids that name a Python builtin (`input`) get a code name too.
       - Texts with a newline, or too long for their argument line, become module constants. A long
         one-line text (and a long description, moved from the docstring to `description=`) is wrapped
         into adjacent strings.
       - Node calls: what feeds the node, then its settings, then `label=` last. A label equal to the
         type's own is left out (`normalize_spec` ignores it too: the editor shows it anyway).
       - The import line lists the node functions the code calls (no `import *`). There is no
         boilerplate module docstring; a stored source keeps its own.
       - The builder form uses the same names and constants, with double quotes.
       - The generators already write what `ruff format --line-length 100` writes: a test-free check is
         to regenerate every builtin and run ruff on it; the diff must be empty. Rules followed: one
         argument a line with a trailing comma when a call does not fit; `if x := node(...):` without
         parentheses; long `>>` chains as a parenthesized chain, one step a line; double quotes
         (`dsl.prefer_double_quotes` rewrites what `ast.unparse` gives).
       - `dsl.format_source` still runs `ruff format` (installed in both venvs) as a safety net
         (`ACAI_DSL_RUFF=0`: off). Its output is kept only if it gives the same graph.
       - The editor saves node positions as whole pixels (the DSL itself stays lossless).
     - **Builder form** (`dsl.py`): `wf.<type>(id, ...)`, `a >> b`, `.wire()`. Lossless for any graph.
     - REST: `POST /workflows/dsl/to-python {spec, style}`, `POST /workflows/dsl/to-graph`,
       `GET /workflows/{id}/python?style=`.
     - CLI: `acai workflow export --id X [--style code|builder]` and `acai workflow import --file f.py`.
       Run the CLI from `/opt/acai`: the workspace is relative to the working directory. The editor's
       "{ } Python" panel converts both ways.
     - `goal-loop` and `custom-agent-loop` are written in the code form (Loop Start/End, `workflow.py` next to
       `definition.json`). `parallel-review` stays in the builder form.
   - Loop safety (tool loop):
     - `parse_tool_args` repairs broken JSON arguments (fences, trailing commas, Python literals, cut-off
       text). Unreadable arguments are not run: the model gets an error (`args_status` on `tool_start`).
     - Tool names get case, dot and dash normalization. No fuzzy spelling match: it mapped a forbidden
       tool to an allowed one in a test.
     - `LoopGuardHook` (on by default; `{"name": "loop_guard", "enabled": false}` turns it off): the same
       call with the same result gets a note on the 3rd time and is not run from the 5th.
     - `ToolOutputHook` (`tool_output`): results over 12k chars are saved to `<workspace>/tool-output/`,
       and the model sees the head and tail plus `tool_output_read`, which works in a sandbox too.
     - `ContextWindowHook` also replaces older duplicate results.
   - Behaviour change: agent nodes used to drop `prompt_template` when a context list was wired. Now
     (`_templated_turn`):
     - a template with `{{context}}` becomes one user turn;
     - any other template is appended after the context as a user turn.
   - Live checks (Qwen4):
     - `parallel-review`: 32 s against about 88 s sequential.
     - Steering during `sleep 6`: the agent ran the new instruction in the same turn.
     - `goal-loop`: the judge said DONE after round 1, the run ended in 11.6 s.
     - `goal-loop` on Loop Start/End: 33.5 s. A variant forced to two rounds took the continue path, then
       `break`.
     - "Always allow": the second call was not asked.
     - Triggers: the webhook fire and the 60 s schedule both ran.
   - Not built yet:
     - compaction updated in place (LLM summary), fuzzy edit;
     - code form for Parallel (`with parallel():` blocks) and `try:` for error routes;
     - background shells, snapshots and revert;
     - subagent child conversations, programmatic tool calling;
     - curator / periodic learning, idle triggers.
