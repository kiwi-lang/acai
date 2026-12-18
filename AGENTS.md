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
| Queue | `queue/work.py` | SQLAlchemy, `workspace/work.db` |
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
  would kill a bench), `--rm`, and `--memory` = `hub.gpu_memory_max` × RAM: the GB10 charges the container's cgroup
  for weights/KV (not for driver-pinned host memory such as Qwen4's n-gram table). `LLMServer.stop`/`kill_now` and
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
  `systemd-run --user --scope -p MemoryMax=` (same cap). `/opt/acai/.venv-vllm035` = vLLM nightly
  0.36.0rc1.dev384 (torch 2.14.0+cu130 from PyPI: the driver is CUDA 13.0, no cu132; flashinfer 0.7.7). 0.35.0
  only registers `Qwen4Exp*`; the nightly knows `Qwen4MoeForConditionalGeneration`. Qwen4 NVFP4 from it: 167 s start
  (MTP head no longer re-reads the checkpoint), 51 GB MemAvailable left (container: 35), tool calls OK, 38 tok/s.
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
6. **Build-your-own agent loop** (done 2026-12-07; mock-tested only, live GPU checks pending)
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
