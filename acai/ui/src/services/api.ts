import type { AgentDef, AgentEvent, AgentMessage, AgentStatus, ConversationMeta, ModelConfig, ModelEntry, Project, Provider, SystemConfig, Task, Worktree } from './types';

const API_BASE = '/api/agent';

async function request<T>(endpoint: string, options: RequestInit = {}): Promise<T> {
    const url = `${API_BASE}${endpoint}`;
    const config: RequestInit = {
        headers: { 'Content-Type': 'application/json', ...options.headers as Record<string, string> },
        ...options,
    };

    const response = await fetch(url, config);
    if (!response.ok) {
        const err = await response.json().catch(() => ({}));
        throw new Error(err.error || `HTTP ${response.status}`);
    }
    return response.json();
}

// Conversations CRUD
export async function listConversations(
    opts: { project?: string; task_id?: string } = {},
): Promise<ConversationMeta[]> {
    const params = new URLSearchParams();
    if (opts.project) params.set('project', opts.project);
    if (opts.task_id) params.set('task_id', opts.task_id);
    const qs = params.toString();
    return request<ConversationMeta[]>(`/conversations${qs ? `?${qs}` : ''}`);
}

export async function createConversation(
    title = '',
    project = '',
    task_id = '',
): Promise<ConversationMeta> {
    const body: Record<string, string> = { title, project };
    if (task_id) body.task_id = task_id;
    return request<ConversationMeta>('/conversations', {
        method: 'POST',
        body: JSON.stringify(body),
    });
}

export async function getConversation(id: string): Promise<ConversationMeta> {
    return request<ConversationMeta>(`/conversations/${id}`);
}

export async function deleteConversation(id: string): Promise<void> {
    await request(`/conversations/${id}`, { method: 'DELETE' });
}

export async function submitInteractionInput(convId: string, text: string): Promise<{ ok: boolean }> {
    return request<{ ok: boolean }>(`/conversations/${convId}/input`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text }),
    });
}

// Transport-neutral event stream: what components listen on.  The server
// sends the same events over SSE (default), NDJSON (?transport=ndjson) or a
// WebSocket (/converse/ws); see acai/orchestrator/transport.py.
export interface EventStream {
    addEventListener(event: string, cb: (e: MessageEvent) => void): void;
    close(): void;
    onerror: ((reason?: string) => void) | null;
}

// SSE stream from a POST response (EventSource only supports GET)
export class SSEStream implements EventStream {
    /** Sequence id of the last event (server sends `id:`), for resuming later. */
    lastEventId = '';
    private reader: ReadableStreamDefaultReader<Uint8Array> | null = null;
    private decoder = new TextDecoder();
    private listeners: Record<string, Array<(e: MessageEvent) => void>> = {};
    private _closed = false;

    onerror: ((reason?: string) => void) | null = null;

    constructor(response: Response) {
        if (!response.body) throw new Error('Response has no body');
        this.reader = response.body.getReader();
        this._pump();
    }

    addEventListener(event: string, cb: (e: MessageEvent) => void) {
        (this.listeners[event] ||= []).push(cb);
    }

    close() {
        this._closed = true;
        this.onerror = null;
        this.listeners = {};
        const r = this.reader;
        this.reader = null;
        r?.cancel().catch(() => {});
    }

    private async _pump() {
        let buffer = '';
        try {
            while (!this._closed && this.reader) {
                const { done, value } = await this.reader.read();
                if (done || this._closed) break;

                buffer += this.decoder.decode(value, { stream: true });
                const frames = buffer.split('\n\n');
                buffer = frames.pop()!;

                for (const frame of frames) {
                    if (!frame.trim() || this._closed) continue;
                    this._dispatch(frame);
                }
            }
        } catch (err) {
            if (this._closed) return;
            const reason = err instanceof Error ? err.message : 'Connection lost';
            this._dispatch(`event: error\ndata: ${JSON.stringify({ message: reason })}`);
            this.onerror?.(reason);
            return;
        }
        if (!this._closed) this.onerror?.('Stream ended unexpectedly');
    }

    private _dispatch(frame: string) {
        if (this._closed) return;
        let eventType = 'message';
        const dataLines: string[] = [];

        for (const line of frame.split('\n')) {
            if (line.startsWith(':')) continue; // comment / keepalive
            if (line.startsWith('event: ')) eventType = line.slice(7).trim();
            else if (line.startsWith('data: ')) dataLines.push(line.slice(6));
            else if (line.startsWith('data:')) dataLines.push(line.slice(5));
            else if (line.startsWith('id: ')) this.lastEventId = line.slice(4).trim();
        }

        // Keepalive-only frames carry no data: don't surface them as events.
        if (dataLines.length === 0) return;
        const data = dataLines.join('\n');
        const me = new MessageEvent(eventType, { data });
        for (const cb of this.listeners[eventType] || []) cb(me);
    }
}

// Graph definitions
export interface GraphDef {
    kind: string;
    label: string;
    description: string;
}

export async function listGraphs(): Promise<GraphDef[]> {
    return request<GraphDef[]>('/graphs');
}

// Converse — returns an SSE stream; conversation id arrives as the first "meta" event
export async function converse(
    message: string,
    conversation = '',
    project = '',
    parent_task = '',
    provider = '',
    agent = '',
    enable_thinking?: boolean,
    graph?: string,
    ephemeral?: boolean,
    task_id?: string,
    context?: Record<string, unknown>,
    model?: string,
): Promise<{ conversation: string; stream: SSEStream }> {
    const body: Record<string, unknown> = { message, conversation, project, parent_task, provider, agent };
    if (task_id) body.task_id = task_id;
    if (enable_thinking !== undefined) body.enable_thinking = enable_thinking;
    if (graph) body.graph = graph;
    if (ephemeral) body.ephemeral = true;
    if (context) body.context = context;
    if (model) body.model = model;

    const response = await fetch(`${API_BASE}/converse`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
    });

    if (!response.ok) {
        const err = await response.json().catch(() => ({}));
        throw new Error(err.error || err.message || `HTTP ${response.status}`);
    }

    const convId = response.headers.get('X-Conversation') || conversation;
    return { conversation: convId, stream: new SSEStream(response) };
}

export interface HistoryResponse {
    messages: AgentMessage[];
    streaming: { task_id: string; partial: string } | null;
}

export async function getHistory(conversation: string): Promise<HistoryResponse> {
    return request<HistoryResponse>(`/history?conversation=${encodeURIComponent(conversation)}`);
}

export async function clearHistory(conversation: string): Promise<void> {
    await request(`/history?conversation=${encodeURIComponent(conversation)}`, { method: 'DELETE' });
}

// Tasks
export interface ListTasksParams {
    status?: string;
    project?: string;
    rootOnly?: boolean;
}

export async function listTasks(params: ListTasksParams = {}): Promise<Task[]> {
    const parts: string[] = [];
    if (params.status) parts.push(`status=${encodeURIComponent(params.status)}`);
    if (params.project) parts.push(`project=${encodeURIComponent(params.project)}`);
    if (params.rootOnly) parts.push('root_only=true');
    const qs = parts.length ? `?${parts.join('&')}` : '';
    return request<Task[]>(`/tasks${qs}`);
}

export async function getTask(id: string): Promise<Task> {
    return request<Task>(`/tasks/${id}`);
}

export async function getTaskTree(id: string): Promise<Task[]> {
    return request<Task[]>(`/tasks/${id}/tree`);
}

export async function createTask(
    title: string,
    description = '',
    priority = 0,
    project = '',
    parent_task = '',
): Promise<Task> {
    return request<Task>('/tasks', {
        method: 'POST',
        body: JSON.stringify({ title, description, priority, project, parent_task, kind: 'task' }),
    });
}

export async function updateTask(id: string, fields: Partial<Task>): Promise<Task> {
    return request<Task>(`/tasks/${id}`, {
        method: 'PATCH',
        body: JSON.stringify(fields),
    });
}

// Ticket tracker (project workflows)
export interface WorkflowRole {
    goal: string; runner: 'acai' | 'external' | 'software'; agent: string; model: string;
    takes: string[]; working: string; git: string; branch: string; publish: string;
    /** the state a ticket goes to when the agent names none */
    next: string;
    max_iterations: number;
    /** run graph of an ACAI role (Workflows editor id); '' = converse */
    blueprint: string;
    /** command checking the work (build + tests); '' = the project's */
    checks: string;
    /** run by the server when the project's auto_run is on (default true) */
    auto?: boolean;
    /** states this role may send a ticket to ([] = any; the error state always) */
    targets?: string[];
    /** runner software: what ACAI does (ci | conflicts) */
    action?: string;
    /** runner software: the state when the action finds a problem ('' = error state) */
    fail?: string;
    /** action ci: minutes to wait for the checks (0 = 90) */
    wait?: number;
}
export interface ProjectWorkflow {
    id?: string; source?: string;
    name: string; description: string; default_state: string; base_branch: string; path: string;
    /** where a ticket goes when a run (or its publishing) fails */
    error_state: string;
    states: Record<string, { description: string; terminal: boolean }>;
    roles: Record<string, WorkflowRole>;
    /** states an agent may move a ticket to -> the role taking each ('' = none) */
    targets?: Record<string, string>;
    /** graph positions: 'state:<name>' / 'role:<name>' -> {x, y} */
    layout?: Record<string, { x: number; y: number }>;
    /** ticket statuses of the project this workflow has no state for */
    stray_states?: Record<string, number>;
}
export interface TrackerWorkflowSummary {
    id: string; source: string; name: string; description: string; states: string[];
    roles: Record<string, { runner: string; agent: string; model: string }>;
}
export interface ProjectWorkflowChoices {
    project: string; selected: string; used: string; has_project_copy: boolean;
    project_copy_error: string; choices: TrackerWorkflowSummary[];
}
export interface TaskNote {
    id: number; task_id: string; author: string; role: string; kind: string;
    body: string; data: any; created_at: string;
}
export interface PrCheck { name: string; status: string; conclusion: string; url: string }
export interface TrackerTaskView {
    task: Task & { branch: string; pr_url: string; role: string; labels: string[] };
    notes: TaskNote[];
    next_roles?: string[];
    /** states the ticket can go to -> the role taking each */
    targets?: Record<string, string>;
    /** the working role's default next state */
    next?: string;
    pr?: { number: number; url: string; state: string; isDraft: boolean; reviewDecision: string;
           mergeable: string; checks: PrCheck[] } | null;
    pr_error?: string;
}

export interface TrackerDispatch {
    enabled: boolean;
    max_runs?: number;
    roles: string[];          // "project/role" the server runs
    runs: { project: string; role: string; task_id: string; title: string; since: number }[];
    held: { project: string; role: string; until: number; why: string }[];
}

export async function getTrackerDispatch(): Promise<TrackerDispatch> {
    return request<TrackerDispatch>('/tracker/dispatch');
}

export async function getProjectWorkflow(project: string): Promise<ProjectWorkflow> {
    return request<ProjectWorkflow>(`/tracker/projects/${encodeURIComponent(project)}/workflow`);
}

export async function getProjectWorkflowChoices(project: string): Promise<ProjectWorkflowChoices> {
    return request<ProjectWorkflowChoices>(`/tracker/projects/${encodeURIComponent(project)}/workflows`);
}

/** Use library workflow `id` ('project': the project's own copy, '': default rule). */
export async function selectProjectWorkflow(project: string, id: string): Promise<ProjectWorkflow> {
    return request<ProjectWorkflow>(`/tracker/projects/${encodeURIComponent(project)}/workflow`, {
        method: 'PUT', body: JSON.stringify({ use: id }),
    });
}

/** Save `workflow` as the project's own copy and use it. */
export async function saveProjectWorkflow(project: string, workflow: ProjectWorkflow): Promise<ProjectWorkflow> {
    return request<ProjectWorkflow>(`/tracker/projects/${encodeURIComponent(project)}/workflow`, {
        method: 'PUT', body: JSON.stringify({ workflow }),
    });
}

export async function getTrackerTemplate(id: string): Promise<ProjectWorkflow> {
    return request<ProjectWorkflow>(`/tracker/workflows/${encodeURIComponent(id)}`);
}

export async function saveTrackerTemplate(id: string, workflow: ProjectWorkflow): Promise<ProjectWorkflow> {
    return request<ProjectWorkflow>(`/tracker/workflows/${encodeURIComponent(id)}`, {
        method: 'PUT', body: JSON.stringify({ workflow }),
    });
}

export async function validateTrackerWorkflow(workflow: ProjectWorkflow): Promise<{ ok: boolean; error?: string; warnings?: string[] }> {
    return request(`/tracker/workflows/validate`, { method: 'POST', body: JSON.stringify({ workflow }) });
}

/** Read the state of the project's ticket PRs from the forge (ext.pr_state); the server skips calls within a minute of the last one. */
export async function syncProjectPrs(project: string, force = false): Promise<{ changed: number; skipped?: boolean }> {
    return request(`/tracker/projects/${encodeURIComponent(project)}/prs/sync`, {
        method: 'POST', body: JSON.stringify({ force }),
    });
}

/** Hide a ticket from the board (ext.archived), or show it again with archived=false. */
export async function archiveTicket(id: string, archived = true): Promise<Task> {
    return request<Task>(`/tracker/tasks/${encodeURIComponent(id)}/archive`, {
        method: 'POST', body: JSON.stringify({ archived }),
    });
}

/** Archive every ticket of the project whose PR is merged. */
export async function archiveMergedTickets(project: string): Promise<{ archived: string[] }> {
    return request(`/tracker/projects/${encodeURIComponent(project)}/archive`, { method: 'POST' });
}

export async function createTicket(project: string, title: string, description = ''): Promise<Task> {
    return request<Task>(`/tracker/projects/${encodeURIComponent(project)}/tasks`, {
        method: 'POST', body: JSON.stringify({ title, description, author: 'ui' }),
    });
}

export async function getTrackerTask(id: string, pr = false): Promise<TrackerTaskView> {
    return request<TrackerTaskView>(`/tracker/tasks/${id}${pr ? '?pr=1' : ''}`);
}

export async function claimTask(project: string, role: string, taskId: string, agent = 'ui'): Promise<Task> {
    return request<Task>(`/tracker/projects/${encodeURIComponent(project)}/claim`, {
        method: 'POST', body: JSON.stringify({ role, agent, task_id: taskId }),
    });
}

export async function transitionTask(id: string, body: { outcome?: string; to?: string; comment?: string; author?: string }): Promise<Task> {
    return request<Task>(`/tracker/tasks/${id}/transition`, { method: 'POST', body: JSON.stringify({ author: 'ui', ...body }) });
}

export async function addTaskNote(id: string, text: string, kind = 'comment'): Promise<TaskNote> {
    return request<TaskNote>(`/tracker/tasks/${id}/notes`, { method: 'POST', body: JSON.stringify({ body: text, kind, author: 'ui' }) });
}

export interface TicketConversation {
    live: boolean; conversation: string; runs: number; run: number;
    messages: Array<{ role: string; content: any; name?: string; reasoning?: string; tool_calls?: any[] }>;
}

/** One agent run of a ticket (``inferred``: an old run, role and start read from the claim notes) */
export interface TicketRun {
    run: number; messages: number; tool_calls?: number;
    role?: string; agent?: string; claimed_by?: string; provider?: string; from_state?: string;
    started_at?: string; ended_at?: string; end_state?: string; inferred?: boolean;
    conversation?: string;
}

export async function getTicketRuns(id: string): Promise<{ runs: TicketRun[]; live: TicketRun | null }> {
    return request(`/tracker/tasks/${id}/conversations`);
}

export interface TicketContext {
    text: string; updated_at: string; run: number; busy: boolean;
    /** set while a rebuild runs: ``done`` of ``total`` runs, ``run`` = the one in work */
    progress?: { done: number; total: number; run: number } | null;
}

export async function getTicketContext(id: string): Promise<TicketContext> {
    return request<TicketContext>(`/tracker/tasks/${id}/context`);
}

export async function saveTicketContext(id: string, text: string): Promise<TicketContext> {
    return request<TicketContext>(`/tracker/tasks/${id}/context`, { method: 'PUT', body: JSON.stringify({ text, author: 'ui' }) });
}

export async function rebuildTicketContext(id: string): Promise<{ started: boolean; runs: number }> {
    return request(`/tracker/tasks/${id}/context/rebuild`, { method: 'POST' });
}

export async function getTicketConversation(id: string, run = 0): Promise<TicketConversation> {
    return request<TicketConversation>(`/tracker/tasks/${id}/conversation${run ? `?run=${run}` : ''}`);
}

/** Follow a running conversation's live events (GET /stream/{id}). */
export async function watchStream(streamId: string): Promise<SSEStream> {
    const response = await fetch(`${API_BASE}/stream/${encodeURIComponent(streamId)}`);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return new SSEStream(response);
}

export async function runTask(id: string): Promise<{ stream: SSEStream }> {
    const response = await fetch(`${API_BASE}/tasks/${id}/run`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
    });
    if (!response.ok) {
        const err = await response.json().catch(() => ({}));
        throw new Error(err.error || err.message || `HTTP ${response.status}`);
    }
    return { stream: new SSEStream(response) };
}

// Specs
export async function listSpecs(): Promise<string[]> {
    return request<string[]>('/specs');
}

export async function getSpec(name: string): Promise<{ name: string; content: string }> {
    return request(`/specs/${name}`);
}

// Worktrees
export async function listWorktrees(): Promise<Worktree[]> {
    return request<Worktree[]>('/worktrees');
}

// Events
export async function listEvents(limit = 50): Promise<AgentEvent[]> {
    return request<AgentEvent[]>(`/events?limit=${limit}`);
}

// Status
export async function getStatus(): Promise<AgentStatus> {
    return request<AgentStatus>('/status');
}

// Projects
export async function listProjects(): Promise<Project[]> {
    return request<Project[]>('/projects');
}

export async function createProject(data: Partial<Project>): Promise<Project> {
    return request<Project>('/projects', {
        method: 'POST',
        body: JSON.stringify(data),
    });
}

export async function getProject(id: string): Promise<Project> {
    return request<Project>(`/projects/${id}`);
}

export async function updateProject(name: string, data: Partial<Omit<Project, 'id' | 'name' | 'source' | 'created_at'>>): Promise<Project> {
    return request<Project>(`/projects/${name}`, {
        method: 'PATCH',
        body: JSON.stringify(data),
    });
}

export async function deleteProject(id: string): Promise<void> {
    await request(`/projects/${id}`, { method: 'DELETE' });
}

// Conversations update
export async function updateConversation(
    id: string,
    fields: { title?: string; description?: string; provider?: string; agent?: string; tags?: string[] },
): Promise<ConversationMeta> {
    return request<ConversationMeta>(`/conversations/${id}`, {
        method: 'PATCH',
        body: JSON.stringify(fields),
    });
}

// Providers
export async function listProviders(): Promise<Provider[]> {
    return request<Provider[]>('/providers');
}

export async function createProvider(data: Partial<Provider>): Promise<Provider> {
    return request<Provider>('/providers', {
        method: 'POST',
        body: JSON.stringify(data),
    });
}

export async function getProvider(name: string): Promise<Provider> {
    return request<Provider>(`/providers/${name}`);
}

export async function updateProvider(name: string, data: Partial<Provider>): Promise<Provider> {
    return request<Provider>(`/providers/${name}`, {
        method: 'PUT',
        body: JSON.stringify(data),
    });
}

export async function deleteProvider(name: string): Promise<void> {
    await request(`/providers/${name}`, { method: 'DELETE' });
}

export async function activateProvider(name: string): Promise<Provider> {
    return request<Provider>(`/providers/${name}/activate`, { method: 'POST' });
}

export async function fetchProviderModels(name: string): Promise<ModelConfig[]> {
    return request<ModelConfig[]>(`/providers/${encodeURIComponent(name)}/fetch-models`, { method: 'POST' });
}

export async function fetchAllModels(): Promise<ModelEntry[]> {
    return request<ModelEntry[]>('/models');
}

// Model Sets
export interface ModelSetEntry {
    provider: string;
    model: string;
    price_input: number;
    price_output: number;
    complexity_min: string;
}

export interface ModelSet {
    name: string;
    default: boolean;
    entries: ModelSetEntry[];
}

export async function listModelSets(): Promise<ModelSet[]> {
    return request<ModelSet[]>('/model-sets');
}

export async function createModelSet(data: Partial<ModelSet>): Promise<ModelSet> {
    return request<ModelSet>('/model-sets', {
        method: 'POST',
        body: JSON.stringify(data),
    });
}

export async function updateModelSet(name: string, data: Partial<ModelSet>): Promise<ModelSet> {
    return request<ModelSet>(`/model-sets/${encodeURIComponent(name)}`, {
        method: 'PUT',
        body: JSON.stringify(data),
    });
}

export async function deleteModelSet(name: string): Promise<void> {
    await request(`/model-sets/${encodeURIComponent(name)}`, { method: 'DELETE' });
}

export async function setDefaultModelSet(name: string): Promise<ModelSet> {
    return request<ModelSet>(`/model-sets/${encodeURIComponent(name)}/default`, { method: 'POST' });
}

// Agents
export async function listAgents(workflowId?: string): Promise<AgentDef[]> {
    const qs = workflowId ? `?workflow_id=${encodeURIComponent(workflowId)}` : '';
    return request<AgentDef[]>(`/agents${qs}`);
}

export async function createAgent(data: Partial<AgentDef>): Promise<AgentDef> {
    return request<AgentDef>('/agents', {
        method: 'POST',
        body: JSON.stringify(data),
    });
}

export async function getAgent(name: string): Promise<AgentDef> {
    return request<AgentDef>(`/agents/${name}`);
}

export async function updateAgent(name: string, data: Partial<AgentDef>): Promise<AgentDef> {
    return request<AgentDef>(`/agents/${name}`, {
        method: 'PUT',
        body: JSON.stringify(data),
    });
}

export async function deleteAgent(name: string): Promise<void> {
    await request(`/agents/${name}`, { method: 'DELETE' });
}

export async function resetAgent(name: string): Promise<AgentDef> {
    return request<AgentDef>(`/agents/${name}/reset`, { method: 'POST' });
}

export async function getAgentTemplate(name: string): Promise<{ name: string; content: string }> {
    return request(`/agents/${name}/template`);
}

export async function updateAgentTemplate(name: string, content: string): Promise<{ name: string; content: string }> {
    return request(`/agents/${name}/template`, {
        method: 'PUT',
        body: JSON.stringify({ content }),
    });
}

// Tool namespaces
export interface ToolNamespace {
    namespace: string;
    tools: string[];
    resource_permissions: string[];
    has_project_scope: boolean;
}

export async function listToolNamespaces(): Promise<ToolNamespace[]> {
    return request<ToolNamespace[]>('/tools/namespaces');
}

export interface ToolDefinition {
    type: string;
    function: {
        name: string;
        description: string;
        parameters: {
            type: string;
            properties: Record<string, { type: string; description?: string }>;
            required: string[];
        };
        permissions: string[];
        resources: string[];
        scope: string;
    };
}

export async function listToolDefinitions(): Promise<ToolDefinition[]> {
    return request<ToolDefinition[]>('/workflows/tool-definitions');
}

// Node types (from server)

export interface PinDef {
    id: string;
    label: string;
    color: string;
    side: 'left' | 'right';
    kind: 'exec' | 'data';
    pin_type?: string;
    choices?: string[];
    dynamic_choices?: string;
    optional?: boolean;
}

export interface NodeTypeDef {
    type: string;
    label: string;
    accent: string;
    description: string;
    category: string;
    pins: PinDef[];
}

export async function getNodeTypes(): Promise<NodeTypeDef[]> {
    return request<NodeTypeDef[]>('/workflows/node-types');
}

export async function getAgentInputs(agentName: string): Promise<string[]> {
    const res = await request<{ agent: string; inputs: string[] }>(`/workflows/agent-inputs/${agentName}`);
    return res.inputs;
}

// Workflow types

export interface WorkflowSummary {
    id: string;
    name: string;
    description: string;
    node_count: number;
    edge_count: number;
    builtin?: boolean;
}

export interface WorkflowSpec {
    id: string;
    name: string;
    description: string;
    builtin?: boolean;
    /** the code the graph was made from (kept so exporting it gives that code back) */
    source?: string;
    nodes: Array<{
        id: string;
        type: string;
        position: { x: number; y: number };
        data: Record<string, unknown>;
    }>;
    edges: Array<{
        id: string;
        source: string;
        target: string;
        sourceHandle: string;
        targetHandle: string;
        type?: string;
    }>;
}

// Workflows CRUD
export async function listWorkflows(): Promise<WorkflowSummary[]> {
    return request<WorkflowSummary[]>('/workflows');
}

export async function getWorkflow(id: string): Promise<WorkflowSpec> {
    return request<WorkflowSpec>(`/workflows/${id}`);
}

export async function saveWorkflow(spec: WorkflowSpec): Promise<WorkflowSpec> {
    return request<WorkflowSpec>('/workflows', {
        method: 'POST',
        body: JSON.stringify(spec),
    });
}

export async function updateWorkflow(id: string, spec: WorkflowSpec): Promise<WorkflowSpec> {
    return request<WorkflowSpec>(`/workflows/${id}`, {
        method: 'PUT',
        body: JSON.stringify(spec),
    });
}

export async function deleteWorkflow(id: string): Promise<void> {
    await request(`/workflows/${id}`, { method: 'DELETE' });
}

export interface WorkflowAgent {
    name: string;
    description: string;
    provider: string;
    output_format: string;
}

export interface WorkflowSkill {
    qualified_name: string;
    namespace: string;
    name: string;
    description: string;
}

export async function listWorkflowAgents(workflowId: string): Promise<WorkflowAgent[]> {
    return request<WorkflowAgent[]>(`/workflows/${encodeURIComponent(workflowId)}/agents`);
}

export async function listWorkflowSkills(workflowId: string): Promise<WorkflowSkill[]> {
    return request<WorkflowSkill[]>(`/workflows/${encodeURIComponent(workflowId)}/skills`);
}

export async function createWorkflowAgent(
    workflowId: string,
    data: { name: string; description?: string },
): Promise<{ created: boolean; name: string }> {
    return request(`/workflows/${encodeURIComponent(workflowId)}/agents`, {
        method: 'POST',
        body: JSON.stringify(data),
    });
}

export async function createWorkflowSkill(
    workflowId: string,
    data: { namespace: string; name: string; description?: string; code?: string; parameters?: string; readme?: string; requirements?: string },
): Promise<{ created: boolean; qualified_name: string }> {
    return request(`/workflows/${encodeURIComponent(workflowId)}/skills`, {
        method: 'POST',
        body: JSON.stringify(data),
    });
}

export interface WorkflowAgentDetail extends WorkflowAgent {
    role?: string;
    avatar?: string;
    model_overrides?: Record<string, unknown>;
    tools?: string[];
    tool_permissions?: string[];
    resource_permissions?: string[];
    context_sources?: string[];
    max_iterations?: number;
    approval_required?: boolean;
    uses_sandbox?: boolean;
    tags?: string[];
    scope?: string;
    provider_allow?: string[];
    provider_forbid?: string[];
    system_template_content?: string;
}

export async function getWorkflowAgent(
    workflowId: string,
    agentName: string,
): Promise<WorkflowAgentDetail> {
    return request<WorkflowAgentDetail>(
        `/workflows/${encodeURIComponent(workflowId)}/agents/${encodeURIComponent(agentName)}`,
    );
}

export interface WorkflowSkillDetail extends WorkflowSkill {
    parameters?: Record<string, unknown>;
    code?: string;
    readme?: string;
    requirements?: string;
}

export async function getWorkflowSkill(
    workflowId: string,
    namespace: string,
    skillName: string,
): Promise<WorkflowSkillDetail> {
    return request<WorkflowSkillDetail>(
        `/workflows/${encodeURIComponent(workflowId)}/skills/${encodeURIComponent(namespace)}/${encodeURIComponent(skillName)}`,
    );
}

export async function runWorkflow(
    id: string,
    message = '',
    conversation = '',
    test = false,
    testConversation?: Array<{ role: string; content: string }>,
): Promise<Response> {
    const body: Record<string, unknown> = { message, conversation, test };
    if (testConversation && testConversation.length > 0) {
        body.test_conversation = testConversation;
    }
    const response = await fetch(`${API_BASE}/workflows/${id}/run`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
    });
    if (!response.ok) {
        const err = await response.json().catch(() => ({}));
        throw new Error(err.error || `HTTP ${response.status}`);
    }
    return response;
}

export interface Diagnostic {
    severity: 'error' | 'warning';
    code: string;
    node_id: string;
    message: string;
    edge_id?: string;
    source_node?: string;
    target_node?: string;
    source_pin?: string;
    target_pin?: string;
    source_type?: string;
    target_type?: string;
}

export interface ValidationError {
    edge_id: string;
    source_node: string;
    target_node: string;
    source_pin: string;
    target_pin: string;
    source_type: string;
    target_type: string;
    message: string;
}

export interface ValidationResult {
    diagnostics: Diagnostic[];
    errors: Diagnostic[];
    warnings: Diagnostic[];
    valid: boolean;
}

/** Send a message into the conversation's running turn (taken at its next tool round). */
export async function steerConversation(conversation: string, message: string): Promise<{ delivery: string; id: string; pending: number }> {
    return request(`/conversations/${encodeURIComponent(conversation)}/steer`, {
        method: 'POST', body: JSON.stringify({ message }),
    });
}

/** A message waiting for a running turn: ``queue`` runs after it, ``steer`` goes into it. */
export interface InboxItem { id: string; text: string; kind: 'queue' | 'steer'; source?: string; at?: number }

/** Queue a message: it becomes the next turn once the running one ends (409 when none runs). */
export async function queueMessage(conversation: string, message: string): Promise<{ delivery: string; id: string; pending: number }> {
    return request(`/conversations/${encodeURIComponent(conversation)}/queue`, {
        method: 'POST', body: JSON.stringify({ message }),
    });
}

/** The messages waiting for the conversation's turn (or left from before a restart). */
export async function getInbox(conversation: string): Promise<{ running: boolean; items: InboxItem[] }> {
    return request(`/conversations/${encodeURIComponent(conversation)}/inbox`);
}

/** Send a queued message into the running turn now. */
export async function steerQueued(conversation: string, id: string): Promise<{ item: InboxItem }> {
    return request(`/conversations/${encodeURIComponent(conversation)}/inbox/${encodeURIComponent(id)}/steer`, { method: 'POST' });
}

/** Withdraw a waiting message. */
export async function withdrawQueued(conversation: string, id: string): Promise<{ item: InboxItem }> {
    return request(`/conversations/${encodeURIComponent(conversation)}/inbox/${encodeURIComponent(id)}`, { method: 'DELETE' });
}

/** Stop the conversation's running turn. */
export async function cancelConversationRun(conversation: string): Promise<{ ok: boolean }> {
    return request(`/conversations/${encodeURIComponent(conversation)}/cancel`, { method: 'POST' });
}

// Automation: triggers, permission rules, MCP servers
export interface Trigger {
    id: string;
    name: string;
    enabled: boolean;
    schedule: { cron?: string; every?: number; at?: string };
    target: { graph?: string; agent?: string; project?: string; provider?: string;
              message: string; conversation?: string };
    last_run: number;
    next_run: number;
    last_status: string;
    last_conversation: string;
    last_error: string;
    runs: number;
}

export async function listTriggers(): Promise<Trigger[]> {
    return request<Trigger[]>('/triggers');
}

export async function saveTrigger(t: Partial<Trigger> & { id: string }): Promise<Trigger> {
    return request<Trigger>(`/triggers/${encodeURIComponent(t.id)}`, {
        method: 'PUT', body: JSON.stringify(t),
    });
}

export async function deleteTrigger(id: string): Promise<{ deleted: boolean }> {
    return request(`/triggers/${encodeURIComponent(id)}`, { method: 'DELETE' });
}

export async function fireTrigger(id: string): Promise<{ conversation: string }> {
    return request(`/triggers/${encodeURIComponent(id)}/fire`, { method: 'POST', body: '{}' });
}

export interface PermissionRule {
    tool: string; match: string; action: 'allow' | 'ask' | 'deny';
    project: string; reason: string; source: string; created: number;
}

export async function listPermissionRules(): Promise<{ rules: PermissionRule[] }> {
    return request('/permissions');
}

export async function addPermissionRule(rule: Partial<PermissionRule>): Promise<PermissionRule> {
    return request('/permissions', { method: 'POST', body: JSON.stringify(rule) });
}

export async function deletePermissionRule(index: number): Promise<{ deleted: boolean }> {
    return request(`/permissions/${index}`, { method: 'DELETE' });
}

export interface McpServerStatus {
    name: string; connected: boolean; error: string; tools: string[]; transport: string;
}

export async function listMcpServers(): Promise<{ servers: McpServerStatus[]; config: string }> {
    return request('/mcp/servers');
}

// Workflows as Python (acai.tasks.dsl)
export async function workflowToPython(spec: WorkflowSpec): Promise<{ code: string }> {
    return request<{ code: string }>('/workflows/dsl/to-python', {
        method: 'POST', body: JSON.stringify({ spec }),
    });
}

export interface PythonParseResult {
    spec: WorkflowSpec;
    diagnostics: ValidationResult['diagnostics'];
    valid: boolean;
}

/** Parse DSL code into a graph (the server interprets it, never runs it). */
/** Code → graph.  *base*: the graph the code replaces (unchanged edges keep their ids,
 *  nodes the code does not place keep their position). */
export async function workflowFromPython(code: string, base?: WorkflowSpec): Promise<PythonParseResult> {
    return request<PythonParseResult>('/workflows/dsl/to-graph', {
        method: 'POST', body: JSON.stringify({ code, base }),
    });
}

export async function validateWorkflow(id: string): Promise<ValidationResult> {
    return request<ValidationResult>(`/workflows/${id}/validate`, { method: 'POST' });
}

export async function validateWorkflowSpec(spec: WorkflowSpec): Promise<ValidationResult> {
    return request<ValidationResult>('/workflows/validate', {
        method: 'POST',
        body: JSON.stringify(spec),
    });
}

export async function resolveDynamicPins(
    nodeType: string,
    data: Record<string, unknown>,
    spec?: WorkflowSpec,
): Promise<{ pins: PinDef[] }> {
    return request<{ pins: PinDef[] }>('/workflows/resolve-pins', {
        method: 'POST',
        body: JSON.stringify({ node_type: nodeType, data, spec }),
    });
}

export async function saveBuiltinWorkflow(id: string, spec: WorkflowSpec): Promise<WorkflowSpec> {
    return request<WorkflowSpec>(`/workflows/builtin/${id}`, {
        method: 'PUT',
        body: JSON.stringify(spec),
    });
}

// Uber conversation routing — returns SSE stream with route + done events
export async function uberConverse(
    message: string,
    currentConversation = '',
    agent = '',
    provider = '',
    model = '',
): Promise<{ stream: SSEStream }> {
    const payload: Record<string, string> = {
        message,
        current_conversation: currentConversation,
        agent,
    };
    if (provider) payload.provider = provider;
    if (model) payload.model = model;
    const response = await fetch(`${API_BASE}/uber/converse`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
    });

    if (!response.ok) {
        const err = await response.json().catch(() => ({}));
        throw new Error(err.error || err.message || `HTTP ${response.status}`);
    }

    return { stream: new SSEStream(response) };
}

// Conversation inflight check
export async function checkInflight(convId: string): Promise<{ inflight: boolean; task_id?: string; status?: string }> {
    return request(`/conversations/${convId}/inflight`);
}

// Context stats
export async function getContextStats(convId: string): Promise<{ estimated_tokens: number; max_context: number }> {
    return request(`/conversations/${convId}/context-stats`);
}

// Audit trail
export async function getAudit(auditId: string): Promise<any> {
    return request(`/audit/${auditId}`);
}

/** Rate a run (1 / -1); with ``conversation`` the rating is also shown on the message after reload. */
export async function sendFeedback(auditId: string, rating: 1 | -1, conversation?: string, comment = ''): Promise<any> {
    return request(`/audit/${encodeURIComponent(auditId)}/feedback`, {
        method: 'POST',
        body: JSON.stringify({ rating, comment, conversation: conversation || '' }),
    });
}

// Self-improvement
export interface EvalCaseResult { id: string; score: number; passed: boolean; failures: string[]; reply: string }
export interface Proposal {
    id: string;
    agent: string;
    model?: string;
    kind: 'system_append' | 'model_overrides';
    content: string | Record<string, unknown>;
    rationale?: string;
    evidence: string[];
    status: 'pending' | 'accepted' | 'rejected' | 'applied';
    note?: string;
    created: number;
    updated: number;
    eval?: {
        decision: string; reason: string; baseline: number; candidate: number;
        cases: { baseline: EvalCaseResult[]; candidate: EvalCaseResult[] };
    };
}
export interface ImproveReport { runs: number; groups: Record<string, unknown>[]; markdown: string }

export async function getImproveReport(days = 7): Promise<ImproveReport> {
    return request(`/improve/report?days=${days}`);
}
export async function listProposals(status?: string): Promise<Proposal[]> {
    return request(`/improve/proposals${status ? `?status=${encodeURIComponent(status)}` : ''}`);
}
export async function applyProposal(id: string, force = false): Promise<{ proposal: Proposal }> {
    return request(`/improve/proposals/${encodeURIComponent(id)}/apply`, {
        method: 'POST', body: JSON.stringify({ force }),
    });
}
export async function rejectProposal(id: string, note = ''): Promise<Proposal> {
    return request(`/improve/proposals/${encodeURIComponent(id)}/reject`, {
        method: 'POST', body: JSON.stringify({ note }),
    });
}

// Approvals: runs parked on a question nobody could answer
export type ApprovalStatus = 'pending' | 'answered' | 'resumed' | 'failed' | 'dismissed';
export interface Approval {
    id: string;
    status: ApprovalStatus;
    created: number;
    conversation: string;
    request_id: string;
    reason: string;
    kind: 'approval' | 'question';
    message: string;
    tool?: string;
    args?: unknown;
    options: { id: string; label: string }[];
    allow_free_text: boolean;
    context?: string;
    origin: {
        route: string; graph: string; workflow?: string; agent?: string;
        project?: string; provider?: string; task_id?: string;
    };
    answer: string | null;
    answered_at: number | null;
    resume_audit?: string;
    history: { ts: number; status: string; note: string }[];
}

export async function listApprovals(status?: string): Promise<Approval[]> {
    return request(`/approvals${status ? `?status=${encodeURIComponent(status)}` : ''}`);
}
export async function approvalsSummary(): Promise<{ pending: number }> {
    return request('/approvals/summary');
}
export async function answerApproval(id: string, answer: string): Promise<Approval> {
    return request(`/approvals/${encodeURIComponent(id)}/answer`, {
        method: 'POST', body: JSON.stringify({ answer }),
    });
}
export async function dismissApproval(id: string, note = ''): Promise<Approval> {
    return request(`/approvals/${encodeURIComponent(id)}/dismiss`, {
        method: 'POST', body: JSON.stringify({ note }),
    });
}

// System config
export async function getConfig(): Promise<SystemConfig> {
    return request<SystemConfig>('/config');
}

export async function updateConfig(patch: Record<string, any>): Promise<SystemConfig> {
    return request<SystemConfig>('/config', {
        method: 'PATCH',
        body: JSON.stringify(patch),
    });
}

// -- TTS Voices -----------------------------------------------------------

export interface TTSVoiceEntry {
    id: string;
    lang: string;
    locale: string;
    name: string;
    quality: string;
    label: string;
    downloaded: boolean;
}

export async function getTTSVoices(): Promise<TTSVoiceEntry[]> {
    return request<TTSVoiceEntry[]>('/tts/voices');
}

const _HF_VOICES_URL = 'https://huggingface.co/rhasspy/piper-voices/resolve/main/voices.json';

/**
 * Fetch the Piper voice catalog from HuggingFace in the browser
 * (avoids server-side User-Agent blocks), push it to the backend
 * for caching, and return the processed voice list.
 */
export async function fetchAndCacheTTSCatalog(): Promise<TTSVoiceEntry[]> {
    const resp = await fetch(_HF_VOICES_URL);
    if (!resp.ok) throw new Error(`HuggingFace fetch failed: HTTP ${resp.status}`);
    const catalog = await resp.json();
    return request<TTSVoiceEntry[]>('/tts/voices/catalog', {
        method: 'POST',
        body: JSON.stringify({ catalog }),
    });
}

/**
 * Get TTS voices, fetching the catalog from HuggingFace via the
 * browser if the backend cache is empty.
 */
export async function ensureTTSVoices(): Promise<TTSVoiceEntry[]> {
    const voices = await getTTSVoices();
    if (voices.length > 0) return voices;
    return fetchAndCacheTTSCatalog();
}

export interface TTSDownloadProgress {
    received: number;
    total: number;
    percent: number;
}

/**
 * Start a TTS voice model download.  Returns an SSEStream that emits
 * ``progress`` events with ``{received, total, percent}`` and a final
 * ``done`` or ``error`` event.
 */
export async function downloadTTSVoice(voice: string): Promise<SSEStream> {
    const response = await fetch(`${API_BASE}/tts/download`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ voice }),
    });
    if (!response.ok) {
        const err = await response.json().catch(() => ({}));
        throw new Error(err.error || `HTTP ${response.status}`);
    }
    return new SSEStream(response);
}

// -- Version / Auto-update ------------------------------------------------

export interface VersionInfo {
    version: string;
    latest?: string;
    update_available?: boolean;
}

export async function getVersion(): Promise<VersionInfo> {
    const local = await request<VersionInfo>('/version');

    try {
        const pypi = await fetch(`https://pypi.org/pypi/acai-swarm/json?_t=${Date.now()}`, {
            cache: 'no-store',
            headers: { Accept: 'application/json' },
        });
        if (pypi.ok) {
            const data = await pypi.json();
            const latest = data?.info?.version as string | undefined;
            if (latest) {
                local.latest = latest;
                local.update_available = _versionNewer(latest, local.version);
            }
        }
    } catch { /* PyPI unreachable — keep whatever the backend returned */ }

    return local;
}

function _versionNewer(latest: string, current: string): boolean {
    const a = latest.split('.').map(Number);
    const b = current.split('.').map(Number);
    for (let i = 0; i < Math.max(a.length, b.length); i++) {
        const x = a[i] ?? 0;
        const y = b[i] ?? 0;
        if (x > y) return true;
        if (x < y) return false;
    }
    return false;
}

export async function triggerUpdate(): Promise<SSEStream> {
    const response = await fetch(`${API_BASE}/update`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
    });
    if (!response.ok) {
        const err = await response.json().catch(() => ({}));
        throw new Error(err.error || `HTTP ${response.status}`);
    }
    return new SSEStream(response);
}

// -- Git Backup -----------------------------------------------------------

export interface GitBackupStatus {
    initialized: boolean;
    remote: string | null;
    ssh_key_exists: boolean;
    ssh_public_key: string;
    recent_commits: string[];
    dirty: boolean;
    data_path: string;
    last_sync?: {
        commit: string | null;
        pushed: boolean;
        push_error: string | null;
        error: string | null;
        timestamp: string;
    };
}

export async function getGitBackupStatus(): Promise<GitBackupStatus> {
    return request<GitBackupStatus>('/git/status');
}

export async function generateGitKey(): Promise<{ public_key: string }> {
    return request<{ public_key: string }>('/git/generate-key', { method: 'POST' });
}

export async function getGitSshKey(): Promise<{ public_key: string }> {
    return request<{ public_key: string }>('/git/ssh-key');
}

export async function setupGitBackup(remote: string): Promise<any> {
    return request('/git/setup', {
        method: 'POST',
        body: JSON.stringify({ remote }),
    });
}

export async function triggerGitSync(): Promise<any> {
    return request('/git/sync', { method: 'POST' });
}

export async function testGitConnection(): Promise<{ connected: boolean; output: string }> {
    return request('/git/test', { method: 'POST' });
}

// Skills
export interface SkillSummary {
    qualified_name: string;
    namespace: string;
    name: string;
    description: string;
    path: string;
}

export interface SkillDetail {
    qualified_name: string;
    namespace: string;
    name: string;
    definition: {
        name: string;
        description: string;
        parameters?: {
            type: string;
            properties: Record<string, { type: string; description?: string }>;
            required?: string[];
        };
    };
    code: string;
    readme: string;
    requirements: string;
}

export async function listSkills(workflowId?: string): Promise<SkillSummary[]> {
    const qs = workflowId ? `?workflow_id=${encodeURIComponent(workflowId)}` : '';
    return request<SkillSummary[]>(`/skills${qs}`);
}

export async function getSkill(namespace: string, name: string): Promise<SkillDetail> {
    return request<SkillDetail>(`/skills/${encodeURIComponent(namespace)}/${encodeURIComponent(name)}`);
}

export async function createSkill(data: {
    namespace: string;
    name: string;
    description: string;
    parameters?: Record<string, unknown>;
    code?: string;
    readme?: string;
    requirements?: string;
}): Promise<{ created: boolean; qualified_name: string; path: string }> {
    return request('/skills', {
        method: 'POST',
        body: JSON.stringify(data),
    });
}

export async function updateSkillCode(namespace: string, name: string, code: string): Promise<{ updated: boolean }> {
    return request(`/skills/${encodeURIComponent(namespace)}/${encodeURIComponent(name)}/code`, {
        method: 'PUT',
        body: JSON.stringify({ code }),
    });
}

export async function updateSkillDefinition(
    namespace: string,
    name: string,
    data: { description?: string; parameters?: Record<string, unknown> },
): Promise<{ updated: boolean; definition: Record<string, unknown> }> {
    return request(`/skills/${encodeURIComponent(namespace)}/${encodeURIComponent(name)}/definition`, {
        method: 'PUT',
        body: JSON.stringify(data),
    });
}

export async function updateSkillReadme(namespace: string, name: string, readme: string): Promise<{ updated: boolean }> {
    return request(`/skills/${encodeURIComponent(namespace)}/${encodeURIComponent(name)}/readme`, {
        method: 'PUT',
        body: JSON.stringify({ readme }),
    });
}

export async function updateSkillRequirements(namespace: string, name: string, requirements: string): Promise<{ updated: boolean }> {
    return request(`/skills/${encodeURIComponent(namespace)}/${encodeURIComponent(name)}/requirements`, {
        method: 'PUT',
        body: JSON.stringify({ requirements }),
    });
}

export async function deleteSkill(namespace: string, name: string): Promise<{ deleted: boolean }> {
    return request(`/skills/${encodeURIComponent(namespace)}/${encodeURIComponent(name)}`, {
        method: 'DELETE',
    });
}

// Knowledge
export interface KnowledgeDocSummary {
    path: string;
    subject: string;
    subsubject: string;
    title: string;
    updated_at: number;
}

export interface KnowledgeDoc extends KnowledgeDocSummary {
    content: string;
}

export type KnowledgeTree = Record<string, Record<string, string[]>>;

export async function getKnowledgeTree(): Promise<KnowledgeTree> {
    return request<KnowledgeTree>('/knowledge');
}

export async function getKnowledgeDoc(subject: string, subsubject: string, title: string): Promise<KnowledgeDoc> {
    return request<KnowledgeDoc>(`/knowledge/${encodeURIComponent(subject)}/${encodeURIComponent(subsubject)}/${encodeURIComponent(title)}`);
}

export async function searchKnowledge(q: string): Promise<KnowledgeDoc[]> {
    return request<KnowledgeDoc[]>(`/knowledge/search?q=${encodeURIComponent(q)}`);
}

export async function deleteKnowledgeDoc(subject: string, subsubject: string, title: string): Promise<void> {
    return request(`/knowledge/${encodeURIComponent(subject)}/${encodeURIComponent(subsubject)}/${encodeURIComponent(title)}/delete`, { method: 'POST' });
}

export async function updateKnowledgeDoc(subject: string, subsubject: string, title: string, content: string): Promise<KnowledgeDoc> {
    return request<KnowledgeDoc>(`/knowledge/${encodeURIComponent(subject)}/${encodeURIComponent(subsubject)}/${encodeURIComponent(title)}`, {
        method: 'PATCH',
        body: JSON.stringify({ content }),
    });
}

// ── Inference hub: milabench catalog (read-only) ──────────────────────
export interface CatalogResults {
    status: string;
    perf: Record<string, { output_throughput?: number; tpot_ms_p50?: number; ttft_ms_p50?: number;
        output_tokens_per_joule?: number; completed?: number; failed?: number }>;
    quality: Record<string, number>;
    quality_avg: Record<string, number>;
    rate: { value: number; metric: string } | null;
    errors: string[];
    mem_peak_gib?: number;
    disk_gb?: number;
    weights_gib?: number;
    kv_cache_gib?: number;
    gpu?: string;
    end?: number;
}
export interface CatalogEntry {
    name: string;
    category: string;
    file: string;
    enabled: boolean;
    tags: string[];
    group: string;
    backend: string;
    model: string;
    url: string;
    task?: string;
    variant_of: string | null;
    variants: string[];
    results: CatalogResults | null;
    activatable: boolean;
    kind: string;
}
export interface GpuGuard { busy: boolean; reasons: string[] }
export interface ActivationPlan {
    provider: Record<string, any>;
    command: string;
    kind: string;
    gpu_memory: number;
    warnings: string[];
}
export interface CatalogDetail extends CatalogEntry {
    server_argv: string[];
    variant_entries: CatalogEntry[];
    plan: ActivationPlan | null;
    plan_error?: string;
}
export interface CatalogList {
    config_dir: string;
    report: string | null;
    errors: string[];
    categories: Record<string, number>;
    entries: CatalogEntry[];
}

export async function getCatalog(category = '', refresh = false): Promise<CatalogList> {
    const q = new URLSearchParams();
    if (category) q.set('category', category);
    if (refresh) q.set('refresh', 'true');
    return request(`/catalog${q.toString() ? `?${q}` : ''}`);
}
export async function getCatalogEntry(name: string): Promise<CatalogDetail> {
    return request(`/catalog/${encodeURIComponent(name)}`);
}
export async function getGpuGuard(): Promise<GpuGuard> {
    return request('/catalog/guard');
}
export async function activateCatalogEntry(name: string, save = false, port?: number):
    Promise<ActivationPlan & { saved: boolean; guard: GpuGuard }> {
    return request(`/catalog/${encodeURIComponent(name)}/activate`, {
        method: 'POST',
        body: JSON.stringify({ save, ...(port ? { port } : {}) }),
    });
}

// ── Hub: running model services, image / speech generation ───────────
export interface HubService {
    name: string;
    provider: string;
    kind: string;
    pid: number;
    fraction: number;
    endpoint: string;
    model: string;
    started: number;
    last_used: number;
    pinned: boolean;
    healthy: boolean;
}
export interface HubSettings { idle_minutes: number; idle_include_chat: boolean }
export interface HubStatus {
    settings: HubSettings;
    budget: number;
    used: number;
    services: HubService[];
    guard: GpuGuard;
    providers: { name: string; kind: string; model: string; managed: boolean; gpu_memory: number;
        backend: string; needs: string[] }[];
}
export interface MediaResult { file: string; path: string; url: string; model: string; seconds: number; provider: string }

export interface ModelStatusRow {
    name: string; kind: string; backend: string; endpoint: string; active: boolean;
    configured: string[]; context_window: number;
    state: 'up' | 'other_model' | 'stopped' | 'down' | 'error' | 'unknown';
    latency_ms: number | null;
    served: { id: string; max_model_len: number; root: string }[];
    load: { running?: number; waiting?: number; kv_usage?: number; kv_tokens?: number; requests?: number };
    error: string;
    service: { pid: number; started: number; last_used: number; pinned: boolean; fraction: number } | null;
    shared_with: string[];
}
export interface ModelsStatus { taken: number; providers: ModelStatusRow[] }

/** Live status of every provider: reachable, served models, vLLM load. */
export async function getModelsStatus(): Promise<ModelsStatus> {
    return request('/models/status');
}
export async function getHubStatus(): Promise<HubStatus> {
    return request('/hub/services');
}
export async function saveHubSettings(changes: Partial<HubSettings>): Promise<HubSettings> {
    return request('/hub/settings', { method: 'PUT', body: JSON.stringify(changes) });
}
export async function startHubProvider(name: string): Promise<{ started: boolean }> {
    return request(`/hub/providers/${encodeURIComponent(name)}/start`, { method: 'POST' });
}
export async function stopHubService(name: string): Promise<{ stopped: boolean }> {
    return request(`/hub/services/${encodeURIComponent(name)}/stop`, { method: 'POST' });
}
export async function pinHubService(name: string, pinned: boolean): Promise<HubService> {
    return request(`/hub/services/${encodeURIComponent(name)}/pin`, {
        method: 'POST', body: JSON.stringify({ pinned }),
    });
}
export async function generateImage(prompt: string, opts: { size?: string; steps?: number; provider?: string } = {}):
    Promise<MediaResult> {
    return request('/hub/images', { method: 'POST', body: JSON.stringify({ prompt, ...opts }) });
}
export async function synthesizeSpeech(text: string, opts: { voice?: string; provider?: string } = {}):
    Promise<MediaResult> {
    return request('/hub/speech', { method: 'POST', body: JSON.stringify({ text, ...opts }) });
}

// ── Memory (hybrid index) ─────────────────────────────────────────────
export interface MemoryStats {
    backend: string; path: string; embedder: string; dim: number; chunks: number; documents: number;
    bytes: number; enabled: boolean; settings: Record<string, any>; error?: string;
}
export interface MemoryHit {
    doc_id: string; path: string; chunk_id: string; title: string; text: string; source: string;
    project: string; kind: string; score: number; rank_fts: number | null; rank_vec: number | null;
}
export interface MemoryDoc {
    doc_id: string; source: string; project: string; kind: string; title: string; chunks: number;
    chars: number; path: string;
}
export interface MemoryNote {
    scope: string; project: string; name: string; doc_id: string; bytes: number; mtime: number; preview: string;
}

export async function getMemoryStats(): Promise<MemoryStats> {
    return request('/memory/stats');
}
export async function searchMemory(q: string, k = 10, mode = 'hybrid', project = ''): Promise<{ hits: MemoryHit[] }> {
    const p = new URLSearchParams({ q, k: String(k), mode });
    if (project) p.set('project', project);
    return request(`/memory/search?${p}`);
}
export async function syncMemory(force = true): Promise<Record<string, any>> {
    return request('/memory/sync', { method: 'POST', body: JSON.stringify({ force }) });
}
export async function listMemoryDocuments(kind = ''): Promise<{ documents: MemoryDoc[] }> {
    return request(`/memory/documents${kind ? `?kind=${encodeURIComponent(kind)}` : ''}`);
}
export async function getMemoryDocument(id: string): Promise<{ doc_id: string; path: string; chunks: { id: string; title: string; text: string }[] }> {
    return request(`/memory/document?id=${encodeURIComponent(id)}`);
}
export async function listMemoryNotes(): Promise<{ notes: MemoryNote[] }> {
    return request('/memory/notes');
}
export async function getMemoryNote(scope: string, name: string): Promise<{ text: string; doc_id: string }> {
    return request(`/memory/notes/${encodeURIComponent(scope)}/${encodeURIComponent(name)}`);
}
export async function saveMemoryNote(scope: string, name: string, text: string): Promise<{ doc_id: string }> {
    return request(`/memory/notes/${encodeURIComponent(scope)}/${encodeURIComponent(name)}`, {
        method: 'PUT', body: JSON.stringify({ text }),
    });
}
export async function deleteMemoryNote(scope: string, name: string): Promise<{ deleted: boolean }> {
    return request(`/memory/notes/${encodeURIComponent(scope)}/${encodeURIComponent(name)}`, { method: 'DELETE' });
}
export async function rememberNote(text: string, name = '', project = ''): Promise<{ status: string; doc_id: string; duplicate_of: string }> {
    return request('/memory/remember', { method: 'POST', body: JSON.stringify({ text, name, project }) });
}

export interface MediaFile { file: string; path: string; url: string; kind: string; bytes: number }
export async function uploadMedia(file: File): Promise<MediaFile> {
    const buf = new Uint8Array(await file.arrayBuffer());
    let bin = '';
    for (let i = 0; i < buf.length; i += 0x8000) bin += String.fromCharCode(...buf.subarray(i, i + 0x8000));
    return request('/hub/upload', { method: 'POST', body: JSON.stringify({ name: file.name, data: btoa(bin) }) });
}
export async function runComfy(provider: string, opts: { prompt?: string; image?: string; seed?: number } = {}):
    Promise<{ files: MediaFile[]; model: string; seconds: number; seed: number }> {
    return request('/hub/comfy/run', { method: 'POST', body: JSON.stringify({ provider, ...opts }) });
}
