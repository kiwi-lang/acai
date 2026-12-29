// Type definitions for Açaí Agent Swarm

export interface UIElement {
    type: 'ask' | 'confirm' | 'notify';
    question?: string;
    message?: string;
    options?: Array<{ id: string; label: string }>;
    allow_free_text?: boolean;
    /** "single" (radio) or "multiple" (checkbox). Default "single". */
    select_mode?: 'single' | 'multiple';
    context?: string;
    id?: string;
    level?: string;
    title?: string;
}

export interface AgentMessage {
    role: 'user' | 'assistant' | 'tool_call' | 'tool_result' | 'phase' | 'print' | 'system';
    content: string;
    reasoning?: string;
    name?: string;
    /** Phase name for role='phase' messages (e.g. "curator", "scribe"). */
    phase?: string;
    /** Phase status: "start", "end", "tool_start", "tool_end". */
    phaseStatus?: string;
    /** Label for print messages (the originating node name). */
    nodeLabel?: string;
    isStreaming?: boolean;
    taskId?: string;
    error?: string;
    /** Interactive UI elements attached to this message (questions, confirmations). */
    uiElements?: UIElement[];
    /** Number of TTS audio chunks received for this message. */
    audioChunks?: number;
    /** Current audio player state for this message. */
    audioState?: 'idle' | 'playing' | 'paused';
    /** Audio playback progress 0–1. */
    audioProgress?: number;
    /** Total audio duration in seconds. */
    audioDuration?: number;
    /** Audit run id of the turn that produced this reply (for feedback). */
    audit_id?: string;
    /** User rating of this reply: 1 (good) or -1 (bad). */
    feedback?: number;
}

export interface StreamChunk {
    task_id: string;
    token: string;
    index: number;
}

export interface ToolStartEvent {
    conversation: string;
    tool_name: string;
    args: Record<string, unknown>;
}

export interface ToolEndEvent {
    conversation: string;
    tool_name: string;
    result_preview: string;
}

export interface Capabilities {
    telemetry: boolean;
}

export interface TelemetryData {
    cpu: {
        load: number;
        memory: number[];
    };
    gpu: Record<string, {
        load: number;
        memory: number[];
        power: number;
        temperature: number;
    }>;
    network: {
        bytes_sent: number;
        bytes_recv: number;
    };
    disk: Record<string, any>;
    time: number;
}

export interface Task {
    id: string;
    kind: string;
    gpu: number;
    title: string;
    description: string;
    status: string;
    priority: number;
    spec: string;
    spec_path: string;
    context_path: string;
    result_path: string;
    worktree: string;
    retries: number;
    max_retries: number;
    created_at: string;
    updated_at: string;
    started_at: string;
    assigned_to: string;
    depends_on: string;
    error_log: string;
    project: string;
    agent: string;
    parent_task: string;
    root_task: string;
    ext?: Record<string, any>;
}

export interface AgentEvent {
    kind: string;
    source: string;
    data: Record<string, any>;
    timestamp: string;
}

export interface AgentStatus {
    queue: Record<string, number>;
    events: number;
    conversation_turns: number;
    llm_backend: string;
    llm_endpoint: string;
    active_provider: string;
    providers_count: number;
}

export interface ModelConfig {
    name: string;
    slug: string;
    max_tokens: number;
    context_window: number;
    cost_weight: number;
    smart_weight: number;
}

export interface ModelEntry extends ModelConfig {
    provider: string;
    is_default: boolean;
    total_models?: number;
}

export interface Provider {
    name: string;
    backend: string;
    models: ModelConfig[];
    endpoint: string;
    api_key: string;
    server_port: number;
    server_command: string;
    max_tokens: number;
    temperature: number;
    context_window: number;
    priority: number;
    active?: boolean;
    supports_thinking?: boolean;
}

export interface Worktree {
    path: string;
    branch: string;
    head: string;
}

export interface Project {
    id: string;
    name: string;
    language: string;
    source: string;
    template: string;
    repo_url: string;
    provider: string;
    path: string;
    python_version: string;
    venv_path: string;
    /** Default agent slug for project chat (task refinement, etc.). */
    refiner?: string;
    /** tracker workflow id ('project' = its own copy, '' = default rule) */
    workflow?: string;
    /** command that checks work in a clone (build + tests) */
    checks?: string;
    /** the server runs this project's ACAI roles by itself */
    auto_run?: boolean;
    /** the file tools format the C/C++ lines an agent edits with clang-format */
    clang_format?: boolean;
    /** overrides of the system sandbox config; a missing key inherits it */
    sandbox?: ProjectSandbox;
    /** the system sandbox values (read-only, shown as placeholders) */
    sandbox_defaults?: ProjectSandbox & { type?: string };
    created_at: string;
}

export interface ProjectSandbox {
    /** image built FROM localhost/acai-sandbox (it runs ACAI's tool server) */
    image?: string;
    /** build the image from this file (absolute path) */
    containerfile?: string;
    memory_limit?: string;
    network?: boolean;
    gpu?: boolean;
    /** merged over the system env */
    env?: Record<string, string>;
    /** added to the system mounts */
    readonly_paths?: string[];
    writable_paths?: string[];
}

// Kept for ChatComponent compatibility
export interface Input {
    kind: 'text' | 'image' | 'audio' | 'video' | 'mesh';
    encoding: string;
    data: string;
}

export interface Message {
    id: number | string;
    action_id?: number;
    role: 'user' | 'assistant';
    content: Input;
    timestamp: string | Date;
    logs?: Array<{ type: 'stdout' | 'stderr'; line: string; timestamp: Date }>;
    isGenerating?: boolean;
    retryPrompt?: string;
    type?: 'text' | 'image' | 'audio' | 'video' | 'mesh';
    imageUrl?: string;
    imageUrls?: string[];
    audioUrl?: string;
    videoUrl?: string;
    meshUrl?: string;
}

export interface Conversation {
    id: string;
    title: string;
    messages: Message[];
}

export interface ConversationMeta {
    id: string;
    title: string;
    description: string;
    project: string;
    task_id?: string;
    provider: string;
    agent: string;
    tags: string[];
    /** Present when `project` is set: copy of that project's `refiner` agent slug. */
    refiner?: string;
    enable_thinking?: boolean;
    created_at: number;
}

export interface SandboxConfig {
    // Common — all backends
    type: string;
    network: boolean;
    gpu: boolean;
    timeout: number;
    memory_limit: string;
    writable_paths: string[];
    readonly_paths: string[];

    // Container (docker / podman)
    image: string;
    runtime: string;

    // Firecracker (microVM)
    kernel: string;
    rootfs: string;
    vcpu_count: number;
    firecracker_bin: string;

    // Bubblewrap
    unshare_user: boolean;
    unshare_pid: boolean;
    unshare_ipc: boolean;
    dev_mode: string;

    // Nsjail
    nsjail_config: string;
    cgroup_pids_max: number;
    rlimit_as: string;
    seccomp_policy: string;

    // System-level
    mcp_port: number;
}

export interface WorkerConfig {
    max_retries: number;
    /** graph runs a worker runs at once */
    concurrency: number;
    timeout: number;
    tasks_dir: string;
    host: string;
    port: number;
    orchestrator_url: string;
}

export interface GitConfig {
    repo_path: string;
    worktree_dir: string;
    auto_commit: boolean;
}

export interface QueueConfig {
    url: string;
    poll_interval: number;
    task_timeout: number;
}

export interface AuditConfig {
    enabled: boolean;
    dir: string;
}

export interface CIConfig {
    platform: string;
    token: string;
    default_branch: string;
    poll_interval: number;
    auto_fix: boolean;
}

export interface TTSConfig {
    enabled: boolean;
    model_path: string;
    voice: string;
    length_scale: number;
    noise_scale: number;
    noise_w: number;
    use_cuda: boolean;
    sample_rate: number;
    sentence_silence: number;
    sentence_end: string;
    clause_break: string;
    min_clause_len: number;
    volume: number;
}

export interface SystemConfig {
    workspace: string;
    sandbox: SandboxConfig;
    worker: WorkerConfig;
    git: GitConfig;
    queue: QueueConfig;
    audit: AuditConfig;
    ci: CIConfig;
    tts: TTSConfig;
}

export interface AgentDef {
    id: string;
    name: string;
    description: string;
    role: string;
    avatar: string;
    provider: string;
    output_format: 'messages' | 'text';
    model_overrides: Record<string, any>;
    system_template: string;
    context_sources: string[];
    tools: string[];
    tool_permissions: string[];
    resource_permissions: string[];
    scope: string;
    uses_sandbox: boolean;
    max_iterations: number;
    approval_required: boolean;
    provider_allow: string[];
    provider_forbid: string[];
    created_at: string;
    tags: string[];
    builtin: boolean;
}
