import { useState, useEffect, useRef, useCallback, KeyboardEvent, useLayoutEffect, type ReactNode } from 'react';
import { Box, VStack, HStack, Text, Textarea, IconButton, Spinner, NativeSelect, Button } from '@chakra-ui/react';
import { converse, uberConverse, getHistory, listProviders, listAgents, listGraphs, checkInflight, getContextStats, fetchAllModels, getConfig, submitInteractionInput, sendFeedback, steerConversation, cancelConversationRun, queueMessage, getInbox, steerQueued, withdrawQueued, type InboxItem, type SSEStream, type GraphDef } from '../services/api';
import { useAgentSocket } from '../contexts/WebSocketContext';
import type { AgentDef, AgentMessage, ModelEntry, Provider, UIElement } from '../services/types';
import { AudioPlayer, type AudioChunk, type PlayerState, type AudioProgress } from '../services/audioPlayer';
import Markdown from './Markdown';

/* ─── Reasoning display ──────────────────────────────────────────── */

const ReasoningBlock = ({ content }: { content: string }) => {
    const [expanded, setExpanded] = useState(false);
    if (!content) return null;
    return (
        <Box
            borderRadius="md"
            border="1px solid" borderColor="var(--border-secondary)"
            overflow="hidden" fontSize="xs" w="100%" mb={2}
        >
            <HStack px={3} py={1.5} gap={2} cursor="pointer"
                onClick={() => setExpanded(!expanded)}
                _hover={{ bg: 'var(--bg-hover)' }}>
                <Text fontSize="xs" color="var(--text-muted)">
                    {expanded ? '▼' : '▶'}
                </Text>
                <Text color="var(--text-secondary)" fontSize="xs" fontStyle="italic">
                    Reasoning
                </Text>
                <Text color="var(--text-muted)" fontSize="2xs" ml="auto">
                    {content.length > 1000
                        ? `${(content.length / 1000).toFixed(1)}k chars`
                        : `${content.length} chars`}
                </Text>
            </HStack>
            {expanded && (
                <Box px={3} py={2} borderTop="1px solid" borderColor="var(--border-primary)"
                    fontSize="xs" color="var(--text-tertiary)"
                    maxH="300px" overflowY="auto"
                    bg="var(--bg-page)" opacity={0.85}>
                    <Markdown content={content} fontSize="xs" />
                </Box>
            )}
        </Box>
    );
};

/* ─── Interaction tool names (rendered as UI elements, not raw tool calls) ── */

const INTERACTION_TOOLS = new Set([
    'interaction_ask_user', 'interaction_confirm', 'interaction_notify',
]);

/* ─── Icons ──────────────────────────────────────────────────────── */

const SendIcon = ({ size = 20 }: { size?: number }) => (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="currentColor">
        <path d="M2.01 21L23 12 2.01 3 2 10l15 2-15 2z" />
    </svg>
);

const ResendIcon = () => (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
        <polyline points="1 4 1 10 7 10" />
        <path d="M3.51 15a9 9 0 1 0 2.13-9.36L1 10" />
    </svg>
);

const ThumbIcon = ({ down = false }: { down?: boolean }) => (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"
        style={down ? { transform: 'rotate(180deg)' } : undefined}>
        <path d="M7 10v12" />
        <path d="M15 5.88 14 10h5.83a2 2 0 0 1 1.92 2.56l-2.33 8A2 2 0 0 1 17.5 22H4a2 2 0 0 1-2-2v-8a2 2 0 0 1 2-2h2.76a2 2 0 0 0 1.79-1.11L12 2a3.13 3.13 0 0 1 3 3.88Z" />
    </svg>
);

const ToolIcon = () => (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
        <path d="M14.7 6.3a1 1 0 000 1.4l1.6 1.6a1 1 0 001.4 0l3.77-3.77a6 6 0 01-7.94 7.94l-6.91 6.91a2.12 2.12 0 01-3-3l6.91-6.91a6 6 0 017.94-7.94l-3.76 3.76z" />
    </svg>
);

type ThinkingMode = 'off' | 'native';

export const ContextRing = ({ tokens, maxTokens }: { tokens: number; maxTokens: number }) => {
    const ratio = Math.min(tokens / maxTokens, 1);
    const r = 9;
    const circ = 2 * Math.PI * r;
    const offset = circ * (1 - ratio);
    const color = ratio > 0.8 ? 'var(--text-error, #e53e3e)' : ratio > 0.5 ? '#dd6b20' : 'var(--accent, #38a169)';
    const fmt = (n: number) => n >= 1000 ? `${(n / 1000).toFixed(1)}k` : String(n);

    return (
        <Box title={`~${fmt(tokens)} / ${fmt(maxTokens)} tokens (${(ratio * 100).toFixed(0)}%)`} cursor="default" flexShrink={0}>
            <svg width="22" height="22" viewBox="0 0 22 22">
                <circle cx="11" cy="11" r={r} fill="none" stroke="var(--border-primary)" strokeWidth="2.5" />
                <circle cx="11" cy="11" r={r} fill="none"
                    stroke={color} strokeWidth="2.5"
                    strokeDasharray={circ} strokeDashoffset={offset}
                    strokeLinecap="round"
                    transform="rotate(-90 11 11)"
                    style={{ transition: 'stroke-dashoffset 0.3s ease, stroke 0.3s ease' }}
                />
            </svg>
        </Box>
    );
};

const UserIcon = () => (
    <Box w="28px" h="28px" bg="purple.500" borderRadius="sm"
        display="flex" alignItems="center" justifyContent="center"
        color="var(--text-inverse)" fontWeight="bold" fontSize="xs" flexShrink={0}>
        U
    </Box>
);

const AssistantIcon = () => (
    <Box w="28px" h="28px" bg="var(--bg-brand-icon)" borderRadius="sm"
        display="flex" alignItems="center" justifyContent="center"
        color="var(--text-inverse)" fontWeight="bold" fontSize="xs" flexShrink={0}>
        AI
    </Box>
);

/* ─── ToolCallCard ───────────────────────────────────────────────── */

const ToolCallCard = ({ callMsg, resultMsg }: { callMsg: AgentMessage; resultMsg?: AgentMessage }) => {
    const [expanded, setExpanded] = useState(false);
    const pending = !resultMsg;
    let parsed: { tool?: string; args?: Record<string, unknown> } = {};
    try { parsed = JSON.parse(callMsg.content); } catch { /* use raw */ }
    const toolName = callMsg.name || parsed.tool || 'tool';
    const argsText = parsed.args ? JSON.stringify(parsed.args, null, 2) : callMsg.content;
    const resultText = resultMsg?.content || '';

    return (
        <Box
            borderRadius="md"
            border="1px solid" borderColor="var(--border-secondary)"
            overflow="hidden" fontSize="xs" w="100%"
        >
            <HStack px={3} py={1.5} gap={2} cursor="pointer"
                onClick={() => setExpanded(!expanded)}
                _hover={{ bg: 'var(--bg-hover)' }}>
                {pending ? (
                    <Spinner size="xs" color="var(--accent)" />
                ) : (
                    <Box color="var(--accent)"><ToolIcon /></Box>
                )}
                <Text color="var(--text-secondary)" flex={1} fontFamily="mono" fontSize="xs">
                    {toolName}
                </Text>
                {pending && (
                    <Text color="var(--text-muted)" fontSize="2xs" fontStyle="italic">running</Text>
                )}
                <Text color="var(--text-muted)" fontSize="2xs">{expanded ? '▼' : '▶'}</Text>
            </HStack>
            {expanded && (
                <Box px={3} py={2} borderTop="1px solid" borderColor="var(--border-primary)"
                    fontFamily="mono" fontSize="xs" color="var(--text-secondary)"
                    whiteSpace="pre-wrap" maxH="240px" overflowY="auto">
                    <Text fontSize="2xs" fontWeight="bold" color="var(--text-muted)" mb={1}>IN</Text>
                    <Box mb={2}>{argsText || '(none)'}</Box>
                    {resultMsg && (
                        <>
                            <Text fontSize="2xs" fontWeight="bold" color="var(--text-muted)" mb={1}>OUT</Text>
                            <Box>{resultText || '(empty)'}</Box>
                        </>
                    )}
                </Box>
            )}
        </Box>
    );
};

/* ─── ChatPanel ──────────────────────────────────────────────────── */

export type ChatMode = 'converse' | 'uber';

export interface ChatPanelProps {
    conversationId: string | null;
    onConversationCreated?: (id: string) => void;
    project?: string;
    /** When `project` is set, default chat agent comes from project definition (`refiner`); this overrides the fallback slug. */
    refinerAgent?: string;
    compact?: boolean;
    initialProvider?: string;
    initialAgent?: string;
    onProviderChange?: (v: string) => void;
    onAgentChange?: (v: string) => void;
    /** Chat mode: 'converse' (default) sends to /converse; 'uber' sends to /uber/converse which routes then converses. */
    mode?: ChatMode;
    /** Called when an uber `route` event arrives with the routed conversation. */
    onRoute?: (data: { conversation: string; is_new: boolean; title: string }) => void;
    /** Rendered between the messages area and the input area. */
    statusBar?: ReactNode;
    /** Externally disable the input (e.g. during routing). */
    disabled?: boolean;
    /** Called when a streaming response completes. */
    onResponseComplete?: () => void;
    /** Custom placeholder for the text input. */
    placeholder?: string;
    /** Initial thinking mode (from conversation metadata). */
    initialThinking?: boolean;
    /** Initial thinking mode string — takes precedence over initialThinking boolean. */
    initialThinkingMode?: ThinkingMode;
    /** Auto-send this message on mount (used for pending messages from navigation). */
    autoSendMessage?: string;
    /** Force a specific graph selection (e.g. "workflow:my-id"). Hides the graph dropdown when set. */
    initialGraph?: string;
    /** Ephemeral mode — don't create or persist conversations (for test/preview chat). */
    ephemeral?: boolean;
    /** Task id — conversations will be scoped under workspace/projects/<project>/<taskId>/. */
    taskId?: string;
    /** Extra context dict passed alongside each converse call (e.g. current workflow for the builder agent). */
    context?: Record<string, unknown>;
    /** Workflow graph SSE events from /converse when graph is ``workflow:…`` (node_start, audit_complete, …). */
    onGraphExecutionEvent?: (event: string, data: Record<string, unknown>) => void;
}

const ChatPanel = ({
    conversationId,
    onConversationCreated,
    project,
    refinerAgent,
    compact = false,
    initialProvider = 'auto',
    initialAgent,
    onProviderChange,
    onAgentChange,
    mode = 'converse',
    onRoute,
    statusBar,
    disabled: externalDisabled,
    onResponseComplete,
    placeholder:     customPlaceholder,
    initialThinking,
    initialThinkingMode,
    autoSendMessage,
    initialGraph,
    ephemeral = false,
    taskId,
    context,
    onGraphExecutionEvent,
}: ChatPanelProps) => {
    const fallbackAgent = project ? (refinerAgent ?? 'refiner') : 'default';
    const resolvedInitialAgent = initialAgent ?? fallbackAgent;

    const [messages, setMessages] = useState<AgentMessage[]>([]);
    const [input, setInput] = useState('');
    const [isLoading, setIsLoading] = useState(false);
    const [isWaitingForInput, setIsWaitingForInput] = useState(false);
    const [providers, setProviders] = useState<Provider[]>([]);
    const [modelEntries, setModelEntries] = useState<ModelEntry[]>([]);
    const [selectedProvider, setSelectedProvider] = useState(
        () => initialProvider || localStorage.getItem('acai.provider') || 'auto',
    );
    const [agents, setAgents] = useState<AgentDef[]>([]);
    const [selectedAgent, setSelectedAgent] = useState(
        () => initialAgent ?? localStorage.getItem('acai.agent') ?? fallbackAgent,
    );
    const [graphs, setGraphs] = useState<GraphDef[]>([]);
    const [selectedGraph, setSelectedGraph] = useState(
        () => initialGraph || localStorage.getItem('acai.graph') || 'converse',
    );
    const [contextStats, setContextStats] = useState<{ estimated_tokens: number; max_context: number } | null>(null);
    const [thinkingEnabled, setThinkingEnabled] = useState<boolean>(
        () => {
            if (initialThinkingMode) return initialThinkingMode === 'native';
            if (initialThinking !== undefined) return initialThinking !== false;
            const stored = localStorage.getItem('acai.thinking');
            return stored ? stored === 'native' : false;
        },
    );
    const thinkingMode: ThinkingMode = thinkingEnabled ? 'native' : 'off';

    const selectedProviderName = selectedProvider === 'auto' ? '' : selectedProvider.split(':')[0];
    const selectedModelSlug = selectedProvider.includes(':') ? selectedProvider.split(':')[1] : '';
    const currentProvider = providers.find(p =>
        selectedProvider === 'auto' ? p.active : p.name === selectedProviderName,
    );
    const canThink = currentProvider?.supports_thinking ?? false;

    interface RoutePending {
        conversation: string;
        is_new: boolean;
        title: string;
        message: string;
        countdown: number;
    }
    const [routePending, setRoutePending] = useState<RoutePending | null>(null);
    const routeTimerRef = useRef<ReturnType<typeof setInterval> | null>(null);
    const pendingMessageRef = useRef<string>('');

    const messagesEndRef = useRef<HTMLDivElement>(null);
    const textareaRef = useRef<HTMLTextAreaElement>(null);
    const shouldRestoreFocusRef = useRef(false);
    const activeTaskRef = useRef<string | null>(null);
    const eventSourceRef = useRef<EventSource | SSEStream | null>(null);
    const audioPlayerRef = useRef<AudioPlayer | null>(null);
    const [audioVolume, setAudioVolume] = useState(1.0);
    const convIdRef = useRef<string | null>(conversationId);
    // While a turn runs, a message is queued for after it (default) or
    // steered into it (or answers its question).
    const canSteer = isLoading && !!convIdRef.current && mode !== 'uber' && !ephemeral;
    // Messages waiting in the conversation's inbox (see /conversations/{id}/inbox).
    const [queued, setQueued] = useState<InboxItem[]>([]);
    const queuedRef = useRef<InboxItem[]>([]);
    queuedRef.current = queued;
    // The turn ended with messages queued: the stream carries one more turn.
    const awaitQueuedRef = useRef(false);
    const refreshInbox = useCallback(async (cid: string | null) => {
        if (!cid || ephemeral) { setQueued([]); return; }
        try {
            const r = await getInbox(cid);
            if (convIdRef.current === cid) setQueued(r.items || []);
        } catch { /* older server: no inbox */ }
    }, [ephemeral]);
    useEffect(() => { if (!conversationId) setQueued([]); }, [conversationId]);
    const justCreatedRef = useRef(false);

    const initialProviderRef = useRef(initialProvider);
    const initialAgentRef = useRef(resolvedInitialAgent);
    initialProviderRef.current = initialProvider;
    initialAgentRef.current = resolvedInitialAgent;

    useEffect(() => {
        getConfig().then(c => {
            const v = c.tts?.volume ?? 1.0;
            setAudioVolume(v);
        }).catch(() => {});
    }, []);

    useEffect(() => {
        if (initialGraph) setSelectedGraph(initialGraph);
    }, [initialGraph]);

    useEffect(() => {
        if (conversationId) return;
        const fb = project ? (refinerAgent ?? 'refiner') : 'default';
        const next = initialAgent ?? fb;
        initialAgentRef.current = next;
        setSelectedAgent(next);
    }, [conversationId, project, refinerAgent, initialAgent]);

    const onProviderChangeRef = useRef(onProviderChange);
    const onAgentChangeRef = useRef(onAgentChange);
    const onResponseCompleteRef = useRef(onResponseComplete);
    const onRouteRef = useRef(onRoute);
    const onConversationCreatedRef = useRef(onConversationCreated);
    const handleSendRef = useRef<(text?: string) => void>(undefined);
    onProviderChangeRef.current = onProviderChange;
    onAgentChangeRef.current = onAgentChange;
    onResponseCompleteRef.current = onResponseComplete;
    onRouteRef.current = onRoute;
    onConversationCreatedRef.current = onConversationCreated;
    const ephemeralRef = useRef(ephemeral);
    ephemeralRef.current = ephemeral;
    const contextRef = useRef(context);
    contextRef.current = context;
    const onGraphExecutionEventRef = useRef(onGraphExecutionEvent);
    onGraphExecutionEventRef.current = onGraphExecutionEvent;

    const { joinConversation, leaveConversation } = useAgentSocket();

    useEffect(() => {
        listProviders().then(setProviders).catch(() => {});
        fetchAllModels().then(setModelEntries).catch(() => {});
        listAgents().then(setAgents).catch(() => {});
        listGraphs().then(setGraphs).catch(() => {});
    }, []);

    const closeEventSource = useCallback(() => {
        const es = eventSourceRef.current;
        if (es) {
            eventSourceRef.current = null;
            es.onerror = null;
            es.close();
        }
    }, []);

    const stopAudio = useCallback(() => {
        if (audioPlayerRef.current) {
            audioPlayerRef.current.stop();
            audioPlayerRef.current = null;
        }
    }, []);

    const clearRouteTimer = useCallback(() => {
        if (routeTimerRef.current) {
            clearInterval(routeTimerRef.current);
            routeTimerRef.current = null;
        }
    }, []);

    const attachListeners = useCallback((es: EventSource | SSEStream) => {
        closeEventSource();
        eventSourceRef.current = es;

        const _handleConvSwitch = (newConvId: string) => {
            if (newConvId && newConvId !== convIdRef.current) {
                const prevId = convIdRef.current;
                convIdRef.current = newConvId;
                if (!ephemeralRef.current) {
                    joinConversation(newConvId);
                    if (prevId) leaveConversation(prevId);
                    justCreatedRef.current = true;
                    onConversationCreatedRef.current?.(newConvId);
                }
            }
        };

        es.addEventListener('meta', (e: MessageEvent) => {
            const data = JSON.parse(e.data);
            _handleConvSwitch(data.conversation);
        });

        const graphExecEvents = [
            'workflow_start', 'node_start', 'node_end', 'edge_traversed', 'workflow_end', 'audit_complete',
        ] as const;
        for (const evt of graphExecEvents) {
            es.addEventListener(evt, (e: MessageEvent) => {
                try {
                    const data = JSON.parse(e.data) as Record<string, unknown>;
                    if (evt === 'audit_complete' && typeof data.request_id === 'string') {
                        const auditId = data.request_id;
                        setMessages(prev => {
                            for (let i = prev.length - 1; i >= 0; i--) {
                                if (prev[i].role === 'user') break;
                                if (prev[i].role === 'assistant' && !prev[i].audit_id) {
                                    const copy = [...prev];
                                    copy[i] = { ...prev[i], audit_id: auditId };
                                    return copy;
                                }
                            }
                            return prev;
                        });
                    }
                    onGraphExecutionEventRef.current?.(evt, data);
                } catch {
                    onGraphExecutionEventRef.current?.(evt, {});
                }
            });
        }

        es.addEventListener('route', (e: MessageEvent) => {
            const data = JSON.parse(e.data);
            onRouteRef.current?.(data);
            setRoutePending({
                conversation: data.conversation,
                is_new: data.is_new,
                title: data.title || '',
                message: pendingMessageRef.current,
                countdown: 5,
            });
        });

        es.addEventListener('reasoning', (e: MessageEvent) => {
            const data = JSON.parse(e.data);
            setMessages(prev => {
                const copy = [...prev];
                const last = copy[copy.length - 1];
                if (last && last.isStreaming) {
                    copy[copy.length - 1] = {
                        ...last,
                        reasoning: (last.reasoning || '') + (data.token || ''),
                    };
                } else {
                    copy.push({ role: 'assistant', content: '', reasoning: data.token || '', isStreaming: true });
                }
                return copy;
            });
        });

        es.addEventListener('token', (e: MessageEvent) => {
            setIsWaitingForInput(false);
            const data = JSON.parse(e.data);
            setMessages(prev => {
                const copy = [...prev];
                const last = copy[copy.length - 1];
                if (last && last.isStreaming) {
                    copy[copy.length - 1] = { ...last, content: last.content + (data.token || '') };
                } else {
                    copy.push({ role: 'assistant', content: data.token || '', isStreaming: true });
                }
                return copy;
            });
        });

        es.addEventListener('tool_start', (e: MessageEvent) => {
            const data = JSON.parse(e.data);
            if (INTERACTION_TOOLS.has(data.tool_name)) return;
            setMessages(prev => {
                const copy = [...prev];
                const last = copy[copy.length - 1];
                if (last && last.isStreaming) {
                    copy[copy.length - 1] = { ...last, isStreaming: false };
                }
                copy.push({
                    role: 'tool_call' as const,
                    content: JSON.stringify({ tool: data.tool_name, args: data.args }, null, 2),
                    name: data.tool_name,
                });
                return copy;
            });
        });

        es.addEventListener('tool_end', (e: MessageEvent) => {
            const data = JSON.parse(e.data);
            if (INTERACTION_TOOLS.has(data.tool_name)) {
                // Add tool_result so the widget transitions to "answered" state
                setMessages(prev => [...prev, {
                    role: 'tool_result' as const,
                    content: data.result_preview || '',
                    name: data.tool_name,
                }]);
                setIsWaitingForInput(false);
                return;
            }
            setMessages(prev => [...prev, {
                role: 'tool_result' as const,
                content: data.result_preview || '(done)',
                name: data.tool_name,
            }]);
        });

        es.addEventListener('interaction', (e: MessageEvent) => {
            const data = JSON.parse(e.data);
            const el = data.ui_element;
            if (!el) return;
            setMessages(prev => {
                const copy = [...prev];
                const last = copy[copy.length - 1];
                if (last && last.isStreaming) {
                    copy[copy.length - 1] = { ...last, isStreaming: false };
                }
                copy.push({
                    role: 'tool_call' as const,
                    content: JSON.stringify({ tool: `interaction_${el.type === 'ask' ? 'ask_user' : el.type}`, args: el }, null, 2),
                    name: `interaction_${el.type === 'ask' ? 'ask_user' : el.type}`,
                    uiElements: [el],
                });
                return copy;
            });
        });

        es.addEventListener('waiting_for_input', () => {
            setIsWaitingForInput(true);
        });

        for (const [evt, phase] of [['curator_token', 'curator'], ['scribe_token', 'scribe']] as const) {
            es.addEventListener(evt, (e: MessageEvent) => {
                const data = JSON.parse(e.data);
                const token = data.token || '';
                setMessages(prev => {
                    const copy = [...prev];
                    const last = copy[copy.length - 1];
                    if (last && last.role === 'phase' && last.phase === phase && last.phaseStatus === 'streaming') {
                        copy[copy.length - 1] = { ...last, content: last.content + token };
                    } else {
                        if (last && last.isStreaming) {
                            copy[copy.length - 1] = { ...last, isStreaming: false };
                        }
                        copy.push({ role: 'phase' as const, content: token, phase, phaseStatus: 'streaming' });
                    }
                    return copy;
                });
            });
        }

        const phaseEvents = [
            'curator_start', 'curator_end',
            'curator_tool_start', 'curator_tool_end',
            'scribe_start', 'scribe_end',
            'scribe_tool_start', 'scribe_tool_end',
        ];
        for (const evt of phaseEvents) {
            es.addEventListener(evt, (e: MessageEvent) => {
                const data = JSON.parse(e.data);
                const [phase, ...rest] = evt.split('_');
                const status = rest.join('_');
                const content = status === 'tool_start'
                    ? `${data.tool_name}(${Object.keys(data.args || {}).join(', ')})`
                    : status === 'tool_end'
                        ? data.result_preview || '(done)'
                        : status === 'start'
                            ? `${data.agent || phase} starting...`
                            : data.document_count !== undefined
                                ? `Done — ${data.document_count} document${data.document_count !== 1 ? 's' : ''} selected`
                                : data.status || 'done';
                setMessages(prev => [...prev, {
                    role: 'phase' as const,
                    content,
                    phase,
                    phaseStatus: status,
                    name: data.tool_name,
                }]);
            });
        }

        es.addEventListener('print', (e: MessageEvent) => {
            const data = JSON.parse(e.data);
            setMessages(prev => {
                const copy = [...prev];
                const last = copy[copy.length - 1];
                if (last?.isStreaming) copy[copy.length - 1] = { ...last, isStreaming: false };
                copy.push({
                    role: 'print' as const,
                    content: data.text || '',
                    nodeLabel: data.label || 'Print',
                });
                return copy;
            });
        });

        es.addEventListener('audio', (e: MessageEvent) => {
            const chunk: AudioChunk = JSON.parse(e.data);
            if (!audioPlayerRef.current) {
                audioPlayerRef.current = new AudioPlayer(
                    (state: PlayerState) => {
                        setMessages(prev => {
                            const copy = [...prev];
                            const last = copy[copy.length - 1];
                            if (last && last.role === 'assistant') {
                                copy[copy.length - 1] = { ...last, audioState: state };
                            }
                            return copy;
                        });
                    },
                    (progress: AudioProgress) => {
                        setMessages(prev => {
                            const copy = [...prev];
                            const last = copy[copy.length - 1];
                            if (last && last.role === 'assistant') {
                                copy[copy.length - 1] = {
                                    ...last,
                                    audioProgress: progress.fraction,
                                    audioDuration: progress.total,
                                };
                            }
                            return copy;
                        });
                    },
                );
                audioPlayerRef.current.setVolume(audioVolume);
            }
            audioPlayerRef.current.enqueue(chunk);
            setMessages(prev => {
                const copy = [...prev];
                const last = copy[copy.length - 1];
                if (last && last.role === 'assistant') {
                    copy[copy.length - 1] = {
                        ...last,
                        audioChunks: (last.audioChunks || 0) + 1,
                        audioState: 'playing',
                    };
                }
                return copy;
            });
        });

        es.addEventListener('context_compressed', (e: MessageEvent) => {
            const data = JSON.parse(e.data);
            setMessages(prev => [...prev, {
                role: 'system' as const,
                content: `Context compressed: ${data.original_messages} messages summarized to ${data.compressed_messages} to stay within model limits.`,
            }]);
        });

        es.addEventListener('done', () => {
            setMessages(prev =>
                prev.map(m => m.isStreaming ? { ...m, isStreaming: false } : m),
            );
            if (queuedRef.current.length > 0) {
                // The server starts the queued turn on this same stream.
                awaitQueuedRef.current = true;
                onGraphExecutionEventRef.current?.('done', {});
                return;
            }
            activeTaskRef.current = null;
            setIsLoading(false);
            setIsWaitingForInput(false);
            onGraphExecutionEventRef.current?.('done', {});
            /* Defer close so a trailing ``audit_complete`` frame in the same chunk is still dispatched. */
            queueMicrotask(() => {
                closeEventSource();
                onResponseCompleteRef.current?.();
            });
        });

        es.addEventListener('queue_start', (e: MessageEvent) => {
            let data: { message?: string; ids?: string[] } = {};
            try { data = JSON.parse(e.data); } catch { /* keep defaults */ }
            awaitQueuedRef.current = false;
            const ids = new Set(data.ids || []);
            setQueued(prev => prev.filter(q => !ids.has(q.id)));
            setIsLoading(true);
            setMessages(prev => [
                ...prev.map(m => m.isStreaming ? { ...m, isStreaming: false } : m),
                { role: 'user', content: data.message || '' },
                { role: 'assistant', content: '', isStreaming: true },
            ]);
        });

        es.addEventListener('error', (e: MessageEvent) => {
            awaitQueuedRef.current = false;
            refreshInbox(convIdRef.current);
            let errorMsg = 'Stream error';
            let tracebackStr = '';
            let parsed: Record<string, unknown> = {};
            try {
                const data = JSON.parse(e.data);
                parsed = typeof data === 'object' && data !== null ? data as Record<string, unknown> : {};
                errorMsg = (parsed.message as string) || (parsed.error as string) || errorMsg;
                tracebackStr = (parsed.traceback as string) || '';
            } catch { /* raw error event from EventSource */ }
            const detail = tracebackStr
                ? `${errorMsg}\n\n\`\`\`\n${tracebackStr}\`\`\``
                : errorMsg;
            setMessages(prev => {
                const copy = [...prev];
                const last = copy[copy.length - 1];
                if (last && last.isStreaming) {
                    copy[copy.length - 1] = { ...last, isStreaming: false, error: detail };
                } else {
                    copy.push({ role: 'assistant', content: '', error: detail });
                }
                return copy;
            });
            activeTaskRef.current = null;
            setIsLoading(false);
            onGraphExecutionEventRef.current?.('error', parsed);
            closeEventSource();
        });

        es.onerror = (evt?: Event | string) => {
            if (awaitQueuedRef.current) {
                // No queued turn came (the messages were withdrawn or taken):
                // a quiet end, not an error.
                awaitQueuedRef.current = false;
                activeTaskRef.current = null;
                setIsLoading(false);
                closeEventSource();
                refreshInbox(convIdRef.current);
                onResponseCompleteRef.current?.();
                return;
            }
            refreshInbox(convIdRef.current);
            const reason = typeof evt === 'string' ? evt : 'Connection lost';
            onGraphExecutionEventRef.current?.('error', { message: reason });
            setMessages(prev => {
                const copy = [...prev];
                const last = copy[copy.length - 1];
                if (last && last.isStreaming) {
                    copy[copy.length - 1] = { ...last, content: last.content || '', isStreaming: false, error: reason };
                } else {
                    copy.push({ role: 'assistant', content: '', error: reason });
                }
                return copy;
            });
            activeTaskRef.current = null;
            setIsLoading(false);
            closeEventSource();
        };
    }, [closeEventSource, refreshInbox]);

    const openEventSource = useCallback((convId: string) => {
        attachListeners(new EventSource(`/api/agent/stream/${convId}`));
    }, [attachListeners]);

    useEffect(() => {
        return () => { closeEventSource(); stopAudio(); };
    }, [closeEventSource, stopAudio]);

    const autoSendRef = useRef(autoSendMessage);

    /** 👍/👎 on a reply: stored in the run's outcome.json (self-improvement signal). */
    const rateMessage = useCallback(async (index: number, auditId: string, rating: 1 | -1,
                                           previous?: number) => {
        const setRating = (value: number | undefined) => setMessages(prev => prev.map((m, j) =>
            j === index && m.audit_id === auditId ? { ...m, feedback: value } : m));
        setRating(rating);
        try {
            await sendFeedback(auditId, rating, convIdRef.current || undefined);
        } catch (err) {
            console.warn('feedback failed', err);
            setRating(previous);
        }
    }, []);

    const loadConversation = useCallback(async (convId: string, pending?: string, signal?: { cancelled: boolean }) => {
        stopAudio();
        let history: AgentMessage[] = [];
        try {
            const resp = await getHistory(convId);
            if (signal?.cancelled) return;
            if (pending) autoSendRef.current = undefined;
            history = resp.messages;
            refreshInbox(convId);

            if (resp.streaming) {
                const tid = resp.streaming.task_id;
                activeTaskRef.current = tid;
                setIsLoading(true);
                setMessages([
                    ...history,
                    { role: 'assistant', content: resp.streaming!.partial, isStreaming: true, taskId: tid },
                ]);
                openEventSource(convId);
                return;
            }
        } catch (err) {
            if (signal?.cancelled) return;
            const reason = err instanceof Error ? err.message : 'Failed to load conversation';
            setMessages([{ role: 'assistant', content: '', error: `Could not load history: ${reason}` }]);
            setIsLoading(false);
            return;
        }

        if (!pending) {
            setMessages(history);
            return;
        }

        setMessages([...history, { role: 'user', content: pending }]);
        setIsLoading(true);

        try {
            const think = initialThinkingMode ?? (initialThinking === false ? 'off' : 'native');
            const initProv = initialProviderRef.current;
            const initProvName = initProv === 'auto' ? '' : initProv.split(':')[0];
            const initModelSlug = initProv.includes(':') ? initProv.split(':')[1] : '';
            const r = await converse(pending, convId, project || '', '',
                initProvName || initProv, initialAgentRef.current,
                think === 'native' ? true : undefined, selectedGraph,
                ephemeral || undefined, taskId, contextRef.current,
                initModelSlug || undefined);
            if (signal?.cancelled) { r.stream.close(); return; }
            setMessages(prev => [...prev, { role: 'assistant', content: '', isStreaming: true }]);
            attachListeners(r.stream);
        } catch (err) {
            if (signal?.cancelled) return;
            const detail = err instanceof Error ? err.message : String(err);
            setMessages(prev => [...prev, { role: 'assistant', content: '', error: detail }]);
            setIsLoading(false);
        }
    }, [openEventSource, attachListeners, initialThinkingMode, initialThinking, project, taskId, refreshInbox]);

    const loadConversationRef = useRef(loadConversation);
    loadConversationRef.current = loadConversation;

    useEffect(() => {
        convIdRef.current = conversationId;

        if (justCreatedRef.current) {
            justCreatedRef.current = false;
            return;
        }

        const signal = { cancelled: false };

        setSelectedProvider(initialProviderRef.current);
        setSelectedAgent(initialAgentRef.current);
        setThinkingEnabled(initialThinkingMode ? initialThinkingMode === 'native' : initialThinking !== false);
        setMessages([]);
        setIsLoading(false);
        setRoutePending(null);
        clearRouteTimer();
        activeTaskRef.current = null;
        closeEventSource();

        if (!conversationId) {
            if (autoSendRef.current) {
                const pending = autoSendRef.current;
                autoSendRef.current = undefined;
                handleSendRef.current?.(pending);
            }
            return () => { signal.cancelled = true; };
        }

        loadConversationRef.current(conversationId, autoSendRef.current, signal);

        return () => { signal.cancelled = true; };
    }, [conversationId, closeEventSource, clearRouteTimer]);

    useEffect(() => {
        if (conversationId) joinConversation(conversationId);
        return () => {
            if (conversationId) leaveConversation(conversationId);
        };
    }, [conversationId, joinConversation, leaveConversation]);

    useEffect(() => {
        messagesEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }, [messages]);

    useEffect(() => {
        const chars = messages.reduce((sum, m) => sum + (m.content?.length || 0), 0);
        setContextStats(prev => ({
            estimated_tokens: Math.round(chars / 4),
            max_context: prev?.max_context || 128000,
        }));
    }, [messages]);

    useEffect(() => {
        if (conversationId) {
            getContextStats(conversationId).then(setContextStats).catch(() => {});
        }
    }, [conversationId]);

    useLayoutEffect(() => {
        if (shouldRestoreFocusRef.current && textareaRef.current && !isLoading && !externalDisabled) {
            const id = setTimeout(() => {
                textareaRef.current?.focus();
                shouldRestoreFocusRef.current = false;
            }, 50);
            return () => clearTimeout(id);
        }
    }, [input, isLoading, externalDisabled]);

    /* ── Actions ── */

    const handleProviderChangeInternal = useCallback((value: string) => {
        setSelectedProvider(value);
        localStorage.setItem('acai.provider', value);
        onProviderChangeRef.current?.(value);
    }, []);

    const handleAgentChangeInternal = useCallback((value: string) => {
        setSelectedAgent(value);
        localStorage.setItem('acai.agent', value);
        onAgentChangeRef.current?.(value);
    }, []);

    const startConverse = useCallback(async (text: string, targetConvId: string) => {
        setRoutePending(null);
        clearRouteTimer();

        const prevId = convIdRef.current;
        convIdRef.current = targetConvId;
        joinConversation(targetConvId);
        if (prevId && prevId !== targetConvId) leaveConversation(prevId);
        justCreatedRef.current = true;
        onConversationCreatedRef.current?.(targetConvId);

        setIsLoading(true);
        try {
            const provName = selectedProviderName || selectedProvider;
            const resp = await converse(text, targetConvId, project || '', '', provName, selectedAgent,
                thinkingMode === 'native' ? true : undefined, selectedGraph,
                ephemeral || undefined, taskId, contextRef.current,
                selectedModelSlug || undefined);
            setMessages(prev => [
                ...prev,
                { role: 'assistant', content: '', isStreaming: true },
            ]);
            attachListeners(resp.stream);
        } catch (err) {
            const detail = err instanceof Error ? err.message : String(err);
            setMessages(prev => [...prev, { role: 'assistant', content: '', error: detail }]);
            setIsLoading(false);
        }
    }, [project, selectedProvider, selectedProviderName, selectedModelSlug, selectedAgent, thinkingMode, joinConversation, leaveConversation, attachListeners, clearRouteTimer, ephemeral, taskId]);

    const acceptRoute = useCallback(() => {
        if (!routePending) return;
        startConverse(routePending.message, routePending.conversation);
    }, [routePending, startConverse]);

    const rejectRoute = useCallback(async () => {
        if (!routePending) return;
        const text = routePending.message;
        setRoutePending(null);
        clearRouteTimer();

        setIsLoading(true);
        try {
            const provName = selectedProviderName || selectedProvider;
            const resp = await converse(text, '', project || '', '', provName, selectedAgent,
                thinkingMode === 'native' ? true : undefined, selectedGraph,
                ephemeral || undefined, taskId, contextRef.current,
                selectedModelSlug || undefined);
            setMessages(prev => [
                ...prev,
                { role: 'assistant', content: '', isStreaming: true },
            ]);
            attachListeners(resp.stream);
        } catch (err) {
            const detail = err instanceof Error ? err.message : String(err);
            setMessages(prev => [...prev, { role: 'assistant', content: '', error: detail }]);
            setIsLoading(false);
        }
    }, [routePending, project, selectedProvider, selectedAgent, thinkingMode, attachListeners, clearRouteTimer, taskId]);

    useEffect(() => {
        if (!routePending) return;
        clearRouteTimer();
        routeTimerRef.current = setInterval(() => {
            setRoutePending(prev => {
                if (!prev) return null;
                if (prev.countdown <= 1) return { ...prev, countdown: 0 };
                return { ...prev, countdown: prev.countdown - 1 };
            });
        }, 1000);
        return clearRouteTimer;
    }, [routePending?.conversation, clearRouteTimer]);

    useEffect(() => {
        if (routePending && routePending.countdown <= 0) {
            acceptRoute();
        }
    }, [routePending?.countdown]);

    const handleResend = useCallback(async () => {
        const cid = convIdRef.current;
        if (!cid || isLoading) return;
        const lastUserMsg = [...messages].reverse().find(m => m.role === 'user');
        if (!lastUserMsg) return;

        const inflightResp = await checkInflight(cid).catch(() => ({ inflight: false }));
        if (inflightResp.inflight) return;

        setIsLoading(true);
        try {
            const provName = selectedProviderName || selectedProvider;
            const resp = await converse(lastUserMsg.content, cid, project || '', '', provName, selectedAgent,
                thinkingMode === 'native' ? true : undefined, selectedGraph,
                ephemeral || undefined, taskId, contextRef.current,
                selectedModelSlug || undefined);
            setMessages(prev => [
                ...prev,
                { role: 'assistant', content: '', isStreaming: true },
            ]);
            attachListeners(resp.stream);
        } catch (err) {
            const detail = err instanceof Error ? err.message : String(err);
            setMessages(prev => [...prev, { role: 'assistant', content: '', error: detail }]);
            setIsLoading(false);
        }
    }, [isLoading, messages, project, selectedProvider, selectedAgent, thinkingMode, attachListeners, taskId]);

    const handleSend = async (overrideText?: string, delivery: 'queue' | 'steer' = 'queue') => {
        const text = (overrideText ?? input).trim();
        if (!text || externalDisabled) return;
        if (isLoading) {
            // A turn is running: answer its question, queue the message for
            // after it (default), or steer it into the turn.
            if (!canSteer) return;
            if (!overrideText) {
                setInput('');
                if (textareaRef.current) textareaRef.current.style.height = 'auto';
            }
            if (isWaitingForInput) {
                await handleInteractionReply(text);
                return;
            }
            const cid = convIdRef.current || '';
            try {
                if (delivery === 'steer') {
                    await steerConversation(cid, text);
                    setMessages(prev => [...prev, { role: 'user', content: text }]);
                } else {
                    const r = await queueMessage(cid, text);
                    setQueued(prev => [...prev, { id: r.id, text, kind: 'queue' }]);
                }
            } catch (err) {
                // (the turn ended meanwhile): give the text back, nothing lost
                if (!overrideText) setInput(prev => prev ? prev : text);
                setMessages(prev => [...prev, { role: 'system' as const, content: `Could not ${delivery === 'steer' ? 'steer' : 'queue'}: ${(err as Error).message}` }]);
            }
            return;
        }

        if (!overrideText) {
            if (document.activeElement === textareaRef.current) {
                shouldRestoreFocusRef.current = true;
            }
            setInput('');
            if (textareaRef.current) textareaRef.current.style.height = 'auto';
        }

        setMessages(prev => [...prev, { role: 'user', content: text }]);
        setIsLoading(true);

        const prevConvId = convIdRef.current;

        try {
            if (mode === 'uber') {
                pendingMessageRef.current = text;
                const provName = selectedProviderName || selectedProvider;
                const resp = await uberConverse(text, prevConvId || '', selectedAgent, provName, selectedModelSlug || '');
                attachListeners(resp.stream);
            } else {
                const provName = selectedProviderName || selectedProvider;
                const resp = await converse(text, prevConvId || '', project || '', '', provName, selectedAgent,
                    thinkingMode === 'native' ? true : undefined, selectedGraph,
                    ephemeral || undefined, taskId, contextRef.current,
                    selectedModelSlug || undefined);
                convIdRef.current = resp.conversation;
                if (!ephemeral) {
                    joinConversation(resp.conversation);
                    const convChanged = resp.conversation !== (prevConvId || '');
                    if (convChanged) {
                        if (prevConvId) leaveConversation(prevConvId);
                        justCreatedRef.current = true;
                        onConversationCreated?.(resp.conversation);
                    }
                }
                setMessages(prev => [
                    ...prev,
                    { role: 'assistant', content: '', isStreaming: true },
                ]);
                attachListeners(resp.stream);
            }
        } catch (err) {
            const detail = err instanceof Error ? err.message : String(err);
            setMessages(prev => [...prev, { role: 'assistant', content: '', error: detail }]);
            setIsLoading(false);
        }
    };

    handleSendRef.current = handleSend;

    const handleInteractionReply = async (text: string) => {
        if (!text || !convIdRef.current) return;
        setMessages(prev => [...prev, { role: 'user', content: text }]);
        await submitInteractionInput(convIdRef.current, text);
    };

    const handleKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            // Ctrl/Cmd+Enter steers the running turn; Enter queues.
            handleSend(undefined, (e.ctrlKey || e.metaKey) ? 'steer' : 'queue');
        }
    };

    /** Send a queued message into the running turn now. */
    const steerNow = async (item: InboxItem) => {
        const cid = convIdRef.current;
        if (!cid) return;
        try {
            await steerQueued(cid, item.id);
            setQueued(prev => prev.filter(q => q.id !== item.id));
            setMessages(prev => [...prev, { role: 'user', content: item.text }]);
        } catch {
            refreshInbox(cid);  // already taken by the queued turn
        }
    };

    /** Withdraw a waiting message (its text goes back to the composer when empty). */
    const withdraw = async (item: InboxItem, thenSend = false) => {
        const cid = convIdRef.current;
        if (!cid) return;
        try {
            await withdrawQueued(cid, item.id);
        } catch {
            refreshInbox(cid);
            return;
        }
        setQueued(prev => prev.filter(q => q.id !== item.id));
        if (thenSend) handleSendRef.current?.(item.text);
        else setInput(prev => prev ? prev : item.text);
    };

    const handleChange = (e: React.ChangeEvent<HTMLTextAreaElement>) => {
        setInput(e.target.value);
        e.target.style.height = 'auto';
        e.target.style.height = Math.min(e.target.scrollHeight, compact ? 160 : 200) + 'px';
    };

    /* ── Render ── */

    const maxW = compact ? undefined : '48rem';
    const mx = compact ? undefined : 'auto';

    return (
        <Box flex={1} display="flex" flexDirection="column" overflow="hidden" h="100%">
            {/* Messages */}
            <Box flex={1} overflowY="auto" w="100%" minH={0}>
                {messages.length === 0 ? (
                    <VStack flex={1} justify="center" align="center"
                        p={compact ? 4 : 8} gap={compact ? 4 : 6}
                        minH={compact ? '200px' : '60vh'}>
                        {!compact && (
                            <Box w="64px" h="64px" bg="var(--bg-brand-icon)" borderRadius="xl"
                                display="flex" alignItems="center" justifyContent="center"
                                fontSize="2xl" color="var(--text-inverse)" fontWeight="bold">
                                AI
                            </Box>
                        )}
                        <Text fontSize={compact ? 'xs' : 'md'} color="var(--text-tertiary)" textAlign="center" maxW="md">
                            {compact
                                ? 'Chat with the agent about this project.'
                                : conversationId
                                    ? 'This conversation is empty. Send a message to start.'
                                    : 'Start a new conversation or pick one from the sidebar.'}
                        </Text>
                    </VStack>
                ) : (
                    <VStack gap={0} w="100%">
                        {messages.map((msg, i) => {
                            const isLastMsg = i === messages.length - 1;
                            const showResend = isLastMsg && msg.role === 'user' && !isLoading;

                            if (msg.role === 'tool_result') {
                                if (INTERACTION_TOOLS.has(msg.name || '')) return null;
                                const prev = messages.slice(0, i).reverse()
                                    .find(m => m.role === 'tool_call' && m.name === msg.name);
                                if (prev) return null;
                            }

                            const isSameTurnAsAssistant = (idx: number) => {
                                for (let j = idx - 1; j >= 0; j--) {
                                    const r = messages[j].role;
                                    if (r === 'tool_call' || r === 'tool_result') continue;
                                    return r === 'assistant';
                                }
                                return false;
                            };

                            const isToolContinuation = msg.role === 'assistant' && i > 0 &&
                                ['tool_call', 'tool_result'].includes(messages[i - 1]?.role);

                            if (msg.role === 'phase') {
                                const isStart = msg.phaseStatus === 'start';
                                const isEnd = msg.phaseStatus === 'end';
                                const isTool = msg.phaseStatus?.startsWith('tool');
                                const phaseName = msg.phase === 'curator' ? 'Curator' : msg.phase === 'scribe' ? 'Scribe' : msg.phase;
                                const color = msg.phase === 'curator' ? '#667eea' : '#e6a817';
                                const phaseEnded = messages.slice(i + 1).some(
                                    m => m.role === 'phase' && m.phase === msg.phase && m.phaseStatus === 'end',
                                );

                                if (isStart) {
                                    return (
                                        <Box key={i} w="100%" py={1.5} px={compact ? 3 : 4}>
                                            <HStack maxW={maxW} mx={mx} gap={2}>
                                                <Box w="6px" h="6px" borderRadius="full" bg={color} flexShrink={0} />
                                                {!phaseEnded && <Spinner size="xs" color={color} />}
                                                <Text fontSize="xs" fontWeight="semibold" color={color}>
                                                    {phaseName}
                                                </Text>
                                                <Text fontSize="xs" color="var(--text-muted)">{msg.content}</Text>
                                            </HStack>
                                        </Box>
                                    );
                                }

                                if (isTool) {
                                    const isToolEnd = msg.phaseStatus === 'tool_end';
                                    return (
                                        <Box key={i} w="100%" py={0.5} px={compact ? 3 : 4}>
                                            <HStack maxW={maxW} mx={mx} gap={2} pl="14px">
                                                <Box color={color}><ToolIcon /></Box>
                                                <Text fontSize="xs" color="var(--text-muted)" fontFamily="mono" flex={1} truncate>
                                                    {msg.content}
                                                </Text>
                                                {!isToolEnd && !phaseEnded && <Spinner size="xs" color={color} />}
                                            </HStack>
                                        </Box>
                                    );
                                }

                                if (isEnd) {
                                    return (
                                        <Box key={i} w="100%" py={1.5} px={compact ? 3 : 4}>
                                            <HStack maxW={maxW} mx={mx} gap={2}>
                                                <Box w="6px" h="6px" borderRadius="full" bg={color} flexShrink={0} />
                                                <Text fontSize="xs" fontWeight="semibold" color={color}>
                                                    {phaseName}
                                                </Text>
                                                <Text fontSize="xs" color="var(--text-muted)">{msg.content}</Text>
                                            </HStack>
                                        </Box>
                                    );
                                }

                                if (msg.phaseStatus === 'streaming') {
                                    return (
                                        <Box key={i} w="100%" py={1.5} px={compact ? 3 : 4}>
                                            <Box maxW={maxW} mx={mx}>
                                                <HStack gap={2} mb={1}>
                                                    <Box w="6px" h="6px" borderRadius="full" bg={color} flexShrink={0} />
                                                    {!phaseEnded && <Spinner size="xs" color={color} />}
                                                    <Text fontSize="xs" fontWeight="semibold" color={color}>
                                                        {phaseName}
                                                    </Text>
                                                </HStack>
                                                <Box pl="14px" fontSize="xs" color={color + 'cc'} lineHeight="1.5"
                                                     whiteSpace="pre-wrap" fontFamily="mono" maxH="120px" overflowY="auto">
                                                    {msg.content}
                                                </Box>
                                            </Box>
                                        </Box>
                                    );
                                }

                                return null;
                            }

                            if (msg.role === 'print') {
                                const isLong = msg.content.length > 300;
                                return (
                                    <Box key={i} w="100%" py={1.5} px={compact ? 3 : 4}>
                                        <Box maxW={maxW} mx={mx}
                                            borderRadius="md" overflow="hidden"
                                            border="1px solid" borderColor="var(--accent)"
                                            bg="color-mix(in srgb, var(--accent) 8%, transparent)">
                                            <HStack px={3} py={1.5} gap={2}
                                                borderBottom="1px solid" borderColor="color-mix(in srgb, var(--accent) 20%, transparent)">
                                                <Box w="6px" h="6px" borderRadius="sm" bg="var(--accent)" flexShrink={0} />
                                                <Text fontSize="xs" fontWeight="semibold" color="var(--accent)">
                                                    {msg.nodeLabel || 'Print'}
                                                </Text>
                                                <Text fontSize="xs" color="var(--text-muted)" ml="auto">
                                                    {msg.content.length > 1000
                                                        ? `${(msg.content.length / 1000).toFixed(1)}k chars`
                                                        : `${msg.content.length} chars`}
                                                </Text>
                                            </HStack>
                                            <Box px={3} py={2} fontSize="xs" lineHeight="1.5"
                                                whiteSpace="pre-wrap" wordBreak="break-word"
                                                fontFamily="mono" color="var(--text-secondary)"
                                                maxH={isLong ? '200px' : undefined} overflowY={isLong ? 'auto' : undefined}>
                                                {msg.content || '(empty)'}
                                            </Box>
                                        </Box>
                                    </Box>
                                );
                            }

                            if (msg.role === 'system') {
                                return (
                                    <Box key={i} w="100%" py={1.5} px={compact ? 3 : 4}>
                                        <Box maxW={maxW} mx={mx} px={3} py={2}
                                            borderRadius="md" fontSize="xs"
                                            bg="color-mix(in srgb, var(--accent) 6%, transparent)"
                                            border="1px solid" borderColor="color-mix(in srgb, var(--accent) 20%, transparent)"
                                            color="var(--text-muted)" textAlign="center">
                                            {msg.content}
                                        </Box>
                                    </Box>
                                );
                            }

                            if (msg.role === 'tool_call' && INTERACTION_TOOLS.has(msg.name || '')) {
                                let question = '';
                                let options: Array<{ id: string; label: string }> = [];
                                let elType: 'ask' | 'confirm' | 'notify' = 'ask';
                                let selectMode: 'single' | 'multiple' = 'single';
                                let allowFreeText = true;
                                try {
                                    const parsed = JSON.parse(msg.content);
                                    const args = parsed.args || {};
                                    if (msg.name === 'interaction_ask_user') {
                                        question = args.question || '';
                                        const raw = args.options || '[]';
                                        options = typeof raw === 'string' ? JSON.parse(raw) : raw;
                                        selectMode = args.select_mode === 'multiple' ? 'multiple' : 'single';
                                        allowFreeText = args.allow_free_text !== false;
                                    } else if (msg.name === 'interaction_confirm') {
                                        elType = 'confirm';
                                        question = args.message || '';
                                        options = Array.isArray(args.options) && args.options.length
                                            ? args.options
                                            : [
                                                { id: 'yes', label: args.confirm_label || 'Yes' },
                                                { id: 'no', label: args.deny_label || 'No' },
                                            ];
                                    } else if (msg.name === 'interaction_notify') {
                                        elType = 'notify';
                                        question = args.message || '';
                                    }
                                } catch { /* parse error — fall through */ }

                                if (elType === 'notify') {
                                    return (
                                        <Box key={i} w="100%" bg="var(--bg-card)" py={compact ? 2 : 3} px={compact ? 3 : 4}>
                                            <Box maxW={maxW} mx={mx} p={3} borderRadius="md"
                                                borderLeft="3px solid" borderColor="blue.400"
                                                bg="var(--bg-elevated)">
                                                <Text fontSize="sm" color="var(--text-secondary)">{question}</Text>
                                            </Box>
                                        </Box>
                                    );
                                }

                                const resultMsg = messages.slice(i + 1).find(m =>
                                    m.role === 'tool_result' && m.name === msg.name
                                );
                                const answered = !!resultMsg;
                                const userAnswer = resultMsg?.content || '';

                                return (
                                    <Box key={i} w="100%" bg="var(--bg-card)" py={compact ? 2 : 3} px={compact ? 3 : 4}>
                                        <Box maxW={maxW} mx={mx} p={3} borderRadius="lg"
                                            border="1px solid" borderColor="var(--border-secondary)"
                                            bg="var(--bg-elevated)">
                                            {question && (
                                                <Text fontSize="sm" fontWeight="medium" mb={2} color="var(--text-primary)">
                                                    {question}
                                                </Text>
                                            )}
                                            <VStack gap={1} align="stretch">
                                                {options.map(opt => {
                                                    const isSelected = answered && userAnswer.includes(opt.label);
                                                    return (
                                                        <Box key={opt.id}
                                                            as="button"
                                                            textAlign="left"
                                                            px={3} py={1.5}
                                                            borderRadius="md"
                                                            cursor={answered ? 'default' : 'pointer'}
                                                            color={isSelected ? 'var(--accent)' : 'var(--text-secondary)'}
                                                            fontWeight={isSelected ? 'semibold' : 'normal'}
                                                            bg={isSelected ? 'var(--bg-hover)' : 'transparent'}
                                                            opacity={answered && !isSelected ? 0.5 : 1}
                                                            _hover={!answered ? { bg: 'var(--bg-hover)', color: 'var(--accent)' } : {}}
                                                            onClick={() => {
                                                                if (answered) return;
                                                                if (isLoading) handleInteractionReply(opt.label);
                                                                else handleSend(opt.label);
                                                            }}
                                                            fontSize="sm">
                                                            <HStack gap={2}>
                                                                <Text color="var(--accent)" fontSize="xs">
                                                                    {answered
                                                                        ? (isSelected ? (selectMode === 'multiple' ? '☑' : '◉') : (selectMode === 'multiple' ? '☐' : '○'))
                                                                        : (selectMode === 'multiple' ? '☐' : '○')}
                                                                </Text>
                                                                <Text>{opt.label}</Text>
                                                            </HStack>
                                                        </Box>
                                                    );
                                                })}
                                                {allowFreeText && (
                                                    <Box px={3} py={1.5}>
                                                        <HStack gap={2} align="flex-start">
                                                            <Text color="var(--accent)" fontSize="xs" mt="6px">
                                                                {selectMode === 'multiple' ? '☐' : '○'}
                                                            </Text>
                                                            {!answered ? (
                                                                <HStack gap={2} flex={1}>
                                                                    <Textarea
                                                                        placeholder="Other..."
                                                                        size="sm"
                                                                        rows={1}
                                                                        flex={1}
                                                                        borderRadius="md"
                                                                        bg="var(--bg-page)"
                                                                        borderColor="var(--border-secondary)"
                                                                        _focus={{ borderColor: 'var(--accent)' }}
                                                                        onKeyDown={(e) => {
                                                                            if (e.key === 'Enter' && !e.shiftKey) {
                                                                                e.preventDefault();
                                                                                const val = (e.target as HTMLTextAreaElement).value.trim();
                                                                                if (!val) return;
                                                                                if (isLoading) handleInteractionReply(val);
                                                                                else handleSend(val);
                                                                            }
                                                                        }}
                                                                    />
                                                                    <IconButton
                                                                        aria-label="Send"
                                                                        size="sm"
                                                                        borderRadius="md"
                                                                        colorScheme="green"
                                                                        onClick={(e) => {
                                                                            const textarea = (e.currentTarget as HTMLElement)
                                                                                .parentElement?.querySelector('textarea');
                                                                            const val = textarea?.value.trim();
                                                                            if (!val) return;
                                                                            if (isLoading) handleInteractionReply(val);
                                                                            else handleSend(val);
                                                                        }}>
                                                                        <SendIcon size={16} />
                                                                    </IconButton>
                                                                </HStack>
                                                            ) : (
                                                                !options.some(o => userAnswer.includes(o.label)) && (
                                                                    <Text fontSize="sm" color="var(--accent)" fontWeight="semibold">
                                                                        {userAnswer}
                                                                    </Text>
                                                                )
                                                            )}
                                                        </HStack>
                                                    </Box>
                                                )}
                                            </VStack>
                                        </Box>
                                    </Box>
                                );
                            }

                            if (msg.role === 'tool_call') {
                                const result = messages.slice(i + 1)
                                    .find(m => m.role === 'tool_result' && m.name === msg.name);
                                const showBadge = !isSameTurnAsAssistant(i);
                                return (
                                    <Box key={i} w="100%" bg="var(--bg-card)" py={compact ? 2 : 3} px={compact ? 3 : 4}>
                                        <HStack maxW={maxW} mx={mx} align="flex-start" gap={compact ? 2 : 4}>
                                            {showBadge ? <AssistantIcon /> : <Box w="28px" flexShrink={0} />}
                                            <VStack align="flex-start" flex={1} gap={1}>
                                                {showBadge && (
                                                    <Text fontWeight="semibold" fontSize={compact ? 'xs' : 'sm'} color="var(--text-assistant-label)">
                                                        Agent
                                                    </Text>
                                                )}
                                                <ToolCallCard callMsg={msg} resultMsg={result} />
                                            </VStack>
                                        </HStack>
                                    </Box>
                                );
                            }

                            if (isToolContinuation) {
                                return (
                                    <Box key={i} w="100%" bg="var(--bg-card)"
                                        py={compact ? 3 : 6} px={compact ? 3 : 4}>
                                        <HStack maxW={maxW} mx={mx} align="flex-start" gap={compact ? 2 : 4}>
                                            <Box w="28px" flexShrink={0} />
                                            <VStack align="flex-start" flex={1} gap={1}>
                                                <Markdown content={msg.content} fontSize={compact ? 'sm' : 'md'} />
                                                {msg.isStreaming && (
                                                    <Box as="span" display="inline-block" w="2px" h="1em"
                                                        bg="var(--cursor-blink)" ml={0.5}
                                                        animation="blink 1s step-start infinite" />
                                                )}
                                            </VStack>
                                        </HStack>
                                    </Box>
                                );
                            }

                            return (
                                <Box key={i} w="100%"
                                    bg={msg.role === 'user' ? 'transparent' : 'var(--bg-card)'}
                                    py={compact ? 3 : 6} px={compact ? 3 : 4}>
                                    <HStack maxW={maxW} mx={mx} align="flex-start" gap={compact ? 2 : 4}>
                                        {msg.role === 'user' ? <UserIcon /> : <AssistantIcon />}
                                        <VStack align="flex-start" flex={1} gap={1}>
                                            <Text fontWeight="semibold" fontSize={compact ? 'xs' : 'sm'}
                                                color={msg.role === 'user' ? 'var(--text-user-label)' : 'var(--text-assistant-label)'}>
                                                {msg.role === 'user' ? 'You' : 'Agent'}
                                            </Text>
                                            {msg.role === 'assistant' && msg.reasoning && (
                                                <ReasoningBlock content={msg.reasoning} />
                                            )}
                                            <Markdown content={msg.content} fontSize={compact ? 'sm' : 'md'} />
                                            {msg.isStreaming && !msg.content && msg.reasoning && (
                                                <Text fontSize="xs" color="var(--text-muted)" fontStyle="italic">
                                                    Thinking...
                                                </Text>
                                            )}
                                            {msg.isStreaming && (
                                                <Box as="span" display="inline-block" w="2px" h="1em"
                                                    bg="var(--cursor-blink)" ml={0.5}
                                                    animation="blink 1s step-start infinite" />
                                            )}
                                            {msg.audioChunks && msg.audioChunks > 0 && (
                                                <HStack gap={1} mt={1} px={2} py={1}
                                                    bg="var(--bg-elevated)" borderRadius="md"
                                                    border="1px solid" borderColor="var(--border-secondary)"
                                                    display="inline-flex" w="auto" align="center">
                                                    {/* Play / Pause */}
                                                    <Box as="button" p={0.5} cursor="pointer"
                                                        color={msg.audioState === 'playing' ? 'var(--accent)' : 'var(--text-muted)'}
                                                        _hover={{ color: 'var(--accent)' }}
                                                        onClick={() => {
                                                            const p = audioPlayerRef.current;
                                                            if (!p) return;
                                                            if (p.currentState === 'playing') p.pause();
                                                            else if (p.currentState === 'paused') p.resume();
                                                        }}
                                                        title={msg.audioState === 'playing' ? 'Pause' : 'Play'}>
                                                        {msg.audioState === 'playing' ? (
                                                            <svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor">
                                                                <path d="M6 19h4V5H6v14zm8-14v14h4V5h-4z"/>
                                                            </svg>
                                                        ) : (
                                                            <svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor">
                                                                <path d="M8 5v14l11-7z"/>
                                                            </svg>
                                                        )}
                                                    </Box>
                                                    {/* Stop */}
                                                    <Box as="button" p={0.5} cursor="pointer"
                                                        color="var(--text-muted)"
                                                        _hover={{ color: 'var(--error)' }}
                                                        onClick={() => {
                                                            if (audioPlayerRef.current) {
                                                                audioPlayerRef.current.stop();
                                                                audioPlayerRef.current = null;
                                                            }
                                                        }}
                                                        title="Stop">
                                                        <svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor">
                                                            <path d="M6 6h12v12H6z"/>
                                                        </svg>
                                                    </Box>
                                                    {/* Equalizer bars */}
                                                    {msg.audioState === 'playing' && (
                                                        <HStack gap="2px" align="center" h="14px" mx={0.5}>
                                                            {[0, 1, 2, 3].map(j => (
                                                                <Box key={j} w="2px" bg="var(--accent)" borderRadius="full"
                                                                    animation={`audioBar 0.8s ease-in-out ${j * 0.15}s infinite alternate`}
                                                                    h="4px" />
                                                            ))}
                                                        </HStack>
                                                    )}
                                                    {/* Volume */}
                                                    <Box as="button" p={0.5} cursor="pointer"
                                                        color="var(--text-muted)"
                                                        _hover={{ color: 'var(--accent)' }}
                                                        onClick={() => {
                                                            const p = audioPlayerRef.current;
                                                            if (!p) return;
                                                            const next = p.volume > 0 ? 0 : 1;
                                                            p.setVolume(next);
                                                            setAudioVolume(next);
                                                        }}
                                                        title={audioVolume > 0 ? 'Mute' : 'Unmute'}>
                                                        <svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor">
                                                            {audioVolume > 0 ? (
                                                                <path d="M3 9v6h4l5 5V4L7 9H3zm13.5 3c0-1.77-1.02-3.29-2.5-4.03v8.05c1.48-.73 2.5-2.25 2.5-4.02z"/>
                                                            ) : (
                                                                <path d="M16.5 12c0-1.77-1.02-3.29-2.5-4.03v2.21l2.45 2.45c.03-.2.05-.41.05-.63zm2.5 0c0 .94-.2 1.82-.54 2.64l1.51 1.51C20.63 14.91 21 13.5 21 12c0-4.28-2.99-7.86-7-8.77v2.06c2.89.86 5 3.54 5 6.71zM4.27 3L3 4.27 7.73 9H3v6h4l5 5v-6.73l4.25 4.25c-.67.52-1.42.93-2.25 1.18v2.06c1.38-.31 2.63-.95 3.69-1.81L19.73 21 21 19.73l-9-9L4.27 3zM12 4L9.91 6.09 12 8.18V4z"/>
                                                            )}
                                                        </svg>
                                                    </Box>
                                                    <input type="range" min={0} max={1} step={0.05}
                                                        value={audioVolume}
                                                        onChange={e => {
                                                            const v = parseFloat(e.target.value);
                                                            setAudioVolume(v);
                                                            audioPlayerRef.current?.setVolume(v);
                                                        }}
                                                        style={{ width: 50, height: 14, accentColor: 'var(--accent)', cursor: 'pointer' }}
                                                        title={`Volume: ${Math.round(audioVolume * 100)}%`}
                                                    />
                                                    {/* Progress bar */}
                                                    <Box w="60px" h="4px" bg="var(--border-primary)" borderRadius="full"
                                                        overflow="hidden" flexShrink={0}>
                                                        <Box h="100%" bg="var(--accent)" borderRadius="full"
                                                            transition="width 0.2s linear"
                                                            style={{ width: `${Math.round((msg.audioProgress ?? 0) * 100)}%` }} />
                                                    </Box>
                                                    <Text fontSize="2xs" color="var(--text-muted)" whiteSpace="nowrap" minW="32px">
                                                        {(() => {
                                                            const dur = msg.audioDuration ?? 0;
                                                            const elapsed = dur * (msg.audioProgress ?? 0);
                                                            const fmt = (s: number) => {
                                                                const m = Math.floor(s / 60);
                                                                const sec = Math.floor(s % 60);
                                                                return `${m}:${sec.toString().padStart(2, '0')}`;
                                                            };
                                                            if (dur <= 0) return msg.audioState === 'paused' ? 'Paused' : '';
                                                            return `${fmt(elapsed)}/${fmt(dur)}`;
                                                        })()}
                                                    </Text>
                                                </HStack>
                                            )}
                                            {msg.error && (
                                                <Box mt={1} p={2} bg="red.900/20" borderLeft="3px solid" borderColor="red.400" borderRadius="md">
                                                    <Text fontSize="xs" color="red.300" fontWeight="semibold">
                                                        Failed: {msg.error}
                                                    </Text>
                                                </Box>
                                            )}
                                            {msg.role === 'assistant' && msg.audit_id && !msg.isStreaming && !msg.error && (
                                                <HStack gap={0} mt={1}>
                                                    {([1, -1] as const).map(r => (
                                                        <IconButton key={r}
                                                            aria-label={r === 1 ? 'Good reply' : 'Bad reply'}
                                                            title={r === 1 ? 'Good reply' : 'Bad reply'}
                                                            onClick={() => rateMessage(i, msg.audit_id!, r, msg.feedback)}
                                                            variant="ghost" size="xs"
                                                            color={msg.feedback === r
                                                                ? (r === 1 ? 'var(--accent)' : 'red.400')
                                                                : 'var(--text-muted)'}
                                                            _hover={{ color: 'var(--accent)', bg: 'var(--bg-hover)' }}>
                                                            <ThumbIcon down={r === -1} />
                                                        </IconButton>
                                                    ))}
                                                </HStack>
                                            )}
                                            {showResend && (
                                                <IconButton
                                                    aria-label="Resend message"
                                                    onClick={handleResend}
                                                    variant="ghost" size="xs"
                                                    color="var(--text-muted)"
                                                    _hover={{ color: 'var(--accent)', bg: 'var(--bg-hover)' }}
                                                    mt={1}>
                                                    <ResendIcon />
                                                </IconButton>
                                            )}
                                        </VStack>
                                    </HStack>
                                </Box>
                            );
                        })}
                        {isLoading && !isWaitingForInput && !messages.some(m => m.isStreaming) && (
                            <Box w="100%" bg="var(--bg-card)" py={compact ? 3 : 6} px={compact ? 3 : 4}>
                                <HStack maxW={maxW} mx={mx} align="flex-start" gap={compact ? 2 : 4}>
                                    <AssistantIcon />
                                    <HStack gap={2}>
                                        <Spinner size="sm" color="var(--text-assistant-label)" />
                                        <Text fontSize="sm" color="var(--text-tertiary)">Thinking...</Text>
                                    </HStack>
                                </HStack>
                            </Box>
                        )}
                        <div ref={messagesEndRef} />
                    </VStack>
                )}
            </Box>

            {statusBar}

            {routePending && (
                <Box w="100%" bg="rgba(102,126,234,0.08)" py={2} px={4}
                    borderTop="1px solid" borderColor="var(--border-secondary)">
                    <HStack maxW={maxW} mx={mx} gap={3} justify="space-between" flexWrap="wrap">
                        <HStack gap={2} flex={1} minW={0}>
                            <Box w="8px" h="8px" borderRadius="full"
                                bg="linear-gradient(135deg, #667eea, #764ba2)" flexShrink={0} />
                            <Text fontSize="xs" color="var(--text-secondary)" isTruncated>
                                {routePending.is_new
                                    ? `New conversation: "${routePending.title || 'Untitled'}"`
                                    : `Continue in "${routePending.title || 'Untitled'}"`}
                            </Text>
                        </HStack>
                        <HStack gap={2} flexShrink={0}>
                            <Box as="button" onClick={acceptRoute}
                                position="relative" overflow="hidden"
                                px={3} py={1} borderRadius="md" fontSize="xs" fontWeight="semibold"
                                color="white" cursor="pointer" _hover={{ opacity: 0.9 }}>
                                <Box position="absolute" inset={0} bg="var(--accent)" opacity={0.3} borderRadius="md" />
                                <Box position="absolute" top={0} left={0} bottom={0} borderRadius="md"
                                    bg="var(--accent)"
                                    style={{
                                        width: `${(routePending.countdown / 5) * 100}%`,
                                        transition: 'width 1s linear',
                                    }} />
                                <Text as="span" position="relative" zIndex={1}>
                                    Continue
                                </Text>
                            </Box>
                            <Box as="button" onClick={rejectRoute}
                                px={3} py={1} borderRadius="md" fontSize="xs" fontWeight="semibold"
                                bg="var(--bg-card)" color="var(--text-secondary)" cursor="pointer"
                                border="1px solid" borderColor="var(--border-secondary)"
                                _hover={{ bg: 'var(--bg-hover)' }}>
                                New Chat
                            </Box>
                        </HStack>
                    </HStack>
                </Box>
            )}

            {/* Input */}
            <Box w="100%" bg="var(--bg-page)" borderTop="1px solid" borderColor="var(--border-primary)"
                pt={2} pb={compact ? 2 : 4} px={compact ? 3 : 4}>
                <HStack maxW={maxW} mx={mx} mb={compact ? 1.5 : 2} justify="flex-start" gap={3}>
                    <NativeSelect.Root size="xs" w="auto">
                        <NativeSelect.Field
                            value={selectedAgent}
                            onChange={e => handleAgentChangeInternal(e.target.value)}
                            bg="var(--bg-input)" color="var(--text-tertiary)"
                            borderColor="var(--border-input)"
                            fontSize="xs" px={2} h={compact ? '24px' : '26px'} borderRadius="md">
                            {agents.map(a => (
                                <option key={a.name} value={a.name} style={{ background: 'var(--option-bg)' }}>
                                    {a.avatar ? `${a.avatar} ${a.name}` : a.name}
                                </option>
                            ))}
                        </NativeSelect.Field>
                    </NativeSelect.Root>
                    <NativeSelect.Root size="xs" w="auto">
                        <NativeSelect.Field
                            value={selectedProvider}
                            onChange={e => handleProviderChangeInternal(e.target.value)}
                            bg="var(--bg-input)" color="var(--text-tertiary)"
                            borderColor="var(--border-input)"
                            fontSize="xs" px={2} h={compact ? '24px' : '26px'} borderRadius="md">
                            <option value="auto" style={{ background: 'var(--option-bg)' }}>Auto</option>
                            {modelEntries.length > 0
                                ? modelEntries.map(m => (
                                    <option key={`${m.provider}:${m.slug}`} value={`${m.provider}:${m.slug}`}
                                        style={{ background: 'var(--option-bg)' }}>
                                        {m.provider} - {m.name || m.slug}
                                    </option>
                                ))
                                : providers.map(p => (
                                    <option key={p.name} value={p.name} style={{ background: 'var(--option-bg)' }}>
                                        {p.name}
                                    </option>
                                ))
                            }
                        </NativeSelect.Field>
                    </NativeSelect.Root>
                    {canThink && (
                        <Button
                            size="xs"
                            variant="ghost"
                            h={compact ? '24px' : '26px'}
                            px={2}
                            fontSize="xs"
                            borderRadius="md"
                            border="1px solid"
                            borderColor={thinkingEnabled ? 'var(--accent)' : 'var(--border-input)'}
                            color={thinkingEnabled ? 'var(--accent)' : 'var(--text-tertiary)'}
                            bg={thinkingEnabled ? 'color-mix(in srgb, var(--accent) 10%, transparent)' : 'var(--bg-input)'}
                            _hover={{ borderColor: 'var(--accent)', color: 'var(--accent)' }}
                            onClick={() => {
                                const next = !thinkingEnabled;
                                setThinkingEnabled(next);
                                localStorage.setItem('acai.thinking', next ? 'native' : 'off');
                            }}
                        >
                            Think{thinkingEnabled ? ': On' : ': Off'}
                        </Button>
                    )}
                    {graphs.length > 1 && !initialGraph && (
                        <NativeSelect.Root size="xs" w="auto">
                            <NativeSelect.Field
                                value={selectedGraph}
                                onChange={e => { const v = e.target.value; setSelectedGraph(v); localStorage.setItem('acai.graph', v); }}
                                bg="var(--bg-input)"
                                color={selectedGraph === 'converse' ? 'var(--text-tertiary)' : 'var(--accent)'}
                                borderColor="var(--border-input)"
                                fontSize="xs" px={2} h={compact ? '24px' : '26px'} borderRadius="md"
                                title={graphs.find(g => g.kind === selectedGraph)?.description || ''}>
                                {graphs.map(g => (
                                    <option key={g.kind} value={g.kind} style={{ background: 'var(--option-bg)' }}>
                                        {g.label}
                                    </option>
                                ))}
                            </NativeSelect.Field>
                        </NativeSelect.Root>
                    )}
                    {contextStats && convIdRef.current && (
                        <ContextRing tokens={contextStats.estimated_tokens} maxTokens={contextStats.max_context} />
                    )}
                </HStack>
                {queued.length > 0 && (
                    <VStack maxW={maxW} mx={mx} gap={1} align="stretch" mb={2} data-testid="inbox-strip">
                        {queued.map(item => (
                            <HStack key={item.id} gap={2} px={3} py={1.5} borderRadius="md"
                                bg="var(--bg-card)" border="1px dashed" borderColor="var(--border-secondary)">
                                <Text fontSize="2xs" fontWeight="semibold" textTransform="uppercase" letterSpacing="wide"
                                    color={item.kind === 'steer' ? 'var(--accent)' : 'var(--text-tertiary)'}
                                    title={item.kind === 'steer'
                                        ? 'Goes into the running turn at its next tool round'
                                        : (isLoading ? 'Sent as the next turn once this one ends' : 'Left from an interrupted turn: not sent yet')}>
                                    {item.kind === 'steer' ? 'steering' : (isLoading ? 'queued' : 'not sent')}
                                </Text>
                                <Text fontSize="sm" color="var(--text-secondary)" flex={1} truncate title={item.text}>
                                    {item.text}
                                </Text>
                                {isLoading && item.kind === 'queue' && (
                                    <Button size="2xs" variant="outline" onClick={() => steerNow(item)}
                                        title="Send it into the running turn now (taken at its next tool round)">
                                        Steer now
                                    </Button>
                                )}
                                {!isLoading && (
                                    <Button size="2xs" variant="outline" onClick={() => withdraw(item, true)}
                                        title="Send it now as a new turn">
                                        Send
                                    </Button>
                                )}
                                <Button size="2xs" variant="ghost" onClick={() => withdraw(item)}
                                    aria-label="Withdraw" title="Withdraw (back to the composer)">
                                    ✕
                                </Button>
                            </HStack>
                        ))}
                    </VStack>
                )}
                <HStack maxW={maxW} mx={mx} gap={2} align="flex-end">
                    {compact ? (
                        <>
                            <Textarea
                                ref={textareaRef}
                                value={input}
                                onChange={handleChange}
                                onKeyDown={handleKeyDown}
                                placeholder={canSteer ? 'Queue for after this turn… (Ctrl+Enter steers)' : (customPlaceholder || "Ask or instruct...")}
                                disabled={(isLoading && !canSteer) || externalDisabled}
                                rows={1} resize="none"
                                bg="var(--bg-card)" border="1px solid" borderColor="var(--border-secondary)"
                                _focus={{ borderColor: 'var(--accent)', boxShadow: 'none' }}
                                py={2} px={3} fontSize="sm" maxH="120px"
                                overflow="auto" flex={1}
                                color="var(--text-primary)" _placeholder={{ color: 'var(--text-muted)' }}
                                borderRadius="lg"
                            />
                            {canSteer && !isWaitingForInput && (
                                <Button size="sm" variant="outline" borderRadius="lg" type="button" tabIndex={-1}
                                    disabled={!input.trim()}
                                    title="Steer: send into the running turn now (Ctrl+Enter)"
                                    onMouseDown={(e) => { e.preventDefault(); handleSend(undefined, 'steer'); }}>
                                    Steer
                                </Button>
                            )}
                            <IconButton
                                aria-label="Send"
                                onMouseDown={(e) => { e.preventDefault(); handleSend(); }}
                                disabled={(isLoading && !canSteer) || externalDisabled || !input.trim()}
                                colorScheme="green" size="sm" borderRadius="lg"
                                type="button" tabIndex={-1}>
                                <SendIcon size={18} />
                            </IconButton>
                        </>
                    ) : (
                        <>
                            <HStack
                                flex={1} bg="var(--bg-card)" borderRadius="xl"
                                border="1px solid" borderColor="var(--border-secondary)"
                                _focusWithin={{ borderColor: 'var(--accent)', boxShadow: '0 0 0 1px var(--accent)' }}
                                align="flex-end" px={3}>
                                <Textarea
                                    ref={textareaRef}
                                    value={input}
                                    onChange={handleChange}
                                    onKeyDown={handleKeyDown}
                                    placeholder={canSteer ? 'Queue a message for after this turn… (Steer or Ctrl+Enter sends it into the turn)' : (customPlaceholder || "Describe what you want to build...")}
                                    disabled={(isLoading && !canSteer) || externalDisabled}
                                    rows={1} resize="none"
                                    border="none"
                                    _focus={{ outline: 'none', boxShadow: 'none' }}
                                    py={3} px={2} fontSize="md" maxH="200px"
                                    overflow="auto" bg="transparent" flex={1}
                                    color="var(--text-primary)" _placeholder={{ color: 'var(--text-muted)' }}
                                />
                            </HStack>
                            {canSteer && !isWaitingForInput && (
                                <Button variant="outline" size="lg" borderRadius="xl" h="50px" flexShrink={0}
                                    type="button" tabIndex={-1} disabled={!input.trim()}
                                    title="Steer: send into the running turn now, taken at its next tool round (Ctrl+Enter)"
                                    onMouseDown={(e) => { e.preventDefault(); handleSend(undefined, 'steer'); }}>
                                    Steer
                                </Button>
                            )}
                            <IconButton
                                aria-label="Send message"
                                title={canSteer ? 'Queue: sent as the next turn once this one ends (Enter)' : undefined}
                                onMouseDown={(e) => { e.preventDefault(); handleSend(); }}
                                disabled={(isLoading && !canSteer) || externalDisabled || !input.trim()}
                                colorScheme="green" size="lg" borderRadius="xl"
                                h="50px" w="50px" flexShrink={0}
                                type="button" tabIndex={-1}>
                                <SendIcon />
                            </IconButton>
                            {isLoading && convIdRef.current && mode !== 'uber' && (
                                <IconButton
                                    aria-label="Stop"
                                    title="Stop the running turn"
                                    onMouseDown={(e) => { e.preventDefault(); cancelConversationRun(convIdRef.current || '').catch(() => {}); }}
                                    variant="outline" size="lg" borderRadius="xl"
                                    h="50px" w="50px" flexShrink={0}
                                    type="button" tabIndex={-1}>
                                    <Box w="14px" h="14px" bg="var(--text-secondary)" borderRadius="2px" />
                                </IconButton>
                            )}
                        </>
                    )}
                </HStack>
            </Box>
        </Box>
    );
};

export default ChatPanel;
