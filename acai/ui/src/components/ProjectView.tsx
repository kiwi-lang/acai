import { useState, useEffect, useCallback } from 'react';
import { createPortal } from 'react-dom';
import { useParams, useNavigate, useSearchParams } from 'react-router-dom';
import {
    Box, VStack, HStack, Text, Heading, Badge, IconButton, Spinner,
    Input, Button, NativeSelect, Textarea,
} from '@chakra-ui/react';
import { getProject, listTasks, createTicket, getTaskTree, getTask, listAgents, updateProject, updateTask, getProjectWorkflow, syncProjectPrs, archiveTicket, archiveMergedTickets, getTrackerDispatch, type ProjectWorkflow } from '../services/api';
import TrackerPanel from './TrackerPanel';
import ProjectWorkflowView, { isWorkingOnly, waitingOn } from './ProjectWorkflowView';
import { useAgentSocket } from '../contexts/WebSocketContext';
import type { Project, ProjectSandbox, Task, AgentDef } from '../services/types';
import ChatPanel from './ChatPanel';
import Markdown from './Markdown';
import TaskMonitor from './TaskMonitor';
import PriorityView from './PriorityView';
import TicketContext from './TicketContext';

const BackIcon = () => (
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
        <polyline points="15 18 9 12 15 6" />
    </svg>
);

const LinkIcon = () => (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
        <path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71" />
        <path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71" />
    </svg>
);

const CheckIcon = () => (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
        <polyline points="20 6 9 17 4 12" />
    </svg>
);

const ExpandIcon = () => (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
        <polyline points="15 3 21 3 21 9" /><polyline points="9 21 3 21 3 15" />
        <line x1="21" y1="3" x2="14" y2="10" /><line x1="3" y1="21" x2="10" y2="14" />
    </svg>
);

const PencilIcon = () => (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
        <path d="M11 4H4a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-7" />
        <path d="M18.5 2.5a2.121 2.121 0 0 1 3 3L12 15l-4 1 1-4 9.5-9.5z" />
    </svg>
);

const CloseIcon = () => (
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
        <line x1="18" y1="6" x2="6" y2="18" /><line x1="6" y1="6" x2="18" y2="18" />
    </svg>
);

const PlayIcon = () => (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor" stroke="none">
        <polygon points="5 3 19 12 5 21 5 3" />
    </svg>
);

const RetryIcon = () => (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
        <polyline points="23 4 23 10 17 10" />
        <path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10" />
    </svg>
);

const LogsIcon = () => (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
        <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
        <polyline points="14 2 14 8 20 8" />
        <line x1="8" y1="13" x2="16" y2="13" />
        <line x1="8" y1="17" x2="16" y2="17" />
    </svg>
);

/* ─── Field wrapper ──────────────────────────────────────────────── */
const Field = ({ label, children }: { label: string; children: React.ReactNode }) => (
    <Box>
        <Text fontSize="xs" fontWeight="medium" color="var(--text-tertiary)" mb={1}>{label}</Text>
        {children}
    </Box>
);

const inputStyle = {
    bg: 'var(--bg-input)',
    color: 'var(--text-heading)',
    borderColor: 'var(--border-secondary)',
    _focus: { borderColor: 'var(--accent)', boxShadow: 'none' },
    _placeholder: { color: 'var(--text-muted)' },
};

/* ─── Edit Modal ─────────────────────────────────────────────────── */
interface EditModalProps {
    project: Project;
    agents: AgentDef[];
    onSave: (patch: Partial<Project>) => Promise<void>;
    onClose: () => void;
}

const ProjectEditModal = ({ project, agents, onSave, onClose }: EditModalProps) => {
    const [form, setForm] = useState({
        language: project.language || 'python',
        template: project.template || 'default',
        repo_url: project.repo_url || '',
        provider: project.provider || '',
        path: project.path || '',
        python_version: project.python_version || '3.12',
        venv_path: project.venv_path || '.venv',
        refiner: project.refiner || 'refiner',
    });
    const sbInit = project.sandbox || {};
    // '' = inherit the system value; booleans: 'inherit' | 'on' | 'off'
    const [sb, setSb] = useState({
        image: sbInit.image || '',
        containerfile: sbInit.containerfile || '',
        memory_limit: sbInit.memory_limit || '',
        network: sbInit.network === undefined ? 'inherit' : sbInit.network ? 'on' : 'off',
        gpu: sbInit.gpu === undefined ? 'inherit' : sbInit.gpu ? 'on' : 'off',
        env: Object.entries(sbInit.env || {}).map(([k, v]) => `${k}=${v}`).join('\n'),
        readonly_paths: (sbInit.readonly_paths || []).join('\n'),
        writable_paths: (sbInit.writable_paths || []).join('\n'),
    });
    const sysSb = project.sandbox_defaults || {};
    const [saving, setSaving] = useState(false);
    const [error, setError] = useState('');

    const set = (key: string) => (e: React.ChangeEvent<HTMLInputElement | HTMLSelectElement>) =>
        setForm(prev => ({ ...prev, [key]: e.target.value }));
    const setS = (key: keyof typeof sb) => (e: React.ChangeEvent<HTMLInputElement | HTMLSelectElement | HTMLTextAreaElement>) =>
        setSb(prev => ({ ...prev, [key]: e.target.value }));

    const sandboxPatch = (): ProjectSandbox => {
        const out: ProjectSandbox = {};
        if (sb.image.trim()) out.image = sb.image.trim();
        if (sb.containerfile.trim()) out.containerfile = sb.containerfile.trim();
        if (sb.memory_limit.trim()) out.memory_limit = sb.memory_limit.trim();
        if (sb.network !== 'inherit') out.network = sb.network === 'on';
        if (sb.gpu !== 'inherit') out.gpu = sb.gpu === 'on';
        const env: Record<string, string> = {};
        for (const line of sb.env.split('\n')) {
            const i = line.indexOf('=');
            if (i > 0) env[line.slice(0, i).trim()] = line.slice(i + 1);
        }
        if (Object.keys(env).length) out.env = env;
        const lines = (t: string) => t.split('\n').map(l => l.trim()).filter(Boolean);
        if (lines(sb.readonly_paths).length) out.readonly_paths = lines(sb.readonly_paths);
        if (lines(sb.writable_paths).length) out.writable_paths = lines(sb.writable_paths);
        return out;
    };

    const handleSave = async () => {
        setSaving(true); setError('');
        try { await onSave({ ...form, sandbox: sandboxPatch() }); }
        catch (e: any) { setError(String(e?.message || e)); }
        finally { setSaving(false); }
    };
    const onOff = (v: boolean | undefined) => v === undefined ? '' : v ? 'on' : 'off';

    const handleBackdrop = (e: React.MouseEvent) => {
        if (e.target === e.currentTarget) onClose();
    };

    return createPortal(
        <Box
            position="fixed" inset={0} zIndex={1400}
            display="flex" alignItems="center" justifyContent="center"
            onClick={handleBackdrop}
        >
            <Box position="absolute" inset={0} bg="blackAlpha.600" />
            <Box
                position="relative" zIndex={1}
                bg="var(--bg-page)" borderRadius="xl"
                border="1px solid" borderColor="var(--border-primary)"
                boxShadow="xl" w="full" maxW="540px" mx={4}
                maxH="90vh" overflowY="auto"
            >
                {/* Header */}
                <HStack px={5} py={4} borderBottom="1px solid" borderColor="var(--border-primary)" justify="space-between">
                    <Heading size="sm" color="var(--text-heading)">Edit Project — {project.name}</Heading>
                    <IconButton aria-label="Close" variant="ghost" size="sm" color="var(--text-tertiary)"
                        _hover={{ color: 'var(--text-heading)' }} onClick={onClose}>
                        <CloseIcon />
                    </IconButton>
                </HStack>

                {/* Body */}
                <VStack px={5} py={4} gap={4} align="stretch">
                    <HStack gap={4}>
                        <Field label="Language">
                            <NativeSelect.Root size="sm">
                                <NativeSelect.Field value={form.language} onChange={set('language')} {...inputStyle}>
                                    {['python', 'typescript', 'javascript', 'rust', 'go', 'java', 'c++', 'other'].map(l => (
                                        <option key={l} value={l}>{l}</option>
                                    ))}
                                </NativeSelect.Field>
                            </NativeSelect.Root>
                        </Field>
                        <Field label="Template">
                            <NativeSelect.Root size="sm">
                                <NativeSelect.Field value={form.template} onChange={set('template')} {...inputStyle}>
                                    {['default', 'library', 'cli', 'web-api', 'minimal'].map(t => (
                                        <option key={t} value={t}>{t}</option>
                                    ))}
                                </NativeSelect.Field>
                            </NativeSelect.Root>
                        </Field>
                    </HStack>

                    <Field label="Path">
                        <Input size="sm" value={form.path} onChange={set('path')} fontFamily="mono" {...inputStyle} />
                    </Field>

                    <Field label="Repository URL">
                        <Input size="sm" value={form.repo_url} onChange={set('repo_url')} placeholder="git@github.com:..." {...inputStyle} />
                    </Field>

                    <HStack gap={4}>
                        <Field label="Python version">
                            <Input size="sm" value={form.python_version} onChange={set('python_version')} w="100px" {...inputStyle} />
                        </Field>
                        <Field label="Venv path">
                            <Input size="sm" value={form.venv_path} onChange={set('venv_path')} w="140px" fontFamily="mono" {...inputStyle} />
                        </Field>
                        <Field label="Provider">
                            <Input size="sm" value={form.provider} onChange={set('provider')} placeholder="github" {...inputStyle} />
                        </Field>
                    </HStack>

                    <Field label="Refiner agent (default for project chat)">
                        <NativeSelect.Root size="sm" maxW="280px">
                            <NativeSelect.Field value={form.refiner} onChange={set('refiner')} {...inputStyle}>
                                {(agents.length ? agents : [{ name: 'refiner' }]).map(a => (
                                    <option key={a.name} value={a.name}>{a.name}</option>
                                ))}
                            </NativeSelect.Field>
                        </NativeSelect.Root>
                    </Field>

                    {/* Sandbox overrides (empty = the system sandbox: section) */}
                    <Box borderTop="1px solid" borderColor="var(--border-primary)" pt={3}>
                        <Text fontSize="sm" fontWeight="semibold" color="var(--text-secondary)">Sandbox</Text>
                        <Text fontSize="2xs" color="var(--text-muted)" mb={3}>
                            Where this project's agents run tools{sysSb.type ? ` (${sysSb.type})` : ''}. Leave a field
                            empty to use the system value shown. A custom image must be built
                            {' '}<code>FROM localhost/acai-sandbox</code>: it runs ACAI's tool server. A change
                            restarts the project's sandbox on its next tool call.
                        </Text>
                        <VStack gap={3} align="stretch">
                            <Field label="Container image">
                                <Input size="sm" value={sb.image} onChange={setS('image')} fontFamily="mono"
                                    placeholder={sysSb.image || 'acai-sandbox'} {...inputStyle} />
                            </Field>
                            <Field label="Containerfile (absolute path; built on demand, rebuilt when it changes)">
                                <Input size="sm" value={sb.containerfile} onChange={setS('containerfile')} fontFamily="mono"
                                    placeholder="/opt/acai/workspace/projects/<name>/Containerfile" {...inputStyle} />
                            </Field>
                            <HStack gap={4} align="flex-start">
                                <Field label="Memory limit">
                                    <Input size="sm" value={sb.memory_limit} onChange={setS('memory_limit')} w="110px"
                                        placeholder={sysSb.memory_limit || ''} {...inputStyle} />
                                </Field>
                                <Field label="Network">
                                    <NativeSelect.Root size="sm" w="130px">
                                        <NativeSelect.Field value={sb.network} onChange={setS('network')} {...inputStyle}>
                                            <option value="inherit">system{onOff(sysSb.network) && ` (${onOff(sysSb.network)})`}</option>
                                            <option value="on">on</option>
                                            <option value="off">off</option>
                                        </NativeSelect.Field>
                                    </NativeSelect.Root>
                                </Field>
                                <Field label="GPU">
                                    <NativeSelect.Root size="sm" w="130px">
                                        <NativeSelect.Field value={sb.gpu} onChange={setS('gpu')} {...inputStyle}>
                                            <option value="inherit">system{onOff(sysSb.gpu) && ` (${onOff(sysSb.gpu)})`}</option>
                                            <option value="on">on</option>
                                            <option value="off">off</option>
                                        </NativeSelect.Field>
                                    </NativeSelect.Root>
                                </Field>
                            </HStack>
                            <Field label="Environment (KEY=value per line, over the system env)">
                                <Textarea size="sm" rows={3} value={sb.env} onChange={setS('env')} fontFamily="mono"
                                    placeholder={Object.keys(sysSb.env || {}).length ? `system: ${Object.keys(sysSb.env || {}).join(', ')}` : 'CC=clang'} {...inputStyle} />
                            </Field>
                            <HStack gap={4} align="flex-start">
                                <Field label="Extra read-only mounts (one path per line)">
                                    <Textarea size="sm" rows={2} value={sb.readonly_paths} onChange={setS('readonly_paths')} fontFamily="mono"
                                        placeholder={(sysSb.readonly_paths || []).join('\n')} {...inputStyle} />
                                </Field>
                                <Field label="Extra writable mounts">
                                    <Textarea size="sm" rows={2} value={sb.writable_paths} onChange={setS('writable_paths')} fontFamily="mono"
                                        placeholder={(sysSb.writable_paths || []).join('\n')} {...inputStyle} />
                                </Field>
                            </HStack>
                        </VStack>
                    </Box>

                    {error && <Text fontSize="xs" color="red.400">{error}</Text>}

                    {/* Read-only info */}
                    <HStack gap={4} pt={1}>
                        <Box>
                            <Text fontSize="2xs" color="var(--text-muted)">Source</Text>
                            <Badge colorScheme={project.source === 'clone' ? 'purple' : 'green'} fontSize="xs">{project.source}</Badge>
                        </Box>
                        <Box>
                            <Text fontSize="2xs" color="var(--text-muted)">Created</Text>
                            <Text fontSize="xs" color="var(--text-secondary)">{new Date(project.created_at).toLocaleString()}</Text>
                        </Box>
                    </HStack>
                </VStack>

                {/* Footer */}
                <HStack px={5} py={3} borderTop="1px solid" borderColor="var(--border-primary)" justify="flex-end" gap={2}>
                    <Button size="sm" variant="ghost" color="var(--text-tertiary)" onClick={onClose}>
                        Cancel
                    </Button>
                    <Button size="sm" colorScheme="green" onClick={handleSave} loading={saving} disabled={saving}>
                        Save
                    </Button>
                </HStack>
            </Box>
        </Box>,
        document.body,
    );
};

const STATUS_COLORS: Record<string, string> = {
    pending: 'yellow',
    curating: 'orange',
    ready: 'blue',
    in_progress: 'cyan',
    completed: 'green',
    failed: 'red',
    review: 'purple',
    backlog: 'gray',
    planning: 'orange',
    reviewing: 'pink',
    changes_requested: 'orange',
    blocked: 'red',
    done: 'green',
};

const COLUMNS = [
    { key: 'pending', label: 'Pending' },
    { key: 'ready', label: 'Ready' },
    { key: 'in_progress', label: 'In Progress' },
    { key: 'review', label: 'Review' },
    { key: 'failed', label: 'Failed' },
    { key: 'completed', label: 'Done' },
];

/** Final states: their columns go last, after the error and blocked ones. */
const FINAL_STATUSES = new Set(['completed', 'done']);

const KIND_LABELS: Record<string, { label: string; color: string }> = {
    task: { label: 'Task', color: 'green' },
    llm_complete: { label: 'LLM', color: 'teal' },
    tool_call: { label: 'Tool', color: 'orange' },
};

/** Board order of a ticket by its PR: open PRs first, then tickets without one, merged/closed last. */
const prRank = (t: Task): number => {
    const st = t.ext?.pr_state;
    if (st === 'OPEN' || (!st && t.ext?.pr_url)) return 0;
    if (st === 'MERGED' || st === 'CLOSED') return 2;
    return 1;
};

/** GitHub's own PR state colors */
const PR_BADGE: Record<string, { color: string; label: string }> = {
    OPEN: { color: '#1f883d', label: 'open' },
    MERGED: { color: '#8250df', label: 'merged' },
    CLOSED: { color: '#cf222e', label: 'closed' },
};

/** How a ticket in a role's working state is held:
 *  live    — a run of the server's dispatcher is going on it (pulsing green dot)
 *  claimed — an outside agent (MCP, CLI) holds the claim: the server cannot see
 *            whether it is still running (steady green dot)
 *  stale   — nobody runs it: moved there by hand, or a claim whose run is gone
 *            (hollow gray dot) */
export type WorkingState = 'live' | 'claimed' | 'stale';

const WORKING_DOT: Record<WorkingState, { className?: string; bg: string; border?: string }> = {
    live: { className: 'acai-working-dot', bg: '#38a169' },
    claimed: { bg: '#38a169' },
    stale: { bg: 'transparent', border: '2px solid #a0aec0' },
};

const KanbanCard = ({ task, onClick, working, waiting, onArchive }: {
    task: Task; onClick?: () => void; working?: WorkingState | null;
    /** label of the program the ticket waits on (CI running), drawn as a badge */
    waiting?: string | null;
    /** archive (true) or unarchive (false) the ticket */
    onArchive?: (t: Task, archived: boolean) => void;
}) => {
    const pr = PR_BADGE[task.ext?.pr_state || 'OPEN'] || PR_BADGE.OPEN;
    const archived = !!task.ext?.archived;
    const canArchive = archived || task.ext?.pr_state === 'MERGED';
    const kind = KIND_LABELS[task.kind] || { label: task.kind, color: 'gray' };
    const who = task.ext?.role ? `${task.ext.role}${task.ext?.claimed_by ? ` (${task.ext.claimed_by})` : ''}` : '';
    return (
        <Box
            p={3} bg="var(--bg-input)" borderRadius="md"
            border="1px solid" borderColor="var(--border-secondary)"
            _hover={{ borderColor: 'var(--accent)', bg: 'var(--bg-card-hover)' }}
            transition="all 0.15s"
            cursor="pointer"
            opacity={archived || task.ext?.pr_state === 'MERGED' || task.ext?.pr_state === 'CLOSED' ? 0.7 : 1}
            onClick={onClick}
        >
            <HStack justify="space-between" mb={1}>
                <HStack gap={2} align="center" minW={0}>
                    {working && (
                        <Box className={WORKING_DOT[working].className} flexShrink={0} w="8px" h="8px"
                            borderRadius="full" bg={WORKING_DOT[working].bg} border={WORKING_DOT[working].border}
                            title={working === 'live' ? `Running now: ${who} (${task.status})`
                                : working === 'claimed' ? `Claimed by ${who}${task.ext?.claimed_at
                                    ? ` since ${new Date(task.ext.claimed_at).toLocaleString()}` : ''}: an outside agent, not tracked live (${task.status})`
                                : `In ${task.status} but nobody is running it: move it back to a state a role takes to queue it again`} />
                    )}
                    <Text fontSize="sm" fontWeight="medium" color="var(--text-heading)" lineClamp={2}>
                        {task.title}
                    </Text>
                </HStack>
                <Badge
                    colorScheme={kind.color}
                    fontSize="2xs" variant="outline" flexShrink={0}
                >
                    {kind.label}
                </Badge>
            </HStack>
            {task.description && (
                <Text fontSize="xs" color="var(--text-tertiary)" lineClamp={2} mb={1}>
                    {task.description}
                </Text>
            )}
            <HStack gap={2} mt={1}>
                {task.gpu === 1 && (
                    <Badge colorScheme="red" fontSize="2xs" variant="outline">GPU</Badge>
                )}
                <Text fontSize="2xs" color="var(--text-muted)">P{task.priority}</Text>
                {waiting && (
                    <Badge className="acai-waiting-badge" colorScheme="yellow" fontSize="2xs" variant="subtle"
                        title={`In ${task.status}: ACAI is checking it, it moves on by itself`}>
                        ⏳ {waiting}
                    </Badge>
                )}
                {task.ext?.role && !waiting && (
                    <Badge colorScheme="cyan" fontSize="2xs" variant="subtle" title={task.ext?.claimed_by || ''}>
                        {task.ext.role}
                    </Badge>
                )}
                {task.ext?.pr_url && (
                    <a href={task.ext.pr_url} target="_blank" rel="noreferrer" onClick={e => e.stopPropagation()}>
                        <Badge bg={pr.color} color="white" fontSize="2xs"
                            cursor="pointer" _hover={{ textDecoration: 'underline' }}
                            title={`Open PR #${task.ext.pr_number} (${pr.label}) on the forge`}>
                            PR #{task.ext.pr_number}{task.ext?.pr_state && task.ext.pr_state !== 'OPEN' ? ` ${pr.label}` : ''} ↗
                        </Badge>
                    </a>
                )}
                {canArchive && onArchive && (
                    <Button size="2xs" variant="ghost" h="16px" px={1} fontSize="2xs" ml="auto"
                        color="var(--text-muted)" _hover={{ color: 'var(--accent)' }}
                        title={archived ? 'Show this ticket on the board again' : 'Hide this ticket from the board'}
                        onClick={e => { e.stopPropagation(); onArchive(task, !archived); }}>
                        {archived ? 'Unarchive' : 'Archive'}
                    </Button>
                )}
                {task.retries > 0 && (
                    <Text fontSize="2xs" color="var(--text-secondary)">
                        retry {task.retries}/{task.max_retries}
                    </Text>
                )}
            </HStack>
        </Box>
    );
};

const KanbanColumn = ({ label, tasks, color, onTaskClick, isWorking, waitLabel, partsOf, partLabel, onArchive, onArchiveMerged }: {
    label: string; tasks: Task[]; color: string; onTaskClick?: (t: Task) => void;
    /** the active parts of a split ticket, drawn under it */
    partsOf?: (t: Task) => Task[];
    partLabel?: (parent: Task, part: Task) => string;
    /** how a ticket in a working state is held (drawn as a dot), null otherwise */
    isWorking?: (t: Task) => WorkingState | null;
    /** what the ticket waits on (a software role, e.g. CI), if anything */
    waitLabel?: (t: Task) => string | null;
    onArchive?: (t: Task, archived: boolean) => void;
    /** archive the column's tickets whose PR is merged */
    onArchiveMerged?: () => void;
}) => {
    const merged = tasks.filter(t => t.ext?.pr_state === 'MERGED' && !t.ext?.archived).length;
    return (
    <Box flex={1} minW="180px">
        <HStack mb={3} gap={2}>
            <Box w="8px" h="8px" borderRadius="full" bg={`${color}.400`} />
            <Text fontSize="sm" fontWeight="semibold" color="var(--text-secondary)">{label}</Text>
            <Badge colorScheme={color} fontSize="2xs" variant="subtle">{tasks.length}</Badge>
            {merged > 0 && onArchiveMerged && (
                <Button size="2xs" variant="ghost" h="18px" px={1} fontSize="2xs" ml="auto"
                    color="var(--text-muted)" _hover={{ color: 'var(--accent)' }}
                    title="Hide the tickets whose PR is merged"
                    onClick={onArchiveMerged}>
                    Archive merged ({merged})
                </Button>
            )}
        </HStack>
        <VStack
            gap={2} align="stretch"
            bg="var(--bg-kanban-col)" borderRadius="lg" p={2}
            minH="120px" maxH="calc(100vh - 180px)" overflowY="auto"
            border="1px solid" borderColor="var(--border-primary)"
        >
            {tasks.length === 0 ? (
                <Text fontSize="xs" color="var(--text-muted)" textAlign="center" py={4}>Empty</Text>
            ) : (
                tasks.map(t => {
                    const parts = partsOf?.(t) || [];
                    const card = <KanbanCard key={t.id} task={t} working={isWorking?.(t)} waiting={waitLabel?.(t)}
                        onClick={() => onTaskClick?.(t)} onArchive={onArchive} />;
                    if (!parts.length) return card;
                    return (
                        <Box key={t.id} display="flex" flexDirection="column" gap={1}>
                            {card}
                            {parts.map(c => (
                                <Box key={c.id} pl={4} position="relative">
                                    <Box position="absolute" left="8px" top={0} bottom="50%" w="8px"
                                         borderLeft="2px solid" borderBottom="2px solid"
                                         borderColor="var(--border-primary)" borderBottomLeftRadius="6px" />
                                    <Text fontSize="2xs" color="var(--text-muted)" mb="2px">
                                        {partLabel?.(t, c)} · {c.status.replace(/_/g, ' ')}
                                    </Text>
                                    <KanbanCard task={c} working={isWorking?.(c)} waiting={waitLabel?.(c)}
                                        onClick={() => onTaskClick?.(c)} onArchive={onArchive} />
                                </Box>
                            ))}
                        </Box>
                    );
                })
            )}
        </VStack>
    </Box>
    );
};

const TASK_STATUSES = ['pending', 'curating', 'ready', 'in_progress', 'review', 'completed', 'failed'] as const;

/* ─── Click-to-edit value display ────────────────────────────────── */
const clickableStyle = {
    cursor: 'pointer',
    borderRadius: 'md',
    px: 2,
    py: 1,
    mx: -2,
    _hover: { bg: 'var(--bg-input)' },
    transition: 'background 0.1s',
} as const;

/* ─── Task Detail Modal ──────────────────────────────────────────── */
interface TaskModalProps {
    task: Task;
    taskTree: Task[];
    agents: AgentDef[];
    project?: string;
    refinerAgent?: string;
    workflow?: ProjectWorkflow | null;
    onUpdate: (id: string, patch: Partial<Task>) => Promise<void>;
    onClose: () => void;
    /** drawn as a page (the ticket's own route) instead of a modal */
    asPage?: boolean;
}

/** "2026-12-28 15:59:37.543189" (UTC, no zone) as a short local date */
const fmtDate = (s: string) => {
    if (!s) return '';
    const d = new Date(s.replace(' ', 'T') + (/[+Z]/.test(s.slice(10)) ? '' : 'Z'));
    return isNaN(d.getTime()) ? s : d.toLocaleString(undefined, { dateStyle: 'short', timeStyle: 'short' });
};

/** The link of a ticket's page (the app uses a hash router) */
export const ticketPageUrl = (project: string, id: string) =>
    `${window.location.origin}${window.location.pathname}#/projects/${encodeURIComponent(project)}/tickets/${id}`;

type EditingField = null | 'title' | 'status' | 'priority' | 'kind' | 'gpu'
    | 'description' | 'agent' | 'assigned_to' | 'max_retries' | 'depends_on' | 'spec';

const TaskModal = ({ task, taskTree, agents, project, refinerAgent, workflow, onUpdate, onClose, asPage }: TaskModalProps) => {
    const [copied, setCopied] = useState(false);
    const pageUrl = project ? ticketPageUrl(project, task.id) : '';
    const copyLink = async () => {
        try { await navigator.clipboard.writeText(pageUrl); }
        catch {
            // http on a LAN address: no clipboard API, fall back to a hidden textarea
            const ta = document.createElement('textarea');
            ta.value = pageUrl; document.body.appendChild(ta); ta.select();
            document.execCommand('copy'); ta.remove();
        }
        setCopied(true);
        window.setTimeout(() => setCopied(false), 1500);
    };
    // working-only states (planning, in_progress...) are entered by a claim, never by hand
    const statusOptions = workflow
        ? Object.keys(workflow.states).filter(s => s === task.status || !isWorkingOnly(workflow, s))
        : [...TASK_STATUSES];
    const [form, setForm] = useState({
        title: task.title,
        description: task.description || '',
        status: task.status,
        priority: task.priority,
        kind: task.kind,
        agent: task.agent || '',
        assigned_to: task.assigned_to || '',
        depends_on: task.depends_on || '',
        max_retries: task.max_retries,
        gpu: task.gpu,
        spec: task.spec || '',
    });
    const [saving, setSaving] = useState(false);
    const [dirty, setDirty] = useState(false);
    const [editing, setEditing] = useState<EditingField>(null);
    const [taskConvId, setTaskConvId] = useState<string | null>(null);
    const [monitoring, setMonitoring] = useState(false);
    const [monitorAutoStart, setMonitorAutoStart] = useState(false);
    // the saved run the monitor shows (undefined: the live / last one)
    const [monitorRun, setMonitorRun] = useState<number | undefined>(undefined);
    // right panel: refine chat, or the conversation of the agent working the ticket
    const [rightTab, setRightTab] = useState<'refine' | 'work'>(task.ext?.role ? 'work' : 'refine');
    const [workViewKey, setWorkViewKey] = useState(0);

    useEffect(() => {
        setForm({
            title: task.title,
            description: task.description || '',
            status: task.status,
            priority: task.priority,
            kind: task.kind,
            agent: task.agent || '',
            assigned_to: task.assigned_to || '',
            depends_on: task.depends_on || '',
            max_retries: task.max_retries,
            gpu: task.gpu,
            spec: task.spec || '',
        });
        setDirty(false);
        setEditing(null);
    }, [task]);

    const set = <K extends keyof typeof form>(key: K, value: (typeof form)[K]) => {
        setForm(prev => ({ ...prev, [key]: value }));
        setDirty(true);
    };

    const handleSave = async () => {
        setSaving(true);
        try {
            const patch: Partial<Task> = {};
            if (form.title !== task.title) patch.title = form.title;
            if (form.description !== (task.description || '')) patch.description = form.description;
            if (form.status !== task.status) patch.status = form.status;
            if (form.priority !== task.priority) patch.priority = form.priority;
            if (form.kind !== task.kind) patch.kind = form.kind;
            if (form.agent !== (task.agent || '')) patch.agent = form.agent;
            if (form.assigned_to !== (task.assigned_to || '')) patch.assigned_to = form.assigned_to;
            if (form.depends_on !== (task.depends_on || '')) patch.depends_on = form.depends_on;
            if (form.max_retries !== task.max_retries) patch.max_retries = form.max_retries;
            if (form.gpu !== task.gpu) patch.gpu = form.gpu;
            if (form.spec !== (task.spec || '')) patch.spec = form.spec;

            if (Object.keys(patch).length > 0) {
                await onUpdate(task.id, patch);
            }
            setDirty(false);
            setEditing(null);
        } finally {
            setSaving(false);
        }
    };

    const commit = (_field: EditingField) => {
        setEditing(null);
        if (dirty) handleSave();
    };

    const handleRun = () => {
        setMonitorRun(undefined);
        setMonitorAutoStart(true);
        setMonitoring(true);
    };

    const handleMonitorStatus = useCallback((newStatus: string) => {
        setForm(prev => ({ ...prev, status: newStatus }));
        setDirty(false);
    }, []);

    const handleViewLogs = (run?: number) => {
        setMonitorAutoStart(false);
        setMonitorRun(run);
        setMonitoring(true);
    };

    const closeModal = useCallback(() => {
        if (dirty) handleSave();
        onClose();
    }, [dirty, handleSave, onClose]);

    const handleKeyDown = useCallback((e: React.KeyboardEvent) => {
        if (e.key === 'Escape') {
            if (editing) { setEditing(null); return; }
            closeModal();
        }
    }, [editing, closeModal]);

    const children = taskTree.filter(t => t.id !== task.id);
    const kindInfo = KIND_LABELS[form.kind] || { label: form.kind, color: 'gray' };

    const panel = (
            <HStack
                position="relative" zIndex={1}
                bg="var(--bg-page)" gap={0} align="stretch" overflow="hidden"
                {...(asPage
                    ? { flex: 1, minH: 0, w: '100%' }
                    : { borderRadius: 'xl', border: '1px solid', borderColor: 'var(--border-primary)',
                        boxShadow: 'xl', w: '90vw', maxW: '1200px', h: '85vh', mx: 4 })}
                onKeyDown={asPage ? handleKeyDown : undefined}
            >
                {/* Left panel */}
                <Box flex={1} display="flex" flexDirection="column" minW={0} position="relative">
                    {/* Header */}
                    <HStack px={5} py={4} borderBottom="1px solid" borderColor="var(--border-primary)" justify="space-between">
                        <HStack gap={2} flex={1} minW={0}>
                            {monitoring && (
                                <IconButton
                                    aria-label="Back to detail" variant="ghost" size="xs"
                                    color="var(--text-tertiary)" _hover={{ color: 'var(--text-heading)' }}
                                    onClick={() => setMonitoring(false)} title="Back to task detail"
                                >
                                    <BackIcon />
                                </IconButton>
                            )}
                            <Heading size="sm" color="var(--text-heading)" lineClamp={1}>
                                {monitoring ? (monitorRun ? `Run #${monitorRun}` : 'Task Monitor') : 'Task Detail'}
                            </Heading>
                            <Text fontSize="2xs" color="var(--text-muted)" fontFamily="mono">{task.id}</Text>
                            {task.ext?.pr_url && (
                                <a href={task.ext.pr_url} target="_blank" rel="noreferrer"
                                    title={`Open PR #${task.ext.pr_number} on the forge`}>
                                    <Badge bg={(PR_BADGE[task.ext.pr_state || 'OPEN'] || PR_BADGE.OPEN).color} color="white"
                                        fontSize="xs" cursor="pointer" _hover={{ textDecoration: 'underline' }}>
                                        PR #{task.ext.pr_number}{task.ext.pr_state && task.ext.pr_state !== 'OPEN'
                                            ? ` ${(PR_BADGE[task.ext.pr_state] || PR_BADGE.OPEN).label}` : ''} ↗
                                    </Badge>
                                </a>
                            )}
                        </HStack>
                        <HStack gap={2}>
                            {!monitoring && (
                                <IconButton
                                    aria-label="View logs"
                                    variant="ghost" size="sm"
                                    color="var(--text-tertiary)"
                                    _hover={{ bg: 'var(--bg-input)' }}
                                    onClick={() => handleViewLogs()}
                                    title="View task logs"
                                >
                                    <LogsIcon />
                                </IconButton>
                            )}
                            {!monitoring && (
                                <IconButton
                                    aria-label={form.status === 'failed' ? 'Retry task' : 'Run task'}
                                    variant="ghost" size="sm"
                                    color={form.status === 'failed' ? 'var(--text-error, #e53e3e)' : 'var(--accent)'}
                                    _hover={{ bg: 'var(--bg-input)' }}
                                    onClick={handleRun}
                                    disabled={form.status === 'in_progress'}
                                    title={form.status === 'failed' ? 'Retry this task' : 'Run this task'}
                                >
                                    {form.status === 'failed' ? <RetryIcon /> : <PlayIcon />}
                                </IconButton>
                            )}
                            {dirty && !monitoring && (
                                <Button size="sm" colorScheme="green" onClick={handleSave} loading={saving} disabled={saving}>
                                    Save
                                </Button>
                            )}
                            {pageUrl && (
                                <IconButton aria-label="Copy link" variant="ghost" size="sm"
                                    color={copied ? 'var(--accent)' : 'var(--text-tertiary)'}
                                    _hover={{ bg: 'var(--bg-input)' }} onClick={copyLink}
                                    title={copied ? 'Copied' : "Copy the link of this ticket's page"}>
                                    {copied ? <CheckIcon /> : <LinkIcon />}
                                </IconButton>
                            )}
                            {pageUrl && !asPage && (
                                <IconButton aria-label="Open as page" variant="ghost" size="sm"
                                    color="var(--text-tertiary)" _hover={{ bg: 'var(--bg-input)' }}
                                    title="Open this ticket as a page"
                                    onClick={() => { if (dirty) handleSave(); window.location.hash = `#/projects/${encodeURIComponent(project!)}/tickets/${task.id}`; }}>
                                    <ExpandIcon />
                                </IconButton>
                            )}
                            <IconButton aria-label={asPage ? 'Back to the board' : 'Close'} variant="ghost" size="sm"
                                color="var(--text-tertiary)" title={asPage ? 'Back to the board' : 'Close'}
                                _hover={{ color: 'var(--text-heading)' }} onClick={closeModal}>
                                <CloseIcon />
                            </IconButton>
                        </HStack>
                    </HStack>

                    {/* Body */}
                    {monitoring ? (
                        <TaskMonitor
                            key={`monitor-${monitorRun ?? 'live'}`}
                            task={task}
                            initialStatus={form.status}
                            onStatusChange={handleMonitorStatus}
                            autoStart={monitorAutoStart}
                            run={monitorRun}
                        />
                    ) : (
                    <Box flex={1} overflowY="auto" px={5} py={4}>
                        <VStack gap={4} align="stretch">
                            {/* Title */}
                            <Field label="Title">
                                {editing === 'title' ? (
                                    <Input
                                        size="sm" value={form.title}
                                        onChange={e => set('title', e.target.value)}
                                        onBlur={() => commit('title')}
                                        onKeyDown={e => { if (e.key === 'Enter') { e.stopPropagation(); commit('title'); } }}
                                        fontWeight="medium" autoFocus
                                        {...inputStyle}
                                    />
                                ) : (
                                    <Text
                                        fontSize="md" fontWeight="semibold" color="var(--text-heading)"
                                        onClick={() => setEditing('title')}
                                        {...clickableStyle}
                                    >
                                        {form.title || '—'}
                                    </Text>
                                )}
                            </Field>

                            {/* Fields + metadata: one row that wraps only when the width is used up */}
                            <HStack gap={5} rowGap={3} flexWrap="wrap" align="flex-start">
                                <Field label="Status">
                                    {editing === 'status' ? (
                                        <NativeSelect.Root size="sm">
                                            <NativeSelect.Field value={form.status}
                                                onChange={e => { set('status', e.target.value); }}
                                                onBlur={() => commit('status')} autoFocus {...inputStyle}>
                                                {statusOptions.map(s => <option key={s} value={s}>{s}</option>)}
                                            </NativeSelect.Field>
                                        </NativeSelect.Root>
                                    ) : (
                                        <Box onClick={() => setEditing('status')} {...clickableStyle}>
                                            <Badge colorScheme={STATUS_COLORS[form.status] || 'gray'}>{form.status}</Badge>
                                        </Box>
                                    )}
                                </Field>
                                <Field label="Priority">
                                    {editing === 'priority' ? (
                                        <Input size="sm" type="number" w="70px" value={form.priority}
                                            onChange={e => set('priority', parseInt(e.target.value) || 0)}
                                            onBlur={() => commit('priority')}
                                            onKeyDown={e => { if (e.key === 'Enter') { e.stopPropagation(); commit('priority'); } }}
                                            autoFocus {...inputStyle} />
                                    ) : (
                                        <Text fontSize="sm" color="var(--text-secondary)"
                                            onClick={() => setEditing('priority')} {...clickableStyle}>
                                            P{form.priority}
                                        </Text>
                                    )}
                                </Field>
                                <Field label="Kind">
                                    {editing === 'kind' ? (
                                        <NativeSelect.Root size="sm">
                                            <NativeSelect.Field value={form.kind}
                                                onChange={e => { set('kind', e.target.value); }}
                                                onBlur={() => commit('kind')} autoFocus {...inputStyle}>
                                                {['task', 'llm_complete', 'tool_call'].map(k => <option key={k} value={k}>{k}</option>)}
                                            </NativeSelect.Field>
                                        </NativeSelect.Root>
                                    ) : (
                                        <Box onClick={() => setEditing('kind')} {...clickableStyle}>
                                            <Badge colorScheme={kindInfo.color} variant="outline">{kindInfo.label}</Badge>
                                        </Box>
                                    )}
                                </Field>
                                <Field label="GPU">
                                    {editing === 'gpu' ? (
                                        <NativeSelect.Root size="sm" w="80px">
                                            <NativeSelect.Field value={String(form.gpu)}
                                                onChange={e => { set('gpu', parseInt(e.target.value) || 0); }}
                                                onBlur={() => commit('gpu')} autoFocus {...inputStyle}>
                                                <option value="0">No</option>
                                                <option value="1">Yes</option>
                                            </NativeSelect.Field>
                                        </NativeSelect.Root>
                                    ) : (
                                        <Box onClick={() => setEditing('gpu')} {...clickableStyle}>
                                            {form.gpu === 1
                                                ? <Badge colorScheme="red" fontSize="2xs" variant="outline">GPU</Badge>
                                                : <Text fontSize="sm" color="var(--text-muted)">No</Text>}
                                        </Box>
                                    )}
                                </Field>
                                <Field label="Agent">
                                    {editing === 'agent' ? (
                                        <NativeSelect.Root size="sm">
                                            <NativeSelect.Field value={form.agent}
                                                onChange={e => { set('agent', e.target.value); }}
                                                onBlur={() => commit('agent')} autoFocus {...inputStyle}>
                                                <option value="">— none —</option>
                                                {agents.map(a => <option key={a.name} value={a.name}>{a.name}</option>)}
                                            </NativeSelect.Field>
                                        </NativeSelect.Root>
                                    ) : (
                                        <Text fontSize="sm"
                                            color={form.agent ? 'var(--text-secondary)' : 'var(--text-muted)'}
                                            onClick={() => setEditing('agent')} {...clickableStyle}>
                                            {form.agent || '— none —'}
                                        </Text>
                                    )}
                                </Field>
                                <Field label="Assigned to">
                                    {editing === 'assigned_to' ? (
                                        <Input size="sm" value={form.assigned_to}
                                            onChange={e => set('assigned_to', e.target.value)}
                                            onBlur={() => commit('assigned_to')}
                                            onKeyDown={e => { if (e.key === 'Enter') { e.stopPropagation(); commit('assigned_to'); } }}
                                            placeholder="worker id" autoFocus {...inputStyle} />
                                    ) : (
                                        <Text fontSize="sm"
                                            color={form.assigned_to ? 'var(--text-secondary)' : 'var(--text-muted)'}
                                            onClick={() => setEditing('assigned_to')} {...clickableStyle}>
                                            {form.assigned_to || '—'}
                                        </Text>
                                    )}
                                </Field>
                                <Field label="Max retries">
                                    {editing === 'max_retries' ? (
                                        <Input size="sm" type="number" w="70px" value={form.max_retries}
                                            onChange={e => set('max_retries', parseInt(e.target.value) || 0)}
                                            onBlur={() => commit('max_retries')}
                                            onKeyDown={e => { if (e.key === 'Enter') { e.stopPropagation(); commit('max_retries'); } }}
                                            autoFocus {...inputStyle} />
                                    ) : (
                                        <Text fontSize="sm" color="var(--text-secondary)"
                                            onClick={() => setEditing('max_retries')} {...clickableStyle}>
                                            {form.max_retries}
                                        </Text>
                                    )}
                                </Field>
                                <Field label="Depends on">
                                    {editing === 'depends_on' ? (
                                        <Input size="sm" value={form.depends_on}
                                            onChange={e => set('depends_on', e.target.value)}
                                            onBlur={() => commit('depends_on')}
                                            onKeyDown={e => { if (e.key === 'Enter') { e.stopPropagation(); commit('depends_on'); } }}
                                            placeholder="task id" fontFamily="mono" fontSize="xs" autoFocus {...inputStyle} />
                                    ) : (
                                        <Text fontSize="xs" fontFamily="mono"
                                            color={form.depends_on ? 'var(--text-secondary)' : 'var(--text-muted)'}
                                            onClick={() => setEditing('depends_on')} {...clickableStyle}>
                                            {form.depends_on || '—'}
                                        </Text>
                                    )}
                                </Field>
                                <Field label="Created">
                                    <Text fontSize="xs" color="var(--text-secondary)" py={1} title={task.created_at}>{fmtDate(task.created_at)}</Text>
                                </Field>
                                {task.updated_at && (
                                    <Field label="Updated">
                                        <Text fontSize="xs" color="var(--text-secondary)" py={1} title={task.updated_at}>{fmtDate(task.updated_at)}</Text>
                                    </Field>
                                )}
                                {task.started_at && (
                                    <Field label="Started">
                                        <Text fontSize="xs" color="var(--text-secondary)" py={1} title={task.started_at}>{fmtDate(task.started_at)}</Text>
                                    </Field>
                                )}
                                <Field label="Retries">
                                    <Text fontSize="xs" color="var(--text-secondary)" py={1}>{task.retries}/{task.max_retries}</Text>
                                </Field>
                            </HStack>

                            {/* Description */}
                            <Field label="Description">
                                {editing === 'description' ? (
                                    <Textarea
                                        size="sm" rows={6} value={form.description}
                                        onChange={e => set('description', e.target.value)}
                                        onBlur={() => commit('description')}
                                        placeholder="Task description…" autoFocus
                                        {...inputStyle}
                                    />
                                ) : (
                                    <Box onClick={() => setEditing('description')} {...clickableStyle} minH="40px">
                                        {form.description ? (
                                            <Box fontSize="sm" color="var(--text-secondary)">
                                                <Markdown content={form.description} />
                                            </Box>
                                        ) : (
                                            <Text fontSize="sm" color="var(--text-muted)">Click to add description…</Text>
                                        )}
                                    </Box>
                                )}
                            </Field>

                            {workflow && project && <TicketContext taskId={task.id} />}

                            {/* Error log */}
                            {task.error_log && (
                                <Box bg="var(--bg-error)" p={3} borderRadius="md">
                                    <Text fontSize="2xs" fontWeight="medium" color="var(--text-error)" mb={1}>Error Log</Text>
                                    <Text fontSize="xs" color="var(--text-error)" fontFamily="mono" whiteSpace="pre-wrap">
                                        {task.error_log}
                                    </Text>
                                </Box>
                            )}

                            {workflow && project && (
                                <TrackerPanel task={task} project={project} workflow={workflow} onRunRole={handleRun} onWatch={handleViewLogs} />
                            )}

                            {/* Spec */}
                            <Field label="Spec">
                                {editing === 'spec' ? (
                                    <Textarea
                                        size="sm" rows={5} value={form.spec}
                                        onChange={e => set('spec', e.target.value)}
                                        onBlur={() => commit('spec')}
                                        placeholder="Task specification…"
                                        fontFamily="mono" fontSize="xs" autoFocus
                                        {...inputStyle}
                                    />
                                ) : (
                                    <Box onClick={() => setEditing('spec')} {...clickableStyle} minH="32px">
                                        {form.spec ? (
                                            <Text fontSize="xs" fontFamily="mono" color="var(--text-secondary)" whiteSpace="pre-wrap">
                                                {form.spec}
                                            </Text>
                                        ) : (
                                            <Text fontSize="xs" color="var(--text-muted)">Click to add spec…</Text>
                                        )}
                                    </Box>
                                )}
                            </Field>

                            {/* Subtasks */}
                            {children.length > 0 && (
                                <Box borderTop="1px solid" borderColor="var(--border-primary)" pt={3}>
                                    <Text fontSize="sm" fontWeight="semibold" color="var(--text-secondary)" mb={2}>
                                        Subtasks ({children.length})
                                    </Text>
                                    <VStack align="stretch" gap={1}>
                                        {children.map(child => (
                                            <HStack
                                                key={child.id} p={2} bg="var(--bg-card)" borderRadius="md"
                                                border="1px solid" borderColor="var(--border-primary)" gap={2}
                                            >
                                                <Badge colorScheme={STATUS_COLORS[child.status] || 'gray'} fontSize="2xs">
                                                    {child.status}
                                                </Badge>
                                                <Text fontSize="xs" color="var(--text-secondary)" flex={1} lineClamp={1}>
                                                    {child.title}
                                                </Text>
                                                <Badge
                                                    colorScheme={(KIND_LABELS[child.kind] || { color: 'gray' }).color}
                                                    fontSize="2xs" variant="outline">
                                                    {(KIND_LABELS[child.kind] || { label: child.kind }).label}
                                                </Badge>
                                            </HStack>
                                        ))}
                                    </VStack>
                                </Box>
                            )}

                        </VStack>
                    </Box>
                    )}
                </Box>

                {/* Right: Chat for task refinement */}
                <Box
                    w="420px" flexShrink={0}
                    borderLeft="1px solid" borderColor="var(--border-primary)"
                    display="flex" flexDirection="column"
                    bg="var(--bg-page)"
                >
                    <Box px={4} py={3} borderBottom="1px solid" borderColor="var(--border-primary)">
                        <HStack gap={1}>
                            <Button size="xs" variant={rightTab === 'refine' ? 'solid' : 'ghost'}
                                onClick={() => setRightTab('refine')}>Refine Task</Button>
                            <Button size="xs" variant={rightTab === 'work' ? 'solid' : 'ghost'}
                                colorScheme={task.ext?.role ? 'cyan' : undefined}
                                onClick={() => { setRightTab('work'); setWorkViewKey(k => k + 1); }}
                                title="The conversation of the agent working this ticket (live while it runs)">
                                {task.ext?.role ? `● ${task.ext.role} (live)` : 'Agent run'}
                            </Button>
                        </HStack>
                        <Text fontSize="2xs" color="var(--text-muted)" mt={1}>
                            {rightTab === 'refine'
                                ? 'Chat with AI to refine this task. The current task info is shared as context.'
                                : 'What the agent working this ticket does: its conversation, followed live while a run is going (else the last run).'}
                        </Text>
                    </Box>
                    {rightTab === 'refine' ? (
                        <ChatPanel
                            conversationId={taskConvId}
                            onConversationCreated={setTaskConvId}
                            project={project}
                            taskId={task.id}
                            refinerAgent={refinerAgent}
                            compact
                            placeholder={`Refine task "${form.title}"… (task context is included)`}
                        />
                    ) : (
                        <Box flex={1} minH={0} display="flex" flexDirection="column">
                            <TaskMonitor key={`work-${workViewKey}`} task={task} initialStatus={task.status} autoStart={false} />
                        </Box>
                    )}
                </Box>
            </HStack>
    );
    if (asPage) return panel;
    return createPortal(
        <Box
            position="fixed" inset={0} zIndex={1400}
            display="flex" alignItems="center" justifyContent="center"
            onKeyDown={handleKeyDown}
        >
            <Box position="absolute" inset={0} bg="blackAlpha.600" onClick={closeModal} />
            {panel}
        </Box>,
        document.body,
    );
};

/* Board / Workflow switch of the project page */
type BoardView = 'board' | 'priority' | 'workflow';

const ViewSwitch = ({ view, setView, workflowName }: {
    view: BoardView; setView: (v: BoardView) => void; workflowName?: string;
}) => (
    <HStack gap={0} mr={2} border="1px solid" borderColor="var(--border-secondary)" borderRadius="md" overflow="hidden">
        <Button size="xs" borderRadius={0} variant={view === 'board' ? 'solid' : 'ghost'} onClick={() => setView('board')}>Board</Button>
        <Button size="xs" borderRadius={0} variant={view === 'priority' ? 'solid' : 'ghost'} onClick={() => setView('priority')}
            title="The tickets of a state in the order roles pick them up">Priority</Button>
        <Button size="xs" borderRadius={0} variant={view === 'workflow' ? 'solid' : 'ghost'} onClick={() => setView('workflow')}
            title="How agents work on this project's tickets">
            Workflow{workflowName ? `: ${workflowName}` : ''}
        </Button>
    </HStack>
);

const ProjectView = () => {
    const { name, taskId: pageTaskId } = useParams<{ name: string; taskId?: string }>();
    const navigate = useNavigate();
    const [searchParams, setSearchParams] = useSearchParams();
    const { tasks: wsTasks, isConnected } = useAgentSocket();

    const [project, setProject] = useState<Project | null>(null);
    const [tasks, setTasks] = useState<Task[]>([]);
    // every ticket of the project, the parts of split tickets included
    const [allTasks, setAllTasks] = useState<Task[]>([]);
    const [newTaskTitle, setNewTaskTitle] = useState('');
    const [showNewTask, setShowNewTask] = useState(false);
    const [selectedTask, setSelectedTask] = useState<Task | null>(null);
    const [taskTree, setTaskTree] = useState<Task[]>([]);
    const [convId, setConvId] = useState<string | null>(null);
    const [editModalOpen, setEditModalOpen] = useState(false);
    const [agentChoices, setAgentChoices] = useState<AgentDef[]>([]);
    const [workflow, setWorkflow] = useState<ProjectWorkflow | null>(null);
    const [workflowError, setWorkflowError] = useState('');
    const [showArchived, setShowArchived] = useState(false);
    const [prSync, setPrSync] = useState<{ busy: boolean; msg: string }>({ busy: false, msg: '' });
    const refreshPrs = async () => {
        if (!name) return;
        setPrSync({ busy: true, msg: '' });
        try {
            const r = await syncProjectPrs(name, true);
            setPrSync({ busy: false, msg: r.changed ? `${r.changed} updated` : 'up to date' });
        } catch (e) {
            setPrSync({ busy: false, msg: `failed: ${e instanceof Error ? e.message : String(e)}` });
        }
        window.setTimeout(() => setPrSync(p => p.busy ? p : { busy: false, msg: '' }), 4000);
    };
    // the refiner chat starts collapsed; the choice is remembered
    const [chatOpen, setChatOpenState] = useState(() => localStorage.getItem('acai.projectChatOpen') === '1');
    const setChatOpen = (open: boolean) => {
        setChatOpenState(open);
        localStorage.setItem('acai.projectChatOpen', open ? '1' : '0');
    };
    const viewParam = searchParams.get('view');
    const view: BoardView = viewParam === 'workflow' || viewParam === 'priority' ? viewParam : 'board';
    const setView = (v: BoardView) => setSearchParams(prev => {
        if (v === 'board') prev.delete('view'); else prev.set('view', v);
        return prev;
    }, { replace: true });

    useEffect(() => {
        if (!name) return;
        getProjectWorkflow(name)
            .then(wf => { setWorkflow(wf); setWorkflowError(''); })
            .catch(e => { setWorkflow(null); setWorkflowError(e instanceof Error ? e.message : String(e)); });
    }, [name]);

    useEffect(() => {
        if (!name) return;
        document.title = `${name} - Açaí`;
        getProject(name).then(setProject).catch(() => navigate('/projects'));
    }, [name, navigate]);

    useEffect(() => {
        listAgents().then(setAgentChoices).catch(() => {});
    }, []);

    // PR states (open / merged / closed) come from the forge: read them when
    // the board opens, then every 2 minutes (the server skips calls within a minute)
    useEffect(() => {
        if (!name) return;
        const sync = () => { syncProjectPrs(name).catch(() => {}); };
        sync();
        const timer = window.setInterval(sync, 120_000);
        return () => window.clearInterval(timer);
    }, [name]);

    // The runs the server's dispatcher has going: a claim of the dispatcher
    // with no run behind it is stale (the dot goes hollow)
    const [liveRuns, setLiveRuns] = useState<Set<string> | null>(null);
    // read it again at once when a claim starts or ends
    const claimKey = tasks.filter(t => t.ext?.claimed_by).map(t => `${t.id}:${t.status}`).join(',');
    useEffect(() => {
        let alive = true;
        const poll = () => getTrackerDispatch()
            .then(d => { if (alive) setLiveRuns(new Set((d.runs || []).map(r => r.task_id))); })
            .catch(() => {});
        poll();
        const timer = window.setInterval(poll, 10_000);
        return () => { alive = false; window.clearInterval(timer); };
    }, [claimKey]);

    const handleArchive = useCallback(async (t: Task, archived: boolean) => {
        try {
            const updated = await archiveTicket(t.id, archived);
            setTasks(prev => prev.map(x => x.id === t.id ? updated : x));
        } catch { /* ignore */ }
    }, []);

    const handleArchiveMerged = useCallback(async () => {
        if (!name) return;
        try {
            const { archived } = await archiveMergedTickets(name);
            const ids = new Set(archived);
            setTasks(prev => prev.map(x => ids.has(x.id) ? { ...x, ext: { ...(x.ext || {}), archived: true } } : x));
        } catch { /* ignore */ }
    }, [name]);

    // The ticket's own page (/projects/:name/tickets/:taskId)
    const [pageTask, setPageTask] = useState<Task | null>(null);
    const [pageTree, setPageTree] = useState<Task[]>([]);
    const [pageError, setPageError] = useState('');
    useEffect(() => {
        setPageTask(null); setPageTree([]); setPageError('');
        if (!pageTaskId) return;
        let alive = true;
        getTask(pageTaskId).then(async t => {
            if (!alive) return;
            setPageTask(t);
            try { const tree = await getTaskTree(t.id); if (alive) setPageTree(tree); }
            catch { if (alive) setPageTree([t]); }
        }).catch(e => { if (alive) setPageError(e instanceof Error ? e.message : String(e)); });
        return () => { alive = false; };
    }, [pageTaskId]);
    // live updates of the ticket (state moves, claims) from the board's feed
    useEffect(() => {
        if (!pageTaskId) return;
        const live = tasks.find(t => t.id === pageTaskId);
        // only on a move or a claim: the form is reset when the ticket changes
        if (live) setPageTask(prev => (prev && live.status === prev.status
            && live.ext?.claimed_by === prev.ext?.claimed_by && live.ext?.pr_state === prev.ext?.pr_state ? prev : live));
    }, [tasks, pageTaskId]);
    useEffect(() => {
        if (!pageTask) return;
        const before = document.title;
        document.title = `${pageTask.title} · ${name}`;
        return () => { document.title = before; };
    }, [pageTask, name]);

    // Restore task from URL on mount
    useEffect(() => {
        const taskId = searchParams.get('task');
        if (taskId && !selectedTask) {
            getTask(taskId).then(async (t) => {
                setSelectedTask(t);
                try { setTaskTree(await getTaskTree(t.id)); }
                catch { setTaskTree([t]); }
            }).catch(() => {
                setSearchParams(prev => { prev.delete('task'); return prev; }, { replace: true });
            });
        }
    // eslint-disable-next-line react-hooks/exhaustive-deps
    }, []);

    useEffect(() => {
        if (wsTasks.length > 0) {
            setTasks(wsTasks.filter(t => t.project === name && !t.parent_task));
            setAllTasks(wsTasks.filter(t => t.project === name));
        } else if (!isConnected && name) {
            listTasks({ project: name }).then(all => {
                setAllTasks(all);
                setTasks(all.filter(t => !t.parent_task));
            }).catch(() => {});
        }
    }, [wsTasks, isConnected, name]);

    // A ticket a role is working on (planning, in_progress, reviewing...) stays
    // in the column it was taken from, with a green dot: states that only hold
    // worked tickets get no column.
    const isWorkingTask = (t: Task): WorkingState | null => {
        if (!workflow || !isWorkingOnly(workflow, t.status)) return null;
        const by = t.ext?.claimed_by;
        if (!by) return 'stale';
        if (!by.startsWith('acai-dispatch:')) return 'claimed';
        if (!liveRuns) return 'claimed';            // dispatcher status not read yet
        return liveRuns.has(t.id) ? 'live' : 'stale';
    };
    const WORKING_RANK: Record<WorkingState, number> = { live: 3, claimed: 2, stale: 1 };
    const workingRank = (t: Task) => { const w = isWorkingTask(t); return w ? WORKING_RANK[w] : 0; };
    // a split ticket ranks as its most worked active part
    const rank = (t: Task) => Math.max(workingRank(t), ...activeParts(t).map(workingRank));
    // A ticket waiting on a software role (ci) shows in the role's next column
    // (review) with a badge: the wait gets no column of its own.
    const waitLabel = (t: Task): string | null => {
        const r = workflow && waitingOn(workflow, t.status);
        if (!r) return null;
        return r.action === 'ci' ? 'CI running' : `${r.action || 'check'} running`;
    };
    // A split ticket shows where its active part is (the one being worked on,
    // else the next one not done), with that part drawn under it.
    const isTerminal = (k: string) => !!workflow?.states[k]?.terminal || FINAL_STATUSES.has(k);
    const partsOf = (() => {
        const m = new Map<string, Task[]>();
        for (const t of allTasks) {
            if (!t.parent_task) continue;
            if (!m.has(t.parent_task)) m.set(t.parent_task, []);
            m.get(t.parent_task)!.push(t);
        }
        for (const l of m.values()) l.sort((a, b) => a.created_at.localeCompare(b.created_at));
        return m;
    })();
    const activeParts = (t: Task): Task[] => {
        const parts = (partsOf.get(t.id) || []).filter(c => !isTerminal(c.status));
        if (!parts.length) return [];
        const worked = parts.filter(c => workflow && (isWorkingOnly(workflow, c.status)
                                                      || waitingOn(workflow, c.status)));
        return worked.length ? worked : [parts[0]];
    };
    const partLabel = (parent: Task, c: Task): string => {
        const all = partsOf.get(parent.id) || [];
        return `Part ${all.indexOf(c) + 1}/${all.length}`;
    };
    const columnOf = (t: Task): string => {
        const active = activeParts(t);
        if (active.length) return columnOfTicket(active[0]);
        return columnOfTicket(t);
    };
    const columnOfTicket = (t: Task): string => {
        const waits = workflow && waitingOn(workflow, t.status);
        if (waits) return waits.next;
        if (!workflow || !isWorkingOnly(workflow, t.status)) return t.status;
        const from = t.ext?.claimed_from;
        if (from && workflow.states[from]) return from;
        const role = Object.values(workflow.roles).find(r => r.working === t.status && r.takes.length);
        return role ? role.takes[0] : t.status;
    };

    const archivedCount = tasks.filter(t => t.ext?.archived).length;
    const visibleTasks = showArchived ? tasks : tasks.filter(t => !t.ext?.archived);

    // Columns: the project workflow's states (in order), then any other status
    // in use (so no ticket is ever hidden), final states (done) last.
    const boardColumns = (() => {
        const label = (k: string) => k.replace(/_/g, ' ').replace(/^./, c => c.toUpperCase());
        const cols = workflow
            ? Object.keys(workflow.states)
                .filter(k => !isWorkingOnly(workflow, k) && !waitingOn(workflow, k))
                .map(k => ({ key: k, label: label(k) }))
            : [...COLUMNS];
        const known = new Set(cols.map(c => c.key));
        for (const t of visibleTasks) {
            const c = columnOf(t);
            if (!known.has(c)) { known.add(c); cols.push({ key: c, label: label(c) }); }
        }
        const isFinal = (k: string) => workflow?.states[k]?.terminal || FINAL_STATUSES.has(k);
        return [...cols.filter(c => !isFinal(c.key)), ...cols.filter(c => isFinal(c.key))];
    })();

    const handleCreateTask = async () => {
        const title = newTaskTitle.trim();
        if (!title || !name) return;
        try {
            // a ticket of the project workflow: it starts in the workflow's start state
            const task = await createTicket(name, title);
            setTasks(prev => [task, ...prev]);
            setNewTaskTitle('');
            setShowNewTask(false);
        } catch { /* ignore */ }
    };

    const handleTaskClick = useCallback(async (task: Task) => {
        setSelectedTask(task);
        setSearchParams(prev => { prev.set('task', task.id); return prev; }, { replace: true });
        try {
            const tree = await getTaskTree(task.id);
            setTaskTree(tree);
        } catch {
            setTaskTree([task]);
        }
    }, [setSearchParams]);

    const handleUpdateTask = useCallback(async (id: string, patch: Partial<Task>) => {
        const updated = await updateTask(id, patch);
        setTasks(prev => prev.map(t => t.id === id ? updated : t));
        setSelectedTask(prev => prev?.id === id ? updated : prev);
        setPageTask(prev => prev?.id === id ? updated : prev);
    }, []);

    const handleSaveProject = async (patch: Partial<Project>) => {
        if (!name) return;
        await updateProject(name, patch);
        const p = await getProject(name);
        setProject(p);
        setEditModalOpen(false);
    };

    if (!project) {
        return (
            <Box h="100vh" w="100%" bg="var(--bg-page)" display="flex" alignItems="center" justifyContent="center">
                <Spinner color="var(--accent)" size="lg" />
            </Box>
        );
    }

    if (pageTaskId) {
        const board = `/projects/${encodeURIComponent(project.name)}`;
        return (
            <Box h="100vh" w="100%" bg="var(--bg-page)" display="flex" flexDirection="column" overflow="hidden">
                <HStack px={4} py={3} borderBottom="1px solid" borderColor="var(--border-primary)" flexShrink={0} gap={2}>
                    <IconButton aria-label="Back to the board" onClick={() => navigate(board)}
                        variant="ghost" size="sm" color="var(--text-tertiary)" _hover={{ color: 'var(--text-heading)' }}
                        title="Back to the board">
                        <BackIcon />
                    </IconButton>
                    <Text fontSize="md" fontWeight="semibold" color="var(--text-secondary)" cursor="pointer"
                        _hover={{ textDecoration: 'underline' }} onClick={() => navigate(board)}>
                        {project.name}
                    </Text>
                    <Text color="var(--text-muted)">›</Text>
                    <Heading size="md" color="var(--text-heading)" lineClamp={1} flex={1}>
                        {pageTask?.title || pageTaskId}
                    </Heading>
                    {pageTask && <Badge colorScheme={STATUS_COLORS[pageTask.status] || 'gray'}>{pageTask.status}</Badge>}
                </HStack>
                {pageTask ? (
                    <TaskModal
                        key={pageTask.id}
                        asPage
                        task={pageTask}
                        taskTree={pageTree}
                        agents={agentChoices}
                        project={name}
                        refinerAgent={project.refiner || 'refiner'}
                        workflow={workflow}
                        onUpdate={handleUpdateTask}
                        onClose={() => navigate(board)}
                    />
                ) : (
                    <Box flex={1} display="flex" alignItems="center" justifyContent="center">
                        {pageError
                            ? <Text color="var(--text-muted)">Ticket {pageTaskId} not found ({pageError})</Text>
                            : <Spinner color="var(--accent)" size="lg" />}
                    </Box>
                )}
            </Box>
        );
    }

    return (
        <Box h="100vh" w="100%" bg="var(--bg-page)" display="flex" flexDirection="column" overflow="hidden">
            {/* Header */}
            <HStack
                px={4} py={3}
                borderBottom="1px solid" borderColor="var(--border-primary)"
                bg="var(--bg-page)" flexShrink={0}
            >
                <IconButton
                    aria-label="Back to projects"
                    onClick={() => navigate('/projects')}
                    variant="ghost" size="sm" color="var(--text-tertiary)"
                    _hover={{ color: 'var(--text-heading)' }}
                >
                    <BackIcon />
                </IconButton>
                <HStack gap={2} flex={1}>
                    <Heading size="md" color="var(--text-heading)">{project.name}</Heading>
                    <Badge colorScheme="blue" fontSize="xs" variant="outline">{project.language}</Badge>
                    <Badge colorScheme={project.source === 'clone' ? 'purple' : 'green'} fontSize="xs">
                        {project.source}
                    </Badge>
                </HStack>
                <IconButton
                    aria-label="Edit project"
                    onClick={() => setEditModalOpen(true)}
                    variant="ghost" size="sm" color="var(--text-tertiary)"
                    _hover={{ color: 'var(--text-heading)' }}
                >
                    <PencilIcon />
                </IconButton>
                <Text fontSize="xs" color="var(--text-muted)" fontFamily="mono" maxW="40%" lineClamp={1}>
                    {project.path}
                </Text>
            </HStack>

            {/* Edit modal (portal) */}
            {editModalOpen && (
                <ProjectEditModal
                    project={project}
                    agents={agentChoices}
                    onSave={handleSaveProject}
                    onClose={() => setEditModalOpen(false)}
                />
            )}

            {/* Task Modal (portal) */}
            {selectedTask && (
                <TaskModal
                    task={selectedTask}
                    taskTree={taskTree}
                    agents={agentChoices}
                    project={name}
                    refinerAgent={project.refiner || 'refiner'}
                    workflow={workflow}
                    onUpdate={handleUpdateTask}
                    onClose={() => {
                        setSelectedTask(null);
                        setTaskTree([]);
                        setSearchParams(prev => { prev.delete('task'); return prev; }, { replace: true });
                    }}
                />
            )}

            {/* Main: Kanban + Chat */}
            <HStack flex={1} minH={0} align="stretch" gap={0}>
                {view === 'priority' ? (
                    <Box flex={1} minW={0} display="flex" flexDirection="column">
                        <HStack px={4} pt={3} pb={2} gap={2}>
                            <ViewSwitch view={view} setView={setView} workflowName={workflow?.name} />
                        </HStack>
                        <PriorityView
                            tasks={tasks}
                            workflow={workflow}
                            onPriority={(id, priority) => handleUpdateTask(id, { priority })}
                            onOpen={handleTaskClick}
                        />
                    </Box>
                ) : view === 'workflow' ? (
                    <Box flex={1} minW={0} display="flex" flexDirection="column">
                        <HStack px={4} pt={3} pb={2} gap={2}>
                            <ViewSwitch view={view} setView={setView} workflowName={workflow?.name} />
                        </HStack>
                        <ProjectWorkflowView
                            project={project}
                            tasks={tasks}
                            agents={agentChoices}
                            onWorkflowChanged={setWorkflow}
                            onProjectChanged={() => { if (name) getProject(name).then(setProject).catch(() => {}); }}
                        />
                    </Box>
                ) : (
                /* Kanban Board */
                <Box flex={1} overflowX="auto" overflowY="hidden" display="flex" flexDirection="column">
                    <HStack px={4} pt={3} pb={1} gap={2}>
                        <ViewSwitch view={view} setView={setView} workflowName={workflow?.name} />
                        {!showNewTask ? (
                            <Button size="xs" colorScheme="green" variant="outline" onClick={() => setShowNewTask(true)}>
                                + New Task
                            </Button>
                        ) : (
                            <>
                                <Input
                                    size="xs" placeholder="Task title" bg="var(--bg-card)"
                                    color="var(--text-heading)" borderColor="var(--border-secondary)" flex={1} maxW="300px"
                                    value={newTaskTitle} onChange={e => setNewTaskTitle(e.target.value)}
                                    onKeyDown={e => e.key === 'Enter' && handleCreateTask()}
                                    autoFocus
                                />
                                <Button size="xs" colorScheme="green" onClick={handleCreateTask} disabled={!newTaskTitle.trim()}>
                                    Add
                                </Button>
                                <Button size="xs" variant="ghost" color="var(--text-tertiary)" onClick={() => { setShowNewTask(false); setNewTaskTitle(''); }}>
                                    Cancel
                                </Button>
                            </>
                        )}
                        <HStack gap={1} ml="auto">
                            {prSync.msg && <Text fontSize="2xs" color="var(--text-muted)">{prSync.msg}</Text>}
                            <Button size="xs" variant="ghost" color="var(--text-tertiary)"
                                disabled={prSync.busy} onClick={refreshPrs}
                                title="Read the state of the tickets' pull requests (open / merged / closed) from GitHub now">
                                {prSync.busy ? <Spinner size="xs" /> : '⟳'} Refresh PRs
                            </Button>
                        </HStack>
                        {workflowError && (
                            <Text fontSize="xs" color="red.400" title={workflowError} lineClamp={1}>
                                Workflow not loaded, generic columns shown: {workflowError}
                            </Text>
                        )}
                        {archivedCount > 0 && (
                            <Button size="xs" variant="ghost" color="var(--text-tertiary)"
                                onClick={() => setShowArchived(v => !v)}>
                                {showArchived ? 'Hide archived' : `Show archived (${archivedCount})`}
                            </Button>
                        )}
                    </HStack>
                    <Box flex={1} overflowX="auto" overflowY="hidden" p={4} pt={2}>
                        <HStack gap={3} align="flex-start" h="100%" minW="min-content">
                            {boardColumns.map(col => (
                                <KanbanColumn
                                    key={col.key}
                                    label={col.label}
                                    color={STATUS_COLORS[col.key] || 'gray'}
                                    tasks={visibleTasks.filter(t => columnOf(t) === col.key)
                                        .sort((a, b) => rank(b) - rank(a)
                                            || prRank(a) - prRank(b))}
                                    isWorking={isWorkingTask}
                                    waitLabel={waitLabel}
                                    partsOf={activeParts}
                                    partLabel={partLabel}
                                    onTaskClick={handleTaskClick}
                                    onArchive={handleArchive}
                                    onArchiveMerged={handleArchiveMerged}
                                />
                            ))}
                        </HStack>
                    </Box>
                </Box>
                )}

                {/* Chat Panel: collapsed to a strip by default; kept mounted so a running reply survives collapsing */}
                {!chatOpen && (
                    <Box
                        w="36px" flexShrink={0} cursor="pointer"
                        borderLeft="1px solid" borderColor="var(--border-primary)"
                        bg="var(--bg-page)" _hover={{ bg: 'var(--bg-input)' }}
                        display="flex" flexDirection="column" alignItems="center" pt={3} gap={3}
                        onClick={() => setChatOpen(true)} title="Open the chat with the refiner"
                    >
                        <Text fontSize="sm" color="var(--text-tertiary)">‹</Text>
                        <Text fontSize="sm" fontWeight="semibold" color="var(--text-secondary)"
                            style={{ writingMode: 'vertical-rl' }}>Chat</Text>
                    </Box>
                )}
                <Box
                    w="520px" flexShrink={0}
                    borderLeft="1px solid" borderColor="var(--border-primary)"
                    display={chatOpen ? 'flex' : 'none'} flexDirection="column"
                    bg="var(--bg-page)"
                >
                    <HStack px={4} py={3} borderBottom="1px solid" borderColor="var(--border-primary)" justify="space-between">
                        <Text fontSize="sm" fontWeight="semibold" color="var(--text-secondary)">Chat</Text>
                        <IconButton aria-label="Collapse chat" variant="ghost" size="xs"
                            color="var(--text-tertiary)" _hover={{ color: 'var(--text-heading)' }}
                            onClick={() => setChatOpen(false)} title="Collapse the chat">
                            <Text fontSize="md">›</Text>
                        </IconButton>
                    </HStack>
                    <ChatPanel
                        conversationId={convId}
                        onConversationCreated={setConvId}
                        project={name}
                        refinerAgent={project.refiner || 'refiner'}
                        compact
                    />
                </Box>
            </HStack>
        </Box>
    );
};

export default ProjectView;
