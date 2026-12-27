import { useCallback, useEffect, useState } from 'react';
import { Box, VStack, HStack, Text, Badge, Button, NativeSelect, Textarea, Link } from '@chakra-ui/react';
import {
    getTrackerTask, claimTask, transitionTask, addTaskNote,
    type ProjectWorkflow, type TrackerTaskView,
} from '../services/api';
import type { Task } from '../services/types';
import Markdown from './Markdown';

const NOTE_COLORS: Record<string, string> = {
    transition: 'gray', plan: 'blue', run: 'cyan', review: 'purple', publish: 'green', comment: 'yellow',
};

const checkColor = (c: string) => {
    const v = (c || '').toUpperCase();
    if (v === 'SUCCESS' || v === 'NEUTRAL' || v === 'SKIPPED') return 'green';
    if (v === 'FAILURE' || v === 'ERROR' || v === 'CANCELLED' || v === 'TIMED_OUT') return 'red';
    return 'yellow';
};

/** Workflow side of a ticket: role, branch, PR + CI, actions, history. */
const TrackerPanel = ({ task, project, workflow, onRunRole, onWatch }: {
    task: Task;
    project: string;
    workflow: ProjectWorkflow;
    /** claim done: start the run (the modal's monitor) */
    onRunRole: () => void;
    /** open the agent conversation (live while a run is going) */
    onWatch?: () => void;
}) => {
    const [view, setView] = useState<TrackerTaskView | null>(null);
    const [busy, setBusy] = useState(false);
    const [error, setError] = useState('');
    const [comment, setComment] = useState('');
    const [finishTo, setFinishTo] = useState('');
    const [moveTo, setMoveTo] = useState('');

    const load = useCallback(async (pr = false) => {
        try {
            setView(await getTrackerTask(task.id, pr));
        } catch (e: any) {
            setError(String(e?.message || e));
        }
    }, [task.id]);

    // the PR (gh call) once, the notes every 5 s
    useEffect(() => { load(true); }, [load]);
    useEffect(() => {
        const t = setInterval(() => load(false).catch(() => {}), 5000);
        return () => clearInterval(t);
    }, [load]);

    const live = view?.task || task;   // the modal's task is a snapshot
    const status = live.status;
    const ext = live.ext || {};
    const currentRole = ext.role ? workflow.roles[ext.role] : undefined;
    const waitingRoles = Object.entries(workflow.roles).filter(([, r]) => r.takes.includes(status));

    const act = async (fn: () => Promise<unknown>) => {
        setBusy(true); setError('');
        try { await fn(); await load(false); }
        catch (e: any) { setError(String(e?.message || e)); }
        finally { setBusy(false); }
    };

    const runRole = (role: string) => act(async () => {
        await claimTask(project, role, task.id, `ui:${role}`);
        onRunRole();
    });

    const pr = view?.pr;
    const notes = view?.notes || [];

    return (
        <Box borderTop="1px solid" borderBottom="1px solid" borderColor="var(--border-primary)" py={3}>
            <HStack justify="space-between" mb={2}>
                <Text fontSize="sm" fontWeight="semibold" color="var(--text-secondary)">
                    Workflow <Text as="span" fontWeight="normal" color="var(--text-muted)">{workflow.name}</Text>
                </Text>
                <HStack gap={1}>
                    {(ext.labels || []).map((l: string) => (
                        <Badge key={l} fontSize="2xs" variant="outline">{l}</Badge>
                    ))}
                </HStack>
            </HStack>

            <VStack align="stretch" gap={2} fontSize="xs">
                <HStack gap={2} wrap="wrap">
                    <Badge colorScheme="blue">{status}</Badge>
                    <Text color="var(--text-muted)">{workflow.states[status]?.description}</Text>
                </HStack>
                {currentRole && ext.role && (
                    <Text color="var(--text-secondary)">
                        Being worked by <b>{ext.role}</b> ({currentRole.runner === 'acai' ? `ACAI agent ${currentRole.agent}` : 'external agent'})
                        {ext.claimed_by ? <> · {ext.claimed_by}</> : null}
                        {ext.claimed_at ? <> · since {new Date(ext.claimed_at).toLocaleTimeString()}</> : null}
                    </Text>
                )}
                {ext.branch && (
                    <Text color="var(--text-secondary)">
                        Branch <Text as="span" fontFamily="mono">{ext.branch}</Text>
                        {ext.base ? <> from <Text as="span" fontFamily="mono">{ext.base}</Text></> : null}
                    </Text>
                )}
                {(pr || ext.pr_url) && (
                    <HStack gap={2} wrap="wrap">
                        <Link href={pr?.url || ext.pr_url} target="_blank" color="var(--accent)">
                            PR #{pr?.number || ext.pr_number}
                        </Link>
                        {pr && <Badge fontSize="2xs" colorScheme={pr.state === 'OPEN' ? 'green' : pr.state === 'MERGED' ? 'purple' : 'gray'}>{pr.state}{pr.isDraft ? ' (draft)' : ''}</Badge>}
                        {pr?.reviewDecision && <Badge fontSize="2xs">{pr.reviewDecision}</Badge>}
                        {(pr?.checks || []).map(c => (
                            <Link key={c.name} href={c.url} target="_blank">
                                <Badge fontSize="2xs" colorScheme={checkColor(c.conclusion || c.status)} variant="subtle">
                                    {c.name}: {(c.conclusion || c.status || '?').toLowerCase()}
                                </Badge>
                            </Link>
                        ))}
                    </HStack>
                )}

                {/* Actions */}
                <HStack gap={2} wrap="wrap" pt={1}>
                    {onWatch && (
                        <Button size="xs" colorScheme={currentRole && ext.role ? 'cyan' : 'gray'} variant={currentRole && ext.role ? 'solid' : 'outline'} onClick={onWatch}>
                            {currentRole && ext.role ? 'Watch live' : 'Agent conversation'}
                        </Button>
                    )}
                    {waitingRoles.map(([name, r]) => r.runner === 'acai' ? (
                        <Button key={name} size="xs" colorScheme="green" loading={busy} disabled={busy}
                            onClick={() => runRole(name)} title={r.goal}>
                            Run {name} ({r.agent})
                        </Button>
                    ) : (
                        <Badge key={name} fontSize="2xs" colorScheme="purple" variant="outline" title={r.goal}>
                            waiting for {name}{r.model ? ` (${r.model})` : ''}
                        </Badge>
                    ))}
                    {currentRole && ext.role && (
                        <HStack gap={1}>
                            <NativeSelect.Root size="xs" width="190px">
                                <NativeSelect.Field value={finishTo} onChange={e => setFinishTo(e.target.value)}
                                    bg="var(--bg-input)" color="var(--text-heading)" title={`Finish ${ext.role}: where the ticket goes next`}>
                                    <option value="">{ext.role}: finish → …</option>
                                    {Object.entries(workflow.targets || {}).map(([s, owner]) => (
                                        <option key={s} value={s}>{s}{owner ? ` (${owner})` : ''}{s === currentRole.next ? ' — default' : ''}</option>
                                    ))}
                                </NativeSelect.Field>
                            </NativeSelect.Root>
                            {finishTo && (
                                <Button size="xs" variant="outline" loading={busy} disabled={busy}
                                    onClick={() => act(() => transitionTask(task.id, { outcome: finishTo, comment }).then(() => { setFinishTo(''); setComment(''); }))}>
                                    Finish
                                </Button>
                            )}
                        </HStack>
                    )}
                    <NativeSelect.Root size="xs" width="160px">
                        <NativeSelect.Field value={moveTo} onChange={e => setMoveTo(e.target.value)}
                            bg="var(--bg-input)" color="var(--text-heading)">
                            <option value="">Move to…</option>
                            {Object.keys(workflow.states).filter(s => s !== status).map(s => (
                                <option key={s} value={s}>{s}</option>
                            ))}
                        </NativeSelect.Field>
                    </NativeSelect.Root>
                    {moveTo && (
                        <Button size="xs" variant="ghost" disabled={busy}
                            onClick={() => act(() => transitionTask(task.id, { to: moveTo, comment }).then(() => { setMoveTo(''); setComment(''); }))}>
                            Move
                        </Button>
                    )}
                </HStack>
                {error && <Text color="var(--text-error, #e53e3e)">{error}</Text>}

                {/* History */}
                <Text fontSize="xs" fontWeight="medium" color="var(--text-tertiary)" pt={2}>
                    History ({notes.length})
                </Text>
                <VStack align="stretch" gap={2}>
                    {notes.map(n => n.kind === 'transition' ? (
                        <Text key={n.id} fontSize="2xs" color="var(--text-muted)">
                            {new Date(n.created_at + (n.created_at.includes('+') ? '' : 'Z')).toLocaleString()} · {n.author || '?'} · {n.body}
                        </Text>
                    ) : (
                        <Box key={n.id} p={2} bg="var(--bg-input)" borderRadius="md" border="1px solid" borderColor="var(--border-secondary)">
                            <HStack gap={2} mb={1}>
                                <Badge fontSize="2xs" colorScheme={NOTE_COLORS[n.kind] || 'gray'}>{n.kind}</Badge>
                                <Text fontSize="2xs" color="var(--text-secondary)">{n.author}{n.role ? ` (${n.role})` : ''}</Text>
                                <Text fontSize="2xs" color="var(--text-muted)">
                                    {new Date(n.created_at + (n.created_at.includes('+') ? '' : 'Z')).toLocaleString()}
                                </Text>
                            </HStack>
                            <Box fontSize="xs" maxH="320px" overflowY="auto"><Markdown content={n.body} /></Box>
                        </Box>
                    ))}
                </VStack>
                <HStack align="flex-end" gap={2}>
                    <Textarea size="xs" rows={2} value={comment} onChange={e => setComment(e.target.value)}
                        placeholder="Comment (also attached to an outcome or a move)…"
                        bg="var(--bg-input)" color="var(--text-heading)" />
                    <Button size="xs" disabled={!comment.trim() || busy}
                        onClick={() => act(() => addTaskNote(task.id, comment.trim()).then(() => setComment('')))}>
                        Comment
                    </Button>
                </HStack>
            </VStack>
        </Box>
    );
};

export default TrackerPanel;
