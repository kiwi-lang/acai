import { useCallback, useEffect, useState } from 'react';
import { Box, VStack, HStack, Text, Badge, Button, NativeSelect, Textarea, Link } from '@chakra-ui/react';
import {
    getTrackerTask, claimTask, transitionTask, addTaskNote, getTicketRuns,
    type ProjectWorkflow, type TrackerTaskView, type TicketRun,
} from '../services/api';
import type { Task } from '../services/types';
import Markdown from './Markdown';

const NOTE_COLORS: Record<string, string> = {
    transition: 'gray', plan: 'blue', run: 'cyan', review: 'purple', publish: 'green', comment: 'yellow',
};

/** An error (a traceback, an exception, a failed call) or a question to a person
 *  (a line ending with "?" outside code), read from a note's text. */
export const noteFlag = (body: string): 'error' | 'question' | null => {
    const text = (body || '').replace(/```[\s\S]*?```/g, '').replace(/`[^`\n]*`/g, '');
    if (/^\s*(Traceback \(most recent call last\)|[A-Z]\w*(Error|Exception)\b:|Failed: |error: |fatal: )/m.test(body || '')
        || /\b(RuntimeError|LLMRequestError|TimeoutError)\b/.test(body || '')) return 'error';
    if (/\?\s*$/m.test(text) || /^\s*(questions?|open questions?)\s*:/im.test(text)) return 'question';
    return null;
};

const FLAG_STYLE = {
    error: { color: 'red', label: 'error' },
    question: { color: 'orange', label: 'question' },
} as const;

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
    /** open an agent conversation: a saved run (1-based), else the live / last one */
    onWatch?: (run?: number) => void;
}) => {
    const [view, setView] = useState<TrackerTaskView | null>(null);
    const [busy, setBusy] = useState(false);
    const [error, setError] = useState('');
    const [comment, setComment] = useState('');
    const [finishTo, setFinishTo] = useState('');
    const [moveTo, setMoveTo] = useState('');
    const [runs, setRuns] = useState<{ runs: TicketRun[]; live: TicketRun | null }>({ runs: [], live: null });
    const [runsState, setRunsState] = useState<'loading' | 'ok' | 'error'>('loading');
    // history: from the latest comment on, plus `older` entries before it
    const [older, setOlder] = useState(0);

    const load = useCallback(async (pr = false) => {
        try {
            setView(await getTrackerTask(task.id, pr));
            getTicketRuns(task.id)
                .then(r => { setRuns(r); setRunsState('ok'); })
                .catch(() => setRunsState(st => (st === 'ok' ? st : 'error')));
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
    // from the second latest message (plan, review, run summary...: any note but
    // a state move) on; `older` more entries on demand
    // state moves and context updates are one-line timeline entries, not messages
    const isLine = (n: { kind: string }) => n.kind === 'transition' || n.kind === 'context';
    const messageIdx = notes.flatMap((n, i) => (isLine(n) ? [] : [i]));
    const windowStart = messageIdx.length >= 2 ? messageIdx[messageIdx.length - 2] : (messageIdx[0] ?? 0);
    const firstShown = Math.max(0, windowStart - older);
    const shownNotes = notes.slice(firstShown);
    // the latest error / question before the window stays in sight
    const pinned = (() => {
        for (let i = firstShown - 1; i >= 0; i--) {
            const n = notes[i];
            if (!isLine(n) && noteFlag(n.body)) return n;
        }
        return null;
    })();
    const when = (s?: string) => s ? new Date(s + (/[+Z]/.test(s.slice(10)) ? '' : 'Z')).toLocaleString() : '';
    const duration = (a?: string, b?: string) => {
        if (!a || !b) return '';
        const ms = new Date(b).getTime() - new Date(a).getTime();
        if (!(ms > 0)) return '';
        const m = Math.round(ms / 60000);
        return m < 60 ? `${m} min` : `${Math.floor(m / 60)} h ${m % 60} min`;
    };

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
                        {pr && <Badge fontSize="2xs" color="white" bg={pr.isDraft ? '#59636e' : pr.state === 'OPEN' ? '#1f883d' : pr.state === 'MERGED' ? '#8250df' : '#cf222e'}>{pr.state}{pr.isDraft ? ' (draft)' : ''}</Badge>}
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
                    {onWatch && runs.live && (
                        <Button size="xs" colorScheme="cyan" onClick={() => onWatch()}>
                            Watch live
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
                            {(workflow.targets ? Object.keys(workflow.targets) : Object.keys(workflow.states)).filter(s => s !== status).map(s => (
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

                {/* Agent conversations: every run of an agent on the ticket */}
                <Text fontSize="xs" fontWeight="medium" color="var(--text-tertiary)" pt={2}>
                    Agent conversations ({runs.runs.length + (runs.live ? 1 : 0)})
                </Text>
                {runs.runs.length === 0 && !runs.live ? (
                    <Text fontSize="2xs" color="var(--text-muted)">
                        {runsState === 'ok' ? 'No agent has run on this ticket yet.'
                            : runsState === 'error' ? 'The list of runs is not available (the server needs a restart for it).'
                            : 'Loading…'}
                    </Text>
                ) : (
                    <VStack align="stretch" gap={1}>
                        {[...(runs.live ? [runs.live] : []), ...[...runs.runs].reverse()].map(r => {
                            const isLive = runs.live === r;
                            return (
                                <HStack key={`${r.run}-${isLive}`} gap={2} px={2} py={1} borderRadius="md" cursor={onWatch ? 'pointer' : undefined}
                                    bg="var(--bg-input)" border="1px solid" borderColor={isLive ? 'var(--accent)' : 'var(--border-secondary)'}
                                    _hover={onWatch ? { borderColor: 'var(--accent)' } : undefined}
                                    onClick={() => onWatch?.(isLive ? undefined : r.run)}
                                    title={isLive ? 'Follow the live run' : `Open run ${r.run}'s conversation`}>
                                    <Text fontSize="2xs" fontFamily="mono" color="var(--text-muted)" w="38px">#{r.run}</Text>
                                    {isLive
                                        ? <Badge fontSize="2xs" colorScheme="cyan">live</Badge>
                                        : r.end_state && <Badge fontSize="2xs" colorScheme={r.end_state === workflow.error_state ? 'red' : 'gray'} variant="outline"
                                            title="The ticket's state when the run ended">→ {r.end_state}</Badge>}
                                    <Text fontSize="xs" color="var(--text-secondary)" fontWeight="medium">{r.role || 'run'}</Text>
                                    <Text fontSize="2xs" color="var(--text-muted)" flex={1} minW={0} lineClamp={1}>
                                        {[r.agent, r.claimed_by && r.claimed_by !== r.agent ? r.claimed_by : '', r.provider].filter(Boolean).join(' · ')}
                                    </Text>
                                    <Text fontSize="2xs" color="var(--text-muted)" whiteSpace="nowrap"
                                        title={r.inferred ? 'Run saved before run details were recorded: start read from the claim note' : undefined}>
                                        {when(r.started_at || r.ended_at)}{duration(r.started_at, r.ended_at) ? ` · ${duration(r.started_at, r.ended_at)}` : ''}
                                    </Text>
                                    <Text fontSize="2xs" color="var(--text-muted)" whiteSpace="nowrap">
                                        {r.messages} msg{r.tool_calls ? ` · ${r.tool_calls} tools` : ''}
                                    </Text>
                                </HStack>
                            );
                        })}
                    </VStack>
                )}

                {/* History: from the latest comment on; older entries on demand */}
                <HStack pt={2} gap={2}>
                    <Text fontSize="xs" fontWeight="medium" color="var(--text-tertiary)">
                        History ({notes.length})
                    </Text>
                    {older > 0 && (
                        <Button size="2xs" variant="ghost" color="var(--text-muted)" onClick={() => setOlder(0)}>
                            Show latest only
                        </Button>
                    )}
                </HStack>
                {firstShown > 0 && (
                    <Button size="2xs" variant="outline" alignSelf="flex-start" color="var(--text-secondary)"
                        onClick={() => setOlder(o => o + 10)}>
                        Load older history ({firstShown} more)
                    </Button>
                )}
                <VStack align="stretch" gap={2}>
                    {[...(pinned ? [pinned] : []), ...shownNotes].map(n => isLine(n) ? (
                        <Text key={n.id} fontSize="2xs" color="var(--text-muted)">
                            {new Date(n.created_at + (n.created_at.includes('+') ? '' : 'Z')).toLocaleString()} · {n.author || '?'} · {n.body}
                        </Text>
                    ) : (
                        <Box key={`${n.id}${n === pinned ? '-pinned' : ''}`} p={2} bg="var(--bg-input)" borderRadius="md" border="1px solid"
                            borderColor={noteFlag(n.body) === 'error' ? '#e53e3e' : noteFlag(n.body) === 'question' ? '#dd6b20' : 'var(--border-secondary)'}>
                            <HStack gap={2} mb={1}>
                                <Badge fontSize="2xs" colorScheme={NOTE_COLORS[n.kind] || 'gray'}>{n.kind}</Badge>
                                {noteFlag(n.body) && (
                                    <Badge fontSize="2xs" colorPalette={FLAG_STYLE[noteFlag(n.body)!].color} variant="solid">
                                        {FLAG_STYLE[noteFlag(n.body)!].label}
                                    </Badge>
                                )}
                                {n === pinned && (
                                    <Text fontSize="2xs" color="var(--text-muted)" fontStyle="italic">earlier, kept in sight</Text>
                                )}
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
