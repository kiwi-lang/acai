import { useState, useEffect, useCallback } from 'react';
import { Link } from 'react-router-dom';
import { Box, VStack, HStack, Text, Heading, Spinner, Badge, Button, Textarea } from '@chakra-ui/react';
import {
    listApprovals, answerApproval, dismissApproval, type Approval,
} from '../services/api';

const STATUSES = ['pending', 'resumed', 'answered', 'failed', 'dismissed', 'all'] as const;
type StatusFilter = typeof STATUSES[number];

const STATUS_COLOR: Record<string, string> = {
    pending: 'yellow', answered: 'blue', resumed: 'green', failed: 'red', dismissed: 'gray',
};

const fmtTime = (ts?: number | null) => (ts ? new Date(ts * 1000).toLocaleString() : '');

function age(ts: number): string {
    const s = Math.max(0, Date.now() / 1000 - ts);
    if (s < 60) return `${Math.round(s)} s`;
    if (s < 3600) return `${Math.round(s / 60)} min`;
    if (s < 86400) return `${Math.round(s / 3600)} h`;
    return `${Math.round(s / 86400)} d`;
}

function originText(a: Approval): string {
    const o = a.origin || ({} as Approval['origin']);
    const parts = [o.workflow || o.graph, o.agent && `agent ${o.agent}`, o.project && `project ${o.project}`];
    return parts.filter(Boolean).join(' · ');
}

const ApprovalsPage = () => {
    const [filter, setFilter] = useState<StatusFilter>('pending');
    const [items, setItems] = useState<Approval[]>([]);
    const [loading, setLoading] = useState(true);
    const [selected, setSelected] = useState<string | null>(null);
    const [text, setText] = useState('');
    const [busy, setBusy] = useState(false);
    const [error, setError] = useState('');

    const refresh = useCallback((quiet = false) => {
        if (!quiet) setLoading(true);
        listApprovals(filter === 'all' ? undefined : filter)
            .then(list => {
                setItems(list);
                setSelected(cur => (cur && list.some(a => a.id === cur)) ? cur : (list[0]?.id ?? null));
            })
            .catch(e => setError(String(e?.message || e)))
            .finally(() => setLoading(false));
    }, [filter]);

    useEffect(() => { document.title = 'Approvals — Açaí'; }, []);
    useEffect(() => { refresh(); }, [refresh]);
    useEffect(() => {
        const t = setInterval(() => refresh(true), 5000);
        return () => clearInterval(t);
    }, [refresh]);
    useEffect(() => { setText(''); setError(''); }, [selected]);

    const current = items.find(a => a.id === selected) || null;

    const act = useCallback(async (fn: () => Promise<unknown>) => {
        setBusy(true);
        setError('');
        try {
            await fn();
            refresh(true);
        } catch (e) {
            setError(e instanceof Error ? e.message : String(e));
        } finally {
            setBusy(false);
        }
    }, [refresh]);

    const answer = (value: string) => current && value.trim()
        && act(() => answerApproval(current.id, value.trim()));
    const dismiss = () => current && act(async () => {
        const note = prompt('Dismiss without resuming the run? Optional note:');
        if (note === null) return;
        await dismissApproval(current.id, note);
    });

    return (
        <Box display="flex" h="100%" overflow="hidden">
            {/* List */}
            <Box w="340px" minW="260px" h="100%" borderRight="1px solid var(--border-primary)"
                display="flex" flexDir="column" bg="var(--bg-surface)">
                <Box px={3} py={3} borderBottom="1px solid var(--border-primary)">
                    <Heading size="sm" color="var(--text-primary)">Approvals</Heading>
                    <Text fontSize="xs" color="var(--text-tertiary)">
                        Runs waiting for an answer nobody was there to give. Answering resumes the run.
                    </Text>
                    <HStack gap={1} mt={2} flexWrap="wrap">
                        {STATUSES.map(s => (
                            <Box key={s} as="button" px={2} py={0.5} borderRadius="md" fontSize="xs"
                                bg={filter === s ? 'var(--bg-active)' : 'transparent'}
                                color={filter === s ? 'var(--text-primary)' : 'var(--text-tertiary)'}
                                _hover={{ bg: 'var(--bg-hover)' }}
                                onClick={() => { setFilter(s); setSelected(null); }}>
                                {s}
                            </Box>
                        ))}
                    </HStack>
                </Box>
                <Box flex={1} overflowY="auto" p={2}>
                    {loading ? (
                        <Box textAlign="center" py={8}><Spinner size="sm" /></Box>
                    ) : items.length === 0 ? (
                        <Text fontSize="xs" color="var(--text-tertiary)" textAlign="center" py={8}>
                            {filter === 'pending' ? 'Nothing is waiting.' : `No ${filter === 'all' ? '' : filter} approvals.`}
                        </Text>
                    ) : (
                        <VStack align="stretch" gap={0}>
                            {items.map(a => (
                                <Box key={a.id} px={2} py={1.5} borderRadius="sm" cursor="pointer"
                                    bg={selected === a.id ? 'var(--bg-active)' : 'transparent'}
                                    _hover={{ bg: 'var(--bg-hover)' }} onClick={() => setSelected(a.id)}>
                                    <HStack justify="space-between">
                                        <Text fontSize="xs" color="var(--text-primary)" truncate>
                                            {a.kind === 'approval' ? (a.tool || 'Approve') : 'Question'}
                                            {' · '}{originText(a) || a.conversation}
                                        </Text>
                                        <Badge size="xs" colorPalette={STATUS_COLOR[a.status] || 'gray'}>{a.status}</Badge>
                                    </HStack>
                                    <Text fontSize="10px" color="var(--text-tertiary)" truncate>
                                        {age(a.created)} ago · {a.message.split('\n')[0]}
                                    </Text>
                                </Box>
                            ))}
                        </VStack>
                    )}
                </Box>
            </Box>

            {/* Detail */}
            <Box flex={1} h="100%" overflowY="auto" p={5}>
                {error && (
                    <Box mb={3} p={2} borderLeft="3px solid" borderColor="red.400" bg="red.900/20">
                        <Text fontSize="xs" color="red.300">{error}</Text>
                    </Box>
                )}
                {current ? (
                    <VStack align="stretch" gap={4} maxW="900px">
                        <HStack align="flex-start">
                            <Box flex={1}>
                                <Heading size="sm" color="var(--text-primary)">
                                    {current.kind === 'approval' ? 'Approval needed' : 'Question'}
                                    {current.tool ? `: ${current.tool}` : ''}
                                </Heading>
                                <Text fontSize="xs" color="var(--text-tertiary)">
                                    {originText(current)} · parked {fmtTime(current.created)} ({current.reason})
                                </Text>
                            </Box>
                            <Badge colorPalette={STATUS_COLOR[current.status] || 'gray'}>{current.status}</Badge>
                        </HStack>

                        <Box p={3} borderRadius="md" bg="var(--bg-surface)" border="1px solid var(--border-primary)">
                            <Text fontSize="sm" color="var(--text-primary)" whiteSpace="pre-wrap">{current.message}</Text>
                        </Box>
                        {current.args !== undefined && current.args !== null && (
                            <Box>
                                <Text fontSize="xs" fontWeight={600} color="var(--text-secondary)" mb={1}>Arguments</Text>
                                <Box as="pre" p={2} fontSize="xs" borderRadius="md" bg="var(--bg-surface)"
                                    border="1px solid var(--border-primary)" overflowX="auto" whiteSpace="pre-wrap">
                                    {JSON.stringify(current.args, null, 2)}
                                </Box>
                            </Box>
                        )}
                        {current.context && (
                            <Box>
                                <Text fontSize="xs" fontWeight={600} color="var(--text-secondary)">Context</Text>
                                <Text fontSize="xs" color="var(--text-primary)" whiteSpace="pre-wrap">{current.context}</Text>
                            </Box>
                        )}

                        {current.status === 'pending' ? (
                            <VStack align="stretch" gap={2}>
                                <HStack gap={2} flexWrap="wrap">
                                    {current.kind === 'approval' ? (
                                        <>
                                            <Button size="sm" colorPalette="green" disabled={busy}
                                                onClick={() => answer('yes')}>Approve</Button>
                                            {current.options.some(o => o.id === 'always') && (
                                                <Button size="sm" colorPalette="green" variant="outline" disabled={busy}
                                                    title="Approve, and save a rule so this kind of call no longer asks"
                                                    onClick={() => answer('always')}>Always allow</Button>
                                            )}
                                            <Button size="sm" colorPalette="red" variant="outline" disabled={busy}
                                                onClick={() => answer(text.trim() ? `no: ${text.trim()}` : 'no')}>Deny</Button>
                                        </>
                                    ) : current.options.map(o => (
                                        <Button key={o.id} size="sm" variant="outline" disabled={busy}
                                            onClick={() => answer(o.label)}>{o.label}</Button>
                                    ))}
                                    <Box flex={1} />
                                    <Button size="sm" variant="ghost" disabled={busy} onClick={dismiss}>Dismiss</Button>
                                </HStack>
                                {(current.kind === 'approval' || current.allow_free_text) && (
                                    <HStack align="flex-start" gap={2}>
                                        <Textarea size="sm" rows={2} value={text} onChange={e => setText(e.target.value)}
                                            placeholder={current.kind === 'approval'
                                                ? 'Optional reason, sent with a denial'
                                                : 'Your answer'} />
                                        {current.kind !== 'approval' && (
                                            <Button size="sm" disabled={busy || !text.trim()}
                                                onClick={() => answer(text)}>Send</Button>
                                        )}
                                    </HStack>
                                )}
                                <Text fontSize="xs" color="var(--text-tertiary)">
                                    The run continues in the background; follow it in the conversation.
                                </Text>
                            </VStack>
                        ) : (
                            <Box>
                                <Text fontSize="xs" fontWeight={600} color="var(--text-secondary)">Answer</Text>
                                <Text fontSize="sm" color="var(--text-primary)">
                                    {current.answer ?? '—'} {current.answered_at ? `(${fmtTime(current.answered_at)})` : ''}
                                </Text>
                            </Box>
                        )}

                        <HStack gap={4} fontSize="xs">
                            <Link to={`/conversations/${current.conversation}`}>
                                <Text color="blue.400" fontSize="xs">Open the conversation →</Text>
                            </Link>
                            {current.resume_audit && (
                                <Text color="var(--text-tertiary)" fontFamily="mono">run {current.resume_audit}</Text>
                            )}
                        </HStack>

                        {current.history?.length > 0 && (
                            <Box>
                                <Text fontSize="xs" fontWeight={600} color="var(--text-secondary)" mb={1}>History</Text>
                                {current.history.map((h, i) => (
                                    <Text key={i} fontSize="xs" color="var(--text-tertiary)">
                                        {fmtTime(h.ts)} · {h.status}{h.note ? ` · ${h.note}` : ''}
                                    </Text>
                                ))}
                            </Box>
                        )}
                    </VStack>
                ) : (
                    <Text fontSize="sm" color="var(--text-tertiary)">
                        {loading ? '' : 'Select an approval.'}
                    </Text>
                )}
            </Box>
        </Box>
    );
};

export default ApprovalsPage;
