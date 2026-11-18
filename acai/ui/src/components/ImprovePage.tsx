import { useState, useEffect, useCallback } from 'react';
import { Box, VStack, HStack, Text, Heading, Spinner, IconButton, Badge } from '@chakra-ui/react';
import {
    getImproveReport, listProposals, applyProposal, rejectProposal,
    type Proposal, type ImproveReport, type EvalCaseResult,
} from '../services/api';
import Markdown from './Markdown';

const STATUSES = ['pending', 'accepted', 'applied', 'rejected', 'all'] as const;
type StatusFilter = typeof STATUSES[number];

const STATUS_COLOR: Record<string, string> = {
    pending: 'yellow', accepted: 'green', applied: 'blue', rejected: 'red',
};

const fmtTime = (ts: number) => (ts ? new Date(ts * 1000).toLocaleString() : '');

function contentMarkdown(p: Proposal): string {
    if (p.kind === 'system_append') {
        return `Appended to the **${p.agent}** system prompt (under "Learned guidance"):\n\n> `
            + String(p.content).split('\n').join('\n> ');
    }
    return `Overrides for **${p.agent}**:\n\n\`\`\`json\n${JSON.stringify(p.content, null, 2)}\n\`\`\``;
}

const EvalTable = ({ baseline, candidate }: { baseline: EvalCaseResult[]; candidate: EvalCaseResult[] }) => {
    const after = new Map(candidate.map(r => [r.id, r]));
    const mark = (r?: EvalCaseResult) => (r ? (r.passed ? '✔' : `✘ ${r.score.toFixed(2)}`) : '–');
    return (
        <Box as="table" w="100%" fontSize="xs" style={{ borderCollapse: 'collapse' }}>
            <thead>
                <tr>
                    {['case', 'before', 'after', 'why (after)'].map(h => (
                        <Box as="th" key={h} textAlign="left" py={1} px={2} color="var(--text-tertiary)"
                            borderBottom="1px solid var(--border-primary)">{h}</Box>
                    ))}
                </tr>
            </thead>
            <tbody>
                {baseline.map(b => {
                    const c = after.get(b.id);
                    const regressed = b.passed && c && !c.passed;
                    const gained = !b.passed && c?.passed;
                    return (
                        <tr key={b.id}>
                            <Box as="td" py={1} px={2} fontFamily="mono">{b.id}</Box>
                            <Box as="td" py={1} px={2}>{mark(b)}</Box>
                            <Box as="td" py={1} px={2}
                                color={regressed ? 'red.400' : gained ? 'green.400' : undefined}>{mark(c)}</Box>
                            <Box as="td" py={1} px={2} color="var(--text-tertiary)">
                                {c?.failures.join('; ')}
                            </Box>
                        </tr>
                    );
                })}
            </tbody>
        </Box>
    );
};

const ImprovePage = () => {
    const [filter, setFilter] = useState<StatusFilter>('pending');
    const [proposals, setProposals] = useState<Proposal[]>([]);
    const [loading, setLoading] = useState(true);
    const [selected, setSelected] = useState<string | null>(null);
    const [report, setReport] = useState<ImproveReport | null>(null);
    const [days, setDays] = useState(7);
    const [busy, setBusy] = useState(false);
    const [error, setError] = useState('');

    const refresh = useCallback(() => {
        setLoading(true);
        listProposals(filter === 'all' ? undefined : filter)
            .then(setProposals)
            .catch(e => setError(String(e?.message || e)))
            .finally(() => setLoading(false));
    }, [filter]);

    useEffect(() => { document.title = 'Improve — Açaí'; }, []);
    useEffect(() => { refresh(); }, [refresh]);
    useEffect(() => {
        if (selected !== null) return;
        getImproveReport(days).then(setReport).catch(e => setError(String(e?.message || e)));
    }, [selected, days]);

    const current = proposals.find(p => p.id === selected) || null;

    const act = useCallback(async (fn: () => Promise<unknown>) => {
        setBusy(true);
        setError('');
        try {
            await fn();
            refresh();
        } catch (e) {
            setError(e instanceof Error ? e.message : String(e));
        } finally {
            setBusy(false);
        }
    }, [refresh]);

    const onApply = () => current && act(async () => {
        const force = current.status !== 'accepted';
        if (force && !confirm(`This proposal has not passed the eval gate (${current.status}). Apply anyway?`)) return;
        await applyProposal(current.id, force);
    });
    const onReject = () => current && act(async () => {
        const note = prompt('Why reject? (optional)') ?? '';
        await rejectProposal(current.id, note);
    });

    return (
        <Box display="flex" h="100%" overflow="hidden">
            {/* List */}
            <Box w="320px" minW="260px" h="100%" borderRight="1px solid var(--border-primary)"
                display="flex" flexDir="column" bg="var(--bg-surface)">
                <Box px={3} py={3} borderBottom="1px solid var(--border-primary)">
                    <Heading size="sm" color="var(--text-primary)">Self-improvement</Heading>
                    <Text fontSize="xs" color="var(--text-tertiary)">
                        Proposals from the reflector, tested by the eval gate.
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
                    <HStack px={2} py={1.5} borderRadius="sm" cursor="pointer"
                        bg={selected === null ? 'var(--bg-active)' : 'transparent'}
                        _hover={{ bg: 'var(--bg-hover)' }} onClick={() => setSelected(null)}>
                        <Text fontSize="xs" fontWeight={600} color="var(--text-primary)">Run report</Text>
                    </HStack>
                    {loading ? (
                        <Box textAlign="center" py={8}><Spinner size="sm" /></Box>
                    ) : proposals.length === 0 ? (
                        <Text fontSize="xs" color="var(--text-tertiary)" textAlign="center" py={8}>
                            No {filter === 'all' ? '' : filter} proposals.
                        </Text>
                    ) : (
                        <VStack align="stretch" gap={0} mt={1}>
                            {proposals.map(p => (
                                <Box key={p.id} px={2} py={1.5} borderRadius="sm" cursor="pointer"
                                    bg={selected === p.id ? 'var(--bg-active)' : 'transparent'}
                                    _hover={{ bg: 'var(--bg-hover)' }} onClick={() => setSelected(p.id)}>
                                    <HStack justify="space-between">
                                        <Text fontSize="xs" color="var(--text-primary)" truncate>
                                            {p.agent} · {p.kind === 'system_append' ? 'prompt' : 'settings'}
                                        </Text>
                                        <Badge size="xs" colorPalette={STATUS_COLOR[p.status] || 'gray'}>{p.status}</Badge>
                                    </HStack>
                                    <Text fontSize="10px" color="var(--text-tertiary)" truncate>
                                        {p.rationale || p.id}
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
                    <VStack align="stretch" gap={4}>
                        <HStack align="flex-start">
                            <Box flex={1}>
                                <Heading size="sm" color="var(--text-primary)">
                                    {current.kind === 'system_append' ? 'Prompt change' : 'Settings change'} for {current.agent}
                                    {current.model ? ` (${current.model})` : ''}
                                </Heading>
                                <Text fontSize="xs" color="var(--text-tertiary)">
                                    {current.id} · created {fmtTime(current.created)} · updated {fmtTime(current.updated)}
                                </Text>
                            </Box>
                            <Badge colorPalette={STATUS_COLOR[current.status] || 'gray'}>{current.status}</Badge>
                            {current.status !== 'applied' && current.status !== 'rejected' && (
                                <HStack gap={1}>
                                    <IconButton aria-label="Apply" size="xs" variant="outline" disabled={busy}
                                        onClick={onApply}>
                                        <Text fontSize="xs" px={1}>
                                            {current.status === 'accepted' ? 'Apply' : 'Apply anyway…'}
                                        </Text>
                                    </IconButton>
                                    <IconButton aria-label="Reject" size="xs" variant="ghost" disabled={busy}
                                        onClick={onReject}>
                                        <Text fontSize="xs" px={1}>Reject</Text>
                                    </IconButton>
                                </HStack>
                            )}
                        </HStack>

                        <Box>
                            <Markdown content={contentMarkdown(current)} />
                        </Box>
                        {current.rationale && (
                            <Box>
                                <Text fontSize="xs" fontWeight={600} color="var(--text-secondary)">Why</Text>
                                <Text fontSize="sm" color="var(--text-primary)">{current.rationale}</Text>
                            </Box>
                        )}
                        <Box>
                            <Text fontSize="xs" fontWeight={600} color="var(--text-secondary)">Evidence (runs)</Text>
                            <Text fontSize="xs" fontFamily="mono" color="var(--text-primary)">
                                {current.evidence.join(', ')}
                            </Text>
                        </Box>
                        {current.note && (
                            <Box>
                                <Text fontSize="xs" fontWeight={600} color="var(--text-secondary)">Note</Text>
                                <Text fontSize="sm" color="var(--text-primary)">{current.note}</Text>
                            </Box>
                        )}
                        <Box>
                            <Text fontSize="xs" fontWeight={600} color="var(--text-secondary)" mb={1}>Eval gate</Text>
                            {current.eval ? (
                                <VStack align="stretch" gap={2}>
                                    <Text fontSize="sm" color="var(--text-primary)">
                                        <b>{current.eval.decision}</b>: {current.eval.reason}
                                    </Text>
                                    <EvalTable baseline={current.eval.cases.baseline}
                                        candidate={current.eval.cases.candidate} />
                                </VStack>
                            ) : (
                                <Text fontSize="xs" color="var(--text-tertiary)">
                                    Not evaluated yet. Run the Self-Improve workflow to test it.
                                </Text>
                            )}
                        </Box>
                    </VStack>
                ) : (
                    <VStack align="stretch" gap={3}>
                        <HStack>
                            <Heading size="sm" color="var(--text-primary)" flex={1}>Run report</Heading>
                            {[1, 7, 30, 0].map(d => (
                                <Box key={d} as="button" px={2} py={0.5} borderRadius="md" fontSize="xs"
                                    bg={days === d ? 'var(--bg-active)' : 'transparent'}
                                    color={days === d ? 'var(--text-primary)' : 'var(--text-tertiary)'}
                                    _hover={{ bg: 'var(--bg-hover)' }} onClick={() => setDays(d)}>
                                    {d === 0 ? 'all' : `${d}d`}
                                </Box>
                            ))}
                        </HStack>
                        {report ? <Markdown content={report.markdown} /> : <Spinner size="sm" />}
                    </VStack>
                )}
            </Box>
        </Box>
    );
};

export default ImprovePage;
