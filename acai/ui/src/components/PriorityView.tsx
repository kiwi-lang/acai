/**
 * The tickets of one state in the order a role picks them up: highest
 * priority first, then the oldest (the work queue's claim order).  Drag a
 * row, or use its arrows, to reorder: the moved ticket gets a priority that
 * puts it between its new neighbours when one exists (ties go to the oldest);
 * otherwise the list is renumbered (10, 20... from the bottom up).
 */
import { useMemo, useState } from 'react';
import { Badge, Box, Button, HStack, IconButton, NativeSelect, Text, VStack } from '@chakra-ui/react';
import type { Task } from '../services/types';
import type { ProjectWorkflow } from '../services/api';
import { isWorkingOnly } from './ProjectWorkflowView';

/** the work queue's claim order: priority descending, then oldest first */
export const claimOrder = (a: Task, b: Task) =>
    (b.priority - a.priority) || a.created_at.localeCompare(b.created_at);

const STEP = 10;

interface Props {
    tasks: Task[];
    workflow: ProjectWorkflow | null;
    /** save a ticket's new priority */
    onPriority: (id: string, priority: number) => Promise<void>;
    onOpen: (t: Task) => void;
}

const PriorityView = ({ tasks, workflow, onPriority, onOpen }: Props) => {
    // states a role takes tickets from (where the order matters), the default state first
    const states = useMemo(() => {
        if (!workflow) return ['backlog'];
        const taken = new Set(Object.values(workflow.roles).flatMap(r => r.takes || []));
        const all = Object.keys(workflow.states).filter(s => !isWorkingOnly(workflow, s));
        const first = workflow.default_state && all.includes(workflow.default_state) ? [workflow.default_state] : [];
        return [...first, ...all.filter(s => taken.has(s) && !first.includes(s)),
                ...all.filter(s => !taken.has(s) && !first.includes(s))];
    }, [workflow]);
    const [state, setState] = useState<string>('');
    const shown = state || states[0] || 'backlog';
    const takers = workflow
        ? Object.entries(workflow.roles).filter(([, r]) => (r.takes || []).includes(shown)).map(([n]) => n)
        : [];

    const byId = useMemo(() => new Map(tasks.map(t => [t.id, t])), [tasks]);
    const server = useMemo(() => tasks.filter(t => t.status === shown && !t.ext?.archived).sort(claimOrder),
        [tasks, shown]);
    // the order being saved, shown until the server's copy catches up
    const [pending, setPending] = useState<{ state: string; ids: string[] } | null>(null);
    const [saving, setSaving] = useState(false);
    const [error, setError] = useState('');
    const rows = pending && pending.state === shown
        ? pending.ids.map(id => byId.get(id)).filter((t): t is Task => !!t && t.status === shown)
        : server;

    const [dragId, setDragId] = useState<string | null>(null);
    const [overIdx, setOverIdx] = useState<number | null>(null);

    /** number *ids* (top first) STEP, 2*STEP... from the bottom up and save the changes */
    const save = async (ids: string[]) => {
        setPending({ state: shown, ids });
        setSaving(true);
        setError('');
        try {
            const n = ids.length;
            for (let i = 0; i < n; i++) {
                const want = (n - i) * STEP;
                const t = byId.get(ids[i]);
                if (t && t.priority !== want) await onPriority(t.id, want);
            }
        } catch (e) {
            setError(`Saving the order failed: ${e instanceof Error ? e.message : e}`);
        } finally {
            setSaving(false);
            setPending(null);
        }
    };

    const reorder = async (from: number, to: number) => {
        if (from === to || from < 0 || to < 0 || from >= rows.length || to >= rows.length) return;
        const ids = rows.map(t => t.id);
        const [moved] = ids.splice(from, 1);
        ids.splice(to, 0, moved);
        // change only the moved ticket when a priority between its new
        // neighbours puts it there (ties go to the oldest); else renumber
        const t = byId.get(moved)!;
        const above = to > 0 ? byId.get(ids[to - 1]) : undefined;
        const below = to < ids.length - 1 ? byId.get(ids[to + 1]) : undefined;
        const lo = below ? below.priority : (above ? above.priority - 1 : t.priority) - 1;
        const hi = above ? above.priority : (below ? below.priority + 1 : t.priority) + 1;
        const fits = (p: number) => {
            const c = { ...t, priority: p };
            return (!above || claimOrder(above, c) < 0) && (!below || claimOrder(c, below) < 0);
        };
        // nearest to the current priority first
        const candidates = Array.from({ length: hi - lo + 1 }, (_, k) => lo + k)
            .sort((a, b) => Math.abs(a - t.priority) - Math.abs(b - t.priority));
        const p = candidates.find(fits);
        if (p === undefined) return save(ids);
        setPending({ state: shown, ids });
        setSaving(true);
        setError('');
        try {
            if (p !== t.priority) await onPriority(t.id, p);
        } catch (e) {
            setError(`Saving the order failed: ${e instanceof Error ? e.message : e}`);
        } finally {
            setSaving(false);
            setPending(null);
        }
    };

    const waitsOn = (t: Task): string[] =>
        (t.depends_on || '').split(',').map(s => s.trim()).filter(Boolean)
            .filter(id => byId.get(id)?.status !== 'completed');

    return (
        <Box flex={1} minH={0} display="flex" flexDirection="column" px={4} pb={4}>
            <HStack gap={3} mb={3} flexWrap="wrap">
                <NativeSelect.Root size="xs" width="200px">
                    <NativeSelect.Field value={shown} onChange={e => { setState(e.target.value); setPending(null); }}
                        bg="var(--bg-input)" color="var(--text-heading)">
                        {states.map(s => <option key={s} value={s}>{s}</option>)}
                    </NativeSelect.Field>
                </NativeSelect.Root>
                <Text fontSize="xs" color="var(--text-muted)">
                    {rows.length} ticket{rows.length === 1 ? '' : 's'}
                    {takers.length ? ` · ${takers.join(', ')} take${takers.length === 1 ? 's' : ''} them from the top`
                        : ' · no role takes tickets from this state'}
                    {' · drag a row or use the arrows to reorder'}
                </Text>
                {saving && <Text fontSize="xs" color="var(--accent)">saving…</Text>}
                {error && <Text fontSize="xs" color="var(--text-error, #e53e3e)">{error}</Text>}
            </HStack>
            <VStack gap={1} align="stretch" overflowY="auto" flex={1} minH={0}
                bg="var(--bg-kanban-col)" borderRadius="lg" p={2}
                border="1px solid" borderColor="var(--border-primary)">
                {rows.length === 0 && (
                    <Text fontSize="xs" color="var(--text-muted)" textAlign="center" py={6}>No ticket in {shown}</Text>
                )}
                {rows.map((t, i) => {
                    const waits = waitsOn(t);
                    return (
                        <HStack key={t.id} gap={2} px={2} py={1.5} borderRadius="md"
                            bg="var(--bg-input)" border="1px solid"
                            borderColor={overIdx === i && dragId && dragId !== t.id ? 'var(--accent)' : 'var(--border-secondary)'}
                            opacity={dragId === t.id ? 0.5 : 1}
                            draggable={!saving}
                            onDragStart={e => { setDragId(t.id); e.dataTransfer.effectAllowed = 'move'; }}
                            onDragOver={e => { e.preventDefault(); setOverIdx(i); }}
                            onDragLeave={() => setOverIdx(o => (o === i ? null : o))}
                            onDrop={e => {
                                e.preventDefault();
                                const from = rows.findIndex(r => r.id === dragId);
                                setDragId(null); setOverIdx(null);
                                reorder(from, i);
                            }}
                            onDragEnd={() => { setDragId(null); setOverIdx(null); }}>
                            <Text fontSize="sm" color="var(--text-muted)" cursor="grab" title="Drag to reorder"
                                userSelect="none">⠿</Text>
                            <Text fontSize="xs" color="var(--text-muted)" fontFamily="mono" w="28px" textAlign="right">
                                {i + 1}
                            </Text>
                            <Badge fontSize="2xs" variant="outline" title="Priority (higher is taken first)"
                                minW="38px" justifyContent="center">P{t.priority}</Badge>
                            <Text fontSize="sm" color="var(--text-heading)" flex={1} minW={0} lineClamp={1}
                                cursor="pointer" _hover={{ textDecoration: 'underline' }}
                                onClick={() => onOpen(t)} title={t.title}>
                                {t.title}
                            </Text>
                            {waits.length > 0 && (
                                <Badge fontSize="2xs" colorScheme="orange" variant="subtle"
                                    title={`Not picked up until these are completed: ${waits.join(', ')}`}>
                                    waits on {waits.length}
                                </Badge>
                            )}
                            <Text fontSize="2xs" color="var(--text-muted)" whiteSpace="nowrap"
                                title={`Created ${new Date(t.created_at).toLocaleString()}`}>
                                {new Date(t.created_at).toLocaleDateString()}
                            </Text>
                            <HStack gap={0}>
                                <IconButton aria-label="Move to top" size="2xs" variant="ghost" title="Move to top"
                                    disabled={saving || i === 0} onClick={() => reorder(i, 0)}>⤒</IconButton>
                                <IconButton aria-label="Move up" size="2xs" variant="ghost" title="Move up"
                                    disabled={saving || i === 0} onClick={() => reorder(i, i - 1)}>↑</IconButton>
                                <IconButton aria-label="Move down" size="2xs" variant="ghost" title="Move down"
                                    disabled={saving || i === rows.length - 1} onClick={() => reorder(i, i + 1)}>↓</IconButton>
                                <IconButton aria-label="Move to bottom" size="2xs" variant="ghost" title="Move to bottom"
                                    disabled={saving || i === rows.length - 1} onClick={() => reorder(i, rows.length - 1)}>⤓</IconButton>
                            </HStack>
                        </HStack>
                    );
                })}
            </VStack>
            {rows.length > 1 && (
                <HStack mt={2}>
                    <Button size="2xs" variant="ghost" color="var(--text-muted)" disabled={saving}
                        title="Keep this order, numbered 10, 20... from the bottom up (removes ties)"
                        onClick={() => save(rows.map(t => t.id))}>
                        Renumber
                    </Button>
                </HStack>
            )}
        </Box>
    );
};

export default PriorityView;
