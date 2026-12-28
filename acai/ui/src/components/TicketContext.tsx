/**
 * A ticket's context: what the agent runs on it learned, distilled after
 * each run (acai/tracker/context.py) and read by the next run's prompt.
 * Shown as markdown; editable; rebuildable from every saved run.
 */
import { useCallback, useEffect, useState } from 'react';
import { Box, Button, HStack, Text, Textarea } from '@chakra-ui/react';
import { getTicketContext, rebuildTicketContext, saveTicketContext, type TicketContext as Ctx } from '../services/api';
import Markdown from './Markdown';

const TicketContext = ({ taskId }: { taskId: string }) => {
    const [ctx, setCtx] = useState<Ctx | null>(null);
    const [editing, setEditing] = useState(false);
    const [draft, setDraft] = useState('');
    const [busy, setBusy] = useState(false);
    const [error, setError] = useState('');
    const [open, setOpen] = useState(true);

    const load = useCallback(() => getTicketContext(taskId).then(setCtx).catch(e => setError(String(e?.message || e))), [taskId]);
    useEffect(() => { load(); }, [load]);
    // follow a distillation / rebuild while it runs, else look again now and then
    useEffect(() => {
        const t = window.setInterval(load, ctx?.busy ? 3000 : 30000);
        return () => window.clearInterval(t);
    }, [load, ctx?.busy]);

    const act = async (fn: () => Promise<unknown>) => {
        setBusy(true); setError('');
        try { await fn(); await load(); }
        catch (e: any) { setError(String(e?.message || e)); }
        finally { setBusy(false); }
    };

    const text = ctx?.text?.trim() || '';
    const when = ctx?.updated_at ? new Date(ctx.updated_at).toLocaleString() : '';
    return (
        <Box borderTop="1px solid" borderColor="var(--border-primary)" pt={3}>
            <HStack gap={2} mb={2}>
                <Text fontSize="sm" fontWeight="semibold" color="var(--text-secondary)" cursor="pointer"
                    onClick={() => setOpen(o => !o)} title="What the agent runs on this ticket learned; the next run reads it">
                    {open ? '▾' : '▸'} Context
                </Text>
                <Text fontSize="2xs" color="var(--text-muted)" flex={1}>
                    {ctx?.busy ? (ctx.progress
                        ? `rebuilding: run ${ctx.progress.done + 1} of ${ctx.progress.total} (#${ctx.progress.run})`
                        : 'updating from the last run…')
                        : text ? `${text.split(/\s+/).length} words${ctx?.run ? ` · through run #${ctx.run}` : ''}${when ? ` · ${when}` : ''}`
                        : 'empty: filled after the next agent run'}
                </Text>
                {!editing && (
                    <Button size="2xs" variant="ghost" color="var(--text-tertiary)" disabled={busy || !!ctx?.busy}
                        onClick={() => { setDraft(ctx?.text || ''); setEditing(true); setOpen(true); }}>
                        Edit
                    </Button>
                )}
                {!editing && (
                    <Button size="2xs" variant="ghost" color="var(--text-tertiary)" disabled={busy || !!ctx?.busy}
                        title="Build it again from every saved run of this ticket (one model call per run)"
                        onClick={() => act(() => rebuildTicketContext(taskId))}>
                        Rebuild
                    </Button>
                )}
            </HStack>
            {ctx?.busy && (
                <Box h="4px" mb={2} borderRadius="full" bg="var(--bg-input)" overflow="hidden" position="relative"
                    title={ctx.progress ? `${ctx.progress.done} of ${ctx.progress.total} runs folded in` : 'one model call'}>
                    {ctx.progress ? (
                        <>
                            {/* runs done, then the one in work as a pulsing segment */}
                            <Box position="absolute" left={0} top={0} bottom={0} bg="var(--accent)"
                                w={`${(100 * ctx.progress.done) / Math.max(ctx.progress.total, 1)}%`}
                                transition="width 0.4s" />
                            <Box position="absolute" top={0} bottom={0} bg="var(--accent)" opacity={0.4}
                                left={`${(100 * ctx.progress.done) / Math.max(ctx.progress.total, 1)}%`}
                                w={`${100 / Math.max(ctx.progress.total, 1)}%`}
                                style={{ animation: 'acai-pulse 1.2s ease-in-out infinite' }} />
                        </>
                    ) : (
                        <Box position="absolute" top={0} bottom={0} w="30%" bg="var(--accent)" opacity={0.6}
                            style={{ animation: 'acai-slide 1.4s ease-in-out infinite' }} />
                    )}
                    <style>{`@keyframes acai-pulse{0%,100%{opacity:.15}50%{opacity:.55}}
@keyframes acai-slide{0%{left:-30%}100%{left:100%}}`}</style>
                </Box>
            )}
            {error && <Text fontSize="xs" color="var(--text-error, #e53e3e)" mb={2}>{error}</Text>}
            {open && (editing ? (
                <Box>
                    <Textarea size="sm" rows={14} value={draft} onChange={e => setDraft(e.target.value)}
                        fontFamily="mono" fontSize="xs" bg="var(--bg-input)" color="var(--text-heading)" autoFocus />
                    <HStack mt={2} gap={2}>
                        <Button size="xs" colorScheme="green" loading={busy}
                            onClick={() => act(() => saveTicketContext(taskId, draft)).then(() => setEditing(false))}>
                            Save
                        </Button>
                        <Button size="xs" variant="ghost" onClick={() => setEditing(false)}>Cancel</Button>
                    </HStack>
                </Box>
            ) : text ? (
                <Box fontSize="sm" color="var(--text-secondary)" maxH="480px" overflowY="auto"
                    bg="var(--bg-input)" borderRadius="md" p={3}>
                    <Markdown content={text} />
                </Box>
            ) : null)}
        </Box>
    );
};

export default TicketContext;
