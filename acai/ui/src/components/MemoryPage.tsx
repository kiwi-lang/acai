import { useState, useEffect, useCallback } from 'react';
import { Box, VStack, HStack, Text, Heading, Spinner, Badge, Input, Textarea, IconButton } from '@chakra-ui/react';
import {
    getMemoryStats, searchMemory, syncMemory, listMemoryDocuments, getMemoryDocument, listMemoryNotes,
    getMemoryNote, saveMemoryNote, deleteMemoryNote, rememberNote,
    type MemoryStats, type MemoryHit, type MemoryDoc, type MemoryNote,
} from '../services/api';

type Tab = 'search' | 'notes' | 'documents';
const KIND_COLOR: Record<string, string> = { doc: 'blue', note: 'green', summary: 'purple' };
const fmtBytes = (b: number) => (b > 1e6 ? `${(b / 1e6).toFixed(1)} MB` : `${(b / 1e3).toFixed(0)} kB`);

const Btn = ({ label, onClick, disabled, ghost }: { label: string; onClick: () => void; disabled?: boolean; ghost?: boolean }) => (
    <IconButton aria-label={label} size="xs" variant={ghost ? 'ghost' : 'outline'} disabled={disabled} onClick={onClick}>
        <Text fontSize="xs" px={1}>{label}</Text>
    </IconButton>
);

const Tabs = ({ tab, setTab }: { tab: Tab; setTab: (t: Tab) => void }) => (
    <HStack gap={1}>
        {(['search', 'notes', 'documents'] as Tab[]).map(t => (
            <Box key={t} as="button" px={2} py={0.5} borderRadius="md" fontSize="xs"
                bg={tab === t ? 'var(--bg-active)' : 'transparent'}
                color={tab === t ? 'var(--text-primary)' : 'var(--text-tertiary)'}
                _hover={{ bg: 'var(--bg-hover)' }} onClick={() => setTab(t)}>{t}</Box>
        ))}
    </HStack>
);

const HitCard = ({ h }: { h: MemoryHit }) => (
    <Box p={2} borderRadius="sm" bg="var(--bg-surface)">
        <HStack gap={2}>
            <Badge size="xs" colorPalette={KIND_COLOR[h.kind] || 'gray'}>{h.kind}</Badge>
            <Text fontSize="xs" fontFamily="mono" color="var(--text-primary)" truncate flex={1}>{h.doc_id}</Text>
            <Text fontSize="10px" color="var(--text-tertiary)" whiteSpace="nowrap">
                {h.score.toFixed(4)} · fts {h.rank_fts ?? '–'} · vec {h.rank_vec ?? '–'}
            </Text>
        </HStack>
        {h.title && <Text fontSize="xs" fontWeight={600} color="var(--text-secondary)" mt={1}>{h.title}</Text>}
        <Text fontSize="xs" color="var(--text-primary)" whiteSpace="pre-wrap" mt={1}>
            {h.text.length > 700 ? `${h.text.slice(0, 700)}…` : h.text}
        </Text>
    </Box>
);

const SearchTab = () => {
    const [q, setQ] = useState('');
    const [mode, setMode] = useState('hybrid');
    const [hits, setHits] = useState<MemoryHit[] | null>(null);
    const [busy, setBusy] = useState(false);
    const [error, setError] = useState('');
    const go = () => {
        if (!q.trim()) return;
        setBusy(true);
        setError('');
        searchMemory(q, 10, mode).then(r => setHits(r.hits)).catch(e => setError(String(e?.message || e)))
            .finally(() => setBusy(false));
    };
    return (
        <VStack align="stretch" gap={3}>
            <HStack>
                <Input size="sm" placeholder="What do you want to find?" value={q} onChange={e => setQ(e.target.value)}
                    onKeyDown={e => { if (e.key === 'Enter') go(); }} />
                {['hybrid', 'fts', 'vector'].map(m => (
                    <Box key={m} as="button" px={2} py={0.5} borderRadius="md" fontSize="xs"
                        bg={mode === m ? 'var(--bg-active)' : 'transparent'}
                        color={mode === m ? 'var(--text-primary)' : 'var(--text-tertiary)'}
                        onClick={() => setMode(m)}>{m}</Box>
                ))}
                <Btn label={busy ? '…' : 'Search'} onClick={go} disabled={busy || !q.trim()} />
            </HStack>
            {error && <Text fontSize="xs" color="red.300">{error}</Text>}
            {hits && (hits.length === 0
                ? <Text fontSize="xs" color="var(--text-tertiary)">No hits.</Text>
                : hits.map(h => <HitCard key={h.chunk_id} h={h} />))}
        </VStack>
    );
};

const NotesTab = () => {
    const [notes, setNotes] = useState<MemoryNote[] | null>(null);
    const [sel, setSel] = useState<MemoryNote | null>(null);
    const [text, setText] = useState('');
    const [draft, setDraft] = useState('');
    const [draftName, setDraftName] = useState('');
    const [msg, setMsg] = useState('');
    const [busy, setBusy] = useState(false);

    const load = useCallback(() => {
        listMemoryNotes().then(r => setNotes(r.notes)).catch(e => setMsg(String(e?.message || e)));
    }, []);
    useEffect(load, [load]);
    useEffect(() => {
        if (!sel) return;
        getMemoryNote(sel.scope, sel.name).then(r => setText(r.text)).catch(e => setMsg(String(e?.message || e)));
    }, [sel]);

    const act = async (fn: () => Promise<string>) => {
        setBusy(true);
        setMsg('');
        try {
            setMsg(await fn());
        } catch (e) {
            setMsg(e instanceof Error ? e.message : String(e));
        } finally {
            setBusy(false);
            load();
        }
    };

    return (
        <HStack align="flex-start" gap={4}>
            <VStack align="stretch" gap={1} w="300px" minW="240px">
                {!notes ? <Spinner size="sm" /> : notes.length === 0
                    ? <Text fontSize="xs" color="var(--text-tertiary)">No notes yet. Agents write them with memory_remember.</Text>
                    : notes.map(n => (
                        <Box key={n.doc_id} px={2} py={1.5} borderRadius="sm" cursor="pointer"
                            bg={sel?.doc_id === n.doc_id ? 'var(--bg-active)' : 'transparent'}
                            _hover={{ bg: 'var(--bg-hover)' }} onClick={() => setSel(n)}>
                            <HStack justify="space-between">
                                <Text fontSize="xs" color="var(--text-primary)" truncate>{n.name.replace(/\.md$/, '')}</Text>
                                <Text fontSize="10px" color="var(--text-tertiary)">{n.project || 'global'}</Text>
                            </HStack>
                            <Text fontSize="10px" color="var(--text-tertiary)" truncate>{n.preview}</Text>
                        </Box>
                    ))}
                <Box mt={3}>
                    <Text fontSize="xs" fontWeight={600} color="var(--text-secondary)">New note</Text>
                    <Input size="xs" mt={1} placeholder="name (optional)" value={draftName}
                        onChange={e => setDraftName(e.target.value)} />
                    <Textarea size="xs" mt={1} rows={4} placeholder="A fact, decision or lesson" value={draft}
                        onChange={e => setDraft(e.target.value)} />
                    <Btn label="Remember" disabled={busy || !draft.trim()} onClick={() => act(async () => {
                        const r = await rememberNote(draft, draftName);
                        if (r.status === 'stored') { setDraft(''); setDraftName(''); }
                        return r.status === 'duplicate' ? `Not stored: duplicate of ${r.duplicate_of}` : `Stored as ${r.doc_id}`;
                    })} />
                </Box>
            </VStack>
            <Box flex={1}>
                {sel ? (
                    <VStack align="stretch" gap={2}>
                        <HStack>
                            <Text fontSize="xs" fontFamily="mono" flex={1} color="var(--text-secondary)">{sel.doc_id}</Text>
                            <Btn label="Save" disabled={busy || !text.trim()} onClick={() => act(async () => {
                                await saveMemoryNote(sel.scope, sel.name, text);
                                return 'Saved and re-indexed.';
                            })} />
                            <Btn label="Delete" ghost disabled={busy} onClick={() => {
                                if (!confirm(`Delete ${sel.name}?`)) return;
                                act(async () => {
                                    await deleteMemoryNote(sel.scope, sel.name);
                                    setSel(null);
                                    return 'Deleted.';
                                });
                            }} />
                        </HStack>
                        <Textarea size="sm" rows={18} fontFamily="mono" value={text} onChange={e => setText(e.target.value)} />
                    </VStack>
                ) : <Text fontSize="xs" color="var(--text-tertiary)">Pick a note to read or edit it.</Text>}
                {msg && <Text fontSize="xs" color="var(--text-secondary)" mt={2}>{msg}</Text>}
            </Box>
        </HStack>
    );
};

const DocumentsTab = () => {
    const [kind, setKind] = useState('');
    const [docs, setDocs] = useState<MemoryDoc[] | null>(null);
    const [filter, setFilter] = useState('');
    const [open, setOpen] = useState<string | null>(null);
    const [chunks, setChunks] = useState<{ id: string; title: string; text: string }[]>([]);
    const [error, setError] = useState('');

    useEffect(() => {
        setDocs(null);
        listMemoryDocuments(kind).then(r => setDocs(r.documents)).catch(e => setError(String(e?.message || e)));
    }, [kind]);
    useEffect(() => {
        if (!open) return;
        getMemoryDocument(open).then(r => setChunks(r.chunks)).catch(e => setError(String(e?.message || e)));
    }, [open]);

    const shown = (docs || []).filter(d => !filter || d.doc_id.toLowerCase().includes(filter.toLowerCase()));
    return (
        <HStack align="flex-start" gap={4}>
            <VStack align="stretch" gap={1} w="380px" minW="260px">
                <HStack>
                    {['', 'doc', 'note', 'summary'].map(k => (
                        <Box key={k || 'all'} as="button" px={2} py={0.5} borderRadius="md" fontSize="xs"
                            bg={kind === k ? 'var(--bg-active)' : 'transparent'}
                            color={kind === k ? 'var(--text-primary)' : 'var(--text-tertiary)'}
                            onClick={() => setKind(k)}>{k || 'all'}</Box>
                    ))}
                </HStack>
                <Input size="xs" placeholder="Filter" value={filter} onChange={e => setFilter(e.target.value)} />
                {error && <Text fontSize="xs" color="red.300">{error}</Text>}
                {!docs ? <Spinner size="sm" /> : (
                    <>
                        <Text fontSize="10px" color="var(--text-tertiary)">{shown.length} documents</Text>
                        {shown.map(d => (
                            <Box key={d.doc_id} px={2} py={1} borderRadius="sm" cursor="pointer"
                                bg={open === d.doc_id ? 'var(--bg-active)' : 'transparent'}
                                _hover={{ bg: 'var(--bg-hover)' }} onClick={() => setOpen(d.doc_id)}>
                                <HStack gap={2}>
                                    <Badge size="xs" colorPalette={KIND_COLOR[d.kind] || 'gray'}>{d.kind}</Badge>
                                    <Text fontSize="xs" fontFamily="mono" color="var(--text-primary)" truncate flex={1}>
                                        {d.doc_id}
                                    </Text>
                                    <Text fontSize="10px" color="var(--text-tertiary)">{d.chunks}</Text>
                                </HStack>
                            </Box>
                        ))}
                    </>
                )}
            </VStack>
            <VStack align="stretch" gap={2} flex={1}>
                {open ? chunks.map((c, i) => (
                    <Box key={c.id} p={2} borderRadius="sm" bg="var(--bg-surface)">
                        <Text fontSize="10px" color="var(--text-tertiary)">chunk {i + 1} · {c.title}</Text>
                        <Text fontSize="xs" whiteSpace="pre-wrap" color="var(--text-primary)">{c.text}</Text>
                    </Box>
                )) : <Text fontSize="xs" color="var(--text-tertiary)">Pick a document to see how it was chunked.</Text>}
            </VStack>
        </HStack>
    );
};

const MemoryPage = () => {
    const [tab, setTab] = useState<Tab>('search');
    const [stats, setStats] = useState<MemoryStats | null>(null);
    const [syncMsg, setSyncMsg] = useState('');
    const [error, setError] = useState('');

    const loadStats = useCallback(() => {
        getMemoryStats().then(setStats).catch(e => setError(String(e?.message || e)));
    }, []);
    useEffect(() => { document.title = 'Memory — Açaí'; loadStats(); }, [loadStats]);

    const onSync = () => {
        setSyncMsg('Syncing…');
        syncMemory(true).then(r => {
            const parts = Object.entries(r).filter(([, v]) => v && typeof v === 'object')
                .map(([k, v]: [string, any]) => `${k}: +${v.added ?? 0} ~${v.updated ?? 0} -${v.removed ?? 0}`);
            setSyncMsg(parts.join(' · ') || 'Up to date.');
            loadStats();
        }).catch(e => setSyncMsg(String(e?.message || e)));
    };

    return (
        <Box h="100%" overflowY="auto" p={5}>
            <VStack align="stretch" gap={4}>
                <HStack align="flex-start">
                    <Box flex={1}>
                        <Heading size="sm" color="var(--text-primary)">Memory</Heading>
                        <Text fontSize="xs" color="var(--text-tertiary)">
                            The hybrid index agents search: knowledge documents, notes, project docs and conversation summaries.
                        </Text>
                    </Box>
                    <Btn label="Re-sync" onClick={onSync} />
                </HStack>
                {error && <Text fontSize="xs" color="red.300">{error}</Text>}
                {stats && !stats.error && (
                    <Text fontSize="xs" color="var(--text-secondary)">
                        {stats.enabled ? '' : 'disabled · '}{stats.backend} · {stats.embedder} (dim {stats.dim}) ·{' '}
                        {stats.documents} documents · {stats.chunks} chunks · {fmtBytes(stats.bytes)}
                    </Text>
                )}
                {stats?.error && <Text fontSize="xs" color="red.300">{stats.error}</Text>}
                {syncMsg && <Text fontSize="xs" color="var(--text-tertiary)">{syncMsg}</Text>}
                <Tabs tab={tab} setTab={setTab} />
                {tab === 'search' && <SearchTab />}
                {tab === 'notes' && <NotesTab />}
                {tab === 'documents' && <DocumentsTab />}
            </VStack>
        </Box>
    );
};

export default MemoryPage;
