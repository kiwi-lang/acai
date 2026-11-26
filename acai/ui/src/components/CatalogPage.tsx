import { useState, useEffect, useMemo, useCallback } from 'react';
import { useNavigate, useParams } from 'react-router-dom';
import { Box, VStack, HStack, Text, Heading, Spinner, Badge, Input, IconButton } from '@chakra-ui/react';
import HubPanel from './HubPanel';
import {
    getCatalog, getCatalogEntry, getGpuGuard, activateCatalogEntry,
    type CatalogList, type CatalogEntry, type CatalogDetail, type CatalogResults, type GpuGuard,
} from '../services/api';

const short = (name: string) => name.replace(/^homelab-/, '');
const pct = (v?: number) => (v === undefined ? '' : `${(100 * v).toFixed(1)}`);
const num = (v?: number, d = 1) => (v === undefined || v === null ? '' : v.toFixed(d));

const STATUS_COLOR: Record<string, string> = { ok: 'green', partial: 'yellow', failed: 'red' };

/** One headline number for the list: quality avg (thinking off) or the bench's own rate. */
function headline(r: CatalogResults | null): string {
    if (!r) return '';
    const q = r.quality_avg['think-off'] ?? r.quality_avg['think-on'];
    const tps = r.perf.single?.output_throughput;
    const parts = [];
    if (q !== undefined) parts.push(`Q ${q}`);
    if (tps !== undefined) parts.push(`${tps.toFixed(0)} tok/s`);
    if (!parts.length && r.rate) parts.push(`${r.rate.value.toPrecision(3)} ${r.rate.metric.split(' ')[0]}`);
    return parts.join(' · ');
}

const Th = ({ children }: { children: React.ReactNode }) => (
    <Box as="th" textAlign="left" py={1} px={2} color="var(--text-tertiary)" fontWeight={500}
        borderBottom="1px solid var(--border-primary)">{children}</Box>
);
const Td = ({ children, mono }: { children: React.ReactNode; mono?: boolean }) => (
    <Box as="td" py={1} px={2} fontFamily={mono ? 'mono' : undefined}>{children}</Box>
);

const PerfTable = ({ r }: { r: CatalogResults }) => {
    const passes = ['single', 'fill4k', 'conc8', 'conc32'].filter(p => r.perf[p]);
    if (!passes.length) return null;
    return (
        <Box as="table" fontSize="xs" style={{ borderCollapse: 'collapse' }}>
            <thead><tr><Th>pass</Th><Th>out tok/s</Th><Th>TPOT p50 ms</Th><Th>TTFT p50 ms</Th><Th>tok/J</Th></tr></thead>
            <tbody>
                {passes.map(p => (
                    <tr key={p}>
                        <Td mono>{p}</Td>
                        <Td>{num(r.perf[p].output_throughput)}</Td>
                        <Td>{num(r.perf[p].tpot_ms_p50)}</Td>
                        <Td>{num(r.perf[p].ttft_ms_p50, 0)}</Td>
                        <Td>{num(r.perf[p].output_tokens_per_joule, 2)}</Td>
                    </tr>
                ))}
            </tbody>
        </Box>
    );
};

const QualityTable = ({ r }: { r: CatalogResults }) => {
    const tasks = new Set<string>();
    const modes = new Set<string>();
    Object.keys(r.quality).forEach(k => {
        const [t, m] = k.split('.');
        tasks.add(t);
        modes.add(m);
    });
    if (!tasks.size) return null;
    const ms = [...modes].sort();
    return (
        <Box as="table" fontSize="xs" style={{ borderCollapse: 'collapse' }}>
            <thead><tr><Th>task</Th>{ms.map(m => <Th key={m}>{m}</Th>)}</tr></thead>
            <tbody>
                {[...tasks].sort().map(t => (
                    <tr key={t}>
                        <Td mono>{t}</Td>
                        {ms.map(m => <Td key={m}>{pct(r.quality[`${t}.${m}`])}</Td>)}
                    </tr>
                ))}
                <tr>
                    <Td><b>quick avg</b></Td>
                    {ms.map(m => <Td key={m}><b>{r.quality_avg[m] ?? ''}</b></Td>)}
                </tr>
            </tbody>
        </Box>
    );
};

const Section = ({ title, children }: { title: string; children: React.ReactNode }) => (
    <Box>
        <Text fontSize="xs" fontWeight={600} color="var(--text-secondary)" mb={1}>{title}</Text>
        {children}
    </Box>
);

const CatalogPage = () => {
    const { entryName } = useParams<{ entryName?: string }>();
    const navigate = useNavigate();
    const [data, setData] = useState<CatalogList | null>(null);
    const [category, setCategory] = useState('');
    const [query, setQuery] = useState('');
    const [onlyResults, setOnlyResults] = useState(true);
    const [detail, setDetail] = useState<CatalogDetail | null>(null);
    const [guard, setGuard] = useState<GpuGuard | null>(null);
    const [error, setError] = useState('');
    const [busy, setBusy] = useState(false);
    const [notice, setNotice] = useState('');

    const load = useCallback((refresh = false) => {
        getCatalog('', refresh).then(setData).catch(e => setError(String(e?.message || e)));
        getGpuGuard().then(setGuard).catch(() => setGuard(null));
    }, []);

    useEffect(() => { document.title = 'Models — Açaí'; load(); }, [load]);
    useEffect(() => {
        setNotice('');
        if (!entryName) { setDetail(null); return; }
        getCatalogEntry(entryName).then(setDetail).catch(e => setError(String(e?.message || e)));
    }, [entryName]);

    const entries = useMemo(() => {
        const q = query.toLowerCase();
        return (data?.entries || []).filter((e: CatalogEntry) =>
            (!category || e.category === category)
            && (!onlyResults || e.results)
            && (!q || e.name.toLowerCase().includes(q) || e.model.toLowerCase().includes(q)));
    }, [data, category, query, onlyResults]);

    const onSave = async () => {
        if (!detail) return;
        setBusy(true);
        setError('');
        try {
            const r = await activateCatalogEntry(detail.name, true);
            setNotice(`Saved provider "${r.provider.name}" (not started).`
                + (r.guard.busy ? ' The GPU is busy: it will refuse to start until the benchmark queue is done.' : ''));
        } catch (e) {
            setError(e instanceof Error ? e.message : String(e));
        } finally {
            setBusy(false);
        }
    };

    const r = detail?.results;
    return (
        <Box display="flex" h="100%" overflow="hidden">
            {/* List */}
            <Box w="360px" minW="280px" h="100%" borderRight="1px solid var(--border-primary)"
                display="flex" flexDir="column" bg="var(--bg-surface)">
                <Box px={3} py={3} borderBottom="1px solid var(--border-primary)">
                    <HStack>
                        <Heading size="sm" color="var(--text-primary)" flex={1}>Models</Heading>
                        <IconButton aria-label="Reload" size="xs" variant="ghost" onClick={() => load(true)}>
                            <Text fontSize="xs">↻</Text>
                        </IconButton>
                    </HStack>
                    <Text fontSize="xs" color="var(--text-tertiary)">
                        The milabench homelab suite, read-only, with its latest results.
                    </Text>
                    <Input size="xs" mt={2} placeholder="Filter by name or model" value={query}
                        onChange={e => setQuery(e.target.value)} />
                    <HStack gap={1} mt={2} flexWrap="wrap">
                        {['', ...Object.keys(data?.categories || {})].map(c => (
                            <Box key={c || 'all'} as="button" px={2} py={0.5} borderRadius="md" fontSize="xs"
                                bg={category === c ? 'var(--bg-active)' : 'transparent'}
                                color={category === c ? 'var(--text-primary)' : 'var(--text-tertiary)'}
                                _hover={{ bg: 'var(--bg-hover)' }} onClick={() => setCategory(c)}>
                                {c || 'all'}{c ? ` ${data?.categories[c]}` : ''}
                            </Box>
                        ))}
                    </HStack>
                    <HStack mt={2} gap={2} fontSize="xs" color="var(--text-tertiary)">
                        <input type="checkbox" checked={onlyResults} onChange={e => setOnlyResults(e.target.checked)} />
                        <Text>only measured</Text>
                        <Text flex={1} textAlign="right">{entries.length} shown</Text>
                    </HStack>
                </Box>
                <Box flex={1} overflowY="auto" p={2}>
                    {!data ? (
                        <Box textAlign="center" py={8}><Spinner size="sm" /></Box>
                    ) : entries.length === 0 ? (
                        <Text fontSize="xs" color="var(--text-tertiary)" textAlign="center" py={8}>Nothing matches.</Text>
                    ) : (
                        <VStack align="stretch" gap={0}>
                            {entries.map(e => (
                                <Box key={e.name} px={2} py={1.5} borderRadius="sm" cursor="pointer"
                                    bg={entryName === e.name ? 'var(--bg-active)' : 'transparent'}
                                    _hover={{ bg: 'var(--bg-hover)' }}
                                    onClick={() => navigate(`/models/${encodeURIComponent(e.name)}`)}>
                                    <HStack justify="space-between">
                                        <Text fontSize="xs" color="var(--text-primary)" truncate>{short(e.name)}</Text>
                                        {e.results && (
                                            <Badge size="xs" colorPalette={STATUS_COLOR[e.results.status] || 'gray'}>
                                                {e.results.status}
                                            </Badge>
                                        )}
                                    </HStack>
                                    <HStack justify="space-between">
                                        <Text fontSize="10px" color="var(--text-tertiary)" truncate>
                                            {e.category} · {e.model || e.backend}
                                        </Text>
                                        <Text fontSize="10px" color="var(--text-secondary)" whiteSpace="nowrap">
                                            {headline(e.results)}
                                        </Text>
                                    </HStack>
                                </Box>
                            ))}
                        </VStack>
                    )}
                </Box>
            </Box>

            {/* Detail */}
            <Box flex={1} h="100%" overflowY="auto" p={5}>
                {guard?.busy && (
                    <Box mb={3} p={2} borderLeft="3px solid" borderColor="orange.400" bg="orange.900/20">
                        <Text fontSize="xs" color="orange.300">
                            GPU busy: ACAI will not start a model server now. {guard.reasons[0]}
                            {guard.reasons.length > 1 ? ` (+${guard.reasons.length - 1} more)` : ''}
                        </Text>
                    </Box>
                )}
                {error && (
                    <Box mb={3} p={2} borderLeft="3px solid" borderColor="red.400" bg="red.900/20">
                        <Text fontSize="xs" color="red.300">{error}</Text>
                    </Box>
                )}
                {detail ? (
                    <VStack align="stretch" gap={4}>
                        <Box>
                            <HStack>
                                <Heading size="sm" color="var(--text-primary)" flex={1}>{short(detail.name)}</Heading>
                                {detail.kind && <Badge size="xs" colorPalette="purple">{detail.kind}</Badge>}
                                {!detail.enabled && <Badge size="xs">disabled in suite</Badge>}
                            </HStack>
                            <Text fontSize="xs" color="var(--text-tertiary)">
                                {detail.model}{detail.url && <> · <a href={detail.url} target="_blank" rel="noreferrer">model card</a></>}
                                {' '}· {detail.file} · {detail.backend}
                            </Text>
                            <HStack gap={1} mt={1} flexWrap="wrap">
                                {detail.tags.filter(t => !['homelab', 'inference', 'monogpu'].includes(t)).map(t => (
                                    <Badge key={t} size="xs" variant="outline">{t}</Badge>
                                ))}
                            </HStack>
                        </Box>

                        {r ? (
                            <>
                                <Text fontSize="xs" color="var(--text-secondary)">
                                    {[r.gpu, r.weights_gib && `weights ${num(r.weights_gib)} GiB`,
                                        r.kv_cache_gib && `KV ${num(r.kv_cache_gib)} GiB`,
                                        r.mem_peak_gib && `peak ${num(r.mem_peak_gib)} GiB`,
                                        r.disk_gb && `disk ${num(r.disk_gb)} GB`,
                                        r.end && `measured ${new Date(r.end * 1000).toLocaleDateString()}`]
                                        .filter(Boolean).join(' · ')}
                                </Text>
                                {r.rate && (
                                    <Section title="Throughput">
                                        <Text fontSize="sm">{r.rate.value.toPrecision(4)} {r.rate.metric}</Text>
                                    </Section>
                                )}
                                {Object.keys(r.perf).length > 0 && <Section title="Serving"><PerfTable r={r} /></Section>}
                                {Object.keys(r.quality).length > 0 && (
                                    <Section title="Accuracy (QualityBench, %)"><QualityTable r={r} /></Section>
                                )}
                                {r.errors.length > 0 && (
                                    <Section title="Failures">
                                        {r.errors.map(e => <Text key={e} fontSize="xs" color="red.300" fontFamily="mono">{e}</Text>)}
                                    </Section>
                                )}
                            </>
                        ) : (
                            <Text fontSize="xs" color="var(--text-tertiary)">Not measured in the latest report.</Text>
                        )}
                        {detail.variants.length > 0 && (
                            <Text fontSize="xs" color="var(--text-tertiary)">
                                Includes results of {detail.variants.map(short).join(', ')}.
                            </Text>
                        )}

                        <Section title="Use in ACAI">
                            {detail.plan ? (
                                <VStack align="stretch" gap={2}>
                                    <Box as="pre" fontSize="11px" p={2} bg="var(--bg-surface)" borderRadius="sm"
                                        whiteSpace="pre-wrap" wordBreak="break-all">
                                        {detail.plan.command}
                                    </Box>
                                    <Text fontSize="10px" color="var(--text-tertiary)">
                                        {detail.plan.kind || 'chat'} provider · {Math.round((detail.plan.gpu_memory || 0) * 100)}% of the
                                        GPU memory (counts against the hub budget)
                                    </Text>
                                    {(detail.plan.warnings || []).map(w => (
                                        <Text key={w} fontSize="xs" color="orange.300">{w}</Text>
                                    ))}
                                    <HStack>
                                        <IconButton aria-label="Save as provider" size="xs" variant="outline"
                                            disabled={busy} onClick={onSave}>
                                            <Text fontSize="xs" px={1}>Save as provider “{detail.plan.provider.name}”</Text>
                                        </IconButton>
                                        <Text fontSize="10px" color="var(--text-tertiary)">
                                            {detail.plan.kind === 'chat'
                                                ? 'Adds it to Settings → Providers; nothing is started.'
                                                : 'Adds it to the providers; it starts on demand (Services, below the list).'}
                                        </Text>
                                    </HStack>
                                    {notice && <Text fontSize="xs" color="green.300">{notice}</Text>}
                                </VStack>
                            ) : (
                                <Text fontSize="xs" color="var(--text-tertiary)">{detail.plan_error}</Text>
                            )}
                        </Section>
                    </VStack>
                ) : (
                    <VStack align="stretch" gap={2}>
                        <HubPanel />
                        <Box h={4} />
                        <Heading size="sm" color="var(--text-primary)">Inference hub</Heading>
                        <Text fontSize="sm" color="var(--text-secondary)">
                            Pick a model to see its benchmark results and the command ACAI would use to serve it.
                        </Text>
                        {data && (
                            <Text fontSize="xs" color="var(--text-tertiary)" fontFamily="mono">
                                configs: {data.config_dir}<br />report: {data.report || 'none found'}
                            </Text>
                        )}
                        {data?.errors.map(e => <Text key={e} fontSize="xs" color="red.300">{e}</Text>)}
                    </VStack>
                )}
            </Box>
        </Box>
    );
};

export default CatalogPage;
