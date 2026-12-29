import { useCallback, useEffect, useState } from 'react';
import { Box, HStack, Heading, Text } from '@chakra-ui/react';
import { activateProvider, getModelsStatus, startHubProvider, type ModelStatusRow, type ModelsStatus } from '../services/api';
import ProviderSettings from './ProviderSettings';

const REFRESH_MS = 15000;

const CSS = `
.ms-root { --surface-1:#ffffff; --ink:#1a202c; --ink-2:#5a6472; --grid:#e8e8e8; --row:#f6f7f9;
  --good:#1f9d55; --warn:#c77700; --bad:#d64545; --idle:#8a929c; --bar:#257de0; }
.dark .ms-root { --surface-1:#191919; --ink:#e8e8e8; --ink-2:#a0a7b1; --grid:#333333; --row:#222222;
  --good:#3fbf74; --warn:#e0a030; --bad:#ef6b6b; --idle:#7d8590; --bar:#338ced; }
.ms-root { color: var(--ink); }
.ms-card { background: var(--surface-1); border: 1px solid var(--grid); border-radius: 10px; padding: 14px 16px; }
.ms-tiles { display: grid; grid-template-columns: repeat(auto-fill, minmax(170px, 1fr)); gap: 10px; }
.ms-tile .v { font-size: 26px; font-weight: 600; font-variant-numeric: tabular-nums; line-height: 1.2; }
.ms-tile .l, .ms-tile .s { font-size: 12.5px; color: var(--ink-2); }
.ms-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(380px, 1fr)); gap: 12px; }
.ms-state { display: inline-flex; align-items: center; gap: 6px; font-size: 12.5px; font-weight: 600; }
.ms-state i { width: 9px; height: 9px; border-radius: 50%; display: inline-block; }
.ms-name { font-weight: 600; font-size: 14.5px; word-break: break-all; }
.ms-meta { font-size: 12px; color: var(--ink-2); }
.ms-kv { display: grid; grid-template-columns: auto 1fr; gap: 3px 14px; font-size: 12.5px; margin-top: 10px; }
.ms-kv dt { color: var(--ink-2); }
.ms-kv dd { margin: 0; font-variant-numeric: tabular-nums; word-break: break-all; }
.ms-chip { display: inline-block; font-family: ui-monospace, monospace; font-size: 11.5px; padding: 1px 6px;
  border: 1px solid var(--grid); border-radius: 4px; margin: 0 4px 3px 0; background: var(--row); }
.ms-meter { height: 6px; border-radius: 3px; background: var(--grid); overflow: hidden; margin-top: 4px; }
.ms-meter > div { height: 100%; background: var(--bar); border-radius: 3px; }
.ms-badge { font-size: 11px; font-weight: 600; border: 1px solid var(--good); color: var(--good);
  border-radius: 4px; padding: 0 5px; margin-left: 6px; }
.ms-btn { font-size: 12px; color: var(--ink-2); text-decoration: underline; cursor: pointer; background: none; border: 0; padding: 0; }
.ms-btn:disabled { opacity: .5; cursor: default; }
.ms-err { font-family: ui-monospace, monospace; font-size: 12px; color: var(--bad); margin-top: 6px; }
`;

const STATES: Record<string, { label: string; color: string; hint: string }> = {
    up: { label: 'Serving', color: 'var(--good)', hint: 'answers and serves its model' },
    other_model: { label: 'Other model loaded', color: 'var(--idle)',
        hint: 'the endpoint answers, but serves another provider\'s model' },
    stopped: { label: 'Stopped', color: 'var(--idle)', hint: 'acai starts it on first use or on activation' },
    down: { label: 'Unreachable', color: 'var(--bad)', hint: 'the endpoint does not answer' },
    error: { label: 'Error', color: 'var(--warn)', hint: 'the endpoint answered with an error' },
    unknown: { label: 'Not checked', color: 'var(--idle)', hint: 'this backend has no model listing' },
};

const ORDER = ['up', 'error', 'down', 'other_model', 'stopped', 'unknown'];

function fmtTokens(n: number): string {
    if (n >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
    if (n >= 1e3) return `${Math.round(n / 1e3)}k`;
    return String(n);
}

function fmtAge(sec: number): string {
    if (sec < 90) return `${Math.round(sec)} s`;
    if (sec < 5400) return `${Math.round(sec / 60)} min`;
    if (sec < 172800) return `${(sec / 3600).toFixed(1)} h`;
    return `${Math.round(sec / 86400)} d`;
}

function StateLabel({ state }: { state: string }) {
    const s = STATES[state] ?? STATES.unknown;
    return (
        <span className="ms-state" title={s.hint}>
            <i style={{ background: s.color }} />{s.label}
        </span>
    );
}

function Tile({ label, value, sub }: { label: string; value: string | number; sub?: string }) {
    return (
        <div className="ms-card ms-tile">
            <div className="l">{label}</div>
            <div className="v">{value}</div>
            {sub && <div className="s">{sub}</div>}
        </div>
    );
}

function ProviderCard({ row, now, busy, onActivate, onStart }: {
    row: ModelStatusRow; now: number; busy: boolean;
    onActivate: (name: string) => void; onStart: (name: string) => void;
}) {
    const load = row.load || {};
    const kv = load.kv_usage;
    const showServed = row.served.length > 0;
    return (
        <div className="ms-card">
            <HStack justify="space-between" align="flex-start" gap={3}>
                <div>
                    <div className="ms-name">
                        {row.name}{row.active && <span className="ms-badge">active</span>}
                    </div>
                    <div className="ms-meta">{row.kind} · {row.backend} · {row.endpoint || 'no endpoint'}</div>
                </div>
                <StateLabel state={row.state} />
            </HStack>

            <dl className="ms-kv">
                {row.latency_ms != null && (<><dt>Latency</dt><dd>{row.latency_ms.toFixed(0)} ms</dd></>)}
                <dt>Configured</dt>
                <dd>{row.configured.length ? row.configured.map(m => <span key={m} className="ms-chip">{m}</span>) : '—'}</dd>
                {showServed && (<>
                    <dt>Served now</dt>
                    <dd>{row.served.map(s => (
                        <span key={s.id} className="ms-chip" title={s.root || s.id}>
                            {s.id}{s.max_model_len ? ` · ${fmtTokens(s.max_model_len)} ctx` : ''}
                        </span>
                    ))}</dd>
                </>)}
                {row.state === 'up' && load.running != null && (<>
                    <dt>Requests</dt>
                    <dd>{load.running} running · {load.waiting ?? 0} waiting</dd>
                </>)}
                {row.state === 'up' && kv != null && (<>
                    <dt>KV cache</dt>
                    <dd>
                        {(kv * 100).toFixed(1)}% used
                        {load.kv_tokens ? ` of ${fmtTokens(load.kv_tokens)} tokens` : ''}
                        <div className="ms-meter" role="meter" aria-valuenow={Math.round(kv * 100)}
                            aria-valuemin={0} aria-valuemax={100}>
                            <div style={{ width: `${Math.min(100, kv * 100)}%` }} />
                        </div>
                    </dd>
                </>)}
                {row.service && (<>
                    <dt>Process</dt>
                    <dd>
                        pid {row.service.pid}
                        {row.service.started ? ` · up ${fmtAge(now - row.service.started)}` : ''}
                        {row.service.fraction ? ` · ${Math.round(row.service.fraction * 100)}% GPU memory` : ''}
                        {row.service.pinned ? ' · pinned' : ''}
                    </dd>
                </>)}
                {row.shared_with.length > 0 && (<>
                    <dt>Same endpoint</dt><dd>{row.shared_with.join(', ')}</dd>
                </>)}
            </dl>
            {row.error && row.state !== 'stopped' && <div className="ms-err">{row.error}</div>}

            {row.kind === 'chat' && !row.active && (
                <Box mt={2}>
                    <button className="ms-btn" disabled={busy} onClick={() => onActivate(row.name)}>
                        Make active
                    </button>
                </Box>
            )}
            {row.kind !== 'chat' && row.state === 'stopped' && (
                <Box mt={2}>
                    <button className="ms-btn" disabled={busy} onClick={() => onStart(row.name)}>Start</button>
                </Box>
            )}
        </div>
    );
}

const ModelStatusPage = () => {
    const [data, setData] = useState<ModelsStatus | null>(null);
    const [error, setError] = useState('');
    const [busy, setBusy] = useState(false);
    const [showSettings, setShowSettings] = useState(false);

    const refresh = useCallback(() => {
        getModelsStatus()
            .then(d => { setData(d); setError(''); })
            .catch(err => setError(err instanceof Error ? err.message : 'Failed to load'));
    }, []);

    useEffect(() => {
        document.title = 'Model status - Açaí';
        refresh();
        const t = window.setInterval(refresh, REFRESH_MS);
        return () => window.clearInterval(t);
    }, [refresh]);

    const act = async (fn: () => Promise<unknown>) => {
        setBusy(true);
        try { await fn(); } catch (err) {
            setError(err instanceof Error ? err.message : 'Failed');
        } finally { setBusy(false); refresh(); }
    };

    const onActivate = (name: string) => {
        if (!window.confirm(`Make ${name} the active chat provider? A local server may be stopped and another loaded.`)) return;
        act(() => activateProvider(name));
    };
    const onStart = (name: string) => {
        if (!window.confirm(`Start ${name}? It takes GPU memory next to the chat model.`)) return;
        act(() => startHubProvider(name));
    };

    const rows = [...(data?.providers ?? [])].sort((a, b) =>
        (b.active ? 1 : 0) - (a.active ? 1 : 0) || ORDER.indexOf(a.state) - ORDER.indexOf(b.state)
        || a.name.localeCompare(b.name));
    const serving = rows.filter(r => r.state === 'up');
    const models = new Set(serving.flatMap(r => r.served.map(s => s.id)));
    const active = rows.find(r => r.active);
    // providers on one endpoint share its server: count each endpoint once
    const inFlight = [...new Map(serving.map(r => [r.endpoint, r.load?.running ?? 0])).values()]
        .reduce((a, b) => a + b, 0);
    const unreachable = rows.filter(r => r.state === 'down' || r.state === 'error').length;

    return (
        <Box h="100vh" w="100%" bg="var(--bg-page)" overflowY="auto" p={6} className="ms-root">
            <style>{CSS}</style>
            <Box maxW="6xl" mx="auto">
                <HStack justify="space-between" mb={4}>
                    <Heading size="lg" color="var(--text-heading)">Model status</Heading>
                    <HStack gap={4}>
                        {data && <Text fontSize="12px" color="var(--ink-2)">
                            checked {new Date(data.taken * 1000).toLocaleTimeString()} · every {REFRESH_MS / 1000} s
                        </Text>}
                        <button className="ms-btn" onClick={refresh}>Refresh</button>
                    </HStack>
                </HStack>

                {error && <Text color="var(--text-error)" fontSize="sm" mb={3}>{error}</Text>}

                {data && (<>
                    <div className="ms-tiles" style={{ marginBottom: 16 }}>
                        <Tile label="Models available" value={models.size}
                            sub={`from ${serving.length} of ${rows.length} providers`} />
                        <Tile label="Active chat provider" value={active ? STATES[active.state]?.label ?? active.state : '—'}
                            sub={active?.name} />
                        <Tile label="Requests in flight"
                            value={inFlight}
                            sub="running on the serving endpoints" />
                        <Tile label="Unreachable" value={unreachable} sub="external endpoints or errors" />
                    </div>

                    <div className="ms-grid">
                        {rows.map(r => (
                            <ProviderCard key={r.name} row={r} now={data.taken} busy={busy}
                                onActivate={onActivate} onStart={onStart} />
                        ))}
                    </div>
                </>)}
                {!data && !error && <Text color="var(--ink-2)">Checking providers…</Text>}

                <Box mt={8}>
                    <button className="ms-btn" onClick={() => setShowSettings(s => !s)}>
                        {showSettings ? 'Hide provider settings' : 'Edit providers and model sets'}
                    </button>
                    {showSettings && <Box mt={4}><ProviderSettings onChange={refresh} /></Box>}
                </Box>
            </Box>
        </Box>
    );
};

export default ModelStatusPage;
