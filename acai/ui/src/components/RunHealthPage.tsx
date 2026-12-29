import { useCallback, useEffect, useMemo, useState } from 'react';
import { Box, HStack, Heading, NativeSelect, Spinner, Text } from '@chakra-ui/react';
import { Link } from 'react-router-dom';

// Run health: what goes wrong in agent runs (acai.utils.run_health, GET /run-health).

interface HealthEvent {
    id: number; ts: number; kind: string; run_id: string; project: string;
    task_id: string; agent: string; tool: string; detail: string;
}
type Counts = Record<string, number>;
// task_id, project, title, runs, calls, errors, last_at, running, interrupted + one count per kind
type TicketRow = Record<string, any>;
interface Report {
    since: number; hours: number; kinds: string[]; totals: Counts;
    calls: number; errors: number;
    hourly: Array<{ hour: number; calls: number } & Counts>;
    tickets: TicketRow[];
    tools: Array<{ tool: string; calls: number; errors: number; loop_repeat: number;
                   loop_block: number; loop_cap: number }>;
    runs: Array<{ run_id: string; started_at: number; last_at: number; project: string;
                  task_id: string; agent: string; calls: number; errors: number;
                  status: string; title: string }>;
    events: HealthEvent[];
    llm?: LlmSums;
    servers?: ServerStat[];
}
interface LlmSums { calls: number; prompt: number; cached: number; known: number; reused: number; output: number }
interface ServerDelta { queries: number; hits: number; prompt: number; generated: number;
                        preemptions: number; requests: number; hit_rate: number | null }
interface ServerStat {
    endpoint: string; model: string; at: number; running: number; waiting: number;
    kv_usage: number; kv_tokens: number; live_context: number;
    recent: (ServerDelta & { minutes: number }) | null;
    hourly: Array<ServerDelta & { hour: number }>;
}
type RunRow = Report['runs'][number] & { llm_calls?: number; prompt_tokens?: number;
    cached_tokens?: number; cached_known?: number; reused_tokens?: number;
    output_tokens?: number; context_tokens?: number };

const KIND_LABEL: Record<string, string> = {
    tool_error: 'Tool error',
    loop_repeat: 'Repeated call',
    loop_block: 'Repeat refused',
    loop_cap: 'Flaky repeat refused',
    loop_stop: 'Run stopped (looping)',
    limit: 'Tool-round cap hit',
    context_overflow: 'Context overflow',
    run_error: 'Run error',
    sandbox_evict: 'Sandbox evicted',
    run_released: 'Run lost to a restart',
    give_up: 'Given back to the planner',
    split: 'Split into parts',
};

// The chart folds the kinds into three groups (three slots: the cap that
// validates all-pairs for colour-vision deficiency).
const GROUPS: Array<{ key: string; label: string; kinds: string[] }> = [
    { key: 'errors', label: 'Tool errors', kinds: ['tool_error'] },
    { key: 'repeats', label: 'Repeated calls', kinds: ['loop_repeat', 'loop_block', 'loop_cap', 'loop_stop'] },
    { key: 'lost', label: 'Lost work', kinds: ['sandbox_evict', 'run_released', 'context_overflow', 'limit', 'run_error'] },
];

const HOURS = [1, 6, 24, 72, 168];

const fmtTime = (ts: number) => new Date(ts * 1000).toLocaleString([], {
    month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' });
const fmtHour = (ts: number) => new Date(ts * 1000).toLocaleString([], {
    weekday: 'short', hour: '2-digit', minute: '2-digit' });
const ago = (ts: number) => {
    const s = Date.now() / 1000 - ts;
    if (s < 90) return `${Math.round(s)} s ago`;
    if (s < 5400) return `${Math.round(s / 60)} min ago`;
    return `${(s / 3600).toFixed(1)} h ago`;
};
const pct = (a: number, b: number) => (b ? `${((100 * a) / b).toFixed(1)} %` : '–');
const sumKinds = (row: Counts, kinds: string[]) => kinds.reduce((n, k) => n + (row[k] || 0), 0);

const STYLE = `
.rh-root { --surface-1:#ffffff; --s1:#257de0; --s2:#f47230; --s3:#00b894;
  --ink:#1a202c; --ink-2:#5a6472; --grid:#e8e8e8; --row:#f6f7f9; }
.dark .rh-root { --surface-1:#191919; --s1:#338ced; --s2:#e76624; --s3:#00a888;
  --ink:#e8e8e8; --ink-2:#a0a7b1; --grid:#333333; --row:#222222; }
.rh-root { color: var(--ink); }
.rh-card { background: var(--surface-1); border: 1px solid var(--grid); border-radius: 10px; padding: 14px 16px; }
.rh-tiles { display: grid; grid-template-columns: repeat(auto-fill, minmax(170px, 1fr)); gap: 10px; }
.rh-tile .v { font-size: 26px; font-weight: 600; font-variant-numeric: tabular-nums; line-height: 1.2; }
.rh-tile .l { font-size: 12.5px; color: var(--ink-2); }
.rh-tile .s { font-size: 12px; color: var(--ink-2); margin-top: 2px; }
.rh-table { width: 100%; border-collapse: collapse; font-size: 13px; }
.rh-table th { text-align: left; font-weight: 600; color: var(--ink-2); font-size: 12px;
  padding: 6px 8px; border-bottom: 1px solid var(--grid); white-space: nowrap; cursor: pointer; user-select: none; }
.rh-table td { padding: 6px 8px; border-bottom: 1px solid var(--grid); vertical-align: top; }
.rh-table td.n, .rh-table th.n { text-align: right; font-variant-numeric: tabular-nums; }
.rh-table tr:hover td { background: var(--row); }
.rh-zero { color: var(--ink-2); opacity: .5; }
.rh-legend { display: flex; gap: 16px; font-size: 12.5px; color: var(--ink-2); }
.rh-legend i { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 6px; vertical-align: -1px; }
.rh-tip { position: absolute; pointer-events: none; background: var(--surface-1); color: var(--ink);
  border: 1px solid var(--grid); border-radius: 8px; padding: 8px 10px; font-size: 12px;
  box-shadow: 0 4px 14px rgba(0,0,0,.15); white-space: nowrap; z-index: 2; }
.rh-tip .row { display: flex; justify-content: space-between; gap: 14px; }
.rh-detail { font-family: ui-monospace, monospace; font-size: 12px; color: var(--ink-2);
  white-space: pre-wrap; word-break: break-word; max-height: 4.5em; overflow: hidden; }
.rh-btn { font-size: 12px; color: var(--ink-2); text-decoration: underline; cursor: pointer; background: none; border: 0; }
`;

function Num({ v }: { v: number }) {
    return <span className={v ? undefined : 'rh-zero'}>{v || 0}</span>;
}

function Tile({ label, value, sub }: { label: string; value: string | number; sub?: string }) {
    return (
        <div className="rh-card rh-tile">
            <div className="l">{label}</div>
            <div className="v">{value}</div>
            {sub && <div className="s">{sub}</div>}
        </div>
    );
}

function HourlyChart({ hourly }: { hourly: Report['hourly'] }) {
    const [hover, setHover] = useState<number | null>(null);
    const [asTable, setAsTable] = useState(false);
    const rows = hourly.map(h => ({
        hour: h.hour, calls: h.calls,
        values: GROUPS.map(g => sumKinds(h, g.kinds)),
    }));
    const max = Math.max(1, ...rows.map(r => r.values.reduce((a, b) => a + b, 0)));
    const W = 900, H = 180, padL = 36, padB = 22, padT = 8;
    const plotW = W - padL - 8, plotH = H - padB - padT;
    const n = Math.max(1, rows.length);
    const slot = plotW / n;
    const barW = Math.max(2, Math.min(28, slot - 2));
    const ticks = [0, Math.round(max / 2), max].filter((v, i, a) => a.indexOf(v) === i);
    const y = (v: number) => padT + plotH - (v / max) * plotH;
    const colors = ['var(--s1)', 'var(--s2)', 'var(--s3)'];
    const labelEvery = Math.ceil(n / 8);

    return (
        <div className="rh-card">
            <HStack justify="space-between" mb={2}>
                <Text fontWeight={600} fontSize="14px">Problems per hour</Text>
                <HStack gap={4}>
                    <div className="rh-legend">
                        {GROUPS.map((g, i) => <span key={g.key}><i style={{ background: colors[i] }} />{g.label}</span>)}
                    </div>
                    <button className="rh-btn" onClick={() => setAsTable(t => !t)}>
                        {asTable ? 'Chart' : 'Table'}
                    </button>
                </HStack>
            </HStack>
            {asTable ? (
                <table className="rh-table">
                    <thead><tr><th>Hour</th><th className="n">Tool calls</th>
                        {GROUPS.map(g => <th key={g.key} className="n">{g.label}</th>)}</tr></thead>
                    <tbody>{rows.filter(r => r.calls || r.values.some(Boolean)).reverse().map(r => (
                        <tr key={r.hour}><td>{fmtHour(r.hour)}</td><td className="n"><Num v={r.calls} /></td>
                            {r.values.map((v, i) => <td key={i} className="n"><Num v={v} /></td>)}</tr>
                    ))}</tbody>
                </table>
            ) : (
                <div style={{ position: 'relative' }}>
                    <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img"
                         aria-label="Problems per hour, stacked by group"
                         onMouseLeave={() => setHover(null)}>
                        {ticks.map(t => (
                            <g key={t}>
                                <line x1={padL} x2={W - 8} y1={y(t)} y2={y(t)} stroke="var(--grid)" strokeWidth={1} />
                                <text x={padL - 6} y={y(t) + 4} textAnchor="end" fontSize={11} fill="var(--ink-2)">{t}</text>
                            </g>
                        ))}
                        {rows.map((r, i) => {
                            const x = padL + i * slot + (slot - barW) / 2;
                            let acc = 0;
                            const segs = r.values.map((v, gi) => {
                                if (!v) return null;
                                const y0 = y(acc), y1 = y(acc + v);
                                acc += v;
                                const top = r.values.slice(gi + 1).every(x2 => !x2);
                                const h = Math.max(1, y0 - y1 - (top ? 0 : 2));
                                return top && h > 4
                                    ? <path key={gi} fill={colors[gi]} d={
                                        `M${x},${y1 + h} V${y1 + 4} Q${x},${y1} ${x + 4},${y1} H${x + barW - 4} ` +
                                        `Q${x + barW},${y1} ${x + barW},${y1 + 4} V${y1 + h} Z`} />
                                    : <rect key={gi} x={x} y={y1} width={barW} height={h} fill={colors[gi]} />;
                            });
                            return (
                                <g key={r.hour}>
                                    {hover === i && <rect x={padL + i * slot} y={padT} width={slot} height={plotH}
                                                          fill="var(--row)" />}
                                    {segs}
                                    <rect x={padL + i * slot} y={padT} width={slot} height={plotH + padB}
                                          fill="transparent" onMouseEnter={() => setHover(i)} />
                                    {i % labelEvery === 0 && (
                                        <text x={padL + i * slot + slot / 2} y={H - 6} textAnchor="middle"
                                              fontSize={11} fill="var(--ink-2)">
                                            {new Date(r.hour * 1000).toLocaleTimeString([], { hour: '2-digit' })}
                                        </text>
                                    )}
                                </g>
                            );
                        })}
                        <line x1={padL} x2={W - 8} y1={padT + plotH} y2={padT + plotH} stroke="var(--ink-2)" strokeWidth={1} />
                    </svg>
                    {hover !== null && rows[hover] && (
                        <div className="rh-tip" style={{
                            left: `${Math.min(80, ((padL + hover * slot + slot) / W) * 100)}%`, top: 4 }}>
                            <div style={{ fontWeight: 600, marginBottom: 4 }}>{fmtHour(rows[hover].hour)}</div>
                            <div className="row"><span>Tool calls</span><span>{rows[hover].calls}</span></div>
                            {GROUPS.map((g, gi) => (
                                <div key={g.key} className="row">
                                    <span><i style={{ display: 'inline-block', width: 8, height: 8, borderRadius: 2,
                                                       background: colors[gi], marginRight: 6 }} />{g.label}</span>
                                    <span>{rows[hover].values[gi]}</span>
                                </div>
                            ))}
                        </div>
                    )}
                </div>
            )}
        </div>
    );
}

const fmtTok = (n: number | null | undefined) => {
    const v = n || 0;
    if (v >= 1e9) return `${(v / 1e9).toFixed(1)} B`;
    if (v >= 1e6) return `${(v / 1e6).toFixed(1)} M`;
    if (v >= 1e3) return `${(v / 1e3).toFixed(0)} k`;
    return String(Math.round(v));
};
const rate = (r: number | null | undefined) => (r === null || r === undefined ? '–' : `${(100 * r).toFixed(1)} %`);

function ServerCard({ s }: { s: ServerStat }) {
    const [hourly, setHourly] = useState(false);
    const over = s.kv_tokens > 0 && s.live_context > s.kv_tokens;
    const fill = s.kv_tokens ? Math.min(1, s.live_context / s.kv_tokens) : 0;
    const r = s.recent;
    const stale = Date.now() / 1000 - s.at > 300;
    return (
        <div className="rh-card">
            <HStack justify="space-between" mb={2} wrap="wrap">
                <Text fontWeight={600} fontSize="14px">
                    {s.model || s.endpoint} <span style={{ fontWeight: 400, color: 'var(--ink-2)', fontSize: 12 }}>
                        {s.endpoint} · sampled {ago(s.at)}{stale ? ' (stale)' : ''}</span>
                </Text>
                <button className="rh-btn" onClick={() => setHourly(h => !h)}>{hourly ? 'Hide hours' : 'Per hour'}</button>
            </HStack>
            <div className="rh-tiles" style={{ marginBottom: 10 }}>
                <Tile label="Prefix cache hit rate (10 min)" value={rate(r?.hit_rate)}
                      sub={r ? `${fmtTok(r.hits)} of ${fmtTok(r.queries)} prompt tokens` : 'no data yet'} />
                <Tile label="Prefill (10 min)" value={fmtTok(r?.prompt)}
                      sub={r ? `${fmtTok((r.prompt || 0) / 600)} tokens/s` : ''} />
                <Tile label="Generated (10 min)" value={fmtTok(r?.generated)}
                      sub={r ? `${((r.generated || 0) / 600).toFixed(1)} tokens/s · ${r.requests || 0} calls` : ''} />
                <Tile label="Preemptions (10 min)" value={r?.preemptions ?? '–'}
                      sub={`${s.running} running · ${s.waiting} waiting`} />
            </div>
            <div style={{ fontSize: 12.5, color: 'var(--ink-2)', marginBottom: 4 }}>
                Live run contexts <b style={{ color: over ? 'var(--s2)' : 'var(--ink)' }}>{fmtTok(s.live_context)}</b> of
                a KV cache of <b style={{ color: 'var(--ink)' }}>{fmtTok(s.kv_tokens)}</b> tokens
                (in use now: {rate(s.kv_usage)})
                {over && <span style={{ color: 'var(--s2)' }}> — the runs do not fit: each call re-reads its whole
                    prompt (cache misses). Run fewer at once or keep the contexts shorter.</span>}
            </div>
            <div style={{ height: 8, background: 'var(--row)', borderRadius: 4, overflow: 'hidden' }}>
                <div style={{ width: `${fill * 100}%`, height: '100%',
                              background: over ? 'var(--s2)' : 'var(--s1)' }} />
            </div>
            {hourly && (
                <table className="rh-table" style={{ marginTop: 10 }}>
                    <thead><tr><th>Hour</th><th className="n">Hit rate</th><th className="n">Prompt tokens</th>
                        <th className="n">Prefilled (missed)</th><th className="n">Generated</th>
                        <th className="n">Calls</th><th className="n">Preemptions</th></tr></thead>
                    <tbody>{[...s.hourly].reverse().map(h => (
                        <tr key={h.hour}><td>{fmtHour(h.hour)}</td><td className="n">{rate(h.hit_rate)}</td>
                            <td className="n">{fmtTok(h.queries)}</td>
                            <td className="n">{fmtTok((h.queries || 0) - (h.hits || 0))}</td>
                            <td className="n">{fmtTok(h.generated)}</td><td className="n"><Num v={h.requests} /></td>
                            <td className="n"><Num v={h.preemptions} /></td></tr>
                    ))}</tbody>
                </table>
            )}
        </div>
    );
}

function ContextRuns({ runs }: { runs: RunRow[] }) {
    const data = runs.filter(r => r.llm_calls).map(r => ({
        ...r,
        avg: (r.prompt_tokens || 0) / Math.max(1, r.llm_calls || 1),
        reused_share: r.prompt_tokens ? (r.reused_tokens || 0) / r.prompt_tokens : 0,
        cached_share: r.cached_known && r.prompt_tokens ? (r.cached_tokens || 0) / r.prompt_tokens : -1,
    }));
    const { sorted, th } = useSorted(data, 'last_at');
    if (!data.length) return <Text fontSize="13px" color="gray.500">No LLM calls recorded in this period.</Text>;
    return (
        <table className="rh-table">
            <thead><tr>{th('title', 'Run', false)}{th('status', 'Status', false)}{th('llm_calls', 'LLM calls')}
                {th('context_tokens', 'Context now')}{th('avg', 'Avg prompt')}{th('prompt_tokens', 'Prompt tokens')}
                {th('reused_share', 'Same prefix as last call')}{th('cached_share', 'Served from cache')}
                {th('output_tokens', 'Generated')}{th('last_at', 'Last seen')}</tr></thead>
            <tbody>{sorted.map(r => (
                <tr key={r.run_id}>
                    <td>{r.project && r.task_id
                        ? <Link to={`/projects/${r.project}/tickets/${r.task_id}`}>{r.title || r.task_id}</Link>
                        : (r.title || r.run_id)}
                        <div style={{ fontSize: 11.5, color: 'var(--ink-2)' }}>{r.agent} · {r.run_id.slice(0, 8)}</div></td>
                    <td>{r.status}</td>
                    <td className="n"><Num v={r.llm_calls || 0} /></td>
                    <td className="n">{fmtTok(r.context_tokens)}</td>
                    <td className="n">{fmtTok(r.avg)}</td>
                    <td className="n">{fmtTok(r.prompt_tokens)}</td>
                    <td className="n">{rate(r.reused_share)}</td>
                    <td className="n">{r.cached_share < 0 ? <span className="rh-zero" title="the server does not report cached tokens (vLLM --enable-prompt-tokens-details)">n/a</span> : rate(r.cached_share)}</td>
                    <td className="n">{fmtTok(r.output_tokens)}</td>
                    <td className="n" title={fmtTime(r.last_at)}>{ago(r.last_at)}</td>
                </tr>
            ))}</tbody>
        </table>
    );
}

type SortKey = string;

function useSorted<T extends Record<string, any>>(rows: T[], initial: SortKey) {
    const [key, setKey] = useState<SortKey>(initial);
    const [desc, setDesc] = useState(true);
    const sorted = useMemo(() => [...rows].sort((a, b) => {
        const av = a[key] ?? 0, bv = b[key] ?? 0;
        const c = typeof av === 'string' ? String(av).localeCompare(String(bv)) : av - bv;
        return desc ? -c : c;
    }), [rows, key, desc]);
    const th = (k: SortKey, label: string, num = true) => (
        <th className={num ? 'n' : undefined} onClick={() => { if (k === key) setDesc(d => !d); else { setKey(k); setDesc(true); } }}>
            {label}{k === key ? (desc ? ' ▾' : ' ▴') : ''}
        </th>
    );
    return { sorted, th };
}

function TicketsTable({ rows }: { rows: TicketRow[] }) {
    const data: TicketRow[] = rows.map(r => ({
        ...r,
        repeats: (r.loop_repeat || 0),
        refused: (r.loop_block || 0) + (r.loop_cap || 0),
        lost: (r.sandbox_evict || 0) + (r.run_released || 0),
        failed: (r.context_overflow || 0) + (r.limit || 0) + (r.run_error || 0) + (r.loop_stop || 0),
    }));
    const { sorted, th } = useSorted(data, 'last_at');
    if (!rows.length) return <Text fontSize="13px" color="gray.500">No ticket runs in this period.</Text>;
    return (
        <table className="rh-table">
            <thead><tr>
                {th('title', 'Ticket', false)}{th('runs', 'Runs')}{th('calls', 'Tool calls')}
                {th('errors', 'Errors')}{th('repeats', 'Repeats')}{th('refused', 'Refused')}
                {th('failed', 'Runs ended badly')}{th('sandbox_evict', 'Sandbox evicted')}
                {th('run_released', 'Lost to restart')}{th('give_up', 'Given back')}{th('split', 'Split')}
                {th('last_at', 'Last seen')}
            </tr></thead>
            <tbody>{sorted.map(r => (
                <tr key={r.task_id}>
                    <td>
                        {r.project
                            ? <Link to={`/projects/${r.project}/tickets/${r.task_id}`}>{r.title || r.task_id}</Link>
                            : (r.title || r.task_id)}
                        <div style={{ fontSize: 11.5, color: 'var(--ink-2)' }}>
                            {r.task_id.slice(0, 8)}{r.running ? ' · running' : ''}{r.interrupted ? ` · ${r.interrupted} interrupted` : ''}
                        </div>
                    </td>
                    <td className="n"><Num v={r.runs} /></td>
                    <td className="n"><Num v={r.calls} /></td>
                    <td className="n"><Num v={r.errors} /> <span className="rh-zero">{r.calls ? pct(r.errors, r.calls) : ''}</span></td>
                    <td className="n"><Num v={r.repeats} /></td>
                    <td className="n"><Num v={r.refused} /></td>
                    <td className="n"><Num v={r.failed} /></td>
                    <td className="n"><Num v={r.sandbox_evict} /></td>
                    <td className="n"><Num v={r.run_released} /></td>
                    <td className="n"><Num v={r.give_up} /></td>
                    <td className="n"><Num v={r.split} /></td>
                    <td className="n" title={fmtTime(r.last_at)}>{ago(r.last_at)}</td>
                </tr>
            ))}</tbody>
        </table>
    );
}

function ToolsTable({ rows }: { rows: Report['tools'] }) {
    const data = rows.map(r => ({ ...r, rate: r.calls ? r.errors / r.calls : 0,
                                  refused: r.loop_block + r.loop_cap }));
    const { sorted, th } = useSorted(data, 'errors');
    if (!rows.length) return <Text fontSize="13px" color="gray.500">No tool calls in this period.</Text>;
    return (
        <table className="rh-table">
            <thead><tr>{th('tool', 'Tool', false)}{th('calls', 'Calls')}{th('errors', 'Errors')}
                {th('rate', 'Error rate')}{th('loop_repeat', 'Repeats')}{th('refused', 'Refused')}</tr></thead>
            <tbody>{sorted.map(r => (
                <tr key={r.tool}>
                    <td style={{ fontFamily: 'ui-monospace, monospace', fontSize: 12.5 }}>{r.tool}</td>
                    <td className="n"><Num v={r.calls} /></td>
                    <td className="n"><Num v={r.errors} /></td>
                    <td className="n">{pct(r.errors, r.calls)}</td>
                    <td className="n"><Num v={r.loop_repeat} /></td>
                    <td className="n"><Num v={r.refused} /></td>
                </tr>
            ))}</tbody>
        </table>
    );
}

function EventsList({ events, titles }: { events: HealthEvent[]; titles: Record<string, string> }) {
    const [kind, setKind] = useState('');
    const kinds = useMemo(() => Array.from(new Set(events.map(e => e.kind))), [events]);
    const shown = kind ? events.filter(e => e.kind === kind) : events;
    return (
        <>
            <HStack mb={2} gap={3}>
                <NativeSelect.Root size="sm" width="240px">
                    <NativeSelect.Field value={kind} onChange={e => setKind(e.target.value)}>
                        <option value="">All kinds ({events.length})</option>
                        {kinds.map(k => <option key={k} value={k}>{KIND_LABEL[k] || k}</option>)}
                    </NativeSelect.Field>
                    <NativeSelect.Indicator />
                </NativeSelect.Root>
            </HStack>
            <table className="rh-table">
                <thead><tr><th>When</th><th>What</th><th>Ticket</th><th>Tool</th><th>Detail</th></tr></thead>
                <tbody>{shown.map(e => (
                    <tr key={e.id}>
                        <td style={{ whiteSpace: 'nowrap' }} title={fmtTime(e.ts)}>{ago(e.ts)}</td>
                        <td style={{ whiteSpace: 'nowrap' }}>{KIND_LABEL[e.kind] || e.kind}</td>
                        <td style={{ maxWidth: 260 }}>
                            {e.task_id
                                ? (e.project
                                    ? <Link to={`/projects/${e.project}/tickets/${e.task_id}`}>{titles[e.task_id] || e.task_id.slice(0, 8)}</Link>
                                    : e.task_id.slice(0, 8))
                                : <span className="rh-zero">–</span>}
                        </td>
                        <td style={{ fontFamily: 'ui-monospace, monospace', fontSize: 12 }}>{e.tool}</td>
                        <td><div className="rh-detail" title={e.detail}>{e.detail}</div></td>
                    </tr>
                ))}</tbody>
            </table>
        </>
    );
}

export default function RunHealthPage() {
    const [hours, setHours] = useState(24);
    const [project, setProject] = useState('');
    const [data, setData] = useState<Report | null>(null);
    const [error, setError] = useState('');

    const load = useCallback(async () => {
        try {
            const q = new URLSearchParams({ hours: String(hours) });
            if (project) q.set('project', project);
            const r = await fetch(`/api/agent/run-health?${q}`);
            if (!r.ok) throw new Error(`HTTP ${r.status}`);
            setData(await r.json());
            setError('');
        } catch (e) {
            setError(String(e));
        }
    }, [hours, project]);

    useEffect(() => {
        load();
        const t = setInterval(load, 30000);
        return () => clearInterval(t);
    }, [load]);

    const projects = useMemo(() => Array.from(new Set(
        (data?.runs || []).map(r => r.project).concat(project ? [project] : []).filter(Boolean))), [data, project]);
    const titles = useMemo(() => Object.fromEntries((data?.tickets || []).map(t => [t.task_id, t.title || ''])), [data]);
    const tt = data?.totals || {};

    return (
        <Box h="100%" overflowY="auto">
        <Box className="rh-root" p={6} maxW="1400px" mx="auto">
            <style>{STYLE}</style>
            <HStack justify="space-between" mb={4} wrap="wrap" gap={3}>
                <Box>
                    <Heading size="lg">Run health</Heading>
                    <Text fontSize="13px" color="gray.500">
                        Tool errors, repeated calls, loop-guard stops, sandbox evictions and runs lost
                        to restarts, recorded as they happen (refreshes every 30 s).
                    </Text>
                </Box>
                <HStack gap={3}>
                    <NativeSelect.Root size="sm" width="160px">
                        <NativeSelect.Field value={project} onChange={e => setProject(e.target.value)}>
                            <option value="">All projects</option>
                            {projects.map(p => <option key={p} value={p}>{p}</option>)}
                        </NativeSelect.Field>
                        <NativeSelect.Indicator />
                    </NativeSelect.Root>
                    <NativeSelect.Root size="sm" width="140px">
                        <NativeSelect.Field value={String(hours)} onChange={e => setHours(Number(e.target.value))}>
                            {HOURS.map(h => <option key={h} value={h}>Last {h < 48 ? `${h} h` : `${h / 24} days`}</option>)}
                        </NativeSelect.Field>
                        <NativeSelect.Indicator />
                    </NativeSelect.Root>
                </HStack>
            </HStack>

            {error && <Text color="red.500" mb={3}>Could not load: {error}</Text>}
            {!data ? <Spinner /> : (
                <Box display="flex" flexDirection="column" gap={5}>
                    <div className="rh-tiles">
                        <Tile label="Tool calls" value={data.calls.toLocaleString()}
                              sub={`${data.runs.length} runs`} />
                        <Tile label="Tool errors" value={data.errors.toLocaleString()} sub={pct(data.errors, data.calls)} />
                        <Tile label="Repeated calls" value={(tt.loop_repeat || 0).toLocaleString()}
                              sub={`${(tt.loop_block || 0) + (tt.loop_cap || 0)} refused by the loop guard`} />
                        <Tile label="Runs ended badly" value={(tt.loop_stop || 0) + (tt.limit || 0) + (tt.context_overflow || 0) + (tt.run_error || 0)}
                              sub={`${tt.loop_stop || 0} looping · ${tt.limit || 0} cap · ${tt.context_overflow || 0} context`} />
                        <Tile label="Sandbox evictions" value={tt.sandbox_evict || 0} sub="a running run lost its sandbox" />
                        <Tile label="Runs lost to restarts" value={tt.run_released || 0}
                              sub={`${tt.give_up || 0} given back · ${tt.split || 0} split`} />
                    </div>

                    <HourlyChart hourly={data.hourly} />

                    <Box display="flex" flexDirection="column" gap={3}>
                        <Heading size="md">Context and cache</Heading>
                        {data.llm && data.llm.calls > 0 && (
                            <div className="rh-tiles">
                                <Tile label="LLM calls" value={data.llm.calls.toLocaleString()}
                                      sub={`${fmtTok(data.llm.output)} tokens generated`} />
                                <Tile label="Prompt tokens sent" value={fmtTok(data.llm.prompt)}
                                      sub={`${fmtTok(data.llm.prompt / Math.max(1, data.llm.calls))} per call`} />
                                <Tile label="Same prefix as the run's last call" value={pct(data.llm.reused, data.llm.prompt)}
                                      sub="what a prefix cache could serve" />
                                <Tile label="Served from the cache" value={data.llm.known ? pct(data.llm.cached, data.llm.prompt) : 'n/a'}
                                      sub={data.llm.known ? `${data.llm.known} calls reported it` : 'the server does not report it per call'} />
                            </div>
                        )}
                        {(data.servers || []).map(sv => <ServerCard key={sv.endpoint} s={sv} />)}
                        {!(data.servers || []).length && (
                            <Text fontSize="13px" color="gray.500">No inference server counters yet (sampled every minute).</Text>
                        )}
                        <div className="rh-card">
                            <Text fontWeight={600} fontSize="14px" mb={2}>Context per run</Text>
                            <Box overflowX="auto"><ContextRuns runs={data.runs as RunRow[]} /></Box>
                        </div>
                    </Box>

                    <div className="rh-card">
                        <Text fontWeight={600} fontSize="14px" mb={2}>By ticket</Text>
                        <Box overflowX="auto"><TicketsTable rows={data.tickets} /></Box>
                    </div>

                    <HStack align="start" gap={5} wrap="wrap">
                        <div className="rh-card" style={{ flex: '1 1 420px' }}>
                            <Text fontWeight={600} fontSize="14px" mb={2}>By tool</Text>
                            <ToolsTable rows={data.tools} />
                        </div>
                        <div className="rh-card" style={{ flex: '2 1 640px', minWidth: 0 }}>
                            <Text fontWeight={600} fontSize="14px" mb={2}>Recent events</Text>
                            <Box overflowX="auto"><EventsList events={data.events} titles={titles} /></Box>
                        </div>
                    </HStack>
                </Box>
            )}
        </Box>
        </Box>
    );
}
