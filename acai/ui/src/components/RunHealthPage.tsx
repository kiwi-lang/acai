import { useCallback, useEffect, useMemo, useState } from 'react';
import { Box, HStack, Heading, NativeSelect, Spinner, Text } from '@chakra-ui/react';
import { Link } from 'react-router-dom';
import { MemoryChart } from './MemoryChart';
import { VegaChart, breakGaps, topLegend } from './VegaChart';
import type { ChartTheme } from './VegaChart';
import type { MemoryReport } from './MemoryChart';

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
    time_split?: { step: number; buckets: TimeBucket[] };
    memory?: MemoryReport | null;
}
interface LlmSums { calls: number; prompt: number; cached: number; known: number; reused: number; output: number }
interface ServerDelta { queries: number; hits: number; prompt: number; generated: number;
                        preemptions: number; requests: number; hit_rate: number | null }
interface ServerStat {
    endpoint: string; model: string; at: number; running: number; waiting: number;
    kv_usage: number; kv_tokens: number; live_context: number;
    recent: (ServerDelta & { minutes: number }) | null;
    hourly: Array<ServerDelta & { hour: number }>;
    throughput?: Array<{ ts: number; prompt_tps: number; gen_tps: number }>;
    kv?: Array<{ ts: number; usage: number; tokens: number; running: number; waiting: number }>;
}
interface TimeBucket { ts: number; first_token: number; generating: number; tools: number;
                       llm_calls: number; tool_calls: number }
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
.rh-root { --surface-1:#ffffff; --s1:#257de0; --s2:#f47230; --s3:#00b894; --s4:#f2a600; --s5:#ee7fac;
  --ink:#1a202c; --ink-2:#5a6472; --grid:#e8e8e8; --row:#f6f7f9; }
.dark .rh-root { --surface-1:#191919; --s1:#338ced; --s2:#e76624; --s3:#00a888; --s4:#d28e05; --s5:#e24d8b;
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
.rh-scroll { max-height: 480px; overflow: auto; }
.rh-fill { flex: 1 1 0; min-height: 0; position: relative; }
.rh-fill > .rh-scroll { position: absolute; inset: 0; max-height: none; }
.rh-scroll .rh-table thead th { position: sticky; top: 0; background: var(--surface-1); z-index: 1; }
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

function ChartHeader({ title, asTable, onToggle }: { title: string; asTable: boolean; onToggle: () => void }) {
    return (
        <HStack justify="space-between" mb={1}>
            <Text fontWeight={600} fontSize="14px">{title}</Text>
            <button className="rh-btn" onClick={onToggle}>{asTable ? 'Chart' : 'Table'}</button>
        </HStack>
    );
}

function HourlyChart({ hourly }: { hourly: Report['hourly'] }) {
    const [asTable, setAsTable] = useState(false);
    const rows = hourly.map(h => ({
        hour: h.hour, calls: h.calls,
        values: GROUPS.map(g => sumKinds(h, g.kinds)),
    }));
    const labels = GROUPS.map(g => g.label);
    const build = (t: ChartTheme, width: number) => {
        const wide = rows.map(r => ({
            t: r.hour * 1000, t2: (r.hour + 3600) * 1000, calls: r.calls,
            ...Object.fromEntries(labels.map((l, i) => [l, r.values[i]])),
        }));
        return {
            data: { values: wide },
            layer: [
                {
                    // hover band: the whole hour, with every group in the tooltip
                    params: [{ name: 'hover', select: { type: 'point', on: 'pointerover', clear: 'pointerout' } }],
                    mark: { type: 'rect', color: t.row },
                    encoding: {
                        x: { field: 't', type: 'temporal' }, x2: { field: 't2' },
                        opacity: { condition: { param: 'hover', empty: false, value: 1 }, value: 0 },
                        tooltip: [
                            { field: 't', type: 'temporal', title: 'Hour', format: '%b %d %H:00' },
                            { field: 'calls', type: 'quantitative', title: 'Tool calls' },
                            ...labels.map(l => ({ field: l, type: 'quantitative', title: l })),
                        ],
                    },
                },
                {
                    transform: [{ fold: labels, as: ['group', 'n'] },
                                { calculate: `indexof(${JSON.stringify(labels)}, datum.group)`, as: 'k' },
                                { filter: 'datum.n > 0' }],
                    // x and x2 on a time scale make vega-lite draw horizontal bars unless told
                    mark: { type: 'bar', orient: 'vertical', stroke: t.surface, strokeWidth: 2, tooltip: null },
                    encoding: {
                        x: { field: 't', type: 'temporal', title: null,
                             axis: { format: '%H:%M', tickCount: 8 } },
                        x2: { field: 't2' },
                        y: { field: 'n', type: 'quantitative', stack: 'zero', title: null, axis: { tickMinStep: 1, format: 'd' } },
                        color: { field: 'group', type: 'nominal', scale: { domain: labels, range: t.slots.slice(0, 3) },
                                 legend: topLegend(labels, width - 60, t.font) },
                        order: { field: 'k', type: 'quantitative' },
                    },
                },
            ],
        };
    };

    return (
        <div className="rh-card">
            <ChartHeader title="Problems per hour" asTable={asTable} onToggle={() => setAsTable(v => !v)} />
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
                <VegaChart build={build} height={170} label="Problems per hour, stacked by group" deps={[hourly]} />
            )}
        </div>
    );
}

// ---------------------------------------------------------------------------
// Time charts: x is wall time over the selected window
// ---------------------------------------------------------------------------

const fmtNum = (v: number) => (v >= 1e4 ? `${(v / 1e3).toFixed(0)}k`
    : v >= 1e3 ? `${(v / 1e3).toFixed(1)}k` : v >= 10 ? v.toFixed(0) : v.toFixed(v ? 1 : 0));

/** x axis of a time chart: hours, or days and hours past two days */
const timeAxis = (x0: number, x1: number) => ({
    field: 't', type: 'temporal', title: null,
    scale: { domain: [x0 * 1000, x1 * 1000] },
    axis: { format: x1 - x0 > 2 * 86400 ? '%a %H:00' : '%H:%M', tickCount: 6 },
});

interface LineSeries { name: string; points: Array<{ ts: number; v: number }> }

function LineChart({ title, unit, series, x0, x1, note }: {
    title: string; unit: string; series: LineSeries[]; x0: number; x1: number; note?: string;
}) {
    const [asTable, setAsTable] = useState(false);
    const allTs = Array.from(new Set(series.flatMap(s => s.points.map(p => p.ts)))).sort((a, b) => a - b);
    const names = series.map(s => s.name);
    const build = (t: ChartTheme, width: number) => {
        // long rows, a null in each gap of more than 3 steps: the line breaks there (server down)
        const long = series.flatMap(s => {
            const pts = s.points.map(p => ({ t: p.ts * 1000, name: s.name, v: p.v as number | null }));
            const step = pts.length > 1 ? Math.min(...pts.slice(1).map((p, i) => p.t - pts[i].t)) : 60000;
            return breakGaps(pts, 3 * step, tt => ({ t: tt, name: s.name, v: null }));
        });
        const color = { field: 'name', type: 'nominal',
                        scale: { domain: names, range: t.slots.slice(0, names.length) },
                        legend: names.length > 1 ? topLegend(names, width - 60, t.font) : null };
        return {
            data: { values: long },
            encoding: { x: timeAxis(x0, x1) },
            layer: [
                { mark: { type: 'line', strokeWidth: 2, strokeJoin: 'round', strokeCap: 'round' },
                  encoding: { y: { field: 'v', type: 'quantitative', title: unit }, color } },
                {
                    // crosshair: the sample nearest the pointer, every series in the tooltip
                    transform: [{ filter: 'datum.v !== null' },
                                { pivot: 'name', value: 'v', groupby: ['t'] }],
                    params: [{ name: 'hover', select: { type: 'point', fields: ['t'], nearest: true,
                                                         on: 'pointermove', clear: 'pointerout' } }],
                    mark: { type: 'rule', color: t.ink2, strokeDash: [3, 3] },
                    encoding: {
                        opacity: { condition: { param: 'hover', empty: false, value: 1 }, value: 0 },
                        tooltip: [{ field: 't', type: 'temporal', title: 'Time', format: '%b %d %H:%M' },
                                  ...names.map(n => ({ field: n, type: 'quantitative', title: `${n} (${unit})`, format: ',.1f' }))],
                    },
                },
                {
                    transform: [{ filter: { param: 'hover', empty: false } }, { filter: 'datum.v !== null' }],
                    mark: { type: 'point', filled: true, size: 64, stroke: t.surface, strokeWidth: 2, opacity: 1 },
                    encoding: { y: { field: 'v', type: 'quantitative' }, color: { ...color, legend: null } },
                },
            ],
        };
    };
    return (
        <div className="rh-card" style={{ flex: '1 1 420px', minWidth: 0 }}>
            <ChartHeader title={title} asTable={asTable} onToggle={() => setAsTable(v => !v)} />
            {note && <Text fontSize="12px" color="var(--ink-2)" mb={1}>{note}</Text>}
            {!allTs.length ? <Text fontSize="13px" color="gray.500">No samples in this window.</Text> : asTable ? (
                <Box maxH="260px" overflowY="auto">
                    <table className="rh-table">
                        <thead><tr><th>Time</th>{series.map(s => <th key={s.name} className="n">{s.name}</th>)}</tr></thead>
                        <tbody>{[...allTs].reverse().map(ts => (
                            <tr key={ts}><td>{fmtTime(ts)}</td>{series.map(s => {
                                const p = s.points.find(q => q.ts === ts);
                                return <td key={s.name} className="n">{p ? fmtNum(p.v) : '–'}</td>;
                            })}</tr>
                        ))}</tbody>
                    </table>
                </Box>
            ) : (
                <VegaChart build={build} height={names.length > 1 ? 190 : 160} label={title} deps={[JSON.stringify(series), x0, x1]} />
            )}
        </div>
    );
}

/** Generated tokens per second (left axis, solid) with the host's CPU use (right axis, dashed,
 *  % of all cores): the whole machine, and the sandboxes, where the agents' tool calls run. */
function TokCpuChart({ tok, mem, x0, x1 }: {
    tok: LineSeries[]; mem: MemoryReport | null | undefined; x0: number; x1: number;
}) {
    const [asTable, setAsTable] = useState(false);
    const samples = (mem?.samples || []).filter(m => m.cpu_all !== null && m.cpu_all !== undefined);
    const cores = samples.length ? samples[samples.length - 1].cpu_cores || 0 : 0;
    const cpu: LineSeries[] = samples.length ? [
        { name: 'CPU, whole host', points: samples.map(m => ({ ts: m.ts, v: m.cpu_all as number })) },
        { name: 'CPU, sandboxes (tool calls)',
          points: samples.map(m => ({ ts: m.ts, v: (m.cpu_sandboxes ?? 0) as number })) },
    ] : [];
    const all = [...tok, ...cpu];
    const names = all.map(s => s.name);
    const cpuNames = new Set(cpu.map(s => s.name));
    const unitOf = (n: string) => (cpuNames.has(n) ? '%' : 'tok/s');
    const cpuTitle = `CPU, % of ${cores || 'all'} cores`;
    const allTs = Array.from(new Set(all.flatMap(s => s.points.map(p => p.ts)))).sort((a, b) => a - b);
    const build = (t: ChartTheme, width: number) => {
        const long = all.flatMap(s => {
            const axis = cpuNames.has(s.name) ? 'cpu' : 'tok';
            const pts = s.points.map(p => ({ t: p.ts * 1000, name: s.name, axis, v: p.v as number | null }));
            const step = pts.length > 1 ? Math.min(...pts.slice(1).map((p, i) => p.t - pts[i].t)) : 60000;
            return breakGaps(pts, 3 * step, tt => ({ t: tt, name: s.name, axis, v: null }));
        });
        const color = { field: 'name', type: 'nominal',
                        scale: { domain: names, range: t.slots.slice(0, names.length) },
                        legend: topLegend(names, width - 60, t.font) };
        return {
            data: { values: long },
            encoding: { x: timeAxis(x0, x1) },
            layer: [
                { transform: [{ filter: "datum.axis === 'tok'" }],
                  mark: { type: 'line', strokeWidth: 2, strokeJoin: 'round', strokeCap: 'round' },
                  encoding: { y: { field: 'v', type: 'quantitative', title: 'tok/s', axis: { orient: 'left' } },
                              color } },
                { transform: [{ filter: "datum.axis === 'cpu'" }],
                  mark: { type: 'line', strokeWidth: 2, strokeDash: [5, 3], strokeJoin: 'round' },
                  encoding: { y: { field: 'v', type: 'quantitative', title: cpuTitle,
                                   scale: { domain: [0, 100] }, axis: { orient: 'right', grid: false } },
                              color } },
                {
                    // crosshair: the sample nearest the pointer, every series in the tooltip
                    transform: [{ filter: 'datum.v !== null' },
                                { pivot: 'name', value: 'v', groupby: ['t'] }],
                    params: [{ name: 'hover', select: { type: 'point', fields: ['t'], nearest: true,
                                                         on: 'pointermove', clear: 'pointerout' } }],
                    mark: { type: 'rule', color: t.ink2, strokeDash: [3, 3] },
                    encoding: {
                        opacity: { condition: { param: 'hover', empty: false, value: 1 }, value: 0 },
                        tooltip: [{ field: 't', type: 'temporal', title: 'Time', format: '%b %d %H:%M' },
                                  ...names.map(n => ({ field: n, type: 'quantitative',
                                                       title: `${n} (${unitOf(n)})`, format: ',.1f' }))],
                    },
                },
            ],
            resolve: { scale: { y: 'independent' } },
        };
    };
    const title = 'Generated tokens per second and CPU';
    return (
        <div className="rh-card" style={{ flex: '1 1 420px', minWidth: 0 }}>
            <ChartHeader title={title} asTable={asTable} onToggle={() => setAsTable(v => !v)} />
            <Text fontSize="12px" color="var(--ink-2)" mb={1}>
                Solid, left axis: generated tokens per second, from the inference server's counters (all
                clients). Dashed, right axis: CPU use over each minute, % of all cores: the whole host,
                and the sandbox containers, where the agents' tool calls (builds, tests) run.
                {!cpu.length && ' No CPU samples yet (taken every minute by a server that has them).'}
            </Text>
            {!allTs.length ? <Text fontSize="13px" color="gray.500">No samples in this window.</Text> : asTable ? (
                <Box maxH="260px" overflowY="auto">
                    <table className="rh-table">
                        <thead><tr><th>Time</th>{all.map(s => <th key={s.name} className="n">{s.name} ({unitOf(s.name)})</th>)}</tr></thead>
                        <tbody>{[...allTs].reverse().map(ts => (
                            <tr key={ts}><td>{fmtTime(ts)}</td>{all.map(s => {
                                const p = s.points.find(q => q.ts === ts);
                                return <td key={s.name} className="n">{p ? fmtNum(p.v) : '–'}</td>;
                            })}</tr>
                        ))}</tbody>
                    </table>
                </Box>
            ) : (
                <VegaChart build={build} height={200} label={title}
                           deps={[JSON.stringify(all), x0, x1, cores]} />
            )}
        </div>
    );
}

const PHASES: Array<{ key: 'first_token' | 'generating' | 'tools'; label: string }> = [
    { key: 'first_token', label: 'Waiting for the first token' },
    { key: 'generating', label: 'Generating' },
    { key: 'tools', label: 'Running tools' },
];

function TimeSplitChart({ split, x0, x1, missing }: {
    split: NonNullable<Report['time_split']>; x0: number; x1: number; missing?: boolean;
}) {
    const [asTable, setAsTable] = useState(false);
    const rows = split.buckets;
    const total = (b: TimeBucket) => b.first_token + b.generating + b.tools;
    const sums = PHASES.map(p => rows.reduce((a, b) => a + b[p.key], 0));
    const all = sums.reduce((a, b) => a + b, 0);
    const labels = PHASES.map((p, i) => `${p.label}${all ? ` ${Math.round((100 * sums[i]) / all)} %` : ''}`);
    const mins = Math.round(split.step / 60);
    const build = (t: ChartTheme, width: number) => {
        // a bucket's value is drawn at its middle
        const wide = rows.map(b => ({
            t: (b.ts + split.step / 2) * 1000, llm: b.llm_calls, tools_n: b.tool_calls,
            ...Object.fromEntries(PHASES.map((p, i) => [labels[i], +b[p.key].toFixed(3)])),
        }));
        return {
            data: { values: wide },
            encoding: { x: timeAxis(x0, x1) },
            layer: [
                {
                    transform: [{ fold: labels, as: ['phase', 'runs'] },
                                { calculate: `indexof(${JSON.stringify(labels)}, datum.phase)`, as: 'k' }],
                    mark: { type: 'area' },
                    encoding: {
                        y: { field: 'runs', type: 'quantitative', stack: 'zero', title: 'runs' },
                        color: { field: 'phase', type: 'nominal', scale: { domain: labels, range: t.slots.slice(0, 3) },
                                 legend: topLegend(labels, width - 60, t.font) },
                        order: { field: 'k', type: 'quantitative' },
                    },
                },
                {
                    params: [{ name: 'hover', select: { type: 'point', fields: ['t'], nearest: true,
                                                         on: 'pointermove', clear: 'pointerout' } }],
                    mark: { type: 'rule', color: t.ink2, strokeDash: [3, 3] },
                    encoding: {
                        opacity: { condition: { param: 'hover', empty: false, value: 1 }, value: 0 },
                        tooltip: [
                            { field: 't', type: 'temporal', title: `Time (${mins} min)`, format: '%b %d %H:%M' },
                            ...[...labels].reverse().map(l => ({ field: l, type: 'quantitative', title: `${l} (runs)`, format: '.2f' })),
                            { field: 'llm', type: 'quantitative', title: 'LLM calls' },
                            { field: 'tools_n', type: 'quantitative', title: 'Tool calls' },
                        ],
                    },
                },
            ],
        };
    };
    return (
        <div className="rh-card">
            <ChartHeader title="Where the runs' time goes" asTable={asTable} onToggle={() => setAsTable(v => !v)} />
            <Text fontSize="12px" color="var(--ink-2)" mb={1}>
                Runs busy in each phase (y: runs), on average over {mins} min (time summed over the runs working at once,
                counted when a call ends). The gap up to the number of runs working is time between calls.
            </Text>
            {!rows.some(total) ? <Text fontSize="13px" color="gray.500">{missing
                ? 'The ACAI server does not record call times yet: it fills in after the server restarts on the new code.'
                : 'No timed calls in this window yet (times are recorded from the restart that added them).'}</Text> : asTable ? (
                <Box maxH="260px" overflowY="auto">
                    <table className="rh-table">
                        <thead><tr><th>Time</th>{PHASES.map(p => <th key={p.key} className="n">{p.label}</th>)}
                            <th className="n">LLM calls</th><th className="n">Tool calls</th></tr></thead>
                        <tbody>{rows.filter(total).reverse().map(b => (
                            <tr key={b.ts}><td>{fmtTime(b.ts)}</td>
                                {PHASES.map(p => <td key={p.key} className="n">{b[p.key].toFixed(2)}</td>)}
                                <td className="n">{b.llm_calls}</td><td className="n">{b.tool_calls}</td></tr>
                        ))}</tbody>
                    </table>
                </Box>
            ) : (
                <VegaChart build={build} height={200} label="Runs busy per phase, stacked" deps={[split, x0, x1]} />
            )}
        </div>
    );
}

function MemorySection({ data }: { data: Report }) {
    const mem = data.memory;
    if (mem === undefined) return null;     // an older server
    const m = mem || { step: 0, samples: [], latest: null, peak: null };
    const now = m.latest, peak = m.peak;
    const g = (v: number | null | undefined) => (v === null || v === undefined ? '–' : `${v.toFixed(1)} GiB`);
    return (
        <Box display="flex" flexDirection="column" gap={3}>
            <Heading size="md">Memory</Heading>
            {now && peak && (
                <div className="rh-tiles">
                    <Tile label="Used now" value={g(now.used)} sub={`of ${g(now.total)} · ${g(now.cached)} page cache`} />
                    <Tile label="Peak used" value={g(peak.used)} sub={fmtTime(peak.ts)} />
                    <Tile label="Room left at the peak" value={g(peak.floor - peak.used)}
                          sub="before memwatch kills the LLM server" />
                    <Tile label="Sandboxes running" value={now.sandbox_count}
                          sub={`${g(now.sandboxes)} used · ${g(now.sandbox_cap)} if all slots fill`} />
                </div>
            )}
            <div className="rh-card">
                <MemoryChart mem={m} x0={data.since} x1={Date.now() / 1000} />
                <Text fontSize="12px" color="var(--ink-2)" mt={1}>
                    Used = total − available, sampled every minute (each point is the highest sample of
                    its interval). The GPU allocates from system RAM and is charged to no cgroup: that part
                    is used memory minus all cgroups. Dotted line: memory used if every sandbox slot filled
                    its limit.
                </Text>
            </div>
        </Box>
    );
}

function ThroughputSection({ data }: { data: Report }) {
    const x1 = Date.now() / 1000, x0 = data.since;
    const servers = [...(data.servers || [])].sort((a, b) => a.endpoint.localeCompare(b.endpoint)).slice(0, 3);
    const name = (s: ServerStat) => s.model || s.endpoint;
    const mk = (key: 'prompt_tps' | 'gen_tps'): LineSeries[] => servers.map(s => ({
        name: name(s), points: (s.throughput || []).map(p => ({ ts: p.ts, v: p[key] })),
    }));
    return (
        <Box display="flex" flexDirection="column" gap={3}>
            <Heading size="md">Throughput and time</Heading>
            <HStack align="stretch" gap={3} wrap="wrap">
                <TokCpuChart tok={mk('gen_tps')} mem={data.memory} x0={x0} x1={x1} />
                <LineChart title="Prompt tokens per second" unit="tok/s" series={mk('prompt_tps')} x0={x0} x1={x1}
                           note="Prompt tokens of the requests, the part the prefix cache served included." />
            </HStack>
            {/* an older server sends no time_split: show the chart with why it is empty */}
            <TimeSplitChart split={data.time_split || { step: 300, buckets: [] }} x0={x0} x1={x1}
                            missing={!data.time_split} />
        </Box>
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

function KvChart({ servers, x0, x1 }: { servers: ServerStat[]; x0: number; x1: number }) {
    const [asTable, setAsTable] = useState(false);
    const list = servers.filter(s => (s.kv || []).length).slice(0, 3);
    const name = (s: ServerStat) => s.model || s.endpoint;
    const rows = list.flatMap(s => (s.kv || []).map(p => ({
        t: p.ts * 1000, name: name(s), pct: +(100 * p.usage).toFixed(1),
        used: Math.round(p.usage * p.tokens), size: p.tokens, running: p.running, waiting: p.waiting })));
    const peak = rows.reduce((m, r) => (r.pct > m.pct ? r : m), rows[0] || { pct: 0, used: 0, size: 0 } as any);
    const names = list.map(name);
    const build = (t: ChartTheme, width: number) => {
        // points are each bucket's peak sample, so neighbours can be seconds apart: the median
        // spacing, not the smallest, tells a gap (server down) from the sampling
        const diffs = rows.slice(1).map((r, i) => r.t - rows[i].t).filter(d => d > 0).sort((a, b) => a - b);
        const step = diffs.length ? diffs[Math.floor(diffs.length / 2)] : 60000;
        const long = names.flatMap(n => breakGaps(rows.filter(r => r.name === n), 3 * step,
                                                   tt => ({ t: tt, name: n, pct: null as any } as any)));
        return {
            data: { values: long },
            encoding: { x: timeAxis(x0, x1) },
            layer: [
                { mark: { type: 'line', strokeWidth: 2, strokeJoin: 'round', interpolate: 'step-after' },
                  encoding: { y: { field: 'pct', type: 'quantitative', title: '% of KV cache',
                                   scale: { domain: [0, 100] }, axis: { labelExpr: "datum.value + ' %'" } },
                              color: { field: 'name', type: 'nominal', scale: { domain: names, range: t.slots.slice(0, names.length) },
                                       legend: names.length > 1 ? topLegend(names, width - 60, t.font) : null } } },
                {
                    data: { values: [{ y: peak.pct }] },
                    layer: [
                        { mark: { type: 'rule', strokeDash: [6, 4], strokeWidth: 1, color: t.ink2 },
                          encoding: { y: { field: 'y', type: 'quantitative' }, x: null } },
                        { mark: { type: 'text', align: 'left', baseline: 'bottom', dx: 4, dy: -3, color: t.ink2 },
                          encoding: { y: { field: 'y', type: 'quantitative' }, x: { value: 0 },
                                      text: { value: `peak ${peak.pct} % (${fmtTok(peak.used)} of ${fmtTok(peak.size)} tokens)` } } },
                    ],
                },
                {
                    transform: [{ filter: 'datum.pct !== null' }],
                    params: [{ name: 'hover', select: { type: 'point', fields: ['t'], nearest: true,
                                                         on: 'pointermove', clear: 'pointerout' } }],
                    mark: { type: 'rule', color: t.ink2, strokeDash: [3, 3] },
                    encoding: {
                        opacity: { condition: { param: 'hover', empty: false, value: 1 }, value: 0 },
                        tooltip: [{ field: 't', type: 'temporal', title: 'Time', format: '%b %d %H:%M' },
                                  { field: 'name', title: 'Server' },
                                  { field: 'pct', type: 'quantitative', title: 'KV cache used (%)' },
                                  { field: 'used', type: 'quantitative', title: 'Tokens in it', format: ',' },
                                  { field: 'running', type: 'quantitative', title: 'Requests running' },
                                  { field: 'waiting', type: 'quantitative', title: 'Requests waiting' }],
                    },
                },
            ],
        };
    };
    return (
        <div className="rh-card">
            <ChartHeader title="KV cache used" asTable={asTable} onToggle={() => setAsTable(v => !v)} />
            <Text fontSize="12px" color="var(--ink-2)" mb={1}>
                Share of the server's KV cache held by requests in flight, sampled every minute (each point is the
                highest sample of its interval). Room above the peak is what the cache can give back.
            </Text>
            {!rows.length ? <Text fontSize="13px" color="gray.500">No KV samples in this window.</Text> : asTable ? (
                <Box maxH="260px" overflowY="auto">
                    <table className="rh-table">
                        <thead><tr><th>Time</th><th>Server</th><th className="n">KV used</th><th className="n">Tokens</th>
                            <th className="n">Running</th><th className="n">Waiting</th></tr></thead>
                        <tbody>{[...rows].reverse().map(r => (
                            <tr key={`${r.name}-${r.t}`}><td>{fmtTime(r.t / 1000)}</td><td>{r.name}</td>
                                <td className="n">{r.pct} %</td><td className="n">{fmtTok(r.used)}</td>
                                <td className="n">{r.running}</td><td className="n">{r.waiting}</td></tr>
                        ))}</tbody>
                    </table>
                </Box>
            ) : (
                <VegaChart build={build} height={180} label="KV cache used over time" deps={[JSON.stringify(rows), x0, x1]} />
            )}
        </div>
    );
}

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

// "Last seen" choices of the Context per run table, in minutes (0: the whole window)
const SEEN = [{ m: 60, label: 'Last seen < 60 min' }, { m: 360, label: 'Last seen < 6 h' },
              { m: 0, label: 'Whole window' }];

function SeenSelect({ value, onChange }: { value: number; onChange: (m: number) => void }) {
    return (
        <NativeSelect.Root size="sm" width="190px">
            <NativeSelect.Field value={String(value)} onChange={e => onChange(Number(e.target.value))}>
                {SEEN.map(o => <option key={o.m} value={o.m}>{o.label}</option>)}
            </NativeSelect.Field>
            <NativeSelect.Indicator />
        </NativeSelect.Root>
    );
}
const seenText = (m: number) => (m ? `in the last ${m < 120 ? `${m} min` : `${m / 60} h`}` : 'in this period');

function ContextRuns({ runs, seenMin }: { runs: RunRow[]; seenMin: number }) {
    const cut = seenMin ? Date.now() / 1000 - seenMin * 60 : 0;
    const data = runs.filter(r => r.llm_calls && r.last_at >= cut).map(r => ({
        ...r,
        avg: (r.prompt_tokens || 0) / Math.max(1, r.llm_calls || 1),
        reused_share: r.prompt_tokens ? (r.reused_tokens || 0) / r.prompt_tokens : 0,
        cached_share: r.cached_known && r.prompt_tokens ? (r.cached_tokens || 0) / r.prompt_tokens : -1,
    }));
    const { sorted, th } = useSorted(data, 'last_at');
    if (!data.length) return <Text fontSize="13px" color="gray.500">
        No LLM calls recorded {seenText(seenMin)}.</Text>;
    return (
        <div className="rh-scroll">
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
        </div>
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

function TicketsTable({ rows, seenMin }: { rows: TicketRow[]; seenMin: number }) {
    const cut = seenMin ? Date.now() / 1000 - seenMin * 60 : 0;
    const data: TicketRow[] = rows.filter(r => (r.last_at || 0) >= cut).map(r => ({
        ...r,
        repeats: (r.loop_repeat || 0),
        refused: (r.loop_block || 0) + (r.loop_cap || 0),
        lost: (r.sandbox_evict || 0) + (r.run_released || 0),
        failed: (r.context_overflow || 0) + (r.limit || 0) + (r.run_error || 0) + (r.loop_stop || 0),
    }));
    const { sorted, th } = useSorted(data, 'last_at');
    if (!data.length) return <Text fontSize="13px" color="gray.500">No ticket runs {seenText(seenMin)}.</Text>;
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
                    <td className="n"><Num v={r.errors} />
                        {r.calls ? <div style={{ fontSize: 11.5, color: 'var(--ink-2)' }}>{pct(r.errors, r.calls)}</div> : null}</td>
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

const EVENTS_SHOWN = 50;

function EventsList({ events, titles }: { events: HealthEvent[]; titles: Record<string, string> }) {
    const [kind, setKind] = useState('');
    const kinds = useMemo(() => Array.from(new Set(events.map(e => e.kind))), [events]);
    const matching = kind ? events.filter(e => e.kind === kind) : events;
    const shown = matching.slice(0, EVENTS_SHOWN);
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
                {matching.length > shown.length && (
                    <Text fontSize="12px" color="var(--ink-2)">the latest {shown.length} of {matching.length}</Text>
                )}
            </HStack>
            {/* fills the card's height (set by the By tool card beside it), scrolls inside */}
            <div className="rh-fill"><div className="rh-scroll">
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
            </div></div>
        </>
    );
}

export default function RunHealthPage() {
    const [hours, setHours] = useState(() => Number(new URLSearchParams(window.location.hash.split('?')[1] || '').get('hours')) || 24);
    const [project, setProject] = useState('');
    const [seenMin, setSeenMin] = useState(60);
    const [ticketSeenMin, setTicketSeenMin] = useState(60);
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

                    <MemorySection data={data} />

                    <ThroughputSection data={data} />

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
                        <KvChart servers={data.servers || []} x0={data.since} x1={Date.now() / 1000} />
                        {(data.servers || []).map(sv => <ServerCard key={sv.endpoint} s={sv} />)}
                        {!(data.servers || []).length && (
                            <Text fontSize="13px" color="gray.500">No inference server counters yet (sampled every minute).</Text>
                        )}
                        <div className="rh-card">
                            <HStack justify="space-between" mb={2}>
                                <Text fontWeight={600} fontSize="14px">Context per run</Text>
                                <SeenSelect value={seenMin} onChange={setSeenMin} />
                            </HStack>
                            <Box overflowX="auto"><ContextRuns runs={data.runs as RunRow[]} seenMin={seenMin} /></Box>
                        </div>
                    </Box>

                    <div className="rh-card">
                        <HStack justify="space-between" mb={2}>
                            <Text fontWeight={600} fontSize="14px">By ticket</Text>
                            <SeenSelect value={ticketSeenMin} onChange={setTicketSeenMin} />
                        </HStack>
                        <Box overflowX="auto"><TicketsTable rows={data.tickets} seenMin={ticketSeenMin} /></Box>
                    </div>

                    <HStack align="stretch" gap={5} wrap="wrap">
                        <div className="rh-card" style={{ flex: '1 1 420px' }}>
                            <Text fontWeight={600} fontSize="14px" mb={2}>By tool</Text>
                            <ToolsTable rows={data.tools} />
                        </div>
                        {/* as tall as By tool (the events scroll inside), at least 360 px */}
                        <div className="rh-card" style={{ flex: '2 1 640px', minWidth: 0, minHeight: 360,
                                                          display: 'flex', flexDirection: 'column' }}>
                            <Text fontWeight={600} fontSize="14px" mb={2}>Recent events</Text>
                            <EventsList events={data.events} titles={titles} />
                        </div>
                    </HStack>
                </Box>
            )}
        </Box>
        </Box>
    );
}
