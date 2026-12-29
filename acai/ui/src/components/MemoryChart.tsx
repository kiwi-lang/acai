import { useState } from 'react';
import { HStack, Text } from '@chakra-ui/react';
import { VegaChart, topLegend } from './VegaChart';
import type { ChartTheme } from './VegaChart';

/** One memory_samples row (GiB), see acai/utils/memsample.py. */
export interface MemSample {
    ts: number; total: number; used: number; available: number; cached: number; swap_used: number;
    psi_full: number | null; gpu: number; llm_host: number; acai: number; sandboxes: number;
    sandbox_count: number; other: number; floor: number; sandbox_cap: number;
    /** CPU use over the sample interval, % of all cores (null: first sample, or an older server) */
    cpu_all?: number | null; cpu_sandboxes?: number | null; cpu_cores?: number | null;
}
export interface MemoryReport { step: number; samples: MemSample[]; latest: MemSample | null; peak: MemSample | null }

// stacking order = categorical slot order (validated adjacent pairs): bottom to top
const PARTS: Array<{ key: keyof MemSample; label: string }> = [
    { key: 'gpu', label: 'LLM, GPU memory' },
    { key: 'llm_host', label: 'LLM, host side' },
    { key: 'sandboxes', label: 'Sandboxes' },
    { key: 'acai', label: 'ACAI service' },
    { key: 'other', label: 'Other processes' },
];
const LABELS = PARTS.map(p => p.label);

export function MemoryChart({ mem, x0, x1 }: { mem: MemoryReport; x0: number; x1: number }) {
    const [asTable, setAsTable] = useState(false);
    if (!mem.samples.length) {
        return <Text fontSize="13px" color="gray.500">No memory samples yet (taken every minute).</Text>;
    }
    const total = mem.latest?.total || mem.samples[0].total;
    const floor = mem.latest?.floor || total - 4;
    const worstOf = (s: MemSample) => (s.sandbox_cap ? +(s.used - s.sandboxes + s.sandbox_cap).toFixed(2) : null);

    const build = (t: ChartTheme, width: number) => {
        const rows = mem.samples.map(s => ({
            t: s.ts * 1000, used: s.used, n: s.sandbox_count, worst: worstOf(s),
            ...Object.fromEntries(PARTS.map(p => [p.label, s[p.key] as number])),
        }));
        return {
            data: { values: rows },
            encoding: { x: { field: 't', type: 'temporal', title: null, scale: { domain: [x0 * 1000, x1 * 1000] },
                             axis: { format: x1 - x0 > 2 * 86400 ? '%a %H:00' : '%H:%M', tickCount: 8 } } },
            layer: [
                {
                    transform: [{ fold: LABELS, as: ['part', 'gib'] },
                                { calculate: `indexof(${JSON.stringify(LABELS)}, datum.part)`, as: 'k' }],
                    mark: { type: 'area', interpolate: 'step-after' },
                    encoding: {
                        y: { field: 'gib', type: 'quantitative', stack: 'zero', title: 'GiB',
                             scale: { domain: [0, Math.ceil(total)] } },
                        color: { field: 'part', type: 'nominal', scale: { domain: LABELS, range: t.slots },
                                 legend: topLegend(LABELS, width - 60, t.font) },
                        order: { field: 'k', type: 'quantitative' },
                    },
                },
                {
                    mark: { type: 'line', interpolate: 'step-after', strokeDash: [2, 3], strokeWidth: 2, color: t.ink2 },
                    encoding: { y: { field: 'worst', type: 'quantitative' } },
                },
                {
                    data: { values: [{ y: floor }] },
                    layer: [
                        { mark: { type: 'rule', strokeDash: [6, 4], strokeWidth: 2, color: t.ink },
                          encoding: { y: { field: 'y', type: 'quantitative' }, x: null } },
                        { mark: { type: 'text', align: 'left', baseline: 'bottom', dx: 4, dy: -3 },
                          encoding: { y: { field: 'y', type: 'quantitative' }, x: { value: 0 },
                                      text: { value: `memwatch kills the LLM server above this (${Math.round(total - floor)} GiB left)` } } },
                    ],
                },
                {
                    // crosshair + tooltip: the sample nearest the pointer
                    params: [{ name: 'hover', select: { type: 'point', fields: ['t'], nearest: true,
                                                         on: 'pointermove', clear: 'pointerout' } }],
                    mark: { type: 'rule', strokeWidth: 1, color: t.ink2 },
                    encoding: {
                        opacity: { condition: { param: 'hover', empty: false, value: 1 }, value: 0 },
                        tooltip: [
                            { field: 't', type: 'temporal', title: 'Time', format: '%b %d %H:%M' },
                            { field: 'used', type: 'quantitative', title: 'Used (GiB)', format: '.1f' },
                            ...[...LABELS].reverse().map(l => ({ field: l, type: 'quantitative', title: l, format: '.1f' })),
                            { field: 'n', type: 'quantitative', title: 'Sandboxes running' },
                            { field: 'worst', type: 'quantitative', title: 'If every sandbox slot fills', format: '.1f' },
                        ],
                    },
                },
            ],
        };
    };

    const f = (v: number | null | undefined) => (v === null || v === undefined ? '–' : v.toFixed(1));
    return (
        <>
            <HStack justify="space-between" mb={1}>
                <Text fontWeight={600} fontSize="14px">Memory used, by part (GiB)</Text>
                <button className="rh-btn" onClick={() => setAsTable(v => !v)}>{asTable ? 'Chart' : 'Table'}</button>
            </HStack>
            {asTable ? (
                <div className="rh-scroll">
                    <table className="rh-table">
                        <thead><tr><th>Time</th><th className="n">Used</th>{PARTS.map(p => <th key={p.key} className="n">{p.label}</th>)}
                            <th className="n">Sandboxes</th><th className="n">If sandboxes full</th><th className="n">Kill line</th></tr></thead>
                        <tbody>
                            {[...mem.samples].reverse().map(s => (
                                <tr key={s.ts}>
                                    <td>{new Date(s.ts * 1000).toLocaleString([], { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' })}</td>
                                    <td className="n">{f(s.used)}</td>
                                    {PARTS.map(p => <td key={p.key} className="n">{f(s[p.key] as number)}</td>)}
                                    <td className="n">{s.sandbox_count}</td>
                                    <td className="n">{f(worstOf(s))}</td>
                                    <td className="n">{f(s.floor)}</td>
                                </tr>
                            ))}
                        </tbody>
                    </table>
                </div>
            ) : (
                <VegaChart build={build} height={260} deps={[mem, x0, x1]}
                           label="Memory used over time, stacked by part, with the memwatch kill line" />
            )}
        </>
    );
}
