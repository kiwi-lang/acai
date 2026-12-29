import { useEffect, useRef, useState } from 'react';

/** Colours and font of the page around a chart, read from its CSS variables (.rh-root). */
export interface ChartTheme {
    ink: string; ink2: string; grid: string; surface: string; row: string;
    /** categorical slots, in their fixed (validated) order */
    slots: string[];
    font: string; dark: boolean;
}

const FONT_SIZE = 11;
const LEGEND_SIZE = 12;

function readTheme(el: Element): ChartTheme {
    const cs = getComputedStyle(el);
    const v = (n: string) => cs.getPropertyValue(n).trim();
    return {
        ink: v('--ink'), ink2: v('--ink-2'), grid: v('--grid'), surface: v('--surface-1'), row: v('--row'),
        slots: ['--s1', '--s2', '--s3', '--s4', '--s5'].map(v),
        // a real font list: vega measures text on a canvas, where 'inherit' means its default font,
        // so labels were measured in one font and drawn in another
        font: cs.fontFamily || 'sans-serif',
        dark: !!el.closest('.dark'),
    };
}

let canvas: HTMLCanvasElement | null = null;
/** Width of *text* in px, measured the way vega measures it. */
export function textWidth(text: string, font: string, size = LEGEND_SIZE) {
    canvas = canvas || document.createElement('canvas');
    const ctx = canvas.getContext('2d');
    if (!ctx) return text.length * size * 0.6;
    ctx.font = `${size}px ${font}`;
    return ctx.measureText(text).width;
}

/** A horizontal legend above the plot that wraps onto more rows when its items do not fit
 *  in *width* (vega lays a 'top' legend out on one row otherwise, past the chart's edge). */
export function topLegend(labels: string[], width: number, font: string): any {
    const symbol = 10, gap = 6, pad = 18;       // symbol, symbol→label, between items
    const items = labels.map(l => symbol + gap + textWidth(l, font) + pad);
    const total = items.reduce((a, b) => a + b, 0);
    const legend: any = { orient: 'top', direction: 'horizontal', title: null, labelLimit: 0,
                          symbolSize: symbol * symbol, symbolOffset: 0, labelOffset: gap,
                          columnPadding: pad, offset: 10 };
    if (total > width) legend.columns = Math.max(1, Math.floor(width / Math.max(...items)));
    return legend;
}

/** The config every chart shares: the page's font and inks, explicit text sizes. */
export function baseConfig(t: ChartTheme): any {
    return {
        font: t.font,
        background: t.surface,
        view: { stroke: null },
        axis: { gridColor: t.grid, domainColor: t.ink2, tickColor: t.grid, labelColor: t.ink2,
                titleColor: t.ink2, labelFontSize: FONT_SIZE, titleFontSize: FONT_SIZE,
                titleFontWeight: 'normal', labelFont: t.font, titleFont: t.font, labelPadding: 4 },
        axisX: { grid: false, labelOverlap: true, labelFlush: true },
        // 100k, 1.5M from a thousand up; smaller values as they are (0.5 stays 0.5, not 500m)
        axisY: { domain: false, ticks: false, tickCount: 4,
                 labelExpr: "abs(datum.value) >= 1000 ? format(datum.value, '.3~s') : format(datum.value, '~r')" },
        legend: { labelColor: t.ink2, labelFontSize: LEGEND_SIZE, labelFont: t.font, symbolType: 'square',
                  symbolStrokeWidth: 0, labelLimit: 0 },
        text: { font: t.font, fontSize: FONT_SIZE, color: t.ink },
    };
}

/**
 * A Vega-Lite chart at the container's width. *build(theme, width)* returns the spec (without
 * width/config: they are added here). It is re-embedded when *deps* change, when the width
 * changes, and once the page's fonts have loaded (so text is measured in the font drawn).
 */
export function VegaChart({ build, height, label, deps }: {
    build: (t: ChartTheme, width: number) => any; height: number; label: string; deps: unknown[];
}) {
    const ref = useRef<HTMLDivElement>(null);
    const [width, setWidth] = useState(0);

    useEffect(() => {
        const el = ref.current;
        if (!el) return;
        const ro = new ResizeObserver(() => {
            const w = Math.round(el.clientWidth);
            setWidth(prev => (Math.abs(prev - w) > 8 ? w : prev));
        });
        ro.observe(el);
        return () => ro.disconnect();
    }, []);

    useEffect(() => {
        const el = ref.current;
        if (!el || width < 50) return;
        let cancelled = false;
        let view: { finalize: () => void } | null = null;
        (async () => {
            await document.fonts?.ready;
            if (cancelled) return;
            const t = readTheme(el);
            const spec = build(t, width);
            const full = {
                $schema: 'https://vega.github.io/schema/vega-lite/v6.json',
                ...spec,
                width, height,
                autosize: { type: 'fit-x', contains: 'padding' },
                padding: { left: 0, right: 4, top: 2, bottom: 0 },
                config: { ...baseConfig(t), ...(spec.config || {}) },
            };
            const { default: embed } = await import('vega-embed');
            if (cancelled) return;
            // canvas, not svg: the app's reset (* { font-size: inherit }) overrides the font-size
            // attribute of svg <text>, so labels were drawn at 16px after being laid out at 11-12px
            const r = await embed(el, full, { actions: false, renderer: 'canvas',
                                              tooltip: { theme: t.dark ? 'dark' : 'light' } });
            if (cancelled) r.finalize(); else view = r;
        })();
        return () => { cancelled = true; view?.finalize(); };
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [width, height, ...deps]);

    return <div ref={ref} style={{ width: '100%', minHeight: height }} role="img" aria-label={label} />;
}

/** Rows broken where samples are missing: a null row in each gap longer than *maxGap* ms, so the
 *  line or area stops there (a server down) instead of bridging it. */
export function breakGaps<T extends { t: number }>(rows: T[], maxGap: number, blank: (t: number) => T): T[] {
    const out: T[] = [];
    rows.forEach((r, i) => {
        if (i && r.t - rows[i - 1].t > maxGap) out.push(blank(rows[i - 1].t + 1));
        out.push(r);
    });
    return out;
}
