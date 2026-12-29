/* The project's ticket workflow: a flat state machine.  One Entry node lists
 * every state a ticket can be in; each state is wired to the role (agent) that
 * takes tickets there, at most one role per state.  The agent working a
 * ticket picks its next state itself.  Pick a workflow from the library,
 * inspect a node, edit the graph and save it as the project's own workflow or
 * as a template.  Drawn with the Workflows editor's palette and pins. */
import { useCallback, useEffect, useMemo, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import {
    ReactFlow, Background, Controls, MiniMap, BaseEdge, getBezierPath,
    type Node, type Edge, type NodeProps, type EdgeProps, type Connection, type NodeChange,
    applyNodeChanges,
} from '@xyflow/react';
import '@xyflow/react/dist/style.css';
import { Box, HStack, VStack, Text, Button, Badge, Input, Textarea, NativeSelect } from '@chakra-ui/react';
import {
    getProjectWorkflowChoices, getTrackerTemplate, getProjectWorkflow, selectProjectWorkflow,
    saveProjectWorkflow, saveTrackerTemplate, validateTrackerWorkflow, listWorkflows,
    updateProject, getTrackerDispatch,
    type ProjectWorkflow, type TrackerDispatch, type ProjectWorkflowChoices, type WorkflowRole, type WorkflowSummary,
    type PinDef,
} from '../services/api';
import { C, HEADER_H, EXEC_ROW_H, PinHandle } from './WorkflowEditor';
import type { AgentDef, Project, Task } from '../services/types';

/* ─── the flat FSM (mirrors acai/tracker/workflow.py) ───────────── */

const clone = <T,>(v: T): T => JSON.parse(JSON.stringify(v));
const slug = (v: string | null | undefined) => (v || '').trim().toLowerCase().replace(/[^a-z0-9_]+/g, '_').replace(/^_+|_+$/g, '');

const NEW_ROLE: WorkflowRole = {
    goal: '', runner: 'acai', agent: 'coder', model: '', takes: [], working: '', git: 'none',
    branch: 'acai/{id8}-{slug}', publish: 'none', next: '', max_iterations: 0,
    blueprint: '', checks: '', auto: true,
};

/** The role taking tickets in state *s* (at most one). */
const ownerOf = (wf: ProjectWorkflow, s: string) =>
    Object.entries(wf.roles).find(([, r]) => r.takes.includes(s))?.[0] || '';

/** A state only holding tickets a role works on: the role's ⏵ badge, not an Entry pin. */
export function isWorkingOnly(wf: ProjectWorkflow, s: string): boolean {
    if (s === wf.default_state || ownerOf(wf, s)) return false;
    return Object.values(wf.roles).some(r => r.takes.length > 0 && r.working === s);
}

/** The software role (ci) a ticket in *s* waits on, when *s* is a pass-through
 * state only that role takes: the board draws no column for it and shows its
 * tickets in the role's next column with a marker. */
export function waitingOn(wf: ProjectWorkflow, s: string): WorkflowRole | null {
    if (s === wf.default_state || s === wf.error_state || wf.states[s]?.terminal) return null;
    const takers = Object.values(wf.roles).filter(r => r.takes.includes(s));
    if (!takers.length || takers.some(r => r.runner !== 'software')) return null;
    const r = takers[0];
    return r.next && r.next !== s && wf.states[r.next] ? r : null;
}

const targetsOf = (wf: ProjectWorkflow) => Object.keys(wf.states).filter(s => !isWorkingOnly(wf, s));

/** Positions without a saved layout: Entry on the left, roles in a column
 * ordered by the first state they take (so wires do not cross). */
function autoLayout(wf: ProjectWorkflow): Record<string, { x: number; y: number }> {
    const order = targetsOf(wf);
    const first = (r: WorkflowRole) => Math.min(...r.takes.map(s => order.indexOf(s)).filter(i => i >= 0), 999);
    const roles = Object.entries(wf.roles).sort(([, a], [, b]) => first(a) - first(b));
    const out: Record<string, { x: number; y: number }> = { entry: { x: 0, y: 0 } };
    roles.forEach(([name], i) => { out[`role:${name}`] = { x: 380, y: i * 190 }; });
    return out;
}

/* ─── nodes: the Workflows editor's look (C, PinHandle) ─────────── */

const ACCENT = { acai: C.purple, external: C.cyan, entry: C.blue } as const;
const ROW_H = EXEC_ROW_H;

const pin = (id: string, label: string, color: string, side: 'left' | 'right'): PinDef =>
    ({ id, label, color, side, kind: 'exec' });

/** Header + pin rows (inputs left, outputs right) + optional body, like NodeShell. */
function Shell({ title, accent, selected, width, badges, inputs, outputs, connected, children, tooltip, rowLabels }: {
    title: string; accent: string; selected?: boolean; width: number; badges?: React.ReactNode;
    inputs: PinDef[]; outputs: PinDef[]; connected: string[]; children?: React.ReactNode; tooltip?: string;
    /** custom content of output rows (by pin id), instead of the label */
    rowLabels?: Record<string, React.ReactNode>;
}) {
    const rows = Math.max(inputs.length, outputs.length, 1);
    const isConn = new Set(connected);
    return (
        <div title={tooltip} style={{
            background: C.node, borderRadius: 4, width, fontSize: 11, position: 'relative',
            border: `2px solid ${selected ? accent : C.border}`,
        }}>
            <div style={{
                height: HEADER_H, display: 'flex', alignItems: 'center', gap: 6, padding: '0 8px',
                background: accent + '26', borderRadius: '3px 3px 0 0', borderBottom: `1px solid ${C.border}`,
                overflow: 'hidden', whiteSpace: 'nowrap',
            }}>
                <span style={{ color: C.text, fontWeight: 500, fontSize: 11, letterSpacing: '0.02em' }}>{title}</span>
                {badges}
            </div>
            <div style={{ position: 'relative', height: rows * ROW_H, display: 'flex' }}>
                <div style={{ flex: inputs.length ? 1 : 0 }}>
                    {inputs.map(p => (
                        <div key={p.id} style={{ height: ROW_H, display: 'flex', alignItems: 'center', padding: '0 4px 0 12px', fontSize: 10, color: p.color }}>{p.label}</div>
                    ))}
                </div>
                <div style={{ flex: 1 }}>
                    {outputs.map(p => (
                        <div key={p.id} style={{ height: ROW_H, display: 'flex', alignItems: 'center', justifyContent: 'flex-end', gap: 4, padding: '0 12px 0 4px', fontSize: 10, color: p.color }}>
                            {rowLabels?.[p.id] ?? p.label}
                        </div>
                    ))}
                </div>
                {inputs.map((p, i) => <PinHandle key={p.id} pin={p} side="left" top={i * ROW_H + ROW_H / 2} isConnected={isConn.has(p.id)} />)}
                {outputs.map((p, i) => <PinHandle key={p.id} pin={p} side="right" top={i * ROW_H + ROW_H / 2} isConnected={isConn.has(p.id)} />)}
            </div>
            {children && <div style={{ padding: '4px 8px 6px', borderTop: `1px solid ${C.border}` }}>{children}</div>}
        </div>
    );
}

const pill = (text: string, color: string, title?: string) => (
    <span title={title} style={{
        fontSize: 9, lineHeight: '14px', padding: '0 6px', borderRadius: 7, whiteSpace: 'nowrap',
        border: `1px solid ${color}88`, color, background: color + '1a',
    }}>{text}</span>
);

type EntryRow = { state: string; description: string; terminal: boolean; isDefault: boolean; isError: boolean; owner: string; count: number };
type EntryData = { rows: EntryRow[]; connected: string[] };
type RoleData = {
    name: string; role: WorkflowRole; blueprintName: string; workingCount: number; connected: string[];
    /** ACAI roles: 'auto' (the server runs it), 'manual' (role opted out), 'off' (project auto-run off) */
    autoState?: 'auto' | 'manual' | 'off';
    running?: string;       // ticket title the server is running for it
    held?: string;          // why the server paused it
};

/** Every state a ticket can be in, one output pin each, wired to its role. */
const EntryNode = ({ data, selected }: NodeProps<Node<EntryData>>) => {
    const outputs = data.rows.map(r => pin(`s:${r.state}`, r.state,
        r.owner ? C.white : r.terminal ? C.green : C.amber, 'right'));
    outputs.push(pin('s:+', '+ state', C.muted, 'right'));
    const rowLabels: Record<string, React.ReactNode> = {};
    for (const r of data.rows) {
        rowLabels[`s:${r.state}`] = <>
            {r.isDefault && pill('start', C.blue, 'New tickets start here')}
            {r.isError && pill('on error', C.red, 'Failed runs send tickets here')}
            {r.terminal && pill('final', C.green)}
            {r.count > 0 && pill(String(r.count), C.amber, `${r.count} ticket(s) here`)}
            <span title={r.description || (r.owner ? `taken by ${r.owner}` : r.terminal ? 'final state' : 'no role: a person moves these')}
                style={{ color: r.owner ? C.text : r.terminal ? C.green : C.amber }}>{r.state}</span>
        </>;
    }
    return (
        <Shell title="Entry · ticket states" accent={ACCENT.entry} selected={selected} width={260}
            connected={data.connected} inputs={[]} outputs={outputs} rowLabels={rowLabels} />
    );
};

const RoleNode = ({ data, selected }: NodeProps<Node<RoleData>>) => {
    const r = data.role;
    const acai = r.runner === 'acai';
    const chips: string[] = [];
    if (r.next) chips.push(`next: ${r.next}`);
    if (r.git !== 'none') chips.push(`git ${r.git}`);
    if (r.publish !== 'none') chips.push(r.publish === 'pr' ? 'opens PR' : r.publish === 'draft_pr' ? 'draft PR' : 'push');
    if (acai) chips.push(`run: ${data.blueprintName}`);
    if (r.max_iterations > 0) chips.push(`${r.max_iterations} rounds`);
    const autoPill = acai && r.takes.length > 0 && data.autoState && (
        data.autoState === 'auto'
            ? pill(data.running ? '● running' : 'auto', data.running ? C.green : C.blue,
                data.running ? `The server is running: ${data.running}` : 'The server claims and runs its tickets')
            : pill('manual', C.muted, data.autoState === 'off'
                ? 'Project auto-run is off: run with `acai tracker agent` or the ticket view'
                : 'This role is not run automatically'));
    return (
        <Shell
            title={data.name} accent={acai ? ACCENT.acai : ACCENT.external} selected={selected} width={270}
            connected={data.connected} tooltip={r.goal}
            badges={<>
                {r.takes.length > 0 && r.working && pill(
                    `⏵ ${r.working}${data.workingCount ? ` · ${data.workingCount}` : ''}`, C.amber,
                    `While ${data.name} works, its tickets are in ${r.working}`)}
                {autoPill}
                {data.held && pill('paused', C.red, data.held)}
                <span style={{ marginLeft: 'auto', color: C.muted, fontSize: 9 }}>
                    {acai ? r.agent : `external${r.model ? ` · ${r.model}` : ''}`}
                </span>
            </>}
            inputs={[pin('in', r.takes.length ? `takes ${r.takes.join(', ')}` : 'takes nothing (files tickets)',
                r.takes.length ? C.white : C.amber, 'left')]}
            outputs={[]}
        >
            {r.goal && <div style={{
                color: C.muted, fontSize: 10, lineHeight: '13px', overflow: 'hidden',
                display: '-webkit-box', WebkitLineClamp: 2, WebkitBoxOrient: 'vertical',
            }}>{r.goal}</div>}
            {chips.length > 0 && <div style={{ display: 'flex', flexWrap: 'wrap', gap: 3, marginTop: 4 }}>
                {chips.map(c => <span key={c}>{pill(c, c.startsWith('run:') ? C.purple : c.startsWith('next:') ? C.green : C.text)}</span>)}
            </div>}
        </Shell>
    );
};

const nodeTypes = { wfEntry: EntryNode, wfRole: RoleNode };

/** Bezier wire like the editor's exec edge. */
function TrackEdge(props: EdgeProps) {
    const [path] = getBezierPath({
        sourceX: props.sourceX, sourceY: props.sourceY, targetX: props.targetX, targetY: props.targetY,
        sourcePosition: props.sourcePosition, targetPosition: props.targetPosition,
    });
    return <BaseEdge path={path} style={{
        stroke: props.selected ? '#ff6060' : C.white, strokeWidth: props.selected ? 3 : 2,
        opacity: props.selected ? 1 : 0.85,
    }} />;
}

const edgeTypes = { track: TrackEdge };

/* ─── inspector ─────────────────────────────────────────────────── */

const Label = ({ children }: { children: React.ReactNode }) => (
    <Text fontSize="xs" fontWeight="medium" color="var(--text-tertiary)" mb={0.5}>{children}</Text>
);

const inputProps = {
    size: 'xs' as const, bg: 'var(--bg-input)', color: 'var(--text-heading)',
    borderColor: 'var(--border-secondary)',
};

const Select = ({ value, onChange, options }: { value: string; onChange: (v: string) => void; options: [string, string][] }) => (
    <NativeSelect.Root size="xs">
        <NativeSelect.Field value={value} onChange={e => onChange(e.target.value)}
            bg="var(--bg-input)" color="var(--text-heading)" borderColor="var(--border-secondary)">
            {options.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
        </NativeSelect.Field>
        <NativeSelect.Indicator />
    </NativeSelect.Root>
);

/* ─── main view ─────────────────────────────────────────────────── */

interface Props {
    project: Project;
    tasks: Task[];
    agents: AgentDef[];
    /** the workflow in use changed (board columns follow it) */
    onWorkflowChanged: (wf: ProjectWorkflow) => void;
    onProjectChanged: () => void;
}

const ProjectWorkflowView = ({ project, tasks, agents, onWorkflowChanged, onProjectChanged }: Props) => {
    const navigate = useNavigate();
    const [choices, setChoices] = useState<ProjectWorkflowChoices | null>(null);
    const [shown, setShown] = useState<string>('');        // id of the workflow on the canvas
    const [wf, setWf] = useState<ProjectWorkflow | null>(null);
    const [dirty, setDirty] = useState(false);
    const [selected, setSelected] = useState<string>('');  // 'state:x' | 'role:y' | ''
    const [nodes, setNodes] = useState<Node[]>([]);
    const [error, setError] = useState('');
    const [notice, setNotice] = useState('');
    const [check, setCheck] = useState<{ ok: boolean; error?: string; warnings?: string[] } | null>(null);
    const [blueprints, setBlueprints] = useState<WorkflowSummary[]>([]);
    const [checks, setChecks] = useState(project.checks || '');
    const [dispatch, setDispatch] = useState<TrackerDispatch | null>(null);

    const name = project.name;
    const used = choices?.used || '';

    const loadChoices = useCallback(async () => {
        const c = await getProjectWorkflowChoices(name);
        setChoices(c);
        return c;
    }, [name]);

    const show = useCallback(async (id: string, usedId: string) => {
        setError(''); setNotice('');
        try {
            const w = id === usedId ? await getProjectWorkflow(name) : await getTrackerTemplate(id);
            setWf(w); setShown(id); setDirty(false); setSelected('');
        } catch (e: any) { setError(String(e.message || e)); }
    }, [name]);

    useEffect(() => {
        loadChoices().then(c => show(c.used, c.used)).catch(e => setError(String(e.message || e)));
        listWorkflows().then(setBlueprints).catch(() => {});
    }, [loadChoices, show]);

    useEffect(() => { setChecks(project.checks || ''); }, [project.checks]);

    // what the server is running for this project's roles
    useEffect(() => {
        let alive = true;
        const poll = () => getTrackerDispatch().then(d => { if (alive) setDispatch(d); }).catch(() => {});
        poll();
        const t = setInterval(poll, 10000);
        return () => { alive = false; clearInterval(t); };
    }, []);

    // validate while editing
    useEffect(() => {
        if (!wf || !dirty) { setCheck(null); return; }
        const t = setTimeout(() => { validateTrackerWorkflow(wf).then(setCheck).catch(() => {}); }, 300);
        return () => clearTimeout(t);
    }, [wf, dirty]);

    const counts = useMemo(() => {
        const c: Record<string, number> = {};
        for (const t of tasks) c[t.status] = (c[t.status] || 0) + 1;
        return c;
    }, [tasks]);

    const bpName = useCallback((id: string) => {
        if (!id) return 'converse';
        return blueprints.find(b => b.id === id)?.name || id;
    }, [blueprints]);

    // wires: Entry's state pin -> the role taking that state
    const edges = useMemo<Edge[]>(() => {
        if (!wf) return [];
        return Object.entries(wf.roles).flatMap(([r, role]) => role.takes.map(st => ({
            id: `takes|${st}|${r}`, type: 'track', source: 'entry', sourceHandle: `s:${st}`,
            target: `role:${r}`, targetHandle: 'in',
        })));
    }, [wf]);

    useEffect(() => {
        if (!wf) { setNodes([]); return; }
        const auto = autoLayout(wf);
        const rows: EntryRow[] = targetsOf(wf).map(st => ({
            state: st, description: wf.states[st].description, terminal: wf.states[st].terminal,
            isDefault: st === wf.default_state, isError: st === wf.error_state,
            owner: ownerOf(wf, st), count: counts[st] || 0,
        }));
        setNodes(prev => {
            const prevPos = Object.fromEntries(prev.map(n => [n.id, n.position]));
            const pos = (k: string) => wf.layout?.[k] || prevPos[k] || auto[k] || { x: 0, y: 0 };
            return [
                {
                    id: 'entry', type: 'wfEntry', position: pos('entry'), deletable: false,
                    data: { rows, connected: edges.map(e => e.sourceHandle || '') },
                    selected: selected === 'entry',
                },
                ...Object.entries(wf.roles).map(([r, role]) => ({
                    id: `role:${r}`, type: 'wfRole', position: pos(`role:${r}`),
                    data: { name: r, role, blueprintName: bpName(role.blueprint),
                            workingCount: role.takes.length ? counts[role.working] || 0 : 0,
                            connected: role.takes.length ? ['in'] : [],
                            autoState: !project.auto_run ? 'off' : role.auto === false ? 'manual' : 'auto',
                            running: dispatch?.runs.find(x => x.project === name && x.role === r)?.title,
                            held: dispatch?.held.find(x => x.project === name && x.role === r)?.why },
                    selected: selected === `role:${r}`,
                })),
            ];
        });
    }, [wf, edges, counts, selected, bpName, dispatch, project.auto_run, name]);

    const edit = useCallback((fn: (w: ProjectWorkflow) => void) => {
        setWf(prev => {
            if (!prev) return prev;
            const next = clone(prev);
            fn(next);
            return next;
        });
        setDirty(true);
        setNotice('');
    }, []);

    const onNodesChange = useCallback((changes: NodeChange[]) => {
        setNodes(ns => applyNodeChanges(changes, ns));
    }, []);

    // a moved node: keep every position, so the saved graph opens as left
    const onNodeDragStop = useCallback((_: unknown, _node: Node, _dragged: Node[]) => {
        setNodes(ns => {
            const layout = Object.fromEntries(ns.map(n => [n.id, { x: Math.round(n.position.x), y: Math.round(n.position.y) }]));
            setTimeout(() => edit(w => { w.layout = layout; }), 0);
            return ns;
        });
    }, [edit]);

    /** Give *state* to *role*: a state has one owner, so it leaves its old one. */
    const assign = useCallback((st: string, role: string) => {
        if (!wf) return;
        const old = ownerOf(wf, st);
        if (old === role) return;
        edit(w => {
            for (const r of Object.values(w.roles)) r.takes = r.takes.filter(x => x !== st);
            w.roles[role].takes.push(st);
        });
        if (old) setTimeout(() => setNotice(`${st} moved from ${old} to ${role} (a state has one role).`), 0);
    }, [wf, edit]);

    const onConnect = useCallback((c: Connection) => {
        if (!wf || c.source !== 'entry' || !c.target?.startsWith('role:') || !c.sourceHandle?.startsWith('s:')) {
            setNotice("Wire a state pin of the Entry node to a role's takes pin.");
            return;
        }
        const role = c.target.slice(5);
        let st = c.sourceHandle.slice(2);
        if (st === '+') {
            st = slug(window.prompt(`New state, taken by ${role}`));
            if (!st || wf.states[st]) return;
            edit(w => {
                w.states[st] = { description: '', terminal: false };
                w.roles[role].takes.push(st);
            });
            return;
        }
        assign(st, role);
    }, [wf, edit, assign]);

    const onEdgesDelete = useCallback((del: Edge[]) => {
        edit(w => {
            for (const e of del) {
                const [, st, role] = e.id.split('|');
                if (w.roles[role]) w.roles[role].takes = w.roles[role].takes.filter(x => x !== st);
            }
        });
    }, [edit]);

    const addState = () => {
        const st = slug(window.prompt('New state name (e.g. qa)'));
        if (!st || !wf || wf.states[st]) return;
        edit(w => { w.states[st] = { description: '', terminal: false }; });
        setSelected('entry');
    };
    const addRole = () => {
        const r = slug(window.prompt('New role name (e.g. tester)'));
        if (!r || !wf || wf.roles[r]) return;
        edit(w => { w.roles[r] = { ...clone(NEW_ROLE), working: w.default_state }; });
        setSelected(`role:${r}`);
    };

    const deleteState = (st: string) => {
        if (!wf) return;
        const workers = Object.entries(wf.roles).filter(([, r]) => r.working === st).map(([n]) => n);
        if (workers.length) { setNotice(`${st} is where ${workers.join(', ')} work: give them another working state first.`); return; }
        if (st === wf.default_state || st === wf.error_state) { setNotice(`${st} is the start or error state: pick another one first.`); return; }
        if (counts[st]) { setNotice(`${counts[st]} ticket(s) are in ${st}: move them first.`); return; }
        edit(w => {
            delete w.states[st];
            for (const r of Object.values(w.roles)) {
                r.takes = r.takes.filter(x => x !== st);
                if (r.next === st) r.next = '';
            }
        });
    };

    const renameState = (from: string, to: string) => {
        to = slug(to);
        if (!wf || !to || to === from || wf.states[to]) return;
        if (counts[from]) { setNotice(`${counts[from]} ticket(s) are in ${from}: renaming would strand them.`); return; }
        edit(w => {
            w.states = Object.fromEntries(Object.entries(w.states).map(([k, v]) => [k === from ? to : k, v]));
            if (w.default_state === from) w.default_state = to;
            if (w.error_state === from) w.error_state = to;
            for (const r of Object.values(w.roles)) {
                r.takes = r.takes.map(x => x === from ? to : x);
                if (r.working === from) r.working = to;
                if (r.next === from) r.next = to;
            }
        });
    };

    const deleteRole = (role: string) => {
        edit(w => { delete w.roles[role]; delete w.layout?.[`role:${role}`]; });
        setSelected('');
    };

    const renameRole = (from: string, to: string) => {
        to = slug(to);
        if (!wf || !to || to === from || wf.roles[to]) return;
        edit(w => {
            w.roles = Object.fromEntries(Object.entries(w.roles).map(([k, v]) => [k === from ? to : k, v]));
            if (w.layout?.[`role:${from}`]) { w.layout[`role:${to}`] = w.layout[`role:${from}`]; delete w.layout[`role:${from}`]; }
        });
        setSelected(`role:${to}`);
    };

    /* actions */

    const run = async (fn: () => Promise<void>) => {
        setError(''); setNotice('');
        try { await fn(); } catch (e: any) { setError(String(e.message || e)); }
    };

    const useShown = () => run(async () => {
        const w = await selectProjectWorkflow(name, shown);
        onWorkflowChanged(w);
        onProjectChanged();
        await loadChoices();
        setWf(w); setDirty(false);
        setNotice(`${name} now uses ${w.name}.`);
    });

    const saveToProject = () => run(async () => {
        if (!wf) return;
        if (choices?.has_project_copy && shown !== 'project'
            && !window.confirm(`Replace ${name}'s own workflow with this graph? (The hand-written file is kept as workflow.yaml.orig the first time.)`)) return;
        const w = await saveProjectWorkflow(name, wf);
        onWorkflowChanged(w);
        onProjectChanged();
        await loadChoices();
        setWf(w); setShown('project'); setDirty(false);
        setNotice(`Saved as ${name}'s own workflow, now in use.`);
    });

    const saveAsTemplate = () => run(async () => {
        if (!wf) return;
        const id = window.prompt('Template id (lowercase, - and _): any project can pick it', shown !== 'project' ? shown : `${name}-flow`);
        if (!id) return;
        const w = await saveTrackerTemplate(id.trim(), wf);
        await loadChoices();
        if (shown !== used) { setWf(w); setShown(id.trim()); setDirty(false); }
        setNotice(`Saved template ${id.trim()}${shown === used ? ' (the project still uses its current workflow until you pick it)' : ''}.`);
    });

    const setAutoRun = (on: boolean) => run(async () => {
        await updateProject(name, { auto_run: on });
        onProjectChanged();
        setNotice(on ? 'The server now claims and runs tickets for this project\'s ACAI roles.'
                     : 'Auto-run off: ACAI roles run only by hand (ticket view or `acai tracker agent`).');
    });

    const setClangFormat = (on: boolean) => run(async () => {
        await updateProject(name, { clang_format: on });
        onProjectChanged();
        setNotice(on ? 'The file tools now format the C/C++ lines agents edit with clang-format (from the next tool call; the sandbox restarts).'
                     : 'clang-format off: the file tools write what the agents give them.');
    });

    const saveChecks = () => run(async () => {
        await updateProject(name, { checks });
        onProjectChanged();
        setNotice('Project checks saved.');
    });

    /* render */

    const sel = wf && selected.startsWith('role:') && wf.roles[selected.slice(5)]
        ? { name: selected.slice(5), role: wf.roles[selected.slice(5)] } : null;
    const stateOpts: [string, string][] = wf ? Object.keys(wf.states).map(s => [s, s]) : [];
    const targetOpts: [string, string][] = wf ? targetsOf(wf).map(s => [s, s]) : [];
    const stray = wf?.stray_states && shown === used ? Object.entries(wf.stray_states) : [];

    return (
        <HStack flex={1} minH={0} align="stretch" gap={0}>
            <Box flex={1} minW={0} display="flex" flexDirection="column">
                {/* toolbar */}
                <HStack px={4} py={2} gap={2} borderBottom="1px solid" borderColor="var(--border-primary)" flexWrap="wrap">
                    <Text fontSize="xs" color="var(--text-tertiary)">Workflow</Text>
                    <Box minW="260px">
                        <Select
                            value={shown}
                            onChange={id => {
                                if (dirty && !window.confirm('Discard your changes to this graph?')) return;
                                show(id, used);
                            }}
                            options={(choices?.choices || []).map(c => [c.id,
                                `${c.id === 'project' ? `${name}'s own` : c.name} (${c.source})${c.id === used ? ' — in use' : ''}`])}
                        />
                    </Box>
                    {shown && shown !== used && !dirty && (
                        <Button size="xs" colorPalette="blue" onClick={useShown}>Use for {name}</Button>
                    )}
                    {shown === used && !dirty && <Badge colorPalette="green" variant="subtle">in use</Badge>}
                    <Box flex={1} />
                    <Button size="xs" variant="outline" onClick={addState} disabled={!wf}>+ State</Button>
                    <Button size="xs" variant="outline" onClick={addRole} disabled={!wf}>+ Role</Button>
                    {dirty && <>
                        <Button size="xs" colorPalette="green" onClick={saveToProject} disabled={check?.ok === false}>Save as {name}'s workflow</Button>
                        <Button size="xs" variant="outline" onClick={saveAsTemplate} disabled={check?.ok === false}>Save as template…</Button>
                        <Button size="xs" variant="ghost" onClick={() => show(shown, used)}>Discard</Button>
                    </>}
                    {!dirty && wf && <Button size="xs" variant="ghost" onClick={saveAsTemplate}>Save as template…</Button>}
                </HStack>
                {(error || notice || check?.error || (check?.warnings?.length ?? 0) > 0 || stray.length > 0) && (
                    <VStack align="stretch" gap={1} px={4} py={2} borderBottom="1px solid" borderColor="var(--border-primary)">
                        {error && <Text fontSize="xs" color="var(--text-error)">{error}</Text>}
                        {check?.error && <Text fontSize="xs" color="var(--text-error)">Invalid: {check.error}</Text>}
                        {check?.warnings?.map(w => <Text key={w} fontSize="xs" color="orange.400">{w}</Text>)}
                        {notice && <Text fontSize="xs" color="var(--text-secondary)">{notice}</Text>}
                        {stray.length > 0 && <Text fontSize="xs" color="orange.400">
                            Tickets in states this workflow does not have: {stray.map(([s, n]) => `${s} (${n})`).join(', ')}.
                            They stay on the board in their own column; move them from the ticket view.
                        </Text>}
                    </VStack>
                )}
                {/* canvas */}
                <Box flex={1} minH={0}>
                    {nodes.length > 0 && <ReactFlow
                        key={shown}
                        nodes={nodes}
                        edges={edges}
                        nodeTypes={nodeTypes}
                        edgeTypes={edgeTypes}
                        onNodesChange={onNodesChange}
                        onNodeDragStop={onNodeDragStop}
                        onConnect={onConnect}
                        onEdgesDelete={onEdgesDelete}
                        onPaneClick={() => setSelected('')}
                        onNodeClick={(_, n) => setSelected(n.id)}
                        fitView
                        fitViewOptions={{ padding: 0.12 }}
                        minZoom={0.2}
                        colorMode="dark"
                        style={{ background: C.bg }}
                        deleteKeyCode={['Delete', 'Backspace']}
                        proOptions={{ hideAttribution: true }}
                    >
                        <Background gap={20} size={1} color={C.grid} />
                        <Controls style={{ background: '#242424', border: `1px solid ${C.border}`, borderRadius: 4 }} />
                        <MiniMap pannable zoomable style={{ background: '#242424', border: `1px solid ${C.border}`, borderRadius: 4 }}
                            nodeColor={n => n.type === 'wfRole' ? ((n.data as any).role.runner === 'acai' ? C.purple : C.cyan) : C.blue} maskColor="#1d1d1dcc" />
                    </ReactFlow>}
                </Box>
                <Text px={4} py={1} fontSize="10px" color="var(--text-muted)">
                    Wire a state pin of the Entry node to a role's takes pin: that role takes the tickets in that state (one role per state; rewiring moves it).
                    The agent picks each ticket's next state itself (its role's "next" when it names none). ⏵ is where tickets wait while the role works.
                    Amber states have no role: a person moves those tickets. Select a wire and press Delete to remove it.
                </Text>
            </Box>

            {/* inspector */}
            <Box w="340px" flexShrink={0} borderLeft="1px solid" borderColor="var(--border-primary)" overflowY="auto" p={3}>
                {!wf ? <Text fontSize="sm" color="var(--text-muted)">Loading…</Text> : !sel ? (
                    <VStack align="stretch" gap={3}>
                        <Text fontSize="sm" fontWeight="semibold" color="var(--text-heading)">{wf.name}</Text>
                        <Box><Label>Description</Label>
                            <Textarea {...inputProps} rows={2} value={wf.description}
                                onChange={e => edit(w => { w.description = e.target.value; })} />
                        </Box>
                        <HStack gap={2} align="flex-start">
                            <Box flex={1}><Label>Start state (new tickets)</Label>
                                <Select value={wf.default_state} onChange={v => edit(w => { w.default_state = v; })} options={targetOpts} />
                            </Box>
                            <Box flex={1}><Label>Error state (failed runs)</Label>
                                <Select value={wf.error_state} onChange={v => edit(w => { w.error_state = v; })} options={targetOpts} />
                            </Box>
                        </HStack>
                        <Box>
                            <HStack justify="space-between" mb={1}>
                                <Label>States ({Object.keys(wf.states).length})</Label>
                                <Button size="2xs" variant="ghost" onClick={addState}>+ state</Button>
                            </HStack>
                            <VStack align="stretch" gap={1.5}>
                                {Object.entries(wf.states).map(([st, info]) => {
                                    const owner = ownerOf(wf, st);
                                    const workers = Object.entries(wf.roles).filter(([, r]) => r.takes.length && r.working === st).map(([n]) => n);
                                    return (
                                        <Box key={st} p={1.5} borderRadius="md" border="1px solid" borderColor="var(--border-secondary)">
                                            <HStack gap={1}>
                                                <Input {...inputProps} flex={1} fontFamily="mono" defaultValue={st} key={st}
                                                    onBlur={e => renameState(st, e.target.value)} />
                                                <Box w="120px">
                                                    {isWorkingOnly(wf, st)
                                                        ? <Text fontSize="10px" color="var(--text-muted)">⏵ while {workers.join(', ')} works</Text>
                                                        : <Select value={owner} onChange={v => v ? assign(st, v) : edit(w => {
                                                            for (const r of Object.values(w.roles)) r.takes = r.takes.filter(x => x !== st);
                                                        })} options={[['', info.terminal ? '— final' : '— a person'], ...Object.keys(wf.roles).map(r => [r, r] as [string, string])]} />}
                                                </Box>
                                                <Button size="2xs" variant="ghost" title="Delete state" onClick={() => deleteState(st)}>✕</Button>
                                            </HStack>
                                            <HStack gap={2} mt={1}>
                                                <Input {...inputProps} flex={1} placeholder="description" value={info.description}
                                                    onChange={e => edit(w => { w.states[st].description = e.target.value; })} />
                                                <HStack gap={1}>
                                                    <input type="checkbox" checked={info.terminal}
                                                        onChange={e => edit(w => { w.states[st].terminal = e.target.checked; })} />
                                                    <Text fontSize="10px" color="var(--text-secondary)">final</Text>
                                                </HStack>
                                                {counts[st] ? <Badge size="xs" variant="outline">{counts[st]}</Badge> : null}
                                            </HStack>
                                        </Box>
                                    );
                                })}
                            </VStack>
                        </Box>
                        <Box><Label>Base branch (empty: the repo's default)</Label>
                            <Input {...inputProps} value={wf.base_branch} onChange={e => edit(w => { w.base_branch = e.target.value; })} />
                        </Box>
                        <Box borderTop="1px solid" borderColor="var(--border-primary)" pt={3}>
                            <HStack gap={2} align="start">
                                <input type="checkbox" checked={!!project.auto_run} style={{ marginTop: 3 }}
                                    onChange={e => setAutoRun(e.target.checked)} />
                                <Box>
                                    <Text fontSize="xs" fontWeight="600">Run ACAI roles automatically</Text>
                                    <Text fontSize="10px" color="var(--text-muted)">
                                        The server claims each waiting ticket for its ACAI role and runs it (one run per role,
                                        {` ${dispatch?.max_runs ?? 1}`} at most in all; reworks first, then the roles furthest down the chain). Roles with "auto" unchecked are skipped.
                                        Saved at once, not with the workflow.
                                    </Text>
                                </Box>
                            </HStack>
                        </Box>
                        <Box borderTop="1px solid" borderColor="var(--border-primary)" pt={3}>
                            <HStack gap={2} align="start">
                                <input type="checkbox" checked={!!project.clang_format} style={{ marginTop: 3 }}
                                    onChange={e => setClangFormat(e.target.checked)} />
                                <Box>
                                    <Text fontSize="xs" fontWeight="600">Format edited code with clang-format</Text>
                                    <Text fontSize="10px" color="var(--text-muted)">
                                        After each edit, the file tools format the C/C++ lines the agent changed with the
                                        repo's .clang-format (a repo without one is left alone). Sandboxed runs only; turning it
                                        on or off restarts the project's sandboxes. Saved at once.
                                    </Text>
                                </Box>
                            </HStack>
                        </Box>
                        <Box borderTop="1px solid" borderColor="var(--border-primary)" pt={3}>
                            <Label>Project checks (build + tests, run in the clone)</Label>
                            <Textarea {...inputProps} rows={3} fontFamily="mono" value={checks}
                                placeholder="e.g. make && make test"
                                onChange={e => setChecks(e.target.value)} />
                            <HStack mt={1} justify="space-between">
                                <Text fontSize="10px" color="var(--text-muted)">Used by roles without their own checks, e.g. the codebase-solve run graph.</Text>
                                <Button size="xs" variant="outline" onClick={saveChecks} disabled={checks === (project.checks || '')}>Save</Button>
                            </HStack>
                        </Box>
                        <Text fontSize="xs" color="var(--text-muted)">
                            Source: {wf.source || '?'}{wf.path ? ` — ${wf.path}` : ''}. Click a role to inspect it.
                        </Text>
                    </VStack>
                ) : (
                    <VStack align="stretch" gap={3}>
                        <HStack justify="space-between">
                            <Badge colorPalette={sel.role.runner === 'acai' ? 'purple' : sel.role.runner === 'software' ? 'orange' : 'teal'}>role</Badge>
                            <Button size="xs" variant="ghost" color="var(--text-error)" onClick={() => deleteRole(sel.name)}>Delete</Button>
                        </HStack>
                        <Box><Label>Name</Label>
                            <Input {...inputProps} defaultValue={sel.name} key={sel.name}
                                onBlur={e => renameRole(sel.name, e.target.value)} />
                        </Box>
                        <Box><Label>Who plays it</Label>
                            <Select value={sel.role.runner} onChange={v => edit(w => { w.roles[sel.name].runner = v as any; })}
                                options={[['acai', 'An ACAI agent (runs here)'], ['external', 'Outside agent or person (MCP / UI)'],
                                    ['software', 'ACAI itself, no model (CI gate, conflict watch)']]} />
                        </Box>
                        {sel.role.runner === 'software' ? (
                            <Box><Label>What ACAI does</Label>
                                <Select value={sel.role.action || ''} onChange={v => edit(w => { w.roles[sel.name].action = v; })}
                                    options={[['', '—'], ['ci', 'wait for the PR\'s CI: green → next, red → fail state'],
                                        ['conflicts', 'watch approved PRs: conflict with base → fail state']]} />
                            </Box>
                        ) : sel.role.runner === 'acai' ? (
                            <Box><Label>Agent</Label>
                                <Select value={sel.role.agent} onChange={v => edit(w => { w.roles[sel.name].agent = v; })}
                                    options={[...(agents.some(a => a.id === sel.role.agent) ? [] : [[sel.role.agent, sel.role.agent] as [string, string]]),
                                        ...agents.map(a => [a.id, a.name || a.id] as [string, string])]} />
                            </Box>
                        ) : (
                            <Box><Label>Model hint (informative)</Label>
                                <Input {...inputProps} value={sel.role.model} placeholder="claude"
                                    onChange={e => edit(w => { w.roles[sel.name].model = e.target.value; })} />
                            </Box>
                        )}
                        <Box><Label>Goal (the role's instructions)</Label>
                            <Textarea {...inputProps} rows={7} value={sel.role.goal}
                                onChange={e => edit(w => { w.roles[sel.name].goal = e.target.value; })} />
                        </Box>
                        <Box><Label>Takes tickets from (a state has one role: checking one moves it here)</Label>
                            <HStack flexWrap="wrap" gap={2}>
                                {targetsOf(wf).map(st => {
                                    const owner = ownerOf(wf, st);
                                    return (
                                        <HStack key={st} gap={1}>
                                            <input type="checkbox" checked={sel.role.takes.includes(st)}
                                                onChange={e => e.target.checked ? assign(st, sel.name)
                                                    : edit(w => { w.roles[sel.name].takes = w.roles[sel.name].takes.filter(x => x !== st); })} />
                                            <Text fontSize="xs" color={owner && owner !== sel.name ? 'var(--text-muted)' : 'var(--text-secondary)'}>
                                                {st}{owner && owner !== sel.name ? ` (${owner})` : ''}
                                            </Text>
                                        </HStack>
                                    );
                                })}
                            </HStack>
                        </Box>
                        {sel.role.runner !== 'software' && <Box><Label>While it works, the ticket is in (the ⏵ badge)</Label>
                            <Select value={sel.role.working} onChange={v => {
                                if (v !== '__new__') { edit(w => { w.roles[sel.name].working = v; }); return; }
                                const n = window.prompt(`State for tickets ${sel.name} is working on`, `${sel.name}_working`);
                                const st = n?.trim().toLowerCase().replace(/[^a-z0-9_]+/g, '_');
                                if (!st) return;
                                edit(w => {
                                    if (!w.states[st]) w.states[st] = { description: `${sel.name} is working on it`, terminal: false };
                                    w.roles[sel.name].working = st;
                                });
                            }} options={[...stateOpts, ['__new__', '+ new state…']]} />
                        </Box>}
                        <Box><Label>Next state when the agent names none</Label>
                            <Select value={sel.role.next} onChange={v => edit(w => { w.roles[sel.name].next = v; })}
                                options={[['', `— (the error state, ${wf.error_state})`], ...targetOpts]} />
                            <Text fontSize="10px" color="var(--text-muted)" mt={1}>
                                The agent picks the ticket's next state itself: ACAI agents end their reply with
                                "STATE: &lt;state&gt;", outside agents call finish(state).
                            </Text>
                        </Box>
                        {sel.role.runner !== 'software' && <Box><Label>May send tickets to (none checked: any; the error state always)</Label>
                            <HStack flexWrap="wrap" gap={2}>
                                {targetsOf(wf).map(st => (
                                    <HStack key={st} gap={1}>
                                        <input type="checkbox" checked={(sel.role.targets || []).includes(st)}
                                            onChange={e => edit(w => {
                                                const cur = w.roles[sel.name].targets || [];
                                                w.roles[sel.name].targets = e.target.checked ? [...cur, st] : cur.filter(x => x !== st);
                                            })} />
                                        <Text fontSize="xs" color="var(--text-secondary)">{st}</Text>
                                    </HStack>
                                ))}
                            </HStack>
                        </Box>}
                        {sel.role.runner === 'software' && <>
                            <Box><Label>When the action finds a problem, the ticket goes to</Label>
                                <Select value={sel.role.fail || ''} onChange={v => edit(w => { w.roles[sel.name].fail = v; })}
                                    options={[['', `— (the error state, ${wf.error_state})`], ...targetOpts]} />
                            </Box>
                            {sel.role.action === 'ci' && <Box><Label>Minutes to wait for CI (0: 90)</Label>
                                <Input {...inputProps} type="number" value={sel.role.wait || 0}
                                    onChange={e => edit(w => { w.roles[sel.name].wait = Math.max(0, parseInt(e.target.value || '0', 10)); })} />
                            </Box>}
                        </>}
                        {sel.role.runner !== 'software' && <Box><Label>Git</Label>
                            <Select value={sel.role.git} onChange={v => edit(w => {
                                w.roles[sel.name].git = v;
                                if (v !== 'branch') w.roles[sel.name].publish = 'none';
                            })} options={[['none', 'none (works in the project dir)'], ['scratch', 'scratch clone (thrown away)'], ['branch', 'clone on a ticket branch']]} />
                        </Box>}
                        {sel.role.git === 'branch' && <>
                            <Box><Label>Branch name ({'{id8}'}, {'{slug}'}, {'{role}'})</Label>
                                <Input {...inputProps} fontFamily="mono" value={sel.role.branch}
                                    onChange={e => edit(w => { w.roles[sel.name].branch = e.target.value; })} />
                            </Box>
                            <Box><Label>When the run succeeds (unless the ticket goes to {wf.error_state})</Label>
                                <Select value={sel.role.publish} onChange={v => edit(w => { w.roles[sel.name].publish = v; })}
                                    options={[['none', 'keep the branch local'], ['push', 'push the branch'], ['pr', 'push + open a pull request'], ['draft_pr', 'push + open a draft PR']]} />
                            </Box>
                        </>}
                        {sel.role.runner === 'acai' && <>
                            <Box><Label>Run graph (how the agent works)</Label>
                                <HStack gap={1}>
                                    <Box flex={1}>
                                        <Select value={sel.role.blueprint} onChange={v => edit(w => { w.roles[sel.name].blueprint = v; })}
                                            options={[['', 'converse (task default)'],
                                                ...(sel.role.blueprint && !blueprints.some(b => b.id === sel.role.blueprint) ? [[sel.role.blueprint, `${sel.role.blueprint} (missing)`] as [string, string]] : []),
                                                ...blueprints.map(b => [b.id, b.name || b.id] as [string, string])]} />
                                    </Box>
                                    <Button size="xs" variant="outline"
                                        onClick={() => navigate(`/workflows/${sel.role.blueprint || 'converse'}`)}>Open</Button>
                                </HStack>
                            </Box>
                            {sel.role.git === 'branch' && <Box><Label>Checks (empty: the project's)</Label>
                                <Input {...inputProps} fontFamily="mono" value={sel.role.checks}
                                    placeholder={project.checks || 'no project checks set'}
                                    onChange={e => edit(w => { w.roles[sel.name].checks = e.target.value; })} />
                            </Box>}
                            <HStack gap={2}>
                                <input type="checkbox" checked={sel.role.auto !== false}
                                    onChange={e => edit(w => { w.roles[sel.name].auto = e.target.checked; })} />
                                <Text fontSize="xs">Run automatically{project.auto_run ? '' : ' (when the project\'s auto-run is on)'}</Text>
                            </HStack>
                            <Box><Label>Tool rounds per run (0: the agent's cap)</Label>
                                <Input {...inputProps} type="number" value={sel.role.max_iterations}
                                    onChange={e => edit(w => { w.roles[sel.name].max_iterations = Math.max(0, parseInt(e.target.value || '0', 10)); })} />
                            </Box>
                        </>}
                        {sel.role.runner === 'external' && (
                            <Text fontSize="xs" color="var(--text-muted)" fontFamily="mono" whiteSpace="pre-wrap">
                                {`Claude Code:\n  claude mcp add ${name}-${sel.name} -- acai tracker mcp --project ${name} --role ${sel.name}`}
                            </Text>
                        )}
                    </VStack>
                )}
            </Box>
        </HStack>
    );
};

export default ProjectWorkflowView;
