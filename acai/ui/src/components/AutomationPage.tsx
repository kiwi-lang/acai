import { useState, useEffect, useCallback } from 'react';
import { Link } from 'react-router-dom';
import { Box, VStack, HStack, Text, Heading, Badge, Button, Input, Textarea } from '@chakra-ui/react';
import {
    listTriggers, saveTrigger, deleteTrigger, fireTrigger, type Trigger,
    listPermissionRules, addPermissionRule, deletePermissionRule, type PermissionRule,
    listMcpServers, type McpServerStatus,
} from '../services/api';

const fmtTime = (ts?: number | null) => (ts ? new Date(ts * 1000).toLocaleString() : '—');
const STATUS_COLOR: Record<string, string> = { ok: 'green', running: 'blue', parked: 'yellow', error: 'red', failed: 'red' };
const ACTION_COLOR: Record<string, string> = { allow: 'green', ask: 'yellow', deny: 'red' };

type ScheduleKind = 'cron' | 'every' | 'at' | 'manual';

interface TriggerForm {
    id: string; name: string; enabled: boolean;
    kind: ScheduleKind; cron: string; every: string; at: string;
    graph: string; agent: string; project: string; message: string; conversation: string;
}

const EMPTY: TriggerForm = {
    id: '', name: '', enabled: true, kind: 'cron', cron: '0 8 * * 1-5', every: '3600', at: '',
    graph: 'converse', agent: 'default', project: '', message: '', conversation: '',
};

function toForm(t: Trigger): TriggerForm {
    const s = t.schedule || {};
    const kind: ScheduleKind = s.cron ? 'cron' : s.every ? 'every' : s.at ? 'at' : 'manual';
    return {
        id: t.id, name: t.name, enabled: t.enabled, kind,
        cron: s.cron || EMPTY.cron, every: String(s.every || EMPTY.every), at: s.at || '',
        graph: t.target.graph || 'converse', agent: t.target.agent || '', project: t.target.project || '',
        message: t.target.message || '', conversation: t.target.conversation || '',
    };
}

function scheduleText(t: Trigger): string {
    const s = t.schedule || {};
    if (s.cron) return `cron ${s.cron}`;
    if (s.every) return `every ${s.every >= 3600 ? `${s.every / 3600} h` : `${Math.round(s.every / 60)} min`}`;
    if (s.at) return `once at ${s.at}`;
    return 'manual / webhook';
}

const Field = ({ label, children }: { label: string; children: React.ReactNode }) => (
    <Box flex={1} minW="160px">
        <Text fontSize="xs" color="var(--text-secondary)" mb={1}>{label}</Text>
        {children}
    </Box>
);

const AutomationPage = () => {
    const [triggers, setTriggers] = useState<Trigger[]>([]);
    const [rules, setRules] = useState<PermissionRule[]>([]);
    const [mcp, setMcp] = useState<{ servers: McpServerStatus[]; config: string }>({ servers: [], config: '' });
    const [form, setForm] = useState<TriggerForm | null>(null);
    const [rule, setRule] = useState<Partial<PermissionRule>>({ tool: 'shell_bash', match: '*', action: 'ask' });
    const [error, setError] = useState('');

    const refresh = useCallback(() => {
        listTriggers().then(setTriggers).catch(e => setError(String(e.message || e)));
        listPermissionRules().then(r => setRules(r.rules)).catch(() => {});
        listMcpServers().then(setMcp).catch(() => {});
    }, []);

    useEffect(() => {
        refresh();
        const t = setInterval(refresh, 10000);
        return () => clearInterval(t);
    }, [refresh]);

    const run = async (fn: () => Promise<unknown>) => {
        setError('');
        try { await fn(); refresh(); } catch (e) { setError(String((e as Error).message || e)); }
    };

    const submit = () => form && run(async () => {
        const schedule = form.kind === 'cron' ? { cron: form.cron }
            : form.kind === 'every' ? { every: Number(form.every) || 3600 }
            : form.kind === 'at' ? { at: form.at } : {};
        await saveTrigger({
            id: form.id.trim(), name: form.name || form.id, enabled: form.enabled, schedule,
            target: { graph: form.graph, agent: form.agent, project: form.project,
                      message: form.message, conversation: form.conversation },
        });
        setForm(null);
    });

    const set = (patch: Partial<TriggerForm>) => setForm(f => (f ? { ...f, ...patch } : f));

    return (
        <Box p={6} maxW="1100px" mx="auto">
            <VStack align="stretch" gap={6}>
                <Box>
                    <Heading size="lg">Automation</Heading>
                    <Text fontSize="sm" color="var(--text-secondary)">
                        Triggers start turns on a schedule or from a webhook (headless: approvals park on the
                        Approvals page). Permission rules decide which tool calls run, ask or are denied.
                    </Text>
                </Box>
                {error && <Text color="red.400" fontSize="sm">{error}</Text>}

                {/* ── Triggers ─────────────────────────────────────── */}
                <Box>
                    <HStack justify="space-between" mb={2}>
                        <Heading size="md">Triggers</Heading>
                        <Button size="sm" onClick={() => setForm({ ...EMPTY })}>New trigger</Button>
                    </HStack>
                    {form && (
                        <Box p={4} mb={3} borderRadius="md" border="1px solid var(--border-primary)" bg="var(--bg-card)">
                            <VStack align="stretch" gap={3}>
                                <HStack gap={3} flexWrap="wrap">
                                    <Field label="Id"><Input size="sm" value={form.id} onChange={e => set({ id: e.target.value })} placeholder="daily-digest" /></Field>
                                    <Field label="Name"><Input size="sm" value={form.name} onChange={e => set({ name: e.target.value })} /></Field>
                                    <Field label="Schedule">
                                        <HStack gap={1}>
                                            {(['cron', 'every', 'at', 'manual'] as ScheduleKind[]).map(k => (
                                                <Button key={k} size="xs" variant={form.kind === k ? 'solid' : 'outline'}
                                                    onClick={() => set({ kind: k })}>{k}</Button>
                                            ))}
                                        </HStack>
                                    </Field>
                                </HStack>
                                <HStack gap={3} flexWrap="wrap">
                                    {form.kind === 'cron' && <Field label="Cron (min hour dom month dow)"><Input size="sm" value={form.cron} onChange={e => set({ cron: e.target.value })} /></Field>}
                                    {form.kind === 'every' && <Field label="Every (seconds, min 60)"><Input size="sm" value={form.every} onChange={e => set({ every: e.target.value })} /></Field>}
                                    {form.kind === 'at' && <Field label="At (ISO time)"><Input size="sm" value={form.at} onChange={e => set({ at: e.target.value })} placeholder="2026-12-20T09:00" /></Field>}
                                    <Field label="Graph"><Input size="sm" value={form.graph} onChange={e => set({ graph: e.target.value })} placeholder="converse or workflow:<id>" /></Field>
                                    <Field label="Agent"><Input size="sm" value={form.agent} onChange={e => set({ agent: e.target.value })} /></Field>
                                    <Field label="Project"><Input size="sm" value={form.project} onChange={e => set({ project: e.target.value })} /></Field>
                                    <Field label="Conversation (empty = new each run)"><Input size="sm" value={form.conversation} onChange={e => set({ conversation: e.target.value })} /></Field>
                                </HStack>
                                <Field label="Message ({{date}}, {{time}}, {{trigger}}, {{payload}} are filled in)">
                                    <Textarea size="sm" rows={3} value={form.message} onChange={e => set({ message: e.target.value })} />
                                </Field>
                                <HStack>
                                    <Button size="sm" colorPalette="green" onClick={submit} disabled={!form.id.trim() || !form.message.trim()}>Save</Button>
                                    <Button size="sm" variant="outline" onClick={() => set({ enabled: !form.enabled })}>{form.enabled ? 'Enabled' : 'Disabled'}</Button>
                                    <Button size="sm" variant="ghost" onClick={() => setForm(null)}>Cancel</Button>
                                </HStack>
                            </VStack>
                        </Box>
                    )}
                    <VStack align="stretch" gap={2}>
                        {triggers.length === 0 && <Text fontSize="sm" color="var(--text-muted)">No triggers.</Text>}
                        {triggers.map(t => (
                            <HStack key={t.id} p={3} borderRadius="md" border="1px solid var(--border-primary)" gap={3} align="flex-start">
                                <Box flex={1}>
                                    <HStack gap={2}>
                                        <Text fontWeight={600}>{t.name || t.id}</Text>
                                        {!t.enabled && <Badge>disabled</Badge>}
                                        {t.last_status && <Badge colorPalette={STATUS_COLOR[t.last_status] || 'gray'}>{t.last_status}</Badge>}
                                    </HStack>
                                    <Text fontSize="xs" color="var(--text-secondary)">
                                        {scheduleText(t)} · {t.target.graph || 'converse'} · agent {t.target.agent || 'default'}
                                        {' · '}next {fmtTime(t.next_run)} · last {fmtTime(t.last_run)} · {t.runs} runs
                                    </Text>
                                    <Text fontSize="xs" color="var(--text-muted)" lineClamp={2}>{t.target.message}</Text>
                                    {t.last_error && <Text fontSize="xs" color="red.400">{t.last_error}</Text>}
                                    {t.last_conversation && (
                                        <Link to={`/conversations/${t.last_conversation}`} style={{ fontSize: 12, color: 'var(--accent)' }}>
                                            last conversation
                                        </Link>
                                    )}
                                </Box>
                                <Button size="xs" variant="outline" onClick={() => run(() => fireTrigger(t.id))}>Run now</Button>
                                <Button size="xs" variant="outline" onClick={() => setForm(toForm(t))}>Edit</Button>
                                <Button size="xs" variant="ghost" colorPalette="red" onClick={() => run(() => deleteTrigger(t.id))}>Delete</Button>
                            </HStack>
                        ))}
                    </VStack>
                    <Text fontSize="xs" color="var(--text-muted)" mt={2}>
                        Webhook: POST /api/agent/triggers/&lt;id&gt;/fire with {'{"payload": ..., "message"?: ...}'}
                    </Text>
                </Box>

                {/* ── Permission rules ─────────────────────────────── */}
                <Box>
                    <Heading size="md" mb={1}>Permission rules</Heading>
                    <Text fontSize="xs" color="var(--text-secondary)" mb={2}>
                        Used by the approval hook. The last matching rule wins; a shell command is checked
                        sub-command by sub-command and the strictest answer counts. "Always allow" answers add rules here.
                    </Text>
                    <HStack gap={2} mb={2} flexWrap="wrap">
                        <Input size="sm" w="200px" value={rule.tool || ''} onChange={e => setRule({ ...rule, tool: e.target.value })} placeholder="tool glob" />
                        <Input size="sm" w="220px" value={rule.match || ''} onChange={e => setRule({ ...rule, match: e.target.value })} placeholder="command / path glob" />
                        {(['allow', 'ask', 'deny'] as const).map(a => (
                            <Button key={a} size="xs" variant={rule.action === a ? 'solid' : 'outline'}
                                colorPalette={ACTION_COLOR[a]} onClick={() => setRule({ ...rule, action: a })}>{a}</Button>
                        ))}
                        <Input size="sm" w="140px" value={rule.project || ''} onChange={e => setRule({ ...rule, project: e.target.value })} placeholder="project (any)" />
                        <Button size="sm" onClick={() => run(() => addPermissionRule(rule))} disabled={!rule.tool}>Add</Button>
                    </HStack>
                    <VStack align="stretch" gap={1}>
                        {rules.length === 0 && <Text fontSize="sm" color="var(--text-muted)">No saved rules.</Text>}
                        {rules.map((r, i) => (
                            <HStack key={`${r.tool}-${r.match}-${i}`} px={3} py={1.5} borderRadius="md" bg="var(--bg-card)" gap={3}>
                                <Badge colorPalette={ACTION_COLOR[r.action]}>{r.action}</Badge>
                                <Text fontSize="sm" fontFamily="mono">{r.tool}</Text>
                                <Text fontSize="sm" fontFamily="mono" color="var(--text-secondary)">{r.match}</Text>
                                {r.project && <Badge>{r.project}</Badge>}
                                <Text fontSize="xs" color="var(--text-muted)" flex={1}>{r.source} · {fmtTime(r.created)}</Text>
                                <Button size="xs" variant="ghost" colorPalette="red" onClick={() => run(() => deletePermissionRule(i))}>Remove</Button>
                            </HStack>
                        ))}
                    </VStack>
                </Box>

                {/* ── MCP servers ──────────────────────────────────── */}
                <Box>
                    <Heading size="md" mb={1}>MCP servers</Heading>
                    <Text fontSize="xs" color="var(--text-secondary)" mb={2}>
                        Configured in {mcp.config || 'workspace/mcp.json'} (read at start). Agents use them by listing
                        the tool namespace <code>mcp</code> or <code>mcp.&lt;server&gt;</code>.
                    </Text>
                    {mcp.servers.length === 0 && <Text fontSize="sm" color="var(--text-muted)">None configured.</Text>}
                    {mcp.servers.map(s => (
                        <Box key={s.name} px={3} py={2} mb={1} borderRadius="md" bg="var(--bg-card)">
                            <HStack gap={2}>
                                <Text fontWeight={600}>{s.name}</Text>
                                <Badge colorPalette={s.connected ? 'green' : 'red'}>{s.connected ? 'connected' : 'down'}</Badge>
                                <Badge>{s.transport}</Badge>
                                <Text fontSize="xs" color="var(--text-muted)">{s.tools.length} tools</Text>
                            </HStack>
                            {s.error && <Text fontSize="xs" color="red.400">{s.error}</Text>}
                            {s.tools.length > 0 && <Text fontSize="xs" color="var(--text-secondary)" fontFamily="mono">{s.tools.join(', ')}</Text>}
                        </Box>
                    ))}
                </Box>
            </VStack>
        </Box>
    );
};

export default AutomationPage;
