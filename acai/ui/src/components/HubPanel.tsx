import { useState, useEffect, useCallback } from 'react';
import { Box, VStack, HStack, Text, Heading, Badge, Input, IconButton, Spinner } from '@chakra-ui/react';
import {
    getHubStatus, saveHubSettings, startHubProvider, stopHubService, pinHubService, generateImage, synthesizeSpeech,
    uploadMedia, runComfy, type HubStatus, type MediaResult, type MediaFile,
} from '../services/api';

const KIND_COLOR: Record<string, string> = {
    chat: 'blue', embedding: 'teal', image: 'purple', tts: 'orange', image_edit: 'pink', upscale: 'cyan',
    '3d': 'yellow', audio: 'orange', video: 'red',
};

const MediaView = ({ f }: { f: MediaFile }) => {
    if (f.kind === 'images') return <img src={f.url} alt={f.file} style={{ maxWidth: '100%', maxHeight: 480, borderRadius: 4 }} />;
    if (f.kind === 'video') return <video controls src={f.url} style={{ maxWidth: '100%', maxHeight: 480 }} />;
    if (f.kind === 'audio') return <audio controls src={f.url} />;
    return <a href={f.url} download={f.file}><Text fontSize="xs" textDecoration="underline">{f.file}</Text></a>;
};

/** Run a saved ComfyUI workflow provider: prompt and/or input image, outputs shown inline. */
const WorkflowBox = ({ providers, busy, run }: {
    providers: HubStatus['providers']; busy: string; run: (key: string, fn: () => Promise<unknown>) => void;
}) => {
    const [name, setName] = useState(providers[0]?.name || '');
    const [prompt, setPrompt] = useState('');
    const [file, setFile] = useState<File | null>(null);
    const [out, setOut] = useState<{ files: MediaFile[]; model: string; seconds: number } | null>(null);
    const prov = providers.find(p => p.name === name) || providers[0];
    if (!prov) return null;
    const needsPrompt = prov.needs.includes('prompt');
    const needsImage = prov.needs.includes('image');
    const ready = (!needsPrompt || prompt.trim()) && (!needsImage || file);
    return (
        <Box>
            <Text fontSize="xs" fontWeight={600} color="var(--text-secondary)" mb={1}>ComfyUI workflows</Text>
            <HStack gap={2} flexWrap="wrap">
                <select value={prov.name} onChange={e => { setName(e.target.value); setOut(null); }}
                    style={{ fontSize: 12, background: 'transparent', color: 'inherit' }}>
                    {providers.map(p => <option key={p.name} value={p.name}>{p.name} ({p.kind})</option>)}
                </select>
                {needsPrompt && (
                    <Input size="xs" flex={1} minW="200px" placeholder={prov.kind === 'image_edit' ? 'What to change' : 'Prompt'}
                        value={prompt} onChange={e => setPrompt(e.target.value)} />
                )}
                {needsImage && <input type="file" accept="image/*" onChange={e => setFile(e.target.files?.[0] || null)}
                    style={{ fontSize: 12 }} />}
                <Btn label={busy === 'comfy' ? 'Running…' : 'Run'} disabled={!!busy || !ready}
                    onClick={() => run('comfy', async () => {
                        const image = needsImage && file ? (await uploadMedia(file)).path : undefined;
                        setOut(await runComfy(prov.name, { prompt: needsPrompt ? prompt : undefined, image }));
                    })} />
            </HStack>
            {out && (
                <VStack align="stretch" mt={2} gap={1}>
                    {out.files.map(f => <MediaView key={f.path} f={f} />)}
                    <Text fontSize="10px" color="var(--text-tertiary)">{out.model} · {out.seconds}s</Text>
                </VStack>
            )}
        </Box>
    );
};

const Btn = ({ label, onClick, disabled }: { label: string; onClick: () => void; disabled?: boolean }) => (
    <IconButton aria-label={label} size="xs" variant="outline" disabled={disabled} onClick={onClick}>
        <Text fontSize="xs" px={1}>{label}</Text>
    </IconButton>
);

/** Running model services, the GPU memory budget, and quick image / speech generation. */
const HubPanel = () => {
    const [st, setSt] = useState<HubStatus | null>(null);
    const [error, setError] = useState('');
    const [busy, setBusy] = useState('');
    const [prompt, setPrompt] = useState('');
    const [text, setText] = useState('');
    const [image, setImage] = useState<MediaResult | null>(null);
    const [audio, setAudio] = useState<MediaResult | null>(null);

    const refresh = useCallback(() => {
        // fill what an older server does not send yet, so a UI newer than the running service still renders
        getHubStatus().then((r: Partial<HubStatus> & Pick<HubStatus, 'budget' | 'used'>) => setSt({
            ...r,
            services: r.services || [],
            providers: (r.providers || []).map(p => ({ ...p, backend: p.backend || '', needs: p.needs || [] })),
            guard: r.guard || { busy: false, reasons: [] },
            settings: { idle_minutes: 0, idle_include_chat: false, ...(r.settings || {}) },
        })).catch(e => setError(String(e?.message || e)));
    }, []);
    useEffect(() => {
        refresh();
        const t = setInterval(refresh, 10000);
        return () => clearInterval(t);
    }, [refresh]);

    const run = async (key: string, fn: () => Promise<unknown>) => {
        setBusy(key);
        setError('');
        try {
            await fn();
        } catch (e) {
            setError(e instanceof Error ? e.message : String(e));
        } finally {
            setBusy('');
            refresh();
        }
    };

    if (!st) return <Spinner size="sm" />;
    const running = new Set(st.services.map(s => s.provider));
    const startable = st.providers.filter(p => p.kind !== 'chat' && p.managed && !running.has(p.name));
    const has = (kind: string) => st.providers.some(p => p.kind === kind);
    const pct = (f: number) => `${Math.round(f * 100)}%`;

    return (
        <VStack align="stretch" gap={4}>
            <Box>
                <HStack>
                    <Heading size="sm" color="var(--text-primary)" flex={1}>Services</Heading>
                    <Text fontSize="xs" color="var(--text-tertiary)">
                        GPU memory {pct(st.used)} of the {pct(st.budget)} budget
                    </Text>
                </HStack>
                <Box mt={1} h="6px" borderRadius="sm" bg="var(--bg-surface)" overflow="hidden">
                    <Box h="100%" w={`${Math.min(100, (100 * st.used) / Math.max(st.budget, 0.01))}%`}
                        bg={st.used > st.budget ? 'red.400' : 'green.400'} />
                </Box>
                {st.guard.busy && (
                    <Text fontSize="xs" color="orange.300" mt={1}>
                        GPU busy, nothing will start: {st.guard.reasons[0]}
                    </Text>
                )}
                {error && <Text fontSize="xs" color="red.300" mt={1}>{error}</Text>}
            </Box>

            <HStack gap={2} fontSize="xs" color="var(--text-secondary)" flexWrap="wrap">
                <input type="checkbox" checked={st.settings.idle_minutes > 0} disabled={!!busy}
                    onChange={e => run('idle', () => saveHubSettings({ idle_minutes: e.target.checked ? 30 : 0 }))} />
                <Text>Stop unused servers after</Text>
                <Input size="xs" w="60px" type="number" min={1} disabled={!!busy || st.settings.idle_minutes <= 0}
                    defaultValue={st.settings.idle_minutes || 30} key={st.settings.idle_minutes}
                    onBlur={e => {
                        const v = Number(e.target.value);
                        if (v > 0 && v !== st.settings.idle_minutes) run('idle', () => saveHubSettings({ idle_minutes: v }));
                    }} />
                <Text>min</Text>
                <input type="checkbox" checked={st.settings.idle_include_chat}
                    disabled={!!busy || st.settings.idle_minutes <= 0}
                    onChange={e => run('idle', () => saveHubSettings({ idle_include_chat: e.target.checked }))} />
                <Text>including the chat server</Text>
                <Text color="var(--text-tertiary)">(pinned servers never stop)</Text>
            </HStack>

            {st.services.length === 0 ? (
                <Text fontSize="xs" color="var(--text-tertiary)">No model server is running.</Text>
            ) : (
                <VStack align="stretch" gap={1}>
                    {st.services.map(s => (
                        <HStack key={s.name} px={2} py={1.5} borderRadius="sm" bg="var(--bg-surface)">
                            <Badge size="xs" colorPalette={KIND_COLOR[s.kind] || 'gray'}>{s.kind}</Badge>
                            <Box flex={1} minW={0}>
                                <Text fontSize="xs" color="var(--text-primary)" truncate>
                                    {s.provider || s.name} <Text as="span" color="var(--text-tertiary)">{s.model}</Text>
                                </Text>
                                <Text fontSize="10px" color="var(--text-tertiary)">
                                    pid {s.pid} · {pct(s.fraction)} · {s.healthy ? 'ready' : 'loading'}
                                    {' '}· used {new Date(s.last_used * 1000).toLocaleTimeString()}
                                </Text>
                            </Box>
                            <Btn label={s.pinned ? 'Unpin' : 'Pin'} disabled={!!busy}
                                onClick={() => run(`pin-${s.name}`, () => pinHubService(s.name, !s.pinned))} />
                            <Btn label="Stop" disabled={!!busy}
                                onClick={() => run(`stop-${s.name}`, () => stopHubService(s.name))} />
                        </HStack>
                    ))}
                </VStack>
            )}
            {startable.length > 0 && (
                <Box>
                    <Text fontSize="xs" fontWeight={600} color="var(--text-secondary)" mb={1}>Start on demand</Text>
                    <HStack gap={1} flexWrap="wrap">
                        {startable.map(p => (
                            <Btn key={p.name} label={`${p.name} (${p.kind}, ${pct(p.gpu_memory)})`}
                                disabled={!!busy || st.guard.busy}
                                onClick={() => run(`start-${p.name}`, () => startHubProvider(p.name))} />
                        ))}
                    </HStack>
                    <Text fontSize="10px" color="var(--text-tertiary)" mt={1}>
                        Starting may stop the least recently used unpinned server to stay within the budget.
                        Chat providers start when a conversation uses them.
                    </Text>
                </Box>
            )}

            {st.providers.some(p => p.backend === 'comfyui') && (
                <WorkflowBox providers={st.providers.filter(p => p.backend === 'comfyui')} busy={busy} run={run} />
            )}
            {has('image') && (
                <Box>
                    <Text fontSize="xs" fontWeight={600} color="var(--text-secondary)" mb={1}>Image</Text>
                    <HStack>
                        <Input size="xs" placeholder="A prompt" value={prompt} onChange={e => setPrompt(e.target.value)} />
                        <Btn label={busy === 'image' ? 'Generating…' : 'Generate'} disabled={!!busy || !prompt.trim()}
                            onClick={() => run('image', async () => setImage(await generateImage(prompt)))} />
                    </HStack>
                    {image && (
                        <Box mt={2}>
                            <img src={image.url} alt={prompt} style={{ maxWidth: '100%', maxHeight: 480, borderRadius: 4 }} />
                            <Text fontSize="10px" color="var(--text-tertiary)">{image.model} · {image.seconds}s · {image.path}</Text>
                        </Box>
                    )}
                </Box>
            )}
            {has('tts') && (
                <Box>
                    <Text fontSize="xs" fontWeight={600} color="var(--text-secondary)" mb={1}>Speech</Text>
                    <HStack>
                        <Input size="xs" placeholder="Text to read aloud" value={text} onChange={e => setText(e.target.value)} />
                        <Btn label={busy === 'tts' ? 'Synthesizing…' : 'Speak'} disabled={!!busy || !text.trim()}
                            onClick={() => run('tts', async () => setAudio(await synthesizeSpeech(text)))} />
                    </HStack>
                    {audio && (
                        <Box mt={2}>
                            <audio controls src={audio.url} />
                            <Text fontSize="10px" color="var(--text-tertiary)">{audio.model} · {audio.seconds}s</Text>
                        </Box>
                    )}
                </Box>
            )}
        </VStack>
    );
};

export default HubPanel;
