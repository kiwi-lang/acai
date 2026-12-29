import { useState, type ReactNode } from 'react';
import { Box, HStack, Text, Spinner } from '@chakra-ui/react';
import type { AgentMessage } from '../services/types';
import Markdown from './Markdown';

/* Shared transcript pieces, used by the chat, task details and approvals:
   ToolCallCard (one-line summary, arguments as key/value rows with real text
   blocks for multi-line strings, JSON results pretty-printed, diffs coloured),
   ReasoningBlock, JsonView and ToolIcon. */

export const ToolIcon = () => (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
        <path d="M14.7 6.3a1 1 0 000 1.4l1.6 1.6a1 1 0 001.4 0l3.77-3.77a6 6 0 01-7.94 7.94l-6.91 6.91a2.12 2.12 0 01-3-3l6.91-6.91a6 6 0 017.94-7.94l-3.76 3.76z" />
    </svg>
);

const C = {
    key: 'var(--text-tertiary)',
    str: 'var(--text-code)',
    num: 'var(--stat-disk-write)',
    lit: 'var(--stat-gpu)',
    punct: 'var(--text-muted)',
    add: 'rgba(56, 161, 105, 0.16)',
    del: 'rgba(229, 62, 62, 0.16)',
    hunk: 'var(--stat-cpu)',
};

const SUMMARY_KEYS = ['path', 'file', 'file_path', 'filename', 'command', 'cmd', 'query', 'pattern',
    'symbol', 'name', 'url', 'task_id', 'id', 'target', 'state', 'message'];

const BLOCK_CHARS = 90;
const RESULT_LINES = 40;

type Json = string | number | boolean | null | Json[] | { [k: string]: Json };

function tryJson(text: string): { ok: true; value: Json } | { ok: false } {
    const t = text.trim();
    if (!t || !'{["'.includes(t[0])) return { ok: false };
    try { return { ok: true, value: JSON.parse(t) }; } catch { return { ok: false }; }
}

function oneLine(s: string, max = 70): string {
    const flat = s.replace(/\s+/g, ' ').trim();
    return flat.length > max ? flat.slice(0, max - 1) + '…' : flat;
}

function summarize(args: Json | undefined): string {
    if (args == null) return '';
    if (typeof args !== 'object') return oneLine(String(args));
    if (Array.isArray(args)) return `${args.length} item${args.length === 1 ? '' : 's'}`;
    const entries = Object.entries(args);
    if (!entries.length) return '';
    const scalar = ([, v]: [string, Json]) => v != null && typeof v !== 'object';
    const pick = SUMMARY_KEYS.map(k => entries.find(([ek, v]) => ek === k && scalar([ek, v]))).find(Boolean)
        || entries.find(scalar);
    if (!pick) return entries.map(([k]) => k).join(', ');
    const rest = entries.length - 1;
    return oneLine(String(pick[1])) + (rest > 0 ? `  +${rest}` : '');
}

function looksLikeDiff(s: string): boolean {
    return /^(--- |\+\+\+ |@@ |diff --git )/m.test(s) && /^[+-]/m.test(s);
}

const TextBlock = ({ text, maxLines }: { text: string; maxLines?: number }) => {
    const [all, setAll] = useState(false);
    const lines = text.split('\n');
    const clipped = maxLines && !all && lines.length > maxLines;
    const shown = clipped ? lines.slice(0, maxLines) : lines;
    const diff = looksLikeDiff(text);
    return (
        <Box bg="var(--bg-code-inline)" borderRadius="sm" px={2} py={1.5} overflowX="auto"
            fontFamily="mono" fontSize="xs" color="var(--text-secondary)" w="100%">
            {diff ? shown.map((l, i) => {
                const bg = l.startsWith('+') && !l.startsWith('+++') ? C.add
                    : l.startsWith('-') && !l.startsWith('---') ? C.del : undefined;
                const color = l.startsWith('@@') ? C.hunk : undefined;
                return <Box key={i} bg={bg} color={color} whiteSpace="pre" minH="1em">{l}</Box>;
            }) : <Box whiteSpace="pre-wrap" wordBreak="break-word">{shown.join('\n')}</Box>}
            {clipped && (
                <Text as="button" mt={1} fontSize="2xs" color="var(--text-link)"
                    onClick={(e: React.MouseEvent) => { e.stopPropagation(); setAll(true); }}>
                    show {lines.length - maxLines!} more lines
                </Text>
            )}
        </Box>
    );
};

/* Recursive JSON view; long or multi-line strings become text blocks. */
export const JsonView = ({ value: raw, depth = 0 }: { value: unknown; depth?: number }): ReactNode => {
    const value = raw as Json;
    if (value == null) return <Text as="span" color={C.lit}>null</Text>;
    if (typeof value === 'boolean') return <Text as="span" color={C.lit}>{String(value)}</Text>;
    if (typeof value === 'number') return <Text as="span" color={C.num}>{value}</Text>;
    if (typeof value === 'string') {
        if (value.includes('\n') || value.length > BLOCK_CHARS) return <TextBlock text={value} maxLines={RESULT_LINES} />;
        return <Text as="span" color={C.str} wordBreak="break-word">{value}</Text>;
    }
    const isArr = Array.isArray(value);
    const entries: [string, Json][] = isArr ? value.map((v, i) => [String(i), v]) : Object.entries(value);
    if (!entries.length) return <Text as="span" color={C.punct}>{isArr ? '[]' : '{}'}</Text>;
    return (
        <Box as="dl" display="grid" gridTemplateColumns="max-content 1fr" columnGap={3} rowGap={1}
            w="100%" pl={depth ? 3 : 0} borderLeft={depth ? '1px solid' : undefined}
            borderColor="var(--border-primary)">
            {entries.map(([k, v]) => (
                <Box key={k} display="contents">
                    <Box as="dt" color={C.key} fontFamily="mono" fontSize="xs" pt="1px">
                        {isArr ? `${k}.` : k}
                    </Box>
                    <Box as="dd" minW={0} fontFamily="mono" fontSize="xs">
                        <JsonView value={v} depth={depth + 1} />
                    </Box>
                </Box>
            ))}
        </Box>
    );
};

const Section = ({ label, children, copy }: { label: string; children: ReactNode; copy?: string }) => {
    const [copied, setCopied] = useState(false);
    return (
        <Box mb={2} _last={{ mb: 0 }}>
            <HStack mb={1} gap={2}>
                <Text fontSize="2xs" fontWeight="bold" letterSpacing="wide" color="var(--text-muted)">{label}</Text>
                {copy != null && (
                    <Text as="button" fontSize="2xs" color="var(--text-muted)" _hover={{ color: 'var(--text-link)' }}
                        onClick={(e: React.MouseEvent) => {
                            e.stopPropagation();
                            navigator.clipboard?.writeText(copy).then(() => {
                                setCopied(true); setTimeout(() => setCopied(false), 1200);
                            });
                        }}>
                        {copied ? 'copied' : 'copy'}
                    </Text>
                )}
            </HStack>
            {children}
        </Box>
    );
};

export const ToolCallCard = ({ callMsg, resultMsg }: { callMsg: AgentMessage; resultMsg?: AgentMessage }) => {
    const [expanded, setExpanded] = useState(false);
    const pending = !resultMsg;

    let parsed: { tool?: string; args?: Json } = {};
    try { parsed = JSON.parse(callMsg.content); } catch { /* raw content */ }
    let args: Json | undefined = parsed.args;
    if (typeof args === 'string') {          // providers sometimes keep args as a JSON string
        const inner = tryJson(args);
        if (inner.ok) args = inner.value;
    }
    const toolName = callMsg.name || parsed.tool || 'tool';
    const summary = args !== undefined ? summarize(args) : oneLine(callMsg.content);

    const resultText = typeof resultMsg?.content === 'string' ? resultMsg.content : JSON.stringify(resultMsg?.content ?? '');
    const resultJson = tryJson(resultText);
    const isError = /^\s*(error|\[denied|traceback|exception)/i.test(resultText);
    const resultLines = resultText ? resultText.split('\n').length : 0;

    return (
        <Box borderRadius="md" border="1px solid"
            borderColor={isError ? 'var(--text-error)' : 'var(--border-secondary)'}
            overflow="hidden" fontSize="xs" w="100%">
            <HStack px={3} py={1.5} gap={2} cursor="pointer" minW={0}
                onClick={() => setExpanded(!expanded)}
                _hover={{ bg: 'var(--bg-hover)' }}>
                {pending ? <Spinner size="xs" color="var(--accent)" />
                    : <Box color={isError ? 'var(--text-error)' : 'var(--accent)'}><ToolIcon /></Box>}
                <Text color="var(--text-secondary)" fontFamily="mono" fontSize="xs" fontWeight="semibold" flexShrink={0}>
                    {toolName}
                </Text>
                <Text color="var(--text-muted)" fontFamily="mono" fontSize="xs" flex={1} minW={0}
                    overflow="hidden" textOverflow="ellipsis" whiteSpace="nowrap" title={summary}>
                    {summary}
                </Text>
                {pending ? <Text color="var(--text-muted)" fontSize="2xs" fontStyle="italic">running</Text>
                    : isError ? <Text color="var(--text-error)" fontSize="2xs">error</Text>
                    : <Text color="var(--text-muted)" fontSize="2xs">
                        {resultLines > 1 ? `${resultLines} lines` : resultText ? `${resultText.length} chars` : 'empty'}
                    </Text>}
                <Text color="var(--text-muted)" fontSize="2xs">{expanded ? '▼' : '▶'}</Text>
            </HStack>
            {expanded && (
                <Box px={3} py={2} borderTop="1px solid" borderColor="var(--border-primary)"
                    color="var(--text-secondary)" maxH="480px" overflowY="auto">
                    <Section label="ARGUMENTS" copy={args !== undefined ? JSON.stringify(args, null, 2) : callMsg.content}>
                        {args === undefined ? <TextBlock text={callMsg.content || '(none)'} />
                            : <JsonView value={args} />}
                    </Section>
                    {resultMsg && (
                        <Section label="RESULT" copy={resultText}>
                            {!resultText ? <Text color="var(--text-muted)" fontStyle="italic">(empty)</Text>
                                : resultJson.ok && typeof resultJson.value === 'object' && resultJson.value !== null
                                    ? <JsonView value={resultJson.value} />
                                    : <Box color={isError ? 'var(--text-error)' : undefined}>
                                        <TextBlock text={resultText} maxLines={RESULT_LINES} />
                                    </Box>}
                        </Section>
                    )}
                </Box>
            )}
        </Box>
    );
};

/* ─── Reasoning display ──────────────────────────────────────────── */

export const ReasoningBlock = ({ content }: { content: string }) => {
    const [expanded, setExpanded] = useState(false);
    if (!content) return null;
    return (
        <Box
            borderRadius="md"
            border="1px solid" borderColor="var(--border-secondary)"
            overflow="hidden" fontSize="xs" w="100%" mb={2}
        >
            <HStack px={3} py={1.5} gap={2} cursor="pointer"
                onClick={() => setExpanded(!expanded)}
                _hover={{ bg: 'var(--bg-hover)' }}>
                <Text fontSize="xs" color="var(--text-muted)">
                    {expanded ? '▼' : '▶'}
                </Text>
                <Text color="var(--text-secondary)" fontSize="xs" fontStyle="italic">
                    Reasoning
                </Text>
                <Text color="var(--text-muted)" fontSize="2xs" ml="auto">
                    {content.length > 1000
                        ? `${(content.length / 1000).toFixed(1)}k chars`
                        : `${content.length} chars`}
                </Text>
            </HStack>
            {expanded && (
                <Box px={3} py={2} borderTop="1px solid" borderColor="var(--border-primary)"
                    fontSize="xs" color="var(--text-tertiary)"
                    maxH="300px" overflowY="auto"
                    bg="var(--bg-page)" opacity={0.85}>
                    <Markdown content={content} fontSize="xs" />
                </Box>
            )}
        </Box>
    );
};

export default ToolCallCard;
