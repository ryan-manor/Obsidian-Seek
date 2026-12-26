// Hierarchical Markdown chunker. Splits a note on its H1-H6 headings into sections titled
// "Note Title | Alias1 | Alias2 > H1 > H2". Sub-min sections fold into neighbours, and a note
// that yields no section gets one fallback chunk.
//
// Sections are emitted WHOLE. enforceTokenBudget (token-budget.ts) is the only splitter: a second
// one in front of it could slice a fence before the structure-aware one sees it.

import { parseYaml } from 'obsidian';
import type { Chunk, ChunkMeta, ChunkMetadata, BaseView } from './types';
import { scanHeadings } from './atoms';
import { toDisplayForm } from './prop-normalize';
import { cleanDenseText, cleanDenseBody, extractLinkTerms, extractLinkTermsBody, ASSET_EXT_RE as SUFFIX_ASSET_RE } from './dense-clean';
import { depluralize, MACHINERY_KEYS } from './bm25';
import { seekTokenize } from './tokenize';
import { extractInlineTags } from './tag-grammar';
export type { Chunk, ChunkMeta, ChunkMetadata };

const FRONTMATTER_RE = /^---\s*\n([\s\S]*?)\n---\s*(?:\n|$)/;   // $: a note may end at the closing fence

// Path-salted chunk ids: the hash input is note_path + title + content (chunkIdFor).
//
// Why the salt: reindexDelta deletes a file's chunks by the ids in its file record. Without the
// path, two notes with identical title and content share one id and one stored row, so deleting or
// editing one orphans the other. The cost is that moving a note changes its ids. Identical sections
// within one note still collapse to one row, which is correct.
//
// An id is therefore not 1:1 with a vector: same-content twins have equal vectors and distinct ids.
//
// cyrb53, not SHA-256: subtle.digest is async and adds seconds to a large reindex. 53 bits is
// ample for one vault (collisions become probable near 95M items).
export function cyrb53Hex(str: string, seed = 0): string {
    let h1 = 0xdeadbeef ^ seed;
    let h2 = 0x41c6ce57 ^ seed;
    for (let i = 0; i < str.length; i++) {
        const ch = str.charCodeAt(i);
        h1 = Math.imul(h1 ^ ch, 2654435761);
        h2 = Math.imul(h2 ^ ch, 1597334677);
    }
    h1 = Math.imul(h1 ^ (h1 >>> 16), 2246822507) ^ Math.imul(h2 ^ (h2 >>> 13), 3266489909);
    h2 = Math.imul(h2 ^ (h2 >>> 16), 2246822507) ^ Math.imul(h1 ^ (h1 >>> 13), 3266489909);
    // 14 hex chars = 53 bits of state. h2's low 21 bits in front, h1's 32 bits behind.
    return (2097151 & h2).toString(16).padStart(6, '0') + (h1 >>> 0).toString(16).padStart(8, '0');
}

// THE chunk_id derivation. Every site that makes or re-derives an id (here, token-budget.ts,
// small-note.ts, para-chunks.ts) must call it, so the salt format cannot drift.
export function chunkIdFor(notePath: string, title: string, content: string, denseSuffix?: string): string {
    // denseSuffix is hashed but not embedded (embedInput uses goForwardDenseParts). A change to
    // goForwardDenseParts therefore does not move ids and needs a CHUNKER_VERSION bump.
    const tail = denseSuffix ? `\n\n${denseSuffix}` : '';
    return cyrb53Hex(`${notePath}\n${title}\n\n${content}${tail}`);
}

// Bump when chunk text, titles, ids, the embedded text or a stored chunk field changes. A bump
// forces a re-chunk and makes peers refuse older sidecars (sidecar-meta.ts metaAccepts). It is the
// only trigger when ids stay the same. History: docs/chunker-versions.md
export const CHUNKER_VERSION = 13;

// Blank an Excalidraw scene payload, keeping every newline so line spans still match the file. A
// ```compressed-json fence is always a payload; a ```json one only under the plugin's own "Drawing"
// heading in an excalidraw note. An unclosed fence runs to the end of the note.
const DRAWING_HEADING_RE = /^#{1,6}\s+Drawing\s*$/;
export function stripDrawingData(body: string, isExcalidraw: boolean): string {
    if (!isExcalidraw && !body.includes('```compressed-json')) return body;
    const lines = body.split('\n');
    let fence: string | null = null;   // the open fence's backticks, when inside one
    let drop = false;
    let prev = -1;                     // last non-blank line outside a fence
    for (let i = 0; i < lines.length; i++) {
        const line = lines[i].trimEnd();
        if (fence !== null) {
            const closes = /^`+$/.test(line) && line.length >= fence.length;
            if (drop) lines[i] = '';
            if (closes) fence = null;
            continue;
        }
        const open = /^(`{3,})\s*([\w-]*)/.exec(line);
        if (open) {
            const underDrawing = prev >= 0 && DRAWING_HEADING_RE.test(lines[prev].trimEnd());
            fence = open[1];
            drop = open[2] === 'compressed-json' || (isExcalidraw && open[2] === 'json' && underDrawing);
            if (drop) {
                lines[i] = '';
                if (underDrawing) lines[prev] = '';
            }
        } else if (line !== '') {
            // The plugin wraps the payload in bare %% comment markers.
            if (isExcalidraw && line === '%%') lines[i] = '';
            else prev = i;
        }
    }
    return lines.join('\n');
}

// True when a cleaned body has no line outside a heading marker (cleanDenseBody keeps `# Text`).
// Such a body only repeats title words or carries a bare scaffold ("## Subtasks").
const HEADING_LINE_RE = /^#{1,6}\s/;
export function isContentFree(cleanedBody: string): boolean {
    for (const line of cleanedBody.split('\n')) {
        const t = line.trim();
        if (t && !HEADING_LINE_RE.test(t)) return false;
    }
    return true;
}

export interface ChunkerOptions {
    minChunkChars?: number;
}

export class MarkdownChunker {
    readonly minChunkChars: number;

    constructor(opts: ChunkerOptions = {}) {
        this.minChunkChars = opts.minChunkChars ?? 50;
    }

    chunkContent(content: string, notePath: string, noteTitle?: string, modified?: string | null): Chunk[] {
        // Strip a leading BOM: FRONTMATTER_RE is anchored at the start of the string, so a BOM-prefixed
        // file (Windows editors, some web clippers) would lose all its frontmatter.
        if (content.charCodeAt(0) === 0xfeff) content = content.slice(1);
        const baseTitle = noteTitle ?? notePath.split('/').pop()!.replace(/\.md$/, '');

        // ---- Frontmatter ----
        let metadata: Record<string, unknown> = {};
        let body = content;
        // Lines occupied by the frontmatter block. Spans below are counted against `body` and shifted
        // back to raw-file lines at the return.
        let fmLineCount = 0;
        const fm = FRONTMATTER_RE.exec(content);
        if (fm) {
            metadata = parseFrontmatter(fm[1]);
            body = content.slice(fm[0].length);
            for (let i = 0; i < fm[0].length; i++) if (content[i] === '\n') fmLineCount++;
        }

        body = stripDrawingData(body, metadata['excalidraw-plugin'] !== undefined);

        const aliases = extractAliases(metadata);
        const titleWithAliases = aliases.length > 0
            ? `${baseTitle} | ${aliases.join(' | ')}`
            : baseTitle;

        // Note-level frontmatter values, carried on every chunk as a chunk_id input only.
        const denseSuffix = buildDenseSuffix(metadata, titleWithAliases);

        const normalizedMetadata: ChunkMetadata = {
            // Frontmatter tags plus inline body `#tags`: Obsidian's metadataCache indexes both, so the
            // suggester offers both and the store must match them. A tag anywhere tags the whole note.
            // Not hashed by chunkIdFor.
            tags: mergeTags(extractTags(metadata), extractInlineTags(body)),
            aliases,
            created: extractDate(lookupKeyCI(metadata, 'created')),
            modified: modified ?? null,
            // pageType has no dedicated field: it is folded in here like any other scalar key.
            properties: extractProperties(metadata),
        };

        const lines = body.split('\n');
        // Fence-aware: a "#"-prefixed line inside fenced code is not a section boundary.
        const headings = scanHeadings(lines);

        const chunks: Chunk[] = [];

        // One binding of chunkIdFor, so the id sites in this method cannot drift.
        const idFor = (title: string, content: string): string =>
            chunkIdFor(notePath, title, content, denseSuffix);

        const buildChunk = (
            content: string,
            title: string,
            headingPath: string[],
            startLine: number,
            endLine: number,
            linkTerms = '',
        ): Chunk => ({
            chunk_id: idFor(title, content),   // link_terms deliberately NOT hashed: ids and vectors stay stable
            title,
            content,
            note_path: notePath,
            heading_path: headingPath,
            metadata: normalizedMetadata,
            start_line: startLine,
            end_line: endLine,
            ...(denseSuffix && { denseSuffix }),
            ...(linkTerms && { link_terms: linkTerms }),
        });

        // Carry buffer for sub-minChunkChars sections. Dropping them would lose short sections from both
        // indexes. A short section folds forward into the next full chunk, a trailing remainder folds
        // backward, and an entirely short note becomes one chunk. carryTitle/Path/Start track the FIRST
        // held section, for a standalone flush.
        let carry = '';
        let carryTitle = '';
        let carryHeadingPath: string[] = [];
        let carryStart = -1;
        let carryLinkTerms = '';
        const joinLt = (a: string, b: string) => (a && b ? `${a} ${b}` : a || b);

        const emit = (
            sectionContent: string,
            title: string,
            headingPath: string[],
            startLine: number,
            endLine: number,
            headingText = '',
            rawHeading = '',
        ) => {
            // Clean here, not in embedInput: the min-chunk gate, chunk_id and both channels then all see
            // the same cleaned text.
            const trimmed = cleanDenseBody(sectionContent);

            // What the cleaning dropped (link targets, URLs), kept for BM25 only so that queries for
            // `theverge.com` or an aliased link's target still match.
            const linkTerms = joinLt(extractLinkTermsBody(sectionContent), extractLinkTerms(rawHeading));

            if (trimmed.length === 0) {
                // No text, but an image- or link-only section can still have link terms. Carry them to
                // the neighbouring chunk.
                carryLinkTerms = joinLt(carryLinkTerms, linkTerms);
                return;
            }

            if (trimmed.length < this.minChunkChars) {
                // Prepend the heading so a short "## Bank" section stays findable by "Bank" once it folds
                // into a neighbour whose title does not carry it.
                const piece = headingText ? `${headingText}\n${trimmed}` : trimmed;
                if (carry) {
                    carry = `${carry}\n\n${piece}`;
                } else {
                    carry = piece;
                    carryTitle = title;
                    carryHeadingPath = headingPath;
                    carryStart = startLine;
                }
                carryLinkTerms = joinLt(carryLinkTerms, linkTerms);
                return;
            }

            // Fold pending short content in front. It takes this section's title: a small
            // misattribution, accepted to avoid a tiny standalone chunk.
            let content = trimmed;
            let start = startLine;
            // Unconditional: carried link terms can exist without carried text (see above).
            const lt = joinLt(carryLinkTerms, linkTerms);
            carryLinkTerms = '';
            if (carry) {
                content = `${carry}\n\n${trimmed}`;
                start = carryStart;
                carry = '';
            }

            // Whole, even when oversize: enforceTokenBudget splits it and adds the display-only
            // `(part N)` numbering.
            chunks.push(buildChunk(content, title, headingPath, start, endLine, lt));
        };

        if (headings.length === 0) {
            emit(body, titleWithAliases, [], 1, lines.length);
        } else {
            const firstHeadingLine = headings[0].lineNum;
            if (firstHeadingLine > 0) {
                const preContent = lines.slice(0, firstHeadingLine).join('\n');
                emit(preContent, titleWithAliases, [], 1, firstHeadingLine);
            }

            const headingStack: Array<{ level: number; text: string }> = [];
            for (let idx = 0; idx < headings.length; idx++) {
                const { lineNum, level } = headings[idx];
                // Headings can hold wikilinks and URLs. Flatten to display text, but fall back to the
                // raw text when cleaning empties it (an image-only heading), so no breadcrumb is blank.
                const headingText = cleanDenseText(headings[idx].text) || headings[idx].text;
                const endLine = idx + 1 < headings.length ? headings[idx + 1].lineNum : lines.length;

                while (headingStack.length > 0 && headingStack[headingStack.length - 1].level >= level) {
                    headingStack.pop();
                }
                headingStack.push({ level, text: headingText });

                const headingPath = headingStack.map(h => h.text);
                const title = `${titleWithAliases} > ${headingPath.join(' > ')}`;
                const sectionContent = lines.slice(lineNum + 1, endLine).join('\n');
                emit(sectionContent, title, headingPath, lineNum + 1, endLine, headingText, headings[idx].text);
            }
        }

        // Flush trailing sub-min content that never found a following full section.
        if (carry) {
            if (chunks.length > 0) {
                // Fold backward: a tiny standalone chunk would skew IDF and crowd the candidate pool.
                // The content changed, so re-derive chunk_id.
                const last = chunks[chunks.length - 1];
                last.content = `${last.content}\n\n${carry}`;
                last.chunk_id = idFor(last.title, last.content);
                last.end_line = lines.length;
                if (carryLinkTerms) last.link_terms = joinLt(last.link_terms ?? '', carryLinkTerms);
            } else {
                // The whole note is sub-min sections: emit it as one real, body-bearing chunk.
                chunks.push(buildChunk(carry, carryTitle, carryHeadingPath, carryStart, lines.length, carryLinkTerms));
            }
            carry = '';
            carryLinkTerms = '';
        } else if (carryLinkTerms && chunks.length > 0) {
            // Trailing image- or link-only section: give its link terms to the preceding chunk. With zero
            // chunks, the fallback below re-derives them from the whole body.
            const last = chunks[chunks.length - 1];
            last.link_terms = joinLt(last.link_terms ?? '', carryLinkTerms);
            carryLinkTerms = '';
        }

        // Fallback: a note that emitted nothing above (empty, or only headings, images
        // and links) would be absent from both indexes and unfindable even by name. Emit one chunk
        // that carries its title.
        if (chunks.length === 0) {
            const fallbackContent = cleanDenseBody(body);
            // A headings-only body embeds as an echo of the title and outranks notes that discuss the
            // topic, so test for content, not length. The ranker floors lexicalOnly chunks.
            const lexicalOnly = isContentFree(fallbackContent) ? true : undefined;
            const fallbackLinkTerms = extractLinkTermsBody(body);
            chunks.push({
                chunk_id: idFor(titleWithAliases, fallbackContent),
                title: titleWithAliases,
                content: fallbackContent,
                note_path: notePath,
                heading_path: [],
                metadata: normalizedMetadata,
                start_line: 1,
                end_line: lines.length,
                ...(lexicalOnly && { lexicalOnly }),
                ...(denseSuffix && { denseSuffix }),
                ...(fallbackLinkTerms && { link_terms: fallbackLinkTerms }),
            });
        }

        // Shift every span to RAW-FILE lines (1-based, frontmatter included). search-modal.ts relies on
        // that: the match highlight walks the raw note from start_line, and the click handler passes it
        // to the editor, which counts frontmatter lines. Done once here so that folded and fallback
        // chunks are covered too. chunk_id does not depend on line numbers.
        if (fmLineCount > 0) {
            for (const c of chunks) {
                c.start_line += fmLineCount;
                c.end_line += fmLineCount;
            }
        }
        return chunks;
    }

    // Chunk a `.base` file: each BaseView (base-extractor.ts) becomes one chunk titled
    // "<base> > <viewName>" with heading_path [viewName], so a query can route to the right view. The
    // base-level entry (viewName null) has the bare title and wins bare-name queries. No denseSuffix
    // (a base has no frontmatter), and spans are always line 1. Content is never empty, so no
    // lexical-only fallback is needed.
    chunkBase(views: BaseView[], notePath: string, modified?: string | null): Chunk[] {
        const base = notePath.split('/').pop()!.replace(/\.base$/, '');
        const metadata: ChunkMetadata = {
            tags: [],
            aliases: [],
            created: null,
            modified: modified ?? null,
            properties: {},
        };
        return views.map(v => {
            const title = v.viewName ? `${base} > ${v.viewName}` : base;
            const headingPath = v.viewName ? [v.viewName] : [];
            return {
                chunk_id: chunkIdFor(notePath, title, v.content),
                title,
                content: v.content,
                note_path: notePath,
                heading_path: headingPath,
                metadata,
                start_line: 1,
                end_line: 1,
            };
        });
    }

}

// ---- frontmatter helpers ----

// Obsidian's own YAML parser, so Seek reads the frontmatter Obsidian shows. Invalid YAML yields nothing,
// as it does in Obsidian.
function parseFrontmatter(yaml: string): Record<string, string | string[]> {
    try { return normalizeFrontmatter(parseYaml(yaml.replace(/\r/g, ''))); } catch { return {}; }
}

// Every value as a string or a flat list of strings. Nested maps hold no usable value and become an
// empty list, like an empty key.
function normalizeFrontmatter(parsed: unknown): Record<string, string | string[]> {
    if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed)) return {};
    const usable = (v: unknown): boolean => v !== null && v !== undefined && typeof v !== 'object';
    const out: Record<string, string | string[]> = {};
    for (const [key, value] of Object.entries(parsed)) {
        out[key] = usable(value) ? String(value).trim()
            : Array.isArray(value) ? (value.flat(Infinity) as unknown[]).filter(usable).map(v => String(v).trim())
            : [];
    }
    return out;
}

// Case-insensitive frontmatter KEY lookup. The parser keeps the author's casing while the skip lists
// compare lowercased keys, so an exact-case read would drop `Alias:` / `Tags:` from every channel.
function lookupKeyCI(metadata: Record<string, unknown>, name: string): unknown {
    if (name in metadata) return metadata[name];
    for (const [k, v] of Object.entries(metadata)) {
        if (k.toLowerCase() === name) return v;
    }
    return undefined;
}

// Obsidian accepts both `aliases` and the legacy singular `alias`. The plural list is kept VERBATIM,
// duplicates included, because it is part of the title and so of chunk_id. Only the singular
// entries are deduped against it.
function extractAliases(metadata: Record<string, unknown>): string[] {
    const listOf = (raw: unknown): string[] =>
        Array.isArray(raw) ? raw.map(v => String(v).trim()).filter(Boolean)
        : typeof raw === 'string' ? raw.split(',').map(s => s.trim()).filter(Boolean)
        : [];
    const out = listOf(lookupKeyCI(metadata, 'aliases'));
    const seen = new Set(out.map(a => a.toLowerCase()));
    for (const a of listOf(lookupKeyCI(metadata, 'alias'))) {
        const k = a.toLowerCase();
        if (!seen.has(k)) {
            seen.add(k);
            out.push(a);
        }
    }
    return out;
}

function extractTags(metadata: Record<string, unknown>): string[] {
    const raw = lookupKeyCI(metadata, 'tags');
    if (Array.isArray(raw)) return raw.map(v => String(v).trim()).filter(Boolean);
    if (typeof raw === 'string') return raw.split(/[,\s]+/).map(s => s.trim()).filter(Boolean);
    return [];
}

// Union of frontmatter and inline tags, case-insensitive, first wins (frontmatter casing is the
// author's canonical form). Keyed without the leading `#`, as the query-parser matcher compares.
function mergeTags(frontmatter: string[], inline: string[]): string[] {
    const out: string[] = [];
    const seen = new Set<string>();
    for (const t of [...frontmatter, ...inline]) {
        const k = t.replace(/^#/, '').toLowerCase();
        if (k && !seen.has(k)) {
            seen.add(k);
            out.push(t);
        }
    }
    return out;
}

// Backing store for `[key:value]` filters and the BM25 properties field: scalars as strings, lists
// as string[] (the matcher accepts any element). tags and aliases have their own fields.
const PROPERTY_SKIP_KEYS = new Set(['tags', 'aliases', 'alias']);
function extractProperties(metadata: Record<string, unknown>): Record<string, string | string[]> {
    const props: Record<string, string | string[]> = {};
    for (const [key, value] of Object.entries(metadata)) {
        if (PROPERTY_SKIP_KEYS.has(key.toLowerCase())) continue;
        if (typeof value === 'string') props[key] = value;
        else if (typeof value === 'number' || typeof value === 'boolean') props[key] = String(value);
        else if (Array.isArray(value)) {
            const items = value.map(v => String(v).trim()).filter(Boolean);
            if (items.length) props[key] = items;
        }
    }
    return props;
}

function extractDate(value: unknown): string | null {
    if (value == null) return null;
    const s = String(value);
    const m = /(\d{4}-\d{2}-\d{2})/.exec(s);
    return m ? m[1] : null;
}

// Bump when frontmatter is read or used differently. Each device then re-queues, once, only the notes
// frontmatterOutdated picks (search.ts requeueOutdatedFrontmatter); a CHUNKER_VERSION bump would make it
// re-embed the whole vault.
export const FRONTMATTER_REV = 2;

// Does a stored row differ from what this build derives from `frontmatter`, Obsidian's cached parse?
export function frontmatterOutdated(frontmatter: Record<string, unknown>, stored: ChunkMeta): boolean {
    const { position: _position, ...rest } = frontmatter;   // older Obsidian adds it to the cache
    const fm = normalizeFrontmatter(rest);
    const aliases = extractAliases(fm);
    const tagKey = (t: string): string => t.replace(/^#/, '').toLowerCase();
    // A subset test: stored tags also hold the inline ones.
    const storedTags = new Set(stored.metadata.tags.map(tagKey));
    const list = (p: ChunkMetadata['properties']): string => JSON.stringify(Object.entries(p).filter(([k]) => k !== 'position').sort(([a], [b]) => (a < b ? -1 : 1)));
    const base = stored.note_path.split('/').pop()!.replace(/\.md$/, '');
    return extractTags(fm).some(t => tagKey(t) !== '' && !storedTags.has(tagKey(t)))
        || aliases.join('\n') !== stored.metadata.aliases.join('\n')
        || extractDate(lookupKeyCI(fm, 'created')) !== stored.metadata.created
        || list(extractProperties(fm)) !== list(stored.metadata.properties)
        || buildDenseSuffix(fm, [base, ...aliases].join(' | ')) !== (stored.denseSuffix ?? '');
}

// ---- dense frontmatter suffix ----

// Frontmatter keys never folded into a suffix: aliases are already in the title, and MACHINERY_KEYS
// is UI plumbing whose text values (`icon: lucide-book`) pass the value-shape gates below.
const SUFFIX_SKIP_KEYS = new Set(['aliases', 'alias', ...MACHINERY_KEYS]);

// Inert value TYPES: a date (optional ISO time), a number, a boolean word, or an ISO week
// ("W35, 2026", "2026-W35"). They carry no meaning for the embedder but still take pooling mass
// on a thin note. Tested against the WHOLE flattened item: "trip 2026" and "2026-06-29 Milan
// departure" must survive. Keep the date part in step with bm25.ts PROPERTY_DATE_RE.
const INERT_VALUE_RE = /^(?:\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?|-?\d+(?:\.\d+)?|true|false|yes|no|on|off|W\d{1,2},?\s*\d{4}|\d{4}-?W\d{1,2})$/i;

// Junk by shape: URLs, asset paths, and lists of 2+ numbers (coordinates). A lone number is already
// inert, and text such as "1.2.3" or "trip 2026" is not matched.
const SUFFIX_URL_RE = /https?:\/\//i;
const SUFFIX_NUM_TOK_RE = /^[+-]?\d+(?:\.\d+)?$/;
const SUFFIX_CAP_TOKENS = 48;   // feeds chunk_id, so changing it moves ids

function isNumberList(t: string): boolean {
    const toks = t.split(/[,\s]+/).filter(Boolean);
    return toks.length >= 2 && toks.every((x) => SUFFIX_NUM_TOK_RE.test(x));
}

function isShapeJunk(t: string): boolean {
    return SUFFIX_URL_RE.test(t) || SUFFIX_ASSET_RE.test(t) || isNumberList(t);
}

// Canonical word tokens for dedup: derived:false drops the camelCase/glue recall forms, which would
// over-match. depluralize is the BM25 channel's own rule, so both channels agree on "the same word".
// No stemming: it conflates too much.
function suffixDedupTokens(s: string): string[] {
    return seekTokenize(s, { derived: false }).map(w => depluralize(w.toLowerCase()));
}

// The note-level suffix, a chunk_id input only (chunkIdFor): every frontmatter value, minus skipped
// keys and inert or junk values. Links flatten with toDisplayForm, NOT toBindForm, which keeps path
// and alias tokens ("Zurich Zurich"). A value is dropped only when EVERY token was already seen in
// the title or an earlier value. Dedup runs before the cap. '' = no suffix.
// Any change to its output moves chunk_ids.
function buildDenseSuffix(metadata: Record<string, unknown>, titleText = ''): string {
    const parts: string[] = [];
    const seen = new Set<string>(suffixDedupTokens(titleText));   // cross-surface seed
    for (const [key, value] of Object.entries(metadata)) {
        if (SUFFIX_SKIP_KEYS.has(key.toLowerCase())) continue;
        const items = Array.isArray(value) ? value : [value];
        for (const item of items) {
            const t = toDisplayForm(String(item)).trim();
            if (!t || INERT_VALUE_RE.test(t) || isShapeJunk(t)) continue;
            const toks = suffixDedupTokens(t);
            if (toks.length > 0 && toks.every(tok => seen.has(tok))) continue; // fully-redundant
            for (const tok of toks) seen.add(tok);
            parts.push(t);
        }
    }
    const joined = parts.join(' ');
    const toks = joined.split(/\s+/);
    return toks.length > SUFFIX_CAP_TOKENS ? toks.slice(0, SUFFIX_CAP_TOKENS).join(' ') : joined;
}

// ---- go-forward keyed dense channel (per chunk) ----
//
// What embedInput actually embeds around a chunk's body. Three rules:
//   1. KEYED: properties render as `key: value`, because the key supplies the type a terse note
//      lacks (`pageType: people`).
//   2. Deduped per chunk: a value or alias already spoken by the title or THIS chunk's body is
//      dropped. Only injected metadata is pruned, never title or body text.
//   3. Tags go to BM25 only: they dilute dense precision.
//
// Derived in embedInput from stored fields, so counted and embedded text cannot drift.
// Not hashed into chunk_id: changing this derivation needs a CHUNKER_VERSION bump.
const KEYED_SUFFIX_CAP_TOKENS = 64;   // room for the `key: ` prefixes

// Inverse of the title build in chunkContent (`Base | a1 | a2 > H1 > H2`): peel off the breadcrumb,
// then the aliases. An odd alias containing a separator falls back to the longest provable match
// instead of throwing, so one alias cannot fail a whole note.
function peelDenseTitle(title: string, aliases: string[], headingPath: string[]): { base: string; headTail: string } {
    let headTail = '';
    let twa = title;
    if (headingPath.length > 0) {
        headTail = ` > ${headingPath.join(' > ')}`;
        if (title.endsWith(headTail)) twa = title.slice(0, -headTail.length);
        else headTail = '';   // shape mismatch: treat whole title as base, no tail
    }
    let base = twa;
    if (aliases.length > 0) {
        const asfx = ` | ${aliases.join(' | ')}`;
        if (twa.endsWith(asfx)) base = twa.slice(0, -asfx.length);
    }
    return { base, headTail };
}

// The per-chunk dense embed parts: the alias-deduped title and the keyed suffix. Properties dedup
// against the REBUILT title (kept aliases and breadcrumb) and the body.
export function goForwardDenseParts(c: Chunk): { title: string; suffix: string } {
    const aliases = c.metadata.aliases ?? [];
    const properties = c.metadata.properties ?? {};
    const { base, headTail } = peelDenseTitle(c.title, aliases, c.heading_path);
    const bodyToks = suffixDedupTokens(c.content);

    // ── per-chunk alias dedup (seed = base title tokens ∪ body tokens) ──
    let denseTitle: string;
    if (aliases.length === 0) {
        denseTitle = c.title;
    } else {
        const seen = new Set<string>([...suffixDedupTokens(base), ...bodyToks]);
        const kept: string[] = [];
        for (const a of aliases) {
            const at = suffixDedupTokens(a);
            if (at.length > 0 && at.every(tok => seen.has(tok))) continue;   // fully redundant
            for (const tok of at) seen.add(tok);
            kept.push(a);
        }
        const b = base.trim();
        const twa = (b ? [b, ...kept] : kept).join(' | ');
        denseTitle = twa ? twa + headTail : headTail.replace(/^\s*>\s*/, '').trim();
    }

    // ── keyed property suffix (seed = dense title tokens ∪ body tokens) ──
    const seen = new Set<string>([...suffixDedupTokens(denseTitle), ...bodyToks]);
    const groups: { key: string; vals: string[] }[] = [];
    for (const [key, value] of Object.entries(properties)) {
        const kl = key.toLowerCase();
        if (SUFFIX_SKIP_KEYS.has(kl) || kl === 'tags') continue;   // machinery + aliases + tags→BM25
        const items = Array.isArray(value) ? value : [value];
        const vals: string[] = [];
        for (const item of items) {
            const t = toDisplayForm(String(item)).trim();
            if (!t || INERT_VALUE_RE.test(t) || isShapeJunk(t)) continue;   // date/number/bool/url/asset
            const toks = suffixDedupTokens(t);
            if (toks.length > 0 && toks.every(tok => seen.has(tok))) continue;   // redundant vs title/body/kept
            for (const tok of toks) seen.add(tok);
            vals.push(t);
        }
        if (vals.length > 0) groups.push({ key, vals });
    }
    return { title: denseTitle, suffix: capKeyedGroups(groups) };
}

// Word-cap the keyed suffix at group and value boundaries, so no dangling `key:` or half value is
// left. Whole groups in order while they fit; the first that doesn't keeps the values that do, then
// stop. Words are counted on the rendered `key: v1, v2` text.
function capKeyedGroups(groups: { key: string; vals: string[] }[]): string {
    const words = (s: string) => s.split(/\s+/).filter(Boolean).length;
    const out: string[] = [];
    let used = 0;
    for (const { key, vals } of groups) {
        // The '. ' joiner glues onto the prior group's last word: adds no word.
        const full = `${key}: ${vals.join(', ')}`;
        const w = words(full);
        if (used + w <= KEYED_SUFFIX_CAP_TOKENS) {
            out.push(full);
            used += w;
            continue;
        }
        const kept: string[] = [];
        let gw = words(`${key}:`);
        for (const v of vals) {
            const vw = words(v);
            if (used + gw + vw > KEYED_SUFFIX_CAP_TOKENS) break;
            kept.push(v);
            gw += vw;
        }
        if (kept.length) {
            out.push(`${key}: ${kept.join(', ')}`);
        } else {
            // A single long value (e.g. `description:`) that alone overflows: keep its leading
            // words rather than lose the group.
            const room = KEYED_SUFFIX_CAP_TOKENS - used - gw;
            if (room > 0) {
                const head = vals[0].split(/\s+/).filter(Boolean).slice(0, room).join(' ');
                out.push(`${key}: ${head}`);
            }
        }
        break;
    }
    return out.join('. ');
}
