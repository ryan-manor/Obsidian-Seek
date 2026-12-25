// Filter-completion engine for the search modal: ghost text and dropdown rows for tag:/#, path:,
// [key:value] and the [ key menu. Only operators parseQuery understands are completed, so an
// accepted suggestion always binds. Bare words are not completed: BM25 terms are not fit for
// display.
//
// Values come from app.metadataCache, NOT from MiniSearch, whose term index shreds whole-string
// values (meetings/1x1s -> meetings + 1x1s).
//
// Prefix matching is CASE-INSENSITIVE, as binding is. Ghost text must literally extend the typed
// value, so a case-corrected match has an empty ghost and shows only as a dropdown row.

import type { App, TFile } from 'obsidian';
import { toDisplayForm } from './prop-normalize';
import { enumerateDatePropertyNames, enumerateNumberPropertyNames } from './prop-types';
import { shouldIndexPath } from './search';
import type { SeekSettings } from './types';

export interface Completion {
    // What the input's full value becomes if accepted (head + completed token).
    accept: string;
    // The muted suffix shown after the current value.
    ghost: string;
    kind: 'tag' | 'path' | 'field' | 'fieldkey';
    label: string;
}

// One dropdown row. `value` is the BARE value the caller commits into a pill: a tag without its
// sigil, a path glob without `path:` or quotes, or a `key:value` body. `count` is the backing note
// count.
export interface SuggestItem extends Completion {
    value: string;
    count: number;
}

// Frontmatter keys never offered: those with their own operator, and UI/identity keys that neither
// type nor cardinality would catch. Dates are excluded by type and by value in build(), and
// per-note free text by the cardinality cap, so neither is named here.
const KEY_BLOCKLIST = new Set([
    'position', 'tags', 'aliases', 'cssclass', 'cssclasses',
    'title', 'id', 'uuid', 'permalink',
]);

// A key with more distinct values than this is dropped UNLESS its values repeat (total >= 2x
// distinct, see build()). The target is per-note free text; wide but categorical keys (cities) must
// survive.
const MAX_KEY_CARDINALITY = 40;
// Longer values are prose, not categories.
const MAX_VALUE_LEN = 40;

// A value opening with YYYY-MM-DD is a date, queried via before:/after:, not a categorical pick.
// Catches date fields not typed as Date in Obsidian's registry.
const VALUE_DATE_RE = /^\d{4}-\d{2}-\d{2}/;

// What the parser can capture, so completion never offers a value that wouldn't bind. TAG_CH is a
// copy of tag-grammar.ts TAG_CH: keep them in lockstep.
const TAG_CH = "[^\\s!-,./:-@\\[-\\^`{-~\\u2000-\\u206F\\u2E00-\\u2E7F]";
const PARSER_TAG = new RegExp(`^${TAG_CH}+(?:/${TAG_CH}+)*$`, 'u');
const PARSER_KEY = new RegExp(`^${TAG_CH}+$`, 'u');

// Every tag one note contributes to metadataCache.getTags(): inline tags plus frontmatter `tags:`.
// Lowercased, without `#`. Only for membership checks.
function fileTagKeys(cacheEntry: { tags?: Array<{ tag: string }>; frontmatter?: Record<string, unknown> } | null | undefined): Set<string> {
    const out = new Set<string>();
    for (const t of cacheEntry?.tags ?? []) out.add(t.tag.replace(/^#/, '').toLowerCase());
    const raw = cacheEntry?.frontmatter?.tags;
    const list = Array.isArray(raw) ? raw.map(String) : typeof raw === 'string' ? raw.split(/[,\s]+/) : [];
    for (const t of list) {
        const s = t.trim();
        if (s) out.add(s.replace(/^#/, '').toLowerCase());
    }
    return out;
}

interface ActiveToken {
    kind: 'tag' | 'path' | 'field' | 'fieldkey';
    from: number;        // index in the query where the active token starts
    partial: string;     // the value typed so far (after the operator prefix)
    sigil?: 'tag:' | '#'; // for tags, which form the user is typing
    key?: string;        // for fields, the frontmatter key typed before the colon
    quoted?: boolean;    // for paths: inside an open `path:"…` (spaces allowed)
}

export class SuggestEngine {
    // Tags WITHOUT a leading '#' -> note count.
    private tags = new Map<string, number>();
    // Folder paths -> file count.
    private folders = new Map<string, number>();
    // Frontmatter key -> (value -> count), only for keys that pass the cardinality gate.
    private fields = new Map<string, Map<string, number>>();
    // Completable keys, most-populated first.
    private fieldKeys: string[] = [];
    // Note count for EVERY key seen, including keys dropped from `fields`, so a high-cardinality
    // numeric key like `price` still shows its real count.
    private keyTotals = new Map<string, number>();
    // Number properties. Offered in the `[` menu REGARDLESS of cardinality, since they complete to
    // an operator and not a value.
    private numericKeys = new Set<string>();
    // Date and Date & time properties, lowercased. Never offered (see VALUE_DATE_RE).
    private dateKeys = new Set<string>();

    // Build all dictionaries from the in-memory metadata cache: one pass, no I/O, cheap enough for
    // every modal open.
    //
    // `settings` gates notes on the indexer's own predicate (shouldIndexPath). The metadata cache
    // also holds index-excluded notes, and a filter built from one would always return 0 results.
    // Omitted = unfiltered.
    build(app: App, settings?: SeekSettings): this {
        this.numericKeys = enumerateNumberPropertyNames(app);
        this.dateKeys = new Set(enumerateDatePropertyNames(app).map(k => k.toLowerCase()));
        const cache = app.metadataCache as unknown as { getTags?: () => Record<string, number> };
        for (const [t, c] of Object.entries(cache.getTags?.() ?? {})) {
            const tag = t.replace(/^#/, '');
            if (PARSER_TAG.test(tag)) this.tags.set(tag, c);
        }

        // getTags() has no per-file breakdown, so tags found ONLY on excluded notes can't be
        // subtracted directly. Track the tags on included files and drop the rest after the loop.
        const excludedFiles: TFile[] = [];
        const includedTagKeys = new Set<string>();

        const rawFields = new Map<string, Map<string, number>>();
        for (const f of app.vault.getMarkdownFiles()) {
            if (settings && !shouldIndexPath(app, settings, f.path)) {
                excludedFiles.push(f);
                continue;
            }

            const folder = f.parent?.path;
            if (folder && folder !== '/') this.folders.set(folder, (this.folders.get(folder) ?? 0) + 1);

            const cacheEntry = app.metadataCache.getFileCache(f);
            for (const k of fileTagKeys(cacheEntry)) includedTagKeys.add(k);

            const fm = cacheEntry?.frontmatter;
            if (!fm) continue;
            for (const [k, v] of Object.entries(fm)) {
                if (KEY_BLOCKLIST.has(k) || this.dateKeys.has(k.toLowerCase()) || !PARSER_KEY.test(k)) continue;
                const add = (val: unknown) => {
                    // Coerce as the index does (extractProperties), so completed:true and version:3
                    // bind.
                    if (typeof val === 'number' || typeof val === 'boolean') val = String(val);
                    if (typeof val !== 'string') return;
                    // Offer the DISPLAY form, the wikilink target's basename. It still binds,
                    // because filter matching is a substring test over path, alias and target.
                    const s = toDisplayForm(val);
                    if (!s || s.length > MAX_VALUE_LEN) return;
                    if (VALUE_DATE_RE.test(s)) return;
                    // Stray brackets break the [key:value] token grammar (activeToken's bracket
                    // detection).
                    if (s.includes('[') || s.includes(']')) return;
                    let m = rawFields.get(k);
                    if (!m) { m = new Map(); rawFields.set(k, m); }
                    m.set(s, (m.get(s) ?? 0) + 1);
                };
                if (Array.isArray(v)) v.forEach(add); else add(v);
            }
        }
        if (excludedFiles.length > 0) {
            const excludedTagKeys = new Set<string>();
            for (const f of excludedFiles) {
                for (const k of fileTagKeys(app.metadataCache.getFileCache(f))) excludedTagKeys.add(k);
            }
            for (const tag of this.tags.keys()) {
                const k = tag.toLowerCase();
                if (excludedTagKeys.has(k) && !includedTagKeys.has(k)) this.tags.delete(tag);
            }
        }
        for (const [k, m] of rawFields) {
            // Categorical = values repeat (see MAX_KEY_CARDINALITY).
            const total = [...m.values()].reduce((a, b) => a + b, 0);
            this.keyTotals.set(k, total);
            if (m.size <= MAX_KEY_CARDINALITY || total >= 2 * m.size) this.fields.set(k, m);
        }
        const keyTotal = (k: string) => [...this.fields.get(k)!.values()].reduce((a, b) => a + b, 0);
        this.fieldKeys = [...this.fields.keys()].sort((a, b) => keyTotal(b) - keyTotal(a));
        return this;
    }

    // Is `key` a Number property, and so comparable (`[price>50]`)?
    isNumericKey(key: string): boolean {
        return this.numericKeys.has(key);
    }

    // Keys for the `[` menu: categorical keys first (most-populated), then other Number keys.
    private completableKeys(): string[] {
        const extra = [...this.numericKeys].filter(k => !this.fields.has(k)).sort((a, b) => a.localeCompare(b));
        return [...this.fieldKeys, ...extra];
    }

    // 0 only for a Number key with no usable values in the vault.
    private keyCount(k: string): number {
        return this.keyTotals.get(k) ?? 0;
    }

    // Which filter is being completed at the end of the input. Null for bare words and for `[[`.
    private activeToken(q: string): ActiveToken | null {
        const lastOpen = q.lastIndexOf('[');
        const lastClose = q.lastIndexOf(']');
        if (lastOpen > lastClose) {
            const inner = q.slice(lastOpen + 1);
            if (inner.startsWith('[')) return null; // a note link, not a filter
            // The parser tolerates whitespace around the colon, so completion must too.
            // typedTokOf() rebuilds the canonical space-free token.
            const ci = inner.indexOf(':');
            if (ci >= 0) return { kind: 'field', from: lastOpen, key: inner.slice(0, ci).trim(), partial: inner.slice(ci + 1).replace(/^\s+/, '') };
            return { kind: 'fieldkey', from: lastOpen, partial: inner.trim() };
        }
        // An open quoted path can contain spaces, so detect it before the whitespace tokenizer.
        const pq = q.match(/path:"([^"]*)$/);
        if (pq) return { kind: 'path', from: q.length - pq[0].length, partial: pq[1], quoted: true };

        const tok = (q.match(/(\S*)$/)?.[1]) ?? '';
        const from = q.length - tok.length;
        if (tok.startsWith('tag:')) return { kind: 'tag', from, partial: tok.slice(4), sigil: 'tag:' };
        if (tok.startsWith('#')) return { kind: 'tag', from, partial: tok.slice(1), sigil: '#' };
        if (tok.startsWith('path:')) return { kind: 'path', from, partial: tok.slice(5) };
        return null;
    }

    // The typed token in canonical form. Field tokens are rebuilt without spaces around the colon,
    // because dictionary tokens never carry them.
    private typedTokOf(value: string, t: ActiveToken): string {
        if (t.kind === 'field') return `[${t.key}:${t.partial}`;
        if (t.kind === 'fieldkey') return `[${t.partial}`;
        return value.slice(t.from);
    }

    // Case-insensitive strict prefix test. Strict (longer than typed), so a complete match isn't
    // suggested again: "tag:meetings" surfaces "tag:meetings/1x1s", not itself.
    private extendsTok(tok: string, typedTok: string): boolean {
        return tok.length > typedTok.length && tok.toLowerCase().startsWith(typedTok.toLowerCase());
    }

    private bestExtension(
        entries: Iterable<[string, number]>,
        makeTok: (value: string) => string | null,
        typedTok: string,
    ): { value: string; count: number; tok: string } | null {
        let best: { value: string; count: number; tok: string } | null = null;
        for (const [value, count] of entries) {
            const tok = makeTok(value);
            if (tok === null || !this.extendsTok(tok, typedTok)) continue;
            if (!best || count > best.count) best = { value, count, tok };
        }
        return best;
    }

    // Like bestExtension, but the top `limit` rows, busiest first.
    private topExtensions(
        entries: Iterable<[string, number]>,
        makeTok: (value: string) => string | null,
        typedTok: string,
        limit: number,
    ): Array<{ value: string; count: number; tok: string }> {
        const out: Array<{ value: string; count: number; tok: string }> = [];
        for (const [value, count] of entries) {
            const tok = makeTok(value);
            if (tok === null || !this.extendsTok(tok, typedTok)) continue;
            out.push({ value, count, tok });
        }
        out.sort((a, b) => b.count - a.count);
        return out.slice(0, limit);
    }

    // Top completion for the current input, or null. `atEnd`: the caret is at end-of-input, the
    // only place ghost text makes sense.
    complete(value: string, atEnd: boolean): Completion | null {
        if (!atEnd || !value) return null;
        const t = this.activeToken(value);
        if (!t) return null;
        const typedTok = this.typedTokOf(value, t);
        const head = value.slice(0, t.from);
        const build = (tok: string, kind: Completion['kind'], label: string): Completion => {
            const accept = head + tok;
            // A canonicalized token (space after the colon) no longer extends `value`, so there is
            // no ghost. The accept string still binds when applied whole.
            return { accept, ghost: accept.startsWith(value) ? accept.slice(value.length) : '', kind, label };
        };

        switch (t.kind) {
            case 'tag': {
                const sigil = t.sigil ?? '#';
                const best = this.bestExtension(this.tags, v => sigil + v, typedTok);
                return best ? build(best.tok, 'tag', `${best.value} · ${best.count} notes`) : null;
            }
            case 'path': {
                // Append `/*`: the matcher is an anchored glob, so a bare `path:folder` wouldn't
                // match its contents. Unquoted paths can't hold spaces, so folders with whitespace
                // need an open quote.
                const makeTok = t.quoted
                    ? (v: string) => `path:"${v}/*"`
                    : (v: string) => (/\s/.test(v) ? null : `path:${v}/*`);
                const best = this.bestExtension(this.folders, makeTok, typedTok);
                return best ? build(best.tok, 'path', `${best.value}/* · ${best.count} notes`) : null;
            }
            case 'field': {
                const key = t.key ?? '';
                const values = this.fields.get(key);
                if (!values) return null;
                const best = this.bestExtension(values, v => `[${key}:${v}]`, typedTok);
                return best ? build(best.tok, 'field', `${key}:${best.value} · ${best.count} notes`) : null;
            }
            case 'fieldkey': {
                // completableKeys order is preserved: the first match wins.
                for (const k of this.completableKeys()) {
                    const tok = `[${k}:`;
                    if (this.extendsTok(tok, typedTok)) {
                        return build(tok, 'fieldkey', `${k}:`);
                    }
                }
                return null;
            }
        }
    }

    // Top `limit` completions, the list form of complete(). Empty when there is no active token.
    listSuggestions(value: string, limit = 8): SuggestItem[] {
        if (!value) return [];
        const t = this.activeToken(value);
        if (!t) return [];
        const typedTok = this.typedTokOf(value, t);
        const head = value.slice(0, t.from);
        const item = (tok: string, kind: Completion['kind'], bareValue: string, count: number, label: string): SuggestItem => {
            const accept = head + tok;
            // Same ghost guard as complete().
            return { accept, ghost: accept.startsWith(value) ? accept.slice(value.length) : '', kind, label, value: bareValue, count };
        };

        switch (t.kind) {
            case 'tag': {
                const sigil = t.sigil ?? '#';
                return this.topExtensions(this.tags, v => sigil + v, typedTok, limit)
                    .map(e => item(e.tok, 'tag', e.value, e.count, `${e.value} · ${e.count} notes`));
            }
            case 'path': {
                const makeTok = t.quoted
                    ? (v: string) => `path:"${v}/*"`
                    : (v: string) => (/\s/.test(v) ? null : `path:${v}/*`);
                return this.topExtensions(this.folders, makeTok, typedTok, limit)
                    .map(e => item(e.tok, 'path', `${e.value}/*`, e.count, `${e.value}/* · ${e.count} notes`));
            }
            case 'field': {
                const key = t.key ?? '';
                const values = this.fields.get(key);
                if (!values) return [];
                return this.topExtensions(values, v => `[${key}:${v}]`, typedTok, limit)
                    .map(e => item(e.tok, 'field', `${key}:${e.value}`, e.count, `${key}:${e.value} · ${e.count} notes`));
            }
            case 'fieldkey': {
                const out: SuggestItem[] = [];
                for (const k of this.completableKeys()) {
                    const tok = `[${k}:`;
                    if (this.extendsTok(tok, typedTok)) {
                        out.push(item(tok, 'fieldkey', `${k}:`, this.keyCount(k), `${k}:`));
                    }
                    if (out.length >= limit) break;
                }
                return out;
            }
        }
    }
}
