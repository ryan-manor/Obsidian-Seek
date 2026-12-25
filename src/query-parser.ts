// Inline query-syntax parser and chunk filter matcher. Must not import `obsidian`, so tests can
// load it without the runtime shim.
//
// Supported operators:
//   #tag, #parent/child, tag:x  -> tags (hierarchical)
//   path:pattern, path:"a b"    -> includePaths (anchored glob)
//   [key:value]                 -> frontmatter substring, case-insensitive, sees through links
//   [key:"value"]               -> frontmatter whole-value match
//   [key>n] [key<n] [key=n]     -> numeric, value-inclusive, colon optional
//   after:DATE / before:DATE    -> date range, EXCLUSIVE of the typed period
//   -term                       -> excludes every note containing the term
// A comparison on a key that is not a Number property makes the query match nothing
// (numericTypeMismatch). Date filters read the Recency date field, and are plain text when Recency
// is off.
// Matched tokens are stripped from the text and not re-injected, so the embedder sees only the
// semantic residue.
//
// Negation takes bare words only and matches whole processed tokens: `-cat` also excludes "cats"
// but never "category", and a stopword like `-the` is a no-op. It works per note, in search() (see
// excludedNotePaths); compileMatcher sees only metadata.
//
// Not supported: negated operators, phrases or groups (`-#tag`, `-"phrase"`, `-path:`), `file:`,
// phrases, OR, grouping, `match-case:`, line/block/section/task, `/regex/`.

import type { ChunkMeta, QueryFilters, FilterContext, RecencyKeyChoice } from './types';
import { parseDateMs, recencyDate } from './fusion';
import { toBindForm } from './prop-normalize';

import { seekTokenize } from './tokenize';
import { processQueryTerm } from './bm25';

import { TAG_CH, TAG_RUN } from './tag-grammar';

// Alternatives are tried left to right. The `u` flag makes astral emoji match as one unit.
//   COMPARISON `[key>n]` `[key:>n]`: operator required, colon optional. TAG_CH excludes `<=>`, so
//   `ckey` stops before the operator.
//   SUBSTRING `[key:value]`: reached only when no operator directly follows the key or colon, so
//   `[note:a>b]` stays a substring match.
//
// The `(?:^|\s)` boundary guards only the bare-prefix forms, which a mid-word substring can spoof
// (a URL's `#fragment`, "montag:meeting"). It must NOT wrap the bracket forms: a match consumes its
// boundary, so in `[a:b][c:d]` or `#tag[key:value]` the second filter would be dropped.
const INLINE_FILTER_RE = new RegExp(
    `\\[(?<ckey>${TAG_CH}+)\\s*(?::\\s*)?(?<cop>[<>=])\\s*(?<cval>[^\\]]+?)\\s*\\]` +
    `|\\[(?<skey>${TAG_CH}+)\\s*:\\s*(?<sval>[^\\]]+?)\\s*\\]` +
    `|(?:^|\\s)(?:tag:(?<texp>#?${TAG_RUN})` +
    `|path:(?<ipath>"[^"]+"|\\S+)` +
    `|after:(?<dafter>"[^"]+"|\\S+)` +
    `|before:(?<dbefore>"[^"]+"|\\S+)` +
    `|#(?<thash>${TAG_RUN}))`,
    'gu',
);

// Coerce a stored property value to a finite number, or null, which never matches. Frontmatter
// values are strings and can be messy (quoted, empty, "197, 344, 218"). The pill UI
// (query-field.ts) validates with this same function, so an error pill can't drift from the
// matcher.
export function parseNum(raw: string | null | undefined): number | null {
    const cleaned = String(raw ?? '').trim().replace(/^["']+|["']+$/g, '').trim();
    if (!cleaned) return null;
    const n = Number(cleaned);          // strict: "197, 344, 218" is NaN
    return Number.isFinite(n) ? n : null;
}

// The period a typed date names, as [start, end): a year, a month or a day, depending on what was
// typed. Both date filters EXCLUDE it: `before:D` keeps dt < start, `after:D` keeps dt >= end, so
// `before:2026-10` means "through September". Any other parseable datetime is a zero-width period.
// Null when D doesn't parse.
// LOCAL-anchored to match parseDateMs. A UTC anchor would push boundary-day evening events out of
// range west of UTC.
export function periodBoundsMs(d: string): { start: number; end: number } | null {
    const cleaned = String(d).trim().replace(/^["'{]+|["'}]+$/g, '').trim();
    let m = /^(\d{4})$/.exec(cleaned);
    if (m) return { start: new Date(+m[1], 0, 1).getTime(), end: new Date(+m[1] + 1, 0, 1).getTime() };
    m = /^(\d{4})-(\d{2})$/.exec(cleaned);
    if (m) {
        const mo = +m[2];
        if (mo < 1 || mo > 12) return null;
        return { start: new Date(+m[1], mo - 1, 1).getTime(), end: new Date(+m[1], mo, 1).getTime() };
    }
    m = /^(\d{4})-(\d{2})-(\d{2})/.exec(cleaned);
    if (m) {
        // The Date constructor normalizes out-of-range fields (month 13 becomes next January), so
        // validate what was typed. The `day + 1` for `end` relies on that same rollover.
        const mo = +m[2], day = +m[3];
        if (mo < 1 || mo > 12 || day < 1 || day > 31) return null;
        return { start: new Date(+m[1], mo - 1, day).getTime(), end: new Date(+m[1], mo - 1, day + 1).getTime() };
    }
    const base = parseDateMs(cleaned);
    return base === null ? null : { start: base, end: base };
}

// The date a filter reads for a chunk, via the resolver the ranker and recency arm use. In property
// mode there is no mtime fallback: a note without the property has no date and is rejected.
function filterDate(
    meta: ChunkMeta['metadata'] | undefined,
    dateField: { key: RecencyKeyChoice; createdProp: string },
): number | null {
    return parseDateMs(recencyDate({ metadata: meta }, dateField.key, dateField.createdProp));
}

// Used only when no ctx is supplied; the search path always passes ctx.dateField.
const DEFAULT_DATE_FIELD = { key: 'created' as RecencyKeyChoice, createdProp: 'created' };

// Bare-word negation: a `-` that STARTS a token, so "covid-19" is inert. The boundary is a
// non-capturing group and not a lookbehind, which throws at parse time on iOS before 16.4 and takes
// the plugin down.
const NEGATION_RE = /(?:^|\s)-(\S+)/g;

// Must stay the pipeline BM25 query terms use (seekTokenize, then processQueryTerm), for both the
// `-term` and the note text, so `-cat` also hides "cats" and CJK terms segment alike. alnum is off
// because its letter/digit parts would make `-gpt4` hide every note that says "gpt".
function tokenizeForMatch(text: string): string[] {
    const out: string[] = [];
    for (const raw of seekTokenize(text, { alnum: false })) {
        const t = processQueryTerm(raw);
        if (t) out.push(t);
    }
    return out;
}

interface ParsedGroups {
    ckey?: string;   // comparison: [key>n]
    cop?: string;
    cval?: string;
    skey?: string;   // substring: [key:value]
    sval?: string;
    texp?: string;
    ipath?: string;
    dafter?: string;  // after:DATE
    dbefore?: string; // before:DATE
    thash?: string;
}

/**
 * Extract inline filter syntax from a raw query. Returns the operator-stripped text and the
 * filters. With no operators, `filters` is null and `cleanedQuery` is the trimmed original.
 */
export function parseQuery(raw: string, ctx?: FilterContext): { cleanedQuery: string; filters: QueryFilters | null } {
    const tags: string[] = [];
    const frontmatter: Record<string, string | string[]> = {};
    const includePaths: string[] = [];
    const exclude: string[] = [];
    const numeric: Array<{ key: string; op: '<' | '>' | '='; value: number }> = [];
    const numericMismatch: string[] = [];
    let dateAfter: string | null = null;
    let dateBefore: string | null = null;

    // Without ctx everything is permitted: any key may compare, and after:/before: bind. With ctx,
    // numericKeys decides comparison vs mismatch, and a null dateField (Recency off) leaves
    // after:/before: as text.
    const numericKeys = ctx?.numericKeys;
    const isNumericKey = (k: string): boolean => numericKeys ? numericKeys.has(k) : true;
    const dateEnabled = ctx === undefined || ctx.dateField !== null;
    const stripQuotes = (s: string): string =>
        s.length >= 2 && s.startsWith('"') && s.endsWith('"') ? s.slice(1, -1) : s;

    // Negation runs FIRST, before the inline-filter regex sees the text.
    // The flag records that a deferred operator form was dropped: the text changed though no filter
    // was extracted, so the no-op return below must not restore the raw query.
    let droppedDeferredNegation = false;
    const afterNegation = raw.replace(NEGATION_RE, (match: string, term: string): string => {
        // Negated operator forms are not supported. DROP them: left as text, `-#tag` would be
        // re-parsed below as a POSITIVE filter, inverting the intent.
        if (term.startsWith('#') || term.startsWith('[') || term.includes(':')) {
            droppedDeferredNegation = true;
            return ' ';
        }
        const toks = tokenizeForMatch(term);
        if (toks.length === 0) return match; // only stopwords or punctuation: leave as text
        for (const t of toks) exclude.push(t);
        return ' ';
    });

    const stripped = afterNegation.replace(INLINE_FILTER_RE, (...args: unknown[]): string => {
        const groups = args[args.length - 1] as ParsedGroups;
        const { ckey, cop, cval, skey, sval, texp, ipath, dafter, dbefore, thash } = groups;

        if (ckey !== undefined && cop !== undefined && cval !== undefined) {
            const op = cop as '<' | '>' | '=';
            if (isNumericKey(ckey)) {
                const value = parseNum(cval);
                // A non-number on a Number key (`[price>abc]`) can't be honored.
                if (value !== null) numeric.push({ key: ckey, op, value });
                else numericMismatch.push(ckey);
            } else {
                // Never fall back to substring: the results would look plausible and be wrong.
                numericMismatch.push(ckey);
            }
            return ' ';
        }
        // Preserve key case, so fields like `pageType` resolve against the metadata.
        if (skey !== undefined && sval !== undefined) {
            // A repeated key keeps every value (all must match). Own-property check:
            // a key like `constructor` would otherwise read Object.prototype.
            const val = sval.trim();
            const prev = Object.prototype.hasOwnProperty.call(frontmatter, skey) ? frontmatter[skey] : undefined;
            frontmatter[skey] = prev === undefined ? val : [prev, val].flat();
            return ' ';
        }
        if (texp !== undefined) { tags.push(texp.replace(/^#/, '')); return ' '; }
        if (ipath !== undefined) {
            includePaths.push(stripQuotes(ipath));
            return ' ';
        }
        // Bind only when Recency is on AND the value parses, checked with the same function the
        // matcher uses. Otherwise the token would be stripped from the text and also compile to a
        // null bound, vanishing from both. Left verbatim, it stays searchable text.
        if (dafter !== undefined) {
            if (!dateEnabled) return args[0] as string;
            const v = stripQuotes(dafter).trim();
            if (periodBoundsMs(v) === null) return args[0] as string;
            dateAfter = v;
            return ' ';
        }
        if (dbefore !== undefined) {
            if (!dateEnabled) return args[0] as string;
            const v = stripQuotes(dbefore).trim();
            if (periodBoundsMs(v) === null) return args[0] as string;
            dateBefore = v;
            return ' ';
        }
        if (thash !== undefined) { tags.push(thash); return ' '; }
        return args[0] as string; // unreachable: some alternative always matched
    });

    const cleanedQuery = stripped.replace(/\s+/g, ' ').trim();

    const nothingExtracted =
        tags.length === 0 &&
        Object.keys(frontmatter).length === 0 &&
        includePaths.length === 0 &&
        exclude.length === 0 &&
        numeric.length === 0 && numericMismatch.length === 0 &&
        dateAfter === null && dateBefore === null;

    if (nothingExtracted) {
        // Return the raw text, UNLESS a deferred `-operator` was dropped, which must not leak back
        // in.
        return { cleanedQuery: droppedDeferredNegation ? cleanedQuery : raw.trim(), filters: null };
    }

    const filters: QueryFilters = {
        tags: tags.length ? tags : null,
        tagsMatchAll: true, // each tag narrows, like every other filter kind
        frontmatter: Object.keys(frontmatter).length ? frontmatter : null,
        includePaths: includePaths.length ? includePaths : null,
        numeric: numeric.length ? numeric : null,
        dateAfter,
        dateBefore,
        numericTypeMismatch: numericMismatch.length ? numericMismatch : null,
        exclude: exclude.length ? exclude : null,
    };
    return { cleanedQuery, filters };
}

// Glob to anchored, case-insensitive RegExp. `*` matches any run, including `/`; `?` matches one
// char.
function globToRegExp(glob: string): RegExp {
    let pattern = '';
    for (const ch of glob) {
        if (ch === '*') pattern += '.*';
        else if (ch === '?') pattern += '.';
        else pattern += ch.replace(/[.+^${}()|[\]\\]/g, '\\$&');
    }
    return new RegExp(`^${pattern}$`, 'i');
}

// The BIND form (prop-normalize.ts): wikilink brackets and the alias `|` become spaces, so a link's
// target, path and alias all stay substring-matchable. Distinct from the DISPLAY form used for
// indexing.
function normalizePropValue(s: string): string {
    return toBindForm(s);
}

// Case-insensitive property lookup, exact case first.
function lookupProp(
    props: Record<string, string | string[]> | undefined,
    key: string,
): string | string[] | undefined {
    if (!props) return undefined;
    if (props[key] !== undefined) return props[key];
    const lk = key.toLowerCase();
    for (const k of Object.keys(props)) {
        if (k.toLowerCase() === lk) return props[k];
    }
    return undefined;
}

/**
 * Compile a QueryFilters into a per-chunk predicate. Globs, tags, clauses and date bounds are
 * computed ONCE here; the returned closure is the hot path run over every chunk. `ctx.dateField`
 * picks the date the date filter reads.
 */
export function compileMatcher(f: QueryFilters, ctx?: FilterContext): (chunk: ChunkMeta) => boolean {
    // A comparison on a non-Number key makes the whole query unsatisfiable.
    if (f.numericTypeMismatch && f.numericTypeMismatch.length > 0) return () => false;

    // Each pattern matches the full path OR a `*/pattern` suffix; any one pattern is enough.
    const pathRes = (f.includePaths ?? []).flatMap(p => [globToRegExp(p), globToRegExp(`*/${p}`)]);
    const filterTags = (f.tags ?? []).map(t => t.replace(/^#/, '').toLowerCase());
    // A double-quoted value forces a whole-value match. Check the quotes on the raw value, before
    // normalization.
    const fmMatchers = (f.frontmatter ? Object.entries(f.frontmatter) : [])
        .flatMap(([k, v]) => [v].flat().map(one => [k, one] as const))
        .map(([k, v]) => {
        const raw = String(v).trim();
        const exact = raw.length >= 2 && raw.startsWith('"') && raw.endsWith('"');
        return { key: k, expected: normalizePropValue(exact ? raw.slice(1, -1) : raw), exact };
    });
    const numericClauses = f.numeric ?? [];
    // Both bounds EXCLUDE the typed period (see periodBoundsMs).
    const afterMs = f.dateAfter ? periodBoundsMs(f.dateAfter)?.end ?? null : null;
    const beforeBoundMs = f.dateBefore ? periodBoundsMs(f.dateBefore)?.start ?? null : null;
    const dateField = ctx?.dateField ?? DEFAULT_DATE_FIELD;

    const tagMatches = (chunkTags: string[], ft: string): boolean =>
        chunkTags.some(ct => ct === ft || ct.startsWith(ft + '/'));

    return (chunk: ChunkMeta): boolean => {
        const meta = chunk.metadata;
        const notePath = chunk.note_path ?? '';

        if (pathRes.length > 0 && !pathRes.some(re => re.test(notePath))) return false;

        // Hierarchical: "meetings" matches "meetings/1x1".
        if (filterTags.length > 0) {
            const chunkTags = (meta.tags ?? []).map(t => t.replace(/^#/, '').toLowerCase());
            if (f.tagsMatchAll) {
                if (!filterTags.every(ft => tagMatches(chunkTags, ft))) return false;
            } else {
                if (!filterTags.some(ft => tagMatches(chunkTags, ft))) return false;
            }
        }

        // A missing key rejects. Key lookup is case-insensitive, because Obsidian shows property
        // names as display labels. A list value matches if ANY element does.
        for (const { key, expected, exact } of fmMatchers) {
            const actual = lookupProp(meta.properties, key);
            if (actual === undefined) return false;
            const values = Array.isArray(actual) ? actual : [actual];
            const hit = values.some(v => {
                const actNorm = normalizePropValue(v);
                return exact ? actNorm === expected : actNorm.includes(expected);
            });
            if (!hit) return false;
        }

        // Value-inclusive. A missing key or non-numeric value rejects; a list matches if ANY
        // element does.
        for (const { key, op, value } of numericClauses) {
            const actual = lookupProp(meta.properties, key);
            const values = Array.isArray(actual) ? actual : [actual];
            const hit = values.some(v => {
                const n = parseNum(v);
                if (n === null) return false;
                return op === '>' ? n >= value : op === '<' ? n <= value : n === value;
            });
            if (!hit) return false;
        }

        // A missing or unparseable date rejects.
        if (afterMs !== null || beforeBoundMs !== null) {
            const dt = filterDate(meta, dateField);
            if (dt === null) return false;
            if (afterMs !== null && dt < afterMs) return false;
            if (beforeBoundMs !== null && dt >= beforeBoundMs) return false;
        }

        return true;
    };
}

/**
 * Single-shot matcher that compiles per call. The search hot path must use compileMatcher() once
 * and reuse the closure.
 */
export function matchesFilters(chunk: ChunkMeta, f: QueryFilters, ctx?: FilterContext): boolean {
    return compileMatcher(f, ctx)(chunk);
}

/**
 * Resolve `-term` negation to the note paths to drop. Like Obsidian's `-`, it excludes the whole
 * FILE when any of its chunks contains an excluded token in its title or body. `excludeTokens` are
 * the processed tokens from parseQuery.
 *
 * Chunks carry only metadata, so bodies come through `getBody(chunkId)`. The caller fetches them,
 * and only for queries with a negation.
 */
export function excludedNotePaths(
    chunks: ChunkMeta[],
    excludeTokens: string[],
    getBody: (chunkId: string) => string | undefined,
): Set<string> {
    const excluded = new Set<string>();
    if (excludeTokens.length === 0) return excluded;
    const terms = new Set(excludeTokens);
    for (const c of chunks) {
        const path = c.note_path ?? '';
        if (excluded.has(path)) continue;
        const text = `${c.title ?? ''}\n${getBody(c.chunk_id) ?? ''}`;
        for (const tok of tokenizeForMatch(text)) {
            if (terms.has(tok)) { excluded.add(path); break; }
        }
    }
    return excluded;
}
