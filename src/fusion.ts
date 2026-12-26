// Score fusion, recency, and title-match boost.

import { depluralize, ENGLISH_STOPWORDS, foldDiacritics, prefixLastTokenFor } from './bm25';
import { hasCjk, segmentCjkToken, seekTokenize } from './tokenize';
import { lookupProp } from './prop-normalize';
import { SYNONYM_WEIGHT } from './synonyms';
import type { RecencyKeyChoice, ScoredChunk } from './types';

// ---- Recency (additive epsilon term) ----
//
// Ranking adds eps * recency (ranker.ts). Keep eps below meaningful score gaps, so it only breaks
// near-ties such as siblings in a dated series. As a real weight it hurts: many wanted notes in a
// series are old. The half-life has no cutoff, so the order holds at every age.
//
// recencyKey: which date 'recent' means, vault-wide. 'modified' (default) = file mtime, the only
// date every note has; 'created' = a frontmatter property, opt-in.

// The minimal chunk shape every recency consumer can supply (full chunks in the ranker, light rows
// on the browse path).
export interface RecencyChunk {
    note_path?: string;
    metadata?: {
        created?: string | null;
        modified?: string | null;
        // A list value is legal here; date reads take its first element.
        properties?: Record<string, string | string[]>;
    };
}

// THE date accessor. The ranker, the recency candidate arm (search.ts topByRecency), browseOrder
// and the before:/after: filters must all read through it, or an arm admits candidates the scorer
// ranks by another date.
//
// STRICT: only the selected field counts. 'modified' = mtime as of indexing; 'created' = the
// createdProp property. A note without it has no date: 0 recency, not in the recency arm, last in
// browse, rejected by before:/after:. Do not fall back to mtime: a move, link rewrite or sync
// would hand undated notes a fake "recent" date.
export function recencyDate(
    chunk: RecencyChunk | undefined,
    key: RecencyKeyChoice,
    createdProp = 'created',
): string | null {
    const meta = chunk?.metadata;
    if (key === 'modified') return meta?.modified ?? null;
    if (createdProp === 'created') return meta?.created ?? null;
    const raw = lookupProp(meta?.properties, createdProp);
    return (Array.isArray(raw) ? raw[0] : raw) ?? null;
}

export interface RecencyOptions {
    halfLifeDays?: number;
    referenceDateMs?: number;
}

// A bare "YYYY-MM-DD" means LOCAL midnight. Date.parse reads a date-only ISO string as UTC midnight,
// which is the previous day for anyone west of UTC.
function localDateOnlyMs(y: string, mo: string, d: string): number | null {
    // The Date constructor rolls out-of-range fields over (month 13 becomes January), so reject them
    // and let a typo such as `created: 2026-13-01` degrade to null. In-range dates that don't exist
    // (Feb 30) still roll over.
    const moNum = Number(mo), dNum = Number(d);
    if (moNum < 1 || moNum > 12 || dNum < 1 || dNum > 31) return null;
    const dt = new Date(Number(y), moNum - 1, dNum);
    return isNaN(dt.getTime()) ? null : dt.getTime();
}

export function parseDateMs(dateStr: string | null | undefined): number | null {
    if (!dateStr) return null;
    const cleaned = String(dateStr).trim().replace(/^["'{]+|["'}]+$/g, '').trim();
    if (!cleaned) return null;

    const dateOnly = /^(\d{4})-(\d{2})-(\d{2})$/.exec(cleaned);
    if (dateOnly) return localDateOnlyMs(dateOnly[1], dateOnly[2], dateOnly[3]);

    // Full timestamps already resolve as local time or by their own offset.
    const direct = Date.parse(cleaned);
    if (!isNaN(direct)) return direct;

    // Fallback: just the YYYY-MM-DD part, same local-midnight treatment.
    const m = /(\d{4})-(\d{2})-(\d{2})/.exec(cleaned);
    if (m) return localDateOnlyMs(m[1], m[2], m[3]);
    return null;
}

// Half-life decay in [0,1]: 1 today, 0.5 at halfLifeDays, never zero. Undated input scores 0, which is
// neutral under the additive term (no boost, no penalty).
export function computeRecencyScore(dateStr: string | null | undefined, opts: RecencyOptions = {}): number {
    const halfLifeDays = opts.halfLifeDays ?? 180;
    const referenceMs = opts.referenceDateMs ?? Date.now();

    const dtMs = parseDateMs(dateStr);
    if (dtMs == null) return 0.0;

    const daysOld = Math.max(0, (referenceMs - dtMs) / 86_400_000);
    if (!isFinite(daysOld)) return 0.0;

    return Math.pow(0.5, daysOld / halfLifeDays);
}

// TM2C2: normalization with fixed theoretical endpoints (Bruch et al., TOIS 2023, "An Analysis of Fusion
// Functions for Hybrid Retrieval"). Do not switch to per-query min-max: when the dense channel has no
// opinion (opaque ids, unknown names) all cosines are bunched, and dividing by that tiny range turns
// noise into a confident winner that outvotes a real BM25 hit. Fixed endpoints leave a flat channel
// flat and need no per-model or per-vault calibration.

// Cosine [-1,1] to [0,1], clamped.
export function theoreticalNormDense(cos: Float64Array | Float32Array | number[]): Float64Array {
    const n = cos.length;
    const out = new Float64Array(n);
    for (let i = 0; i < n; i++) {
        const v = (cos[i] + 1) / 2;
        out[i] = v < 0 ? 0 : v > 1 ? 1 : v;
    }
    return out;
}

// BM25 to [0,1], divided by the query's theoretical upper bound (bm25.ts getQueryBound). Dividing by the
// per-query max instead would force the best match to 1.0 however weak it is; under the bound a weak
// lexical query stays small and alpha means the same thing for every query.
//
// Two cases need care:
//   - Clip at 1: fuzzy, prefix and synonym matches of an indexed term are not in its bound and can
//     exceed it. Dense then arbitrates the ties at 1.0.
//   - bound 0 with nonzero scores: a half-typed word with no finished word beside it, a term only a
//     synonym reaches, or MiniSearch internals unavailable after an upgrade. The bound knows nothing
//     here, so fall back to the per-query max; otherwise the only channel that knows the answer is zeroed.
// An all-zero channel maps to all zeros.
export function theoreticalNormBm25(bm25: Float64Array | Float32Array | number[], bound?: number): Float64Array {
    const n = bm25.length;
    const out = new Float64Array(n);
    if (bound !== undefined && bound > 1e-10) {
        for (let i = 0; i < n; i++) {
            const v = bm25[i] / bound;
            out[i] = v > 1 ? 1 : v;
        }
        return out;
    }
    let mx = 0;
    for (let i = 0; i < n; i++) if (bm25[i] > mx) mx = bm25[i];
    if (mx < 1e-10) return out;
    for (let i = 0; i < n; i++) out[i] = bm25[i] / mx;
    return out;
}

// hybrid = alpha*dense_norm + (1-alpha)*bm25_norm. alpha = settings.denseWeight.
export function hybridFusion(dense: Float64Array, bm25: Float64Array, alpha: number): Float64Array {
    const n = dense.length;
    const out = new Float64Array(n);
    for (let i = 0; i < n; i++) {
        out[i] = alpha * dense[i] + (1 - alpha) * bm25[i];
    }
    return out;
}

// Title/alias known-item boost, by token coverage: fires only when EVERY query token matches the title
// or one alias ("alex 1x1" for `Alex 1x1 2026-05-19`), scaled by precision |q∩t| / |t|. A common word in
// a long title earns little and a near-exact title earns the full `boost`.
//
// Tokens come from seekTokenize, then the processTerm steps (lowercase, fold diacritics, depluralize),
// so this channel and BM25 agree on what a word is. Two token streams are used on purpose:
//   - |t| counts CANONICAL tokens (derived:false). Glue and camelCase forms would inflate the
//     denominator, for example `20260519` on a dated title.
//   - The gate also accepts the title's DERIVED forms, so "gpt4" reaches "GPT-4".
// The BM25 bound and coverage enumerators differ: they use the default derived:true.
export interface TitleBoostChunk {
    note_path: string;
    metadata?: { aliases?: string[] };
}

// `derived` selects the seekTokenize stream (see above). Only the title's membership gate passes true.
function tokenSet(s: string, dropStopwords = false, derived = false): Set<string> {
    // dropStopwords is for the query side: a stopword the title omits ("the eames project") would fail
    // the all-tokens gate although BM25 ignores it. Checked before depluralize, against BM25's own set,
    // as processTerm does. Titles keep their stopwords.
    const out = new Set<string>();
    for (const raw of seekTokenize(s, { derived })) {
        const m = raw.toLowerCase();   // seekTokenize preserves case (camel split needs it)
        // Re-segmenting a CJK piece is idempotent. foldDiacritics is processTerm's own helper, so the
        // keys match the term space BM25 indexes ("cafe" finds "Café").
        for (const t of hasCjk(m) ? segmentCjkToken(m) : [foldDiacritics(m)]) {
            if (dropStopwords && ENGLISH_STOPWORDS.has(t)) continue;
            out.add(depluralize(t));
        }
    }
    return out;
}

// What coverage() needs of one title or alias, cached by its text because tokenizing every candidate
// title per keystroke is a large share of a warm query. A pure function of the string, so nothing
// invalidates it. The cap bounds it at roughly 1 MB; the oldest entry leaves first.
interface TitleForms {
    size: number;           // |t|: canonical tokens, the precision DENOMINATOR
    matchable: string[];    // distinct tokens incl. derived forms; a short list, so includes() beats a Set
}
export const TITLE_FORMS_MAX = 4096;
const titleFormsCache = new Map<string, TitleForms>();
function titleForms(title: string): TitleForms {
    let f = titleFormsCache.get(title);
    if (f) return f;
    f = { size: tokenSet(title).size, matchable: [...tokenSet(title, false, true)] };
    if (titleFormsCache.size >= TITLE_FORMS_MAX) titleFormsCache.delete(titleFormsCache.keys().next().value as string);
    titleFormsCache.set(title, f);
    return f;
}

// Title-side prefix matching: the FINAL query token may match the start of a title token from 1 char
// ("andrei g"), so the boost holds while typing. Earlier tokens must match in full, and a lone token
// under 3 chars never prefix-matches (bm25.ts prefixLastTokenFor).
export const TITLE_PREFIX_MIN_CHARS = 1;
// A prefix hit passes the gate but earns partial credit, with MiniSearch's prefix formula and weight:
// w * L/(L + 0.3*d), d = completion length - typed length. An exact word thus outranks a prefix one.
// Do not raise it to 0.5: the |t| denominator would let a one-word prefix title ("car": `Carboni's`)
// beat a longer exact one (`Cars and bikes`).
export const TITLE_PREFIX_CREDIT = 0.375;
export function titlePrefixCredit(typedLen: number, completionLen: number): number {
    const d = Math.max(0, completionLen - typedLen);
    return TITLE_PREFIX_CREDIT * completionLen / (completionLen + 0.3 * d);
}
const titlePrefixEligible = prefixLastTokenFor(TITLE_PREFIX_MIN_CHARS);

// Title-side fuzzy matching: a typo may match a title token within the edit budget BM25 used, so one
// misspelling does not zero the boost. The caller decides eligibility per token (TitleFuzzy): only
// tokens absent from the lexical index, so a real word ("plan") never matches "play". Credit is
// MiniSearch's fuzzy weight, w * L/(L+d) with L = title token length, so the clean spelling wins.
export const TITLE_FUZZY_CREDIT = 0.45;
export function titleFuzzyCredit(titleTokLen: number, dist: number): number {
    return TITLE_FUZZY_CREDIT * titleTokLen / (titleTokLen + dist);
}
// Max edit distance a query token may fuzz by against title tokens; 0 = exact only.
export type TitleFuzzy = (tok: string) => number;

// Title-side synonym matching: a query token whose alias-dictionary mate (synonyms.ts, processTerm
// space) is in the title passes the gate, so "lr photo export" reaches `Photo Export in Lightroom`.
// Same discount as BM25 gives a mate, so the literal spelling still wins at equal title length.
export type TitleSynonyms = ReadonlyMap<string, readonly string[]>;
export const TITLE_SYNONYM_CREDIT = SYNONYM_WEIGHT;

// Levenshtein distance when ≤ maxDist, else maxDist + 1 (banded, early exit).
// Plain Levenshtein, not Damerau, to match MiniSearch's fuzzyGet: the title gate
// accepts exactly what the BM25 channel could have matched.
export function editDistanceWithin(a: string, b: string, maxDist: number): number {
    const la = a.length, lb = b.length;
    if (Math.abs(la - lb) > maxDist) return maxDist + 1;
    let prev = new Array<number>(lb + 1);
    let cur = new Array<number>(lb + 1);
    for (let j = 0; j <= lb; j++) prev[j] = j;
    for (let i = 1; i <= la; i++) {
        cur[0] = i;
        let rowMin = i;
        const ca = a.charCodeAt(i - 1);
        for (let j = 1; j <= lb; j++) {
            const cost = ca === b.charCodeAt(j - 1) ? 0 : 1;
            const v = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost);
            cur[j] = v;
            if (v < rowMin) rowMin = v;
        }
        if (rowMin > maxDist) return maxDist + 1;
        const t = prev; prev = cur; cur = t;
    }
    return prev[lb] <= maxDist ? prev[lb] : maxDist + 1;
}

// Sum of credits / |title| when ALL query tokens are in the title (exact, prefix, fuzzy or synonym),
// else 0. An exact hit credits 1.
function coverage(
    qTokens: Set<string>,
    title: string,
    prefixTok: string | null = null,
    fuzzyDist: Map<string, number> | null = null,
    synonyms: TitleSynonyms | null = null,
): number {
    const { size, matchable } = titleForms(title);
    if (size === 0) return 0;
    let inter = 0;   // tokens matched: the gate
    let credit = 0;  // precision numerator
    for (const tok of qTokens) {
        if (matchable.includes(tok)) { inter++; credit++; continue; }
        let best = 0;
        const mates = synonyms?.get(tok);
        if (mates && mates.some(m => matchable.includes(m))) best = TITLE_SYNONYM_CREDIT;
        if (tok === prefixTok) {
            // Best (shortest) completion among the title's tokens.
            for (const m of matchable) {
                if (m.startsWith(tok)) best = Math.max(best, titlePrefixCredit(tok.length, m.length));
            }
        }
        const maxDist = best > 0 ? 0 : (fuzzyDist?.get(tok) ?? 0);
        if (maxDist > 0) {
            for (const m of matchable) {
                const d = editDistanceWithin(tok, m, maxDist);
                if (d >= 1 && d <= maxDist) best = Math.max(best, titleFuzzyCredit(m.length, d));
            }
        }
        if (best > 0) { inter++; credit += best; }
    }
    if (inter < qTokens.size) return 0; // require full query coverage (known-item gate)
    // Clamped: a single derived match (e.g. "gpt4") can cover more canonical
    // title tokens than it counts toward `inter`, which would otherwise let
    // several such matches push the ratio above 1.
    return Math.min(1, credit / size); // precision
}

// The raw [0,1] title coverage: title_boost is navTitleBoost * coverage, so divide the weight back out.
// With the weight Off (0) the coverage is not recoverable and reads 0, so the title-nav gate never fires.
export function titleNavCoverage(r: Pick<ScoredChunk, 'ranking_signals'>, navTitleBoost: number): number {
    return navTitleBoost > 0 ? r.ranking_signals.title_boost / navTitleBoost : 0;
}

// `prefix` = false is exact-only (tests / harness probes); production always prefixes.
export function titleMatchBoost(
    query: string,
    chunks: TitleBoostChunk[],
    boost = 0.8,
    prefix = true,
    fuzzy?: TitleFuzzy,
    synonyms?: TitleSynonyms,
): Float64Array {
    const out = new Float64Array(chunks.length);
    // Stopwords are dropped, but an all-stopword query ("will") falls back to its literal tokens so a
    // note titled "Will" still earns the boost.
    let qTokens = tokenSet(query, true);
    if (qTokens.size === 0) qTokens = tokenSet(query, false);
    if (qTokens.size === 0) return out;

    // The title floor (1 char) is below BM25's: only title tokens are scanned, so there is no
    // vocabulary fan-out.
    const qList = [...qTokens];
    const prefixTok = prefix && titlePrefixEligible(qList[qList.length - 1], qList.length - 1, qList)
        ? qList[qList.length - 1]
        : null;

    // Resolved once per query: the predicate may consult the lexical index.
    let fuzzyDist: Map<string, number> | null = null;
    if (fuzzy) {
        for (const tok of qList) {
            const d = fuzzy(tok);
            if (d > 0) (fuzzyDist ??= new Map()).set(tok, d);
        }
    }

    for (let i = 0; i < chunks.length; i++) {
        const notePath = chunks[i].note_path ?? '';
        let basename = notePath.split('/').pop() ?? '';
        basename = basename.replace(/\.(?:md|base)$/i, '');

        const syn = synonyms && synonyms.size > 0 ? synonyms : null;
        let best = coverage(qTokens, basename, prefixTok, fuzzyDist, syn);

        const aliases = chunks[i].metadata?.aliases;
        if (best < 1 && Array.isArray(aliases)) {
            for (const alias of aliases) {
                best = Math.max(best, coverage(qTokens, String(alias), prefixTok, fuzzyDist, syn));
                if (best >= 1) break;
            }
        }
        out[i] = boost * best;
    }
    return out;
}

// Share of the query's content tokens found in a chunk's heading path, counting synonym mates in full and
// a prefix hit of the final token partially. Feeds the open-position decision (open-position.ts).
//
// `noteNames` (basename and aliases): a first heading whose tokens are all in one of those names is the
// note's "# Title" H1, shared by every chunk, so it is dropped before scoring. Otherwise any query
// matching the title would score every chunk high and jump mid-note. Chunks don't store the heading
// level, so the title comparison is the test.
export function headingCoverage(
    query: string,
    headingPath: readonly string[] | null | undefined,
    synonyms?: TitleSynonyms | null,
    noteNames?: readonly string[] | null,
): number {
    if (!headingPath || headingPath.length === 0) return 0;
    let path = headingPath;
    if (noteNames && noteNames.length > 0 && isTitleHeading(path[0], noteNames, synonyms ?? null)) {
        path = path.slice(1);
        if (path.length === 0) return 0;
    }
    let qTokens = tokenSet(query, true);
    if (qTokens.size === 0) qTokens = tokenSet(query, false);
    if (qTokens.size === 0) return 0;
    const h = tokenSet(path.join(' '), false, true);
    if (h.size === 0) return 0;
    const qList = [...qTokens];
    const prefixTok = titlePrefixEligible(qList[qList.length - 1], qList.length - 1, qList)
        ? qList[qList.length - 1]
        : null;
    let hit = 0;
    for (const tok of qTokens) {
        if (h.has(tok) || synonyms?.get(tok)?.some(m => h.has(m))) { hit++; continue; }
        if (tok === prefixTok) {
            let best = 0;
            for (const m of h) {
                if (m.startsWith(tok)) best = Math.max(best, titlePrefixCredit(tok.length, m.length));
            }
            hit += best;
        }
    }
    return hit / qTokens.size;
}

// True when every token of `heading` (or a synonym mate of it) is in one of the
// note's names: the H1 restates the title, so it says nothing about the section.
function isTitleHeading(
    heading: string,
    noteNames: readonly string[],
    synonyms: TitleSynonyms | null,
): boolean {
    const ht = tokenSet(heading, false);
    if (ht.size === 0) return false;
    for (const name of noteNames) {
        const nt = tokenSet(String(name), false, true);
        if (nt.size === 0) continue;
        let all = true;
        for (const tok of ht) {
            if (nt.has(tok) || synonyms?.get(tok)?.some(m => nt.has(m))) continue;
            all = false;
            break;
        }
        if (all) return true;
    }
    return false;
}

// ---- Filter-only browse ordering ----
//
// A query of only operators (`#meetings`, `path:X/*`) has no relevance signal, so its order is a plain
// sort, never the fusion formula. Independent of all ranking weights:
//   1. recencyDate descending,
//   2. undated chunks last, never dropped: the matched set IS the result set,
//   3. then note_path and chunk_id ascending. `created` has day granularity, so ties are common and
//      input order would leak through.

export interface BrowseChunk extends RecencyChunk {
    chunk_id?: string;
}

export function browseOrder<T extends BrowseChunk>(chunks: T[], key: RecencyKeyChoice = 'created', createdProp = 'created'): T[] {
    const keyed = chunks.map(c => ({
        c,
        ms: parseDateMs(recencyDate(c, key, createdProp)),
    }));
    keyed.sort((a, b) => {
        if (a.ms !== b.ms) {
            if (a.ms === null) return 1;
            if (b.ms === null) return -1;
            return b.ms - a.ms;
        }
        const byPath = (a.c.note_path ?? '').localeCompare(b.c.note_path ?? '');
        if (byPath !== 0) return byPath;
        return (a.c.chunk_id ?? '').localeCompare(b.c.chunk_id ?? '');
    });
    return keyed.map(k => k.c);
}
