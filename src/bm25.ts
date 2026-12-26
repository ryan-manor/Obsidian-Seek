// Multi-field BM25 over chunks, on MiniSearch's index. Scores are raw: a Float64Array by chunk
// position, 0 for non-matches; fusion.ts theoreticalNormBm25 is the only normalizer. Fuzzy and
// prefix are off in the index and passed per search.

import MiniSearch, { type Options } from 'minisearch';
import { decodeInto, encodeMini, type PackedBm25 } from './bm25-codec';

// Hash of bm25.ts, tokenize.ts, prop-normalize.ts and the MiniSearch version, injected by esbuild.
// A persisted index with another hash is refused and refitted, so ANY edit to those files, comments
// included, costs every device a refit. 'dev' under vitest/tsc.
declare const __SEEK_ANALYZER_VERSION__: string;
export const ANALYZER_VERSION: string =
    typeof __SEEK_ANALYZER_VERSION__ !== 'undefined' ? __SEEK_ANALYZER_VERSION__ : 'dev';
import type { ChunkMeta } from './chunker';
import { seekTokenize, hasCjk } from './tokenize';
import { toDisplayForm } from './prop-normalize';
import {
    BM25F_PARAMS, Bm25fScratch, bm25fFieldB, bm25fFieldWeight, bm25fParamsKey, bm25fScoreTerm,
    type Bm25fFieldStats, type Bm25fParams,
} from './bm25f';

// Per-field score multipliers of the per-field-sum model (BM25F reads bm25f.ts weights instead).
// `tags` stays modest so vaults with noisy tags are not over-weighted. A field that isn't indexed
// (properties, headings) is inert here.
export const DEFAULT_FIELD_BOOSTS: Record<string, number> = {
    title: 10.0,
    aliases: 6.0,
    tags: 3.0,
    content: 3.0,
    // Higher starts paying noise on person-name and link-valued properties.
    properties: 2.0,
    headings: 3.0,
};

// k = k1 (tf saturation), b = length normalization, d = BM25+ lower-bound delta. MiniSearch's own
// default b is 0.7.
const BM25_PARAMS = { k: 1.2, b: 0.75, d: 0.5 } as const;

// Exponent on the coverage soft AND: lexical score = raw * coverage^P, where coverage = matched /
// total query terms. Applied in search.ts, because it is a ranking choice, not a measurement. At
// P=1 a doc matching only the rare token of "bars in sf" outranks full matches. Rejected: a
// length-dependent P (no gain) and minimum_should_match (buried good results).
export const BM25_COVERAGE_POW = 2 as const;

// Prefix expansion, last query token only: earlier tokens are finished words, and expanding them all
// adds noise and thousands of derived terms on identifier-heavy vaults. MiniSearch credits a derived
// match to its source term. Derived terms are not in the score bound; fusion clips at 1.
export const PREFIX_MIN_CHARS_DEFAULT = 3;

// BM25 uses the default minimum of 3; the title-boost gate (fusion.ts) uses 1. Below 3 chars a lone
// token never expands: a bare "g" would match every g-word.
export function prefixLastTokenFor(minChars: number) {
    const min = Math.max(1, Math.floor(minChars));
    return (term: string, i: number, terms: string[]): boolean =>
        i === terms.length - 1
        && term.length >= min
        && (term.length >= PREFIX_MIN_CHARS_DEFAULT || terms.length > 1);
}

export const PREFIX_LAST_TOKEN = prefixLastTokenFor(PREFIX_MIN_CHARS_DEFAULT);

// Typo tolerance: the max edit distance for `term`, or false for exact only. The ladder is
// Elasticsearch's `fuzziness: AUTO`. Two characters or fewer stay exact because edit-1 matches too many
// real words ("ml", "db"). Two exemptions come first:
//   - CJK: one edit on a segmented word piece gives a different word, not a typo.
//   - any digit: "2024" would match 2023 and 2025. Covers v2, gpt4 and k8s too.
export const FUZZY_BY_LENGTH = (term: string): number | false => {
    if (hasCjk(term)) return false;
    if (/\d/.test(term)) return false;
    if (term.length <= 2) return false;
    return term.length <= 5 ? 1 : 2;
};

// Per-search overrides; MiniSearch shallow-merges them over the index's searchOptions.
export interface SearchOverrides {
    boosts?: Record<string, number>;
    fuzzy?: number | boolean | ((term: string, i: number, terms: string[]) => number | boolean);
    prefix?: boolean | ((term: string, i: number, terms: string[]) => boolean);
    // Alias expansion (synonyms.ts): a trigger term in the query also queries its mates at
    // `weight`. See getScoresWithCoverage.
    synonyms?: {
        map: Map<string, string[]>;
        weight: number;
        // Phrase mates, resolved by the caller (search.ts matchPhrases) because processTerm sees
        // one token at a time. Each `mate` is injected once and credits every source's coverage
        // slot. `sources` are in processQueryTerm space and present in the query.
        phraseMates?: Array<{ mate: string; sources: string[] }>;
    };
    // Set = score with BM25F: scores, coverage and bound all come from it, and `boosts` is
    // ignored. Absent = MiniSearch's per-field sum.
    bm25f?: Bm25fParams;
}

// MiniSearch 7.2.0's default derived-term weights and maxFuzzy. The BM25F path runs the query
// itself, so it must use the same constants as mini.search().
const MS_PREFIX_WEIGHT = 0.375;
const MS_FUZZY_WEIGHT = 0.45;
const MS_MAX_FUZZY = 6;

// Max edit distance the fuzzy spec allows for `term` (0 = exact only), resolved as MiniSearch 7.2.0
// does. Shared by the BM25F query loop and the bound, so both derive the same terms.
function fuzzyMaxDist(spec: SearchOverrides['fuzzy'], term: string, i: number, terms: string[]): number {
    const fz = typeof spec === 'function' ? spec(term, i, terms) : (spec || false);
    if (!fz) return 0;
    const f = fz === true ? 0.2 : fz;
    return f < 1 ? Math.min(MS_MAX_FUZZY, Math.round(term.length * f)) : f;
}

// The private MiniSearch 7.2.0 fields the BM25F path reads. miniInternals checks the shape; on a
// mismatch getScoresWithCoverage falls back to the per-field sum instead of throwing.
type Postings = Map<number, Map<number, number>>;   // fieldId -> shortId -> tf
interface MiniInternals {
    _index: {
        get(term: string): Postings | undefined;
        atPrefix(prefix: string): Iterable<[string, Postings]>;
        fuzzyGet(term: string, maxDist: number): Map<string, [Postings, number]>;
        [Symbol.iterator](): Iterator<[string, Postings]>;
    };
    _fieldIds: Record<string, number>;
    _documentIds: Map<number, string>;
    _idToShortId: Map<string, number>;
    _documentCount: number;
    _nextId: number;
}
function popcount32(x: number): number {
    x = x - ((x >>> 1) & 0x55555555);
    x = (x & 0x33333333) + ((x >>> 2) & 0x33333333);
    return (Math.imul((x + (x >>> 4)) & 0x0f0f0f0f, 0x01010101) >>> 24);
}

function miniInternals(mini: unknown): MiniInternals | null {
    const m = mini as Partial<MiniInternals> | null;
    if (!m || !m._index || typeof m._index.get !== 'function'
        || typeof m._index.atPrefix !== 'function' || typeof m._index.fuzzyGet !== 'function'
        || !m._fieldIds || !(m._documentIds instanceof Map) || !(m._idToShortId instanceof Map)
        || typeof m._documentCount !== 'number' || typeof m._nextId !== 'number') return null;
    return m as MiniInternals;
}

// BM25F corpus state, keyed by MiniSearch's short doc id. Lengths (bm25f.ts UNITS) are built from the
// postings on first use, then maintained by add/remove. The row map is rebuilt after any mutation.
interface Bm25fState {
    len: Float64Array[];        // by fieldId, then short id
    lenSum: number[];           // by fieldId, over live docs
    rowOf: Int32Array;          // short id -> frame row; -2 = live but unplaced (tolerant-load ghost); -1 = dead
    rowsDirty: boolean;
}

// Lucene/Elasticsearch's default 33-word English stoplist.
export const ENGLISH_STOPWORDS = new Set<string>([
    'a', 'an', 'and', 'are', 'as', 'at', 'be', 'but', 'by', 'for', 'if', 'in',
    'into', 'is', 'it', 'no', 'not', 'of', 'on', 'or', 'such', 'that', 'the',
    'their', 'then', 'there', 'these', 'they', 'this', 'to', 'was', 'will', 'with',
]);

// Exceptions for depluralize: words where singular and plural would get different stems and never
// match, or where the stem collides with a name (alias -> "alia", lens -> "len").
// A Map, not an object literal: a raw token like "constructor" would hit Object.prototype.
const IRREGULAR_PLURALS = new Map<string, string>([
    // The -ses rule would give "analys", while the -is exclusion keeps "analysis".
    ['analyses', 'analysis'],
    ['theses', 'thesis'],          // otherwise "these", a stopword
    ['crises', 'crisis'],
    ['diagnoses', 'diagnosis'],    // noun reading chosen over "she diagnoses"
    ['prognoses', 'prognosis'],
    ['hypotheses', 'hypothesis'],
    ['parentheses', 'parenthesis'],
    ['syntheses', 'synthesis'],
    ['emphases', 'emphasis'],
    ['oases', 'oasis'],
    ['neuroses', 'neurosis'],
    ['psychoses', 'psychosis'],
    // "axes" and "bases" are left out on purpose: axe/axis and base/basis are both live words.
    ['lenses', 'lens'],            // otherwise "lense"
]);

// Singulars ending in s that the -s rule must not strip. Excluding all "-as" words instead would
// stop bananas and ideas from reducing.
const S_FINAL_SINGULARS = new Set<string>([
    'alias', 'bias', 'atlas', 'canvas', 'lens',
    'news', // "new" is a frequent unrelated word
]);

// Nouns in -ie, whose plural loses only the "s" (the -ies rule would give "movy").
const IE_NOUNS = new Set<string>([
    'movie', 'cookie', 'zombie', 'calorie', 'genie', 'pixie', 'sortie',
    'selfie', 'smoothie', 'hoodie', 'newbie', 'rookie', 'goalie', 'veggie',
    'birdie', 'foodie', 'freebie', 'indie', 'junkie', 'oldie', 'quickie',
    'talkie', 'townie', 'yuppie',
]);

// Plural -> singular, applied at index and query time. Not a full stemmer on purpose: Porter2
// tested worse. An odd stem ("series" -> "sery") is fine because both sides produce it.
export function depluralize(w: string): string {
    if (w.length <= 3) return w;
    const irregular = IRREGULAR_PLURALS.get(w);
    if (irregular !== undefined) return irregular;
    if (S_FINAL_SINGULARS.has(w)) return w;
    if (w.endsWith('ies') && w.length > 4) {
        const ie = w.slice(0, -1);                                            // movies -> movie
        if (IE_NOUNS.has(ie)) return ie;
        return w.slice(0, -3) + 'y';                                          // countries -> country
    }
    if (w.endsWith('sses')) return w.slice(0, -2);                            // classes -> class
    if ((w.endsWith('ches') || w.endsWith('shes') || w.endsWith('xes')
        || w.endsWith('zes') || w.endsWith('ses')) && w.length > 4) {
        return w.slice(0, -2);                                                // boxes->box, dishes->dish, aliases->alias
    }
    if (w.endsWith('s') && w.length > 3
        && !(w.endsWith('ss') || w.endsWith('us') || w.endsWith('is') || w.endsWith('os'))) {
        return w.slice(0, -1);                                                // cars -> car
    }
    return w;
}

// Name fields keep their stopwords: "Will", "The Saloon" and "By Yu" are names. MiniSearch passes the
// field name to processTerm only at index time.
const STOPWORD_EXEMPT_FIELDS = new Set(['title', 'aliases']);

// Strip Latin diacritics so "café" matches "cafe". Never fold CJK: NFD splits Hangul into jamo and
// turns ガ into カ, a different word. Letters without a decomposition (ł, ø, đ, ħ) stay as they are.
export function foldDiacritics(t: string): string {
    if (hasCjk(t)) return t;
    return t.normalize('NFD').replace(/\p{M}+/gu, '');
}

// Runs at index and query time, so the two can't drift; null drops the term. It replaces MiniSearch's
// default processor. At query time there is no fieldName, so stopwords drop; an all-stopword query
// goes through keepStopwordsProcessTerm instead, or the name-field stopwords could never be reached.
function processTerm(term: string, fieldName?: string): string | null {
    // Fold before the stopword check ("às" is a stopword too) and before depluralize, whose
    // tables are ASCII.
    const t = foldDiacritics(term.toLowerCase());
    if (ENGLISH_STOPWORDS.has(t)
        && !(fieldName !== undefined && STOPWORD_EXEMPT_FIELDS.has(fieldName))) {
        return null;
    }
    return depluralize(t);
}

// Query-side processing for synonyms.ts: alias tokens must land in the same term space, or lookups
// never fire. Stopwords drop, so one is never injected as a mate.
export function processQueryTerm(term: string): string | null {
    return processTerm(term);
}

// Used when the whole query is stopwords; fusion.ts titleMatchBoost has the same fallback. A query
// with any content word drops its stopwords as usual.
function keepStopwordsProcessTerm(term: string): string {
    // Must fold like processTerm, or it queries a different term space than the index.
    return depluralize(foldDiacritics(term.toLowerCase()));
}

// Tokenization is the shared seekTokenize (tokenize.ts): MiniSearch's default
// space/punct split + CJK dictionary segmentation. It is passed to MiniSearch
// as the `tokenize` option in fit() AND used to enumerate the DISTINCT
// processed query terms feeding the coverage denominator — the actual matching
// is still done by MiniSearch, through the same function, so they cannot
// drift. NOTE (corrected 2026-06-09 review): under the theoretical BOUND
// normalization the denominator does NOT cancel — that was only true of
// the old per-query max-division, where a constant-across-docs factor washed
// out. Dividing by the bound is dividing by a query-level constant the coverage
// factor is NOT part of, so 1/totalTerms scales the whole lexical channel
// against dense. Faithfulness to the indexed split IS load-bearing.

// Query tokens: everything the index emits except the letter→digit parts. Splitting the query too
// would let a note with "FY" and "27" beat one that says FY27, and send "gpt4" to every "gpt" note.
function tokenizeQuery(query: string, atoms?: string[][]): string[] {
    return seekTokenize(query, { alnum: false, atoms });
}

function distinctQueryTerms(query: string): Set<string> {
    const out = new Set<string>();
    for (const raw of tokenizeQuery(query)) {
        const t = processTerm(raw);
        if (t) out.add(t);
    }
    if (out.size > 0) return out;
    for (const raw of tokenizeQuery(query)) {
        out.add(keepStopwordsProcessTerm(raw));
    }
    return out;
}

// The query's processed terms in order, plus the coverage atoms each one satisfies (tokenize.ts
// `atoms`): "wi-fi setup" is three words to cover, and "wifi setup" covers them all. Stopword atoms
// drop out; a term whose every atom drops ("toBe") is its own atom.
function queryTerms(
    query: string,
    process: (raw: string) => string | null,
): { terms: string[]; atomsOf: Map<string, Set<string>> } {
    const terms: string[] = [];
    const atomsOf = new Map<string, Set<string>>();
    const rawAtoms: string[][] = [];
    const raws = tokenizeQuery(query, rawAtoms);
    for (let i = 0; i < raws.length; i++) {
        const term = process(raws[i]);
        if (!term) continue;
        terms.push(term);
        let set = atomsOf.get(term);
        if (!set) { set = new Set(); atomsOf.set(term, set); }
        const own = rawAtoms[i].map(process).filter((a): a is string => !!a);
        for (const a of own.length > 0 ? own : [term]) set.add(a);
    }
    return { terms, atomsOf };
}

// The distinct atoms the given source terms satisfy.
function coverageAtoms(sources: readonly string[], atomsOf: Map<string, Set<string>>): string[] {
    if (sources.length === 1) return [...(atomsOf.get(sources[0]) ?? sources)];
    const out = new Set<string>();
    for (const s of sources) for (const a of atomsOf.get(s) ?? [s]) out.add(a);
    return [...out];
}

// True when a non-empty query is all stopwords, which switches search, coverage and bound to keep them.
function isAllStopwordQuery(query: string): boolean {
    let sawToken = false;
    for (const raw of tokenizeQuery(query)) {
        sawToken = true;
        if (processTerm(raw) !== null) return false;
    }
    return sawToken;
}

export function extractNoteName(chunk: ChunkMeta): string {
    let t = chunk.title;
    if (t.includes(' > ')) t = t.split(' > ')[0];
    if (t.includes(' | ')) t = t.split(' | ')[0];
    return t.trim();
}

function extractAliasesText(chunk: ChunkMeta): string {
    const aliases = chunk.metadata?.aliases;
    if (Array.isArray(aliases) && aliases.length > 0) return aliases.join(' ');
    let t = chunk.title;
    if (t.includes(' > ')) t = t.split(' > ')[0];
    const parts = t.split(' | ');
    return parts.length > 1 ? parts.slice(1).join(' ') : '';
}

function extractTagsText(chunk: ChunkMeta): string {
    const tags = chunk.metadata?.tags;
    if (Array.isArray(tags)) return tags.join(' ');
    return '';
}

// The heading path as text ("H1 H2 H3"). Without this field, headings are invisible to BM25:
// extractNoteName strips the path from `title` and the chunker leaves the heading line out of content.
export function extractHeadingsText(chunk: ChunkMeta): string {
    return (chunk.heading_path ?? []).join(' ');
}

// Frontmatter keys whose values are junk for any search surface. Shared with chunker.ts
// buildDenseSuffix so the two can't disagree.
export const MACHINERY_KEYS = new Set([
    'icon', 'cssclasses', 'cssclass', 'position', 'banner', 'banner_y',
    'coordinates',   // the Maps view's location property
]);

// Keys left out of the properties field: machinery, plus keys with their own field or date filter.
// Everything else is in. Compared lowercased, for scalar and list values alike.
const PROPERTY_EXCLUDE_KEYS = new Set([
    'tags', 'aliases', 'alias', 'created', 'modified',
    ...MACHINERY_KEYS,
]);
// Anchored at both ends: a bare date is dropped, but "2026-06-29 Milan departure" must stay.
const PROPERTY_DATE_RE = /^\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?$/i;
const PROPERTY_NUM_RE = /^-?[\d., ]+$/;
const PROPERTY_BOOL_RE = /^(?:true|false)$/i;

// Property values as text for the `properties` field. Wikilinks become the target's basename
// (toDisplayForm): path folders and doubled names would inflate a boosted field. Values that are only
// a date, number or true/false are dropped; [key:value] filters still read those.
export function extractPropertiesText(chunk: ChunkMeta): string {
    const props = chunk.metadata?.properties;
    if (!props) return '';
    const vals: string[] = [];
    for (const [key, raw] of Object.entries(props)) {
        if (PROPERTY_EXCLUDE_KEYS.has(key.toLowerCase())) continue;
        const items = Array.isArray(raw) ? raw : [raw];
        for (const item of items) {
            const v = toDisplayForm(String(item).replace(/^["']|["']$/g, ''));
            if (!v || PROPERTY_DATE_RE.test(v) || PROPERTY_NUM_RE.test(v) || PROPERTY_BOOL_RE.test(v)) continue;
            vals.push(v);
        }
    }
    return vals.join(' ');
}

// One MiniSearch document per chunk; note-level fields (title, aliases, tags) repeat on each.
interface IndexedDoc {
    chunk_id: string;
    title: string;
    aliases: string;
    tags: string;
    content: string;
    // Set, and listed in `fields`, only when the matching setting is on.
    properties?: string;
    headings?: string;
}

export class MultiFieldBM25 {
    private mini: MiniSearch<IndexedDoc> | null = null;
    private idToIdx = new Map<string, number>();
    private chunkCount = 0;
    // Memo of termUpperBound under the default boosts. Cleared on every mutation.
    private termUpperBounds = new Map<string, number>();
    // The same for BM25F: params key -> term -> bound. Keyed by params value, so a weight override
    // never reads another set's bound.
    private bm25fUpperBounds = new Map<string, Map<string, number>>();
    // null until the first BM25F use after a fit or load.
    private bf: Bm25fState | null = null;
    private readonly bfScratch = new Bm25fScratch();
    private warnedBm25fInternals = false;
    // MiniSearch 'version_conflict' warnings so far. removeExact compares before and after.
    private removalMismatchCount = 0;
    // The field set the live index was built with; add() must build docs with the same one. The
    // caller rebuilds the whole index when these settings change.
    private withProps = false;
    private withHeadings = false;
    fieldBoosts: Record<string, number>;

    constructor(fieldBoosts?: Record<string, number>) {
        this.fieldBoosts = fieldBoosts ?? DEFAULT_FIELD_BOOSTS;
    }

    // opts change the index shape, so the caller's cache must key on them; no re-embedding is
    // needed. `bodies` maps chunk_id -> text; a missing id reads as ''.
    fit(chunks: ChunkMeta[], bodies: ReadonlyMap<string, string>, opts?: { searchableProperties?: boolean; headingsField?: boolean }): this {
        const { mini, docs } = this.prepareFit(chunks, bodies, opts);
        mini.addAll(docs);
        return this;
    }

    // fit() with a yield every `sliceSize` docs. Same output: addAll is a per-document loop. The index
    // is partial until this resolves, so assign it to a cache field only afterwards.
    async fitAsync(chunks: ChunkMeta[], bodies: ReadonlyMap<string, string>, opts: { searchableProperties?: boolean; headingsField?: boolean } | undefined, yieldFn: () => Promise<void>, sliceSize = 500): Promise<this> {
        const { mini, docs } = this.prepareFit(chunks, bodies, opts);
        for (let i = 0; i < docs.length; i += sliceSize) {
            mini.addAll(docs.slice(i, i + sliceSize));
            if (i + sliceSize < docs.length) await yieldFn();
        }
        return this;
    }

    private prepareFit(chunks: ChunkMeta[], bodies: ReadonlyMap<string, string>, opts?: { searchableProperties?: boolean; headingsField?: boolean }): { mini: MiniSearch<IndexedDoc>; docs: IndexedDoc[] } {
        this.withProps = opts?.searchableProperties === true;
        this.withHeadings = opts?.headingsField === true;
        this.mapChunkIds(chunks);
        const mini = new MiniSearch<IndexedDoc>(this.buildMiniOptions(this.withProps, this.withHeadings));
        this.mini = mini;
        this.clearBounds();
        this.bf = null;
        return { mini, docs: chunks.map(c => this.buildDoc(c, bodies.get(c.chunk_id) ?? '')) };
    }

    // Shared by fit(), add() and removeExact(), so all three build the same document for a chunk.
    private buildDoc(c: ChunkMeta, body: string): IndexedDoc {
        // link_terms = URLs and link targets that dense-clean removed from the body. Added to
        // `content` so `theverge.com` still finds a clipping that links it.
        const lt = c.link_terms;
        return {
            chunk_id: c.chunk_id,
            title: extractNoteName(c),
            aliases: extractAliasesText(c),
            tags: extractTagsText(c),
            content: lt ? (body ? `${body}\n${lt}` : lt) : body,
            ...(this.withProps && { properties: extractPropertiesText(c) }),
            ...(this.withHeadings && { headings: extractHeadingsText(c) }),
        };
    }

    // Would two metadata snapshots of the same chunk_id index to the same document? The id pins the
    // body but not note-level metadata or link_terms. Uses buildDoc's own extractors so it can't
    // drift. Fields that aren't indexed count too: a false "changed" costs only a remove+add.
    static docFieldsEqual(a: ChunkMeta, b: ChunkMeta): boolean {
        return extractNoteName(a) === extractNoteName(b)
            && extractAliasesText(a) === extractAliasesText(b)
            && extractTagsText(a) === extractTagsText(b)
            && (a.link_terms ?? '') === (b.link_terms ?? '')
            && extractPropertiesText(a) === extractPropertiesText(b)
            && extractHeadingsText(a) === extractHeadingsText(b);
    }

    // Shared by fit and load. A persisted index does not carry these options and MiniSearch does not
    // check them, so this and the search.ts stamp are the only guard against a mismatched analyzer.
    private buildMiniOptions(withProps: boolean, withHeadings: boolean): Options<IndexedDoc> {
        return {
            fields: [
                'title', 'aliases', 'tags', 'content',
                ...(withProps ? ['properties'] : []),
                ...(withHeadings ? ['headings'] : []),
            ],
            // Results are looked up by id, so storing fields would only cost memory.
            storeFields: [],
            idField: 'chunk_id',
            // Keep off: MiniSearch would run an unawaited vacuum inside discard(), outside the write
            // mutex. See vacuum().
            autoVacuum: false,
            // 'version_conflict' = a removed doc did not match what was indexed, one warning per
            // term. Counted for removeExact; the console output is capped.
            logger: (level: string, message: string, code?: string) => {
                if (code === 'version_conflict') {
                    this.removalMismatchCount++;
                    if (this.removalMismatchCount <= 3) console.warn(message);
                    return;
                }
                if (level === 'warn') console.warn(message);
                else if (level === 'error') console.error(message);
                else console.debug(message);
            },
            processTerm,
            // Wrapped so MiniSearch's (text, fieldName) call can't pass fieldName as seekTokenize's opts.
            tokenize: (text: string) => seekTokenize(text),
            searchOptions: {
                bm25: BM25_PARAMS,
                boost: this.fieldBoosts,
                // Off here and passed per search, so the settings need no refit.
                prefix: false,
                fuzzy: false,
                // A hard AND loses too much recall; see BM25_COVERAGE_POW for the soft one.
                combineWith: 'OR',
            },
        };
    }

    // chunk_id -> frame row. Built from the same ordered chunks on fit and load, so both score into
    // the same layout.
    private mapChunkIds(chunks: ChunkMeta[]): void {
        this.chunkCount = chunks.length;
        this.idToIdx.clear();
        for (let i = 0; i < chunks.length; i++) this.idToIdx.set(chunks[i].chunk_id, i);
    }

    // MiniSearch's own JSON form, postings only. The store and the synced artifact use toPacked().
    toJSON(): string {
        if (!this.mini) throw new Error('MultiFieldBM25.toJSON() before fit()');
        return JSON.stringify(this.mini);
    }

    // Load a toJSON() string instead of fitting. Valid only for the same corpus and analyzer.
    fromJSON(json: string, chunks: ChunkMeta[], opts?: { searchableProperties?: boolean; headingsField?: boolean }): this {
        this.withProps = opts?.searchableProperties === true;
        this.withHeadings = opts?.headingsField === true;
        this.mapChunkIds(chunks);
        this.mini = MiniSearch.loadJSON<IndexedDoc>(json, this.buildMiniOptions(this.withProps, this.withHeadings));
        this.clearBounds();
        this.bf = null;
        return this;
    }

    // The compact snapshot (bm25-codec.ts) that the store and the synced artifact persist. Null when
    // MiniSearch's internals don't have the expected shape.
    toPacked(): PackedBm25 | null {
        return this.mini ? encodeMini(this.mini) : null;
    }

    // Load a packed snapshot. Postings stay packed until a query touches them, and the BM25F lengths
    // come with it. The caller must check the analyzer stamp first. Throws on an unusable record.
    fromPacked(p: PackedBm25, chunks: ChunkMeta[], opts?: { searchableProperties?: boolean; headingsField?: boolean }): this {
        this.withProps = opts?.searchableProperties === true;
        this.withHeadings = opts?.headingsField === true;
        const mini = new MiniSearch<IndexedDoc>(this.buildMiniOptions(this.withProps, this.withHeadings));
        decodeInto(mini, p);
        this.mapChunkIds(chunks);
        this.mini = mini;
        this.clearBounds();
        const cap = p.nextId, len: Float64Array[] = [], lenSum: number[] = [];
        for (let f = 0; f * cap < p.tokenLength.length; f++) {
            const L = Float64Array.from(p.tokenLength.subarray(f * cap, (f + 1) * cap));
            let sum = 0;
            for (let i = 0; i < cap; i++) sum += L[i];
            len.push(L);
            lenSum.push(sum);
        }
        this.bf = cap > 0 ? { len, lenSum, rowOf: new Int32Array(0), rowsDirty: true } : null;
        return this;
    }

    // Raw scores by chunk position. Each override replaces only its own key of the index defaults.
    getScores(
        query: string,
        opts?: SearchOverrides,
    ): Float64Array {
        return this.getScoresWithCoverage(query, opts).scores;
    }

    // Theoretical upper bound on the query's score: the sum of UB(t) over its term occurrences, where
    // UB(t) is the best single-term score in the live index. It does not depend on the candidates, so
    // it is a stable normalizer. For a one-term query it equals the best score.
    //
    // Do not multiply by the term count: getScoresWithCoverage divides MiniSearch's `quality` factor
    // back out, so stored scores are already a plain sum over terms.
    //
    // UB models exact matches. Fuzzy and prefix matches use their own IDF and can exceed the bound
    // (fusion clips at 1). When the bound is 0, fusion falls back to the empirical max.
    //
    // With `fuzzy`, an unindexed term is bounded by its best fuzzy match, weighted as the scorer does.
    // Otherwise in "fy27 plannign" every doc with fy27 and "planning" would overshoot, clip to 1 and
    // tie.
    getQueryBound(
        query: string,
        boosts?: Record<string, number>,
        bm25f?: Bm25fParams,
        fuzzy?: SearchOverrides['fuzzy'],
        prefix?: SearchOverrides['prefix'],
    ): number {
        return this.queryBoundAndTerms(query, boosts, bm25f, fuzzy, prefix).bound;
    }

    // Best score a longer indexed term can give terms[i] through the scorer's prefix
    // derivation; 0 when the prefix spec does not fire or nothing extends the term.
    private prefixUpperBound(
        m: MiniInternals,
        prefix: SearchOverrides['prefix'],
        term: string, i: number, terms: string[],
        ubOf: (t: string) => number,
    ): number {
        const px = typeof prefix === 'function' ? prefix(term, i, terms) : prefix === true;
        if (!px) return 0;
        let best = 0;
        for (const [t] of m._index.atPrefix(term)) {
            const dist = t.length - term.length;
            if (!dist) continue;
            const u = MS_PREFIX_WEIGHT * t.length / (t.length + 0.3 * dist) * ubOf(t);
            if (u > best) best = u;
        }
        return best;
    }

    // One pass for the bound AND the coverage denominator, so the two can never
    // disagree about which query terms are matchable: `matchable` = the coverage atoms
    // (queryTerms) of every term with a positive (exact, prefix- or fuzzy-reached) UB.
    private queryBoundAndTerms(
        query: string,
        boosts: Record<string, number> | undefined,
        bm25f: Bm25fParams | undefined,
        fuzzy: SearchOverrides['fuzzy'],
        prefix?: SearchOverrides['prefix'],
    ): { bound: number; matchable: Set<string>; atomsOf: Map<string, Set<string>> } {
        const matchable = new Set<string>();
        if (!this.mini || !query.trim()) return { bound: 0, matchable, atomsOf: new Map() };
        const fieldBoosts = boosts ?? this.fieldBoosts;
        // An all-stopword query is searched with its stopwords kept, so bound it the same way.
        const allStopword = isAllStopwordQuery(query);
        const { terms, atomsOf } = queryTerms(query, allStopword ? keepStopwordsProcessTerm : processTerm);
        const ubOf = (t: string): number => bm25f
            ? this.bm25fUpperBound(t, bm25f)
            : this.termUpperBound(t, fieldBoosts, allStopword);
        const m = (fuzzy || prefix) && !allStopword ? miniInternals(this.mini) : null;
        let perTermSum = 0;
        let halfTyped = false, settled = false;
        for (let i = 0; i < terms.length; i++) {
            const term = terms[i];
            let ub = ubOf(term);
            // A half-typed last word is bounded by its best extension and holds a coverage slot.
            // Otherwise "roadmap concep" scores a roadmap-only note a full 1.0. Its fuzzy
            // neighbours stay out: the extensions are the match.
            const prefixUb = ub <= 0 && m ? this.prefixUpperBound(m, prefix, term, i, terms, ubOf) : 0;
            if (prefixUb > 0) {
                ub = prefixUb;
                halfTyped = true;
            } else if (ub > 0) {
                settled = true;
            } else if (m) {
                const maxDist = fuzzyMaxDist(fuzzy, term, i, terms);
                if (maxDist) {
                    for (const [t, [, dist]] of m._index.fuzzyGet(term, maxDist)) {
                        if (!dist) continue;
                        const w = MS_FUZZY_WEIGHT * t.length / (t.length + dist);
                        const u = w * ubOf(t);
                        if (u > ub) ub = u;
                    }
                }
                if (ub > 0) settled = true;
            }
            if (ub <= 0) continue;            // no doc can match it
            perTermSum += ub;                 // per-occurrence (mirrors the OR sum)
            for (const a of atomsOf.get(term)!) matchable.add(a);
        }
        // Nothing but a half-typed word: no finished word anchors the scale, so keep
        // the /max fallback (fusion.ts theoreticalNormBm25) the lone typeahead always had.
        const bound = halfTyped && !settled ? 0 : perTermSum;
        return { bound, matchable, atomsOf };
    }

    // UB(t) for the per-field sum, from MiniSearch's own scorer: a one-term exact search, where its
    // `quality` factor is 1. A fresh search skips discarded docs, so no vacuum is needed. Memoized
    // only under the default boosts. 0 for an unindexed term.
    private termUpperBound(term: string, boosts: Record<string, number>, keepStop: boolean): number {
        const mini = this.mini;
        if (!mini) return 0;
        const useCache = boosts === this.fieldBoosts;
        const key = keepStop ? ` ${term}` : term;
        if (useCache) {
            const hit = this.termUpperBounds.get(key);
            if (hit !== undefined) return hit;
        }
        let mx = 0;
        const results = mini.search(term, {
            boost: boosts,
            fuzzy: false,
            prefix: false,
            tokenize: (t: string) => [t],     // already one processed token
            ...(keepStop ? { processTerm: keepStopwordsProcessTerm } : {}),
        });
        for (const r of results) if (r.score > mx) mx = r.score;
        if (useCache) this.termUpperBounds.set(key, mx);
        return mx;
    }

    private clearBounds(): void {
        this.termUpperBounds.clear();
        this.bm25fUpperBounds.clear();
    }

    // -- BM25F (bm25f.ts) --
    // Scored here over MiniSearch's postings, so the persisted index, the analyzer and add/remove are
    // the same for both models.

    // UB(t) under BM25F, for the exact term over the live index. 0 for an unindexed term. Public for
    // the parity test.
    bm25fUpperBound(term: string, p: Bm25fParams = BM25F_PARAMS): number {
        const m = miniInternals(this.mini);
        if (!m) return 0;
        const pk = bm25fParamsKey(p);
        let memo = this.bm25fUpperBounds.get(pk);
        if (!memo) {
            if (this.bm25fUpperBounds.size >= 8) {   // drop the oldest param set
                this.bm25fUpperBounds.delete(this.bm25fUpperBounds.keys().next().value as string);
            }
            memo = new Map();
            this.bm25fUpperBounds.set(pk, memo);
        }
        const hit = memo.get(term);
        if (hit !== undefined) return hit;
        let mx = 0;
        const data = m._index.get(term);
        if (data) {
            const st = this.bm25fState(m);
            const n = bm25fScoreTerm(data, this.bm25fFieldStats(m, st, p), st.rowOf,
                m._documentCount, p.k1, p.d, this.bfScratch);
            const sc = this.bfScratch.score;
            for (let i = 0; i < n; i++) if (sc[i] > mx) mx = sc[i];
        }
        memo.set(term, mx);
        return mx;
    }

    // Per-row scores for one processed term. Parity test only.
    bm25fTermScores(term: string, p: Bm25fParams = BM25F_PARAMS): Float64Array {
        const out = new Float64Array(this.chunkCount);
        const m = miniInternals(this.mini);
        const data = m?._index.get(term);
        if (!m || !data) return out;
        const st = this.bm25fState(m);
        const n = bm25fScoreTerm(data, this.bm25fFieldStats(m, st, p), st.rowOf,
            m._documentCount, p.k1, p.d, this.bfScratch);
        const { touched, score } = this.bfScratch;
        for (let i = 0; i < n; i++) {
            const row = st.rowOf[touched[i]];
            if (row >= 0) out[row] = score[i];
        }
        return out;
    }

    // Corpus statistics the BM25F scorer reads. Parity test and diagnostics.
    bm25fStats(): { n: number; avgLen: Record<string, number>; lenOf(row: number, field: string): number } | null {
        const m = miniInternals(this.mini);
        if (!m) return null;
        const st = this.bm25fState(m);
        const n = m._documentCount;
        const avgLen: Record<string, number> = {};
        for (const [field, fid] of Object.entries(m._fieldIds)) avgLen[field] = n > 0 ? st.lenSum[fid] / n : 0;
        const sidOfRow = new Map<number, number>();
        for (let sid = 0; sid < st.rowOf.length; sid++) if (st.rowOf[sid] >= 0) sidOfRow.set(st.rowOf[sid], sid);
        return {
            n, avgLen,
            lenOf: (row, field) => {
                const sid = sidOfRow.get(row);
                const fid = m._fieldIds[field];
                return sid === undefined || fid === undefined ? 0 : st.len[fid][sid];
            },
        };
    }

    // Build the BM25F state now, where the caller already pays for a fit or load, instead of on the
    // first query.
    warmBm25f(): void {
        const m = miniInternals(this.mini);
        if (m) this.bm25fState(m);
    }

    private bm25fState(m: MiniInternals): Bm25fState {
        let st = this.bf;
        if (!st) {
            st = this.buildBm25fLengths(m);
            this.bf = st;
        }
        if (st.rowsDirty) this.rebuildBm25fRows(m, st);
        this.bfScratch.ensure(m._nextId);   // every kernel caller goes through here
        return st;
    }

    // Field lengths summed from the postings' tf, so a loaded index needs no bodies. O(total postings):
    // once per fit or load, never per delta.
    private buildBm25fLengths(m: MiniInternals): Bm25fState {
        const nf = Object.keys(m._fieldIds).length;
        const cap = m._nextId;
        const alive = new Uint8Array(cap);
        for (const sid of m._documentIds.keys()) if (sid < cap) alive[sid] = 1;
        const len: Float64Array[] = [];
        const lenSum: number[] = [];
        for (let f = 0; f < nf; f++) { len.push(new Float64Array(cap)); lenSum.push(0); }
        for (const [, data] of m._index) {
            for (const [fid, docs] of data) {
                const L = len[fid];
                if (!L) continue;
                let s = 0;
                for (const [sid, tf] of docs) {
                    if (alive[sid] !== 1) continue;
                    L[sid] += tf;
                    s += tf;
                }
                lenSum[fid] += s;
            }
        }
        return { len, lenSum, rowOf: new Int32Array(0), rowsDirty: true };
    }

    private rebuildBm25fRows(m: MiniInternals, st: Bm25fState): void {
        const cap = m._nextId;
        const rowOf = st.rowOf.length >= cap ? st.rowOf : new Int32Array(Math.max(cap, Math.ceil(st.rowOf.length * 1.5)));
        rowOf.fill(-1);
        for (const [sid, ext] of m._documentIds) {
            const row = this.idToIdx.get(ext);
            rowOf[sid] = row === undefined ? -2 : row;
        }
        st.rowOf = rowOf;
        st.rowsDirty = false;
    }

    private bm25fFieldStats(m: MiniInternals, st: Bm25fState, p: Bm25fParams): Array<Bm25fFieldStats | undefined> {
        const n = m._documentCount;
        const out: Array<Bm25fFieldStats | undefined> = [];
        for (const [field, fid] of Object.entries(m._fieldIds)) {
            const avg = n > 0 ? st.lenSum[fid] / n : 0;
            out[fid] = {
                weight: bm25fFieldWeight(p, field),
                b: bm25fFieldB(p, field),
                avg: avg || 1,                   // an all-empty field has avg 0
                len: st.len[fid],
            };
        }
        return out;
    }

    // Incremental length upkeep, once the state exists. Call BEFORE the doc leaves MiniSearch, while
    // its short id is still mapped.
    private bm25fForget(id: string): void {
        const st = this.bf;
        if (!st) return;
        st.rowsDirty = true;
        const m = miniInternals(this.mini);
        const sid = m?._idToShortId.get(id);
        if (sid === undefined) return;
        for (let f = 0; f < st.len.length; f++) {
            const L = st.len[f];
            if (sid < L.length) {
                st.lenSum[f] -= L[sid];
                L[sid] = 0;
            }
        }
    }

    // Call AFTER mini.add(doc). Must count tokens exactly as MiniSearch's add() does: tokenize, then
    // processTerm(term, field), truthy only.
    private bm25fLearn(id: string, doc: IndexedDoc): void {
        const st = this.bf;
        if (!st) return;
        st.rowsDirty = true;
        const m = miniInternals(this.mini);
        const sid = m?._idToShortId.get(id);
        if (!m || sid === undefined) return;
        for (let f = 0; f < st.len.length; f++) {
            if (st.len[f].length <= sid) {
                const grown = new Float64Array(Math.max(sid + 1, Math.ceil(st.len[f].length * 1.5), 64));
                grown.set(st.len[f]);
                st.len[f] = grown;
            }
        }
        for (const [field, fid] of Object.entries(m._fieldIds)) {
            const v = (doc as unknown as Record<string, unknown>)[field];
            if (v == null || !st.len[fid]) continue;
            let count = 0;
            for (const tok of seekTokenize(String(v))) if (processTerm(tok, field)) count++;
            st.len[fid][sid] = count;
            st.lenSum[fid] += count;
        }
    }

    // The BM25F query loop. Derives terms exactly as MiniSearch's executeQuery does (same tokenizer,
    // predicates, weights, and prefix taking precedence over fuzzy), but scores each with the BM25F
    // kernel. A derived term adds weight * its own score and fills its source term's coverage slot. No
    // `quality` factor is applied, so there is none to divide out.
    private scoreBm25f(
        query: string,
        p: Bm25fParams,
        m: MiniInternals,
        q: {
            processTerm: (raw: string) => string | string[] | null;
            fuzzy: SearchOverrides['fuzzy'];
            prefix: SearchOverrides['prefix'];
            m2s: Map<string, string[]> | undefined;
            atomsOf: Map<string, Set<string>>;
            synWeight: number;
            totalTerms: number;
        },
        scores: Float64Array,
        coverage: Float64Array,
    ): void {
        const st = this.bm25fState(m);
        const fields = this.bm25fFieldStats(m, st, p);
        const scratch = this.bfScratch;
        const nDocs = m._documentCount;
        const rowOf = st.rowOf;

        const terms: string[] = [];
        for (const raw of tokenizeQuery(query)) {
            const t = q.processTerm(raw);
            if (Array.isArray(t)) { for (const x of t) if (x) terms.push(x); }
            else if (t) terms.push(t);
        }

        // Coverage slots: one per distinct ATOM of the source terms. ≤32 ride a per-row bitmask
        // (the common case by far); any beyond spill to a per-row Set.
        const slotOf = new Map<string, number>();
        const slot = (src: string): number => {
            let s = slotOf.get(src);
            if (s === undefined) { s = slotOf.size; slotOf.set(src, s); }
            return s;
        };
        const mask = new Uint32Array(this.chunkCount);
        const overflow = new Map<number, Set<number>>();
        const hitRows: number[] = [];

        const apply = (data: Postings | undefined, weight: number, slots: number[]): void => {
            if (!data) return;
            const n = bm25fScoreTerm(data, fields, rowOf, nDocs, p.k1, p.d, scratch);
            const { touched, score } = scratch;
            for (let i = 0; i < n; i++) {
                const s = score[i];
                if (!(s > 0)) continue;
                const row = rowOf[touched[i]];
                if (row < 0) continue;            // ghost: counts in N and df, has no frame row
                if (scores[row] === 0) hitRows.push(row);
                scores[row] += weight * s;
                for (const sl of slots) {
                    if (sl < 32) mask[row] |= 1 << sl;
                    else {
                        let set = overflow.get(row);
                        if (!set) { set = new Set(); overflow.set(row, set); }
                        set.add(sl);
                    }
                }
            }
        };

        for (let i = 0; i < terms.length; i++) {
            const term = terms[i];
            // As MiniSearch 7.2.0's termToQuerySpec.
            const px = typeof q.prefix === 'function' ? q.prefix(term, i, terms) : q.prefix === true;
            const termBoost = q.m2s?.has(term) ? q.synWeight : 1;
            const atoms = coverageAtoms(q.m2s?.get(term) ?? [term], q.atomsOf);
            const slots = atoms.map(slot);

            apply(m._index.get(term), termBoost, slots);
            // As MiniSearch 7.2.0's executeQuerySpec.
            let fuzzyMatches: Map<string, [Postings, number]> | undefined;
            const maxDist = fuzzyMaxDist(q.fuzzy, term, i, terms);
            if (maxDist) fuzzyMatches = m._index.fuzzyGet(term, maxDist);
            if (px) {
                for (const [t, data] of m._index.atPrefix(term)) {
                    const dist = t.length - term.length;
                    if (!dist) continue;                 // the exact term, scored above
                    fuzzyMatches?.delete(t);             // prefix takes precedence
                    apply(data, termBoost * MS_PREFIX_WEIGHT * t.length / (t.length + 0.3 * dist), slots);
                }
            }
            if (fuzzyMatches) {
                for (const [t, [data, dist]] of fuzzyMatches) {
                    if (!dist) continue;
                    // "copilot" (from co-pilot) fuzzy-reaches "pilot", which is one of its own
                    // parts: that note has the part, not the whole word.
                    const hit = atoms.length > 1 && atoms.includes(t) ? [slot(t)] : slots;
                    apply(data, termBoost * MS_FUZZY_WEIGHT * t.length / (t.length + dist), hit);
                }
            }
        }

        // Matched / matchable atoms. A fuzzy-matched OOV term can push it past 1, hence the clamp.
        const total = q.totalTerms;
        for (const row of hitRows) {
            let cnt = popcount32(mask[row]);
            const extra = overflow.get(row);
            if (extra) cnt += extra.size;
            coverage[row] = total > 1 ? Math.min(1, cnt / total) : 1;
        }
    }

    // True when the processed `term` has postings. The title gate treats only unindexed tokens as
    // typos, so this returns true when internals are unavailable: never fuzz a real word.
    hasIndexedTerm(term: string): boolean {
        const m = miniInternals(this.mini);
        return m ? m._index.get(term) !== undefined : true;
    }

    // Share of docs containing `term` in any one field (the largest over fields), for the synonym df
    // ceiling (synonyms.ts). 0 when internals are unavailable, which disables that guard.
    termDocFraction(term: string): number {
        const mini = this.mini as unknown as {
            _index?: { get(term: string): Map<number, Map<number, number>> | undefined };
            _documentCount?: number;
        } | null;
        const index = mini?._index;
        const n = mini?._documentCount;
        if (!index || typeof index.get !== 'function' || typeof n !== 'number' || n <= 0) return 0;
        const fieldsData = index.get(term);
        if (!fieldsData) return 0;
        let maxDf = 0;
        for (const docs of fieldsData.values()) {
            if (docs.size > maxDf) maxDf = docs.size;
        }
        return maxDf / n;
    }

    // Raw scores, per-doc coverage in [0,1] and the query's bound, from one pass. Coverage = the share
    // of distinct matchable query terms the doc matched, with derived matches credited to their source
    // term. Multiply it into the raw score before normalizing. It is 1 for every match of a
    // single-term query.
    getScoresWithCoverage(
        query: string,
        opts?: SearchOverrides,
    ): { scores: Float64Array; coverage: Float64Array; bound: number } {
        const scores = new Float64Array(this.chunkCount);
        const coverage = new Float64Array(this.chunkCount);
        if (!this.mini || !query.trim()) return { scores, coverage, bound: 0 };
        const bfParams = opts?.bm25f;
        const bfMini = bfParams ? miniInternals(this.mini) : null;
        if (bfParams && !bfMini && !this.warnedBm25fInternals) {
            this.warnedBm25fInternals = true;
            console.warn('[seek] BM25F: MiniSearch internals unavailable; using the per-field BM25 path');
        }
        const bm25f = bfMini ? bfParams : undefined;
        // Denominator = distinct matchable terms. A term no doc can match would cap every doc's
        // coverage, so it is excluded.
        const { bound, matchable, atomsOf } = this.queryBoundAndTerms(query, opts?.boosts, bm25f, opts?.fuzzy, opts?.prefix);
        const totalTerms = matchable.size;

        // ---- synonym expansion ----
        // processTerm may return several terms, and MiniSearch then treats each mate as its own query
        // term. The result loop below credits mates back to their source; otherwise a mate would fill
        // the coverage slot of an unmatched real term.
        //   - Mates are emitted BEFORE their source, so the last query token keeps the last index and
        //     PREFIX_LAST_TOKEN can't fire on a mate.
        //   - A mate already in the query is not injected: it would score twice against a bound that
        //     counts it once.
        //   - Mates match exactly and score at the dictionary discount (boostTerm).
        // Mates are not in the bound; fusion clips at 1.
        const allStopword = isAllStopwordQuery(query);
        const synMap = opts?.synonyms?.map;
        const synWeight = opts?.synonyms?.weight ?? 1;
        // Already resolved by the caller. They share the m2s map (mate -> source terms) with the
        // per-token mates.
        const phraseMates = opts?.synonyms?.phraseMates;
        let mateToSource: Map<string, string[]> | undefined;
        let synProcessTerm: ((term: string) => string | string[] | null) | undefined;
        if ((synMap && synMap.size > 0) || (phraseMates && phraseMates.length > 0)) {
            const original = distinctQueryTerms(query);
            const baseProcess = allStopword ? keepStopwordsProcessTerm : processTerm;
            const m2s = new Map<string, string[]>();
            const pending = [...(phraseMates ?? [])];
            synProcessTerm = (raw: string) => {
                const t = baseProcess(raw);
                if (t === null) return null;
                const out: string[] = [];
                // Flush the phrase mates with the first surviving term, never after the last one.
                while (pending.length > 0) {
                    const p = pending.shift()!;
                    if (original.has(p.mate) || m2s.has(p.mate)) continue;
                    m2s.set(p.mate, p.sources);
                    out.push(p.mate);
                }
                const mates = synMap?.get(t);
                if (mates) {
                    for (const mate of mates) {
                        if (original.has(mate) || m2s.has(mate)) continue;
                        m2s.set(mate, [t]);
                        out.push(mate);
                    }
                }
                if (out.length === 0) return t;
                out.push(t);
                return out;
            };
            mateToSource = m2s;
        }
        const m2s = mateToSource;
        // Mates must not fuzzy-expand. The caller's setting can itself be a predicate: call it, never
        // return it, because a function is truthy and would turn fuzzy on for the terms it excludes.
        const baseFuzzy = opts?.fuzzy;
        const fuzzyOverride = m2s && baseFuzzy
            ? (term: string, i: number, terms: string[]) =>
                m2s.has(term) ? false
                : typeof baseFuzzy === 'function' ? baseFuzzy(term, i, terms)
                : baseFuzzy
            : baseFuzzy;

        if (bm25f && bfMini) {
            this.scoreBm25f(query, bm25f, bfMini, {
                processTerm: synProcessTerm ?? (allStopword ? keepStopwordsProcessTerm : processTerm),
                fuzzy: fuzzyOverride,
                prefix: opts?.prefix,
                m2s,
                atomsOf,
                synWeight,
                totalTerms,
            }, scores, coverage);
            return { scores, coverage, bound };
        }

        const results = this.mini.search(query, {
            tokenize: (q: string) => tokenizeQuery(q),
            ...(opts?.boosts && { boost: opts.boosts }),
            ...(fuzzyOverride !== undefined && { fuzzy: fuzzyOverride }),
            ...(opts?.prefix !== undefined && { prefix: opts.prefix }),
            // An all-stopword query ("the who") would otherwise have no terms left, although the
            // name fields index them. synProcessTerm has the same fallback built in.
            ...(synProcessTerm
                ? { processTerm: synProcessTerm }
                : (allStopword && { processTerm: keepStopwordsProcessTerm })),
            ...(m2s && { boostTerm: (term: string) => (m2s.has(term) ? synWeight : 1) }),
        });
        for (const r of results) {
            const idx = this.idToIdx.get(String(r.id));
            if (idx === undefined) continue;
            // MiniSearch multiplies each score by `quality` = |queryTerms|. Divide it out to get the
            // plain sum over terms: coverage already rewards matching more terms, and must do so once.
            const nativeQ = r.queryTerms.length || 1;
            scores[idx] = r.score / nativeQ;
            // A synonym mate fills its source terms' slots, not a new one; a phrase mate fills every
            // phrase token's. A joined spelling that only fuzzy-reached its own parts credits those
            // parts, as in scoreBm25f. MiniSearch doesn't say which term reached which word, so any
            // other matched word gives the joined spelling full credit.
            const srcs = new Set<string>();
            const onlyAtoms = r.terms.every(t => matchable.has(t));
            for (const qt of r.queryTerms) {
                const atoms = coverageAtoms(m2s?.get(qt) ?? [qt], atomsOf);
                const partial = onlyAtoms && !m2s?.has(qt) && atoms.length > 1;
                for (const a of partial ? atoms.filter(x => r.terms.includes(x)) : atoms) srcs.add(a);
            }
            coverage[idx] = totalTerms > 1 ? Math.min(1, srcs.size / totalTerms) : 1;
        }
        return { scores, coverage, bound };
    }

    // -- Incremental maintenance --
    // add/remove keep one index alive across a delta. search.ts updates its row-aligned arrays in
    // lockstep: idToIdx[id] MUST equal the frame row. add() alone assigns rows (row = chunkCount) and
    // the caller mirrors it; a drift detector in search.ts falls back to a full rebuild. Scores differ
    // from a fresh fit by about 1e-9 (running mean of field lengths).

    // Append one chunk and return its row. The caller must first remove any live chunk with this id.
    //
    // Ghost guard: a loaded snapshot can hold postings for an id the live frame has already dropped,
    // and re-adding the same content gives the same id. Discard that ghost, or mini.add() throws and
    // forces a full refit. Only ids absent from idToIdx qualify: a LIVE duplicate breaks the contract
    // and must still throw.
    add(chunk: ChunkMeta, body: string): number {
        if (!this.mini) throw new Error('MultiFieldBM25.add() before fit()');
        const row = this.chunkCount;
        if (!this.idToIdx.has(chunk.chunk_id) && this.mini.has(chunk.chunk_id)) {
            this.bm25fForget(chunk.chunk_id);
            this.mini.discard(chunk.chunk_id);
        }
        const doc = this.buildDoc(chunk, body);
        this.mini.add(doc);
        this.bm25fLearn(chunk.chunk_id, doc);
        this.clearBounds();
        this.idToIdx.set(chunk.chunk_id, row);
        this.chunkCount = row + 1;
        return row;
    }

    // Rows of chunks the live frame has but a loaded snapshot predates (search.ts loadBm25).
    // fillMissing indexes one. The load already mapped their rows, so unlike add() it assigns none.
    missingRows(): number[] {
        const out: number[] = [];
        for (const [id, row] of this.idToIdx) if (!this.mini?.has(id)) out.push(row);
        return out;
    }
    fillMissing(chunk: ChunkMeta, body: string): void {
        if (!this.mini || !this.idToIdx.has(chunk.chunk_id) || this.mini.has(chunk.chunk_id)) return;
        const doc = this.buildDoc(chunk, body);
        this.mini.add(doc);
        this.bm25fLearn(chunk.chunk_id, doc);
        this.clearBounds();
    }

    // Tombstone a chunk: discard() hides it from results, but its postings stay until vacuum(). The row
    // stays as a hole, so row numbers shared with the frame never shift. No-op for an id that isn't live.
    remove(id: string): void {
        if (!this.mini || !this.idToIdx.has(id)) return;
        this.idToIdx.delete(id);
        this.bm25fForget(id);
        try { this.mini.discard(id); } catch { /* absent from a loaded snapshot that predates this chunk: already gone */ }
        this.clearBounds();
    }

    // Remove a chunk's postings at once by re-tokenizing its original document. A discard() tombstone
    // instead inflates the document frequency of its terms, enough to turn an IDF negative. `chunk` must be
    // the metadata as last committed and `body` the stored text of that id.
    //
    //   'removed'  = clean.
    //   'mismatch' = the rebuilt doc differed from the indexed one. Postings may remain and field
    //                lengths may have drifted, so the caller must drop the patch and refit.
    //   'noop'     = not live, or missing from a loaded snapshot that predates the chunk.
    removeExact(chunk: ChunkMeta, body: string): 'removed' | 'mismatch' | 'noop' {
        const id = chunk.chunk_id;
        if (!this.mini || !this.idToIdx.has(id)) return 'noop';
        this.idToIdx.delete(id);
        this.clearBounds();
        // Check explicitly, not by catching: a throw later in remove() happens mid-mutation, and
        // calling that a 'noop' would commit a half-removed index.
        if (!this.mini.has(id)) {
            if (this.bf) this.bf.rowsDirty = true;   // the row left idToIdx all the same
            return 'noop';
        }
        this.bm25fForget(id);
        const before = this.removalMismatchCount;
        try {
            this.mini.remove(this.buildDoc(chunk, body));
        } catch (e) {
            console.warn('[seek] removeExact threw mid-removal — postings may be partially mutated', e);
            return 'mismatch';
        }
        return this.removalMismatchCount === before ? 'removed' : 'mismatch';
    }

    // Tests only; do not call it in production (search.ts reconcileGhostDirt refits instead). It holds a
    // live tree iterator across timer yields, so any concurrent add, remove or search can break it, and a
    // rejected vacuum makes every later one on that instance fail too.
    async vacuum(): Promise<void> {
        if (!this.mini) return;
        await this.mini.vacuum();
        this.clearBounds();
    }

    // For the drift detector. size = rows including tombstones; liveCount = live rows; rowOf = a live
    // id's row.
    get size(): number { return this.chunkCount; }
    get liveCount(): number { return this.idToIdx.size; }
    rowOf(id: string): number | undefined { return this.idToIdx.get(id); }

    // Pending tombstones (MiniSearch _dirtCount); 0 if internals are unavailable.
    get dirtCount(): number {
        const mini = this.mini as unknown as { _dirtCount?: number } | null;
        return typeof mini?._dirtCount === 'number' ? mini._dirtCount : 0;
    }
}
