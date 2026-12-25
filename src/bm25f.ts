// BM25F lexical scoring (Robertson, Zaragoza & Taylor, CIKM 2004). MiniSearch scores each field as its
// own BM25 and sums them, so a term in title, body and properties is counted three times, and the
// title's own IDF swamps the bound. BM25F merges the weighted, length-normalized term frequencies
// first, then saturates once against one document-level IDF:
//
//     t̃f(t,d) = Σ_f w_f · tf_f(t,d) / (1 − b_f + b_f · len_f(d) / avg_f)
//     s(t,d)  = idf(t) · (δ + (k1+1) · t̃f / (k1 + t̃f))          (only where t̃f > 0)
//     idf(t)  = ln(1 + (N − df + 0.5) / (df + 0.5)),  df = docs with t in ANY field
//
// A term's ceiling is idf·(k1+1+δ) whichever fields it hits; the weights set how fast a note gets
// there. A low k1 flattens the weights, hence k1 = 5.
//
// Units (pinned by tests/bm25f-parity.test.ts):
//   - A document is one CHUNK. N = live chunks, df = live chunks with the term in any field.
//   - len_f(d) = PROCESSED tokens in the field, duplicates counted. NOT MiniSearch's `_fieldLength`,
//     which counts unique raw tokens. avg_f = Σ_d len_f(d) / N, empty fields counting 0.
//   - δ applies once per term, not per field.
//
// Pure arithmetic only: bm25.ts reads the MiniSearch internals and expands the query.

// Relative to content = 1. A field missing here weighs 1. A field the index doesn't carry has no
// postings and is inert.
export const BM25F_FIELD_WEIGHTS: Readonly<Record<string, number>> = Object.freeze({
    title: 10,
    aliases: 6,
    tags: 1,
    content: 1,
    properties: 4,
    headings: 1,
});

export interface Bm25fParams {
    k1: number;
    // Length normalization: one value, or per field (`bDefault` for a field not listed).
    b: number | Readonly<Record<string, number>>;
    bDefault?: number;
    // BM25+ lower-bound delta.
    d: number;
    weights: Readonly<Record<string, number>>;
}

// The default model.
export const BM25F_PARAMS: Readonly<Bm25fParams> = Object.freeze({
    k1: 5,
    b: 0.75,
    d: 0.5,
    weights: BM25F_FIELD_WEIGHTS,
});

// ---- Per-query knobs (seek:search overrides) ----
// Tags and headings follow `body`. Query-time only: the index never sees them.
export interface Bm25fKnobs {
    title: number;
    aliases: number;
    properties: number;
    body: number;
    k1: number;
}
export const BM25F_KNOB_DEFAULTS: Readonly<Bm25fKnobs> = Object.freeze({
    title: BM25F_FIELD_WEIGHTS.title,
    aliases: BM25F_FIELD_WEIGHTS.aliases,
    properties: BM25F_FIELD_WEIGHTS.properties,
    body: BM25F_FIELD_WEIGHTS.content,
    k1: BM25F_PARAMS.k1,
});
// [min, max, step]; values outside are clamped.
export const BM25F_KNOB_RANGES: Readonly<Record<keyof Bm25fKnobs, readonly [number, number, number]>> = Object.freeze({
    title: [0, 20, 0.5],
    aliases: [0, 12, 0.5],
    properties: [0, 10, 0.5],
    body: [0, 4, 0.1],
    k1: [0.5, 10, 0.1],
});

// Missing or non-finite values use the default. All-default knobs return BM25F_PARAMS itself.
export function bm25fParamsFrom(k: Partial<Bm25fKnobs>): Readonly<Bm25fParams> {
    const v = {} as Bm25fKnobs;
    let isDefault = true;
    for (const key of Object.keys(BM25F_KNOB_DEFAULTS) as Array<keyof Bm25fKnobs>) {
        const [lo, hi] = BM25F_KNOB_RANGES[key];
        const raw = k[key];
        const x = typeof raw === 'number' && Number.isFinite(raw) ? Math.min(hi, Math.max(lo, raw)) : BM25F_KNOB_DEFAULTS[key];
        v[key] = x;
        if (x !== BM25F_KNOB_DEFAULTS[key]) isDefault = false;
    }
    if (isDefault) return BM25F_PARAMS;
    return Object.freeze({
        k1: v.k1,
        b: BM25F_PARAMS.b,
        d: BM25F_PARAMS.d,
        weights: Object.freeze({
            title: v.title, aliases: v.aliases, properties: v.properties,
            content: v.body, tags: v.body, headings: v.body,
        }),
    });
}

// Identity of a params object by value: the key of bm25.ts's UB(t) memo. Cached per object.
const keyCache = new WeakMap<object, string>();
export function bm25fParamsKey(p: Bm25fParams): string {
    let k = keyCache.get(p);
    if (k === undefined) {
        const w = Object.keys(p.weights).sort().map(f => `${f}=${p.weights[f]}`).join(',');
        const b = typeof p.b === 'number' ? String(p.b) : Object.keys(p.b).sort().map(f => `${f}=${(p.b as Record<string, number>)[f]}`).join(',');
        k = `k1=${p.k1}|b=${b}|bd=${p.bDefault ?? ''}|d=${p.d}|${w}`;
        keyCache.set(p, k);
    }
    return k;
}

export function bm25fFieldB(p: Bm25fParams, field: string): number {
    if (typeof p.b === 'number') return p.b;
    const v = p.b[field];
    return v !== undefined ? v : (p.bDefault ?? 0.75);
}

export function bm25fFieldWeight(p: Bm25fParams, field: string): number {
    const w = p.weights[field];
    return w !== undefined ? w : 1;
}

// Same form as MiniSearch's per-field IDF.
export function bm25fIdf(n: number, df: number): number {
    return df > 0 ? Math.log(1 + (n - df + 0.5) / (df + 0.5)) : 0;
}

// Caller guarantees t̃f > 0.
export function bm25fSaturate(idf: number, tft: number, k1: number, d: number): number {
    return idf * (d + (k1 + 1) * tft / (k1 + tft));
}

// Corpus statistics for one query, indexed by MiniSearch field id.
export interface Bm25fFieldStats {
    weight: number;       // w_f
    b: number;            // b_f
    avg: number;          // avg_f, never 0 (0 → 1)
    len: Float64Array;    // len_f by MiniSearch short doc id
}

// Buffers reused across terms and queries. A short id is touched for this term only if
// stamp[sid] === epoch, so nothing is cleared between terms.
export class Bm25fScratch {
    tft = new Float64Array(0);
    stamp = new Uint32Array(0);
    touched = new Int32Array(0);
    score = new Float64Array(0);
    epoch = 0;

    ensure(size: number): void {
        if (this.tft.length >= size) return;
        const cap = Math.max(size, Math.ceil(this.tft.length * 1.5), 64);
        this.tft = new Float64Array(cap);
        this.stamp = new Uint32Array(cap);
        this.touched = new Int32Array(cap);
        this.score = new Float64Array(cap);
        this.epoch = 0;
    }

    nextEpoch(): number {
        this.epoch = (this.epoch + 1) >>> 0;
        if (this.epoch === 0) {   // wrapped: invalidate every stale stamp
            this.stamp.fill(0);
            this.epoch = 1;
        }
        return this.epoch;
    }
}

// Score one term against every live doc holding it; returns the count n. `data` is the term's
// postings (fieldId → shortId → tf). `rowOf` maps short id → frame row: -1 = dead (a discarded doc
// stays in the postings until vacuum) and is skipped; any other value counts toward df, including -2
// (live but unplaced). Writes short ids to scratch.touched[0..n) and scores to scratch.score[0..n);
// a doc hit only in zero-weight fields scores 0 but still counts in df.
export function bm25fScoreTerm(
    data: ReadonlyMap<number, ReadonlyMap<number, number>>,
    fields: ReadonlyArray<Bm25fFieldStats | undefined>,
    rowOf: Int32Array,
    nDocs: number,
    k1: number,
    d: number,
    s: Bm25fScratch,
): number {
    const epoch = s.nextEpoch();
    const { tft, stamp, touched, score } = s;
    let n = 0;
    for (const [fieldId, docs] of data) {
        const f = fields[fieldId];
        if (!f) continue;
        const { weight: w, b, avg, len } = f;
        const oneMinusB = 1 - b;
        for (const [sid, tf] of docs) {
            if (rowOf[sid] === -1) continue;
            if (stamp[sid] !== epoch) {
                stamp[sid] = epoch;
                tft[sid] = 0;
                touched[n++] = sid;
            }
            tft[sid] += w * tf / (oneMinusB + b * len[sid] / avg);
        }
    }
    const idf = bm25fIdf(nDocs, n);
    for (let i = 0; i < n; i++) {
        const t = tft[touched[i]];
        score[i] = t > 0 ? bm25fSaturate(idf, t, k1, d) : 0;
    }
    return n;
}
