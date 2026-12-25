// Corpus background statistics of the dense cosine, and the relevance read shown per result.
//
// The embedding space can be strongly anisotropic: unrelated texts already have a high cosine, so a raw 0.80
// can be an excellent match or pure background. mean and std locate that floor, and
// z = (cos - mean) / std is comparable across vaults and encoders.
//
// Never a ranking input: rescaling by the background in fusion hurts, because the clamp flattens the top
// matches. Computed when a pass or rebuild sees the whole corpus; a delta carries the prior values,
// which a few changed files barely move.

import { titleNavCoverage } from './fusion';
import type { ScoredChunk } from './types';

export interface DenseBgStats {
    mean: number;   // mean off-diagonal doc-doc cosine (closed form, exact)
    std: number;    // std of off-diagonal doc-doc cosine (bounded random sample)
}

// Below this many vectors the estimate is too noisy to show as a precise %, so calibration stays off.
// The noise is finite-corpus variance, decays as about 1/sqrt(N), and at 200 is below display resolution.
export const MIN_BG_SAMPLE = 200;

// Corpus vectors kept for the std estimate, and the number of random pairs drawn from them. Enough for a std
// that is stable to its last reported digit, at negligible cost beside embedding.
export const BG_RESERVOIR = 4096;
export const BG_PAIR_SAMPLE = 8000;

// Exact mean off-diagonal cosine from the norm of the mean vector, for L2-normalized vectors:
//
//     mean = (N*|v|^2 - 1) / (N - 1),     v = (1/N) * sum of v_i
//
// because |v|^2 = (1/N^2)(N + sum over i != j of v_i.v_j): the diagonal contributes exactly N.
export function bgMeanFromSum(sum: Float64Array, n: number): number {
    if (n < 2) return 0;
    let normSq = 0;
    for (let d = 0; d < sum.length; d++) {
        const mean = sum[d] / n;
        normSq += mean * mean;
    }
    return (n * normSq - 1) / (n - 1);
}

// Std from a bounded sample of random pairs (the exact value needs all N^2). Population std (divided by m),
// like the mean. `rand` is injectable so tests are deterministic.
export function bgStdSampled(
    vecs: Float32Array[],
    pairs: number,
    rand: () => number = Math.random,
): number {
    const n = vecs.length;
    if (n < 2) return 0;
    let s = 0, s2 = 0, m = 0;
    for (let k = 0; k < pairs; k++) {
        const i = Math.min((rand() * n) | 0, n - 1);
        let j = Math.min((rand() * n) | 0, n - 1);
        if (i === j) j = (j + 1) % n;     // off-diagonal only
        const a = vecs[i], b = vecs[j];
        let dot = 0;
        for (let d = 0; d < a.length; d++) dot += a[d] * b[d];
        s += dot; s2 += dot * dot; m++;
    }
    if (m === 0) return 0;
    const mean = s / m;
    return Math.sqrt(Math.max(0, s2 / m - mean * mean));
}

// Null when the corpus is below MIN_BG_SAMPLE: calibration is then off.
export function denseBgStats(
    sum: Float64Array,
    n: number,
    reservoir: Float32Array[],
    pairs: number = BG_PAIR_SAMPLE,
    rand: () => number = Math.random,
): DenseBgStats | null {
    if (n < MIN_BG_SAMPLE) return null;
    return { mean: bgMeanFromSum(sum, n), std: bgStdSampled(reservoir, pairs, rand) };
}

// ---- Display-only confidence ----
// A raw cosine as a 0..1 confidence relative to this corpus's background: z squashed through a fixed
// logistic. Raw cosines bunch in a narrow band, so great and mediocre matches look alike without it.
// The z of a true match depends on the corpus, so this is a WITHIN-vault confidence, not an answerability
// gate. The two constants only shape the displayed %.
export const CONF_Z0 = 2.0;       // z mapped to 50%: ~2σ above background
export const CONF_ZSCALE = 0.9;   // logistic softness; ±1σ ≈ 75%/25% around z0

export function calibratedConfidence(cos: number, mean: number, std: number): number {
    if (!(std > 0)) return 0;
    const z = (cos - mean) / std;
    return 1 / (1 + Math.exp(-(z - CONF_Z0) / CONF_ZSCALE));
}

// ---- Match strength: the relevance read for models without a MatchScale ----
// One 0..1 number per result: strength = alpha*pDense + (1 - alpha)*pLex. DISPLAY ONLY. Recency is excluded:
// it answers "how well does this match", not "should it rank high", so it may diverge from rank order.
//
// pDense = calibratedConfidence, undefined without background stats.
// pLex = bm25_norm in [0,1], already calibrated by the query bound at any corpus size.
//
// LINEAR, not noisy-OR: noisy-OR saturates, and one fuzzy hit with bm25_norm 1.0 would read 100%. Linear
// lets a low dense confidence veto it.
//
// Returns null without a calibrated dense arm; the caller then shows the ordinal rank. The null check comes
// FIRST so a small corpus shows rank for every row, not a mix of % and rank.
export function matchStrength(
    pDense: number | undefined,
    pLex: number,
    alpha: number,
    lexicalOnly = false,
): number | null {
    if (pDense == null) return null;   // uncalibrated corpus: caller shows rank
    // A lexical-only chunk's vector is just its title, so its cosine is not a meaningful match.
    const raw = lexicalOnly ? pLex : alpha * pDense + (1 - alpha) * pLex;
    return raw < 0 ? 0 : raw > 1 ? 1 : raw;   // [0,1] guard against a bm25_norm > 1 edge
}

// ---- Per-model match evidence: result floor + Matching % ----
// Replaces matchStrength for models with a MatchScale. matchStrength scales a query-note cosine by note-note
// background and caps a perfect keyword match at (1 - alpha), so correct top hits read low.
//
// Independent of the dense weight and of recency. The floor and the % read the same number; the floor only
// removes rows and never reorders them.
export interface MatchScale {
    floor: number;   // evidence below this is not shown, unless the keywords match well (KEYWORD_KEEP)
    mid: number;     // evidence shown as 50%
    scale: number;   // logistic softness
}
export const EVIDENCE_BM25 = 0.30;
export const EVIDENCE_TITLE = 0.55;
// A bm25_norm this high keeps a row whatever its evidence. Mostly for half-typed words, whose query vector
// means little. A lone half-typed word has no theoretical bound, so there it means "a quarter of the best
// match" and the top keyword row always stays: changing the max fallback in fusion.ts theoreticalNormBm25
// changes this cutoff.
export const KEYWORD_KEEP = 0.25;

export interface MatchSignals { denseRaw: number; bm25: number; titleCoverage: number; lexicalOnly?: boolean }

export function matchSignals(r: Pick<ScoredChunk, 'ranking_signals' | 'lexicalOnly'>, navTitleBoost: number): MatchSignals {
    const { denseRaw, bm25 } = r.ranking_signals;
    return { denseRaw, bm25, titleCoverage: titleNavCoverage(r, navTitleBoost), lexicalOnly: r.lexicalOnly };
}

export function matchEvidence(m: MatchSignals): number {
    return m.denseRaw + EVIDENCE_BM25 * m.bm25 + EVIDENCE_TITLE * m.titleCoverage;
}

// A lexical-only row has no usable cosine (body-less note, missing vector), so any
// keyword or title match keeps it.
export function passesMatchFloor(m: MatchSignals, s: MatchScale): boolean {
    if (m.lexicalOnly) return m.bm25 > 0 || m.titleCoverage > 0;
    return m.bm25 >= KEYWORD_KEEP || matchEvidence(m) >= s.floor;
}

export function scaledMatchStrength(m: MatchSignals, s: MatchScale): number {
    if (m.lexicalOnly) return Math.min(1, Math.max(0, m.bm25));
    return 1 / (1 + Math.exp(-(matchEvidence(m) - s.mid) / s.scale));
}

// Uniform fixed-size reservoir (Vitter's Algorithm R). Files commit newest-first, so keeping the first K
// would bias the sample to recent notes. Vectors are COPIED so the sample can't keep a larger shared
// embed-batch buffer alive.
export class VecReservoir {
    readonly sample: Float32Array[] = [];
    private seen = 0;

    constructor(
        private readonly cap: number,
        private readonly rand: () => number = Math.random,
    ) {}

    add(v: Float32Array): void {
        this.seen++;
        if (this.sample.length < this.cap) {
            this.sample.push(new Float32Array(v));
            return;
        }
        const j = (this.rand() * this.seen) | 0;   // 0 .. seen-1
        if (j < this.cap) this.sample[j] = new Float32Array(v);
    }
}
