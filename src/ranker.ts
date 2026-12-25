// Hybrid ranker:
//   dense_norm = (cos + 1) / 2
//   bm25_norm  = BM25 / the query's theoretical bound, clipped (fusion.ts theoreticalNormBm25)
//   hybrid     = alpha * dense_norm + (1 - alpha) * bm25_norm
//   recency    = 0.5^(days_old / halfLife), age by the vault's recencyKey
//   final      = hybrid + eps * recency + title_boost

import { DEFAULT_SETTINGS, type ChunkMeta, type ScoredChunk, type RecencyKeyChoice } from './types';
import { theoreticalNormDense, theoreticalNormBm25, hybridFusion, computeRecencyScore, recencyDate, titleMatchBoost, type TitleFuzzy, type TitleSynonyms } from './fusion';

export interface RankingConfig {
    alpha: number;
    recencyEpsilon: number;
    recencyHalfLifeDays: number;
    recencyKey: RecencyKeyChoice;
    createdProp: string;
    titleBoost: number;
    // Typo tolerance for the title gate: the edit budget per query token. search.ts supplies it when
    // fuzzy is on; absent = exact and prefix only.
    titleFuzzy?: TitleFuzzy;
    // Alias-dictionary mates for the title gate, the map BM25 expands with. search.ts supplies it when
    // synonym expansion is on; absent = literal title tokens only.
    titleSynonyms?: TitleSynonyms;
}

// Derived from the shipped settings, never re-declared: a second copy drifts, and tests and evals then
// validate a config no install runs. Live values come from SeekSettings per search (search.ts); this
// backs the eval harness and callers that omit config.
export const DEFAULT_RANKING_CONFIG: RankingConfig = {
    alpha: DEFAULT_SETTINGS.denseWeight,
    recencyEpsilon: DEFAULT_SETTINGS.recencyEpsilon,
    recencyHalfLifeDays: DEFAULT_SETTINGS.recencyHalfLifeDays,
    recencyKey: DEFAULT_SETTINGS.recencyKey,
    createdProp: DEFAULT_SETTINGS.createdProp,
    titleBoost: DEFAULT_SETTINGS.navTitleBoost,
};

export interface RankBreakdown {
    final: Float64Array;
    denseNorm: Float64Array;
    bm25Norm: Float64Array;
    hybrid: Float64Array;
    recency: Float64Array;
    titleBoost: Float64Array;
}

function safeFloat(v: number): number {
    if (Number.isNaN(v) || !Number.isFinite(v)) return 0.0;
    return v;
}

export function rank(
    chunks: ChunkMeta[],
    denseScores: Float64Array | Float32Array | number[],
    bm25Scores: Float64Array | Float32Array | number[],
    query: string,
    topK: number,
    config: RankingConfig = DEFAULT_RANKING_CONFIG,
    // Per-query BM25 bound (bm25.ts getQueryBound). Omitted or 0: the per-query max is used instead.
    bm25Bound?: number,
): { results: ScoredChunk[]; breakdown: RankBreakdown } {
    const n = chunks.length;
    if (n === 0) {
        const empty = new Float64Array(0);
        return {
            results: [],
            breakdown: { final: empty, denseNorm: empty, bm25Norm: empty, hybrid: empty, recency: empty, titleBoost: empty },
        };
    }

    // ---- Lexical-only floor ----
    // A lexicalOnly chunk's vector is just its title, which sits near many queries. Floor it to the
    // lowest real candidate. Mask a COPY so the raw cosines stay intact for denseRaw.
    let denseForNorm: Float64Array | Float32Array | number[] = denseScores;
    let anyLexicalOnly = false;
    let denseRealMin = Infinity;
    for (let i = 0; i < n; i++) {
        if (chunks[i].lexicalOnly) { anyLexicalOnly = true; continue; }
        if (denseScores[i] < denseRealMin) denseRealMin = denseScores[i];
    }
    if (anyLexicalOnly) {
        const floor = isFinite(denseRealMin) ? denseRealMin : 0; // degenerate: all lexical-only
        const masked = new Float64Array(n);
        for (let i = 0; i < n; i++) masked[i] = chunks[i].lexicalOnly ? floor : denseScores[i];
        denseForNorm = masked;
    }

    const denseNorm = theoreticalNormDense(denseForNorm);
    const bm25Norm = theoreticalNormBm25(bm25Scores, bm25Bound);
    const hybrid = hybridFusion(denseNorm, bm25Norm, config.alpha);

    // Read the date through recencyDate, as the candidate arm and browseOrder do, so they agree.
    const recency = new Float64Array(n);
    for (let i = 0; i < n; i++) {
        recency[i] = computeRecencyScore(recencyDate(chunks[i], config.recencyKey, config.createdProp), {
            halfLifeDays: config.recencyHalfLifeDays,
        });
    }

    const titleBoost = titleMatchBoost(query, chunks, config.titleBoost, true, config.titleFuzzy, config.titleSynonyms);

    const final = new Float64Array(n);
    for (let i = 0; i < n; i++) final[i] = hybrid[i] + config.recencyEpsilon * recency[i] + titleBoost[i];

    // Top-k by score (descending).
    const indices = Array.from({ length: n }, (_, i) => i);
    indices.sort((a, b) => final[b] - final[a]);
    const top = indices.slice(0, topK);

    const results: ScoredChunk[] = top.map(idx => ({
        ...chunks[idx],
        // The frame holds metadata only. search.ts fills `content` for the survivors before snippets.
        // A string, not optional, so ScoredChunk consumers need no null check.
        content: '',
        score: safeFloat(final[idx]),
        ranking_signals: {
            dense: safeFloat(denseNorm[idx]),
            bm25: safeFloat(bm25Norm[idx]),
            hybrid: safeFloat(hybrid[idx]),
            recency: safeFloat(recency[idx]),
            title_boost: safeFloat(titleBoost[idx]),
            // Original cosine, before the lexical-only floor and normalization.
            denseRaw: safeFloat(denseScores[idx]),
        },
    }));

    return {
        results,
        breakdown: { final, denseNorm, bm25Norm, hybrid, recency, titleBoost },
    };
}

// Dot product, which is cosine only for unit-normalized inputs (the embedder guarantees that).
export function cosineScores(
    queryVec: Float32Array,
    chunkVecs: Float32Array[],
): Float64Array {
    const dim = queryVec.length;
    const n = chunkVecs.length;
    const scores = new Float64Array(n);
    for (let i = 0; i < n; i++) {
        const v = chunkVecs[i];
        let dot = 0;
        for (let d = 0; d < dim; d++) dot += queryVec[d] * v[d];
        scores[i] = dot;
    }
    return scores;
}
