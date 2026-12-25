// Adv previews: pick the preview sentence by meaning when the keywords can't.
//
// The ladder, per result (display only; ranking is already final):
//   1. passage.ts scores the chunk's sentences with BM25, as always. If the best one
//      covers at least STRONG_SHARE of the query's IDF weight, it is the preview.
//   2. Otherwise every sentence is scored against the query from the token table alone
//      (wgsl-engine/preview-scorer.js) and the best cosine wins. No model forward.
//   3. No table (another engine, model not loaded, too slow) = the keyword preview.
//
// This module is the pure half: words, weights, and reading the scores back. The rows
// and the tokenizer live in the engine iframe.

import { processQueryTerm } from './bm25';
import { bestPassage, segmentSentences, type PassageTerm, type SentenceSpan } from './passage';

// Share of the query's IDF weight the best keyword sentence must cover to be kept. A
// one-word query that matches is strong (Latin script; passage.ts matches on ASCII \b, so
// words like "Москва" or "élan" can miss and go to the table); a long question that matched on one
// filler word is not. On 191 journal queries (recollection_mix, 2026-12-23, share of
// previews landing in the target passage): keywords alone .560, table alone .723, this
// ladder .738 at 0.3 and .72 to .73 at 0.2 or 0.4 and up, so the exact value matters
// little there. Only 20 of those queries reach 0.3; short queries are untested.
export const STRONG_SHARE = 0.3;

// A search waits at most this long for table scores, then shows the keyword preview. The
// rows it asked for are cached by then, so the next keystroke usually makes it.
export const TABLE_SCORE_TIMEOUT_MS = 250;

// df fraction for a word the index doesn't know (termDocFraction 0): as rare as it gets.
const MIN_DOC_FRACTION = 1e-4;

// What is left of a link's path once it reads as words ("data 4m2 3m1 1s0x8644b5d4"): a
// quarter or more of the words start with a digit and go on in letters. Never a preview.
const LINK_CODE = /^\d+\p{L}/u;
function isLinkResidue(sentence: string): boolean {
    const words = sentence.match(WORD) ?? [];
    const codes = words.filter(w => LINK_CODE.test(w)).length;
    return codes >= 2 && codes * 4 >= words.length;
}

const WORD = /[\p{L}\p{N}]+(?:['’]\p{L}+)*/gu;

export interface TableScoreRequest {
    words: string[];
    weights: number[];
    query: number[];
    docs: number[][][];   // result → sentence → word indices
}

export interface TablePreviewPlan {
    request: TableScoreRequest;
    // Per request doc: which input text it is, and the span of each scored sentence.
    targets: Array<{ text: number; spans: SentenceSpan[] }>;
}

export function isStrongMatch(text: string, terms: PassageTerm[]): boolean {
    const best = bestPassage(text, terms);
    return best !== null && best.share >= STRONG_SHARE;
}

// null = nothing to ask for: every text has a strong keyword match, or the query has no
// word that carries weight.
export function planTablePreviews(
    query: string,
    texts: string[],
    terms: PassageTerm[],
    docFractionOf: (processedTerm: string) => number,
): TablePreviewPlan | null {
    const words: string[] = [], weights: number[] = [];
    const index = new Map<string, number>();   // surface word → index, -1 = weightless
    const wordsOf = (s: string): number[] => {
        const out: number[] = [];
        for (const m of s.matchAll(WORD)) {
            const w = m[0];
            let i = index.get(w);
            if (i === undefined) {
                const term = w.length < 2 ? null : processQueryTerm(w);
                if (term === null) i = -1;
                else {
                    const f = Math.min(1, Math.max(docFractionOf(term), MIN_DOC_FRACTION));
                    i = words.push(w) - 1;
                    weights.push(Math.log(1 + (1 - f) / f));
                }
                index.set(w, i);
            }
            if (i >= 0) out.push(i);
        }
        return out;
    };
    const q = wordsOf(query);
    if (q.length === 0) return null;
    const docs: number[][][] = [], targets: TablePreviewPlan['targets'] = [];
    texts.forEach((text, t) => {
        if (isStrongMatch(text, terms)) return;
        const sents: number[][] = [], spans: SentenceSpan[] = [];
        for (const span of segmentSentences(text)) {
            const sentence = text.slice(span.start, span.end);
            const s = isLinkResidue(sentence) ? [] : wordsOf(sentence);
            if (s.length === 0) continue;
            sents.push(s);
            spans.push(span);
        }
        if (sents.length < 2) return;   // nothing to choose between
        docs.push(sents);
        targets.push({ text: t, spans });
    });
    return docs.length > 0 ? { request: { words, weights, query: q, docs }, targets } : null;
}

// text index → start offset of its best sentence. Earliest wins a tie. A text whose
// scores are all 0 or NaN is left out, so it keeps the keyword preview.
export function pickTableSentences(plan: TablePreviewPlan, scores: number[][]): Map<number, number> {
    const starts = new Map<number, number>();
    plan.targets.forEach(({ text, spans }, d) => {
        let best = -1;
        let top = -Infinity;
        spans.forEach((_, i) => {
            const s = scores[d]?.[i];
            if (Number.isFinite(s) && s !== 0 && s > top) { top = s; best = i; }
        });
        if (best >= 0) starts.set(text, spans[best].start);
    });
    return starts;
}
