// Lexical passage scoring that picks the snippet window. Pure (no Obsidian imports), so it can be
// unit-tested.
//
// Follows Lucene's unified highlighter: BM25 per sentence with a CHARACTER length pivot, because
// sentences are too short for token-length norms, times a mild lead bias so early passages win
// ties. IDF comes from the live index (termDocFraction).
//
// No regex lookbehind in this module: it throws at PARSE time on iOS before 16.4 and takes the
// plugin down. That is why the sentence segmenter is a character scan.

import { processQueryTerm, depluralize, foldDiacritics } from './bm25';
import { seekTokenize } from './tokenize';

const K1 = 1.2;
const B = 0.75;
const PIVOT_CHARS = 87;

// IDF for a term with no document frequency (no index yet, or not in the index).
const DEFAULT_IDF = 1.0;

// Per-sentence cap on matches per term. BM25 tf saturates long before this; it only bounds
// pathological repetition.
const MAX_TF = 32;

const escapeRegExp = (s: string): string => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

export interface SentenceSpan {
    start: number;
    end: number;
}

export interface PassageTerm {
    // Word-boundary prefix matcher over LOWERCASED text: `\b(?:alt1|alt2)\w*`, longest alternate
    // first so the fuller form wins. Global, so callers must set lastIndex before each run.
    re: RegExp;
    idf: number;
}

export interface Passage {
    start: number;   // offsets into `text`, trimmed
    end: number;
    score: number;
    share: number;   // IDF weight of the terms it holds / of all terms, 0..1
    marks: Array<[number, number]>;   // ascending [from,to) term hits inside the sentence
}

// Sentence boundaries:
//   - any newline: markdown lines are structural, and a window should not straddle them;
//   - sentence-final punctuation, plus any closers, then whitespace and an uppercase letter, digit
//     or opening quote/bracket. That check keeps "e.g. foo" and "vs. the" whole.
// No min-length merging, on purpose: a short heading that carries the query term SHOULD win.
const SENT_END = /[.!?…]/;
const CLOSERS = /[.!?…"'"')\]}»]/;
const OPENERS = /[\p{Lu}\p{N}"'"'([{«]/u;
const WS = /\s/;

export function segmentSentences(text: string): SentenceSpan[] {
    const spans: SentenceSpan[] = [];
    const n = text.length;
    const push = (s: number, e: number): void => {
        while (s < e && WS.test(text[s])) s++;
        while (e > s && WS.test(text[e - 1])) e--;
        if (e > s) spans.push({ start: s, end: e });
    };
    let start = 0;
    let i = 0;
    while (i < n) {
        const ch = text[i];
        if (ch === '\n') {
            push(start, i);
            i++;
            start = i;
            continue;
        }
        if (SENT_END.test(ch)) {
            let j = i + 1;
            while (j < n && CLOSERS.test(text[j])) j++;
            if (j >= n) {
                push(start, j);
                start = j;
                i = j;
                continue;
            }
            if (WS.test(text[j])) {
                let k = j;
                while (k < n && WS.test(text[k]) && text[k] !== '\n') k++;
                if (k >= n || text[k] === '\n' || OPENERS.test(text[k])) {
                    push(start, j);
                    start = k;
                    i = k;
                    continue;
                }
            }
            i = j;
            continue;
        }
        i++;
    }
    push(start, n);
    return spans;
}

// Build the query's terms once per SEARCH. derived:false, because the glue-joined and camelCase
// forms never appear as literal words in text. Each token matches both its lowercased surface form
// and its processed form: "stories" → "story" needs the processed stem, "story" → "stories" needs
// the `\w*` prefix.
export function buildPassageTerms(
    query: string,
    idfOf: (processedTerm: string) => number,
): PassageTerm[] {
    const out: PassageTerm[] = [];
    const seen = new Set<string>();
    const add = (raw: string, processed: string): void => {
        if (seen.has(processed)) return;
        seen.add(processed);
        const alts = [...new Set([raw.toLowerCase(), processed])].filter(a => a.length >= 2);
        if (alts.length === 0) return;
        alts.sort((a, b) => b.length - a.length);
        const f = idfOf(processed);
        out.push({
            re: new RegExp(`\\b(?:${alts.map(escapeRegExp).join('|')})\\w*`, 'g'),
            idf: f > 0 ? Math.log(1 + (1 - f) / f) : DEFAULT_IDF,
        });
    };
    const tokens = seekTokenize(query, { derived: false });
    for (const raw of tokens) {
        if (raw.length < 2) continue;
        const processed = processQueryTerm(raw);
        if (processed === null) continue;   // stopword
        add(raw, processed);
    }
    if (out.length === 0) {
        // All-stopword query ("the who"): keep the literal terms so the window can still anchor.
        // Uniform IDF, because a stopword's real one is near zero.
        for (const raw of tokens) {
            if (raw.length < 2) continue;
            add(raw, depluralize(foldDiacritics(raw.toLowerCase())));
        }
        for (const t of out) t.idf = DEFAULT_IDF;
    }
    return out;
}

// Score every sentence and return the best, or null when NO term matches; the caller then falls
// back to the chunk head. Offsets from the lowercased view transfer back only because toLowerCase
// is length-preserving for the scripts we expect (highlight.ts relies on this too).
export function bestPassage(text: string, terms: PassageTerm[]): Passage | null {
    if (terms.length === 0) return null;
    const lower = text.toLowerCase();
    let best: Passage | null = null;
    const totalIdf = terms.reduce((a, t) => a + t.idf, 0);
    for (const span of segmentSentences(text)) {
        const norm = K1 * (1 - B + B * ((span.end - span.start) / PIVOT_CHARS));
        let score = 0;
        let held = 0;
        const marks: Array<[number, number]> = [];
        for (const t of terms) {
            let tf = 0;
            t.re.lastIndex = span.start;
            let m: RegExpExecArray | null;
            while (tf < MAX_TF && (m = t.re.exec(lower)) !== null && m.index < span.end) {
                marks.push([m.index, m.index + m[0].length]);
                tf++;
            }
            if (tf > 0) {
                score += t.idf * (tf * (K1 + 1)) / (tf + norm);
                held += t.idf;
            }
        }
        if (score <= 0) continue;
        score *= 1 + 1 / Math.log(PIVOT_CHARS + span.start);
        if (best === null || score > best.score) {
            marks.sort((a, b) => a[0] - b[0]);
            best = { start: span.start, end: span.end, score, share: totalIdf > 0 ? held / totalIdf : 0, marks };
        }
    }
    return best;
}

// The snippet window, [start, end) into `text`: `maxLen` chars from the START of the best sentence.
// If that sentence is so long that its first hit would fall outside the window, slide to just
// before the hit. With no match, the chunk head.
export function passageWindow(
    text: string,
    terms: PassageTerm[],
    maxLen: number,
): { start: number; end: number } {
    let start = 0;
    const best = bestPassage(text, terms);
    if (best !== null) {
        start = best.start;
        const firstMark = best.marks.length > 0 ? best.marks[0][0] : start;
        if (firstMark > start + maxLen - 20) {
            start = Math.max(start, firstMark - 40);
        }
    }
    return { start, end: Math.min(text.length, start + maxLen) };
}

// One matcher over all terms, for marking the RENDERED snippet DOM (search-modal.ts
// decorateSnippetMarks). Null when there is nothing to mark.
export function markPattern(terms: PassageTerm[]): RegExp | null {
    if (terms.length === 0) return null;
    const body = terms.map(t => t.re.source).join('|');
    return new RegExp(body, 'g');
}
