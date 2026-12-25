import { describe, it, expect } from 'vitest';
import { titleMatchBoost, headingCoverage, titlePrefixCredit, TITLE_SYNONYM_CREDIT } from './fusion';
import { decideOpenAt, attachOpenSignals, OPEN_JUMP_MIN_LINE } from './open-position';
import type { ScoredChunk } from './types';

const chunk = (note_path: string, aliases?: string[]) => ({ note_path, metadata: { aliases } });
const SYN = new Map<string, string[]>([['lr', ['lightroom']], ['lightroom', ['lr']]]);

describe('titleMatchBoost — synonym-aware coverage', () => {
    it('"lr photo export" covers a "… Lightroom" title via the alias mate', () => {
        const [plain] = titleMatchBoost('lr photo export', [chunk('Photo Export in Lightroom.md')], 1);
        const [syn] = titleMatchBoost('lr photo export', [chunk('Photo Export in Lightroom.md')], 1, true, undefined, SYN);
        expect(plain).toBe(0);
        // (0.8 + 1 + 1) / |{photo, export, in, lightroom}|
        expect(syn).toBeCloseTo((TITLE_SYNONYM_CREDIT + 2) / 4, 10);
    });

    it('the triage ranking: target now outscores the "Lr …" meeting note', () => {
        const chunks = [chunk('Lr Photo Export meeting 2026-10-15.md'), chunk('Photo Export in Lightroom.md')];
        const out = titleMatchBoost('lr photo export', chunks, 1, true, undefined, SYN);
        expect(out[1]).toBeGreaterThan(out[0]);
    });

    it('a literal title match still beats a mate match at equal length', () => {
        const out = titleMatchBoost('lr export', [chunk('Lr Export.md'), chunk('Lightroom Export.md')], 1, true, undefined, SYN);
        expect(out[0]).toBeGreaterThan(out[1]);
        expect(out[1]).toBeGreaterThan(0);
    });

    it('an empty or absent map is the old behavior', () => {
        const c = [chunk('Photo Export in Lightroom.md')];
        expect(titleMatchBoost('lr photo export', c, 1, true, undefined, new Map())[0]).toBe(0);
    });
});

describe('headingCoverage', () => {
    it('counts query content tokens present in the heading path', () => {
        expect(headingCoverage('lr photo export', ['Overview', 'Problem context'], SYN)).toBe(0);
        expect(headingCoverage('lr photo export', ['Photo Export'], SYN)).toBeCloseTo(2 / 3, 10);
        expect(headingCoverage('lr photo export', ['Lightroom', 'Photo Export'], SYN)).toBe(1);
    });
    it('drops stopwords from the query and handles empty paths', () => {
        expect(headingCoverage('the rollout plan', ['Rollout Plan'])).toBe(1);
        expect(headingCoverage('rollout', [])).toBe(0);
    });
});

describe('decideOpenAt', () => {
    const deep = OPEN_JUMP_MIN_LINE + 1;
    it('title-nav wins outright', () => {
        expect(decideOpenAt(true, 200, { headingCov: 1, margin: 1 })).toEqual({ openAt: 'top', reason: 'title-nav' });
    });
    it('a match within the first screen opens at the top', () => {
        expect(decideOpenAt(false, OPEN_JUMP_MIN_LINE, { headingCov: 1, margin: 1 }).reason).toBe('above-fold');
    });
    it('below the fold jumps on a heading match or a clear margin', () => {
        expect(decideOpenAt(false, deep, { headingCov: 0.5, margin: 0 })).toEqual({ openAt: 'chunk', reason: 'heading' });
        expect(decideOpenAt(false, deep, { headingCov: 0, margin: 0.1 })).toEqual({ openAt: 'chunk', reason: 'margin' });
    });
    it('below the fold but not distinct opens at the top', () => {
        expect(decideOpenAt(false, deep, { headingCov: 0.34, margin: 0.05 })).toEqual({ openAt: 'top', reason: 'not-distinct' });
        expect(decideOpenAt(false, deep, undefined)).toEqual({ openAt: 'top', reason: 'no-signals' });
    });
});

describe('attachOpenSignals', () => {
    const sc = (chunk_id: string, note_path: string, hybrid: number, heading_path: string[] = []): ScoredChunk =>
        ({ chunk_id, note_path, heading_path, ranking_signals: { hybrid } } as unknown as ScoredChunk);

    it('margin is against the note\'s best other chunk, else the pool minimum', () => {
        const a = sc('a1', 'A.md', 0.9, ['Photo Export']);
        const b = sc('b1', 'B.md', 0.8);
        const pool = [a, b, sc('a2', 'A.md', 0.85), sc('a3', 'A.md', 0.5), sc('c1', 'C.md', 0.2)];
        attachOpenSignals([a, b], pool, 'photo export', null);
        expect(a.open_signals!.margin).toBeCloseTo(0.05, 10);
        expect(a.open_signals!.headingCov).toBe(1);
        expect(b.open_signals!.margin).toBeCloseTo(0.6, 10);
    });

    it('on a display swap, margin is the displayed chunk\'s own pool hybrid vs the note\'s others', () => {
        // Ranking chunk a1 won on final score; displayed sibling a2 has the higher hybrid.
        const shown = { ...sc('a2', 'A.md', 0.75), rank_chunk_id: 'a1' } as ScoredChunk;
        const pool = [sc('a1', 'A.md', 0.75), sc('a2', 'A.md', 0.9), sc('a3', 'A.md', 0.5)];
        attachOpenSignals([shown], pool, 'x', null);
        expect(shown.open_signals!.margin).toBeCloseTo(0.15, 10);
    });

    it('a displayed runner-up gets a negative margin and only jumps on its heading', () => {
        const deep = OPEN_JUMP_MIN_LINE + 40;
        const mk = (heading: string[]) =>
            ({ ...sc('a2', 'A.md', 0.9, heading), rank_chunk_id: 'a1', start_line: deep } as ScoredChunk);
        const pool = [sc('a1', 'A.md', 0.9), sc('a2', 'A.md', 0.7), sc('b1', 'B.md', 0.1)];

        const plain = mk(['Notes']);
        attachOpenSignals([plain], pool, 'rollout plan', null);
        expect(plain.open_signals!.margin).toBeCloseTo(-0.2, 10);
        expect(decideOpenAt(false, deep, plain.open_signals)).toEqual({ openAt: 'top', reason: 'not-distinct' });

        const named = mk(['Rollout Plan']);
        attachOpenSignals([named], pool, 'rollout plan', null);
        expect(decideOpenAt(false, deep, named.open_signals)).toEqual({ openAt: 'chunk', reason: 'heading' });
    });

    it('a swapped chunk missing from the pool gets no margin (heading-only)', () => {
        const deep = OPEN_JUMP_MIN_LINE + 1;
        const shown = { ...sc('a9', 'A.md', 0.9, ['Notes']), rank_chunk_id: 'a1' } as ScoredChunk;
        attachOpenSignals([shown], [sc('a1', 'A.md', 0.9), sc('b1', 'B.md', 0.1)], 'rollout', null);
        expect(shown.open_signals!.margin).toBeUndefined();
        expect(decideOpenAt(false, deep, shown.open_signals)).toEqual({ openAt: 'top', reason: 'not-distinct' });
    });

    it('the title H1 no longer makes every chunk a heading jump (lr photo export)', () => {
        const deep = OPEN_JUMP_MIN_LINE + 30;
        const r = {
            ...sc('a1', 'Projects/Photo Export in Lightroom.md', 0.82, ['Photo Export in Lightroom', 'Overview', 'Problem context']),
            start_line: deep,
        } as ScoredChunk;
        const pool = [r, sc('a2', 'Projects/Photo Export in Lightroom.md', 0.8)];
        attachOpenSignals([r], pool, 'lr photo export', SYN);
        expect(r.open_signals!.headingCov).toBeLessThan(0.5);
        expect(decideOpenAt(false, r.start_line, r.open_signals).openAt).toBe('top');
    });

    it('an empty pool leaves margin out', () => {
        const r = sc('a1', 'A.md', 0.9, ['Rollout']);
        attachOpenSignals([r], [], 'rollout', null);
        expect(r.open_signals).toEqual({ headingCov: 1 });
    });

    it('NaN scores are ignored in the pool and leave an own-NaN margin out', () => {
        const a = sc('a1', 'A.md', 0.9);
        const b = sc('b1', 'B.md', NaN);
        const pool = [a, b, sc('a2', 'A.md', NaN), sc('a3', 'A.md', 0.6), sc('c1', 'C.md', 0.2)];
        attachOpenSignals([a, b], pool, 'x', null);
        expect(a.open_signals!.margin).toBeCloseTo(0.3, 10);
        expect(b.open_signals!.margin).toBeUndefined();
    });

    it('an undefined start_line attaches signals and opens at the top', () => {
        const r = sc('a1', 'A.md', 0.9, ['Rollout']);
        attachOpenSignals([r], [r, sc('b1', 'B.md', 0.1)], 'rollout', null);
        expect(r.start_line).toBeUndefined();
        expect(decideOpenAt(false, r.start_line, r.open_signals)).toEqual({ openAt: 'top', reason: 'above-fold' });
    });

    it('works with synonyms off (titleSynonyms null)', () => {
        const r = sc('a1', 'A.md', 0.9, ['Lightroom', 'Photo Export']);
        attachOpenSignals([r], [r], 'lr photo export', null);
        expect(r.open_signals!.headingCov).toBeCloseTo(2 / 3, 10);
    });
});

describe('headingCoverage — title H1, prefix, stopwords, synonyms off', () => {
    const NAMES = ['Photo Export in Lightroom'];
    it('drops a heading_path[0] that restates the note title', () => {
        const path = ['Photo Export in Lightroom', 'Overview', 'Problem context'];
        expect(headingCoverage('lr photo export', path, SYN)).toBe(1); // old behavior, no names
        expect(headingCoverage('lr photo export', path, SYN, NAMES)).toBe(0);
        expect(headingCoverage('lr photo export', ['Photo Export in Lightroom'], SYN, NAMES)).toBe(0);
    });
    it('matches the H1 against aliases and synonym mates, and keeps a non-title H1', () => {
        expect(headingCoverage('rollout', ['Lightroom Photo Export', 'Rollout'], SYN, ['PE', 'Lightroom Photo Export'])).toBe(1);
        expect(headingCoverage('photo export', ['Lr Photo Export', 'Notes'], SYN, ['Lightroom Photo Export'])).toBe(0);
        expect(headingCoverage('photo export', ['Roadmap', 'Photo Export'], SYN, NAMES)).toBe(1);
    });
    it('a non-title H1 is a real section and still counts', () => {
        expect(headingCoverage('benchmarks results', ['Benchmarks', 'Results'], null, ['Seek Eval Plan'])).toBeGreaterThanOrEqual(0.5);
        const r = { chunk_id: 'p1', note_path: 'Seek Eval Plan.md', heading_path: ['Benchmarks', 'Results'], ranking_signals: { hybrid: 0.9 } } as unknown as ScoredChunk;
        attachOpenSignals([r], [r], 'benchmarks results', null);
        expect(r.open_signals!.headingCov).toBeGreaterThanOrEqual(0.5);
    });
    it('the final query token earns prefix credit, like the title gate', () => {
        expect(headingCoverage('photo exp', ['Photo Export'])).toBeCloseTo((1 + titlePrefixCredit(3, 6)) / 2, 10);
        expect(headingCoverage('exp photo', ['Photo Export'])).toBeCloseTo(1 / 2, 10); // only the LAST token prefixes
        expect(headingCoverage('ex', ['Export'])).toBe(0); // lone token under 3 chars never prefixes
    });
    it('an all-stopword query falls back to its literal tokens', () => {
        expect(headingCoverage('the it', ['The It Crowd'])).toBe(1);
        expect(headingCoverage('the', ['Overview'])).toBe(0);
    });
    it('synonyms off (null) counts literal tokens only', () => {
        expect(headingCoverage('lr photo export', ['Lightroom', 'Photo Export'], null)).toBeCloseTo(2 / 3, 10);
        expect(headingCoverage('lr photo export', ['Lightroom', 'Photo Export'], SYN)).toBe(1);
    });
});
