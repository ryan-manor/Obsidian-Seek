import { describe, it, expect } from 'vitest';
import { buildPassageTerms } from './passage';
import { planTablePreviews, pickTableSentences, isStrongMatch } from './table-preview';
// @ts-expect-error — plain JS engine source, no declaration file.
import { TokenTable } from './wgsl-engine/token-table.js';
// @ts-expect-error — plain JS engine source, no declaration file.
import { createPreviewScorer } from './wgsl-engine/preview-scorer.js';

const df = (t: string): number => ({ heron: 0.001, river: 0.01, saw: 0.2 } as Record<string, number>)[t] ?? 0.01;
const plan = (q: string, texts: string[]) => planTablePreviews(q, texts, buildPassageTerms(q, df), df);

describe('planTablePreviews', () => {
    it('asks only for texts with no strong keyword sentence', () => {
        const strong = 'We walked far. A heron stood by the river.';
        const weak = 'We saw nothing. A tall grey bird was fishing.';
        expect(isStrongMatch(strong, buildPassageTerms('heron river', df))).toBe(true);
        const p = plan('saw heron river', [strong, weak])!;
        expect(p.targets.map(t => t.text)).toEqual([1]);
        expect(p.request.docs).toHaveLength(1);
    });

    it('a one-word query that matches is always strong', () => {
        expect(plan('saw', ['We saw it. It left.'])).toBeNull();
    });

    it('leaves out stopwords, single characters and sentences with nothing else', () => {
        const p = plan('grey bird', ['It is. The tall crane. Mud and x reeds.'])!;
        expect(p.targets[0].spans.map(s => s.start)).toEqual([7, 23]);
        expect(p.request.words).toEqual(['grey', 'bird', 'tall', 'crane', 'Mud', 'reeds']);
        expect(p.request.weights).toHaveLength(6);
    });

    it('skips link residue but keeps ordinary numbers', () => {
        const p = plan('grey bird', ['Good patio.\nmaps place Tropical data 4m2 3m1 1s0x8644b5d4a3221b15\nThe 2nd and 3rd floors were shut in 2026.'])!;
        expect(p.targets[0].spans.map(s => s.start)).toEqual([0, 66]);
    });

    it('is null when there is nothing to choose or nothing to choose by', () => {
        expect(plan('grey bird', ['Only one sentence here'])).toBeNull();
        expect(plan('grey bird', [''])).toBeNull();
        expect(plan('the of', ['First thing. Second thing.'])).toBeNull();
    });

    it('a word missing from the index gets a finite, high weight', () => {
        const p = planTablePreviews('zyx', ['One thing. Two things.'], [], () => 0)!;
        expect(p.request.weights.every(w => Number.isFinite(w) && w > 5)).toBe(true);
    });
});

describe('pickTableSentences', () => {
    const p = plan('grey bird', ['Tall crane. Muddy reeds. Cold morning.'])!;
    it('takes the best sentence, the earliest on a tie', () => {
        expect(pickTableSentences(p, [[0.1, 0.5, 0.5]]).get(0)).toBe(12);
        expect(pickTableSentences(p, [[-0.3, -0.1, -0.2]]).get(0)).toBe(12);
    });
    it('leaves a text out when its scores are missing, zero or NaN', () => {
        expect(pickTableSentences(p, []).size).toBe(0);
        expect(pickTableSentences(p, [[0, 0, 0]]).size).toBe(0);
        expect(pickTableSentences(p, [[NaN, NaN, NaN]]).size).toBe(0);
    });
});

describe('createPreviewScorer', () => {
    // 4 rows, 32 wide, one block, scale 1. Row r holds int4 value r+1 at position r.
    const H = 32;
    const emb = { hidden: H, blockSize: 32, hasZp: false, signed: true, vocab: 4 };
    const record = (id: number): Uint8Array => {
        const r = new Uint8Array(H / 2 + 4);
        r[id >> 1] = (id + 1) << (id & 1 ? 4 : 0);
        new DataView(r.buffer).setFloat32(H / 2, 1, true);
        return r;
    };
    const mk = (mean = new Float32Array(H)) => {
        const asked: string[] = [];
        const ids: Record<string, number[]> = { ' a': [0], ' b': [1], ' ab': [0, 1], '7': [2] };
        const table = new TokenTable(emb, { readRows: async (x: number[]) => x.map(record) }, { cacheRows: 8 });
        return { asked, score: createPreviewScorer({ table, mean, idsOf: (t: string) => { asked.push(t); return ids[t]; } }) };
    };

    it('is the cosine of the weighted row sums', async () => {
        const { score } = mk();
        // ab = row0 + row1 = (1, 2); a = (1, 0); weight of b is 0.5, so a+b = (1, 1).
        const [[same, a, mixed, none]] = await score({ words: ['a', 'b', 'ab'], weights: [1, 0.5, 1], query: [2], docs: [[[2], [0], [0, 1], []]] });
        expect(same).toBeCloseTo(1, 5);
        expect(a).toBeCloseTo(1 / Math.sqrt(5), 5);
        expect(mixed).toBeCloseTo(3 / Math.sqrt(10), 5);
        expect(none).toBe(0);
    });

    it('takes the mean off every row', async () => {
        const mean = new Float32Array(H);
        mean[0] = 1;   // row0 becomes zero
        const [[a]] = await mk(mean).score({ words: ['a', 'b'], weights: [1, 1], query: [0, 1], docs: [[[0]]] });
        expect(a).toBe(0);
    });

    it('tokenizes a word once, with a leading space unless it starts with a digit', async () => {
        const { score, asked } = mk();
        const req = { words: ['a', '7'], weights: [1, 1], query: [0], docs: [[[1]]] };
        await score(req);
        await score(req);
        expect(asked).toEqual([' a', '7']);
    });
});
