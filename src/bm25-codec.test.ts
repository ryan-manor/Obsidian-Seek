import { describe, it, expect } from 'vitest';
import { MultiFieldBM25, FUZZY_BY_LENGTH, PREFIX_LAST_TOKEN } from './bm25';
import { BM25F_PARAMS } from './bm25f';
import { packedFromBytes, packedToBytes, PackedPostings, type PackedBm25 } from './bm25-codec';
import type { Chunk } from './types';

const WORDS = ('search searches searching sea season index indexes indexing note notes notebook planning planned plan weekly week '
    + 'granite embedding embeddings sport sports coupe car cars café naïve will the bmw 2026 fy27 東京 検索 obsidian plugin plugins').split(' ');
// Deterministic pseudo-random corpus: enough terms to give the radix tree real branching.
function corpus(n: number, seed = 7): Chunk[] {
    let x = seed;
    const r = (k: number): number => { x = (x * 1103515245 + 12345) & 0x7fffffff; return (x >>> 8) % k; };
    return Array.from({ length: n }, (_, i) => ({
        chunk_id: `c${i}`, note_path: `n${i}.md`, title: `${WORDS[r(WORDS.length)]} ${WORDS[r(WORDS.length)]} > H`,
        content: Array.from({ length: 5 + r(40) }, () => r(4) ? WORDS[r(WORDS.length)] : `w${r(300).toString(36)}`).join(' '),
        heading_path: r(2) ? [WORDS[r(WORDS.length)]] : [], start_line: 0, end_line: 0,
        metadata: { tags: r(3) ? [] : ['work'], aliases: r(5) ? [] : ['Will'], created: null, modified: null, properties: (r(2) ? { place: WORDS[r(WORDS.length)] } : {}) as Record<string, string> },
    }));
}
const OPTS = { searchableProperties: true, headingsField: true };
const bodiesOf = (c: Chunk[]): Map<string, string> => new Map(c.map(x => [x.chunk_id, x.content]));
const fit = (c: Chunk[]): MultiFieldBM25 => new MultiFieldBM25().fit(c, bodiesOf(c), OPTS);
const QUERIES = ['search', 'searhc notes', 'weekly plan', 'gran', 'cafe', 'will', '検索', 'sports coupe car', 'w5 w1a indx', 'zzzz', 'fy27 plannign'];

function expectSame(a: MultiFieldBM25, b: MultiFieldBM25): void {
    for (const q of QUERIES) for (const bm25f of [undefined, BM25F_PARAMS]) {
        const o = { fuzzy: FUZZY_BY_LENGTH, prefix: PREFIX_LAST_TOKEN, ...(bm25f && { bm25f }) };
        const [x, y] = [a.getScoresWithCoverage(q, o), b.getScoresWithCoverage(q, o)];
        expect(Array.from(y.scores), q).toEqual(Array.from(x.scores));
        expect(Array.from(y.coverage), q).toEqual(Array.from(x.coverage));
        expect(y.bound, q).toBe(x.bound);
    }
}
const reload = (m: MultiFieldBM25, c: Chunk[]): MultiFieldBM25 => new MultiFieldBM25().fromPacked(structuredClone(m.toPacked()!), c, OPTS);

describe('packed BM25 snapshot', () => {
    it('scores exactly like the index it was saved from', () => {
        const c = corpus(200);
        expectSame(fit(c), reload(fit(c), c));
    });

    it('holds the same index as the JSON form', () => {
        const c = corpus(80);
        expect(JSON.parse(reload(fit(c), c).toJSON())).toEqual(JSON.parse(fit(c).toJSON()));
    });

    it('carries the BM25F lengths it would otherwise recompute', () => {
        const c = corpus(80);
        const [a, b] = [fit(c).bm25fStats()!, reload(fit(c), c).bm25fStats()!];
        expect(b.avgLen).toEqual(a.avgLen);
        for (let i = 0; i < 80; i++) for (const f of Object.keys(a.avgLen)) expect(b.lenOf(i, f)).toBe(a.lenOf(i, f));
    });

    it('takes incremental adds and removes after loading, and saves again', () => {
        const c = corpus(120), extra = corpus(10, 99).map((x, i) => ({ ...x, chunk_id: `x${i}` }));
        const live = fit(c), loaded = reload(live, c);
        for (const m of [live, loaded]) {
            for (const e of extra) m.add(e, e.content);
            for (const d of c.slice(3, 9)) m.removeExact(d, d.content);
        }
        expectSame(live, loaded);
        const rows = [...c, ...extra];
        expectSame(reload(live, rows), reload(loaded, rows));
    });

    it('leaves untouched terms packed', () => {
        const c = corpus(50), m = reload(fit(c), c);
        m.getScores('weekly', { bm25f: BM25F_PARAMS });
        const index = (m as unknown as { mini: { _index: Iterable<[string, PackedPostings]> } }).mini._index;
        const all = [...index];
        expect(all.length).toBeGreaterThan(50);
        expect(all.filter(([, v]) => v.packed === null).map(([t]) => t)).toEqual(['weekly']);
    });

    it('survives the one-buffer form', () => {
        const c = corpus(60), p = fit(c).toPacked()!;
        const back = packedFromBytes(packedToBytes(p, { stamp: { a: 1 } }).buffer as ArrayBuffer);
        expect(back.extra).toEqual({ stamp: { a: 1 } });
        expect(back.packed).toEqual(p);
    });

    it('refuses a damaged record or another codec version', () => {
        const c = corpus(20), p = fit(c).toPacked()!;
        const load = (q: PackedBm25) => () => new MultiFieldBM25().fromPacked(q, c, OPTS);
        expect(load({ ...p, codec: 99 })).toThrow();
        expect(load({ ...p, sid: p.sid.slice(1) })).toThrow();
        expect(load({ ...p, fanout: p.fanout.slice(0, -1) })).toThrow();
        expect(() => packedFromBytes(packedToBytes(p, {}).slice(0, 400).buffer as ArrayBuffer)).toThrow();
    });

    it('handles an empty index', () => {
        const m = reload(fit([]), []);
        expect(m.getScores('x').length).toBe(0);
    });
});
