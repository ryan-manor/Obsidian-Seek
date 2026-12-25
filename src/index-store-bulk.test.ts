import 'fake-indexeddb/auto';
import { describe, it, expect, beforeAll } from 'vitest';
import { IndexStore } from './index-store';
import type { Chunk } from './types';
import type { QuantVec } from './quant';

// More rows than one read page (4096), so the page seam is covered.
const N = 5000;
const id = (i: number): string => ((i * 2654435761) >>> 0).toString(16).padStart(8, '0');
const chunk = (i: number): Chunk => ({
    chunk_id: id(i), note_path: `n${i}.md`, title: `t${i}`, content: `body ${i}`, heading_path: [], start_line: 0, end_line: 0,
    metadata: { tags: [], aliases: [], created: null, modified: null, properties: {} },
});
const tier = (i: number): { q: QuantVec; bin: Uint8Array } => ({ q: { q: Int8Array.of(i & 63, 1, 2, 3, 4, 5, 6, 7), s: i }, bin: Uint8Array.of(i & 255) });

describe('bulk store reads', () => {
    const store = new IndexStore();
    const sorted = Array.from({ length: N }, (_, i) => i).sort((a, b) => (id(a) < id(b) ? -1 : 1));
    beforeAll(async () => {
        await store.open('bulk');
        const all = Array.from({ length: N }, (_, i) => i);
        await store.putBatchQuantized(all.map(chunk), all.map(tier));
    });

    it('listAllBinary returns every row once, in key order, across pages', async () => {
        const { ids, packed } = await store.listAllBinary();
        expect(ids).toEqual(sorted.map(id));
        expect(packed.map(p => p[0])).toEqual(sorted.map(i => i & 255));
    });

    it('listAllEmbeddings keeps ids and vectors aligned', async () => {
        const { ids, vecs } = await store.listAllEmbeddings();
        expect(ids).toEqual(sorted.map(id));
        expect(vecs.map(v => v.s)).toEqual(sorted);
    });

    it('getBodiesMap gives the same answer by bulk read and by seek', async () => {
        const most = Array.from({ length: 2000 }, (_, i) => id(i));
        const few = most.slice(0, 40);
        const bulk = await store.getBodiesMap([...most, 'missing']);
        expect(bulk.size).toBe(2000);
        expect(bulk.get(id(7))).toBe('body 7');
        const seek = await store.getBodiesMap(few);
        expect([...seek].sort()).toEqual([...bulk].filter(([k]) => few.includes(k)).sort());
    });

    it('reads an empty store', async () => {
        const empty = new IndexStore();
        await empty.open('bulk-empty');
        expect(await empty.listAllBinary()).toEqual({ ids: [], packed: [] });
    });
});
