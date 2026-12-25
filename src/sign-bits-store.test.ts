// The local sign-bit store always equals signBitsFromInt8 of the int8 store: at every write,
// and after one start over a DB an older build filled with fp32-derived bits.
import 'fake-indexeddb/auto';
import { describe, it, expect } from 'vitest';
import { IndexStore } from './index-store';
import { packSignBits, signBitsFromInt8 } from './binary';
import { quantizeInt8 } from './quant';
import type { Chunk } from './types';

const chunk = (id: string): Chunk => ({
    chunk_id: id, note_path: `${id}.md`, title: id, content: id, heading_path: [], start_line: 0, end_line: 0,
    metadata: { tags: [], aliases: [], created: null, modified: null, properties: {} },
});
// Component 2 is a small negative that rounds to int8 0: fp32 sign 0, int8 sign 1.
const flips = Float32Array.of(1, -0.5, -0.001, 0.2);
const same = Float32Array.of(1, -0.5, 0.3, 0.2);

async function expectDerived(store: IndexStore): Promise<void> {
    const emb = await store.listAllEmbeddings(), bin = await store.listAllBinary();
    expect(bin.ids).toEqual(emb.ids);
    expect(bin.packed).toEqual(emb.vecs.map(v => signBitsFromInt8(v.q)));
}
// The stamp an older build never wrote.
const unstamp = (store: IndexStore): Promise<void> => new Promise((ok, no) => {
    const tx = (store as unknown as { db: IDBDatabase }).db.transaction('meta', 'readwrite');
    tx.objectStore('meta').delete('signSource');
    tx.oncomplete = () => ok(); tx.onerror = () => no(tx.error ?? new Error('tx'));
});

describe('sign bits follow the int8 rows', () => {
    it('putBatch derives them from int8, not fp32', async () => {
        const store = new IndexStore();
        await store.open('put');
        await store.putBatch([chunk('a'), chunk('b')], [flips, same]);
        expect(packSignBits(flips)).not.toEqual(signBitsFromInt8(quantizeInt8(flips).q));
        await expectDerived(store);
        expect(await store.backfillBinaryIfMissing()).toBe(0);
    });

    it('repacks an older build\'s fp32-derived rows once, and only the rows that differ', async () => {
        const store = new IndexStore();
        await store.open('old');
        await store.putBatchQuantized([chunk('a'), chunk('b')], [flips, same].map(v => ({ q: quantizeInt8(v), bin: packSignBits(v) })));
        await unstamp(store);
        expect(await store.backfillBinaryIfMissing()).toBe(1);
        await expectDerived(store);
        expect(await store.backfillBinaryIfMissing()).toBe(0);
    });
});
