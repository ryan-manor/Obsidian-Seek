// iOS aborts open transactions when it suspends the app. The store repeats the operation.
import 'fake-indexeddb/auto';
import { describe, it, expect, vi, afterEach, beforeEach } from 'vitest';
import { IndexStore, isSuspendAbort } from './index-store';
import type { Chunk } from './types';

const LOST = 'Attempt to get count from database without an in-progress transaction';
// What the page sees: the request fails, its error bubbles to the transaction, the transaction aborts.
function failing(real: IDBRequest, tx: IDBTransaction, message: string): IDBRequest {
    const err = Object.assign(new Error(message), { name: 'UnknownError' });
    const fake = { error: err, result: undefined, onsuccess: null, onerror: null } as unknown as { error: Error; onerror: ((e: unknown) => void) | null };
    real.onsuccess = () => {
        fake.onerror?.({ target: fake });
        (tx.onerror as ((e: unknown) => void) | null)?.({ target: fake });
        try { tx.abort(); } catch { /* already done */ }
    };
    return fake as unknown as IDBRequest;
}
function breakNext(times: number, method: 'count' | 'get' | 'put' | 'getAll', message = LOST): { left: () => number } {
    let left = times;
    const proto = IDBObjectStore.prototype as unknown as Record<string, (...a: unknown[]) => IDBRequest>;
    const real = proto[method];
    vi.spyOn(proto, method).mockImplementation(function (this: IDBObjectStore, ...a: unknown[]) {
        const r = real.apply(this, a);
        return left > 0 && left-- > 0 ? failing(r, this.transaction, message) : r;
    });
    return { left: () => left };
}
const chunk = (id: string): Chunk => ({ chunk_id: id, note_path: 'a.md', content: `body ${id}` }) as unknown as Chunk;
const tier = { q: { q: new Int8Array(4), s: 1 }, bin: new Uint8Array(1) };

describe('operations cut off by an iOS suspend', () => {
    let store: IndexStore;
    beforeEach(async () => {
        store = new IndexStore();
        await store.open(`s${Math.random()}`);
        await store.putBatchQuantized([chunk('a'), chunk('b')], [tier, tier], { note_path: 'a.md', mtimeMs: 1, chunk_ids: ['a', 'b'] });
    });
    afterEach(() => { vi.restoreAllMocks(); store.close(); });

    it('a read is repeated and succeeds', async () => {
        breakNext(1, 'count');
        expect(await store.count()).toEqual({ chunks: 2, embeddings: 2, binary: 2, files: 1 });
        vi.restoreAllMocks();
        breakNext(2, 'get');
        expect((await store.getFileRecord('a.md'))?.chunk_ids).toEqual(['a', 'b']);
        vi.restoreAllMocks();
        breakNext(1, 'getAll');
        expect((await store.listAllBinary()).ids).toEqual(['a', 'b']);   // no half-filled first try in the result
    });

    it('a write is repeated whole', async () => {
        breakNext(1, 'put', 'Attempt to store a record in an object store without an in-progress transaction');
        await store.putBatchQuantized([chunk('c')], [tier], { note_path: 'c.md', mtimeMs: 1, chunk_ids: ['c'] });
        expect(await store.count()).toEqual({ chunks: 3, embeddings: 3, binary: 3, files: 2 });
    });

    it('gives up after three repeats, with the original error', async () => {
        const f = breakNext(1000, 'get');
        await expect(store.getFileRecord('a.md')).rejects.toThrow('without an in-progress transaction');
        expect(1000 - f.left()).toBe(4);
    });

    it('any other error is not repeated, and a write reports its cause', async () => {
        const f = breakNext(1000, 'put', 'disk I/O error');
        await expect(store.putFileRecord({ note_path: 'x.md', mtimeMs: 1, chunk_ids: [] })).rejects.toThrow('disk I/O error');
        expect(1000 - f.left()).toBe(1);
    });

    it('recognizes the messages WebKit uses', () => {
        expect(isSuspendAbort(new Error(LOST))).toBe(true);
        expect(isSuspendAbort(new Error('Transaction was aborted while its process was suspended'))).toBe(true);
        expect(isSuspendAbort(new Error('Attempt to commit transaction that is not running'))).toBe(true);
        expect(isSuspendAbort(new Error('IndexStore not opened'))).toBe(false);
        expect(isSuspendAbort(null)).toBe(false);
    });
});
