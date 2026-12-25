// What the first query after a restart reads, and what it does with a snapshot that is older
// than the index, written by an older build, or missing.
import { describe, it, expect, vi, afterEach } from 'vitest';
import { Platform } from 'obsidian';
import { Scenario, FakeVault } from './test-harness/scenario';
import { SearchOrchestrator, buildBm25Stamp } from './search';
import { IndexStore, type Bm25Record } from './index-store';
import { MultiFieldBM25 } from './bm25';
import { SIDECAR_FORMAT } from './sidecar';
import { expectationFor } from './sidecar-meta';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any
const priv = (o: SearchOrchestrator): Any => o as Any;
const fits = vi.spyOn(MultiFieldBM25.prototype, 'fitAsync');
const settle = (): Promise<void> => new Promise(ok => setTimeout(ok, 30));

async function indexed(): Promise<Scenario> {
    const s = new Scenario();
    await s.boot();
    for (let i = 0; i < 12; i++) s.vault.write(`n${i}.md`, `# Note ${i}\n\ngeneral words about gardening, tools and topic${i} here`, 1000 + i);
    await s.coldStart();
    await settle();          // the post-index warm, then its save
    return s;
}
// A new process on the same database.
async function restart(s: Scenario): Promise<SearchOrchestrator> {
    s.orch.dispose();
    const store = new IndexStore();
    const [prefix, scope] = s.store.dbName.split(/:(.*)/);
    await store.open(scope, prefix);
    s.store = store;
    const app = { vault: s.vault, metadataCache: { isUserIgnored: () => false, getFileCache: () => null } } as Any;
    s.orch = new SearchOrchestrator(app, store, s.embedder, { deviceId: 'test', append: async () => {}, appendError: async () => {} } as never, s.settings);
    fits.mockClear();
    return s.orch;
}
const paths = async (o: SearchOrchestrator, q: string): Promise<string[]> => (await o.search(q, 5)).results.map(r => r.note_path);
const lexical = (o: SearchOrchestrator, q: string): number => Math.max(0, ...priv(o).bm25Cache.getScores(q));

afterEach(() => { Object.assign(Platform, { isMobile: false }); });

describe('cold start', () => {
    it('loads the saved BM25 instead of refitting, with the same results', async () => {
        const s = await indexed();
        const before = (await s.orch.search('gardening topic7', 5)).results.map(r => [r.note_path, r.score]);
        const o = await restart(s);
        const after = (await o.search('gardening topic7', 5)).results.map(r => [r.note_path, r.score]);
        expect(after).toEqual(before);
        expect(fits).not.toHaveBeenCalled();
    });

    it('indexes the chunks a snapshot predates', async () => {
        const s = await indexed();
        const old = await s.store.getBm25();
        await s.create('late.md', '# Late\n\nan entry about zymurgy', 9000);
        await settle();
        await s.store.putBm25(old!.packed!, old!.stamp);      // the save after that edit never happened
        const o = await restart(s);
        expect((await paths(o, 'zymurgy'))[0]).toBe('late.md');
        expect(lexical(o, 'zymurgy')).toBeGreaterThan(0);
        expect(fits).not.toHaveBeenCalled();
    });

    it('refits over a record from the JSON build, then saves the new form', async () => {
        const s = await indexed();
        const stamp = buildBm25Stamp(await s.store.getMeta(), 12, s.settings);
        const json = priv(s.orch).bm25Cache.toJSON();
        const db: IDBDatabase = (s.store as Any).requireDb();
        for (const st of [stamp, { ...stamp, analyzerVersion: 'older' }]) {
            await new Promise<void>(ok => {
                const tx = db.transaction('bm25', 'readwrite');
                tx.objectStore('bm25').put({ json, stamp: st }, 'index');
                tx.oncomplete = () => ok();
            });
            const o = await restart(s);
            expect((await paths(o, 'topic3'))[0]).toBe('n3.md');
            expect(fits).toHaveBeenCalledTimes(1);
            await o.warmCaches('modal-open');
            await settle();
            expect((await s.store.getBm25() as Bm25Record).packed).toBeDefined();
        }
    });

    it('refits over a damaged record', async () => {
        const s = await indexed();
        const rec = (await s.store.getBm25())!;
        await s.store.putBm25({ ...rec.packed!, sid: rec.packed!.sid.slice(3) }, rec.stamp);
        const o = await restart(s);
        expect((await paths(o, 'topic3'))[0]).toBe('n3.md');
        expect(fits).toHaveBeenCalledTimes(1);
    });

    it('phone with the model unloaded: opening the modal loads, and never refits', async () => {
        const s = await indexed();
        Object.assign(Platform, { isMobile: true });
        (s.embedder as Any).loaded = false;
        let o = await restart(s);
        await o.warmCaches('delta');
        expect(priv(o).frameCache).toBeNull();                 // background work still builds nothing
        await o.warmCaches('modal-open');
        expect(priv(o).bm25Cache).not.toBeNull();
        const read = vi.spyOn(s.store, 'listAllMeta');
        await o.search('topic5', 5);
        expect(read).not.toHaveBeenCalled();

        await s.store.putBm25({ ...(await s.store.getBm25())!.packed!, codec: 0 }, {});
        o = await restart(s);
        await o.warmCaches('modal-open');
        expect(priv(o).frameCache).not.toBeNull();
        expect(priv(o).bm25Cache).toBeNull();
        expect(fits).not.toHaveBeenCalled();
    });

    it('desktop warm refits when the save is older than the last commit', async () => {
        const s = await indexed();
        const rec = (await s.store.getBm25())!;
        let o = await restart(s);
        await o.warmCaches('model-load');
        expect(fits).not.toHaveBeenCalled();
        await s.store.putBm25(rec.packed!, { ...(rec.stamp as object), lastIndexedAt: '2020-01-01T00:00:00.000Z' });
        o = await restart(s);
        await o.warmCaches('model-load');
        expect(fits).toHaveBeenCalledTimes(1);
    });

    it('a search during the warm joins its reads', async () => {
        const s = await indexed();
        const o = await restart(s);
        const meta = vi.spyOn(s.store, 'listAllMeta'), bm = vi.spyOn(s.store, 'getBm25');
        await Promise.all([o.warmCaches('modal-open'), o.search('topic2', 5)]);
        expect(meta).toHaveBeenCalledTimes(1);
        expect(bm).toHaveBeenCalledTimes(1);
    });
});

describe('BM25 artifact for other devices', () => {
    // The few adapter calls the artifact path makes, over a Map.
    function memAdapter(files: Map<string, Any>): Any {
        return {
            exists: async (p: string) => p === 'idx' || files.has(p), mkdir: async () => {}, stat: async () => null,
            list: async (d: string) => ({ files: [...files.keys()].filter(f => f.startsWith(`${d}/`)), folders: [] }),
            read: async (p: string) => files.get(p), write: async (p: string, v: string) => { files.set(p, v); },
            readBinary: async (p: string) => files.get(p), writeBinary: async (p: string, v: ArrayBuffer) => { files.set(p, v); },
            append: async (p: string, v: string) => { files.set(p, (files.get(p) ?? '') + v); },
            remove: async (p: string) => { files.delete(p); },
            rename: async (a: string, b: string) => { files.set(b, files.get(a)); files.delete(a); },
        };
    }
    it('is republished when the analyzer changes, and loads on a device with no snapshot', async () => {
        const s = await indexed();
        const files = new Map<string, Any>([['idx/bm25.test.json.gz', new ArrayBuffer(1)]]);
        (s.vault as FakeVault).adapter = memAdapter(files) as never;
        s.settings.sidecarEnabled = true;
        priv(s.orch).coord.indexDir = 'idx';
        files.set('idx/index.test.jsonl', '');
        files.set('idx/meta.test.json', JSON.stringify({ ...expectationFor(), format: SIDECAR_FORMAT, deviceId: 'test', lastFullReindex: '2026-01-01T00:00:00Z' }));
        const frame = await priv(s.orch).ensureFrame();
        await priv(s.orch).emitCrossDeviceBm25(frame.orderedChunks, false);
        expect(files.has('idx/bm25.test.bin.gz')).toBe(true);
        expect(files.has('idx/bm25.test.json.gz')).toBe(false);

        // A phone never publishes: a multi-MB write in the window where iOS may kill the app.
        const own = files.get('idx/bm25.test.bin.gz');
        files.delete('idx/bm25.test.bin.gz');
        Object.assign(Platform, { isMobile: true });
        await priv(s.orch).emitCrossDeviceBm25(frame.orderedChunks, true);
        expect(files.has('idx/bm25.test.bin.gz')).toBe(false);
        Object.assign(Platform, { isMobile: false });
        files.set('idx/bm25.test.bin.gz', own);

        // Same build again: nothing to do. File gone (a format wipe): publish.
        const published = files.get('idx/bm25.test.bin.gz');
        await priv(s.orch).emitCrossDeviceBm25(frame.orderedChunks, false);
        expect(files.get('idx/bm25.test.bin.gz')).toBe(published);
        files.delete('idx/bm25.test.bin.gz');
        await priv(s.orch).emitCrossDeviceBm25(frame.orderedChunks, false);
        expect(files.has('idx/bm25.test.bin.gz')).toBe(true);

        // Another analyzer: publish.
        files.delete('idx/bm25.test.bin.gz');
        await s.store.putBm25Published({ ...(await s.store.getBm25Published() as object), analyzerVersion: 'older' });
        await priv(s.orch).emitCrossDeviceBm25(frame.orderedChunks, false);
        expect(files.has('idx/bm25.test.bin.gz')).toBe(true);

        await new Promise<void>(ok => {
            const tx = (s.store as Any).requireDb().transaction('bm25', 'readwrite');
            tx.objectStore('bm25').clear();
            tx.oncomplete = () => ok();
        });
        const o = await restart(s);
        priv(o).coord.indexDir = 'idx';
        expect((await paths(o, 'topic8'))[0]).toBe('n8.md');
        expect(fits).not.toHaveBeenCalled();
    });
});
