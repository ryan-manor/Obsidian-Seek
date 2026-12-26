// When an edit reaches the index: vault event → queue → debounce → flush, against the
// real plugin, orchestrator and store.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { Platform } from 'obsidian';
import { LivePlugin, MIN } from './test-harness/live-plugin';

const NOTES = {
    'a.md': 'alpha note about sourdough hydration',
    'b.md': 'beta note about concert setlists',
    'c.md': 'gamma note about camera sensors',
};
let h: LivePlugin;
beforeEach(async () => { h = new LivePlugin(); await h.start(NOTES); });
afterEach(async () => { Platform.isMobile = false; await h.stop(); });

describe('edits', () => {
    it('an outside change is indexed after the 5-minute idle window, not before', async () => {
        h.write('a.md', 'alpha rewritten about marine biology');
        await h.wait(4 * MIN);
        expect(await h.indexed('a.md')).toContain('sourdough');
        await h.wait(1 * MIN);
        expect(await h.indexed('a.md')).toContain('marine biology');
        expect(await h.indexed('a.md')).not.toContain('sourdough');
        expect(h.errors).toEqual([]);
    });

    it('a note renamed while it is being embedded leaves nothing under the old name', async () => {
        const embedBatch = h.s.embedder.embedBatch;
        let renamed = false;
        h.s.embedder.embedBatch = async (...a: Parameters<typeof embedBatch>) => {
            if (!renamed) {
                renamed = true;
                const f = h.s.vault.getAbstractFileByPath('new.md')!;
                h.rename('new.md', 'moved.md');
                f.path = 'moved.md';   // Obsidian updates the TFile in place
            }
            return embedBatch(...a);
        };
        h.write('new.md', 'delta note about alpine gardening');
        await h.wait(5 * MIN);
        await h.wait(15 * MIN);
        expect(renamed).toBe(true);
        expect(await h.indexed('new.md')).toBeNull();
        expect(await h.indexed('moved.md')).toContain('alpine gardening');
    });

    it('a new note is indexed', async () => {
        h.write('new.md', 'delta note about alpine gardening');
        await h.wait(5 * MIN);
        expect(await h.indexed('new.md')).toContain('alpine gardening');
    });

    it('a trickle of changes cannot postpone the flush past 15 minutes', async () => {
        for (let i = 0; i < 4; i++) { h.write('a.md', `alpha revision ${i}`); await h.wait(4 * MIN); }
        expect(await h.indexed('a.md')).toContain('revision 3');
    });

    it('the open note waits until you leave it', async () => {
        h.focus('a.md');
        h.write('a.md', 'alpha rewritten about marine biology');
        await h.wait(10 * MIN);
        expect(h.embedded).toEqual([]);
        h.focus('b.md');
        await h.wait(5 * MIN);
        expect(await h.indexed('a.md')).toContain('marine biology');
    });

    it('leaving the app indexes the open note at once', async () => {
        h.focus('a.md');
        h.write('a.md', 'alpha rewritten about marine biology');
        h.blur();
        await h.wait(0);
        expect(await h.indexed('a.md')).toContain('marine biology');
    });

    it('a sync that only moves the modified time embeds nothing', async () => {
        h.restamp('a.md'); h.restamp('b.md');
        await h.wait(15 * MIN);
        expect(h.embedded).toEqual([]);
    });

    it('a second edit made while the first is embedding is indexed too', async () => {
        const embed = h.s.embedder.embedBatch;
        h.s.embedder.embedBatch = async (...a: Parameters<typeof embed>) => {
            h.s.embedder.embedBatch = embed;
            h.write('a.md', 'alpha second edit about glaciers');
            await h.settle();
            return embed(...a);
        };
        h.write('a.md', 'alpha first edit about volcanoes');
        await h.wait(5 * MIN);
        await h.wait(5 * MIN);
        expect(await h.indexed('a.md')).toContain('glaciers');
    });

    it('a flush that fails is logged and the edit goes out with the next one', async () => {
        vi.spyOn(h.s.orch, 'reindexDelta').mockRejectedValueOnce(new Error('disk full'));
        h.write('a.md', 'alpha rewritten about marine biology');
        await h.wait(5 * MIN);
        expect(h.errors).toEqual(['flushDirty']);
        expect(await h.indexed('a.md')).toContain('sourdough');
        h.blur();
        await h.wait(0);
        expect(await h.indexed('a.md')).toContain('marine biology');
    });
});

describe('deletes and renames', () => {
    it('apply within seconds and do not re-embed a renamed note', async () => {
        h.remove('b.md');
        h.rename('a.md', 'moved.md');
        await h.wait(1500);
        expect(await h.indexed('b.md')).toBeNull();
        expect(await h.indexed('a.md')).toBeNull();
        expect(await h.indexed('moved.md')).toContain('sourdough');
    });

    it('a timer that fires during a flush is not lost', async () => {
        const real = h.s.orch.reindexDelta.bind(h.s.orch);
        let release = (): void => {};
        const gate = new Promise<void>(r => { release = r; });
        vi.spyOn(h.s.orch, 'reindexDelta').mockImplementationOnce(async (...a) => { await gate; return real(...a); });
        h.remove('b.md');
        await h.wait(1500);
        h.remove('c.md');
        await h.wait(1500);          // fires while the first flush is still running
        release();
        await h.settle();
        expect(await h.indexed('b.md')).toBeNull();
        expect(await h.indexed('c.md')).toContain('camera');
        await h.wait(5 * MIN);
        expect(await h.indexed('c.md')).toBeNull();
    });
});

describe('when the model is not loaded', () => {
    describe('a phone on the CPU with a mostly unindexed vault', () => {
        const device = (d: string): void => { (h.s.embedder as unknown as { device: string }).device = d; };
        const addUnindexed = (): void => { for (let i = 0; i < 60; i++) h.s.vault.write(`n${i}.md`, `unindexed note ${i}`, 2_000_000_000_000 + i); };
        const search = async (): Promise<void> => { h.p.catchUpPending = true; h.p.onQueryInFlight(true); h.p.onQueryInFlight(false); await h.wait(0); };
        beforeEach(() => { Platform.isMobile = true; device('wasm'); });

        it('does not start the index by itself, and lets the model unload', async () => {
            addUnindexed();
            await search();
            expect(h.embedded).toEqual([]);
            expect(h.p.catchUpPending).toBe(false);
            device('webgpu');
            await search();
            expect((await h.s.store.count()).files).toBe(63);
            expect(h.errors).toEqual([]);
        });
        it('still indexes an edit to an indexed note', async () => {
            addUnindexed();
            h.setLoaded(false);
            h.write('a.md', 'alpha rewritten about marine biology');
            await h.wait(5 * MIN);
            h.setLoaded(true);
            await search();
            expect(await h.indexed('a.md')).toContain('marine biology');
            expect(h.embedded).toHaveLength(1);
        });
        it('does not index notes that arrive in bulk while the model is loaded', async () => {
            for (let i = 0; i < 60; i++) h.write(`n${i}.md`, `synced note ${i}`);
            await h.wait(6 * MIN);
            expect(h.embedded).toEqual([]);
        });
        it('does not loop on a due commit retry', async () => {
            addUnindexed();
            const mtime = h.s.vault.getAbstractFileByPath('n0.md')!.stat.mtime;
            (h.s.orch as unknown as { commitFailures: Map<string, object> }).commitFailures.set('n0.md', { attempts: 1, until: Date.now() - 1, mtime });
            const diffs = vi.spyOn(h.s.orch, 'computeDelta');
            await search();
            for (let i = 0; i < 10; i++) await h.wait(1000);
            expect(diffs.mock.calls.length).toBeLessThanOrEqual(2);
        });
        it('retries a failed commit of an indexed note without waiting for a search', async () => {
            addUnindexed();
            const put = h.s.store.putBatchQuantized.bind(h.s.store);
            let failed = 0;
            h.s.store.putBatchQuantized = async (...a: Parameters<typeof put>) => {
                if (failed++ === 0) throw new DOMException('aborted', 'AbortError');
                return put(...a);
            };
            h.setLoaded(false);
            h.write('a.md', 'alpha rewritten about marine biology');
            await h.wait(5 * MIN);
            h.setLoaded(true);
            await search();
            expect(failed).toBe(1);
            await h.wait(2 * MIN);
            expect(await h.indexed('a.md')).toContain('marine biology');
            expect(h.p.catchUpPending).toBe(false);
        });
        it('indexes everything when the user starts it', async () => {
            addUnindexed();
            await search();
            const run = h.p.runFullReindex({ skipConfirm: true });
            await h.settle();
            expect(await run).toBe(true);
            expect((await h.s.store.count()).files).toBe(63);
        });
    });

    it('a phone applies deletes, holds edits, and indexes them once a search loads the model', async () => {
        Platform.isMobile = true;
        h.setLoaded(false);
        h.write('a.md', 'alpha rewritten about marine biology');
        h.remove('b.md');
        await h.wait(5 * MIN);
        expect(h.load).not.toHaveBeenCalled();
        expect(await h.indexed('b.md')).toBeNull();
        expect(await h.indexed('a.md')).toContain('sourdough');   // old text stays searchable

        h.p.onQueryInFlight(true);
        h.setLoaded(true);
        h.p.onQueryInFlight(false);
        await h.wait(0);
        expect(await h.indexed('a.md')).toContain('marine biology');
    });

    it('a desktop loads it for a small edit', async () => {
        h.setLoaded(false);
        h.write('a.md', 'alpha rewritten about marine biology');
        await h.wait(5 * MIN);
        expect(h.load).toHaveBeenCalledTimes(1);
        expect(await h.indexed('a.md')).toContain('marine biology');
    });

    it('a desktop does not load it for a bulk import, and keeps the notes pending', async () => {
        h.setLoaded(false);
        for (let i = 0; i < 51; i++) h.write(`import/${i}.md`, `imported note ${i} about topic${i}`);
        await h.wait(5 * MIN);
        expect(h.load).not.toHaveBeenCalled();
        expect(h.p.catchUpPending).toBe(true);
        expect(await h.indexed('import/0.md')).toBeNull();
    });

    it('keyword-only search still applies deletes and holds edits', async () => {
        h.setLoaded(false);
        h.p.textOnly = { error: 'no engine' };
        h.write('a.md', 'alpha rewritten about marine biology');
        h.remove('b.md');
        await h.wait(5 * MIN);
        expect(h.load).not.toHaveBeenCalled();
        expect(await h.indexed('b.md')).toBeNull();
        expect(await h.indexed('a.md')).toContain('sourdough');
        expect(h.p.catchUpPending).toBe(true);
    });
});

describe('around searches and rebuilds', () => {
    it('an edit waits for a running query, then goes in', async () => {
        h.p.onQueryInFlight(true);
        h.write('a.md', 'alpha rewritten about marine biology');
        await h.wait(5 * MIN);
        expect(await h.indexed('a.md')).toContain('sourdough');
        h.p.onQueryInFlight(false);
        await h.wait(0);
        expect(await h.indexed('a.md')).toContain('marine biology');
    });

    it('a bulk import is indexed in one pass', async () => {
        for (let i = 0; i < 51; i++) h.write(`import/${i}.md`, `imported note ${i} about topic${i}`);
        await h.wait(5 * MIN);
        expect(await h.indexed('import/50.md')).toContain('topic50');
        expect(h.p.incrementalWork).toBeNull();
    });

    it('an edit made during a full reindex, after its note was done, is indexed afterwards', async () => {
        const all = h.s.orch.reindexAll.bind(h.s.orch);
        vi.spyOn(h.s.orch, 'reindexAll').mockImplementationOnce(async (...a) => {
            const r = await all(...a);
            h.write('a.md', 'alpha rewritten about marine biology');
            await h.settle();
            return r;
        });
        const done = h.p.runFullReindex({ skipConfirm: true });
        await h.wait(0);
        expect(await done).toBe(true);
        await h.wait(5 * MIN);
        expect(await h.indexed('a.md')).toContain('marine biology');
    });
});

describe('the queue', () => {
    it('is empty after a flush: leaving the app again does no work', async () => {
        const delta = vi.spyOn(h.s.orch, 'reindexDelta');
        h.write('a.md', 'alpha rewritten about marine biology');
        h.remove('b.md');
        expect(h.p.flushQueue.pending).toBe(true);
        await h.wait(1500);          // the delete's flush takes the edit along
        await h.wait(5 * MIN);
        expect(h.p.flushQueue.pending).toBe(false);
        delta.mockClear();
        h.blur();
        await h.wait(0);
        expect(delta).not.toHaveBeenCalled();
    });

    it('each edit restarts the idle window', async () => {
        h.write('a.md', 'alpha first edit about volcanoes');
        await h.wait(4 * MIN);
        h.write('b.md', 'beta edit about festivals');
        await h.wait(4 * MIN);
        expect(h.embedded).toEqual([]);
        await h.wait(1 * MIN);
        expect(await h.indexed('a.md')).toContain('volcanoes');
        expect(await h.indexed('b.md')).toContain('festivals');
    });

    it('an edit long after the last flush gets a full idle window again', async () => {
        h.write('a.md', 'alpha first edit about volcanoes');
        await h.wait(25 * MIN);
        h.write('a.md', 'alpha second edit about glaciers');
        await h.wait(4 * MIN);
        expect(await h.indexed('a.md')).toContain('volcanoes');
        await h.wait(1 * MIN);
        expect(await h.indexed('a.md')).toContain('glaciers');
    });

    it('a burst of deletes is one flush', async () => {
        const delta = vi.spyOn(h.s.orch, 'reindexDelta');
        h.remove('a.md');
        await h.wait(1000);
        h.remove('b.md');
        await h.wait(1500);
        expect(delta).toHaveBeenCalledTimes(1);
        expect(delta.mock.calls[0][1]).toEqual(['a.md', 'b.md']);
    });

    it('a note edited and then deleted is only deleted', async () => {
        const delta = vi.spyOn(h.s.orch, 'reindexDelta');
        h.write('a.md', 'alpha rewritten about marine biology');
        await h.settle();
        h.remove('a.md');
        await h.wait(1500);
        expect(delta.mock.calls[0].slice(0, 2)).toEqual([[], ['a.md']]);
    });

    it.each([['a note in an ignored folder', 'Ignored/x.md'], ['an attachment', 'photo.png']])('never holds %s', async (_n, path) => {
        const { metadataCache } = (h.s.orch as unknown as { app: { metadataCache: object } }).app;
        Object.assign(metadataCache, { isUserIgnored: (p: string) => p.startsWith('Ignored/') });
        h.s.vault.write(path, 'x', 1);
        h.focus(path);
        h.focus('a.md');
        await h.settle();
        expect(h.p.flushQueue.pending).toBe(false);
    });

    it('stops with the plugin', async () => {
        const delta = vi.spyOn(h.s.orch, 'reindexDelta');
        h.write('a.md', 'alpha rewritten about marine biology');
        h.remove('b.md');
        await h.settle();
        h.p.flushQueue.dispose();
        await h.wait(15 * MIN);
        expect(delta).not.toHaveBeenCalled();
    });

    it('reports what it is indexing while it runs, and nothing after', async () => {
        const real = h.s.orch.reindexDelta.bind(h.s.orch);
        let during: unknown;
        vi.spyOn(h.s.orch, 'reindexDelta').mockImplementationOnce(async (...a) => {
            during = [h.p.isIndexing, h.p.incrementalWork, h.p.flushQueue.flushing];
            return real(...a);
        });
        h.write('a.md', 'alpha rewritten about marine biology');
        await h.wait(5 * MIN);
        expect(during).toEqual([true, { files: 1 }, true]);
        expect([h.p.isIndexing, h.p.incrementalWork, h.p.flushQueue.flushing]).toEqual([false, null, false]);
    });
});

describe('held-back embeds', () => {
    it('deletes still apply when this flush finds that no engine loads', async () => {
        h.setLoaded(false);
        h.load.mockImplementationOnce(async () => { h.p.textOnly = { error: 'no engine' }; throw new Error('no engine'); });
        h.write('a.md', 'alpha rewritten about marine biology');
        h.remove('b.md');
        await h.wait(5 * MIN);
        expect(await h.indexed('b.md')).toBeNull();
        expect(await h.indexed('a.md')).toContain('sourdough');
        expect(h.p.catchUpPending).toBe(true);
    });

    it('a load that fails for another reason keeps the whole flush queued', async () => {
        h.setLoaded(false);
        h.load.mockRejectedValue(Object.assign(new Error('disposed'), { code: 'DISPOSED' }));
        h.write('a.md', 'alpha rewritten about marine biology');
        await h.wait(5 * MIN);
        expect(h.errors).toContain('flushDirty');
        expect(h.p.flushQueue.pending).toBe(true);
    });

    it('a phone embeds nothing while another device has a newer index', async () => {
        Platform.isMobile = true;
        vi.spyOn(h.s.orch, 'peerAhead', 'get').mockReturnValue(true);
        h.write('a.md', 'alpha rewritten about marine biology');
        await h.wait(5 * MIN);
        expect(h.embedded).toEqual([]);
        expect(h.p.catchUpPending).toBe(true);
    });

    it('a delete alone leaves nothing pending', async () => {
        Platform.isMobile = true;
        h.setLoaded(false);
        h.remove('b.md');
        await h.wait(1500);
        expect(h.p.catchUpPending).toBe(false);
    });

    it('a bulk import interrupted by a query finishes after it', async () => {
        const embed = h.s.embedder.embedBatch;
        h.s.embedder.embedBatch = async (...a: Parameters<typeof embed>) => {
            h.s.embedder.embedBatch = embed;
            h.p.onQueryInFlight(true);
            return embed(...a);
        };
        for (let i = 0; i < 51; i++) h.write(`import/${i}.md`, `imported note ${i} about topic${i}`);
        await h.wait(5 * MIN);
        expect(h.p.catchUpPending).toBe(true);
        h.p.onQueryInFlight(false);
        await h.wait(0);
        for (const i of [0, 25, 50]) expect(await h.indexed(`import/${i}.md`)).toContain(`topic${i}`);
    });
});

describe('edits during a full reindex', () => {
    const during = async (pass: 'completes' | 'fails'): Promise<void> => {
        const all = h.s.orch.reindexAll.bind(h.s.orch);
        vi.spyOn(h.s.orch, 'reindexAll').mockImplementationOnce(async (...a) => {
            h.write('a.md', 'alpha rewritten about marine biology');
            await h.settle();
            if (pass === 'fails') throw new Error('disk full');
            return all(...a);
        });
        const done = h.p.runFullReindex({ skipConfirm: true });
        await h.wait(0);
        await done;
        await h.settle();
    };

    it('are not indexed twice when the pass already covered them', async () => {
        await during('completes');
        expect(await h.indexed('a.md')).toContain('marine biology');
        expect(h.p.flushQueue.pending).toBe(false);
    });

    it('are left to the whole-vault check when the pass fails', async () => {
        await during('fails');
        expect(h.p.flushQueue.pending).toBe(false);
        h.write('b.md', 'beta edit about festivals');       // the queue takes edits again
        await h.settle();
        expect(h.p.flushQueue.pending).toBe(true);
    });
});
