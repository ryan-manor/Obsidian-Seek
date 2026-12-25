// Two index dispatches in flight (search.ts flushBucket, platform.ts embedPipelineDepth):
// desktop Jina on the Seek engine sends the next dispatch while the last one is still out.
// What must hold: at most two are out at once, the index is the one a serial pass builds,
// a recycle that disposes the dispatch sent early re-sends it instead of unwinding the
// pass, and a real teardown still unwinds.
import 'fake-indexeddb/auto';
import { afterEach, describe, it, expect, vi } from 'vitest';
import { Platform } from 'obsidian';
import { ACTIVE_MODEL_SPEC } from './model-registry';
import { Scenario } from './test-harness/scenario';

const engine = ACTIVE_MODEL_SPEC.engine, isMobile = Platform.isMobile;
let s: Scenario | null = null;
afterEach(async () => { ACTIVE_MODEL_SPEC.engine = engine; Platform.isMobile = isMobile; await s?.teardown(); s = null; });

// `notes` one-chunk notes of 500 tokens each: four to a 2048-row dispatch.
async function boot(notes: number, seekEngine = true): Promise<Scenario> {
    ACTIVE_MODEL_SPEC.engine = 'jina';
    Platform.isMobile = false;
    s = new Scenario();
    await s.boot();
    if (seekEngine) (s.embedder as unknown as { engine: string }).engine = 'wgsl';
    for (let i = 0; i < notes; i++) s.vault.write(`n${String(i).padStart(2, '0')}.md`, `note ${i} about sourdough starters and baking, number ${i}`, 1000);
    s.embedder.tokenCounts = (async (texts: string[]) => texts.map(() => 500)) as typeof s.embedder.tokenCounts;
    return s;
}
const tick = (ms = 2): Promise<void> => new Promise(r => setTimeout(r, ms));

// Wrap embedBatch so every dispatch takes a few timer ticks; reports the most out at once.
function slowDispatches(sc: Scenario): { max: number; calls: number } {
    const seen = { max: 0, calls: 0 };
    let out = 0;
    const real = sc.embedder.embedBatch.bind(sc.embedder);
    sc.embedder.embedBatch = (async (t: string[]) => {
        seen.calls++;
        seen.max = Math.max(seen.max, ++out);
        try { await tick(); return await real(t); } finally { out--; }
    }) as typeof sc.embedder.embedBatch;
    return seen;
}
// Every note's chunk ids, and every stored vector by chunk id.
const indexed = async (sc: Scenario): Promise<{ files: Array<[string, string[]]>; vecs: Array<[string, number[]]> }> => {
    const files: Array<[string, string[]]> = [];
    for (const f of sc.vault.getMarkdownFiles()) files.push([f.path, (await sc.store.getFileRecord(f.path))?.chunk_ids ?? []]);
    const all = await sc.store.listAllEmbeddings();
    const vecs = all.ids.map((id, i): [string, number[]] => [id, Array.from(all.vecs[i].q)]);
    return { files: files.sort((a, b) => a[0].localeCompare(b[0])), vecs: vecs.sort((a, b) => a[0].localeCompare(b[0])) };
};
const allIndexed = async (sc: Scenario): Promise<boolean> => (await indexed(sc)).files.every(([, ids]) => ids.length > 0);
// A recycle as the embedder does it: every RPC out is rejected as the iframe goes, and
// for `ms` the model is not loaded, so embeds and token counts throw.
function realisticRecycle(sc: Scenario, ms = 30, countMs = 10): { recycle: ReturnType<typeof vi.fn>; out: Set<(e: unknown) => void>; down: () => boolean } {
    const out = new Set<(e: unknown) => void>();
    let down = false;
    const counts = sc.embedder.tokenCounts.bind(sc.embedder);
    let gen = 0;
    sc.embedder.tokenCounts = (async (t: string[]) => {
        if (down) throw new Error('Neither model nor tokenizer loaded.');
        // A round trip: rejected if the iframe is disposed while it is out.
        const sent = gen;
        await tick(countMs);
        if (sent !== gen) throw Object.assign(new Error('iframe disposed'), { code: 'DISPOSED' });
        return counts(t);
    }) as typeof sc.embedder.tokenCounts;
    const recycle = vi.fn(async () => {
        down = true;
        gen++;
        for (const reject of out) reject(Object.assign(new Error('iframe disposed'), { code: 'DISPOSED' }));
        out.clear();
        await tick(ms);
        down = false;
    });
    sc.embedder.recycle = recycle as never;
    return { recycle, out, down: () => down };
}

describe('two index dispatches in flight', () => {
    it('keeps two out at once on the Seek engine, and one on the CPU rung', async () => {
        const two = slowDispatches(await boot(24));
        await s!.orch.reindexAll();
        expect(two.calls).toBe(6);
        expect(two.max).toBe(2);
        await s!.teardown();

        const one = slowDispatches(await boot(24, false));
        await s!.orch.reindexAll();
        expect(one.calls).toBe(12);   // the 1024-row flush
        expect(one.max).toBe(1);
    });

    it('builds the index a serial pass builds, vectors included', async () => {
        // Multi-chunk notes too, so a note's chunks span dispatches; uneven dispatch times.
        const extra = (sc: Scenario): void => {
            for (let i = 0; i < 4; i++) sc.vault.write(`big${i}.md`, Array.from({ length: 9 }, (_, j) => `## Part ${j}\n\nsection ${j} of big note ${i} on rye hydration`).join('\n\n'), 1000);
        };
        const sc = await boot(24);
        extra(sc);
        const real = sc.embedder.embedBatch.bind(sc.embedder);
        let n = 0;
        sc.embedder.embedBatch = (async (t: string[]) => { await tick(n++ % 2 ? 1 : 7); return real(t); }) as typeof sc.embedder.embedBatch;
        const a = await sc.orch.reindexAll();
        const piped = await indexed(sc), pipedCount = await sc.store.count();
        await sc.teardown();

        extra(await boot(24, false));
        const b = await s!.orch.reindexAll();
        const serial = await indexed(s!);
        expect(piped.files).toEqual(serial.files);
        expect(piped.vecs).toEqual(serial.vecs);
        expect(piped.vecs.length).toBeGreaterThan(40);
        expect(piped.files.every(([, ids]) => ids.length > 0)).toBe(true);
        expect(pipedCount).toEqual(await s!.store.count());
        expect([...a.committedFilePaths].sort()).toEqual([...b.committedFilePaths].sort());
    });

    // 80 notes: more than one 32-file lookahead window, so notes are still being counted
    // while the recycle runs.
    // Dispatch `failAt` fails (or, with `bad`, dispatches come back NaN) after delay(n) ms.
    const failFirst = (sc: Scenario, out: Set<(e: unknown) => void>, down: () => boolean,
        { failAt = 1, bad, delay = (n: number) => n === failAt ? 6 : 15 }: { failAt?: number; bad?: (n: number) => boolean; delay?: (n: number) => number } = {}) => {
        const real = sc.embedder.embedBatch.bind(sc.embedder);
        const seen = { calls: 0 };
        sc.embedder.embedBatch = ((t: string[]) => {
            const n = ++seen.calls;
            if (down()) return Promise.reject(new Error('Model not loaded.'));
            return new Promise((resolve, reject) => {
                out.add(reject);
                void tick(delay(n)).then(async () => {
                    if (!out.delete(reject)) return;
                    if (bad) { const r = await real(t); resolve(bad(n) ? { ...r, vectors: r.vectors.map((v: Float32Array) => v.map(() => NaN)) } : r); }
                    else if (n === failAt) reject(new Error('device lost'));
                    else resolve(real(t));
                });
            });
        }) as typeof sc.embedder.embedBatch;
        return seen;
    };

    it('re-sends the dispatch a recycle disposed, instead of unwinding the pass', async () => {
        const sc = await boot(80);
        const { recycle, out, down } = realisticRecycle(sc);
        // The first dispatch fails while the second, sent behind it, is still out.
        const seen = failFirst(sc, out, down);
        const entry = await sc.orch.reindexAll();
        expect(recycle).toHaveBeenCalledTimes(1);
        expect(seen.calls).toBe(22);   // twenty dispatches, the failed one and the disposed one sent twice
        expect(entry.committedFilePaths.length).toBe(80);
        expect(entry.filesSkippedError).toBe(0);
        expect(await allIndexed(sc)).toBe(true);
        expect(entry.paused).toBeFalsy();
    });

    it('skips no note whose tokens were being counted when the recycle hit', async () => {
        const sc = await boot(80);
        // Dispatch 7 (notes 25-28) is sent, the packer takes notes 29-32 from the first
        // 32-note lookahead window, then counts the next window (50 ms): the dispatch
        // fails in the middle of that, and the rebuild outlasts the count.
        const { recycle, out, down } = realisticRecycle(sc, 120, 50);
        failFirst(sc, out, down, { failAt: 7, delay: n => n === 7 ? 40 : 15 });
        const entry = await sc.orch.reindexAll();
        expect(recycle).toHaveBeenCalledTimes(1);
        expect(entry.filesSkippedError).toBe(0);
        expect(entry.committedFilePaths.length).toBe(80);
        expect(await allIndexed(sc)).toBe(true);
    });

    it('recycles once when both dispatches in flight came back unusable from the same session', async () => {
        const sc = await boot(80);
        const { recycle, out, down } = realisticRecycle(sc);
        // The second comes back (NaN) before the first does and recycles.
        failFirst(sc, out, down, { bad: n => n <= 2, delay: n => n === 1 ? 15 : 3 });
        const entry = await sc.orch.reindexAll();
        expect(recycle).toHaveBeenCalledTimes(1);
        expect(entry.committedFilePaths.length).toBe(80);
        expect(entry.filesSkippedError).toBe(0);
        const { vecs } = await sc.store.listAllEmbeddings();
        expect(vecs.every(v => v.s > 0)).toBe(true);
    });

    it('a pause during the recycle ends the pass paused, not failed', async () => {
        const sc = await boot(80);
        const { recycle, out, down } = realisticRecycle(sc);
        failFirst(sc, out, down);
        let paused = false;
        const inner = recycle.getMockImplementation()!;
        recycle.mockImplementation(async () => { paused = true; await inner(); });
        const entry = await sc.orch.reindexAll(undefined, { isPaused: () => paused });
        expect(entry.paused).toBe(true);
        expect((await sc.orch.loadReindexJob())?.state).toBe('paused');
        const done = (await indexed(sc)).files.filter(([, ids]) => ids.length > 0).length;
        expect(done).toBeLessThan(80);
        expect((await sc.store.count()).chunks).toBe(done);
    });

    it('goes back to one dispatch at a time when a recycle lands on the CPU rung', async () => {
        const sc = await boot(80);
        const { recycle, out, down } = realisticRecycle(sc);
        const inner = recycle.getMockImplementation()!;
        recycle.mockImplementation(async () => { await inner(); (sc.embedder as unknown as { engine: string }).engine = 'ort'; });
        failFirst(sc, out, down);
        let now = 0, maxAfter = 0;
        const wrapped = sc.embedder.embedBatch.bind(sc.embedder);
        sc.embedder.embedBatch = (async (t: string[]) => {
            const cpu = (sc.embedder as unknown as { engine: string }).engine === 'ort';
            now++;
            if (cpu) { maxAfter = Math.max(maxAfter, now); expect(t.length).toBeLessThanOrEqual(4); }
            try { return await wrapped(t); } finally { now--; }
        }) as typeof sc.embedder.embedBatch;
        const entry = await sc.orch.reindexAll();
        expect(entry.committedFilePaths.length).toBe(80);
        expect(maxAfter).toBe(1);
    });

    it('still unwinds on a teardown with a dispatch in flight', async () => {
        const sc = await boot(24);
        const real = sc.embedder.embedBatch.bind(sc.embedder);
        let calls = 0;
        sc.embedder.embedBatch = (async (t: string[]) => {
            if (++calls >= 2) { await tick(); throw Object.assign(new Error('gone'), { code: 'DISPOSED' }); }
            await tick();
            return real(t);
        }) as typeof sc.embedder.embedBatch;
        const recycle = vi.fn(async () => {});
        sc.embedder.recycle = recycle as never;
        await expect(sc.orch.reindexAll()).rejects.toThrow('gone');
        expect(recycle).not.toHaveBeenCalled();
    });

    it('commits nothing torn when paused with a dispatch in flight, and resumes to the full index', async () => {
        const sc = await boot(24);
        slowDispatches(sc);
        let commits = 0;
        const put = sc.store.putBatchQuantized.bind(sc.store);
        sc.store.putBatchQuantized = (async (...a: Parameters<typeof put>) => { const r = await put(...a); commits++; return r; }) as typeof put;
        const paused = await sc.orch.reindexAll(undefined, { isPaused: () => commits >= 2 });
        expect(paused.paused).toBe(true);
        const done = (await indexed(sc)).files.filter(([, ids]) => ids.length > 0).length;
        expect(done).toBe(commits);
        expect(done).toBeLessThan(24);
        expect((await sc.store.count()).chunks).toBe(done);
        await sc.orch.reindexAll(undefined, { isPaused: () => false });
        expect(await allIndexed(sc)).toBe(true);
    });
});
