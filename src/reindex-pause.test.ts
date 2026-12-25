// Design B — manual pause / resume of a full reindex (Tier-2 scenarios).
//
// The contract, end to end against the REAL orchestrator + store:
//   1. Pause ABORTS the pass at the next dispatch, mid-note included. Committed notes
//      are durable. The aborted note and anything buffered are dropped, stay dirty,
//      and are embedded by resume; the aborted note goes to the back of the queue.
//      The entry is tagged `paused` and is NOT a completed full index.
//   2. Resume drains that remainder through the ordinary catch-up path
//      (computeDelta → reindexDelta) and re-embeds ONLY the missing files — an
//      already-committed, unchanged file matches its stored content hash and is
//      never re-embedded.
//   3. The pause is a full reconcile point: notes created / edited / deleted while
//      paused are picked up by resume, because computeDelta diffs stored records
//      against the live vault, not a session changelog.
// See test-harness/scenario.ts and quota-preempt.test.ts (the 3A soft-preempt
// sibling this mirrors).
import { describe, it, expect, vi, afterEach } from 'vitest';
import { Scenario } from './test-harness/scenario';
import { MODEL_ID } from './embedder';
import { embedRowBudget } from './platform';
import { identityFromMeta, identityMatches, pluginIdentity } from './identity';
import SeekPlugin from './main';

// Give every note its own dispatch (each fills the row budget), and pause as soon as n notes have committed.
const pauseAfterCommits = (s: Scenario, n: number): (() => boolean) => {
    s.embedder.tokenCounts = async (t: string[]) => t.map(() => embedRowBudget());
    let commits = 0;
    const put = s.store.putBatchQuantized.bind(s.store);
    s.store.putBatchQuantized = async (...a: Parameters<typeof put>) => { const r = await put(...a); commits++; return r; };
    return () => commits >= n;
};
const bigNote = (n: number): string =>
    Array.from({ length: n }, (_, i) => `## Section ${i}\n\nparagraph ${i} about sourdough starter hydration and the oven schedule`).join('\n\n');
const countCalls = (s: Scenario): { n: number; texts: string[] } => {
    const c = { n: 0, texts: [] as string[] };
    const real = s.embedder.embedBatch;
    s.embedder.embedBatch = async (t: string[]) => { c.n++; c.texts.push(...t); return real(t); };
    return c;
};

describe('manual pause / resume (design B)', () => {
    let active: Scenario | null = null;
    const boot = async (): Promise<Scenario> => {
        const s = new Scenario();
        await s.boot();
        active = s;
        return s;
    };
    afterEach(async () => { await active?.teardown(); active = null; });

    it('commits the started files, tags the entry paused, and leaves the rest dirty', async () => {
        const s = await boot();
        // Distinct mtimes pin the recency-first order the pass indexes in: a, b, c.
        s.vault.write('a.md', 'alpha note about the pixel phone camera sensor', 3000);
        s.vault.write('b.md', 'beta note about concert setlists and encores', 2000);
        s.vault.write('c.md', 'gamma note about sourdough starter hydration', 1000);

        const progress: string[] = [];
        const entry = await s.orch.reindexAll(m => progress.push(m), { isPaused: pauseAfterCommits(s, 1) });

        // Paused after the first file: only a.md committed; b/c never started.
        expect(entry.paused).toBe(true);
        expect(entry.committedFilePaths).toEqual(['a.md']);
        expect(entry.checks.join('\n')).toContain('paused by user');

        // The un-started files have no record ⇒ dirty ⇒ the resume can find them.
        // a.md's progress is durable — it does NOT come back dirty.
        expect((await s.orch.computeDelta()).dirty.slice().sort()).toEqual(['b.md', 'c.md']);
        expect(await s.store.getFileRecord('a.md')).not.toBeNull();
    });

    it('an ordinary (un-paused) full reindex is NOT tagged paused', async () => {
        const s = await boot();
        s.vault.write('a.md', 'a plain note that indexes to completion', 1000);
        const entry = await s.orch.reindexAll(undefined, { isPaused: () => false });
        expect(entry.paused).toBe(false);
        expect(entry.committedFilePaths).toEqual(['a.md']);
        expect((await s.orch.computeDelta()).dirty).toEqual([]);
    });

    it('resume embeds ONLY the remaining files — an unchanged committed file is never re-embedded', async () => {
        const s = await boot();
        s.vault.write('a.md', 'alpha note about the pixel phone camera sensor', 3000);
        s.vault.write('b.md', 'beta note about concert setlists and encores', 2000);
        s.vault.write('c.md', 'gamma note about sourdough starter hydration', 1000);
        await s.orch.reindexAll(undefined, { isPaused: pauseAfterCommits(s, 1) });   // pause after a.md

        // Instrument the embedder to record exactly what resume re-embeds.
        const embedded: string[] = [];
        const realEmbedBatch = s.embedder.embedBatch;
        s.embedder.embedBatch = async (texts: string[]) => { embedded.push(...texts); return realEmbedBatch(texts); };

        await s.reconcile();   // the resume path in miniature: computeDelta → reindexDelta(embed)

        expect((await s.orch.computeDelta()).dirty).toEqual([]);   // remainder finished
        const all = embedded.join(' | ');
        expect(all).toContain('setlists');    // b.md was embedded
        expect(all).toContain('sourdough');   // c.md was embedded
        expect(all).not.toContain('pixel');   // a.md (unchanged, already committed) was NOT re-embedded
    });

    it('aborts the note being embedded, then resume runs it LAST and whole', async () => {
        const s = await boot();
        s.embedder.tokenCounts = async (t: string[]) => t.map(() => 500);
        s.vault.write('big.md', bigNote(200), 9000);   // newest, so first in line
        s.vault.write('a.md', 'alpha note about the pixel phone camera sensor', 3000);
        s.vault.write('b.md', 'beta note about concert setlists and encores', 2000);
        const calls = countCalls(s);
        const entry = await s.orch.reindexAll(undefined, { isPaused: () => calls.n >= 2 });
        expect(calls.n).toBe(2);                       // nothing dispatched after the pause
        expect(entry.paused).toBe(true);
        expect(entry.committedFilePaths).toEqual([]);
        expect((await s.store.count()).chunks).toBe(0);
        expect((await s.orch.computeDelta()).dirty).toContain('big.md');   // still queued
        expect(s.orch.getReindexJob()?.deferred).toEqual(['big.md']);
        expect((await s.orch.loadReindexJob())?.deferred).toEqual(['big.md']);   // survives a reload

        await s.orch.markReindexJobRunning();
        const order: string[] = [];
        for (;;) {   // one note per burst, as the mobile drain slices them
            const { dirty, deleted } = await s.orch.computeDelta();
            if (dirty.length === 0) break;
            order.push(...(await s.orch.reindexDelta(dirty, deleted, { embed: true, maxFiles: 1 })).committedPaths);
        }
        expect(order).toEqual(['a.md', 'b.md', 'big.md']);
        expect((await s.store.getFileRecord('big.md'))?.embedFailedChunks).toBeUndefined();
        expect((await s.store.getFileRecord('big.md'))?.chunk_ids.length).toBeGreaterThanOrEqual(200);
        expect(s.orch.getReindexJob()?.deferred).toBeUndefined();
    });

    it('aborts mid-note during a drain too, and the note stays dirty', async () => {
        const s = await boot();
        s.vault.write('a.md', 'alpha note about the pixel phone camera sensor', 3000);
        await s.coldStart();
        s.embedder.tokenCounts = async (t: string[]) => t.map(() => 500);
        s.vault.write('big.md', bigNote(200), 4000);
        const calls = countCalls(s);
        const embed = vi.spyOn(s.orch as never, 'embedAndCommitFiles' as never);
        const r = await s.orch.reindexDelta(['big.md'], [], { embed: true, isPaused: () => calls.n >= 2 });
        expect(embed).toHaveBeenCalled();
        expect(calls.n).toBe(2);
        expect(r.committedPaths).toEqual([]);
        expect((await s.orch.computeDelta()).dirty).toEqual(['big.md']);
    });

    it('a dispatch that fails as the user pauses is not retried and quarantines nothing', async () => {
        const s = await boot();
        s.vault.write('a.md', 'alpha note about the pixel phone camera sensor', 3000);
        let calls = 0;
        s.embedder.embedBatch = async () => { calls++; throw new Error('device lost'); };
        const recycle = vi.fn(async () => {});
        s.embedder.recycle = recycle as never;
        const entry = await s.orch.reindexAll(undefined, { isPaused: () => calls > 0 });
        expect(calls).toBe(1);
        expect(recycle).not.toHaveBeenCalled();
        expect(entry.paused).toBe(true);
        expect((await s.orch.computeDelta()).dirty).toEqual(['a.md']);
    });

    it('is tolerant to notes created / edited / deleted during the pause', async () => {
        const s = await boot();
        s.vault.write('a.md', 'alpha note about the pixel phone camera sensor', 3000);
        s.vault.write('b.md', 'beta note about concert setlists and encores', 2000);
        s.vault.write('c.md', 'gamma note about sourdough starter hydration', 1000);
        await s.orch.reindexAll(undefined, { isPaused: pauseAfterCommits(s, 2) });   // pause after a + b commit

        // Baseline: only c.md (never started) is dirty.
        expect((await s.orch.computeDelta()).dirty).toEqual(['c.md']);

        // The user does things while paused:
        s.vault.write('a.md', 'alpha note REWRITTEN to be about espresso extraction', 4000);  // edit a committed file
        s.vault.remove('b.md');                                                                // delete a committed file
        s.vault.write('d.md', 'delta note freshly created during the pause', 4000);            // create a new file

        // computeDelta reconciles the live vault against stored records — it needs no
        // session log to notice any of it:
        const delta = await s.orch.computeDelta();
        expect(delta.dirty.slice().sort()).toEqual(['a.md', 'c.md', 'd.md']);  // edited + pending + new
        expect(delta.deleted).toEqual(['b.md']);                               // committed-then-deleted

        // Resume drains all of it and converges; the deleted file's record is gone.
        await s.reconcile();
        expect((await s.orch.computeDelta()).dirty).toEqual([]);
        expect((await s.orch.computeDelta()).deleted).toEqual([]);
        expect(await s.store.getFileRecord('b.md')).toBeUndefined();
    });
});

// Cross-device reindex job (reindex-job.ts): the rebuild's identity survives a
// pause and a reload, and only completing it claims a full reindex.
describe('reindex job lifecycle', () => {
    let active: Scenario | null = null;
    afterEach(async () => { await active?.teardown(); active = null; });
    const boot = async (): Promise<Scenario> => { const s = new Scenario(); await s.boot(); active = s; return s; };
    const write3 = (s: Scenario) => {
        s.vault.write('a.md', 'alpha note about the pixel phone camera sensor', 3000);
        s.vault.write('b.md', 'beta note about concert setlists and encores', 2000);
        s.vault.write('c.md', 'gamma note about sourdough starter hydration', 1000);
    };

    it('a paused full pass persists a paused job with its progress', async () => {
        const s = await boot();
        write3(s);
        await s.orch.reindexAll(undefined, { isPaused: pauseAfterCommits(s, 1) });
        const job = s.orch.getReindexJob();
        expect(job).toMatchObject({ owner: 'test', total: 3, done: 1, state: 'paused' });
        expect(await s.store.getReindexJob()).toEqual(job);
    });

    it('a completed full pass leaves no job behind', async () => {
        const s = await boot();
        write3(s);
        await s.orch.reindexAll(undefined, { isPaused: () => false });
        expect(s.orch.getReindexJob()).toBeNull();
        expect(await s.store.getReindexJob()).toBeNull();
    });

    it('reload restores the job, and a job cut off mid-run comes back paused', async () => {
        const s = await boot();
        await s.store.setReindexJob({ id: 'test:2026-12-01T00:00:00.000Z', owner: 'test', startedAt: '2026-12-01T00:00:00.000Z', total: 3, done: 1, state: 'running' });
        const job = await s.orch.loadReindexJob();
        expect(job?.state).toBe('paused');
        expect(s.orch.getReindexJob()?.state).toBe('paused');
    });

    it('resume counts drained files, and finishing clears the job and recomputes calibration', async () => {
        const s = await boot();
        write3(s);
        let checks = 0;
        await s.orch.reindexAll(undefined, { isPaused: () => ++checks >= 2 });
        await s.orch.markReindexJobRunning();
        await s.reconcile();   // the resume drain in miniature
        expect(s.orch.getReindexJob()).toMatchObject({ done: 3, state: 'running' });
        expect(await s.orch.finishReindexJob()).toBe(true);
        expect(s.orch.getReindexJob()).toBeNull();
        expect(await s.store.getReindexJob()).toBeNull();
        expect((await s.store.getMeta()).lastIndexedAt).not.toBeNull();
    });
});

describe('interrupted full reindex', () => {
    it('leaves the partial index at the live identity, so boot offers Resume instead of nuking it', async () => {
        const s = new Scenario();
        await s.boot();
        (s.embedder as unknown as { modelId: string }).modelId = MODEL_ID;
        s.vault.write('a.md', 'alpha note about the pixel phone camera sensor', 2000);
        await s.coldStart();
        // Kill the next pass at its first dispatch: a DISPOSED reject unwinds it with no
        // pass-end meta write, like a quit.
        s.embedder.embedBatch = async () => { throw Object.assign(new Error('gone'), { code: 'DISPOSED' }); };
        await expect(s.orch.reindexAll()).rejects.toThrow('gone');
        expect(identityMatches(identityFromMeta(await s.store.getMeta()), pluginIdentity())).toBe(true);
        expect((await s.orch.loadReindexJob())?.state).toBe('paused');
        await s.teardown();
    });
});

describe('catch-up while paused', () => {
    // main.ts has no onload harness, so drive the one method against a bare `this`.
    const drain = (indexPaused: boolean) => {
        const computeDelta = vi.fn(async () => ({ dirty: [], deleted: [] }));
        const self = {
            indexPaused, catchUpPending: true, catchUpRunning: false, indexingBlocked: false,
            embedder: { loaded: true },
            orchestrator: { computeDelta, peerAhead: false, getReindexJob: () => null },
            pushTaskContext: () => {}, popTaskContext: () => {}, armCommitRetry: () => {}, withoutHeldNotes: async (d: string[]) => d,
        };
        const core = (SeekPlugin.prototype as unknown as { drainCatchUpCore(this: unknown): Promise<{ pending: boolean }> }).drainCatchUpCore;
        return { computeDelta, run: () => core.call(self) };
    };
    afterEach(() => { vi.unstubAllGlobals(); });

    it('does not drain a paused remainder, and stays pending for Resume', async () => {
        vi.stubGlobal('activeDocument', { hidden: false });
        const { computeDelta, run } = drain(true);
        expect(await run()).toEqual({ pending: true });
        expect(computeDelta).not.toHaveBeenCalled();
    });
    it('Pause during a drain latches paused and never finishes the job', async () => {
        vi.stubGlobal('activeDocument', { hidden: false });
        const finish = vi.fn(), mark = vi.fn(async () => {});
        const P = SeekPlugin.prototype as unknown as Record<string, (...a: unknown[]) => Promise<{ pending: boolean }>>;
        const self: Record<string, unknown> = {
            indexPaused: false, indexPauseRequested: false, catchUpPending: true, catchUpRunning: false, indexingBlocked: false,
            embedder: { loaded: true },
            pushTaskContext: () => {}, popTaskContext: () => {}, armCommitRetry: () => {}, withoutHeldNotes: async (d: string[]) => d, latchPaused: P.latchPaused,
        };
        self.orchestrator = {
            computeDelta: async () => ({ dirty: ['a.md', 'b.md'], deleted: [] }), peerAhead: false,
            getReindexJob: () => ({ state: 'running' }), finishReindexJob: finish, markReindexJobPaused: mark,
            reindexDelta: async (_d: string[], _x: string[], o: { isPaused: () => boolean }) => {
                self.indexPauseRequested = true;
                expect(o.isPaused()).toBe(true);
                return { embedded: {}, deferredEmbed: 0, committedPaths: ['a.md'] };
            },
        };
        expect(await P.drainCatchUpCore.call(self)).toEqual({ pending: true });
        expect(self).toMatchObject({ indexPaused: true, indexPauseRequested: false, catchUpRunning: false });
        expect(mark).toHaveBeenCalledTimes(1);
        expect(finish).not.toHaveBeenCalled();
    });
    it('returning to the foreground restarts a stopped drain, but never a paused one', async () => {
        const fg = (over: object) => {
            const runCatchUp = vi.fn(), ensureModelLoaded = vi.fn(async () => {});
            const self = { catchUpRunning: false, catchUpPending: true, indexPaused: false, catchUpRefire: false,
                embedder: { loaded: true }, reindexJob: { state: 'running' }, runCatchUp, ensureModelLoaded, ...over };
            (SeekPlugin.prototype as unknown as { resumeOnForeground(this: unknown): void }).resumeOnForeground.call(self);
            return { self, runCatchUp, ensureModelLoaded };
        };
        expect(fg({}).runCatchUp).toHaveBeenCalledTimes(1);
        expect(fg({ indexPaused: true }).runCatchUp).not.toHaveBeenCalled();
        expect(fg({ catchUpRunning: true }).self.catchUpRefire).toBe(true);
        const cold = fg({ embedder: { loaded: false } });
        await Promise.resolve(); await Promise.resolve();
        expect(cold.runCatchUp).toHaveBeenCalledTimes(1);
        expect(fg({ embedder: { loaded: false }, reindexJob: null }).ensureModelLoaded).not.toHaveBeenCalled();
    });
    it('drains once the pause is lifted', async () => {
        vi.stubGlobal('activeDocument', { hidden: false });
        const { computeDelta, run } = drain(false);
        expect(await run()).toEqual({ pending: false });
        expect(computeDelta).toHaveBeenCalled();
    });
});

describe('unusable embeddings', () => {
    for (const [name, value] of [['all-zero', 0], ['NaN', NaN]] as const) {
        it(`retries an ${name} vector after a recycle and never stores one`, async () => {
            const s = new Scenario();
            await s.boot();
            s.vault.write('a.md', 'alpha note about the pixel phone camera sensor', 2000);
            const real = s.embedder.embedBatch;
            let calls = 0;
            s.embedder.embedBatch = async (t: string[]) => {
                const r = await real(t);
                return calls++ === 0 ? { ...r, vectors: r.vectors.map(v => v.map(() => value)) } : r;
            };
            const entry = await s.orch.reindexAll();
            expect(calls).toBe(2);
            expect(entry.committedFilePaths).toEqual(['a.md']);
            const { vecs } = await s.store.listAllEmbeddings();
            expect(vecs.length).toBeGreaterThan(0);
            expect(vecs.every(v => v.s > 0)).toBe(true);
            await s.teardown();
        });
    }

    it('stops with the job paused when the device only emits zeros, instead of reloading per batch', async () => {
        const s = new Scenario();
        await s.boot();
        for (let i = 0; i < 80; i++) s.vault.write(`n${i}.md`, `note number ${i} about sourdough starter hydration`, 1000 + i);
        const real = s.embedder.embedBatch;
        s.embedder.embedBatch = async (t: string[]) => { const r = await real(t); return { ...r, vectors: r.vectors.map(v => v.map(() => 0)) }; };
        const recycle = vi.fn(async () => {});
        s.embedder.recycle = recycle as never;
        const entry = await s.orch.reindexAll();
        expect(recycle).toHaveBeenCalledTimes(1);
        expect(entry.paused).toBe(true);
        expect(entry.committedFilePaths).toEqual([]);
        expect(s.orch.getReindexJob()?.state).toBe('paused');
        expect((await s.orch.computeDelta()).dirty).toHaveLength(80);   // none quarantined
        // The device recovers: Resume's drain finishes the job.
        s.embedder.embedBatch = real;
        await s.reconcile();
        expect((await s.orch.computeDelta()).dirty).toEqual([]);
        await s.teardown();
    });

    it('quarantines a chunk that never embeds, without losing its neighbours', async () => {
        const s = new Scenario();
        await s.boot();
        s.vault.write('good.md', 'alpha note about the pixel phone camera sensor', 2000);
        s.vault.write('bad.md', 'poison note about sourdough starter hydration', 1000);
        const real = s.embedder.embedBatch;
        s.embedder.embedBatch = async (t: string[]) => {
            const r = await real(t);
            return { ...r, vectors: r.vectors.map((v, i) => t[i].includes('poison') ? v.map(() => 0) : v) };
        };
        await s.orch.reindexAll();
        expect((await s.store.getFileRecord('bad.md'))?.embedFailedChunks).toBe(1);
        expect((await s.store.getFileRecord('good.md'))?.embedFailedChunks).toBeUndefined();
        expect((await s.store.listAllEmbeddings()).vecs.every(v => v.s > 0)).toBe(true);
        await s.teardown();
    });
});
