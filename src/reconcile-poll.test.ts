// The 5-minute background poll: when it must do nothing, what runs once per session, and
// what stops after repeated failures. The sidecar steps are stubbed at the orchestrator.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { Platform } from 'obsidian';
import { LivePlugin, MIN } from './test-harness/live-plugin';

let h: LivePlugin;
let calls: string[];
const stub = (name: 'reconcileSidecarIfChanged' | 'sweepOrphanChunks' | 'backfillOwnSidecar' | 'compactOwnSidecar' | 'coalesceOwnSidecar', result: unknown) =>
    vi.spyOn(h.s.orch, name).mockImplementation((async () => { calls.push(name); return result; }) as never);
const count = (name: string): number => calls.filter(c => c === name).length;
const polls = async (n: number): Promise<void> => { for (let i = 0; i < n; i++) { const t = h.p.reconcilePoll.tick(); await h.settle(); await t; } };

beforeEach(async () => {
    h = new LivePlugin();
    await h.start({ 'a.md': 'alpha note about sourdough hydration' });
    calls = [];
    stub('reconcileSidecarIfChanged', null);
    stub('sweepOrphanChunks', { removed: 0, completed: true });
    stub('backfillOwnSidecar', 0);
    stub('compactOwnSidecar', { compacted: true, shed: 0 });
    stub('coalesceOwnSidecar', { coalesced: false, shed: 0, skippedLines: 0 });
});
afterEach(async () => { Platform.isMobile = false; vi.restoreAllMocks(); await h.stop(); });

describe('the background poll', () => {
    it('reconciles and folds shards every time, and does the session chores once', async () => {
        await polls(3);
        expect(calls.slice(0, 5)).toEqual(['reconcileSidecarIfChanged', 'sweepOrphanChunks', 'backfillOwnSidecar', 'compactOwnSidecar', 'coalesceOwnSidecar']);
        expect(count('reconcileSidecarIfChanged')).toBe(3);
        expect(count('coalesceOwnSidecar')).toBe(3);
        for (const once of ['sweepOrphanChunks', 'backfillOwnSidecar', 'compactOwnSidecar']) expect(count(once)).toBe(1);
        expect(h.errors).toEqual([]);
    });

    it.each([
        ['the index is being written', () => { vi.spyOn(h.s.orch, 'isWriting').mockReturnValue(true); }],
        ['the identity check took over', () => { vi.spyOn(h.p, 'enforceIndexIdentity').mockResolvedValue(true); }],
        ['a phone app is hidden', () => { Platform.isMobile = true; vi.stubGlobal('activeDocument', { hidden: true }); }],
    ])('does nothing when %s', async (_name, arrange) => {
        arrange();
        await polls(1);
        expect(calls).toEqual([]);
    });

    it('repeats an unfinished orphan sweep', async () => {
        stub('sweepOrphanChunks', { removed: 0, completed: false });
        await polls(2);
        expect(count('sweepOrphanChunks')).toBe(2);
    });

    it('does not run a chore twice when polls overlap', async () => {
        let release = (): void => {};
        const gate = new Promise<void>(r => { release = r; });
        const slow = (name: 'sweepOrphanChunks' | 'compactOwnSidecar' | 'coalesceOwnSidecar'): void => {
            const real = vi.mocked(h.s.orch[name]).getMockImplementation()! as () => Promise<never>;
            vi.mocked(h.s.orch[name]).mockImplementation((async () => { const r = await real(); await gate; return r; }) as never);
        };
        for (const step of ['sweepOrphanChunks', 'compactOwnSidecar', 'coalesceOwnSidecar'] as const) slow(step);
        const ticks = [h.p.reconcilePoll.tick()];
        for (let i = 0; i < 3; i++) { await h.settle(); ticks.push(h.p.reconcilePoll.tick()); }
        await h.settle();
        for (const step of ['sweepOrphanChunks', 'compactOwnSidecar', 'coalesceOwnSidecar']) expect(count(step)).toBe(1);
        release();
        await h.settle();
        await Promise.all(ticks);
    });

    it('marks itself busy while it runs, so a phone keeps the tokenizer', async () => {
        let during = '';
        vi.mocked(h.s.orch.compactOwnSidecar).mockImplementation((async () => { during = h.p.currentTaskContext; return null; }) as never);
        await polls(1);
        expect(during).toBe('reconcile');
        expect(h.p.currentTaskContext).toBe('idle');
    });

    it('raises the update-Seek state when another device has a newer index', async () => {
        vi.spyOn(h.s.orch, 'peerAhead', 'get').mockReturnValue(true);
        await polls(1);
        expect(h.p.indexHealthState).toBe('degraded');
    });

    it('logs a failed step and polls again next time', async () => {
        vi.mocked(h.s.orch.reconcileSidecarIfChanged).mockRejectedValueOnce(new Error('iCloud'));
        await polls(2);
        expect(h.errors).toEqual(['periodic-reconcile']);
        expect(count('coalesceOwnSidecar')).toBe(1);
    });
});

describe('compaction', () => {
    it('gives up for the session after 3 incomplete re-chunks', async () => {
        stub('compactOwnSidecar', { compacted: false, reason: 'incomplete-rechunk', shed: 0 });
        await polls(5);
        expect(count('compactOwnSidecar')).toBe(3);
        expect(h.errors).toEqual(['sidecar-compaction-retry-cap']);
    });

    it('logs records it had to drop', async () => {
        stub('compactOwnSidecar', { compacted: true, shed: 2 });
        await polls(1);
        expect(h.errors).toEqual(['sidecar-compaction-shed']);
    });

    it('stops after one hard failure', async () => {
        vi.mocked(h.s.orch.compactOwnSidecar).mockImplementation(async () => { calls.push('compactOwnSidecar'); throw new Error('disk full'); });
        await polls(3);
        expect(count('compactOwnSidecar')).toBe(1);
        expect(h.errors).toEqual(['sidecar-compaction']);
    });

    it('keeps asking while the sidecar is off, in case it is turned on', async () => {
        stub('compactOwnSidecar', null);
        await polls(3);
        expect(count('compactOwnSidecar')).toBe(3);
    });
});

it('folding shards stops after 3 failures', async () => {
    vi.mocked(h.s.orch.coalesceOwnSidecar).mockImplementation(async () => { calls.push('coalesceOwnSidecar'); throw new Error('disk full'); });
    await polls(5);
    expect(count('coalesceOwnSidecar')).toBe(3);
    expect(h.errors.at(-1)).toBe('sidecar-coalesce-retry-cap');
});

describe('changes no event reported', () => {
    const editSilently = (body: string): void => { h.s.vault.write('a.md', body, Date.now() + 1000); };

    it('are found and indexed by the poll', async () => {
        editSilently('alpha rewritten about marine biology');
        await polls(1);
        expect(await h.indexed('a.md')).toContain('marine biology');
    });

    it('are looked for at most every 20 minutes', async () => {
        await polls(1);
        editSilently('alpha rewritten about marine biology');
        await h.wait(19 * MIN);
        await polls(1);
        expect(await h.indexed('a.md')).toContain('sourdough');
        await h.wait(1 * MIN);
        await polls(1);
        expect(await h.indexed('a.md')).toContain('marine biology');
    });

    it.each([
        ['indexing is paused', () => { h.p.indexPaused = true; }],
        ['the model is not loaded', () => { h.setLoaded(false); }],
        ['the app is hidden', () => { vi.stubGlobal('activeDocument', { hidden: true }); }],
    ])('are left alone while %s', async (_name, arrange) => {
        arrange();
        editSilently('alpha rewritten about marine biology');
        const diff = vi.spyOn(h.s.orch, 'computeDelta');       // reads every file record: not for nothing
        await polls(1);
        expect(diff).not.toHaveBeenCalled();
        expect(h.load).not.toHaveBeenCalled();
        expect(await h.indexed('a.md')).toContain('sourdough');
    });
});
