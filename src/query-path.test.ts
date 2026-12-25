// Query-path caches, through the real orchestrator and store (fake-indexeddb): what a search keeps in RAM
// between keystrokes must never change what it returns, and must not outlive the index it came from.
import { describe, it, expect, vi, afterEach } from 'vitest';
import { Platform } from 'obsidian';
import { Scenario } from './test-harness/scenario';
import * as platform from './platform';
import * as registry from './model-registry';
import { matchEvidence, matchSignals } from './dense-stats';
import type { ScoredChunk } from './types';

interface Frame { generation: number; residentInt8: Int8Array | null; residentScales: Float64Array | null }
interface Inner {
    frameCache: Frame | null; bm25Cache: unknown;
    residentFill: { done: Promise<void> } | null;
    logger: { append: () => Promise<void> };
}
const inner = (s: Scenario): Inner => s.orch as unknown as Inner;
const open: Scenario[] = [];
afterEach(async () => {
    for (const s of open.splice(0)) await s.teardown();
    Platform.isMobile = false;
    vi.restoreAllMocks();
});

const words = (w: string): string => Array.from({ length: 40 }, (_, i) => `${w}${i % 7}`).join(' ');
async function boot(mobile: boolean): Promise<Scenario> {
    Platform.isMobile = mobile;
    const now = Date.now();                     // recency scores move with the clock
    vi.spyOn(Date, 'now').mockReturnValue(now);
    const s = new Scenario();
    open.push(s);
    await s.boot();
    for (let n = 0; n < 12; n++) {
        const body = Array.from({ length: 4 }, (_, i) => `## Part ${i}\n\nshared topic ${words(`note${n}part${i}x`)}`).join('\n\n');
        s.vault.write(`Note ${n}.md`, `---\ncreated: 2026-01-${10 + n}\n---\n${body}`, 1000 + n);
    }
    await s.coldStart();
    await vi.waitFor(() => { if (!inner(s).bm25Cache || !inner(s).frameCache) throw new Error('not warm'); }, 3000);
    return s;
}
const ask = async (s: Scenario, q = 'shared topic note3part2x1'): Promise<unknown> =>
    (await s.orch.search(q, 10)).results.map(r => [r.chunk_id, r.score, r.content, r.snippet, r.ranking_signals]);

describe('resident int8 block on mobile', () => {
    it('the first search reads candidates from IDB, later ones from RAM, with the same results', async () => {
        const s = await boot(true);
        const read = vi.spyOn(s.store, 'getQuantByIds');
        expect(inner(s).frameCache!.residentInt8).toBeNull();
        const first = await ask(s);
        expect(read).toHaveBeenCalledTimes(1);
        await inner(s).residentFill!.done;
        expect(inner(s).frameCache!.residentInt8).not.toBeNull();
        expect(await ask(s)).toEqual(first);
        expect(read).toHaveBeenCalledTimes(1);
    });

    it('is the block desktop builds, byte for byte', async () => {
        const phone = await boot(true), desk = await boot(false);
        const want = inner(desk).frameCache!;
        expect(want.residentInt8).not.toBeNull();
        Platform.isMobile = true;
        await ask(phone);
        await inner(phone).residentFill!.done;
        const got = inner(phone).frameCache!;
        expect(got.residentInt8).toEqual(want.residentInt8);
        expect(got.residentScales).toEqual(want.residentScales);
    });

    it('an edit during the fill discards it, and the next search fills the new index', async () => {
        const s = await boot(true);
        const page = s.store.getEmbeddingsPage.bind(s.store);
        let release!: () => void;
        const gate = new Promise<void>(r => { release = r; });
        const spy = vi.spyOn(s.store, 'getEmbeddingsPage').mockImplementationOnce(async (a, n) => { const p = await page(a, n); await gate; return p; });
        await ask(s);
        const stale = inner(s).residentFill!.done;
        await vi.waitFor(() => expect(spy).toHaveBeenCalled());
        await s.edit('Note 3.md', `## Part 2\n\nshared topic changed ${words('note3part2x')}`, 9000);
        release();
        await stale;
        expect(inner(s).frameCache?.residentInt8 ?? null).toBeNull();
        const fromIdb = await ask(s);
        await inner(s).residentFill!.done;
        expect(inner(s).frameCache!.residentInt8).not.toBeNull();
        expect(await ask(s)).toEqual(fromIdb);
    });

    it('an edit after the fill keeps results equal to a read from IDB', async () => {
        const s = await boot(true);
        await ask(s);
        await inner(s).residentFill!.done;
        await s.edit('Note 3.md', `## Part 2\n\nshared topic changed ${words('note3part2x')}`, 9000);
        const read = vi.spyOn(s.store, 'getQuantByIds');
        const got = await ask(s);
        if (inner(s).frameCache!.residentInt8) expect(read).not.toHaveBeenCalled();
        await inner(s).residentFill?.done;
        s.orch.releaseResidentInt8();
        expect(await ask(s)).toEqual(got);
        expect(read).toHaveBeenCalled();
    });

    it('release frees it and the next search brings it back', async () => {
        const s = await boot(true);
        const first = await ask(s);
        await inner(s).residentFill!.done;
        s.orch.releaseResidentInt8();
        expect(inner(s).frameCache!.residentInt8).toBeNull();
        expect(await ask(s)).toEqual(first);
        await inner(s).residentFill!.done;
        expect(inner(s).frameCache!.residentInt8).not.toBeNull();
    });

    it('release during the fill cancels it', async () => {
        const s = await boot(true);
        await ask(s);
        const { done } = inner(s).residentFill!;
        s.orch.releaseResidentInt8();
        await done;
        expect(inner(s).frameCache!.residentInt8).toBeNull();
    });

    it('stays off over the byte budget', async () => {
        const s = await boot(true);
        vi.spyOn(platform, 'residentInt8Enabled').mockReturnValue(false);
        const page = vi.spyOn(s.store, 'getEmbeddingsPage');
        await ask(s);
        await inner(s).residentFill?.done;
        expect(page).not.toHaveBeenCalled();
        expect(inner(s).frameCache!.residentInt8).toBeNull();
    });
});

describe('between keystrokes', () => {
    it('reads result bodies once, in one transaction, and not again while they stay in the results', async () => {
        const s = await boot(false);
        const read = vi.spyOn(s.store, 'getBodiesByIds');
        const first = await ask(s);
        expect(read.mock.calls.length).toBe(1);
        expect(await ask(s)).toEqual(first);
        expect(read.mock.calls.length).toBe(1);
    });

    it('recency follows an edited date', async () => {
        const s = await boot(false);
        s.settings.recencyKey = 'created';
        const newest = async (): Promise<string> => {
            const o = s.orch as unknown as { topByRecency(c: unknown[], k: number): number[]; frameCache: { orderedChunks: Array<{ note_path: string }> } };
            await ask(s);
            return o.frameCache.orderedChunks[o.topByRecency(o.frameCache.orderedChunks, 1)[0]].note_path;
        };
        expect(await newest()).toBe('Note 11.md');
        await s.edit('Note 2.md', `---\ncreated: 2026-05-01\n---\n## Part 0\n\nshared topic ${words('moved')}`, 9000);
        expect(await newest()).toBe('Note 2.md');
    });

    it('a search holding a replaced frame does not leave its recency dates behind', async () => {
        const s = await boot(false);
        s.settings.recencyKey = 'created';
        await ask(s);
        const o = s.orch as unknown as { recencyDatesCache: unknown; topByRecency(c: unknown[], k: number): number[]; frameCache: { orderedChunks: Array<{ note_path: string }> } };
        o.recencyDatesCache = null;                // invalidated while the old search was in flight
        const now = o.frameCache.orderedChunks, old = [...now].reverse();   // same size, other row order
        o.topByRecency(old, 1);
        expect(now[o.topByRecency(now, 1)[0]].note_path).toBe('Note 11.md');
    });

    it('rows appended while the query embeds do not disturb the ranking', async () => {
        const s = await boot(false);
        expect(inner(s).frameCache!.residentInt8).not.toBeNull();
        const real = s.embedder.embed.bind(s.embedder);
        const spy = vi.spyOn(s.embedder, 'embed').mockImplementationOnce(async (t: string) => {
            const r = await real(t);
            await s.edit('Fresh.md', `shared topic ${words('note3part2x')}`, 9000);
            return r;
        });
        const { results } = await s.orch.search('shared topic note3part2x1', 10);
        expect(spy).toHaveBeenCalled();
        expect(inner(s).frameCache).not.toBeNull();
        expect(results.length).toBeGreaterThan(0);
        for (const r of results) expect(Number.isFinite(r.score)).toBe(true);
        for (let i = 1; i < results.length; i++) expect(results[i].score).toBeLessThanOrEqual(results[i - 1].score);
    });

    it('a note deleted while the query embeds is not returned', async () => {
        const s = await boot(false);
        const q = 'shared topic note3part2x1';
        expect((await s.orch.search(q, 10)).results[0].note_path).toBe('Note 3.md');
        const real = s.embedder.embed.bind(s.embedder);
        const spy = vi.spyOn(s.embedder, 'embed').mockImplementationOnce(async (t: string) => {
            const r = await real(t);
            await s.del('Note 3.md');
            return r;
        });
        const { results } = await s.orch.search(q + ' again', 50);
        expect(spy).toHaveBeenCalled();
        expect(results.length).toBeGreaterThan(0);
        expect(results.map(r => r.note_path)).not.toContain('Note 3.md');
    });

    it('the BM25 arm admits only chunks that match a query word', async () => {
        const s = await boot(false);
        const { entry } = await s.orch.search('note3part2x1', 10);
        const o = s.orch as unknown as { textOnly?: boolean; _textOnly: boolean };
        o._textOnly = true;                        // no dense arm: the union is BM25 + recency
        const lexical = (await s.orch.search('note3part2x1', 10)).entry;
        expect(entry.totalChunks).toBe(48);
        expect(lexical.bm25Count).toBe(1);
    });

    it('a wrapped date property is dated in the recency arm too', async () => {
        const s = await boot(false);
        const o = s.orch as unknown as { topByRecency(c: unknown[], k: number): number[] };
        s.settings.recencyKey = 'created';
        s.settings.createdProp = 'day';
        const c = (day: string): unknown => ({ metadata: { properties: { day } } });
        expect(o.topByRecency([c('2026-12-01'), c('[[2026-12-20]]'), c('{{2026-12-10}}'), c('soon')], 5)).toEqual([1, 2, 0]);
    });

    it('results do not wait for the log line, and a failing logger does not fail the search', async () => {
        const s = await boot(false);
        inner(s).logger.append = () => new Promise(() => {});
        expect(((await ask(s)) as unknown[]).length).toBeGreaterThan(0);
        inner(s).logger.append = () => Promise.reject(new Error('disk'));
        expect(((await ask(s)) as unknown[]).length).toBeGreaterThan(0);
    });
});

describe('result floor', () => {
    const q = 'shared topic note3part2x1';
    const recent = { epsilon: 50, halfLifeDays: 365 };    // recency decides the order, so weak notes rank first
    const evidence = (s: Scenario, r: ScoredChunk): number => matchEvidence(matchSignals(r, s.settings.navTitleBoost));
    const setFloor = (s: Scenario, floor: number): void => {
        const spec = registry.activeModelSpec(s.settings);
        vi.spyOn(registry, 'activeModelSpec').mockReturnValue({ ...spec, matchScale: { floor, mid: 0.62, scale: 0.13 } });
    };
    const paths = (rs: ScoredChunk[]): string[] => rs.map(r => r.note_path);

    it('is applied before the topK cut, so a small limit still gets the notes that pass', async () => {
        const s = await boot(false);
        s.settings.recencyKey = 'created';
        const all = (await s.orch.search(q, 50, recent)).results;
        const best = Math.max(...all.map(r => evidence(s, r)));
        expect(evidence(s, all[0])).toBeLessThan(best);    // the top row is not the strongest one
        setFloor(s, best);
        const want = paths(all.filter(r => evidence(s, r) >= best));
        expect(want.length).toBeGreaterThan(0);
        expect(want).not.toContain(all[0].note_path);
        expect(paths((await s.orch.search(q, 1, recent)).results)).toEqual(want.slice(0, 1));
        expect(paths((await s.orch.search(q, 50, recent)).results)).toEqual(want);
    });

    it('keeps a strong keyword match, returns nothing without one, and never more than topK', async () => {
        const s = await boot(false);
        setFloor(s, 99);
        expect(paths((await s.orch.search(q, 10)).results)).toEqual(['Note 3.md']);
        expect((await s.orch.search('qqvvzzkk', 10)).results).toEqual([]);
        vi.mocked(registry.activeModelSpec).mockRestore();
        setFloor(s, -99);
        expect((await s.orch.search(q, 3)).results).toHaveLength(3);
    });

    it('does not apply to text-only or filter-only searches', async () => {
        const s = await boot(false);
        const filterOnly = paths((await s.orch.search('[created:2026-01-13]', 10)).results);
        expect(filterOnly).toEqual(['Note 3.md']);
        (s.orch as unknown as { _textOnly: boolean })._textOnly = true;
        const textOnly = paths((await s.orch.search(q, 10)).results);
        expect(textOnly.length).toBeGreaterThan(0);
        setFloor(s, 99);
        expect(paths((await s.orch.search(q, 10)).results)).toEqual(textOnly);
        (s.orch as unknown as { _textOnly: boolean })._textOnly = false;
        expect(paths((await s.orch.search('[created:2026-01-13]', 10)).results)).toEqual(filterOnly);
    });
});
