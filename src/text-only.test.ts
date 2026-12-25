// Text-only search: the rung under both engines. Policy and copy (text-only.ts), then the
// orchestrator's side through the real store: a query is answered on keywords without an
// embed call or a logged error, and nothing is written.
import 'fake-indexeddb/auto';
import { describe, it, expect, afterEach } from 'vitest';
import { textOnlyFallback, textOnlyReasons, textOnlySettingDesc, computeNowLine, TEXT_ONLY_BANNER_MSG } from './text-only';
import { JINA_BUILDS, EG2_GBQ4, ML97_GBQ4 } from './model-registry';
import { Scenario } from './test-harness/scenario';

describe('text-only policy', () => {
    it('applies to Jina only: granite and EG2 keep reporting a failed load', () => {
        expect(textOnlyFallback(JINA_BUILDS.bc12)).toBe(true);
        expect(textOnlyFallback(JINA_BUILDS[''])).toBe(true);
        expect(textOnlyFallback(ML97_GBQ4)).toBe(false);
        expect(textOnlyFallback(EG2_GBQ4)).toBe(false);
    });

    it('splits the two-rung error into one reason per engine', () => {
        const e = 'Error: model load failed on both paths — webgpu: Error: navigator.gpu not present || wasm: Error: no available backend found';
        expect(textOnlyReasons(e)).toEqual(['GPU: navigator.gpu not present', 'CPU: no available backend found']);
    });

    it('keeps a single-rung error (Force CPU) whole, and bounds its length', () => {
        expect(textOnlyReasons('Error: out of memory')).toEqual(['out of memory']);
        expect(textOnlyReasons('x'.repeat(5000))[0].length).toBe(240);
    });

    it('the Settings row says what still works and what waits', () => {
        const d = textOnlySettingDesc({ error: 'webgpu: a || wasm: b', since: 0, network: false });
        expect(d).toContain('keywords only');
        expect(d).toContain('New and edited notes are indexed once the model loads');
        expect(d).toContain('GPU: a · CPU: b');
    });

    it('the Compute row reports the loaded backend, and text-only over everything', () => {
        expect(computeNowLine('webgpu', false)).toBe('Right now: running on the GPU.');
        expect(computeNowLine('wasm', false)).toBe('Right now: running on the CPU.');
        expect(computeNowLine(null, false)).toBe('Right now: the model is not loaded.');
        expect(computeNowLine(null, true)).toContain('keyword-only');
        expect(TEXT_ONLY_BANNER_MSG).not.toMatch(/—/);
    });
});

describe('text-only search (real orchestrator + store)', () => {
    let s: Scenario | null = null;
    afterEach(async () => { await s?.teardown(); s = null; });
    const boot = async (): Promise<Scenario> => {
        s = new Scenario();
        await s.boot();
        s.vault.write('pixel.md', 'the verge reviews the new google pixel phone camera', 1000);
        s.vault.write('music.md', 'imogene heap concert setlist and tour dates', 1000);
        await s.coldStart();
        return s;
    };
    const spy = (sc: Scenario): { embeds: number; errors: string[]; entries: Array<Record<string, unknown>> } => {
        const seen = { embeds: 0, errors: [] as string[], entries: [] as Array<Record<string, unknown>> };
        const e = sc.embedder as unknown as { embed: unknown; embedBatch: unknown };
        e.embed = async () => { seen.embeds++; throw new Error('Model not loaded.'); };
        e.embedBatch = async () => { seen.embeds++; throw new Error('Model not loaded.'); };
        const log = (sc.orch as unknown as { logger: { append: unknown; appendError: unknown } }).logger;
        log.appendError = async (where: string) => { seen.errors.push(where); };
        log.append = async (entry: Record<string, unknown>) => { seen.entries.push(entry); };
        return seen;
    };

    it('answers on keywords with no embed call and no error, and marks the log entry', async () => {
        const sc = await boot();
        const seen = spy(sc);
        sc.orch.setTextOnly(true);
        const { results, entry } = await sc.orch.search('concert setlist', 5);
        expect(results[0].note_path).toBe('music.md');
        for (const r of results) expect(Number.isFinite(r.score)).toBe(true);
        expect((await sc.orch.search('pixel camera', 5)).results[0].note_path).toBe('pixel.md');
        expect(seen.embeds).toBe(0);
        expect(seen.errors).toEqual([]);
        expect(entry.textOnly).toBe(true);
        expect(entry.iframeEmbedMs).toBe(0);
    });

    it('a query with no keyword match returns nothing rather than throwing', async () => {
        const sc = await boot();
        spy(sc);
        sc.orch.setTextOnly(true);
        const { results } = await sc.orch.search('zzzqqq', 5);
        expect(results.every(r => Number.isFinite(r.score))).toBe(true);
    });

    it('an edit held back while text-only stores nothing: no vector, old chunks stay searchable', async () => {
        const sc = await boot();
        const seen = spy(sc);
        sc.orch.setTextOnly(true);
        const before = await sc.store.count();
        sc.vault.write('music.md', 'imogene heap concert setlist, tour dates and a new album', 2000);
        sc.vault.write('fresh.md', 'a brand new note about sourdough starters', 2000);
        // What FlushQueue does while text-only: the delta with embed off.
        await sc.orch.reindexDelta(['music.md', 'fresh.md'], [], { embed: false });
        expect(seen.embeds).toBe(0);
        expect(await sc.store.count()).toEqual(before);
        expect((await sc.orch.search('concert setlist', 5)).results[0].note_path).toBe('music.md');
        // Still dirty, so the drain after a successful load picks both up.
        const { dirty } = await sc.orch.computeDelta();
        expect(dirty.sort()).toEqual(['fresh.md', 'music.md']);
    });

    it('a delete still applies while text-only', async () => {
        const sc = await boot();
        spy(sc);
        sc.orch.setTextOnly(true);
        sc.vault.remove('pixel.md');
        await sc.orch.reindexDelta([], ['pixel.md'], { embed: false });
        expect((await sc.orch.search('pixel camera', 5)).results.map(r => r.note_path)).not.toContain('pixel.md');
    });

    it('leaving text-only embeds queries again', async () => {
        const sc = await boot();
        sc.orch.setTextOnly(true);
        await sc.orch.search('concert', 5);
        sc.orch.setTextOnly(false);
        const { entry } = await sc.orch.search('concert', 5);
        expect(entry.textOnly).toBeUndefined();
    });
});
