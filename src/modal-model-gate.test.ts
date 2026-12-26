// The modal's model gate: queries with text wait for the model (reloading it if mobile
// unloaded it under an open modal), filter-only queries never ask for it.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import SeekPlugin from './main';
import { SearchOrchestrator } from './search';
import { SeekSearchModal } from './search-modal';
import { DEFAULT_SETTINGS } from './types';

// The orchestrator's real check, without building an index.
const needsModel = (q: string): boolean => SearchOrchestrator.prototype.queryNeedsModel.call(
    { buildFilterContext: () => ({ dateField: { key: 'created', createdProp: 'created' }, numericKeys: new Set(['price']) }), settings: DEFAULT_SETTINGS } as never, q);

function boot(opts: { ready?: boolean } = {}) {
    let loaded = opts.ready ?? true;
    let failure: Error | null = null;
    const statuses: string[] = [];
    const ensure = vi.fn(async () => {
        if (failure) throw failure;
        loaded = true;
    });
    const search = vi.fn(async (q: string) => {
        if (needsModel(q) && !loaded) throw new Error('Model not loaded.');
        return { results: [], entry: {} };
    });
    const appendError = vi.fn(async () => {});
    const orchestrator = { search, warmEmbedder: () => {}, queryNeedsModel: needsModel };
    const modal = new SeekSearchModal(
        {} as never, orchestrator as never, { appendError } as never,
        { ready: loaded, promise: Promise.resolve(), ensure }, {} as never,
    );
    const m = modal as unknown as Record<string, unknown>;
    m.renderStatus = (s: string) => { statuses.push(s); };
    m.renderResults = () => { statuses.push('results'); };
    m.renderEmpty = () => { statuses.push('empty'); };
    m.setSearching = () => {};
    const type = async (q: string) => {
        (m.scheduleSearch as (q: string) => void).call(modal, q);
        await vi.advanceTimersByTimeAsync(500);
    };
    return {
        modal, type, search, ensure, appendError, statuses,
        unload: () => { loaded = false; },
        fail: (e: Error | null) => { failure = e; },
    };
}

describe('search modal model gate', () => {
    beforeEach(() => { vi.useFakeTimers(); });
    afterEach(() => { vi.useRealTimers(); });

    it('reloads a model that was unloaded while the modal stayed open', async () => {
        const h = boot();
        await h.type('hong');
        h.unload();
        await h.type('hong kong');
        expect(h.statuses).toEqual(['results', 'results']);
    });

    it('runs a filter-only query without the model, even on a cold start', async () => {
        const h = boot({ ready: false });
        await h.type('#trips');
        expect(h.ensure).not.toHaveBeenCalled();
        expect(h.statuses).toEqual(['results']);
    });

    it('does not search again when the query is unchanged', async () => {
        const h = boot();
        await h.type('hong kong');
        await h.type('hong kong ');
        expect(h.search).toHaveBeenCalledTimes(1);
        await h.type('');
        await h.type('hong kong');
        expect(h.search).toHaveBeenCalledTimes(2);
    });

    it('reports a failed load, holds off, then retries', async () => {
        const h = boot({ ready: false });
        h.fail(new Error('no gpu'));
        await h.type('a');
        await h.type('ab');
        expect(h.ensure).toHaveBeenCalledTimes(1);
        expect(h.statuses.at(-1)).toBe('Model load failed: no gpu');
        h.fail(null);
        await vi.advanceTimersByTimeAsync(10_000);
        await h.type('ab');
        expect(h.statuses.at(-1)).toBe('results');
    });

    it('logs a failed search and lets the same query retry', async () => {
        const h = boot();
        h.search.mockRejectedValueOnce(new Error('boom'));
        await h.type('hong');
        expect(h.appendError).toHaveBeenCalledWith('seek-search:query', expect.any(Error));
        expect(h.statuses.at(-1)).toBe('Error: boom');
        await h.type('hong');
        expect(h.statuses.at(-1)).toBe('results');
    });
});

describe('Enter before the results land', () => {
    beforeEach(() => { vi.useFakeTimers(); });
    afterEach(() => { vi.useRealTimers(); });

    function open() {
        const h = boot();
        const opened: string[] = [];
        const m = h.modal as unknown as Record<string, unknown>;
        m.renderResults = (r: unknown[]) => { m.currentResults = r; m.selectedIndex = 0; };
        m.openResult = async (r: { note_path: string }) => { opened.push(r.note_path); };
        m.insertLink = m.insertLinkFor = async () => { opened.push('link'); };
        h.search.mockImplementation(async (q: string) => ({ results: [{ note_path: `${q}.md` }], entry: {} }) as never);
        const enter = () => (m.openSelected as (n: boolean) => void).call(h.modal, false);
        const start = (q: string) => (m.scheduleSearch as (q: string) => void).call(h.modal, q);
        return { ...h, opened, enter, start };
    }

    it('opens the new top hit, not the previous query\'s', async () => {
        const h = open();
        await h.type('old');
        h.start('new');
        h.enter();
        expect(h.opened).toEqual([]);
        await vi.advanceTimersByTimeAsync(500);
        expect(h.opened).toEqual(['new.md']);
        h.enter();
        expect(h.opened).toEqual(['new.md', 'new.md']);
    });

    it('is cancelled by typing on', async () => {
        const h = open();
        await h.type('old');
        h.start('new');
        h.enter();
        await h.type('newer');
        expect(h.opened).toEqual([]);
    });

    it('is cancelled by typing on, even if the query is the same so far', async () => {
        const h = open();
        h.start('new');
        h.enter();
        h.start('new ');
        await vi.advanceTimersByTimeAsync(500);
        expect(h.opened).toEqual([]);
    });

    it('ignores the arrows, which would pick a row of the new results', async () => {
        const h = open();
        await h.type('old');
        const m = h.modal as unknown as Record<string, unknown>;
        m.currentResults = [{ note_path: 'a.md' }, { note_path: 'b.md' }];
        m.shownCount = 2;
        h.start('new');
        (m.moveSelection as (d: number) => void).call(h.modal, 1);
        expect(m.selectedIndex).toBe(0);
    });

    it('is dropped when the search fails', async () => {
        const h = open();
        await h.type('old');
        h.search.mockRejectedValueOnce(new Error('boom'));
        h.start('new');
        h.enter();
        await vi.advanceTimersByTimeAsync(500);
        expect(h.opened).toEqual([]);
        await h.type('next');
        expect(h.opened).toEqual([]);
    });
});

describe('SearchOrchestrator.queryNeedsModel', () => {
    it.each(['#trips', '[pageType:places]', '[price:>5] path:Work/*', 'after:2026-10'])('%s: no', q => {
        expect(needsModel(q)).toBe(false);
    });
    it.each(['hong kong', '#trips hong kong', '[a:b] coffee'])('%s: yes', q => {
        expect(needsModel(q)).toBe(true);
    });
});

describe('ensureModelLoaded', () => {
    function plugin() {
        const embedder = { loaded: false, load: vi.fn(async () => { embedder.loaded = true; return { actualDevice: 'wasm', dtype: 'q4', coldStartMs: 1, pass: true }; }) };
        const p = Object.assign(Object.create(SeekPlugin.prototype) as object, {
            embedder, settings: DEFAULT_SETTINGS, modelLoadPromise: null,
            app: { vault: { adapter: {} } },
            logger: { append: async () => {}, appendError: async () => {} },
            orchestrator: { warmCaches: async () => {}, setTextOnly: () => {} },
            pushTaskContext: () => {}, popTaskContext: () => {}, warnOnModelIndexDrift: async () => {},
            buildModelBase: () => 'app://model', runCatchUp: () => {},
        }) as unknown as { ensureModelLoaded(): Promise<void>; retryModelLoad(): Promise<unknown> };
        return { p, embedder };
    }

    it('shares one load between concurrent callers', async () => {
        const { p, embedder } = plugin();
        await Promise.all([p.ensureModelLoaded(), p.ensureModelLoaded()]);
        expect(embedder.load).toHaveBeenCalledTimes(1);
    });

    it('loads again when the model was lost after a successful load', async () => {
        const { p, embedder } = plugin();
        await p.ensureModelLoaded();
        embedder.loaded = false;   // what a failed recycle() leaves behind
        await p.ensureModelLoaded();
        expect(embedder.load).toHaveBeenCalledTimes(2);
        expect(embedder.loaded).toBe(true);
    });

    it('stays keyword-only after a failed load until Retry', async () => {
        const { p, embedder } = plugin();
        embedder.load.mockRejectedValueOnce(new Error('no gpu'));
        await expect(p.ensureModelLoaded()).rejects.toThrow('no gpu');
        await expect(p.ensureModelLoaded()).rejects.toThrow('keyword-only');
        expect(embedder.load).toHaveBeenCalledTimes(1);
        await p.retryModelLoad();
        expect(embedder.loaded).toBe(true);
    });
});
