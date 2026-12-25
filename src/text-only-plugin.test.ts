// Text-only at the plugin and modal level: what a failed ladder does to the load
// gate, the open modal, and Retry. (text-only.test.ts covers the orchestrator.)
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

// The suite is built for the default model; these scenarios are the Jina build's.
vi.mock('./text-only', async (orig) => ({ ...(await orig<typeof import('./text-only')>()), textOnlyFallback: () => true }));

import SeekPlugin from './main';
import { SeekSearchModal } from './search-modal';
import { DEFAULT_SETTINGS } from './types';

type P = {
    ensureModelLoaded(): Promise<void>;
    ensureSearchReady(): Promise<void>;
    ensureModalReady(): Promise<void>;
    retryModelLoad(opts?: { again?: boolean }): Promise<boolean>;
    prewarmModel(): Promise<void>;
    textOnlyState: { error: string; network: boolean } | null;
    unloading: boolean;
    retryAfterNetwork(): void;
    netRetryAt: number;
};

function plugin() {
    const ok = { actualDevice: 'wasm', dtype: 'q4', coldStartMs: 1, pass: true };
    const embedder = {
        loaded: false,
        load: vi.fn(async () => { embedder.loaded = true; return ok; }),
        teardown: vi.fn(() => { embedder.loaded = false; }),
    };
    const orchestrator = {
        textOnly: false,
        setTextOnly: vi.fn((on: boolean) => { orchestrator.textOnly = on; }),
        warmCaches: async () => {},
    };
    const runCatchUp = vi.fn();
    const p = Object.assign(Object.create(SeekPlugin.prototype) as object, {
        embedder, orchestrator, settings: DEFAULT_SETTINGS, modelLoadPromise: null,
        textOnly: null, textOnlyRetry: null, textOnlyNotified: false, netRetries: 0, netRetryAt: 0, netRetryTimer: 0, unloading: false, catchUpPending: false,
        app: { vault: { adapter: {} } },
        logger: { append: async () => {}, appendError: async () => {} },
        pushTaskContext: () => {}, popTaskContext: () => {}, warnOnModelIndexDrift: async () => {},
        buildModelBase: () => 'app://model', runCatchUp,
    }) as unknown as P;
    return { p, embedder, orchestrator, runCatchUp };
}

const BOTH = new Error('model load failed on both paths — webgpu: no adapter || wasm: out of memory');

describe('a load that fails on every engine', () => {
    it('enters text-only: search is ready, indexing callers fail fast, nothing stays resident', async () => {
        const { p, embedder, orchestrator } = plugin();
        embedder.load.mockRejectedValueOnce(BOTH);
        await expect(p.ensureModelLoaded()).rejects.toThrow('both paths');
        expect(p.textOnlyState?.error).toContain('both paths');
        expect(orchestrator.textOnly).toBe(true);
        expect(embedder.teardown).toHaveBeenCalledTimes(1);
        await expect(p.ensureSearchReady()).resolves.toBeUndefined();
        await expect(p.ensureModelLoaded()).rejects.toThrow('keyword-only');
        expect(embedder.load).toHaveBeenCalledTimes(1);   // no second walk of the ladder per caller
    });

    it.each([
        ['a teardown mid-load', (p: P) => Object.assign(new Error('disposed'), { code: 'DISPOSED' }), false],
        ['the plugin unloading', (p: P) => { p.unloading = true; return new Error('iframe gone'); }, false],
    ])('%s is not a failed ladder', async (_name, make) => {
        const { p, embedder, orchestrator } = plugin();
        embedder.load.mockImplementationOnce(async () => { throw make(p); });
        await expect(p.ensureModelLoaded()).rejects.toThrow();
        expect(p.textOnlyState).toBeNull();
        expect(orchestrator.textOnly).toBe(false);
    });
});

describe('retry out of text-only', () => {
    async function textOnly() {
        const h = plugin();
        h.embedder.load.mockRejectedValueOnce(BOTH);
        await h.p.ensureModelLoaded().catch(() => {});
        return h;
    }

    it('a success leaves text-only and drains the held-back edits', async () => {
        const { p, orchestrator, runCatchUp } = await textOnly();
        expect(await p.retryModelLoad()).toBe(true);
        expect(p.textOnlyState).toBeNull();
        expect(orchestrator.textOnly).toBe(false);
        expect(runCatchUp).toHaveBeenCalledTimes(1);
    });

    it('a failure stays text-only', async () => {
        const { p, embedder, orchestrator } = await textOnly();
        embedder.load.mockRejectedValueOnce(BOTH);
        expect(await p.retryModelLoad()).toBe(false);
        expect(p.textOnlyState).not.toBeNull();
        expect(orchestrator.textOnly).toBe(true);
    });

    it('two callers share one walk of the ladder and one answer', async () => {
        const { p, embedder } = await textOnly();
        let release!: () => void;
        embedder.load.mockImplementationOnce(() => new Promise((res) => { release = () => { embedder.loaded = true; res({ actualDevice: 'wasm', dtype: 'q4', coldStartMs: 1, pass: true }); }; }));
        const a = p.retryModelLoad(), b = p.retryModelLoad();
        await vi.waitFor(() => expect(release).toBeTypeOf('function'));
        release();
        expect(await Promise.all([a, b])).toEqual([true, true]);
        expect(embedder.load).toHaveBeenCalledTimes(2);   // the failed first load + one retry
    });

    it('a setting changed during a failing retry gets its own attempt', async () => {
        const { p, embedder } = await textOnly();
        embedder.load.mockRejectedValueOnce(BOTH);   // the retry in flight fails
        const first = p.retryModelLoad();
        const second = p.retryModelLoad({ again: true });   // e.g. Force CPU picked meanwhile
        expect(await first).toBe(false);
        expect(await second).toBe(true);
        expect(embedder.load).toHaveBeenCalledTimes(3);
    });

    it('"Download now" in text-only is a retry, not an unhandled rejection', async () => {
        const { p, embedder } = await textOnly();
        await expect(p.prewarmModel()).resolves.toBeUndefined();
        expect(embedder.loaded).toBe(true);
        expect(p.textOnlyState).toBeNull();
    });
});

describe('the open modal in text-only', () => {
    beforeEach(() => { vi.useFakeTimers(); });
    afterEach(() => { vi.useRealTimers(); });

    function modalOn(h: ReturnType<typeof plugin>) {
        const statuses: string[] = [];
        const search = vi.fn(async () => ({ results: [], entry: {} }));
        const glyph: boolean[] = [];
        const modal = new SeekSearchModal(
            {} as never,
            { search, warmEmbedder: () => {}, queryNeedsModel: () => true } as never,
            { appendError: async () => {} } as never,
            { ready: true, promise: Promise.resolve(), ensure: () => h.p.ensureModalReady() }, {} as never,
            undefined, undefined, () => (h.p.textOnlyState ? { textOnly: true } : null) as never,
        );
        const m = modal as unknown as Record<string, unknown>;
        m.renderStatus = (s: string) => { statuses.push(s); };
        m.renderResults = () => { statuses.push('results'); };
        m.renderEmpty = () => { statuses.push('empty'); };
        m.setSearching = () => {};
        m.field = { setModelReady: (on: boolean) => { glyph.push(on); } };
        const type = async (q: string) => {
            (m.scheduleSearch as (q: string) => void).call(modal, q);
            await vi.advanceTimersByTimeAsync(500);
        };
        return { type, statuses, search, glyph };
    }

    it('a typed query gets results, not a load error, and the glyph stays dim', async () => {
        const h = plugin();
        h.embedder.load.mockRejectedValueOnce(BOTH);
        await h.p.ensureModelLoaded().catch(() => {});
        const m = modalOn(h);
        await m.type('concert setlist');
        expect(m.statuses.at(-1)).toBe('results');
        expect(m.statuses.join(' ')).not.toContain('Model load failed');
        expect(m.search).toHaveBeenCalledTimes(1);
        expect(m.glyph.every((on) => on === false)).toBe(true);
        expect(h.embedder.load).toHaveBeenCalledTimes(1);   // typing does not re-walk the ladder
    });

    it('keeps answering while a retry is still walking the ladder', async () => {
        const h = plugin();
        h.embedder.load.mockRejectedValueOnce(BOTH);
        await h.p.ensureModelLoaded().catch(() => {});
        h.embedder.load.mockImplementationOnce(() => new Promise(() => {}));   // a retry that hangs
        void h.p.retryModelLoad();
        const m = modalOn(h);
        await m.type('concert setlist');
        expect(m.statuses.at(-1)).toBe('results');
    });
});

describe('a failed download', () => {
    const NET = new Error('model download failed (tokenizer.json): no data for 60 s');
    it('is retried at once, then spaced out, then left to the user', async () => {
        const { p, embedder } = plugin();
        embedder.load.mockRejectedValue(NET);
        await p.ensureModelLoaded().catch(() => {});
        expect(p.textOnlyState?.network).toBe(true);
        const retry = async () => { p.retryAfterNetwork(); await new Promise((r) => setTimeout(r, 0)); };
        await retry();
        expect(embedder.load).toHaveBeenCalledTimes(2);
        await retry();
        expect(embedder.load).toHaveBeenCalledTimes(2);   // inside the first minute
        for (let i = 0; i < 8; i++) { p.netRetryAt = 0; await retry(); }
        expect(embedder.load).toHaveBeenCalledTimes(6);   // 1 + NETWORK_RETRY_MAX
    });
    it('that succeeds on retry leaves keyword-only search', async () => {
        const { p, embedder, runCatchUp } = plugin();
        embedder.load.mockRejectedValueOnce(NET);
        await p.ensureModelLoaded().catch(() => {});
        p.retryAfterNetwork();
        await new Promise((r) => setTimeout(r, 0));
        expect(p.textOnlyState).toBeNull();
        expect(runCatchUp).toHaveBeenCalled();
    });
    it('is retried by the timer when no event comes, but not while the app is hidden', async () => {
        vi.useFakeTimers();
        try {
            const { p, embedder } = plugin();
            embedder.load.mockRejectedValue(NET);
            await p.ensureModelLoaded().catch(() => {});
            await vi.advanceTimersByTimeAsync(10_000);
            expect(embedder.load).toHaveBeenCalledTimes(2);
            (p as unknown as { visibilityDoc: unknown }).visibilityDoc = { visibilityState: 'hidden' };
            await vi.advanceTimersByTimeAsync(120_000);
            expect(embedder.load).toHaveBeenCalledTimes(2);
        } finally { vi.useRealTimers(); }
    });
    it('an engine failure is not retried by itself', async () => {
        const { p, embedder } = plugin();
        embedder.load.mockRejectedValueOnce(BOTH);
        await p.ensureModelLoaded().catch(() => {});
        p.retryAfterNetwork();
        expect(embedder.load).toHaveBeenCalledTimes(1);
    });
});
