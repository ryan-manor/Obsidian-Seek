// The model download step that runs before load() (iframe-runner.ts downloadModelFiles).
// It exists so a slow connection cannot use up the GPU rung's budget or load()'s timeout
// and leave a healthy device on the CPU or on keyword-only search.
import { describe, it, expect, vi } from 'vitest';
import { buildChildScript } from './iframe-runner';
import { LocalEmbedder } from './embedder';
import { ACTIVE_MODEL_SPEC, JINA_BUILDS, ML97_GBQ4, modelDownloadFiles, modelSizeMB } from './model-registry';

type Fetch = (url: string, init: { signal: AbortSignal }) => Promise<Response>;
type Cache = { match: (u: string) => Promise<Response | undefined>; put: (u: string, r: Response) => Promise<void> };
type Download = (id: string, rev: string | null, files: string[], stallMs: number, open: (n: string) => Promise<Cache>, f: Fetch) => Promise<{ bytes: number; fetched: number }>;

const script = buildChildScript('https://example.com/cdn', 768, JINA_BUILDS.bc12full);
const start = script.indexOf('async function downloadModelFiles(');
// eslint-disable-next-line @typescript-eslint/no-implied-eval
const download = new Function(script.slice(start, script.indexOf('\n}\n', start) + 2) + '\nreturn downloadModelFiles;')() as Download;

function fakeCache() {
    const store = new Map<string, string>();
    const cache: Cache = {
        match: async (u) => (store.has(u) ? new Response(store.get(u)) : undefined),
        // Like the real one: the entry exists only once the whole body has been read.
        put: async (u, r) => { store.set(u, await r.text()); },
    };
    return { store, open: async () => cache };
}
const URL_OF = (f: string) => `https://huggingface.co/org/m/resolve/abc/${f}`;
const chunks = (n: number, gapMs: number, end: 'close' | 'hang' | 'error' = 'close'): Response => {
    let i = 0;
    return new Response(new ReadableStream<Uint8Array>({
        async pull(c) {
            if (i++ < n) { await new Promise((r) => setTimeout(r, gapMs)); c.enqueue(new TextEncoder().encode('x')); return; }
            if (end === 'close') c.close();
            else if (end === 'error') c.error(new TypeError('network error'));
            else await new Promise(() => {});
        },
    }));
};

describe('downloadModelFiles', () => {
    it('stores each missing file under the pinned url and skips the cached ones', async () => {
        const { store, open } = fakeCache();
        store.set(URL_OF('a'), 'old');
        const f = vi.fn<Fetch>(async () => new Response('hello'));
        expect(await download('org/m', 'abc', ['a', 'b'], 1000, open, f)).toEqual({ bytes: 5, fetched: 1 });
        expect(f.mock.calls.map((c) => c[0])).toEqual([URL_OF('b')]);
        expect(store.get(URL_OF('b'))).toBe('hello');
    });

    it('a slow download that keeps moving outlives the stall limit', async () => {
        const { store, open } = fakeCache();
        await download('org/m', 'abc', ['a'], 60, open, async () => chunks(8, 20));   // 160 ms in all
        expect(store.get(URL_OF('a'))).toBe('xxxxxxxx');
    });

    it('fails when bytes stop, or never start, and stores nothing', async () => {
        const { store, open } = fakeCache();
        await expect(download('org/m', 'abc', ['a'], 40, open, async () => chunks(1, 1, 'hang'))).rejects.toThrow(/model download failed \(a\).*no data for/);
        await expect(download('org/m', 'abc', ['a'], 40, open, () => new Promise(() => {}))).rejects.toThrow(/no data for/);
        expect(store.size).toBe(0);
    });

    it('fails on an HTTP error, a dropped connection and no network, and keeps the finished files', async () => {
        const { store, open } = fakeCache();
        const f: Fetch = async (u) => {
            if (u.endsWith('ok')) return new Response('1');
            if (u.endsWith('404')) return new Response('no', { status: 404 });
            if (u.endsWith('drop')) return chunks(1, 1, 'error');
            throw new TypeError('Load failed');
        };
        await expect(download('org/m', 'abc', ['ok', '404'], 1000, open, f)).rejects.toThrow(/HTTP 404/);
        await expect(download('org/m', 'abc', ['ok', 'drop'], 1000, open, f)).rejects.toThrow(/network error/);
        await expect(download('org/m', 'abc', ['ok', 'offline'], 1000, open, f)).rejects.toThrow(/Load failed/);
        expect([...store.keys()]).toEqual([URL_OF('ok')]);
    });

    it('a cache that is missing or refuses the write leaves the fetching to load()', async () => {
        const none = await download('org/m', 'abc', ['a'], 1000, async () => { throw new Error('SecurityError'); }, async () => new Response('1'));
        expect(none.fetched).toBe(0);
        const full: Cache = { match: async () => undefined, put: async () => { throw new Error('QuotaExceededError'); } };
        expect((await download('org/m', 'abc', ['a'], 1000, async () => full, async () => new Response('1'))).fetched).toBe(0);
    });

    it('drops the length of a compressed reply, which does not describe the decoded body', async () => {
        let stored: Response | null = null;
        const cache: Cache = { match: async () => undefined, put: async (_u, r) => { stored = r; await r.clone().text(); } };
        await download('org/m', 'abc', ['a'], 1000, async () => cache, async () => new Response('hello', { headers: { 'content-encoding': 'gzip', 'content-length': '3', 'content-type': 'application/json' } }));
        const h = stored!.headers;
        expect([h.get('content-encoding'), h.get('content-length'), h.get('content-type')]).toEqual([null, null, 'application/json']);
    });
});

describe('when the step runs', () => {
    const jina = JINA_BUILDS.bc12full;
    it('Jina from the hub: every file, config.json included', () => {
        expect(modelDownloadFiles(jina, jina.repo)).toEqual([...jina.files, 'config.json']);
    });
    it('not for granite, a debug override or a local folder', () => {
        expect(modelDownloadFiles(ML97_GBQ4, ML97_GBQ4.repo)).toBeNull();
        expect(modelDownloadFiles(jina, 'someone/else')).toBeNull();
        expect(modelDownloadFiles(jina, 'app://local/model')).toBeNull();
    });
    it('the default build loads exactly as before', async () => {
        const e = new LocalEmbedder();
        const calls: string[] = [];
        (e as unknown as { runner: unknown }).runner = {
            init: async () => ({ buildTimestamp: 't', cdnUrl: 'c', transformersVersion: '4.2.0', ready: true, error: null, initMs: 1 }),
            download: async () => { calls.push('download'); return { bytes: 0, fetched: 0 }; },
            load: async () => { calls.push('load'); return { device: 'wasm', dtype: 'q4', coldStartMs: 1, warmupMs: null, warmupSkipped: false, webgpuAttempted: false, webgpuError: null, glue: null }; },
        };
        await e.load('wasm', 'q4');
        expect(calls).toEqual(ACTIVE_MODEL_SPEC.engine ? ['download', 'load'] : ['load']);
    });
    it('Settings shows each build its own size', () => {
        expect([modelSizeMB(ML97_GBQ4), modelSizeMB(jina)]).toEqual([100, 150]);
    });
});
