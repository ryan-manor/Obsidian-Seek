// Cached model files that are damaged, or left over from other weights, are fetched once
// more instead of failing the same way on every retry.
import { afterEach, expect, it, vi } from 'vitest';

vi.mock('./model-registry', async (orig) => ({ ...(await orig<typeof import('./model-registry')>()), modelDownloadFiles: () => ['w.onnx'] }));

import { LocalEmbedder } from './embedder';

const WRONG = new Error('jina model files are not the ones this build expects (a, expected b)');
const URL_ = 'https://huggingface.co/org/m/resolve/main/w.onnx';

function setup(failures: Error[]) {
    const store = new Set([URL_, 'https://huggingface.co/org/other/resolve/main/w.onnx']);
    vi.stubGlobal('caches', {
        has: async () => true,
        open: async () => ({ keys: async () => [...store].map((url) => ({ url })), delete: async (r: { url: string }) => store.delete(r.url) }),
    });
    const e = new LocalEmbedder();
    const calls: string[] = [];
    e.onEngineLoad = (phase) => calls.push(phase);
    (e as unknown as { runner: unknown }).runner = {
        init: async () => ({ buildTimestamp: 't', cdnUrl: 'c', transformersVersion: '4.2.0', ready: true, error: null, initMs: 1 }),
        dispose: () => {},
        download: async () => { calls.push('download'); return { bytes: 0, fetched: 0 }; },
        load: async () => {
            const err = failures.shift();
            if (err) throw err;
            return { device: 'wasm', dtype: 'q4', coldStartMs: 1, warmupMs: null, warmupSkipped: false, webgpuAttempted: false, webgpuError: null, glue: null };
        },
    };
    return { e, calls, store, load: () => e.load('wasm', 'q4', 'org/m', null) };
}
afterEach(() => { vi.unstubAllGlobals(); });

it('wrong files are dropped and downloaded again, leaving other models alone', async () => {
    const { calls, store, load } = setup([WRONG]);
    await load();
    expect(calls).toEqual(['download', 'start', 'done', 'download', 'start', 'done']);
    expect([...store]).toEqual(['https://huggingface.co/org/other/resolve/main/w.onnx']);
});

it('a teardown during the sweep ends the load as disposed, not as an engine failure', async () => {
    const { e, load } = setup([WRONG]);
    const real = globalThis.caches;
    vi.stubGlobal('caches', { ...real, has: async () => { e.teardown(); return false; } });
    await expect(load()).rejects.toMatchObject({ code: 'DISPOSED' });
});

it('only once, and not for an engine failure', async () => {
    const twice = setup([WRONG, WRONG]);
    await expect(twice.load()).rejects.toThrow('this build expects');
    expect(twice.calls.filter((c) => c === 'download')).toHaveLength(2);
    const engine = setup([new Error('out of memory')]);
    await expect(engine.load()).rejects.toThrow('out of memory');
    expect(engine.calls.filter((c) => c === 'download')).toHaveLength(1);
    expect(engine.store.size).toBe(2);
});
