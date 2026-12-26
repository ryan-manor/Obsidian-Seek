import { describe, it, expect, vi, afterEach } from 'vitest';
import { IframeRunner, buildChildScript } from './iframe-runner';

// F5 — per-RPC timeout. A jetsam-killed iframe child never replies; without the
// timeout the parent promise hangs forever, stranding the embed catch's
// recycle+retry (search.ts embedOneBatch). We can't build a real srcdoc iframe in
// the node test env, so inject a live-looking iframe whose contentWindow.postMessage
// is a no-op (the child never answers) and drive the timer with fake timers.
afterEach(() => { vi.useRealTimers(); });

function withDeadIframe(): IframeRunner {
    const r = new IframeRunner();
    (r as unknown as { iframe: { contentWindow: { postMessage: () => void } } }).iframe = {
        contentWindow: { postMessage: () => { /* child never replies */ } },
    };
    return r;
}

describe('IframeRunner per-RPC timeout (F5)', () => {
    it('rejects a never-answered embedBatch with a recoverable TIMEOUT error', async () => {
        vi.useFakeTimers();
        const r = withDeadIframe();
        const p = r.embedBatch(['hello']);
        // tagged TIMEOUT (not DISPOSED) so the embed catch recycles+retries.
        const assertion = expect(p).rejects.toMatchObject({ code: 'TIMEOUT' });
        await vi.advanceTimersByTimeAsync(60_001);   // RPC_TIMEOUT_MS + 1
        await assertion;
    });

    it('a load RPC uses the longer ceiling (still pending past the embed timeout)', async () => {
        vi.useFakeTimers();
        const r = withDeadIframe();
        const p = r.load('some/repo', 'wasm', 'q4', true);
        let settled = false;
        p.then(() => { settled = true; }, () => { settled = true; });
        await vi.advanceTimersByTimeAsync(60_001);   // past the 60s embed ceiling
        expect(settled).toBe(false);                 // load gets LOAD_RPC_TIMEOUT_MS (180s), not 60s
        const assertion = expect(p).rejects.toMatchObject({ code: 'TIMEOUT' });
        await vi.advanceTimersByTimeAsync(120_001);   // total > 180s
        await assertion;
    });

    it('an uninitialized runner rejects immediately, not via the timeout', async () => {
        const r = new IframeRunner();   // no iframe injected
        await expect(r.embedBatch(['x'])).rejects.toThrow(/not initialized/);
    });
});

// Iframe child's RPC dispatch runs inside a srcdoc'd module script, which we
// can't execute in the node test env — so assert on the emitted source text
// that the child rejects postMessage events not sourced from window.parent
// before it ever reaches the RPC dispatcher (mirrors the parent-side
// `event.source !== this.iframe.contentWindow` guard in buildIframe()).
describe('iframe child message handler — source check', () => {
    it('gates RPC dispatch on event.source === window.parent', () => {
        const script = buildChildScript('https://example.com/cdn', 384);
        const handlerStart = script.indexOf("addEventListener('message', async (event)");
        expect(handlerStart).toBeGreaterThan(-1);
        const guardIdx = script.indexOf('event.source !== window.parent', handlerStart);
        const dispatchIdx = script.indexOf("data.type === 'load'", handlerStart);
        expect(guardIdx).toBeGreaterThan(handlerStart);
        expect(guardIdx).toBeLessThan(dispatchIdx);
    });
});

// tx.js pins non-WebKit engines to the asyncify ORT build for EVERY device,
// but that build has no CPU GatherBlockQuantized kernel — a device:'wasm'
// session can never load the shipped GBQ4 model on it (the r/ObsidianMD
// desktop failure; also all of Android). The child must rewrite the asyncify
// pin back to the plain build on BOTH wasm attempts (initial + SIMD retry).
describe('iframe child WASM path — plain-glue pin (CPU GBQ kernel)', () => {
    it('emits the asyncify→plain wasmPaths rewrite and applies it on the wasm path', () => {
        const script = buildChildScript('https://example.com/cdn', 384);
        // The override rewrites BOTH the .mjs glue and the .wasm binary.
        expect(script).toContain("'ort-wasm-simd-threaded.asyncify.mjs', 'ort-wasm-simd-threaded.mjs'");
        expect(script).toContain("'ort-wasm-simd-threaded.asyncify.wasm', 'ort-wasm-simd-threaded.wasm'");
        // Applied on the wasm fallback: initial attempt + the 'no available
        // backend' SIMD retry each get a fresh module instance, so each must
        // re-apply the override. Match the call-site text (assignment form),
        // not the bare identifier — indexOf on the identifier alone would
        // count the function DECLARATION as the first hit and pass even if
        // the retry-path re-application were deleted.
        const first = script.indexOf('wasmGlue = overrideGlueForWasm(env)');
        const second = script.indexOf('wasmGlue = overrideGlueForWasm(env)', first + 1);
        expect(first).toBeGreaterThan(-1);
        expect(second).toBeGreaterThan(first);
    });

    it('no-ops when wasmPaths is not the asyncify pin (WebKit plain path)', () => {
        const script = buildChildScript('https://example.com/cdn', 384);
        const fnStart = script.indexOf('function overrideGlueForWasm');
        expect(fnStart).toBeGreaterThan(-1);
        const guardIdx = script.indexOf("includes('ort-wasm-simd-threaded.asyncify.mjs')", fnStart);
        const rewriteIdx = script.indexOf('wp.mjs = ', fnStart);
        expect(guardIdx).toBeGreaterThan(fnStart);
        expect(guardIdx).toBeLessThan(rewriteIdx);
    });
});

// When 'auto' falls through to WASM and WASM ALSO fails, the child must not
// throw only the terminal wasm error — that discards webgpuError before
// loadModel can return a LoadResult, so the diagnostic report shows the wasm
// session error but never WHY WebGPU fell back (the blind spot in the
// r/ObsidianMD report). Assert the emitted child preserves both causes, on
// both wasm attempts.
describe('iframe child WASM fallback — preserves the WebGPU failure cause', () => {
    it('re-throws with both webgpu and wasm error context when webgpu was attempted', () => {
        const script = buildChildScript('https://example.com/cdn', 384);
        // The combined throw fires only when a WebGPU attempt recorded an error.
        expect(script).toContain('webgpuAttempted && webgpuError');
        expect(script).toContain('model load failed on both paths');
        expect(script).toMatch(/webgpu: '\s*\+\s*webgpuError/);
        // Both the initial wasm attempt and the SIMD retry route their
        // failures through the combining helper.
        const first = script.indexOf('wasmFail(e)');
        const second = script.indexOf('wasmFail(e2)');
        expect(first).toBeGreaterThan(-1);
        expect(second).toBeGreaterThan(first);
    });
});

// GH #11: tx.js 4.2.0 discovers files with revision 'main' even when we pin a
// commit, so offline those probes miss transformers-cache and the load dies with
// "Failed to fetch". The child wraps env.fetch to answer network failures from
// the cache, trying the pinned-revision key for /resolve/main/ URLs.
describe('iframe child offline fetch — cache fallback (GH #11)', () => {
    const script = buildChildScript('https://example.com/cdn', 384);
    const start = script.indexOf('function makeOfflineFetch');
    const end = script.indexOf('\n}\n', start) + 2;
    type F = (input: string, init?: unknown) => Promise<unknown>;
    // eslint-disable-next-line @typescript-eslint/no-implied-eval
    const makeOfflineFetch = new Function('TX_CACHE_NAME', script.slice(start, end) + '\nreturn makeOfflineFetch;')('transformers-cache') as
        (base: F, revision: string | null, open: (n: string) => Promise<{ match: (k: string) => Promise<unknown> }>) => F;
    const SHA = 'abc123';
    const pinned = 'https://huggingface.co/org/model/resolve/' + SHA + '/config.json';
    const store = new Map<string, unknown>([[pinned, 'CACHED_CONFIG']]);
    const open = async () => ({ match: async (k: string) => store.get(k) });
    const offline: F = async () => { throw new TypeError('Failed to fetch'); };

    it('is installed on every fresh transformers.js instance', () => {
        const fnStart = script.indexOf('async function freshTransformers(modelId, revision)');
        expect(fnStart).toBeGreaterThan(-1);
        expect(script.indexOf('env.fetch = makeOfflineFetch(env.fetch, revision', fnStart)).toBeGreaterThan(fnStart);
        expect(script).not.toMatch(/await freshTransformers\(modelId\)/);
    });

    it('maps a failed /resolve/main/ request to the pinned-revision cache entry', async () => {
        const f = makeOfflineFetch(offline, SHA, open);
        await expect(f('https://huggingface.co/org/model/resolve/main/config.json')).resolves.toBe('CACHED_CONFIG');
    });

    it('serves an exact cache hit for any URL when the network fails', async () => {
        const f = makeOfflineFetch(offline, null, open);
        await expect(f(pinned)).resolves.toBe('CACHED_CONFIG');
    });

    it('rethrows the network error when nothing is cached', async () => {
        const f = makeOfflineFetch(offline, SHA, open);
        await expect(f('https://huggingface.co/org/model/resolve/main/tokenizer.json')).rejects.toThrow('Failed to fetch');
    });

    it('answers an HTTP error from the cache too (hub down, rate limit, proxy)', async () => {
        for (const status of [403, 404, 429, 503]) {
            const f = makeOfflineFetch(async () => ({ ok: false, status }), SHA, open);
            await expect(f('https://huggingface.co/org/model/resolve/main/config.json')).resolves.toBe('CACHED_CONFIG');
        }
    });

    it('passes a good response through, and an HTTP error when nothing is cached', async () => {
        const ok = { ok: true, status: 200 }, res404 = { ok: false, status: 404 };
        await expect(makeOfflineFetch(async () => ok, SHA, open)('https://huggingface.co/org/model/resolve/main/tokenizer.json')).resolves.toBe(ok);
        await expect(makeOfflineFetch(async () => res404, SHA, open)('https://huggingface.co/org/model/resolve/main/tokenizer.json')).resolves.toBe(res404);
    });

    it('answers a pinned file from the cache without the network, which may hang', async () => {
        let calls = 0;
        const hangs: F = () => { calls++; return new Promise(() => {}); };
        const f = makeOfflineFetch(hangs, SHA, open);
        await expect(f('https://huggingface.co/org/model/resolve/main/config.json')).resolves.toBe('CACHED_CONFIG');
        await expect(f(pinned)).resolves.toBe('CACHED_CONFIG');
        expect(calls).toBe(0);
    });
});

// WebKit can fail a module import from its HTTP cache offline, so the child keeps
// transformers.js in transformers-cache and imports it from a blob.
describe('iframe child runtime cache', () => {
    const CDN = 'https://example.com/cdn';
    const script = buildChildScript(CDN, 384);
    const start = script.indexOf('async function runtimeBlob');
    const end = script.indexOf('\n}\n', start) + 2;
    type Doc = (u: string) => Promise<Response>;
    // eslint-disable-next-line @typescript-eslint/no-implied-eval
    const runtimeBlob = new Function('TX_CACHE_NAME', script.slice(start, end) + '\nreturn runtimeBlob;')('transformers-cache') as
        (url: string, open: (n: string) => Promise<unknown>, doFetch: Doc) => Promise<Blob | null>;
    const cacheOf = (store: Map<string, Response>) => async () => ({
        match: async (k: string) => store.get(k)?.clone(),
        put: async (k: string, r: Response) => { store.set(k, r); },
    });

    it('stores the runtime on the first fetch and needs no network after that', async () => {
        const store = new Map<string, Response>();
        const first = await runtimeBlob(CDN, cacheOf(store), async () => new Response('export {}'));
        expect(first?.type).toBe('text/javascript');
        expect(store.has(CDN)).toBe(true);
        const again = await runtimeBlob(CDN, cacheOf(store), async () => { throw new TypeError('Failed to fetch'); });
        expect(await again?.text()).toBe('export {}');
    });

    it('gives null, and stores nothing, when the runtime cannot be fetched', async () => {
        const store = new Map<string, Response>();
        expect(await runtimeBlob(CDN, cacheOf(store), async () => { throw new TypeError('Failed to fetch'); })).toBeNull();
        expect(await runtimeBlob(CDN, cacheOf(store), async () => new Response('', { status: 503 }))).toBeNull();
        expect(store.size).toBe(0);
    });

    // import() does not run inside new Function, so the test passes its own.
    const importWith = (store: Map<string, Response>, imp: (u: string) => Promise<unknown>, doFetch: Doc) => {
        const from = script.indexOf('let importGen = 0;');
        const src = script.slice(start, end) + script.slice(from, script.indexOf('\n}\n', from) + 2).replace(/\bimport\(/g, 'imp(');
        const caches = { open: async () => ({ ...(await cacheOf(store)()), delete: async (k: string) => store.delete(k) }) };
        // eslint-disable-next-line @typescript-eslint/no-implied-eval
        return new Function('TX_CACHE_NAME', 'CDN_URL', 'caches', 'fetch', 'imp', src + '\nreturn importRuntime;')(
            'transformers-cache', CDN, caches, doFetch, imp) as () => Promise<unknown>;
    };
    const good = { env: {}, AutoTokenizer: {} };

    it('imports the cached copy, a new module instance each time', async () => {
        const urls: string[] = [];
        const load = importWith(new Map([[CDN, new Response('x')]]), async (u) => { urls.push(u); return good; },
            async () => { throw new TypeError('Failed to fetch'); });
        expect(await load()).toBe(good);
        expect(await load()).toBe(good);
        expect(urls.every(u => u.startsWith('blob:'))).toBe(true);
        expect(new Set(urls).size).toBe(2);
    });

    it.each([
        ['has no exports', async () => ({})],
        ['does not parse', async () => { throw new SyntaxError('bad'); }],
    ])('drops a cached copy that %s and imports from the CDN', async (_, blobImport) => {
        const store = new Map([[CDN, new Response('')]]);
        const load = importWith(store, (u) => u.startsWith('blob:') ? blobImport() : Promise.resolve(good), async () => new Response('x'));
        expect(await load()).toBe(good);
        expect(store.has(CDN)).toBe(false);
    });

    it('is part of the download step', () => {
        expect(script).toContain('[CDN_URL, ...data.payload.files]');
    });
});

// A WebGPU call that hangs (rather than rejects) must not strand the Seek-engine
// load until the parent's 180 s RPC timeout: each GPU step is bounded so the
// load throws and loadModel falls back to ORT WASM (Android WebView drivers).
describe('iframe child Seek engine — bounded GPU steps', () => {
    const script = buildChildScript('https://example.com/cdn', 384);

    it('bounds adapter, device, encoder create and self-test, not the weight download', () => {
        // wgslDevice (shared adapter/device step) through both Seek-engine loaders.
        const fnStart = script.indexOf('async function wgslDevice');
        const body = script.slice(fnStart, script.indexOf('async function loadModel', fnStart));
        expect(body).toContain("gpuStep(navigator.gpu.requestAdapter(), 'requestAdapter')");
        expect(body).toContain("gpuStep(deviceP, 'requestDevice')");
        expect(body).toContain("'encoder create'");
        expect(body).toContain("gpuStep(enc.embed([WGSL_SELFTEST.ids]), 'self-test')");
        expect(body).not.toMatch(/gpuStep\(\s*wgslFetch/);
        // A device that resolves after its timeout is released.
        expect(body).toContain('deviceP.then((d) => { try { d.destroy(); }');
    });

    it('gpuStep rejects a hung promise and passes a settled one through', async () => {
        const start = script.indexOf('function gpuStep');
        const end = script.indexOf('\n}\n', start) + 2;
        // eslint-disable-next-line @typescript-eslint/no-implied-eval
        const gpuStep = new Function('WGSL_GPU_STEP_MS', script.slice(start, end) + '\nreturn gpuStep;')(20000) as
            (p: Promise<unknown>, label: string, ms?: number) => Promise<unknown>;
        await expect(gpuStep(new Promise(() => {}), 'requestDevice', 20)).rejects.toThrow('WGSL requestDevice timed out after 20 ms');
        await expect(gpuStep(Promise.resolve('dev'), 'requestDevice', 20)).resolves.toBe('dev');
    });
});
