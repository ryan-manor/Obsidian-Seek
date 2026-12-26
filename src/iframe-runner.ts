// Hidden iframe that owns the model pipeline.
// Obsidian's CSP blocks import() of remote ES modules; a srcdoc iframe can import from jsdelivr.
// It also contains the model heap: removing the DOM node frees everything.

import type { Device, RequestedDevice, Dtype } from './types';
import { ACTIVE_MODEL_SPEC } from './model-registry';
import { WGSL_SELFTEST } from './wgsl-selftest';
import type { ModelSpec } from './model-registry';
import type { TableScoreRequest } from './table-preview';

declare const __BUILD_TS__: string;

// HARD FLOOR: do not go below 4.x. Older ORT-Web has a broken WebGPU rotary kernel (granite-r2
// needs it) and a slow WebGPU MatMulNBits, which q4 depends on. Re-bench before any version
// bump: the load path relies on tx.js internals (see the child script).
export const TRANSFORMERS_VERSION = '4.2.0';
const CDN_URL = `https://cdn.jsdelivr.net/npm/@huggingface/transformers@${TRANSFORMERS_VERSION}`;

// Warmup grid, injected into the child script. The parent's skip-warmup fingerprint covers both
// arrays, so changing either one re-warms every install.
//
// WARMUP_BATCH_SIZES: every batch size search.ts rollingBatchFor() can return, plus drain
// remainders. An unwarmed shape costs a WGSL compile mid-reindex.
//
// SEQ_BUCKETS: padding ladder, so Dawn sees O(buckets) shapes instead of one per token length.
// Log-spaced because chunk lengths are log-distributed.
export const WARMUP_BATCH_SIZES = [1, 2, 3, 4, 5, 6, 7, 8];
export const SEQ_BUCKETS = [32, 48, 64, 96, 128, 192, 256, 384, 512];

// Ladder for the single-embed (query) path. Queries are a handful of tokens, hence the low
// floors. Capped at 128: a longer query is truncated on the dense side only, and BM25 still
// sees all of it.
export const QUERY_SEQ_BUCKETS = [8, 16, 32, 48, 64, 96, 128];

// Default rows (batch * seq) per forward on the Seek engine; Jina gets its own per platform
// (platform.ts embedRowBudget). GPU activation memory scales with it (~24.6 KB/row for granite,
// allocated once at load), and it caps the longest non-preemptible GPU pass. Bigger batches are
// split by the shim. Must stay >= 512 (one max-length chunk).
export const WGSL_MAX_ROWS = 1024;

// Which shape grid a WebGPU load warms; see IframeRunner.load.
export type WarmupProfile = 'full' | 'query';

// Char-estimate selector, used only when embed-batch gets no bucket. It under-buckets dense text
// (URLs, paths, code), which truncates silently, so the index path uses selectIndexBucket.
// Keep identical to the copy in the child script.
export function selectBucket(charCount: number): number {
    const est = Math.ceil(charCount / 4.5);
    for (const b of SEQ_BUCKETS) if (est <= b) return b;
    return SEQ_BUCKETS[SEQ_BUCKETS.length - 1];
}

// Index-path selector over the exact token count (token-counts RPC), so the bucket holds the
// whole input. Only inputs the token-budget packer could not bring under the cap are truncated.
export function selectIndexBucket(tokenCount: number): number {
    for (const b of SEQ_BUCKETS) if (tokenCount <= b) return b;
    return SEQ_BUCKETS[SEQ_BUCKETS.length - 1];
}

// Query-path selector over the exact token count. Keep identical to the copy in the child script.
export function selectQueryBucket(tokenCount: number): number {
    for (const b of QUERY_SEQ_BUCKETS) if (tokenCount <= b) return b;
    return QUERY_SEQ_BUCKETS[QUERY_SEQ_BUCKETS.length - 1];
}
const IFRAME_ID = 'seek-runtime-iframe';
const READY_TIMEOUT_MS = 30_000;

// Per-RPC timeout. If iOS kills the iframe's process or the WebGPU device is lost, the child never
// replies; without this the caller's recycle-and-retry (search.ts embedOneBatch) waits forever.
// Rejects with code 'TIMEOUT', distinct from teardown's 'DISPOSED'. A load may stream the model
// from the CDN, so it gets longer.
const RPC_TIMEOUT_MS = 60_000;
const LOAD_RPC_TIMEOUT_MS = 180_000;
// The separate download step (Jina, EG2) is bounded by progress, not size: the child
// fails after DOWNLOAD_STALL_MS without a byte. This is only the backstop for a dead one.
const DOWNLOAD_RPC_TIMEOUT_MS = 60 * 60_000;

export interface IframeInit {
    buildTimestamp: string;
    cdnUrl: string;
    transformersVersion: string;
    ready: boolean;
    error: string | null;
    // Wall time of buildIframe(); 0 when the iframe was already live.
    initMs: number;
}

export interface LoadResult {
    device: Device;
    // 'ort' = transformers.js on ONNX Runtime, 'wgsl' = the Seek engine (src/wgsl-engine).
    // device is 'webgpu' for both GPU engines.
    engine?: 'ort' | 'wgsl';
    // Why the Seek engine failed when the load fell back to ORT, else null.
    wgslError?: string | null;
    dtype: Dtype;
    coldStartMs: number;
    // Time of the WebGPU warmup loop, included in coldStartMs. null when it did not run: WASM,
    // the Seek engine, or skipped by the parent's fingerprint cache (warmupSkipped).
    warmupMs: number | null;
    // True only on the ORT WebGPU path, when the parent passed skipWarmup.
    warmupSkipped: boolean;
    webgpuAttempted: boolean;
    webgpuError: string | null;
    // ort-wasm glue variant an override selected: 'jspi' | 'asyncify' (WebKit WebGPU attempt) or
    // 'plain' (non-WebKit wasm). null when no override applied.
    glue: string | null;
    // WASM only: whether the session runs in ort-web's proxy worker, off the main thread.
    // The webgpu EP can't use the proxy.
    proxy: boolean;
    proxyAttempted: boolean;
    proxyError: string | null;
    // A degraded but working engine state for the load log, e.g. the Seek engine on its f32
    // kernels because the f16 ones failed the self-test.
    engineNote?: string | null;
}

// Unsolicited child-to-parent push: WebGPU device lifecycle events.
export type IframeEvent = Record<string, string | number | boolean | null>;

export interface EmbedResult {
    vector: Float32Array;
    latencyMs: number;
}

// Raw samples per cell; the parent computes the statistics. pipe is the production pipeline()
// total on the same inputs, a check on tokenize + forward + post.
export interface RawProfileCell {
    batchSize: number;
    seqBucket: number;
    reps: number;
    tokenize: number[];
    forward: number[];
    post: number[];
    pipe: number[];
}

export interface RawProfile {
    cells: RawProfileCell[];
}

export interface AppLocalFetchResult {
    // true: a 2xx response. false: non-2xx, or fetch threw.
    ok: boolean;
    status: number | null;
    body: string | null;
    error: string | null;
}

interface Pending {
    type: string;
    resolve: (value: unknown) => void;
    reject: (error: Error) => void;
    timer?: number;
}

// Child-to-parent payload: RPC replies plus __ready / __error / __event.
interface IframeMsg {
    id: string;
    ok?: boolean;
    result?: unknown;
    error?: string;
    event?: IframeEvent;
}

export class IframeRunner {
    private iframe: HTMLIFrameElement | null = null;
    private pending = new Map<string, Pending>();
    private listener: ((e: MessageEvent) => void) | null = null;
    // Receiver for '__event' pushes. Survives recycle (same runner); the embedder re-wires it
    // after teardown(), which swaps the runner.
    onEvent: ((event: IframeEvent) => void) | null = null;

    constructor(private readonly maxRows: number = WGSL_MAX_ROWS) {}

    async init(): Promise<IframeInit> {
        const result: IframeInit = {
            buildTimestamp: __BUILD_TS__,
            cdnUrl: CDN_URL,
            transformersVersion: TRANSFORMERS_VERSION,
            ready: false,
            error: null,
            initMs: 0,
        };
        // Guards sequential re-entry only: a second buildIframe() would append a duplicate iframe and
        // leak the first listener. Concurrent callers are serialized by LocalEmbedder's _initPromise.
        if (this.iframe?.contentWindow) {
            result.ready = true;
            return result;
        }
        const t0 = performance.now();
        try {
            await this.buildIframe();
            result.ready = true;
        } catch (e) {
            result.error = String(e);
            // A failed bootstrap leaves the iframe attached with a live contentWindow, which the guard
            // above and send() would read as usable. Unwind so the next init() rebuilds.
            this.dispose();
        }
        result.initMs = parseFloat((performance.now() - t0).toFixed(2));
        return result;
    }

    private buildIframe(): Promise<void> {
        return new Promise((resolve, reject) => {
            const timeout = window.setTimeout(
                () => reject(new Error(`iframe ready timeout after ${READY_TIMEOUT_MS}ms`)),
                READY_TIMEOUT_MS,
            );

            this.listener = (event: MessageEvent) => {
                if (!this.iframe || event.source !== this.iframe.contentWindow) return;
                const data = event.data as IframeMsg | undefined;
                if (!data || typeof data !== 'object') return;

                if (data.id === '__ready') { window.clearTimeout(timeout); resolve(); return; }
                if (data.id === '__error') {
                    window.clearTimeout(timeout);
                    reject(new Error(`iframe bootstrap failed: ${data.error}`));
                    return;
                }
                if (data.id === '__event') {
                    // Handler errors must not break RPC dispatch.
                    try { this.onEvent?.(data.event as IframeEvent); } catch { /* swallow */ }
                    return;
                }
                const p = this.pending.get(data.id);
                if (!p) return;
                this.pending.delete(data.id);
                if (p.timer) window.clearTimeout(p.timer);
                if (data.ok) p.resolve(data.result);
                else p.reject(new Error(data.error ?? 'iframe error'));
            };
            window.addEventListener('message', this.listener);

            // window.document, not activeDocument: the iframe must outlive any popout window, and its
            // postMessage must reach the `window` listener bound above.
            this.iframe = window.document.createElement('iframe');
            this.iframe.id = IFRAME_ID;
            this.iframe.addClass('seek-hidden');
            // LOAD-BEARING: no `sandbox` attribute. Without it a srcdoc iframe inherits Obsidian's real
            // origin (`capacitor://localhost` on iOS, `app://obsidian.md` on desktop). The model fetch
            // from the HF CDN and the Cache API partition shared with model-registry.ts's eviction both
            // need that; an opaque `null` origin breaks both on iOS.
            window.document.body.appendChild(this.iframe);

            const childScript = buildChildScript(CDN_URL, ACTIVE_MODEL_SPEC.dim, ACTIVE_MODEL_SPEC, this.maxRows);
            this.iframe.srcdoc =
                `<!DOCTYPE html><html><body><script type="module">${childScript}</script></body></html>`;
        });
    }

    private send<T>(type: string, payload: unknown, timeoutMs: number = RPC_TIMEOUT_MS): Promise<T> {
        if (!this.iframe?.contentWindow) {
            return Promise.reject(new Error('iframe not initialized'));
        }
        const id = (crypto as { randomUUID?: () => string }).randomUUID
            ? (crypto as { randomUUID: () => string }).randomUUID()
            : `id-${Date.now()}-${Math.random()}`;
        return new Promise<T>((resolve, reject) => {
            const timer = window.setTimeout(() => {
                if (!this.pending.delete(id)) return;
                reject(Object.assign(
                    new Error(`iframe RPC '${type}' timed out after ${timeoutMs}ms`),
                    { code: 'TIMEOUT' },
                ));
            }, timeoutMs);
            this.pending.set(id, { type, resolve: resolve as (v: unknown) => void, reject, timer });
            this.iframe!.contentWindow!.postMessage({ id, type, payload }, '*');
        });
    }

    // skipWarmup: the parent's fingerprint says this grid is already compiled (embedder.ts).
    // warmupProfile: 'full' warms the indexer grid plus the query floors; 'query' warms batch 1 on
    // QUERY_SEQ_BUCKETS only, for a session that never indexes on WebGPU.
    load(modelId: string, device: RequestedDevice, dtype: Dtype, skipWarmup: boolean, revision?: string | null, warmupProfile: WarmupProfile = 'full'): Promise<LoadResult> {
        return this.send<LoadResult>('load', { modelId, device, dtype, skipWarmup, revision: revision ?? null, warmupProfile }, LOAD_RPC_TIMEOUT_MS);
    }

    // Put the model's files in the cache before load(), so a slow connection counts
    // against neither load()'s timeout nor the GPU rung's budget (seekLadder).
    download(modelId: string, revision: string | null, files: string[]): Promise<{ bytes: number; fetched: number }> {
        return this.send<{ bytes: number; fetched: number }>('download', { modelId, revision, files }, DOWNLOAD_RPC_TIMEOUT_MS);
    }

    embed(text: string): Promise<EmbedResult> {
        return this.send<EmbedResult>('embed', { text });
    }

    // Ask the engine to wake an idle GPU before a query. One-way: no reply and no timeout; the
    // child drops it when no model is loaded.
    // Keep postMessage a plain statement, never `return`ed: from a timer, WebKit's strict-
    // mode tail calls would leave no caller on the stack, event.source would not be this
    // window, and the child's source check would drop the message.
    warm(): void {
        this.iframe?.contentWindow?.postMessage({ id: '__warm', type: 'warm' }, '*');
    }

    // bucket: the rung from selectIndexBucket, used verbatim as max_length. Omitting it falls back
    // to the char estimate (selectBucket).
    embedBatch(texts: string[], bucket?: number): Promise<{ vectors: Float32Array[]; latencyMs: number }> {
        return this.send<{ vectors: Float32Array[]; latencyMs: number }>('embed-batch', { texts, bucket });
    }

    // Exact token counts, special tokens included, from the pipeline's own tokenizer. No forward.
    // Never approximate these in the parent.
    tokenCounts(texts: string[]): Promise<number[]> {
        return this.send<number[]>('token-counts', { texts });
    }

    // Preview sentence scores from the token table (table-preview.ts); null when the
    // engine in use has no table.
    tableScores(request: TableScoreRequest): Promise<number[][] | null> {
        return this.send<number[][] | null>('table-scores', request);
    }

    // Load only the tokenizer, no model weights. Lets the sidecar hydrate reproduce the token-budget
    // splits, and so the exact chunk_ids, without a model load. Idempotent.
    loadTokenizer(modelId: string, revision?: string | null): Promise<{ ok: boolean; cached: boolean }> {
        return this.send<{ ok: boolean; cached: boolean }>('load-tokenizer', { modelId, revision: revision ?? null }, LOAD_RPC_TIMEOUT_MS);
    }

    // Diagnostic only: runs tokenizer, model and readback separately with a clock between them.
    profile(batchSizes: number[], seqBuckets: number[], reps: number): Promise<RawProfile> {
        // A full matrix can run for minutes.
        return this.send<RawProfile>('embed-profile', { batchSizes, seqBuckets, reps }, 600_000);
    }

    // Probe whether the iframe can fetch a vault resource through Obsidian's resource URL scheme.
    appLocalFetch(url: string): Promise<AppLocalFetchResult> {
        return this.send<AppLocalFetchResult>('app-local-fetch', { url });
    }

    dispose(): void {
        if (this.listener) {
            window.removeEventListener('message', this.listener);
            this.listener = null;
        }
        if (this.iframe?.parentNode) this.iframe.parentNode.removeChild(this.iframe);
        this.iframe = null;
        // 'DISPOSED' marks an intentional teardown. The embed catch must not recycle on it, or it
        // would reload the model into an unloaded plugin.
        for (const [, p] of this.pending) {
            if (p.timer) window.clearTimeout(p.timer);
            p.reject(Object.assign(new Error('iframe disposed'), { code: 'DISPOSED' }));
        }
        this.pending.clear();
    }

    // Reject the in-flight embeds, which would hang on a lost WebGPU device until the RPC timeout. Not
    // 'DISPOSED', so that the index pass recycles and retries. A load or download goes on: the child
    // moves to the CPU by itself.
    failInflight(message: string): void {
        for (const [id, p] of this.pending) {
            if (p.type === 'load' || p.type === 'download') continue;
            if (p.timer) window.clearTimeout(p.timer);
            this.pending.delete(id);
            p.reject(Object.assign(new Error(message), { code: 'DEVICE_LOST' }));
        }
    }
}

// Seek engine bundle (esbuild define, see esbuild.config.mjs). Absent under vitest, where the
// child script is only inspected as text.
declare const __WGSL_ENGINE_SRC__: string | undefined;
const WGSL_ENGINE_SRC = typeof __WGSL_ENGINE_SRC__ === 'string' ? __WGSL_ENGINE_SRC__ : '';

// Max sequences per forward for the EG2 and Jina encoders; bounds the batch for short rows.
export const EG2_MAX_B = 32;

export function buildChildScript(cdnUrl: string, outputDim: number, spec: ModelSpec = ACTIVE_MODEL_SPEC, maxRows: number = WGSL_MAX_ROWS): string {
    // What the child needs to know about a Seek-engine-only encoder ('eg2' or 'jina'); null for
    // granite. The child calls it `EG2` for both, and kind picks the loader and encoder.
    const eg2 = spec.engine === 'eg2' || spec.engine === 'jina'
        ? { kind: spec.engine, prompts: spec.prompts, graphFile: spec.graphFile, dataFile: spec.dataFile, maxB: EG2_MAX_B,
            selftest: spec.selfTest, weightsId: spec.weightsId ?? null,
            tableMean: spec.tableMean ?? null }
        : null;
    // Script that runs inside the iframe. It is a template literal: child code and comments must
    // not use backticks or ${} beyond the substitutions, and backslashes need doubling.
    // Child comments ship in main.js, so keep them short.
    return `
${WGSL_ENGINE_SRC}
const CDN_URL = ${JSON.stringify(cdnUrl)};
const WARMUP_BATCH_SIZES = ${JSON.stringify(WARMUP_BATCH_SIZES)};
const SEQ_BUCKETS = ${JSON.stringify(SEQ_BUCKETS)};
const QUERY_SEQ_BUCKETS = ${JSON.stringify(QUERY_SEQ_BUCKETS)};
const WGSL_MAX_ROWS = ${JSON.stringify(maxRows)};
const WGSL_SELFTEST = ${JSON.stringify(WGSL_SELFTEST)};
const EG2 = ${JSON.stringify(eg2)};
let pipeline = null;
// Tokenizer without a model, for the sidecar hydrate. Dropped once a model load succeeds.
let standaloneTokenizer = null;
// 'webgpu' | 'wasm'. Picks the padding mode: WebGPU pads to the bucket because Dawn compiles
// per tensor shape; the CPU has no such constraint and pads to the longest text in the batch.
let currentDevice = null;

// WebKit only: the ort-wasm glue asks for a shared WebAssembly.Memory with a 4 GiB maximum,
// which fails at instantiation on a memory-pressured iPhone. Clamp it before any wasm loads.
const WASM_MAX_PAGES = 8192; // 512 MiB (64 KiB pages). Raise if a model load hits a memory-growth RangeError; lower toward 6144 if iOS still kills the app mid-index.
if (typeof isWebKit === 'function' && isWebKit() && typeof WebAssembly !== 'undefined' && WebAssembly.Memory) {
    const OrigMemory = WebAssembly.Memory;
    const ClampedMemory = function (desc) {
        if (desc && typeof desc === 'object' && typeof desc.maximum === 'number' && desc.maximum > WASM_MAX_PAGES) {
            desc = Object.assign({}, desc, { maximum: WASM_MAX_PAGES });
        }
        return new OrigMemory(desc);
    };
    ClampedMemory.prototype = OrigMemory.prototype;
    try { WebAssembly.Memory = ClampedMemory; } catch (_) { /* frozen global -- leave default */ }
}

// WebGPU loss diagnostics. device.lost fires when the GPU process dies; a killed WebContent
// process reports nothing, so a crash without this event means the page itself died.
// ORT-Web creates its device internally, so hook requestDevice to see every one.
let deviceSeq = 0;
let gpuEventBudget = 12;
function postGpuEvent(event) {
    if (gpuEventBudget <= 0) return;
    gpuEventBudget--;
    try { window.parent.postMessage({ id: '__event', event }, '*'); } catch (_) {}
}
if (navigator.gpu && typeof GPUAdapter !== 'undefined') {
    const origRequestDevice = GPUAdapter.prototype.requestDevice;
    GPUAdapter.prototype.requestDevice = async function (desc) {
        const device = await origRequestDevice.call(this, desc);
        const seq = ++deviceSeq;
        try {
            postGpuEvent({
                kind: 'webgpu-device-created',
                deviceSeq: seq,
                requiredFeatures: desc && desc.requiredFeatures ? Array.from(desc.requiredFeatures).map(String).join(',') : '',
                requiredLimitCount: desc && desc.requiredLimits ? Object.keys(desc.requiredLimits).length : 0,
            });
            device.lost.then((info) => {
                postGpuEvent({
                    kind: 'webgpu-device-lost',
                    deviceSeq: seq,
                    reason: String((info && info.reason) || 'unknown'),
                    message: String((info && info.message) || '').slice(0, 300),
                });
            }, () => {});
            device.addEventListener('uncapturederror', (e) => {
                const err = e && e.error;
                postGpuEvent({
                    kind: 'webgpu-uncaptured-error',
                    deviceSeq: seq,
                    error: String((err && err.message) || err).slice(0, 300),
                });
            });
        } catch (_) { /* diagnostics must never break the load path */ }
        return device;
    };
}

// Injected from the parent's model spec, so it can't drift from the sidecar record stride.
// Vectors at this width pass through; wider (Matryoshka) ones are truncated and renormalized.
const OUTPUT_DIM = ${JSON.stringify(outputDim)};

// q4 first; fp32 (1.23 GB) is the fallback if q4 shaders fail to compile. No q4f16: Gemma's
// LayerNorm fails on Dawn at half precision (ORT #26732).
const WEBGPU_DTYPE_LADDER = ['q4', 'fp32'];

function selectQueryBucket(tokenCount) {
    for (const b of QUERY_SEQ_BUCKETS) { if (tokenCount <= b) return b; }
    return QUERY_SEQ_BUCKETS[QUERY_SEQ_BUCKETS.length - 1];
}

function selectBucket(charCount) {
    const est = Math.ceil(charCount / 4.5);
    for (const b of SEQ_BUCKETS) { if (est <= b) return b; }
    return 512;
}

// ORT #26827: WebKit's WASM compiler can loop forever, using all memory, when WebGPU mode is
// active. Electron's UA also contains "Safari", so exclude it.
function isWebKit() {
    const ua = navigator.userAgent;
    return /Safari/.test(ua) && !/Chrome/.test(ua) && !/Electron/.test(ua);
}

function sliceAndRenormalize(vec, targetDim) {
    if (vec.length <= targetDim) return vec;
    const sliced = new Float32Array(targetDim);
    for (let i = 0; i < targetDim; i++) sliced[i] = vec[i];
    let norm = 0;
    for (let i = 0; i < targetDim; i++) norm += sliced[i] * sliced[i];
    norm = Math.sqrt(norm);
    if (norm > 0) for (let i = 0; i < targetDim; i++) sliced[i] /= norm;
    return sliced;
}

// tx.js 4.2.0 chains every session creation on one module-level promise with no rejection
// handler, so one failed load makes every later one rethrow the first error. Give each attempt
// a fresh module: a new blob URL, or for a CDN import a new fragment (fetch ignores it).
//
// tx.js 4.2.0's file discovery ignores the pinned revision and probes /resolve/main/, while our
// files are cached under /resolve/<sha>/. A commit's files never change, so answer those from
// transformers-cache first: a dead connection can hang instead of failing. Anything else goes to
// the network, then to the cache on a network error or an HTTP error status.
const TX_CACHE_NAME = 'transformers-cache';
function makeOfflineFetch(baseFetch, revision, openCache) {
    return async function offlineFetch(input, init) {
        const url = typeof input === 'string' ? input : (input && (input.url || input.href)) || String(input);
        const lookup = async (key) => {
            try { return await (await openCache(TX_CACHE_NAME)).match(key); } catch (_) { return undefined; }
        };
        if (revision && revision !== 'main') {
            const pinned = url.replace('/resolve/main/', '/resolve/' + revision + '/');
            const hit = pinned.includes('/resolve/' + revision + '/') ? await lookup(pinned) : undefined;
            if (hit) return hit;
        }
        let res = null, err = null;
        try {
            res = await baseFetch(input, init);
            if (res.ok !== false) return res;
        } catch (e) { err = e; }
        const hit = await lookup(url);
        if (hit) return hit;
        if (res) return res;
        throw err;
    };
}

// transformers.js itself, from transformers-cache like the model. The HTTP cache is not enough:
// WebKit can fail a module import from it offline, and any browser may evict it. Null when
// it can't be fetched or stored; the caller then imports from the CDN.
async function runtimeBlob(url, openCache, doFetch) {
    try {
        const cache = await openCache(TX_CACHE_NAME);
        let resp = await cache.match(url);
        if (!resp) {
            resp = await doFetch(url);
            if (!resp.ok) return null;
            try { await cache.put(url, resp.clone()); } catch (_) { /* best-effort */ }
        }
        return new Blob([await resp.arrayBuffer()], { type: 'text/javascript' });
    } catch (_) { return null; }
}

let importGen = 0;
let runtime = null;
async function importRuntime() {
    importGen++;
    runtime = runtime || await runtimeBlob(CDN_URL, (n) => caches.open(n), (u) => fetch(u));
    if (runtime) {
        // A new URL is a new module instance. Not revoked: ORT's proxy worker starts from it later.
        try {
            const mod = await import(URL.createObjectURL(runtime));
            if (mod.env && mod.AutoTokenizer) return mod;
        } catch (_) { /* damaged, or blob imports are blocked */ }
        // Drop it, or a damaged copy would fail every later load too.
        runtime = null;
        try { await (await caches.open(TX_CACHE_NAME)).delete(CDN_URL); } catch (_) { /* best-effort */ }
    }
    return import(CDN_URL + (importGen > 1 ? '#seek-gen-' + importGen : ''));
}

async function freshTransformers(modelId, revision) {
    const mod = await importRuntime();
    const { pipeline: createPipeline, env, AutoTokenizer, AutoModel, Tensor } = mod;
    if (typeof caches !== 'undefined' && typeof env.fetch === 'function') {
        env.fetch = makeOfflineFetch(env.fetch, revision, (n) => caches.open(n));
    }
    // A model id with a URL scheme outside the HF hub means local weights, fetched from the
    // vault resource URL.
    const isLocalBase = modelId.includes('://') && !modelId.includes('huggingface.co');
    env.allowLocalModels = isLocalBase;
    env.allowRemoteModels = !isLocalBase;
    env.useBrowserCache = !isLocalBase;
    return { createPipeline, env, AutoTokenizer, AutoModel, Tensor };
}

// Tokenizer only. AutoTokenizer creates no ORT session, so it can't poison the module.
async function loadTokenizer(modelId, revision) {
    if (standaloneTokenizer || pipeline) return { ok: true, cached: true };
    const { AutoTokenizer } = await freshTransformers(modelId, revision);
    if (!AutoTokenizer) throw new Error('transformers.js export missing AutoTokenizer — API changed?');
    const tok = await AutoTokenizer.from_pretrained(modelId, revision ? { revision } : {});
    // A model load that finished meanwhile brought its own tokenizer; don't keep a duplicate.
    // EG2 counts include the document prompt, as the loaded pipeline's do.
    if (!pipeline) standaloneTokenizer = EG2 ? ((t) => tok(EG2.prompts.document + t)) : tok;
    return { ok: true, cached: false };
}

// tx.js 4.2.0 pins Safari, WKWebView included, to the plain ort-wasm glue, which has no
// webgpuInit, so the webgpu EP always fails there. Swap in a WebGPU-capable build (jspi if the
// engine has it, else asyncify). Must run after import and before the first createPipeline,
// which caches the path. Only for the WebGPU attempt: the pin may guard against ORT #26827.
function overrideWebkitGlueForWebgpu(env) {
    const wp = env.backends.onnx.wasm.wasmPaths;
    if (!wp || typeof wp !== 'object' || !wp.mjs) return null;
    if (!String(wp.mjs).includes('ort-wasm-simd-threaded.mjs')) return null; // not the Safari plain pin
    const variant = typeof WebAssembly.Suspending === 'function' ? 'jspi' : 'asyncify';
    wp.mjs = String(wp.mjs).replace('ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.' + variant + '.mjs');
    wp.wasm = String(wp.wasm).replace('ort-wasm-simd-threaded.wasm', 'ort-wasm-simd-threaded.' + variant + '.wasm');
    return variant;
}

// The reverse, for wasm sessions off WebKit. tx.js picks the asyncify glue there, whose CPU
// kernels lack GatherBlockQuantized, so a q4 session can't be created. Pin the plain build.
function overrideGlueForWasm(env) {
    const wp = env.backends.onnx.wasm.wasmPaths;
    if (!wp || typeof wp !== 'object' || !wp.mjs) return null;
    if (!String(wp.mjs).includes('ort-wasm-simd-threaded.asyncify.mjs')) return null; // already plain
    wp.mjs = String(wp.mjs).replace('ort-wasm-simd-threaded.asyncify.mjs', 'ort-wasm-simd-threaded.mjs');
    wp.wasm = String(wp.wasm).replace('ort-wasm-simd-threaded.asyncify.wasm', 'ort-wasm-simd-threaded.wasm');
    return 'plain';
}

async function tryWebgpu(modelId, preferredDtype, revision) {
    const order = [preferredDtype, ...WEBGPU_DTYPE_LADDER.filter(d => d !== preferredDtype)];
    const errors = [];
    for (const d of order) {
        try {
            const { createPipeline, env } = await freshTransformers(modelId, revision);
            const glue = overrideWebkitGlueForWebgpu(env);
            try {
                // WebKit: ORT's default bucket mode keeps every storage-buffer size it ever allocated,
                // which gets the page killed on iPhone. lazyRelease frees them after each run, at some
                // throughput cost, so desktop keeps the default.
                const opts = isWebKit()
                    ? { device: 'webgpu', dtype: d, session_options: { extra: { 'ep.webgpuExecutionProvider.storageBufferCacheMode': 'lazyRelease' } } }
                    : { device: 'webgpu', dtype: d };
                if (revision) opts.revision = revision;
                const p = await createPipeline('feature-extraction', modelId, opts);
                return { pipeline: p, dtype: d, errors, glue };
            } catch (e) {
                errors.push(d + (glue ? ' (glue:' + glue + ')' : '') + ': ' + String(e));
            }
        } catch (e) {
            errors.push(d + ': import failed: ' + String(e));
        }
    }
    throw new Error('all WebGPU dtypes failed: ' + errors.join(' | '));
}

// Seek engine: the WebGPU encoder from src/wgsl-engine, inlined above as globalThis.__seekWgsl.
// loadWgsl() returns a stand-in for the tx.js pipeline covering what embedText, embedBatch and
// tokenCounts use: shim(texts, opts) -> { dims, data, dispose }, normalized, plus shim.tokenizer.
const WGSL_MAX_S = 512;       // engine max sequence (= TOKEN_BUDGET)
let lastWgslError = null;

async function wgslFetch(modelId, revision, file) {
    // Same URL transformers.js caches under, so both engines share one download.
    const isLocal = modelId.includes('://') && !modelId.includes('huggingface.co');
    const url = isLocal
        ? (modelId.endsWith('/') ? modelId : modelId + '/') + file
        : 'https://huggingface.co/' + modelId + '/resolve/' + (revision || 'main') + '/' + file;
    let cache = null;
    if (!isLocal) { try { cache = await caches.open('transformers-cache'); } catch (_) { cache = null; } }
    let resp = cache ? await cache.match(url) : null;
    if (!resp) {
        resp = await fetch(url);
        if (!resp.ok) throw new Error('fetch ' + file + ' -> HTTP ' + resp.status);
        if (cache) { try { await cache.put(url, resp.clone()); } catch (_) { /* best-effort */ } }
    }
    return new Uint8Array(await resp.arrayBuffer());
}

// Fetch every file not in the cache yet, under the URLs wgslFetch, wgslBlob and transformers.js
// look them up by. A full URL (the runtime) is used as is. Fails on an HTTP error, a dropped
// connection, or stallMs without a byte; finished files stay cached, so a retry carries on from there. A cache that refuses the write
// is not a failure: load() then fetches for itself. WebKit may buffer a whole file before
// storing it.
const DOWNLOAD_STALL_MS = 60000;
async function downloadModelFiles(modelId, revision, files, stallMs, openCache, doFetch) {
    let cache = null;
    try { cache = await openCache('transformers-cache'); } catch (_) { cache = null; }
    const done = { bytes: 0, fetched: 0 };
    if (!cache) return done;
    for (const file of files) {
        const url = file.includes('://') ? file
            : 'https://huggingface.co/' + modelId + '/resolve/' + (revision || 'main') + '/' + file;
        if (await cache.match(url)) continue;
        const ctl = new AbortController();
        let timer = null, netErr = null, gotBody = false, onStall;
        const stalled = new Promise((_, rej) => { onStall = rej; });
        stalled.catch(() => {});
        const alive = () => {
            clearTimeout(timer);
            timer = setTimeout(() => {
                netErr = new Error('no data for ' + Math.round(stallMs / 1000) + ' s');
                onStall(netErr);
                ctl.abort();
            }, stallMs);
        };
        try {
            alive();
            const resp = await Promise.race([doFetch(url, { signal: ctl.signal }), stalled]);
            if (!resp.ok) throw (netErr = new Error('HTTP ' + resp.status));
            const reader = resp.body.getReader();
            gotBody = true;
            const body = new ReadableStream({
                async pull(c) {
                    try {
                        const r = await reader.read();
                        alive();
                        if (r.done) { c.close(); return; }
                        done.bytes += r.value.byteLength;
                        c.enqueue(r.value);
                    } catch (e) {
                        netErr = netErr || e;
                        c.error(e);
                    }
                },
                cancel(e) { return reader.cancel(e); },
            });
            // The body is already decoded, so a compressed reply's length does not describe it.
            const headers = new Headers(resp.headers);
            if (headers.has('content-encoding')) { headers.delete('content-encoding'); headers.delete('content-length'); }
            const put = cache.put(url, new Response(body, { status: 200, headers }));
            put.catch(() => {});   // it settles late when the stall wins the race
            await Promise.race([put, stalled]);
            done.fetched++;
        } catch (e) {
            if (netErr || !gotBody) {
                throw new Error('model download failed (' + file + '): ' + String(netErr || e));
            }
            ctl.abort();
            return done;   // the cache refused the write (quota, private mode)
        } finally {
            clearTimeout(timer);
        }
    }
    return done;
}

// Like wgslFetch, but returns a Blob for ranged reads, so a large weight file is never held in
// memory. A download is stored first and re-read, so the Blob is backed by the cache's file.
async function wgslBlob(modelId, revision, file) {
    const isLocal = modelId.includes('://') && !modelId.includes('huggingface.co');
    const url = isLocal
        ? (modelId.endsWith('/') ? modelId : modelId + '/') + file
        : 'https://huggingface.co/' + modelId + '/resolve/' + (revision || 'main') + '/' + file;
    let cache = null;
    if (!isLocal) { try { cache = await caches.open('transformers-cache'); } catch (_) { cache = null; } }
    let resp = cache ? await cache.match(url) : null;
    if (!resp) {
        const net = await fetch(url);
        if (!net.ok) throw new Error('fetch ' + file + ' -> HTTP ' + net.status);
        resp = net;
        if (cache) {
            try { await cache.put(url, net.clone()); resp = (await cache.match(url)) || net; } catch (_) { /* best-effort */ }
        }
    }
    return { url, blob: await resp.blob() };
}

// Some Android WebView drivers hang instead of rejecting. Bound each GPU step so a hang throws
// and the load can fall back. Downloads are not bounded: a slow network is not a GPU fault.
const WGSL_GPU_STEP_MS = 20000;
function gpuStep(p, label, ms) {
    let timer;
    const timeout = new Promise((_, reject) => {
        timer = setTimeout(() => reject(new Error('WGSL ' + label + ' timed out after ' + (ms || WGSL_GPU_STEP_MS) + ' ms')), ms || WGSL_GPU_STEP_MS);
    });
    return Promise.race([p, timeout]).finally(() => clearTimeout(timer));
}

async function wgslDevice() {
    if (!navigator.gpu) throw new Error('navigator.gpu not present');
    const adapter = await gpuStep(navigator.gpu.requestAdapter(), 'requestAdapter');
    if (!adapter) throw new Error('requestAdapter returned null');
    // shader-f16 when offered: the jina engine stores activations in it, and the jina and EG2
    // indexing matmuls use it. granite ignores it.
    const deviceP = adapter.requestDevice(adapter.features && adapter.features.has('shader-f16') ? { requiredFeatures: ['shader-f16'] } : {});
    try {
        return await gpuStep(deviceP, 'requestDevice');
    } catch (e) {
        // A device that arrives after the timeout is ours to release.
        deviceP.then((d) => { try { d.destroy(); } catch (_) {} }, () => {});
        throw e;
    }
}

// Neither the weights check nor the self-test (it feeds token ids) sees a tokenizer.json from
// another vocab, which can happen while a model folder syncs file by file. Its ids would pick
// the wrong table rows and every vector would be wrong with no error.
function checkJinaTokenizer(tokenizer) {
    const st = EG2.selftest;
    if (EG2.kind !== 'jina') return;
    const got = Array.from(tokenizer(st.text).input_ids.data, Number);
    if (got.length !== st.ids.length || got.some((id, i) => id !== st.ids[i])) {
        throw new Error('jina tokenizer.json is not the one this build expects (still syncing?)');
    }
}

// EG2 or Jina on the Seek engine, same shim contract as loadWgsl. The weights are read by range
// from a graph plus external data file, the token table stays in IndexedDB (token-table.js), and
// the query or document prompt is prepended by opts.role. Output is 768-d; callers slice it.
async function loadWgslEG2(modelId, revision) {
    const W = globalThis.__seekWgsl;
    const JINA = EG2.kind === 'jina';
    const loadW = JINA ? W && W.loadJinaWeights : W && W.loadEG2Weights;
    const Enc = JINA ? W && W.WgslEncoderJina : W && W.WgslEncoderEG2;
    if (!loadW || !Enc) throw new Error('WGSL ' + EG2.kind + ' engine not bundled');
    const device = await wgslDevice();
    try {
        const { AutoTokenizer } = await freshTransformers(modelId, revision);
        const tokenizer = await AutoTokenizer.from_pretrained(modelId, revision ? { revision } : {});
        checkJinaTokenizer(tokenizer);
        const graph = await wgslFetch(modelId, revision, EG2.graphFile);
        const file = await wgslBlob(modelId, revision, EG2.dataFile);
        const read = async (o, l) => new Uint8Array(await file.blob.slice(o, o + l).arrayBuffer());
        // The index is stamped with EG2.weightsId, so other weights must not load under it. Happens
        // when the plugin and its model folder sync separately and one is still on its way.
        const weightsId = await W.modelFingerprint(graph, file.blob.size, read);
        if (EG2.weightsId && weightsId !== EG2.weightsId) {
            throw new Error(EG2.kind + ' model files are not the ones this build expects (' + weightsId + ', expected ' + EG2.weightsId + ')');
        }
        let weights = await loadW(graph, read, { lazyTable: true });
        if (!weights.emb.lazy) throw new Error(EG2.kind + ' token table is not in the external data file');
        // Repacks the table into IndexedDB once, keyed by the weights' content.
        const source = await W.idbSource(weights.emb, { key: weightsId, read });
        // Each engine gets its own TokenTable: one that timed out may still be reading its.
        const make = (opts) => gpuStep(Enc.create(weights, { device, maxRows: WGSL_MAX_ROWS, maxS: WGSL_MAX_S, maxB: EG2.maxB, table: new W.TokenTable(weights.emb, source), ...opts }), 'encoder create', 120000);
        const st = EG2.selftest;
        const { enc, note: engineNote } = await seekF16Ladder(JINA && device.features.has('shader-f16'), make,
            (e, isF16) => seekSelfTest(isF16 ? null : e, isF16 ? { ...st, minCos: Math.max(st.minCos, F16_MIN_COS) } : st, EG2.kind, (ids, label) => gpuStep(e.embed([ids]), label).then((v) => v[0])));
        const tableEmb = weights.emb;
        enc.weights = { emb: tableEmb };
        weights = null;
        const E = 768;
        // The Jina engine orders its own forwards and keeps up to two in flight
        // (engine-webgpu-jina.js forward); EG2's takes one at a time.
        let chain = Promise.resolve();
        const forward = JINA ? (seqs) => enc.embed(seqs) : (seqs) => {
            const p = chain.then(() => enc.embed(seqs));
            chain = p.catch(() => {});
            return p;
        };
        const idsOf = (t) => {
            const ids = Array.from(tokenizer(t).input_ids.data, Number);
            // Hard cap, keeping the trailing end-of-sequence token.
            return ids.length > WGSL_MAX_S ? ids.slice(0, WGSL_MAX_S - 1).concat([ids[ids.length - 1]]) : ids;
        };
        const shim = async function (input, opts) {
            const texts = Array.isArray(input) ? input : [input];
            const prompt = opts && opts.role === 'query' ? EG2.prompts.query : EG2.prompts.document;
            const seqs = texts.map((t) => idsOf(prompt + t));
            const data = new Float32Array(texts.length * E);
            let i = 0;
            while (i < seqs.length) {
                // Sequences are packed back to back, no padding: WGSL_MAX_ROWS is total tokens.
                let j = i + 1;
                let rows = seqs[i].length;
                while (j < seqs.length && j - i < EG2.maxB && rows + seqs[j].length <= WGSL_MAX_ROWS) {
                    rows += seqs[j].length;
                    j++;
                }
                const vecs = await forward(seqs.slice(i, j));
                vecs.forEach((v, k) => data.set(v, (i + k) * E));
                i = j;
            }
            return { dims: [texts.length, E], data, dispose() {} };
        };
        // Counts must match the forward, where the document prompt is part of every indexed row.
        shim.tokenizer = (t) => tokenizer(EG2.prompts.document + t);
        shim.warm = () => { if (enc.warm) enc.warm(); };
        // Preview sentences (preview-scorer.js): the table's rows only, never the GPU. Its own
        // row cache (2 MB), so a search does not push out the rows indexing keeps warm.
        if (EG2.tableMean && W.createPreviewScorer) {
            const bytes = Uint8Array.from(atob(EG2.tableMean), (c) => c.charCodeAt(0));
            shim.tableScores = W.createPreviewScorer({
                table: new W.TokenTable(tableEmb, source, { cacheRows: 4096 }),
                mean: new Float32Array(bytes.buffer),
                idsOf: (t) => Array.from(tokenizer(t, { add_special_tokens: false }).input_ids.data, Number),
            });
        }
        shim.model = null;
        shim.engineNote = engineNote;
        shim.destroy = () => { try { device.destroy(); } catch (_) { /* already gone */ } };
        return shim;
    } catch (e) {
        try { device.destroy(); } catch (_) { /* already gone */ }
        throw e;
    }
}

// Jina on ONNX Runtime's CPU backend. Must match loadWgslEG2 exactly (tokenizer, prompts,
// 512-token cap, last-token pooling, L2 norm): both write to one index. Uses AutoModel, one
// unpadded sequence per forward, because the tx.js pipeline's last_token pooling is not
// mask-aware. The pooling the callers ask for is ignored.
async function ortJinaSession(modelId, revision, mode) {
    const tx = await freshTransformers(modelId, revision);
    if (!tx.AutoModel || !tx.Tensor) throw new Error('transformers.js export missing AutoModel / Tensor: API changed?');
    const glue = overrideGlueForWasm(tx.env);
    if (mode === 'proxy') tx.env.backends.onnx.wasm.proxy = true;
    if (mode === 'nosimd') { tx.env.backends.onnx.wasm.simd = false; tx.env.backends.onnx.wasm.numThreads = 1; }
    const tokenizer = await tx.AutoTokenizer.from_pretrained(modelId, revision ? { revision } : {});
    // dtype 'fp32' = no file-name suffix: the graph is the int4 file whatever tx.js calls it.
    const name = EG2.graphFile.split('/').pop().replace(/[.]onnx$/, '');
    const opts = { device: 'wasm', dtype: 'fp32', model_file_name: name, use_external_data_format: true };
    if (revision) opts.revision = revision;
    const model = await tx.AutoModel.from_pretrained(modelId, opts);
    return { model, tokenizer, Tensor: tx.Tensor, glue };
}

async function loadOrtJina(modelId, revision) {
    const W = globalThis.__seekWgsl;
    // Same refusal as loadWgslEG2.
    if (EG2.weightsId) {
        if (!W || !W.modelFingerprint) throw new Error('model fingerprint not bundled');
        const graph = await wgslFetch(modelId, revision, EG2.graphFile);
        const file = await wgslBlob(modelId, revision, EG2.dataFile);
        const read = async (o, l) => new Uint8Array(await file.blob.slice(o, o + l).arrayBuffer());
        const weightsId = await W.modelFingerprint(graph, file.blob.size, read);
        if (weightsId !== EG2.weightsId) {
            throw new Error(EG2.kind + ' model files are not the ones this build expects (' + weightsId + ', expected ' + EG2.weightsId + ')');
        }
    }
    // Proxy worker (off the app's main thread), then main thread, then without SIMD.
    const info = { glue: null, proxy: false, proxyAttempted: false, proxyError: null };
    let s = null;
    if (typeof Worker === 'function') {
        info.proxyAttempted = true;
        try { s = await ortJinaSession(modelId, revision, 'proxy'); info.proxy = true; } catch (e) { info.proxyError = String(e); }
    }
    if (!s) {
        try {
            s = await ortJinaSession(modelId, revision, 'main');
        } catch (e) {
            if (!String(e).includes('no available backend')) throw e;
            s = await ortJinaSession(modelId, revision, 'nosimd');
        }
    }
    info.glue = s.glue;
    checkJinaTokenizer(s.tokenizer);
    const E = 768;
    const run = async (ids) => {
        const n = ids.length;
        const out = await s.model({
            input_ids: new s.Tensor('int64', BigInt64Array.from(ids, (x) => BigInt(x)), [1, n]),
            attention_mask: new s.Tensor('int64', new BigInt64Array(n).fill(1n), [1, n]),
        });
        const h = out.last_hidden_state;
        if (!h || h.dims.length !== 3 || h.dims[1] !== n || h.dims[2] !== E) {
            throw new Error('jina CPU forward returned ' + (h ? '[' + h.dims.join(',') + ']' : 'no last_hidden_state') + ', expected [1,' + n + ',' + E + ']');
        }
        const v = new Float32Array(E);
        let ss = 0;
        for (let i = 0; i < E; i++) { v[i] = h.data[(n - 1) * E + i]; ss += v[i] * v[i]; }
        ss = Math.sqrt(ss);
        if (ss > 0) for (let i = 0; i < E; i++) v[i] /= ss;
        if (typeof h.dispose === 'function') h.dispose();
        return v;
    };
    await seekSelfTest(null, EG2.selftest, EG2.kind + ' CPU', (ids) => run(ids));
    // One forward at a time; a query waits for the sequence in flight, not the whole batch.
    let chain = Promise.resolve();
    const forward = (ids) => {
        const p = chain.then(() => run(ids));
        chain = p.catch(() => {});
        return p;
    };
    const idsOf = (t) => {
        const ids = Array.from(s.tokenizer(t).input_ids.data, Number);
        // Hard cap, keeping the trailing end-of-sequence token.
        return ids.length > WGSL_MAX_S ? ids.slice(0, WGSL_MAX_S - 1).concat([ids[ids.length - 1]]) : ids;
    };
    const shim = async function (input, opts) {
        const texts = Array.isArray(input) ? input : [input];
        const prompt = opts && opts.role === 'query' ? EG2.prompts.query : EG2.prompts.document;
        const data = new Float32Array(texts.length * E);
        for (let i = 0; i < texts.length; i++) data.set(await forward(idsOf(prompt + texts[i])), i * E);
        return { dims: [texts.length, E], data, dispose() {} };
    };
    shim.tokenizer = (t) => s.tokenizer(EG2.prompts.document + t);
    shim.model = null;   // profileRuntime needs the tx.js pipeline
    return { pipeline: shim, info };
}

// f16 activation storage is all or nothing: every kernel reads or writes it. If it can't be
// built or fails the self-test, rebuild the engine with f32 activations. The verdict is not
// remembered, so such a GPU pays both attempts on every load.
//   hasF16: this engine and device can use it. make(opts) -> engine; test(engine, isF16) -> note.
async function seekF16Ladder(hasF16, make, test) {
    if (!hasF16) {
        const only = await make({});
        return { enc: only, note: await test(only, false) };
    }
    let enc = null, err;
    try {
        enc = await make({});
        return { enc, note: await test(enc, true) };
    } catch (e) {
        err = String(e);
    }
    if (enc) enc.release();
    try {
        const f32 = await make({ act16: false });
        const note = await test(f32, false);
        return { enc: f32, note: 'f16 activations failed (' + err + '); running with f32 activations' + (note ? '; ' + note : '') };
    } catch (e) {
        throw new Error('f16 activations: ' + err + '; f32 activations: ' + String(e));
    }
}

// Higher than the self-test's own bar, because missing it only costs the f16 memory saving.
// The f32 engine keeps the lower bar: failing that one means the CPU.
const F16_MIN_COS = 0.9999;

// Load-time self-test. embedIds(ids, label) -> vector. The short input alone misses the kernels
// indexing uses (tiled and f16 matmuls, GEMM attention); st.long is long enough to run them, so
// a driver that miscompiles one can't write wrong vectors to the index.
// If the long check fails on f16, retry on the f32 tile (enc.tile = 2) and return a note for the
// load log. Any other failure throws.
async function seekSelfTest(enc, st, kind, embedIds) {
    const cosTo = async (t, label) => {
        const got = await embedIds(t.ids, label);
        let dot = 0, na = 0, nb = 0;
        for (let i = 0; i < t.vec.length; i++) { dot += got[i] * t.vec[i]; na += got[i] * got[i]; nb += t.vec[i] * t.vec[i]; }
        return dot / Math.sqrt(na * nb);
    };
    const cos = await cosTo(st, 'self-test');
    if (!(cos >= st.minCos)) throw new Error(kind + ' self-test failed: cos ' + cos + ' < ' + st.minCos);
    if (!st.long) return null;
    let longErr = null;
    try {
        const c = await cosTo(st.long, 'self-test (indexing kernels)');
        if (c >= st.minCos) return null;
        longErr = 'cos ' + c + ' < ' + st.minCos;
    } catch (e) {
        longErr = String(e);
    }
    if (enc && enc.tile === 3) {
        enc.tile = 2;
        let f32Err = null;
        try {
            const c = await cosTo(st.long, 'self-test (indexing kernels, f32)');
            if (c >= st.minCos) return 'f16 indexing kernels failed the self-test (' + longErr + '); running on the f32 kernels';
            f32Err = 'cos ' + c + ' < ' + st.minCos;
        } catch (e) {
            f32Err = String(e);
        }
        throw new Error(kind + ' self-test (indexing kernels) failed: f16 ' + longErr + '; f32 ' + f32Err);
    }
    throw new Error(kind + ' self-test (indexing kernels) failed: ' + longErr);
}

// Seek engine (WebGPU), then CPU. 'wasm' skips the GPU rung. Only Jina has a CPU rung. If both
// fail, the error carries both causes and the parent serves keyword-only search.
async function seekLadder(kind, requestedDevice, loadGpu, loadCpu, gpuBudgetMs) {
    const hasCpu = kind === 'jina';
    const tryGpu = !(hasCpu && requestedDevice === 'wasm');
    let gpuError = null;
    if (tryGpu) {
        // Both rungs share the parent's one load timeout. With a CPU rung behind it, the
        // GPU rung gets a budget, so a driver that hangs leaves time for the CPU load.
        let timer = null, gpuLoad = null;
        try {
            gpuLoad = loadGpu();
            const bounded = hasCpu && gpuBudgetMs > 0
                ? Promise.race([gpuLoad, new Promise((_, rej) => { timer = setTimeout(() => rej(new Error('webgpu load exceeded ' + Math.round(gpuBudgetMs / 1000) + ' s')), gpuBudgetMs); })])
                : gpuLoad;
            const pipeline = await bounded;
            clearTimeout(timer);
            return { pipeline, device: 'webgpu', engine: 'wgsl', gpuAttempted: true, gpuError: null, info: null };
        } catch (e) {
            clearTimeout(timer);
            if (!hasCpu) throw e;
            gpuError = String(e);
            // Past its budget but still running: if it finishes, nothing will use it, so
            // free its GPU memory instead of holding it beside the CPU engine's.
            if (gpuLoad) gpuLoad.then((p) => { if (p && p.destroy) p.destroy(); }, () => {});
        }
    }
    try {
        const r = await loadCpu();
        return { pipeline: r.pipeline, device: 'wasm', engine: 'ort', gpuAttempted: tryGpu, gpuError, info: r.info };
    } catch (e) {
        if (!gpuError) throw e;
        const combined = new Error('model load failed on both paths — webgpu: ' + gpuError + ' || wasm: ' + String(e));
        if (e && e.stack) combined.stack = combined.stack + '\\ncaused by (wasm): ' + e.stack;
        throw combined;
    }
}

async function loadWgsl(modelId, revision, dtype) {
    const W = globalThis.__seekWgsl;
    if (!W) throw new Error('WGSL engine not bundled');
    if (dtype !== 'q4') throw new Error('WGSL engine supports q4 only, got ' + dtype);
    const device = await wgslDevice();
    try {
        const { AutoTokenizer } = await freshTransformers(modelId, revision);
        const tokenizer = await AutoTokenizer.from_pretrained(modelId, revision ? { revision } : {});
        const config = JSON.parse(new TextDecoder().decode(await wgslFetch(modelId, revision, 'config.json')));
        let weights = W.loadGraniteWeights(await wgslFetch(modelId, revision, 'onnx/model_' + dtype + '.onnx'), config);
        // Buffer upload and pipeline compiles take seconds on slow phones.
        const enc = await gpuStep(W.WgslEncoder.create(weights, config, { device, maxRows: WGSL_MAX_ROWS, maxS: WGSL_MAX_S }), 'encoder create', 60000);
        // Only the token table is needed on the CPU now; detach it so the model buffer can be freed.
        enc.weights = { emb: W.detachEmbedding(weights.emb) };
        weights = null;
        const H = config.hidden_size;
        // Self-test (pinned model only) against ORT's fp32 vector: a driver that miscompiles a
        // shader fails here instead of writing wrong vectors to the index.
        if (modelId === WGSL_SELFTEST.modelId && (revision || 'main') === WGSL_SELFTEST.revision) {
            const got = (await gpuStep(enc.embed([WGSL_SELFTEST.ids]), 'self-test'))[0];
            const ref = WGSL_SELFTEST.vec;
            let dot = 0, na = 0, nb = 0;
            for (let i = 0; i < ref.length; i++) { dot += got[i] * ref[i]; na += got[i] * got[i]; nb += ref[i] * ref[i]; }
            const cos = dot / Math.sqrt(na * nb);
            if (!(cos >= WGSL_SELFTEST.minCos)) throw new Error('self-test failed: cos ' + cos + ' < ' + WGSL_SELFTEST.minCos);
        }
        // enc.embed shares GPU buffers, and a search can arrive mid-index-batch: serialize.
        let chain = Promise.resolve();
        const forward = (seqs) => {
            const p = chain.then(() => enc.embed(seqs));
            chain = p.catch(() => {});
            return p;
        };
        const shim = async function (input, _opts) {
            const texts = Array.isArray(input) ? input : [input];
            // tx.js's pipeline ignores max_length and embeds the full text, so do the same. Only the
            // engine's hard cap applies, keeping the trailing SEP.
            const seqs = texts.map((t) => {
                const ids = Array.from(tokenizer(t).input_ids.data, Number);
                return ids.length > WGSL_MAX_S ? ids.slice(0, WGSL_MAX_S - 1).concat([ids[ids.length - 1]]) : ids;
            });
            const data = new Float32Array(texts.length * H);
            let i = 0;
            while (i < seqs.length) {
                // Grow the sub-batch while B * maxLen fits.
                let j = i + 1;
                let maxLen = seqs[i].length;
                while (j < seqs.length && (j - i + 1) * Math.max(maxLen, seqs[j].length) <= WGSL_MAX_ROWS) {
                    maxLen = Math.max(maxLen, seqs[j].length);
                    j++;
                }
                const vecs = await forward(seqs.slice(i, j));
                vecs.forEach((v, k) => data.set(v, (i + k) * H));
                i = j;
            }
            return { dims: [texts.length, H], data, dispose() {} };
        };
        shim.tokenizer = tokenizer;
        shim.model = null;   // profileRuntime (diagnostics) is ORT-only
        return shim;
    } catch (e) {
        try { device.destroy(); } catch (_) { /* already gone */ }
        throw e;
    }
}

async function loadModel(modelId, requestedDevice, requestedDtype, skipWarmup, revision, warmupProfile) {
    const t0 = performance.now();

    let webgpuAttempted = false;
    let webgpuError = null;

    lastWgslError = null;
    if (EG2) {
        const r = await seekLadder(EG2.kind, requestedDevice,
            () => loadWgslEG2(modelId, revision), () => loadOrtJina(modelId, revision), 90000);
        pipeline = r.pipeline;
        lastWgslError = r.gpuError;
        return {
            device: r.device, dtype: requestedDtype, engine: r.engine,
            coldStartMs: performance.now() - t0,
            warmupMs: null, warmupSkipped: false,
            webgpuAttempted: r.gpuAttempted, webgpuError: r.gpuError,
            glue: r.info ? r.info.glue : null,
            proxy: r.info ? r.info.proxy : false,
            proxyAttempted: r.info ? r.info.proxyAttempted : false,
            proxyError: r.info ? r.info.proxyError : null,
            engineNote: r.pipeline.engineNote || null,
        };
    }
    // 'wgsl' falls back to ORT WebGPU, then CPU. 'wgsl-wasm' falls back straight to CPU, for
    // devices where ORT's WebGPU path is unsafe (iPhone).
    if (requestedDevice === 'wgsl' || requestedDevice === 'wgsl-wasm') {
        const fallback = requestedDevice === 'wgsl-wasm' ? 'wasm' : 'auto';
        try {
            pipeline = await loadWgsl(modelId, revision, requestedDtype);
            return {
                device: 'webgpu', dtype: requestedDtype, engine: 'wgsl',
                coldStartMs: performance.now() - t0,
                warmupMs: null, warmupSkipped: false,   // no per-shape compile
                webgpuAttempted: true, webgpuError: null,
                glue: null,
                proxy: false, proxyAttempted: false, proxyError: null,
            };
        } catch (e) {
            lastWgslError = String(e);
            requestedDevice = fallback;
        }
    }

    if (requestedDevice === 'webgpu' || requestedDevice === 'auto') {
        webgpuAttempted = true;
        if (!navigator.gpu) {
            webgpuError = 'navigator.gpu not present';
        } else {
            try {
                const adapter = await navigator.gpu.requestAdapter();
                if (!adapter) {
                    webgpuError = 'requestAdapter returned null';
                } else {
                    try {
                        const r = await tryWebgpu(modelId, requestedDtype, revision);
                        pipeline = r.pipeline;
                        // Dawn compiles one pipeline per (batch, seq) shape, so warm every shape the
                        // indexer uses. Unwarmed shapes also risk ORT-Web's SafeInt overflow. Skipped
                        // when the parent's fingerprint says this grid is already compiled.
                        let warmupMs = null;
                        if (!skipWarmup && warmupProfile === 'query') {
                            // Indexing never runs on this session, so warm only the query ladder.
                            const warmupStart = performance.now();
                            for (const bucket of QUERY_SEQ_BUCKETS) {
                                try {
                                    await pipeline(['warmup'], {
                                        pooling: 'cls', normalize: true,
                                        padding: 'max_length', truncation: true, max_length: bucket,
                                    });
                                } catch (_) { /* non-fatal — live call compiles on first use */ }
                            }
                            warmupMs = performance.now() - warmupStart;
                        } else if (!skipWarmup) {
                            const warmupStart = performance.now();
                            for (const n of WARMUP_BATCH_SIZES) {
                                const batch = Array(n).fill('warmup');
                                for (const bucket of SEQ_BUCKETS) {
                                    try {
                                        await pipeline(batch, {
                                            pooling: 'cls', normalize: true,
                                            padding: 'max_length', truncation: true, max_length: bucket,
                                        });
                                    } catch (_) { /* non-fatal — live call compiles on first use */ }
                                }
                            }
                            // Queries are batch 1; only the rungs not in SEQ_BUCKETS are left.
                            for (const bucket of QUERY_SEQ_BUCKETS) {
                                if (SEQ_BUCKETS.includes(bucket)) continue;
                                try {
                                    await pipeline(['warmup'], {
                                        pooling: 'cls', normalize: true,
                                        padding: 'max_length', truncation: true, max_length: bucket,
                                    });
                                } catch (_) { /* non-fatal — live call compiles on first use */ }
                            }
                            warmupMs = performance.now() - warmupStart;
                        }
                        return {
                            device: 'webgpu', dtype: r.dtype,
                            coldStartMs: performance.now() - t0,
                            warmupMs,
                            warmupSkipped: !!skipWarmup,
                            webgpuAttempted, webgpuError: null,
                            glue: r.glue ?? null,
                            // The webgpu EP needs its device on the creating thread.
                            proxy: false, proxyAttempted: false, proxyError: null,
                        };
                    } catch (e) {
                        webgpuError = String(e);
                    }
                }
            } catch (e) {
                webgpuError = 'requestAdapter threw: ' + String(e);
            }
        }
        if (requestedDevice === 'webgpu') {
            throw new Error('WebGPU requested but failed: ' + webgpuError);
        }
    }

    // CPU fallback, always on a fresh module (see freshTransformers). If WebGPU was tried and this
    // fails too, report both causes: the LoadResult that carries webgpuError is never returned.
    const wasmFail = function (e) {
        if (webgpuAttempted && webgpuError) {
            const combined = new Error('model load failed on both paths — webgpu: ' + webgpuError + ' || wasm: ' + String(e));
            // Keep the wasm stack; otherwise it points here instead of into ORT.
            if (e && e.stack) combined.stack = combined.stack + '\\ncaused by (wasm): ' + e.stack;
            return combined;
        }
        return e;
    };
    // Proxy worker first: compile, session init and inference run off the app's main thread, with
    // the same kernels and vectors. Any failure (e.g. CSP blocks Worker) falls through to the main
    // thread; proxyError reports it.
    let wasmGlue = null;
    let proxyAttempted = false;
    let proxyError = null;
    if (typeof Worker === 'function') {
        proxyAttempted = true;
        try {
            const { createPipeline, env } = await freshTransformers(modelId, revision);
            wasmGlue = overrideGlueForWasm(env);
            env.backends.onnx.wasm.proxy = true;
            pipeline = await createPipeline('feature-extraction', modelId, { device: 'wasm', dtype: requestedDtype, ...(revision ? { revision } : {}) });
            return {
                device: 'wasm', dtype: requestedDtype,
                coldStartMs: performance.now() - t0,
                warmupMs: null,
                warmupSkipped: false,
                webgpuAttempted, webgpuError,
                glue: wasmGlue,
                proxy: true, proxyAttempted, proxyError: null,
            };
        } catch (e) {
            proxyError = String(e);
        }
    }
    // SIMD detection can fail with "no available backend" in a WKWebView iframe. Retry without
    // SIMD or threads, on a fresh module.
    try {
        const { createPipeline, env } = await freshTransformers(modelId, revision);
        wasmGlue = overrideGlueForWasm(env);
        pipeline = await createPipeline('feature-extraction', modelId, { device: 'wasm', dtype: requestedDtype, ...(revision ? { revision } : {}) });
    } catch (e) {
        if (!String(e).includes('no available backend')) throw wasmFail(e);
        try {
            const { createPipeline, env } = await freshTransformers(modelId, revision);
            wasmGlue = overrideGlueForWasm(env);
            env.backends.onnx.wasm.simd = false;
            env.backends.onnx.wasm.numThreads = 1;
            pipeline = await createPipeline('feature-extraction', modelId, { device: 'wasm', dtype: requestedDtype, ...(revision ? { revision } : {}) });
        } catch (e2) {
            throw wasmFail(e2);
        }
    }
    return {
        device: 'wasm', dtype: requestedDtype,
        coldStartMs: performance.now() - t0,
        warmupMs: null,
        warmupSkipped: false,
        webgpuAttempted, webgpuError,
        glue: wasmGlue,
        proxy: false, proxyAttempted, proxyError,
    };
}

async function embedText(text) {
    if (!pipeline) throw new Error('Model not loaded');
    const t0 = performance.now();
    // Single embeds are queries only. Bucket by exact token count, so max_length never cuts a
    // query under the ladder's cap. The char estimate covers a tokenizer shape change.
    let bucket;
    try {
        const dims = (await pipeline.tokenizer(text)).input_ids.dims;
        bucket = selectQueryBucket(dims[dims.length - 1]);
    } catch (_) {
        bucket = selectQueryBucket(Math.ceil(text.length / 4.5));
    }
    // wasm: true on one text = no padding; the bucket is only a truncation cap.
    const output = await pipeline(text, {
        role: 'query',          // picks the prompt in the EG2 / Jina shims; ignored by tx.js
        pooling: 'cls', normalize: true,
        padding: currentDevice === 'wasm' ? true : 'max_length',
        truncation: true, max_length: bucket,
    });
    // sliceAndRenormalize returns a too-short vector unchanged, which would corrupt the index.
    const outDim = output.dims[output.dims.length - 1];
    if (outDim < OUTPUT_DIM) throw new Error('embed: model output dim ' + outDim + ' < OUTPUT_DIM ' + OUTPUT_DIM + ' - model/dim misconfig');
    const vector = sliceAndRenormalize(output.data, OUTPUT_DIM);
    // Dispose explicitly: waiting for GC piles up hundreds of MB and gets the page killed on iOS.
    if (typeof output.dispose === 'function') output.dispose();
    return { vector, latencyMs: performance.now() - t0 };
}

// When the last embed-batch finished. Two can be in flight on the Jina engine, the
// second queued behind the first, so a batch's latency is counted from the later of its
// arrival and the previous one finishing: time waiting behind that one is not its own.
let lastBatchDone = 0;
async function embedBatch(texts, explicitBucket) {
    if (!pipeline) throw new Error('Model not loaded');
    const t0 = performance.now();
    // The parent passes the bucket for the exact token count, so truncation is only a safety cap.
    // Without one, fall back to the char estimate.
    let bucket = explicitBucket;
    if (!bucket || !SEQ_BUCKETS.includes(bucket)) {
        const maxChars = texts.reduce((m, t) => Math.max(m, t.length), 0);
        bucket = selectBucket(maxChars);
    }
    // webgpu must pad to the bucket: the shader cache and the SafeInt workaround depend on
    // seeing only warmed shapes. wasm pads to the longest text in the batch.
    const output = await pipeline(texts, {
        role: 'document',
        pooling: 'cls', normalize: true,
        padding: currentDevice === 'wasm' ? true : 'max_length',
        truncation: true, max_length: bucket,
    });
    const dims = output.dims;
    const dim = dims[dims.length - 1];
    // See embedText.
    if (dim < OUTPUT_DIM) throw new Error('embedBatch: model output dim ' + dim + ' < OUTPUT_DIM ' + OUTPUT_DIM + ' - model/dim misconfig');
    const data = output.data;
    const vectors = [];
    for (let i = 0; i < texts.length; i++) {
        const row = new Float32Array(data.buffer, data.byteOffset + i * dim * 4, dim);
        vectors.push(sliceAndRenormalize(row, OUTPUT_DIM));
    }
    // Dispose only after the loop: the rows are views into this tensor's buffer.
    if (typeof output.dispose === 'function') output.dispose();
    const done = performance.now();
    const latencyMs = done - Math.max(t0, lastBatchDone);
    lastBatchDone = done;
    return { vectors, latencyMs };
}

// Exact counts, special tokens included, one text at a time (no padding), so count <= bucket
// means the forward sees every token.
async function tokenCounts(texts) {
    const tokenizer = (pipeline && pipeline.tokenizer) || standaloneTokenizer;
    if (!tokenizer) throw new Error('no tokenizer available — load the model or call load-tokenizer first');
    const counts = [];
    for (const t of texts) {
        const enc = await tokenizer(t);
        const dims = enc.input_ids.dims;
        counts.push(dims[dims.length - 1]);
    }
    return counts;
}

// Realistic text of about targetTokens: tokenizer cost depends on content.
const PROFILE_SENTENCE =
    'The quarterly review covered retrieval relevance, embedding throughput, ' +
    'and the mobile memory budget; follow-ups were assigned across the team. ';
function makeProfileText(targetTokens) {
    const targetChars = Math.ceil(targetTokens * 4.5);
    let s = '';
    while (s.length < targetChars) s += PROFILE_SENTENCE;
    return s.slice(0, targetChars);
}

// Timed, unrolled twin of the embed path. Deliberately does not dispose the output tensor, so the
// parent's heap delta shows what an undisposed embed costs.
async function profileRuntime(batchSizes, seqBuckets, reps) {
    if (!pipeline) throw new Error('Model not loaded');
    const tokenizer = pipeline.tokenizer;
    const model = pipeline.model;
    if (!tokenizer || !model) {
        throw new Error('pipeline missing tokenizer/model — transformers.js API changed?');
    }
    const cells = [];
    for (const bs of batchSizes) {
        for (const bucket of seqBuckets) {
            const texts = Array(bs).fill(makeProfileText(bucket));
            const opts = {
                pooling: 'cls', normalize: true,
                padding: 'max_length', truncation: true, max_length: bucket,
            };
            const tokOpts = { padding: 'max_length', truncation: true, max_length: bucket };
            // Warm this shape first, so a WGSL compile doesn't land in rep 0.
            try { await pipeline(texts, opts); } catch (_) { /* compiled on first real use below */ }
            const tokenize = [], forward = [], post = [], pipe = [];
            for (let r = 0; r < reps; r++) {
                const a = performance.now();
                const inputs = await tokenizer(texts, tokOpts);
                const b = performance.now();
                const out = await model(inputs);
                const c = performance.now();
                // Touching .data forces the GPU readback; timed apart from the forward on purpose.
                const lhs = out.last_hidden_state || out.logits
                    || out.token_embeddings || out.sentence_embedding;
                const len = lhs && lhs.data ? lhs.data.length : 0;
                const d = performance.now();
                void len;
                const e = performance.now();
                await pipeline(texts, opts);
                const f = performance.now();
                tokenize.push(b - a);
                forward.push(c - b);
                post.push(d - c);
                pipe.push(f - e);
            }
            cells.push({ batchSize: bs, seqBucket: bucket, reps, tokenize, forward, post, pipe });
        }
    }
    return { cells };
}

// Buffers to transfer with the reply instead of copying. Must dedup: rows that pass through
// sliceAndRenormalize are views into one tensor buffer, and transferring it twice throws
// DataCloneError.
function collectTransfer(result) {
    if (!result || typeof result !== 'object') return [];
    const bufs = new Set();
    if (result.vector && result.vector.buffer) bufs.add(result.vector.buffer);
    if (Array.isArray(result.vectors)) {
        for (const v of result.vectors) { if (v && v.buffer) bufs.add(v.buffer); }
    }
    return [...bufs];
}

window.addEventListener('message', async (event) => {
    if (event.source !== window.parent) return;
    const data = event.data;
    if (!data || typeof data !== 'object' || !data.id || !data.type) return;
    if (data.type === 'warm') {
        // A hint, not an RPC: no reply, and a failure shows up on the real embed.
        try { if (pipeline && pipeline.warm) pipeline.warm(); } catch (_) { /* ignored */ }
        return;
    }
    try {
        let result;
        if (data.type === 'load') {
            result = await loadModel(
                data.payload.modelId,
                data.payload.device,
                data.payload.dtype,
                data.payload.skipWarmup,
                data.payload.revision,
                data.payload.warmupProfile === 'query' ? 'query' : 'full',
            );
            currentDevice = result.device;
            // The pipeline has its own tokenizer. Drop the standalone one only on success: after a
            // failed load it is still the only tokenizer.
            standaloneTokenizer = null;
            if (!result.engine) result.engine = 'ort';
            result.wgslError = lastWgslError;
        } else if (data.type === 'download') {
            result = await downloadModelFiles(data.payload.modelId, data.payload.revision, [CDN_URL, ...data.payload.files],
                DOWNLOAD_STALL_MS, (n) => caches.open(n), (u, o) => fetch(u, o));
        } else if (data.type === 'embed') {
            result = await embedText(data.payload.text);
        } else if (data.type === 'embed-batch') {
            result = await embedBatch(data.payload.texts, data.payload.bucket);
        } else if (data.type === 'token-counts') {
            result = await tokenCounts(data.payload.texts);
        } else if (data.type === 'table-scores') {
            // null = this engine has no token table to read; the parent keeps keywords.
            result = pipeline && pipeline.tableScores ? await pipeline.tableScores(data.payload) : null;
        } else if (data.type === 'load-tokenizer') {
            result = await loadTokenizer(data.payload.modelId, data.payload.revision);
        } else if (data.type === 'embed-profile') {
            result = await profileRuntime(
                data.payload.batchSizes, data.payload.seqBuckets, data.payload.reps);
        } else if (data.type === 'app-local-fetch') {
            // A probe: failures are data, not a rejected RPC.
            const url = data.payload.url;
            try {
                const res = await fetch(url);
                let body = null;
                try { body = await res.text(); } catch (_) { /* body unreadable; status alone is signal */ }
                result = { ok: res.ok, status: res.status, body, error: null };
            } catch (e) {
                result = { ok: false, status: null, body: null, error: String(e) };
            }
        } else {
            throw new Error('unknown type: ' + data.type);
        }
        // Transferred buffers are detached here, so result must not be used after this.
        window.parent.postMessage(
            { id: data.id, ok: true, result }, '*', collectTransfer(result));
    } catch (e) {
        window.parent.postMessage({
            id: data.id, ok: false,
            error: String(e),
            stack: e && e.stack ? e.stack : null,
        }, '*');
    }
});

try {
    window.parent.postMessage({ id: '__ready' }, '*');
} catch (e) {
    window.parent.postMessage({ id: '__error', error: String(e) }, '*');
}
`;
}
