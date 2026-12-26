// LocalEmbedder: parent-side wrapper around the iframe runtime. Owns load single-flighting,
// the warmup fingerprint, the query-embed LRU and iframe recycling.

import type { Device, RequestedDevice, Dtype, LoadEntry, InitEntry } from './types';
import { snapshotMemory, memoryDelta, LOG_SCHEMA_VERSION } from './types';
import { isUsableVector } from './quant';
import { ACTIVE_MODEL_SPEC, identityRevision, deleteModelCaches, modelDownloadFiles } from './model-registry';
import { embedRowBudget } from './platform';
import type { TableScoreRequest } from './table-preview';
import {
    IframeRunner,
    TRANSFORMERS_VERSION,
    WARMUP_BATCH_SIZES,
    SEQ_BUCKETS,
    QUERY_SEQ_BUCKETS,
    type AppLocalFetchResult,
    type RawProfile,
    type IframeEvent,
    type IframeInit,
    type WarmupProfile,
} from './iframe-runner';

// Bump the version suffix to wipe the cached fingerprint on every install.
const WARMUP_FP_KEY = 'seek:warmup-fingerprint:v1';

// Composite key for "this shape grid is already compiled". Any part changing forces one
// re-warm: weights, dtype and the ORT-Web version pick the shaders, and the grids are the
// shapes. The profile is included because 'full' and 'query' warm different grids.
export function warmupFingerprint(modelId: string, dtype: Dtype, revision: string | null, profile: WarmupProfile = 'full'): string {
    const parts = [
        modelId,
        revision ?? 'main',     // a revision bump fetches different bytes, so re-warm
        dtype,
        TRANSFORMERS_VERSION,
        WARMUP_BATCH_SIZES.join(','),
        SEQ_BUCKETS.join(','),
        QUERY_SEQ_BUCKETS.join(','),
    ];
    // Appended only for 'query', so stored 'full' fingerprints stay valid.
    if (profile === 'query') parts.push('profile=query');
    return parts.join('|');
}

// localStorage can be disabled (private browsing, CSP). Then warmup just runs every time.
function readWarmupFingerprint(): string | null {
    try { return window.localStorage.getItem(WARMUP_FP_KEY); }
    catch { return null; }
}
function writeWarmupFingerprint(fp: string): void {
    try { window.localStorage.setItem(WARMUP_FP_KEY, fp); }
    catch { /* swallow — storage unavailable; skip-cache is best-effort */ }
}

export interface EmbedTimed {
    vector: Float32Array;
    iframeLatencyMs: number;
    // True when served from the query-embed LRU (no iframe work; latency ≈ 0).
    cacheHit?: boolean;
}

export interface EmbedBatchTimed {
    vectors: Float32Array[];
    iframeLatencyMs: number;
}

// The HF repo Seek embeds with, and the index's drift-identity stamp: changing the active
// spec (model-registry.ts) changes this string and routes every device to a full reindex.
export const MODEL_ID = ACTIVE_MODEL_SPEC.repo;

// Pinned commit sha (null = track main), passed to the transformers.js fetch so the model
// bytes are reproducible across devices and time.
export const MODEL_REVISION = ACTIVE_MODEL_SPEC.revision;

// What the index is stamped with: the content id of the weights for models that have
// one, else MODEL_REVISION. Separate because it must never reach a download url.
export const INDEX_REVISION = identityRevision(ACTIVE_MODEL_SPEC);

// Indexes with no modelId stamp in meta were built with this model. The drift checks use it
// to classify an unstamped index as foreign.
export const LEGACY_ENGLISH_MODEL_ID = 'onnx-community/granite-embedding-small-english-r2-ONNX';

// Dev override: when enabled, load the model from a vault folder instead of the HF CDN.
// dtype 'q4' reads onnx/model_q4.onnx, 'fp32' reads onnx/model.onnx.
export const LOCAL_MODEL = {
    enabled: false,
    vaultRelPath: 'seek-test-model',     // visible vault-root folder: the iOS Files app can't see .obsidian/
    dtype: 'q4' as Dtype,
};
// Injected by esbuild from manifest.json. The typeof guard keeps the module importable under
// vitest, where the define doesn't exist.
declare const __PLUGIN_VERSION__: string;
// Stamped on quarantined file records (index-store.ts classifyFileDelta), so each release
// retries a failed file once.
export const PLUGIN_VERSION = typeof __PLUGIN_VERSION__ !== 'undefined' ? __PLUGIN_VERSION__ : '0.0.0';

// Output vector dimension. The iframe's OUTPUT_DIM and the sidecar record stride derive from
// the same spec field, so they can't disagree. When the active model's dim changes, bump
// DB_VERSION in index-store.ts so incompatible local vectors are dropped.
export const EMBEDDING_DIM = ACTIVE_MODEL_SPEC.dim;

const newRunner = (): IframeRunner => new IframeRunner(embedRowBudget());

export class LocalEmbedder {
    private runner = newRunner();

    private _device: Device = 'wasm';
    private _engine: 'ort' | 'wgsl' = 'ort';
    private _dtype: Dtype = 'q4';
    private _loaded = false;
    // ort-wasm glue variant of the current pipeline (plain/asyncify/jspi), null before the first
    // load. Logged with embed failures: CPU kernel coverage differs between variants.
    private _glue: string | null = null;

    // Memoized iframe init. onload fires init() un-awaited, so a racing search must coalesce onto
    // it. Nulled on a failed init (retry) and on teardown(); recycle() replaces it.
    private _initPromise: Promise<InitEntry> | null = null;

    // Single-flight latch for load(): two concurrent ~250 MB model loads are a jetsam trigger on
    // mobile. Cleared after settling, because load() is not idempotent across a model switch.
    private _loadPromise: Promise<LoadEntry> | null = null;

    // GPU lifecycle events pushed by the iframe. Stored here too because teardown() swaps the
    // runner and the wiring must survive it.
    private _onIframeEvent: ((event: IframeEvent) => void) | null = null;
    // Brackets the engine load, for crash attribution, recycles included. No 'start' when
    // load() may still download (granite). `device`: what it loaded on, null if it failed.
    onEngineLoad: ((phase: 'start' | 'done', device: string | null) => void) | null = null;
    set onIframeEvent(cb: ((event: IframeEvent) => void) | null) {
        this._onIframeEvent = cb;
        this.runner.onEvent = cb;
    }

    // Last load() args, replayed by recycle().
    private _lastRequested: RequestedDevice = 'auto';
    private _lastReqDtype: Dtype = 'q4';
    private _lastModelId: string = MODEL_ID;
    // Where the model files are fetched from when that differs from the model's
    // identity (a local folder build). Identity (modelId, index stamps) stays the repo.
    loadBase: string | null = null;
    private _lastRevision: string | null = MODEL_REVISION;

    // Query-embed LRU, keyed on the exact query text (Map insertion order = LRU order). Holds
    // vectors for the current pipeline only, so every load() clears it. Vectors are returned by
    // reference: callers must not mutate them.
    private queryEmbedCache = new Map<string, Float32Array>();
    private static readonly QUERY_EMBED_CACHE_MAX = 128;

    get device(): Device { return this._device; }
    // 'wgsl' when the Seek WebGPU engine is serving embeds.
    get engine(): 'ort' | 'wgsl' { return this._engine; }
    get dtype(): Dtype { return this._dtype; }
    get glue(): string | null { return this._glue; }
    get loaded(): boolean { return this._loaded; }
    get tokenizerLoaded(): boolean { return this._tokenizerLoaded; }
    // Model id of the current or last pipeline, stamped into index meta for drift detection.
    get modelId(): string { return this._lastModelId; }

    private toInitEntry(r: IframeInit): InitEntry {
        return {
            type: 'init',
            timestamp: new Date().toISOString(),
            schemaVersion: LOG_SCHEMA_VERSION,
            buildTimestamp: r.buildTimestamp,
            transformersVersion: r.transformersVersion,
            cdnUrl: r.cdnUrl,
            iframeReady: r.ready,
            initMs: r.initMs,
            pluginVersion: PLUGIN_VERSION,
            error: r.error,
        };
    }

    // Memoized: concurrent callers share one iframe build. A not-ready result
    // (runner.init returns {ready:false} rather than throwing) clears the memo so the next
    // caller retries.
    init(): Promise<InitEntry> {
        if (this._initPromise) return this._initPromise;
        const p = (async (): Promise<InitEntry> => {
            const r = await this.runner.init();
            if (!r.ready) this._initPromise = null;     // allow retry
            return this.toInitEntry(r);
        })().catch((e) => {
            // Don't leave a rejected promise pinned in the memo.
            this._initPromise = null;
            throw e;
        });
        this._initPromise = p;
        return p;
    }

    // Single-flight wrapper around loadImpl (see _loadPromise).
    async load(requested: RequestedDevice, dtype: Dtype, modelIdOverride?: string, revision?: string | null): Promise<LoadEntry> {
        if (this._loadPromise) return this._loadPromise;
        const p = this.loadImpl(requested, dtype, modelIdOverride, revision);
        this._loadPromise = p;
        try { return await p; }
        finally { this._loadPromise = null; }
    }

    private async loadImpl(requested: RequestedDevice, dtype: Dtype, modelIdOverride?: string, revision?: string | null): Promise<LoadEntry> {
        // onload does not await init(), so make sure the iframe is up before any RPC.
        const initEntry = await this.init();
        if (!initEntry.iframeReady) {
            throw new Error(`iframe init failed: ${initEntry.error ?? 'unknown'}`);
        }
        const memBefore = await snapshotMemory();
        const start = performance.now();

        // A matching fingerprint means Dawn's disk shader cache is hot for this grid, so the
        // iframe can skip warmup.
        const effectiveModelId = modelIdOverride ?? MODEL_ID;
        // undefined = use the active pin; explicit null = track main.
        const effectiveRevision = revision !== undefined ? revision : MODEL_REVISION;
        const profile: WarmupProfile = 'full';
        const expectedFp = warmupFingerprint(effectiveModelId, dtype, effectiveRevision, profile);
        const skipWarmup = readWarmupFingerprint() === expectedFp;

        this._lastRequested = requested;
        this._lastReqDtype = dtype;
        this._lastModelId = effectiveModelId;
        this._lastRevision = effectiveRevision;

        let result;
        try {
            const files = this.loadBase ? null : modelDownloadFiles(ACTIVE_MODEL_SPEC, effectiveModelId);
            const attempt = async () => {
                if (files) await this.runner.download(effectiveModelId, effectiveRevision, files);
                if (files || this.loadBase) this.onEngineLoad?.('start', null);
                let device: string | null = null;
                try {
                    const r = await this.runner.load(this.loadBase ?? effectiveModelId, requested, dtype, skipWarmup, this.loadBase ? null : effectiveRevision, profile);
                    device = r.device;
                    return r;
                } finally { this.onEngineLoad?.('done', device); }
            };
            try {
                result = await attempt();
            } catch (e) {
                // Cached files that are damaged or from other weights fail the same way on
                // every retry, because the download step skips what is cached. Fetch once more.
                if (!files || typeof caches === 'undefined' || !/this build expects/.test(String(e))) throw e;
                const runner = this.runner;
                await deleteModelCaches(caches, effectiveModelId);
                if (this.runner !== runner) throw Object.assign(new Error('torn down during a model refetch'), { code: 'DISPOSED' });
                result = await attempt();
            }
        } catch (e) {
            this._loaded = false;
            throw e;
        }

        const coldStartMs = parseFloat((performance.now() - start).toFixed(2));
        const memAfter = await snapshotMemory();

        this._device = result.device;
        this._engine = result.engine ?? 'ort';
        this._dtype = result.dtype;
        this._glue = result.glue ?? null;
        this._loaded = true;
        // The iframe released its standalone tokenizer on this load; the pipeline's own serves
        // tokenCounts now.
        this._tokenizerLoaded = false;
        this.queryEmbedCache.clear();

        const checks: string[] = [];
        let pass = true;

        // 5 s is the mobile cold-start target.
        if (coldStartMs < 5000) checks.push(`✅ cold-start ${coldStartMs.toFixed(0)} ms < 5000 ms`);
        else { pass = false; checks.push(`❌ cold-start ${coldStartMs.toFixed(0)} ms ≥ 5000 ms`); }

        if (result.webgpuAttempted && result.webgpuError) checks.push(`⚠️ WebGPU attempted: ${result.webgpuError}`);
        else if (result.webgpuAttempted && result.device === 'webgpu') checks.push(`✅ WebGPU loaded successfully (dtype=${result.dtype})`);
        // Which ort-wasm variant is resident matters for memory (asyncify's binary is larger
        // than jspi's) and for CPU kernels (only plain has the CPU GatherBlockQuantized kernel).
        if (result.glue) checks.push(`ℹ️ ort glue: ${result.glue}`);
        // A failed proxy attempt still works, but inference is on the main thread.
        if (result.proxy) checks.push(`✅ wasm proxy worker (inference off main thread)`);
        else if (result.proxyAttempted) checks.push(`⚠️ wasm proxy failed — inference on main thread: ${result.proxyError ?? 'unknown'}`);

        // Say "N/A" on WASM explicitly so the log can't be misread as a warmup cache hit.
        if (result.warmupSkipped) {
            checks.push(`ℹ️ warmup SKIPPED (fingerprint cache hit) · cold-start ${coldStartMs.toFixed(0)} ms is read + parse + device init only`);
        } else if (result.warmupMs != null) {
            const preWarmup = coldStartMs - result.warmupMs;
            checks.push(
                `ℹ️ warmup ${result.warmupMs.toFixed(0)} ms · pre-warmup ${preWarmup.toFixed(0)} ms ` +
                `(read + parse + device init)`,
            );
        } else if (result.device === 'wasm') {
            checks.push(`ℹ️ warmup N/A (WASM path)`);
        }

        // Not for the WGSL engine: the fingerprint records that ORT/Dawn's shape grid is warm,
        // which a WGSL load never touches.
        if (result.device === 'webgpu' && result.engine !== 'wgsl') {
            writeWarmupFingerprint(expectedFp);
        }

        if (requested === 'wgsl' || requested === 'wgsl-wasm') {
            if (result.engine === 'wgsl') {
                checks.push(`✅ running on the WGSL engine (WebGPU, dtype=${result.dtype})`);
                // f16 failed the self-test, so it runs on slower kernels.
                if (result.engineNote) checks.push(`⚠️ ${result.engineNote}`);
            } else if (requested === 'wgsl-wasm' && result.device === 'wasm') {
                // The designed fallback on phones: a working CPU load, not a failure.
                checks.push(`⚠️ WGSL engine unavailable, running on CPU: ${result.wgslError ?? 'unknown'}`);
            } else {
                pass = false;
                checks.push(`❌ requested wgsl but fell back to ORT ${result.device}: ${result.wgslError ?? 'unknown'}`);
            }
        } else if (result.device !== requested && requested !== 'auto') {
            pass = false;
            checks.push(`❌ requested ${requested} but used ${result.device}`);
        } else {
            checks.push(`✅ running on ${result.device} (dtype=${result.dtype})`);
        }

        const delta = memoryDelta(memBefore, memAfter);
        if (delta.heapDeltaMB != null) checks.push(`ℹ️ heap delta: +${delta.heapDeltaMB.toFixed(1)} MB`);
        if (delta.storageDeltaMB != null) checks.push(`ℹ️ storage delta: +${delta.storageDeltaMB.toFixed(1)} MB (IDB + Cache)`);
        if (delta.heapDeltaMB == null) checks.push(`ℹ️ heap unavailable (performance.memory not exposed on this platform — likely iOS WebKit)`);

        return {
            type: 'load',
            timestamp: new Date().toISOString(),
            requestedDevice: requested,
            actualDevice: result.device,
            engine: result.engine ?? 'ort',
            wgslError: result.wgslError ?? null,
            dtype: result.dtype,
            embeddingDim: EMBEDDING_DIM,
            coldStartMs,
            warmupMs: result.warmupMs != null
                ? parseFloat(result.warmupMs.toFixed(2))
                : null,
            warmupSkipped: result.warmupSkipped,
            heapBeforeMB: memBefore.heapMB,
            heapAfterMB: memAfter.heapMB,
            heapDeltaMB: delta.heapDeltaMB,
            storageBeforeMB: memBefore.storageMB,
            storageAfterMB: memAfter.storageMB,
            storageDeltaMB: delta.storageDeltaMB,
            webgpuAttempted: result.webgpuAttempted,
            webgpuFailed: result.webgpuAttempted && result.device !== 'webgpu',
            webgpuError: result.webgpuError,
            glue: result.glue ?? null,
            proxy: result.proxy ?? false,
            proxyAttempted: result.proxyAttempted ?? false,
            proxyError: result.proxyError ?? null,
            pass,
            checks,
        };
    }

    async embed(text: string): Promise<EmbedTimed> {
        if (!this._loaded) {
            // A load() or recycle() may be in flight (they share _loadPromise). Wait for it
            // instead of failing the query; its own rejection propagates.
            if (this._loadPromise) await this._loadPromise;
            if (!this._loaded) throw new Error('Model not loaded.');
        }
        const hit = this.queryEmbedCache.get(text);
        if (hit !== undefined) {
            this.queryEmbedCache.delete(text);         // re-insert at tail: most recent
            this.queryEmbedCache.set(text, hit);
            return { vector: hit, iframeLatencyMs: 0, cacheHit: true };
        }
        let r;
        this.embedsInFlight++;
        try { r = await this.runner.embed(text); } finally { this.embedsInFlight--; }
        // Never cache a non-finite or all-zero vector: it would replay on every repeat of this
        // query. Returned uncached, the search-side gate rejects it and a retry re-embeds.
        if (!isUsableVector(r.vector)) {
            return { vector: r.vector, iframeLatencyMs: r.latencyMs, cacheHit: false };
        }
        this.queryEmbedCache.set(text, r.vector);
        if (this.queryEmbedCache.size > LocalEmbedder.QUERY_EMBED_CACHE_MAX) {
            this.queryEmbedCache.delete(this.queryEmbedCache.keys().next().value as string);
        }
        return { vector: r.vector, iframeLatencyMs: r.latencyMs, cacheHit: false };
    }

    // Embeds currently in the iframe (queries and index batches).
    private embedsInFlight = 0;

    // Wake an idle GPU just before a query (engine-webgpu-jina.js warm). Never loads the
    // model and never runs beside an embed; only the Seek engine has it.
    warm(): void {
        if (!this._loaded || this._engine !== 'wgsl' || this.embedsInFlight > 0) return;
        this.runner.warm();
    }

    // Rebuild the whole iframe to reset ORT-Web's WebGPU state. ORT's buffer accounting climbs
    // across a long reindex until a SafeInt(int32) guard overflows, and then every OrtRun throws.
    // The state lives on the WebGPU device, not the session: a new InferenceSession on the same
    // device inherits it, so only dropping the iframe helps. Replays the last load() args.
    async recycle(): Promise<void> {
        await this.recycleImpl();
    }

    private async recycleImpl(): Promise<LoadEntry> {
        this._loaded = false;
        // The disposed iframe takes any tokenizer with it.
        this._tokenizerLoaded = false;
        this.runner.dispose();
        // Set the memo before the first await, so a concurrent init() coalesces onto this rebuild
        // instead of appending a second iframe and leaking a listener.
        const rebuild = (async (): Promise<InitEntry> => {
            const init = await this.runner.init();
            if (!init.ready) {
                this._initPromise = null;     // allow retry
                throw new Error(`recycle: iframe rebuild failed: ${init.error}`);
            }
            return this.toInitEntry(init);
        })();
        this._initPromise = rebuild;
        // Take load()'s single-flight latch synchronously, before awaiting the rebuild, and hold it
        // across rebuild and reload. Otherwise a concurrent load() slips through and two ~250 MB
        // model loads run at once.
        const p = (async (): Promise<LoadEntry> => {
            await rebuild;
            return this.loadImpl(this._lastRequested, this._lastReqDtype, this._lastModelId, this._lastRevision);
        })();
        this._loadPromise = p;
        try {
            return await p;
        } catch (e) {
            // If init() succeeded but load() failed, the memo would report "ready" for an iframe with
            // no model.
            this._initPromise = null;
            throw e;
        } finally {
            this._loadPromise = null;
        }
    }

    // bucket: seq rung from selectIndexBucket. The indexer always passes it.
    async embedBatch(texts: string[], bucket?: number): Promise<EmbedBatchTimed> {
        if (!this._loaded) throw new Error('Model not loaded.');
        this.embedsInFlight++;
        try {
            const r = await this.runner.embedBatch(texts, bucket);
            return { vectors: r.vectors, iframeLatencyMs: r.latencyMs };
        } finally { this.embedsInFlight--; }
    }

    // Exact token counts (specials included) from the iframe's tokenizer. No GPU involvement.
    async tokenCounts(texts: string[]): Promise<number[]> {
        if (!this._loaded && !this._tokenizerLoaded) throw new Error('Neither model nor tokenizer loaded.');
        this.lastTokenizerUseAt = Date.now();
        return this.runner.tokenCounts(texts);
    }

    // Preview sentence scores from the token table. null when there is no table to read:
    // model not loaded, or an engine / model other than Jina on WebGPU.
    async tableScores(request: TableScoreRequest): Promise<number[][] | null> {
        if (!this._loaded || this.engine !== 'wgsl' || !ACTIVE_MODEL_SPEC.tableMean) return null;
        return this.runner.tableScores(request);
    }

    // Tokenizer-only load, so the sidecar hydrate can reproduce chunk ids without the ~250 MB
    // model. No-op when the model is loaded; the iframe drops this copy once a model load succeeds.
    private _tokenizerLoaded = false;
    // Epoch ms of the last tokenizer use. The hydrate never goes through ensureModelLoaded, so the
    // mobile idle-unload timer reads this to avoid unloading mid-hydrate.
    lastTokenizerUseAt = 0;
    async ensureTokenizer(modelId: string = MODEL_ID, revision: string | null = MODEL_REVISION): Promise<void> {
        this.lastTokenizerUseAt = Date.now();
        if (this._loaded || this._tokenizerLoaded) return;
        // After a teardown the runner is fresh, so bring the iframe up first.
        const initEntry = await this.init();
        if (!initEntry.iframeReady) {
            throw new Error(`iframe init failed: ${initEntry.error ?? 'unknown'}`);
        }
        await this.runner.loadTokenizer(this.loadBase ?? modelId, this.loadBase ? null : revision);
        // A model load that finished during the await already serves tokenCounts, and the iframe
        // declined the standalone copy.
        if (!this._loaded) this._tokenizerLoaded = true;
    }

    // Capability probe, see iframe-runner.ts.
    appLocalFetch(url: string): Promise<AppLocalFetchResult> {
        return this.runner.appLocalFetch(url);
    }

    // Diagnostic wall-time decomposition. See IframeRunner.profile.
    async profile(batchSizes: number[], seqBuckets: number[], reps: number): Promise<RawProfile> {
        if (!this._loaded) throw new Error('Model not loaded.');
        return this.runner.profile(batchSizes, seqBuckets, reps);
    }

    // The WebGPU device died under us. Drop the dead engine, so that the next use loads a fresh one: an
    // index pass recycles in its embed catch, a query goes through ensureModelLoaded.
    deviceLost(): void {
        this.runner.failInflight('webgpu device lost');
        // During a load or recycle the child falls back by itself. A late event about a GPU that this
        // load already gave up on must not take down the CPU engine.
        if (this._loadPromise || !this._loaded || this._device !== 'webgpu') return;
        this.teardown();
    }

    teardown(): void {
        this._loaded = false;
        // The tokenizer lives in the disposed iframe. Without this reset ensureTokenizer()
        // short-circuits and every tokenCounts() fails until plugin reload.
        this._tokenizerLoaded = false;
        // Swap in the fresh runner and null the memos before disposing the old one, so a racing
        // init() never sees a memo paired with the wrong runner. Dispose rejects in-flight RPCs
        // (DISPOSED), including an in-flight load, so drop its latch too.
        const oldRunner = this.runner;
        this.runner = newRunner();
        this.runner.onEvent = this._onIframeEvent;
        this._initPromise = null;
        this._loadPromise = null;
        oldRunner.dispose();
    }
}
