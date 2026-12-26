// Platform probe (logged on every plugin load) and per-device compute policy.

import { Platform } from 'obsidian';
import type { PlatformEntry, AdapterLimits } from './types';
import { WGSL_MAX_ROWS } from './iframe-runner';
import { ACTIVE_MODEL_SPEC } from './model-registry';

// The one mobile test, so callers can't disagree about what "mobile" means.
export function isMobilePlatform(): boolean {
    return Platform.isMobile;
}

// ── Per-device compute-backend selection ───────────────────────────────────
//
// WebGPU viability is a property of the device, not the vault. Settings saved with
// Plugin.saveData live in the vault's data.json, which iCloud and Obsidian Sync replicate, so a
// choice made on the iPad would reach the iPhone. The backend keys therefore live in raw
// localStorage: per origin, so per device, and never synced. Don't use App#saveLocalStorage,
// which scopes the value to the vault.

// 'webgpu' = Seek's own WebGPU encoder (src/wgsl-engine) for search and indexing, falling back
// to ONNX Runtime if it can't load or fails its self-test.
export type BackendChoice = 'auto' | 'webgpu' | 'wasm';

const OVERRIDE_KEY = 'seek-backend-override';  // BackendChoice; absent/invalid = auto
// '1' once GPU work was OS-killed DEMOTE_AFTER_STRIKES times in a row. Don't go back to the 1.3
// key 'seek-webgpu-demoted': it was set after a single kill, and those phones get the GPU back.
const DEMOTED_KEY = 'seek-webgpu-demoted-v2';
const ACTIVE_KEY = 'seek-active-backend';      // 'webgpu' | 'wasm': backend the last load resolved to
const STRIKES_KEY = 'seek-webgpu-crash-strikes'; // consecutive foreground GPU-indexing kills since the last good GPU pass
const LOAD_STRIKES_KEY = 'seek-webgpu-load-strikes'; // same, for kills while the engine loaded; cleared by a good GPU load

// OS kills in a row, with no good GPU pass or load between, before the sticky demote to CPU. One
// kill is weak evidence: a single jetsam would put the phone on the CPU for good.
export const DEMOTE_AFTER_STRIKES = 2;

// User's explicit per-device override, or 'auto' (absent / unreadable).
export function getBackendOverride(): BackendChoice {
    try {
        const v = window.localStorage.getItem(OVERRIDE_KEY);
        if (v === 'webgpu' || v === 'wasm' || v === 'auto') return v;
        // Retired choices that both asked for the GPU.
        if (v === 'webgpu-query' || v === 'wgsl') {
            window.localStorage.setItem(OVERRIDE_KEY, 'webgpu');
            return 'webgpu';
        }
    } catch { /* localStorage unavailable — treat as auto */ }
    return 'auto';
}

export function setBackendOverride(choice: BackendChoice): void {
    try {
        window.localStorage.setItem(OVERRIDE_KEY, choice);
        // Explicitly asking for the GPU again clears a sticky demote.
        if (choice === 'webgpu') clearWebgpuDemoted();
    } catch { /* best-effort */ }
}

export function isWebgpuDemoted(): boolean {
    try { return window.localStorage.getItem(DEMOTED_KEY) === '1'; } catch { return false; }
}
export function clearWebgpuDemoted(): void {
    try {
        window.localStorage.removeItem(DEMOTED_KEY);
        window.localStorage.removeItem(STRIKES_KEY);
        window.localStorage.removeItem(LOAD_STRIKES_KEY);
    } catch { /* best-effort */ }
}

// Call after a completed GPU indexing pass: the device handles it, so earlier kills were no pattern.
export function clearWebgpuCrashStrikes(): void {
    try { window.localStorage.removeItem(STRIKES_KEY); } catch { /* best-effort */ }
}

export function clearWebgpuLoadStrikes(): void {
    try { window.localStorage.removeItem(LOAD_STRIKES_KEY); } catch { /* best-effort */ }
}

// Stamp the backend the model actually loaded on, for maybeDemoteOnCrash at the next boot.
export function recordActiveBackend(device: string): void {
    try { window.localStorage.setItem(ACTIVE_KEY, device === 'webgpu' ? 'webgpu' : 'wasm'); }
    catch { /* best-effort */ }
}

// Which devices get the GPU by default:
//   - Desktop, iPad: Seek engine, then ORT's WebGPU-then-WASM ladder.
//   - iPhone: Seek engine, then WASM. ORT's WebGPU path stays off it (jetsam during a reindex,
//     and the ORT #26827 hang).
//   - Android, WebView >= 144: like iPhone; ORT's WebGPU path is untested there. Blocklisted GPUs
//     return a null adapter in milliseconds, so probing on every load is cheap.
//   - Android, older or unknown WebView: WASM, without probing. M127-M143 have a Dawn wire bug
//     (dawn 79914abf65) that breaks WebGPU when WebView is 32-bit and the app 64-bit, and the
//     failed requestDevice also loses WebView's shared GPU context. Force WebGPU still tries.
export const ANDROID_MIN_WEBVIEW_FOR_WEBGPU = 144;

// WebView major version from the UA ("... Chrome/157.0.8103.38 Mobile ...").
// null when absent, so an unparseable UA lands on the safe side.
export function webviewMajor(ua: string): number | null {
    const m = /Chrome\/(\d+)\./.exec(ua);
    return m ? parseInt(m[1], 10) : null;
}

// True on an Android device whose WebView is too old (or unreadable) for the GPU default.
export function androidWebviewTooOld(): boolean {
    if (!Platform.isMobile || Platform.isIosApp) return false;
    const nav = window.navigator;   // the WebView version, which Platform doesn't expose
    const major = webviewMajor(nav?.userAgent ?? '');
    return major === null || major < ANDROID_MIN_WEBVIEW_FOR_WEBGPU;
}

type GpuDefault = 'gpu' | 'gpu-cpu-fallback' | 'wasm';
function capabilityDefault(): GpuDefault {
    if (!Platform.isMobile) return 'gpu';                        // desktop
    if (Platform.isIosApp && Platform.isTablet) return 'gpu';    // iPad
    return androidWebviewTooOld() ? 'wasm' : 'gpu-cpu-fallback'; // iPhone, Android
}

// The device string to hand the embedder. 'wgsl' = Seek engine then the ORT ladder,
// 'wgsl-wasm' = Seek engine then CPU, 'wasm' = CPU only. An explicit WebGPU override beats the
// sticky crash demote and keeps the ORT WebGPU fallback even on iPhone.
// Jina has no ORT WebGPU rung, so there 'wgsl' and 'wgsl-wasm' mean the same (iframe-runner.ts
// seekLadder).
export function resolveDevice(): 'wgsl' | 'wgsl-wasm' | 'wasm' {
    const override = getBackendOverride();
    if (override === 'wasm') return 'wasm';
    if (override === 'webgpu') return 'wgsl';
    const base = capabilityDefault();
    if (base === 'wasm') return 'wasm';
    if (Platform.isMobile && isWebgpuDemoted()) return 'wasm';
    return base === 'gpu' ? 'wgsl' : 'wgsl-wasm';
}

// True when the GPU went away under us. Reason 'destroyed' is our own device.destroy() (a teardown,
// or a failed engine load before the WASM fallback) and must not reject in-flight RPCs.
export function isUnexpectedGpuLoss(event: { kind?: unknown; reason?: unknown }): boolean {
    return event.kind === 'webgpu-device-lost' && event.reason !== 'destroyed';
}

// Run on every boot. Counts a strike when a mobile device was killed in the foreground (the jetsam
// signature) while indexing or loading an engine on WebGPU. A kill on WASM must not count: demoting
// WebGPU for it would look like a fix. 'strike' = counted, still on the GPU; 'demoted' = tripped now.
export function maybeDemoteOnCrash(verdict: string): 'none' | 'strike' | 'demoted' {
    if (verdict !== 'crash-while-indexing-foreground' && verdict !== 'crash-while-loading-foreground') return 'none';
    if (!Platform.isMobile) return 'none';
    try {
        if (window.localStorage.getItem(ACTIVE_KEY) !== 'webgpu') return 'none';
        const key = verdict === 'crash-while-loading-foreground' ? LOAD_STRIKES_KEY : STRIKES_KEY;
        const strikes = (parseInt(window.localStorage.getItem(key) ?? '0', 10) || 0) + 1;
        window.localStorage.setItem(key, String(strikes));
        if (strikes < DEMOTE_AFTER_STRIKES) return 'strike';
        window.localStorage.setItem(DEMOTED_KEY, '1');
        return 'demoted';
    } catch { return 'none'; }
}

// Rows (packed tokens) per embed forward on the Seek engine. A submitted forward can't be
// preempted, so this bounds how long indexing can stall a frame or a query. It sets the indexer's
// flush (search.ts packedFlushBefore) and the engine's buffers (the iframe splits larger inputs).
// More rows = more throughput, but a proportionally longer stall and larger activation buffers.
//   - Mobile Jina: 512, the smallest budget that holds one max-length chunk. Don't go lower.
//   - Other engines keep WGSL_MAX_ROWS: granite's flushes are budgeted by rollingBatchFor.
export const EMBED_ROWS_MOBILE = 512;
export const EMBED_ROWS_DESKTOP_JINA = 2048;
export function embedRowBudget(): number {
    if (ACTIVE_MODEL_SPEC.engine !== 'jina') return WGSL_MAX_ROWS;
    return isMobilePlatform() ? EMBED_ROWS_MOBILE : EMBED_ROWS_DESKTOP_JINA;
}

// Index dispatches in flight (search.ts flushBucket). Two on desktop Jina keep the GPU busy during
// the commit and packing between dispatches, but a query can then wait behind two forwards. Phones
// keep one, to bound that stall; the other engines take one forward at a time.
export function embedPipelineDepth(): 1 | 2 {
    return ACTIVE_MODEL_SPEC.engine === 'jina' && !isMobilePlatform() ? 2 : 1;
}

// ── Resident int8 rerank block: memory gate (B2) ────────────────────────────
//
// The search keeps one contiguous n*(embDim+8)-byte block (int8 rows + float64 scales) in RAM,
// so stage 2 scores without an IndexedDB read. Without it the same rows are read by id with
// byte-identical scores: this gate trades memory for latency, never relevance.
//
// iOS kills the app at roughly 50 MB for a single allocation, so mobile gets a third of that. An
// index edit reallocates the block in one go, so two copies exist for a moment. Budgets are
// bytes, not chunk counts, because embDim depends on the model.
export const RESIDENT_INT8_MAX_BYTES = 64 * 1024 * 1024;
export const RESIDENT_INT8_MAX_BYTES_MOBILE = 16 * 1024 * 1024;

export function residentInt8Enabled(rowCount: number, embDim: number): boolean {
    return rowCount * (embDim + 8) <= (isMobilePlatform() ? RESIDENT_INT8_MAX_BYTES_MOBILE : RESIDENT_INT8_MAX_BYTES);
}

export async function collectPlatformInfo(): Promise<PlatformEntry> {
    const nav = window.navigator;
    const ua = nav.userAgent;
    const isMobile = isMobilePlatform();

    // Parsed from "OS X_Y_Z" in the UA. WKWebView freezes this token, so it is a lower bound,
    // not the real OS version. Don't branch on it.
    let iosVersion: number | null = null;
    const iosM = /OS (\d+)[_.](\d+)/.exec(ua);
    if (iosM) iosVersion = parseFloat(`${iosM[1]}.${iosM[2]}`);

    // Request an adapter: on iOS WKWebView navigator.gpu can exist while requestAdapter returns
    // null.
    let gpuAvailable = false;
    let gpuAdapterDescription: string | null = null;
    let gpuIsFallbackAdapter: boolean | null = null;
    let gpuAdapterLimits: AdapterLimits | null = null;
    interface MaybeAdapter {
        // The spec puts isFallbackAdapter on GPUAdapter; some engines put it on GPUAdapterInfo.
        isFallbackAdapter?: boolean;
        info?: { description?: string; isFallbackAdapter?: boolean };
        requestAdapterInfo?: () => Promise<{ description?: string }>;
        limits?: {
            maxBufferSize?: number;
            maxStorageBufferBindingSize?: number;
            maxComputeWorkgroupSizeX?: number;
            maxComputeInvocationsPerWorkgroup?: number;
        };
    }
    interface MaybeGpuNav {
        gpu?: { requestAdapter: () => Promise<MaybeAdapter | null> };
    }
    const gpuNav = navigator as unknown as MaybeGpuNav;
    if (gpuNav.gpu) {
        try {
            const adapter = await gpuNav.gpu.requestAdapter();
            if (adapter) {
                gpuAvailable = true;
                // A non-null adapter can still be a software fallback that ORT's WebGPU init
                // rejects. Without this flag the report's "GPU yes" contradicts the load failure.
                if (typeof adapter.isFallbackAdapter === 'boolean') {
                    gpuIsFallbackAdapter = adapter.isFallbackAdapter;
                } else if (typeof adapter.info?.isFallbackAdapter === 'boolean') {
                    gpuIsFallbackAdapter = adapter.info.isFallbackAdapter;
                }
                try {
                    if (adapter.requestAdapterInfo) {
                        const info = await adapter.requestAdapterInfo();
                        gpuAdapterDescription = info?.description ?? null;
                    } else if (adapter.info) {
                        gpuAdapterDescription = adapter.info.description ?? null;
                    }
                } catch {
                    // Adapter info isn't always available (iOS 18 WKWebView).
                }
                // Limits change between iOS versions and predict OOMs.
                if (adapter.limits) {
                    gpuAdapterLimits = {
                        maxBufferSize: adapter.limits.maxBufferSize ?? null,
                        maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize ?? null,
                        maxComputeWorkgroupSizeX: adapter.limits.maxComputeWorkgroupSizeX ?? null,
                        maxComputeInvocationsPerWorkgroup: adapter.limits.maxComputeInvocationsPerWorkgroup ?? null,
                    };
                }
            }
        } catch {
            gpuAvailable = false;
        }
    }

    let storageUsedMB: number | null = null;
    let storageQuotaMB: number | null = null;
    let persistGranted: boolean | null = null;
    if (navigator.storage?.estimate) {
        try {
            const est = await navigator.storage.estimate();
            storageUsedMB = est.usage != null ? est.usage / 1e6 : null;
            storageQuotaMB = est.quota != null ? est.quota / 1e6 : null;
        } catch { /* swallow */ }
    }
    if (navigator.storage?.persisted) {
        try { persistGranted = await navigator.storage.persisted(); } catch { /* swallow */ }
    }

    // On iOS WebKit heapAvailable is false, which explains every null heapDeltaMB.
    const heapAvailable = (performance as unknown as { memory?: unknown }).memory != null;
    const measureMemoryAvailable = typeof (performance as unknown as {
        measureUserAgentSpecificMemory?: unknown;
    }).measureUserAgentSpecificMemory === 'function';
    const crossOriginIsolated = (window as unknown as { crossOriginIsolated?: boolean }).crossOriginIsolated === true;

    return {
        type: 'platform',
        timestamp: new Date().toISOString(),
        isMobile,
        userAgent: ua,
        iosVersion,
        gpuAvailable,
        gpuAdapterDescription,
        gpuIsFallbackAdapter,
        gpuAdapterLimits,
        storageUsedMB,
        storageQuotaMB,
        persistGranted,
        heapAvailable,
        measureMemoryAvailable,
        crossOriginIsolated,
    };
}
