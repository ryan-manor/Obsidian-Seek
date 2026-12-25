// Per-device compute-backend resolution: the capability allowlist, the manual
// override precedence, and the crash-demote tripwire. These decide WebGPU vs
// WASM per physical device, so the never-ORT-WebGPU-on-phones/Android and
// demote-only-on-WebGPU assertions are the load-bearing ones.

import { describe, it, expect, afterEach, beforeEach, vi } from 'vitest';
// Aliased to src/test-stubs/obsidian.ts via vitest.config.mts — the SAME object
// platform.ts imports, so mutating it here poses as a device class at call time.
import { Platform } from 'obsidian';

import {
    resolveDevice,
    getBackendOverride,
    setBackendOverride,
    isWebgpuDemoted,
    clearWebgpuDemoted,
    recordActiveBackend,
    maybeDemoteOnCrash,
    isUnexpectedGpuLoss,
    clearWebgpuCrashStrikes, clearWebgpuLoadStrikes,
    webviewMajor,
    androidWebviewTooOld,
    residentInt8Enabled,
    RESIDENT_INT8_MAX_BYTES,
    embedPipelineDepth, embedRowBudget,
} from './platform';
import { ACTIVE_MODEL_SPEC } from './model-registry';
import { LocalEmbedder } from './embedder';
import { buildChildScript } from './iframe-runner';

// Minimal in-memory localStorage (node has no DOM). Reset per test.
function installLocalStorage(): void {
    let store: Record<string, string> = {};
    vi.stubGlobal('localStorage', {
        getItem: (k: string) => (k in store ? store[k] : null),
        setItem: (k: string, v: string) => { store[k] = String(v); },
        removeItem: (k: string) => { delete store[k]; },
        clear: () => { store = {}; },
    });
}

// Pose as a device class.
function setDevice(kind: 'desktop' | 'ipad' | 'iphone' | 'android-phone' | 'android-tablet'): void {
    Platform.isMobile = kind !== 'desktop';
    Platform.isIosApp = kind === 'ipad' || kind === 'iphone';
    Platform.isTablet = kind === 'ipad' || kind === 'android-tablet';
}

// Pose as a WebView build (the Android default reads navigator.userAgent).
function setUa(ua: string): void {
    vi.stubGlobal('navigator', { userAgent: ua });
}
const androidUa = (v: string) =>
    `Mozilla/5.0 (Linux; Android 16; SM-A266B; wv) AppleWebKit/537.36 (KHTML, like Gecko) Version/4.0 Chrome/${v} Mobile Safari/537.36 obsidian/1.15.0`;

beforeEach(() => {
    installLocalStorage();
    setDevice('desktop');
    setUa(androidUa('157.0.8103.38'));   // default: a WebView with the fix
});

describe('capability allowlist (no override, no demote)', () => {
    it('desktop → Seek engine, ORT ladder fallback', () => {
        setDevice('desktop');
        expect(resolveDevice()).toBe('wgsl');
    });

    it('iPad → Seek engine, ORT ladder fallback', () => {
        setDevice('ipad');
        expect(resolveDevice()).toBe('wgsl');
    });

    it('iPhone → Seek engine, CPU-only fallback (never ORT WebGPU)', () => {
        setDevice('iphone');
        expect(resolveDevice()).toBe('wgsl-wasm');
    });

    it('Android phone → Seek engine, CPU-only fallback (never ORT WebGPU)', () => {
        setDevice('android-phone');
        expect(resolveDevice()).toBe('wgsl-wasm');
    });

    it('Android tablet → Seek engine, CPU-only fallback (not the iPad ORT ladder)', () => {
        setDevice('android-tablet');
        expect(resolveDevice()).toBe('wgsl-wasm');
    });
});

describe('Android WebView version gate', () => {
    it('144, the first fixed milestone, gets the Seek engine', () => {
        setDevice('android-tablet');
        setUa(androidUa('144.0.7559.21'));
        expect(resolveDevice()).toBe('wgsl-wasm');
        expect(androidWebviewTooOld()).toBe(false);
    });

    it('143 and an unparseable UA stay on the CPU, without a GPU probe', () => {
        setDevice('android-phone');
        for (const ua of [androidUa('143.0.7499.192'), 'SomethingWeird/1.0']) {
            setUa(ua);
            expect(resolveDevice()).toBe('wasm');
            expect(androidWebviewTooOld()).toBe(true);
        }
    });

    it('Force WebGPU still tries on an old WebView', () => {
        setDevice('android-phone');
        setUa(androidUa('134.0.6998.135'));
        setBackendOverride('webgpu');
        expect(resolveDevice()).toBe('wgsl');
    });

    it('never applies off Android, whatever the UA', () => {
        setUa(androidUa('120.0.0.0'));
        for (const d of ['desktop', 'ipad'] as const) { setDevice(d); expect(resolveDevice()).toBe('wgsl'); }
        setDevice('iphone');
        expect(resolveDevice()).toBe('wgsl-wasm');
    });

    it('webviewMajor parses the Chrome token, null when absent', () => {
        expect(webviewMajor(androidUa('134.0.6998.135'))).toBe(134);
        expect(webviewMajor('Mozilla/5.0 (iPhone; CPU iPhone OS 18_7 like Mac OS X)')).toBeNull();
    });
});

describe('manual override precedence', () => {
    it('force wasm overrides an allowlisted iPad', () => {
        setDevice('ipad');
        setBackendOverride('wasm');
        expect(resolveDevice()).toBe('wasm');
    });

    it('force webgpu → Seek engine with the full ORT fallback, even on iPhone', () => {
        setDevice('iphone');
        setBackendOverride('webgpu');
        expect(resolveDevice()).toBe('wgsl');
    });

    it('force webgpu turns the GPU on for Android too', () => {
        setDevice('android-phone');
        setBackendOverride('webgpu');
        expect(resolveDevice()).toBe('wgsl');
    });

    it('retired opt-ins (webgpu-query, wgsl) migrate to webgpu and persist', () => {
        for (const old of ['webgpu-query', 'wgsl']) {
            localStorage.setItem('seek-backend-override', old);
            expect(getBackendOverride()).toBe('webgpu');
            expect(localStorage.getItem('seek-backend-override')).toBe('webgpu');
        }
    });

    it('explicit auto falls back to the allowlist', () => {
        setDevice('android-tablet');
        setBackendOverride('auto');
        expect(resolveDevice()).toBe('wgsl-wasm');
    });

    it('override round-trips through localStorage', () => {
        setBackendOverride('wasm');
        expect(getBackendOverride()).toBe('wasm');
    });

    it('absent override reads as auto', () => {
        expect(getBackendOverride()).toBe('auto');
    });
});

describe('demote tripwire', () => {
    it('a demoted iPhone resolves to wasm on the auto path', () => {
        setDevice('iphone');
        recordActiveBackend('webgpu');   // Seek engine loads record 'webgpu'
        expect(maybeDemoteOnCrash('crash-while-indexing-foreground')).toBe('strike');
        expect(resolveDevice()).toBe('wgsl-wasm');   // one kill: still on the GPU
        expect(maybeDemoteOnCrash('crash-while-indexing-foreground')).toBe('demoted');
        expect(resolveDevice()).toBe('wasm');
        setBackendOverride('webgpu');    // explicit opt-in beats (and clears) it
        expect(resolveDevice()).toBe('wgsl');
    });

    it('a demoted iPad resolves to wasm on the auto path', () => {
        setDevice('ipad');
        recordActiveBackend('webgpu');
        expect(maybeDemoteOnCrash('crash-while-indexing-foreground')).toBe('strike');
        expect(maybeDemoteOnCrash('crash-while-indexing-foreground')).toBe('demoted');
        expect(isWebgpuDemoted()).toBe(true);
        expect(resolveDevice()).toBe('wasm');
    });

    it('a demoted Android phone resolves to wasm on the auto path', () => {
        setDevice('android-phone');
        recordActiveBackend('webgpu');
        expect(maybeDemoteOnCrash('crash-while-indexing-foreground')).toBe('strike');
        expect(maybeDemoteOnCrash('crash-while-indexing-foreground')).toBe('demoted');
        expect(resolveDevice()).toBe('wasm');
    });

    it('does NOT demote desktop (auto path ignores the mobile-only flag)', () => {
        // Trip the flag while mobile, then resolve as desktop: demote is gated
        // on Platform.isMobile, so a desktop never self-disables.
        setDevice('ipad');
        recordActiveBackend('webgpu');
        maybeDemoteOnCrash('crash-while-indexing-foreground');
        maybeDemoteOnCrash('crash-while-indexing-foreground');
        setDevice('desktop');
        expect(resolveDevice()).toBe('wgsl');
    });

    it('forcing WebGPU clears a sticky demote', () => {
        setDevice('ipad');
        recordActiveBackend('webgpu');
        maybeDemoteOnCrash('crash-while-indexing-foreground');
        maybeDemoteOnCrash('crash-while-indexing-foreground');
        expect(isWebgpuDemoted()).toBe(true);
        setBackendOverride('webgpu');
        expect(isWebgpuDemoted()).toBe(false);
    });

    it('clearWebgpuDemoted re-enables the auto WebGPU path', () => {
        setDevice('ipad');
        recordActiveBackend('webgpu');
        maybeDemoteOnCrash('crash-while-indexing-foreground');
        maybeDemoteOnCrash('crash-while-indexing-foreground');
        clearWebgpuDemoted();
        expect(resolveDevice()).toBe('wgsl');
    });
});

describe('demote strikes', () => {
    it('a good GPU pass between kills resets the count', () => {
        setDevice('iphone');
        recordActiveBackend('webgpu');
        expect(maybeDemoteOnCrash('crash-while-indexing-foreground')).toBe('strike');
        clearWebgpuCrashStrikes();
        expect(maybeDemoteOnCrash('crash-while-indexing-foreground')).toBe('strike');
        expect(isWebgpuDemoted()).toBe(false);
    });

    it('kills while the engine loads count too, and a 1.3 one-strike demotion is dropped', () => {
        setDevice('iphone');
        window.localStorage.setItem('seek-webgpu-demoted', '1');
        expect(resolveDevice()).toBe('wgsl-wasm');
        recordActiveBackend('webgpu');
        expect(maybeDemoteOnCrash('crash-while-loading-foreground')).toBe('strike');
        clearWebgpuLoadStrikes();   // it loaded fine in between
        expect(maybeDemoteOnCrash('crash-while-loading-foreground')).toBe('strike');
        expect(maybeDemoteOnCrash('crash-while-indexing-foreground')).toBe('strike');   // counted apart
        expect(maybeDemoteOnCrash('crash-while-loading-foreground')).toBe('demoted');
        expect(resolveDevice()).toBe('wasm');
    });

    it('re-enabling WebGPU after a demote starts a fresh count', () => {
        setDevice('iphone');
        recordActiveBackend('webgpu');
        maybeDemoteOnCrash('crash-while-indexing-foreground');
        maybeDemoteOnCrash('crash-while-indexing-foreground');
        clearWebgpuDemoted();
        expect(maybeDemoteOnCrash('crash-while-indexing-foreground')).toBe('strike');
    });
});

describe('demote gating — never blame WASM or a non-indexing crash', () => {
    it('a WASM-reindex foreground kill does NOT demote WebGPU', () => {
        setDevice('iphone');
        recordActiveBackend('wasm');
        expect(maybeDemoteOnCrash('crash-while-indexing-foreground')).toBe('none');
        expect(isWebgpuDemoted()).toBe(false);
    });

    it('a hidden (background) indexing kill does NOT demote', () => {
        setDevice('ipad');
        recordActiveBackend('webgpu');
        expect(maybeDemoteOnCrash('crash-while-indexing-hidden')).toBe('none');
        expect(isWebgpuDemoted()).toBe(false);
    });

    it('a non-indexing crash verdict does NOT demote', () => {
        setDevice('ipad');
        recordActiveBackend('webgpu');
        expect(maybeDemoteOnCrash('evicted-while-hidden')).toBe('none');
        expect(isWebgpuDemoted()).toBe(false);
    });

    it('desktop is never demoted even with WebGPU active', () => {
        setDevice('desktop');
        recordActiveBackend('webgpu');
        expect(maybeDemoteOnCrash('crash-while-indexing-foreground')).toBe('none');
    });
});

// residentInt8Enabled keys off isMobilePlatform(), which now reads
// Platform.isMobile — so these pose as a device with setDevice(), exactly like
// the resolveDevice tests above.
describe('residentInt8Enabled — B2 resident-block memory gate', () => {
    it('mobile → a smaller budget than desktop, not off', () => {
        setDevice('iphone');
        expect(residentInt8Enabled(9_000, 768)).toBe(true);    // 7.0 MB, the owner's vault
        expect(residentInt8Enabled(21_620, 768)).toBe(true);
        expect(residentInt8Enabled(21_621, 768)).toBe(false);  // over 16 MB
        setDevice('desktop');
        expect(residentInt8Enabled(21_621, 768)).toBe(true);
    });

    it('desktop well under the byte budget → enabled', () => {
        setDevice('desktop');
        expect(residentInt8Enabled(1000, 384)).toBe(true); // 1000*392 ≈ 392 KB
    });

    it('desktop over the byte budget → disabled', () => {
        setDevice('desktop');
        const overBudget = Math.ceil(RESIDENT_INT8_MAX_BYTES / (384 + 8)) + 1;
        expect(residentInt8Enabled(overBudget, 384)).toBe(false);
    });

    it('budget tracks embDim: same row count flips with a larger model dim', () => {
        setDevice('desktop');
        const rows = 160_000;
        expect(residentInt8Enabled(rows, 384)).toBe(true);  // 160000*392 = 59.8 MiB ≤ 64
        expect(residentInt8Enabled(rows, 512)).toBe(false); // 160000*520 = 79.3 MiB > 64
    });

    it('budget boundary is inclusive (≤, not <)', () => {
        setDevice('desktop');
        const embDim = 8;
        const rows = RESIDENT_INT8_MAX_BYTES / (embDim + 8); // 64 MB / 16 = 4194304, exact
        expect(Number.isInteger(rows)).toBe(true);
        expect(residentInt8Enabled(rows, embDim)).toBe(true);
        expect(residentInt8Enabled(rows + 1, embDim)).toBe(false);
    });
});

describe('isUnexpectedGpuLoss', () => {
    it('a real device loss fails in-flight RPCs', () => {
        expect(isUnexpectedGpuLoss({ kind: 'webgpu-device-lost', reason: 'unknown' })).toBe(true);
    });

    it('our own destroy() (failed Seek-engine load on the way to WASM) does not', () => {
        expect(isUnexpectedGpuLoss({ kind: 'webgpu-device-lost', reason: 'destroyed' })).toBe(false);
    });

    it('other GPU events never do', () => {
        expect(isUnexpectedGpuLoss({ kind: 'webgpu-device-created' })).toBe(false);
        expect(isUnexpectedGpuLoss({ kind: 'webgpu-uncaptured-error' })).toBe(false);
    });
});

describe('embedRowBudget — rows per embed forward', () => {
    const engine = ACTIVE_MODEL_SPEC.engine;
    afterEach(() => { ACTIVE_MODEL_SPEC.engine = engine; });

    it('jina: 512 and one dispatch on every mobile device, 2048 and two on desktop', () => {
        ACTIVE_MODEL_SPEC.engine = 'jina';
        for (const d of ['iphone', 'ipad', 'android-phone', 'android-tablet'] as const) {
            setDevice(d);
            expect(embedRowBudget()).toBe(512);
            expect(embedPipelineDepth()).toBe(1);
        }
        setDevice('desktop');
        expect(embedRowBudget()).toBe(2048);
        expect(embedPipelineDepth()).toBe(2);
    });

    it('other engines keep 1024 and one dispatch everywhere (granite flushes reach 576 rows)', () => {
        for (const d of ['iphone', 'desktop'] as const) {
            setDevice(d);
            for (const eng of [undefined, 'eg2'] as const) {
                ACTIVE_MODEL_SPEC.engine = eng;
                expect(embedRowBudget()).toBe(1024);
                expect(embedPipelineDepth()).toBe(1);
            }
        }
    });

    it('sizes the engine in the iframe, and still does after a teardown', () => {
        ACTIVE_MODEL_SPEC.engine = 'jina';
        setDevice('iphone');
        const e = new LocalEmbedder();
        const rows = () => (e as unknown as { runner: { maxRows: number } }).runner.maxRows;
        expect(rows()).toBe(512);
        e.teardown();
        expect(rows()).toBe(512);
        expect(buildChildScript('https://example.com/cdn', 768, ACTIVE_MODEL_SPEC, rows())).toContain('const WGSL_MAX_ROWS = 512;');
    });
});
