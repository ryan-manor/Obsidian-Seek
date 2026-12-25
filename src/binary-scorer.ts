// Main-thread client for the off-thread stage-1 binary scorer (binary-worker.ts). It keeps the O(corpus)
// scan off the renderer thread so typing stays smooth, and lets BM25 and recency run meanwhile.
//
// Any failure (no worker, creation or message error, timeout, stale generation) resolves to null, and
// the caller runs the same binaryCandidates() synchronously, so results are identical either way.
//
// Disabled on mobile: a second JS context plus a copy of the packed index would eat into the iPhone
// WebContent memory budget, which has no headroom, and the scan is cheap there.
import { isMobilePlatform } from './platform';
import { binaryCandidates } from './binary';

// Bundled worker source, injected by esbuild. Empty under vitest/tsc, which leaves the worker disabled.
declare const __BINARY_WORKER_SRC__: string;
const WORKER_SRC: string =
    typeof __BINARY_WORKER_SRC__ !== 'undefined' ? __BINARY_WORKER_SRC__ : '';

// The scan takes milliseconds, so this fires only when the worker hangs.
const WORKER_TIMEOUT_MS = 1000;

// Worker reply (binary-worker.ts): 'result' carries indices, 'stale' only the queryId.
interface WorkerReply {
    type?: string;
    queryId?: number;
    indices?: number[];
}

export class BinaryScorerWorker {
    private worker: Worker | null = null;
    private dead = false;
    private loadedGen = -1;
    private seq = 0;
    private pending = new Map<number, (idx: number[] | null) => void>();

    constructor() {
        const disabled = isMobilePlatform() ? 'mobile'
            : !WORKER_SRC ? 'no-src(dev/test)'
            : typeof Worker === 'undefined' ? 'no-Worker'
            : null;
        if (disabled) {
            this.dead = true;
            return;
        }
        try {
            const url = URL.createObjectURL(new Blob([WORKER_SRC], { type: 'application/javascript' }));
            this.worker = new Worker(url);
            URL.revokeObjectURL(url);
            this.worker.onmessage = (e: MessageEvent) => this.onMessage(e.data as WorkerReply);
            this.worker.onerror = () => this.kill();
            this.worker.onmessageerror = () => this.kill();
        } catch {
            // For example a renderer CSP that blocks blob: workers.
            this.kill();
        }
    }

    get enabled(): boolean { return !this.dead && !!this.worker; }

    private onMessage(msg: WorkerReply): void {
        if (!msg || typeof msg.queryId !== 'number') return;
        const resolve = this.pending.get(msg.queryId);
        if (!resolve) return;
        this.pending.delete(msg.queryId);
        resolve(msg.type === 'result' && Array.isArray(msg.indices) ? msg.indices : null);
    }

    private kill(): void {
        this.dead = true;
        try { this.worker?.terminate(); } catch { /* ignore */ }
        this.worker = null;
        for (const r of this.pending.values()) r(null);
        this.pending.clear();
    }

    // One query's candidate indices, or null on any failure. NEVER rejects.
    score(
        generation: number, queryVec: Float32Array, packed: Uint8Array,
        n: number, bytesPerVec: number, topN: number, mask: boolean[] | null,
    ): Promise<number[] | null> {
        if (this.dead || !this.worker) return Promise.resolve(null);
        try {
            if (this.loadedGen !== generation) {
                // COPY, don't transfer: the main thread keeps `packed` for the synchronous fallback.
                this.worker.postMessage({ type: 'load', generation, packed, n, bytesPerVec });
                this.loadedGen = generation;
            }
            const queryId = ++this.seq;
            const maskU8 = mask ? Uint8Array.from(mask, b => (b ? 1 : 0)) : null;
            const p = new Promise<number[] | null>(resolve => {
                this.pending.set(queryId, resolve);
                window.setTimeout(() => {
                    if (this.pending.delete(queryId)) resolve(null);
                }, WORKER_TIMEOUT_MS);
            });
            // queryVec is COPIED (do NOT transfer it: it is the embedder's cached vector, reused
            // across queries). maskU8 was just built, so transfer it.
            this.worker.postMessage(
                { type: 'score', queryId, generation, queryVec, topN, mask: maskU8 },
                maskU8 ? [maskU8.buffer] : [],
            );
            return p;
        } catch {
            this.kill();
            return Promise.resolve(null);
        }
    }

    dispose(): void { this.kill(); }
}

// Stage-1 candidates via the worker when available, else synchronously. The result is the same.
export function binaryCandidatesAsync(
    worker: BinaryScorerWorker | null,
    generation: number, queryVec: Float32Array, packed: Uint8Array,
    n: number, bytesPerVec: number, topN: number, mask: boolean[] | null,
): Promise<number[]> {
    const sync = (): number[] => binaryCandidates(queryVec, packed, n, bytesPerVec, topN, mask);
    if (!worker || !worker.enabled) return Promise.resolve(sync());
    return worker.score(generation, queryVec, packed, n, bytesPerVec, topN, mask)
        .then(idx => idx ?? sync());
}
