// Off-main-thread stage-1 candidate generation. Bundled by esbuild to an IIFE string and started from a
// Blob URL by binary-scorer.ts. Holds the packed sign bits of one generation. Import only pure compute
// here (no DOM, no obsidian).
//
// Protocol (main to worker):
//   { type: 'load',  generation, packed: Uint8Array, n, bytesPerVec }
//   { type: 'score', queryId, generation, queryVec: Float32Array, topN, mask: Uint8Array|null }
// Worker to main:
//   { type: 'result', queryId, indices: number[] }
//   { type: 'stale',  queryId }   // this generation is not loaded; the caller falls back
import { binaryCandidates } from './binary';

// Minimal view of the worker global: the project compiles against the DOM lib, not WebWorker.
const ctx = self as unknown as {
    onmessage: ((e: MessageEvent) => void) | null;
    postMessage: (message: unknown) => void;
};

let packed: Uint8Array | null = null;
let loadedGen = -1;
let n = 0;
let bytesPerVec = 0;

// Union of the 'load' and 'score' fields.
interface WorkerInMsg {
    type: string;
    generation: number;
    // 'load'
    packed?: Uint8Array;
    n?: number;
    bytesPerVec?: number;
    // 'score'
    queryId?: number;
    queryVec?: Float32Array;
    topN?: number;
    mask?: Uint8Array | null;
}

ctx.onmessage = (e: MessageEvent) => {
    const msg = e.data as WorkerInMsg | undefined;
    if (!msg) return;
    if (msg.type === 'load') {
        packed = msg.packed as Uint8Array;
        loadedGen = msg.generation;
        n = msg.n as number;
        bytesPerVec = msg.bytesPerVec as number;
        return;
    }
    if (msg.type === 'score') {
        const queryId = msg.queryId as number;
        // Another generation's index would yield indices into a stale frame.
        if (!packed || loadedGen !== msg.generation) {
            ctx.postMessage({ type: 'stale', queryId });
            return;
        }
        const maskU8 = msg.mask as Uint8Array | null;
        const mask = maskU8 ? Array.from(maskU8, (b: number) => b === 1) : null;
        const indices = binaryCandidates(
            msg.queryVec as Float32Array, packed, n, bytesPerVec, msg.topN as number, mask,
        );
        ctx.postMessage({ type: 'result', queryId, indices });
    }
};
