// Stage-1 candidate-pool caps. The union of the three arms (binary, BM25, recency) is what stage 2
// reranks exactly. When the int8 block is not in memory (mobile) it is also one IndexedDB read per
// member (search.ts getQuantByIds), which is the cost the ceilings protect.
//
// A fixed cap covers a shrinking share of a growing corpus, so the recall arms grow with sqrt(N)
// above POOL_ANCHOR_N. Raising a cap barely affects the binary scan, which reads every vector anyway.
//   FLOORS    enough at the anchor size. BM25 recovers relevant chunks the dense arm can't reach.
//   CEILINGS  binary recall saturates at about 800 for granite; BM25 keeps the same 4x ratio.
//   RECENCY   not scaled: it only has to keep the newest notes reachable.

export const POOL_ANCHOR_N = 5000;

export const POOL_FLOORS = { binary: 200, bm25: 100, recency: 50 } as const;
export const POOL_CEILINGS = { binary: 800, bm25: 400 } as const;

export interface PoolCaps {
    binary: number;
    bm25: number;
    recency: number;
}

// floor * sqrt(N / anchor), clamped to [floor, ceil]. At or below the anchor it is the floor.
export function scaledCap(floor: number, ceil: number, liveN: number, anchor: number = POOL_ANCHOR_N): number {
    if (liveN <= anchor) return floor;
    const scaled = Math.round(floor * Math.sqrt(liveN / anchor));
    return Math.min(ceil, Math.max(floor, scaled));
}

// `liveN` = live chunks, tombstones excluded.
export function poolCaps(liveN: number): PoolCaps {
    return {
        binary: scaledCap(POOL_FLOORS.binary, POOL_CEILINGS.binary, liveN),
        bm25: scaledCap(POOL_FLOORS.bm25, POOL_CEILINGS.bm25, liveN),
        recency: POOL_FLOORS.recency,
    };
}
