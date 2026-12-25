// Dense-channel experiments, all OFF by default. INDEX_EXP holds index-time switches: they change chunk
// boundaries or embedded text, so shipping one needs a CHUNKER_VERSION bump. DenseExp is the per-query
// override carried by ExperimentOverride.dense.

import type { Chunk } from './types';
import { splitPassages, type PassageSpec } from './para-chunks';
import { embedInput, type CountTokens } from './token-budget';

export const INDEX_EXP: {
    tokenBudget: number;          // enforceTokenBudget cap (512 = shipped)
    embedStyle: '' | 'nosuffix';   // what embedInput composes ('' = shipped)
    paraChunks: PassageSpec | false | null;   // other sizes than PARAGRAPH_PASSAGES (para-chunks.ts); false = whole sections
    smallNote: number;            // small-note.ts collapse floor, tokens (64 = shipped)
} = { tokenBudget: 512, embedStyle: '', paraChunks: null, smallNote: 64 };

// Child passages: extra vectors for sub-passages of a long chunk. The chunk stays the unit for BM25, display
// and rows; children only feed its dense score (MaxP). Sizes: PassageSpec (para-chunks.ts).
export type ChildSpec = PassageSpec;
export interface DenseExp {
    child?: ChildSpec;
    childMix?: number;            // dense = (1-m)*max(own, child) + m*own. 0 = pure max
    childOnly?: boolean;          // a chunk with children is scored by them alone (its own vector need not be stored)
    childBinary?: number;         // phone path: top-N children by sign bits, then int8 cosine for those N only
    childPenalty?: number;        // subtracted from a child's cosine before the max
    exactPool?: boolean;          // stage 1 = exhaustive int8 instead of sign bits
    binaryN?: number;             // stage-1 dense pool size
    noteMean?: number;            // blend each chunk's cosine toward its note's mean-vector cosine
    second?: number;              // best chunk of a note += second * (2nd-best cosine - its candidate-pool mean)
    prf?: { k: number; alpha: number; tau: number; maxBm25?: number; minTop1?: number };
}

export interface ChildIndex {
    key: string;
    n: number;
    parent: Int32Array;           // frame row of the chunk each child belongs to
    q: Int8Array; s: Float64Array;
    packed: Uint8Array;           // sign bits, same row order
}

// The passages a chunk's children are made of, [] when it is short enough.
export async function childParts(c: Chunk, count: CountTokens, spec: ChildSpec): Promise<Chunk[]> {
    const [whole] = await count([embedInput(c)]);
    return splitPassages(c, whole, count, spec);
}
