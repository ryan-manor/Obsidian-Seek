// Sign-bit binary index and asymmetric scoring for stage-1 candidate generation.
//
//   - One bit per dim, set when the dim is >= 0: about 32x smaller than fp32. The bits come from the
//     stored int8 row (signBitsFromInt8).
//   - A query scores as float_query . sign(doc_vec): full-precision query, 1-bit docs. The top N are the
//     dense arm of the stage-1 union (search.ts); stage 2 reranks the union by exact int8 cosine.
//   - The arm ALONE misses some of what exact dense search finds. The BM25 and recency arms cover that,
//     so a larger N gains nothing. Exposed: a note only dense search can find. Re-measure recall after an
//     embedder swap, since it depends on the model.
//   - DO NOT binarize the query side too: that form underperformed.
//
// Works only because the chunk vectors are unit-L2. The sign vector is not unit-norm, so scores rank docs
// within one query and are not comparable across queries.

import { topNOfScores } from './select';

// Pack a fp32 vector to sign bits, LSB-first: bit i of byte b is dim b*8+i, the order scoreAsymmetric reads.
// Non-negative maps to 1. NOT for stored chunks: those use signBitsFromInt8.
export function packSignBits(vec: Float32Array): Uint8Array {
    const dim = vec.length;
    const bytes = (dim + 7) >> 3;
    const out = new Uint8Array(bytes);
    for (let i = 0; i < dim; i++) {
        if (vec[i] >= 0) out[i >> 3] |= 1 << (i & 7);
    }
    return out;
}

// The stored sign bits of a chunk, from its int8 row. Every write site uses this: the
// device that embeds and a device that hydrates from the sidecar (which carries only the
// int8 row) then hold the same stage-1 bits. It differs from packSignBits on the fp32
// vector only where a small negative component rounded to 0, which reads as positive here.
export function signBitsFromInt8(q: Int8Array): Uint8Array {
    const out = new Uint8Array((q.length + 7) >> 3);
    for (let i = 0; i < q.length; i++) {
        if (q[i] >= 0) out[i >> 3] |= 1 << (i & 7);
    }
    return out;
}

// Concatenate per-chunk packed buffers into one contiguous buffer, which keeps the score loop
// cache-friendly.
export function concatPacked(packed: Uint8Array[], bytesPerVec: number): Uint8Array {
    const n = packed.length;
    const out = new Uint8Array(n * bytesPerVec);
    for (let i = 0; i < n; i++) {
        if (packed[i].length !== bytesPerVec) {
            throw new Error(`packed[${i}] is ${packed[i].length} bytes, expected ${bytesPerVec}`);
        }
        out.set(packed[i], i * bytesPerVec);
    }
    return out;
}

// Float-query, binary-doc dot product across N docs. With s[i] in {-1, +1}:
//   score = sum q[i]*s[i] = 2 * (sum of q[i] where s[i] = +1) - sum q[i]
// so each doc needs only `pos`, the sum of q over its set bits.
//
// The query is constant across docs, so build a table once per query: T[b*256 + v] = the sum of q[b*8+k]
// over the bits k set in byte value v. `pos` is then one branchless lookup per byte. A per-bit branchy
// loop is several times slower (mispredicts, and V8 won't vectorize it).
//
// `packed` comes from concatPacked, length n*bytesPerVec, with bytesPerVec = ceil(query.length / 8).
export function scoreAsymmetric(
    query: Float32Array,
    packed: Uint8Array,
    n: number,
    bytesPerVec: number,
): Float64Array {
    const dim = query.length;
    if (bytesPerVec !== (dim + 7) >> 3) {
        throw new Error(`bytesPerVec ${bytesPerVec} doesn't match query dim ${dim}`);
    }
    if (packed.length !== n * bytesPerVec) {
        throw new Error(`packed length ${packed.length} ≠ n*bytesPerVec ${n * bytesPerVec}`);
    }

    let sumQ = 0;
    for (let i = 0; i < dim; i++) sumQ += query[i];

    // For value v, clear its lowest set bit to reach an already-filled entry and add that bit's weight.
    // Dims past `dim` in the last partial byte contribute 0.
    const T = new Float64Array(bytesPerVec << 8);
    for (let b = 0; b < bytesPerVec; b++) {
        const base = b << 8;
        const qOff = b << 3;
        for (let v = 1; v < 256; v++) {
            const low = v & -v;                    // isolate lowest set bit
            const d = qOff + (31 - Math.clz32(low)); // dim index for that bit
            const w = d < dim ? query[d] : 0;
            T[base + v] = T[base + (v & (v - 1))] + w;
        }
    }

    // Four rows at a time. Each row still adds its own lookups in byte order, so every score is the same
    // double as the one-row loop below; the CPU just no longer waits on a single chain of additions.
    const scores = new Float64Array(n);
    let i = 0;
    for (; i + 4 <= n; i += 4) {
        let o0 = i * bytesPerVec, o1 = o0 + bytesPerVec, o2 = o1 + bytesPerVec, o3 = o2 + bytesPerVec;
        let p0 = 0, p1 = 0, p2 = 0, p3 = 0;
        for (let base = 0; base < T.length; base += 256) {
            p0 += T[base + packed[o0++]];
            p1 += T[base + packed[o1++]];
            p2 += T[base + packed[o2++]];
            p3 += T[base + packed[o3++]];
        }
        scores[i] = 2 * p0 - sumQ;
        scores[i + 1] = 2 * p1 - sumQ;
        scores[i + 2] = 2 * p2 - sumQ;
        scores[i + 3] = 2 * p3 - sumQ;
    }
    for (; i < n; i++) {
        const off = i * bytesPerVec;
        let pos = 0;
        for (let b = 0; b < bytesPerVec; b++) {
            pos += T[(b << 8) + packed[off + b]];
        }
        scores[i] = 2 * pos - sumQ;
    }
    return scores;
}

// Reference implementation, used only as the parity oracle in binary.test.ts. Do not optimize it: its value
// is being an obviously correct, independent version.
export function scoreAsymmetricBranchy(
    query: Float32Array,
    packed: Uint8Array,
    n: number,
    bytesPerVec: number,
): Float64Array {
    const dim = query.length;
    let sumQ = 0;
    for (let i = 0; i < dim; i++) sumQ += query[i];

    const scores = new Float64Array(n);
    for (let i = 0; i < n; i++) {
        const off = i * bytesPerVec;
        let pos = 0;
        for (let b = 0; b < bytesPerVec; b++) {
            const byte = packed[off + b];
            if (byte === 0) continue; // skip all-negative dim blocks
            const qOff = b * 8;
            if (byte & 0x01) pos += query[qOff];
            if (byte & 0x02) pos += query[qOff + 1];
            if (byte & 0x04) pos += query[qOff + 2];
            if (byte & 0x08) pos += query[qOff + 3];
            if (byte & 0x10) pos += query[qOff + 4];
            if (byte & 0x20) pos += query[qOff + 5];
            if (byte & 0x40) pos += query[qOff + 6];
            if (byte & 0x80) pos += query[qOff + 7];
        }
        scores[i] = 2 * pos - sumQ;
    }
    return scores;
}

// Top-N indices by score, descending, ties by ascending index. `mask` limits which indices are eligible:
// inline filters apply here, so the index still scores the full corpus.
export function topNIndices(scores: Float64Array, n: number, mask?: boolean[] | null): number[] {
    return topNOfScores(scores, n, mask);
}

// Stage-1 candidate generation in one call. The main-thread path and binary-worker.ts must both use this
// function, so the worker and the synchronous fallback cannot diverge.
export function binaryCandidates(
    queryVec: Float32Array,
    packed: Uint8Array,
    n: number,
    bytesPerVec: number,
    topN: number,
    mask: boolean[] | null,
): number[] {
    return topNIndices(scoreAsymmetric(queryVec, packed, n, bytesPerVec), topN, mask);
}
