// Int8 scalar quantization (SQ8) for the stored rerank vectors: a quarter of the fp32 size, with a
// negligible relevance cost.
//
// The scale is per vector (max-abs), not a global [-1, 1]: components of unit vectors cluster well under
// 1.0, so a global scale would waste most of the range.
//
// Only the STORED doc vectors are int8. The query stays fp32.

export interface QuantVec {
    q: Int8Array;  // d components, each round(v_i / s), in [-127, 127]
    s: number;     // dequant scale: vᵢ ≈ qᵢ · s  (s = max|vᵢ| / 127)
}

// Could an embedder legitimately emit this vector? Engines return unit vectors, so a NaN/Inf component or an
// all-zero vector is a failed forward pass (seen as a GPU readback of zeros on iPhone). quantizeInt8 would
// store it as a vector that never matches, so callers must reject it BEFORE quantizing.
export function isUsableVector(vec: Float32Array): boolean {
    let sumSq = 0;
    for (let i = 0; i < vec.length; i++) sumSq += vec[i] * vec[i];
    return Number.isFinite(sumSq) && sumSq > 0;
}

// Quantize a unit-L2 fp32 vector to int8 plus a per-vector scale. Rounding v/s cannot exceed 127 by
// construction, so no clamp is needed.
export function quantizeInt8(vec: Float32Array): QuantVec {
    const dim = vec.length;
    let maxAbs = 0;
    for (let i = 0; i < dim; i++) {
        const a = vec[i] < 0 ? -vec[i] : vec[i];
        if (a > maxAbs) maxAbs = a;
    }
    const q = new Int8Array(dim);
    // All-zero vector: avoid dividing by zero. s = 0 dequantizes to 0.
    if (maxAbs === 0) return { q, s: 0 };
    const s = maxAbs / 127;
    const inv = 1 / s;
    for (let i = 0; i < dim; i++) {
        q[i] = Math.round(vec[i] * inv);
    }
    return { q, s };
}

// Back to fp32. The result is only approximately unit-L2, but the drift is too small to affect ranking, so
// don't pay for re-normalizing.
export function dequantizeInt8(q: Int8Array, s: number): Float32Array {
    const dim = q.length;
    const out = new Float32Array(dim);
    for (let i = 0; i < dim; i++) out[i] = q[i] * s;
    return out;
}

// Cosine of an fp32 query against int8 rows of one contiguous block, without dequantizing each row into its
// own array. `rows[i]` is a row number in `docs` (row r = docs[r*dim ...], scale scales[r]).
//
// Bit-identical to cosineScores(query, rows.map(dequantizeInt8)): Math.fround is the rounding that storing
// into a Float32Array did, and each row adds its products in dimension order. Rows are taken four at a
// time only so the CPU has four independent chains of additions to work on.
export function cosineInt8Rows(query: Float32Array, docs: Int8Array, scales: ArrayLike<number>, rows: ArrayLike<number>): Float64Array {
    const dim = query.length;
    const n = rows.length;
    const out = new Float64Array(n);
    let i = 0;
    for (; i + 4 <= n; i += 4) {
        const o0 = rows[i] * dim, o1 = rows[i + 1] * dim, o2 = rows[i + 2] * dim, o3 = rows[i + 3] * dim;
        const s0 = scales[rows[i]], s1 = scales[rows[i + 1]], s2 = scales[rows[i + 2]], s3 = scales[rows[i + 3]];
        let a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        for (let d = 0; d < dim; d++) {
            const x = query[d];
            a0 += x * Math.fround(docs[o0 + d] * s0);
            a1 += x * Math.fround(docs[o1 + d] * s1);
            a2 += x * Math.fround(docs[o2 + d] * s2);
            a3 += x * Math.fround(docs[o3 + d] * s3);
        }
        out[i] = a0; out[i + 1] = a1; out[i + 2] = a2; out[i + 3] = a3;
    }
    for (; i < n; i++) {
        const o = rows[i] * dim, s = scales[rows[i]];
        let a = 0;
        for (let d = 0; d < dim; d++) a += query[d] * Math.fround(docs[o + d] * s);
        out[i] = a;
    }
    // A row past the block reads undefined, i.e. NaN, which would break the ranker's sort.
    for (let k = 0; k < n; k++) if (rows[k] >= scales.length) out[k] = 0;
    return out;
}

// The same for rows read one by one from IndexedDB. A row that is missing or has another dimension scores 0;
// the caller has already marked it lexical-only.
export function cosineInt8Vecs(query: Float32Array, vecs: ReadonlyArray<QuantVec | null>): Float64Array {
    const dim = query.length;
    const out = new Float64Array(vecs.length);
    for (let i = 0; i < vecs.length; i++) {
        const v = vecs[i];
        if (!v || v.q.length !== dim) continue;
        const q = v.q, s = v.s;
        let a = 0;
        for (let d = 0; d < dim; d++) a += query[d] * Math.fround(q[d] * s);
        out[i] = a;
    }
    return out;
}
