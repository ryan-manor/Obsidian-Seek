// Bounded top-N index selection: a min-heap instead of a full-length sort, to avoid large short-lived
// allocations per keystroke (GC jank on mobile).
//
// Order is key descending, ties by ascending index, and callers depend on it: they union the indices into a
// Set whose iteration order seeds rank()'s stable-sort tie-break on equal scores. The order is total, so the
// result does not depend on scan order.

// True iff item a is LESS preferred than item b under (key desc, index asc):
// a lower key, or an equal key with a higher index.
function lessPreferred(ak: number, ai: number, bk: number, bi: number): boolean {
    return ak < bk || (ak === bk && ai > bi);
}

export function selectTopNIndices(
    len: number,
    n: number,
    keyOf: (i: number) => number,
    eligible?: ((i: number) => boolean) | null,
): number[] {
    if (n <= 0 || len <= 0) return [];

    // Bounded min-heap in parallel arrays. The root is the LEAST preferred kept item, so a new item is
    // admitted iff it beats the root.
    const heapIdx: number[] = [];
    const heapKey: number[] = [];

    const siftUp = (start: number): void => {
        let c = start;
        const ck = heapKey[c];
        const ci = heapIdx[c];
        while (c > 0) {
            const p = (c - 1) >> 1;
            if (lessPreferred(ck, ci, heapKey[p], heapIdx[p])) {
                heapKey[c] = heapKey[p];
                heapIdx[c] = heapIdx[p];
                c = p;
            } else break;
        }
        heapKey[c] = ck;
        heapIdx[c] = ci;
    };

    const siftDown = (start: number): void => {
        const size = heapIdx.length;
        let p = start;
        const pk = heapKey[p];
        const pi = heapIdx[p];
        for (;;) {
            let l = 2 * p + 1;
            if (l >= size) break;
            const r = l + 1;
            // Descend toward the less-preferred child.
            if (r < size && lessPreferred(heapKey[r], heapIdx[r], heapKey[l], heapIdx[l])) l = r;
            if (lessPreferred(heapKey[l], heapIdx[l], pk, pi)) {
                heapKey[p] = heapKey[l];
                heapIdx[p] = heapIdx[l];
                p = l;
            } else break;
        }
        heapKey[p] = pk;
        heapIdx[p] = pi;
    };

    for (let i = 0; i < len; i++) {
        if (eligible && !eligible(i)) continue;
        const k = keyOf(i);
        if (heapIdx.length < n) {
            heapIdx.push(i);
            heapKey.push(k);
            siftUp(heapIdx.length - 1);
        } else if (lessPreferred(heapKey[0], heapIdx[0], k, i)) {
            heapKey[0] = k;
            heapIdx[0] = i;
            siftDown(0);
        }
    }

    // Heap order to the canonical (key desc, index asc) order.
    heapIdx.sort((a, b) => {
        const d = keyOf(b) - keyOf(a);
        return d !== 0 ? d : a - b;
    });
    return heapIdx;
}

// selectTopNIndices for scores already in a Float64Array: same final order, without a closure call
// per row. `above` admits only scores strictly greater: 0 keeps the BM25 arm to real matches,
// -Infinity drops the recency arm's undated (NaN) rows. Without it every row is eligible.
export function topNOfScores(
    scores: Float64Array,
    n: number,
    mask?: ArrayLike<boolean> | null,
    above?: number,
): number[] {
    const len = scores.length;
    if (n <= 0 || len <= 0) return [];
    const cap = Math.min(n, len);
    const heapIdx = new Int32Array(cap);
    const heapKey = new Float64Array(cap);
    let size = 0;
    let i = 0;
    for (; i < len && size < cap; i++) {
        if (mask && !mask[i]) continue;
        const k = scores[i];
        if (above !== undefined && !(k > above)) continue;
        let c = size++;
        while (c > 0) {
            const p = (c - 1) >> 1;
            if (!lessPreferred(k, i, heapKey[p], heapIdx[p])) break;
            heapKey[c] = heapKey[p];
            heapIdx[c] = heapIdx[p];
            c = p;
        }
        heapKey[c] = k;
        heapIdx[c] = i;
    }
    for (; i < len; i++) {
        const k = scores[i];
        // Every kept index is lower than i, so an equal key never displaces the root: a strict compare is
        // the whole test, and it rejects nearly every row before the mask is read. NaN fails it too.
        if (!(heapKey[0] < k) || (mask && !mask[i])) continue;
        let p = 0;
        for (;;) {
            let l = 2 * p + 1;
            if (l >= cap) break;
            const r = l + 1;
            if (r < cap && lessPreferred(heapKey[r], heapIdx[r], heapKey[l], heapIdx[l])) l = r;
            if (!lessPreferred(heapKey[l], heapIdx[l], k, i)) break;
            heapKey[p] = heapKey[l];
            heapIdx[p] = heapIdx[l];
            p = l;
        }
        heapKey[p] = k;
        heapIdx[p] = i;
    }
    return Array.from(heapIdx.subarray(0, size)).sort((a, b) => {
        const d = scores[b] - scores[a];
        return d !== 0 ? d : a - b;
    });
}
