// Token-table rows on demand, for the EG2 and Jina engines. The table is large (84 MB for EG2) and a
// forward needs only the rows of its own tokens, so it stays in browser storage, with a small LRU.
//
// Row record: [int4 values: hidden/2][block scales: nBlocks*4][zero points: nBlocks/2, only for the
// asymmetric export].
//
// Sources:
//   rangeSource  ranged reads of the model data file. No second copy on disk, but relies on the
//                platform keeping that Blob disk-backed.
//   idbSource    rows repacked once into IndexedDB. Costs a second copy on disk but depends only on
//                IndexedDB, which works on every platform.

const GAP = 16;        // rangeSource: merge reads of rows this close
const CHUNK = 32;      // idbSource: rows per IndexedDB record

export function rowLayout(emb) {
    const qB = emb.hidden / 2, nBlocks = emb.hidden / emb.blockSize;
    const sB = nBlocks * 4, zB = emb.hasZp ? nBlocks / 2 : 0;
    return { qB, sB, zB, rec: qB + sB + zB };
}

export class TokenTable {
    // emb: the lazy descriptor from loadEG2Weights(..., { lazyTable: true }).
    constructor(emb, source, { cacheRows = 8192 } = {}) {
        this.emb = emb; this.layout = rowLayout(emb);
        this.source = source; this.cacheRows = cacheRows;
        this.lru = new Map();           // id -> record; Map order is recency
        this.stats = { hits: 0, misses: 0, fetchMs: 0, batches: 0 };
    }

    get residentBytes() { return this.lru.size * this.layout.rec; }

    // seqs: token-id arrays. Returns a table with just this batch's rows, and the sequences
    // re-indexed into it, so the gatherEmbeddings functions run unchanged.
    async batch(seqs) {
        const { qB, sB, zB } = this.layout, { lru, stats } = this;
        const local = new Map(), missing = [];
        for (const ids of seqs) for (const id of ids) {
            if (local.has(id)) continue;
            local.set(id, local.size);
            const r = lru.get(id);
            if (r) { lru.delete(id); lru.set(id, r); stats.hits++; } else missing.push(id);
        }
        if (missing.length) {
            missing.sort((a, b) => a - b);
            const t = performance.now();
            const recs = await this.source.readRows(missing);
            stats.fetchMs += performance.now() - t; stats.misses += missing.length;
            missing.forEach((id, i) => lru.set(id, recs[i]));
        }
        stats.batches++;
        const n = local.size;
        const q = new Uint8Array(n * qB), scales = new Uint8Array(n * sB), zp = zB ? new Uint8Array(n * zB) : null;
        for (const [id, i] of local) {
            const r = lru.get(id);
            q.set(r.subarray(0, qB), i * qB);
            scales.set(r.subarray(qB, qB + sB), i * sB);
            if (zp) zp.set(r.subarray(qB + sB), i * zB);
        }
        while (lru.size > this.cacheRows) lru.delete(lru.keys().next().value);
        const { signed, hidden, blockSize } = this.emb;
        return { emb: { q, scales, zp, signed, hidden, blockSize }, seqs: seqs.map((ids) => ids.map((id) => local.get(id))) };
    }
}

// read(offset, length) -> Promise<Uint8Array> over the model's external data file.
export function rangeSource(emb, read) {
    const L = rowLayout(emb);
    const parts = [[emb.ext.q, L.qB, 0], [emb.ext.scales, L.sB, L.qB]];
    if (L.zB) parts.push([emb.ext.zp, L.zB, L.qB + L.sB]);
    return {
        kind: 'range',
        async readRows(ids) {        // ids sorted, unique
            const recs = ids.map(() => new Uint8Array(L.rec)), jobs = [];
            for (let i = 0; i < ids.length;) {
                let j = i + 1;
                while (j < ids.length && ids[j] - ids[j - 1] <= GAP) j++;
                const a = i, b = j, base = ids[a];
                for (const [ext, w, off] of parts) jobs.push(read(ext.offset + base * w, (ids[b - 1] - base + 1) * w).then((buf) => {
                    for (let k = a; k < b; k++) recs[k].set(buf.subarray((ids[k] - base) * w, (ids[k] - base + 1) * w), off);
                }));
                i = j;
            }
            await Promise.all(jobs);
            return recs;
        },
    };
}

const idbReq = (r) => new Promise((res, rej) => { r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error); });
const idbDone = (tx) => new Promise((res, rej) => { tx.oncomplete = () => res(); tx.onerror = tx.onabort = () => rej(tx.error); });

// key: the content id of the model files (model-fingerprint.js), never url or size: a re-export keeps
// both, and a stale table under new weights is wrong without failing. It also names the database,
// because every vault and Seek build shares IndexedDB, and refilling one in place could mix two
// models' rows. An old database is left behind: another build may still use it.
// read is only used for the one-time build.
export const tokenTableDbName = (key) => 'seek-token-table:' + key;
export async function idbSource(emb, { key, read }) {
    if (!key) throw new Error('idbSource needs a content key');
    const name = tokenTableDbName(key);
    const L = rowLayout(emb);
    const open = indexedDB.open(name, 1);
    open.onupgradeneeded = () => { open.result.createObjectStore('chunks'); open.result.createObjectStore('meta'); };
    const db = await idbReq(open);
    const meta = await idbReq(db.transaction('meta').objectStore('meta').get('key'));
    let built = false;
    if (meta !== key) {
        const clear = db.transaction(['chunks', 'meta'], 'readwrite');
        clear.objectStore('chunks').clear(); clear.objectStore('meta').clear();
        await idbDone(clear);
        const SLAB = 4096;       // rows per read
        for (let r0 = 0; r0 < emb.vocab; r0 += SLAB) {
            const n = Math.min(SLAB, emb.vocab - r0);
            const [q, s, z] = await Promise.all([
                read(emb.ext.q.offset + r0 * L.qB, n * L.qB), read(emb.ext.scales.offset + r0 * L.sB, n * L.sB),
                L.zB ? read(emb.ext.zp.offset + r0 * L.zB, n * L.zB) : null]);
            const tx = db.transaction('chunks', 'readwrite'), st = tx.objectStore('chunks');
            for (let c = 0; c < n; c += CHUNK) {
                const m = Math.min(CHUNK, n - c), buf = new Uint8Array(m * L.rec);
                for (let i = 0; i < m; i++) {
                    const r = c + i, o = i * L.rec;
                    buf.set(q.subarray(r * L.qB, (r + 1) * L.qB), o);
                    buf.set(s.subarray(r * L.sB, (r + 1) * L.sB), o + L.qB);
                    if (z) buf.set(z.subarray(r * L.zB, (r + 1) * L.zB), o + L.qB + L.sB);
                }
                st.put(buf, (r0 + c) / CHUNK);
            }
            await idbDone(tx);
        }
        const tx = db.transaction('meta', 'readwrite');
        tx.objectStore('meta').put(key, 'key');
        await idbDone(tx);
        built = true;
    }
    return {
        kind: 'idb', built,
        async readRows(ids) {        // ids sorted, unique
            const st = db.transaction('chunks').objectStore('chunks');
            const recs = new Array(ids.length), jobs = [];
            for (let i = 0; i < ids.length;) {
                const c = Math.floor(ids[i] / CHUNK);
                let j = i + 1;
                while (j < ids.length && Math.floor(ids[j] / CHUNK) === c) j++;
                const a = i, b = j;
                jobs.push(idbReq(st.get(c)).then((buf) => {
                    if (!buf) throw new Error('token table chunk ' + c + ' missing');
                    for (let k = a; k < b; k++) { const o = (ids[k] - c * CHUNK) * L.rec; recs[k] = buf.slice(o, o + L.rec); }
                }));
                i = j;
            }
            await Promise.all(jobs);
            return recs;
        },
    };
}
