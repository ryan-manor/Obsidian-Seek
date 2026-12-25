// Compact snapshot of a MiniSearch index (bm25.ts), for persistence. MiniSearch's own JSON must be
// parsed and rebuilt into a small Map per term and field before the first query, the largest single
// cold-start cost. Here the postings are flat typed arrays, and loading builds only the radix tree; each
// term's postings become Maps when first touched (PackedPostings).
//
// Exactness: the tree keeps its live Map order, so prefix and fuzzy derivation visit terms in the same
// order as before the save. Postings come back in ascending field and short id, as
// MiniSearch.loadJSON produces. bm25-codec.test.ts pins score identity.
//
// Reads MiniSearch 7.2.0 private fields. If their shape changes, encodeMini returns null: nothing is
// persisted and the next start refits.

type FieldPostings = Map<number, Map<number, number>>;
type IdArray = Uint16Array | Uint32Array;

// Bump when the layout below changes: decodeInto refuses a record with another number.
export const BM25_CODEC_VERSION = 1;

export interface PackedBm25 {
    codec: number;
    documentCount: number;
    nextId: number;
    dirtCount: number;
    fieldIds: Record<string, number>;
    avgFieldLength: number[];
    // In _documentIds order. docIds = chunk ids joined by '\n'.
    docIds: string;
    docSid: Uint32Array;
    // [doc][field]; NO_LENGTH = field absent from that doc.
    fieldLength: Uint32Array;
    // Radix tree, pre-order: `fanout` = entries per node, `labels` = every edge label joined by
    // '\n'. An empty label is a leaf: the next term's postings.
    labels: string;
    fanout: Uint32Array;
    // Term t owns groups [termGroup[t], termGroup[t+1]). Group g is one field's postings: entries
    // [groupStart[g], groupStart[g+1]) of sid/tf.
    termGroup: Uint32Array;
    groupField: Uint8Array;
    groupStart: Uint32Array;
    sid: IdArray;
    tf: IdArray;
    // BM25F token lengths of live docs: [field][short id], nextId per field. Derivable, but that
    // would touch every posting.
    tokenLength: Uint32Array;
}

const NO_LENGTH = 0xffffffff;
const LEAF = '';   // MiniSearch SearchableMap's leaf key

type Arrays = Pick<PackedBm25, 'termGroup' | 'groupField' | 'groupStart' | 'sid' | 'tf'>;

// One term's postings as Map<fieldId, Map<shortId, tf>>, decoded on first use.
export class PackedPostings implements Map<number, Map<number, number>> {
    private map: FieldPostings | null = null;
    constructor(private src: Arrays | null, private term: number) {}

    get packed(): { src: Arrays; term: number } | null {
        return this.src ? { src: this.src, term: this.term } : null;
    }

    private open(): FieldPostings {
        if (this.map) return this.map;
        const m: FieldPostings = new Map();
        const { termGroup, groupField, groupStart, sid, tf } = this.src!;
        for (let g = termGroup[this.term]; g < termGroup[this.term + 1]; g++) {
            const docs = new Map<number, number>();
            for (let p = groupStart[g]; p < groupStart[g + 1]; p++) docs.set(sid[p], tf[p]);
            m.set(groupField[g], docs);
        }
        this.src = null;   // from here on the Map is the truth: it may be mutated
        return this.map = m;
    }

    get size(): number { return this.open().size; }
    get(k: number): Map<number, number> | undefined { return this.open().get(k); }
    has(k: number): boolean { return this.open().has(k); }
    set(k: number, v: Map<number, number>): this { this.open().set(k, v); return this; }
    delete(k: number): boolean { return this.open().delete(k); }
    clear(): void { this.open().clear(); }
    forEach(fn: (v: Map<number, number>, k: number, m: Map<number, Map<number, number>>) => void): void {
        this.open().forEach((v, k) => fn(v, k, this));
    }
    entries(): ReturnType<FieldPostings['entries']> { return this.open().entries(); }
    keys(): ReturnType<FieldPostings['keys']> { return this.open().keys(); }
    values(): ReturnType<FieldPostings['values']> { return this.open().values(); }
    [Symbol.iterator](): ReturnType<FieldPostings['entries']> { return this.open().entries(); }
    get [Symbol.toStringTag](): string { return 'PackedPostings'; }
}

type TreeNode = Map<string, unknown>;

// The private MiniSearch fields the codec reads and writes.
export interface MiniState {
    _documentCount: number;
    _nextId: number;
    _dirtCount: number;
    _documentIds: Map<number, string>;
    _idToShortId: Map<string, number>;
    _fieldIds: Record<string, number>;
    _fieldLength: Map<number, number[]>;
    _avgFieldLength: number[];
    _index: { _tree: TreeNode; _size: number | undefined };
}

function miniState(mini: unknown): MiniState | null {
    const m = mini as Partial<MiniState> | null;
    if (!m || typeof m._documentCount !== 'number' || typeof m._nextId !== 'number' || typeof m._dirtCount !== 'number'
        || !(m._documentIds instanceof Map) || !(m._idToShortId instanceof Map) || !(m._fieldLength instanceof Map)
        || !Array.isArray(m._avgFieldLength) || !m._fieldIds || !m._index || !(m._index._tree instanceof Map)) return null;
    return m as MiniState;
}

class Grow {
    a = new Uint32Array(1 << 16);
    n = 0;
    reserve(k: number): void {
        if (this.n + k <= this.a.length) return;
        const b = new Uint32Array(Math.max(this.n + k, this.a.length * 2));
        b.set(this.a.subarray(0, this.n));
        this.a = b;
    }
    push(x: number): void { this.reserve(1); this.a[this.n++] = x; }
    append(src: IdArray, from: number, to: number): void {
        this.reserve(to - from);
        this.a.set(src.subarray(from, to), this.n);
        this.n += to - from;
    }
    done(): Uint32Array { return this.a.slice(0, this.n); }
    // Short ids and tf nearly always fit 16 bits.
    narrow(): IdArray {
        for (let i = 0; i < this.n; i++) if (this.a[i] > 0xffff) return this.done();
        return Uint16Array.from(this.a.subarray(0, this.n));
    }
}

export function encodeMini(mini: unknown): PackedBm25 | null {
    const m = miniState(mini);
    if (!m) return null;
    const nf = Object.keys(m._fieldIds).length;
    const cap = m._nextId;

    const docSid = new Uint32Array(m._documentIds.size);
    const ids: string[] = [];
    const fieldLength = new Uint32Array(docSid.length * nf).fill(NO_LENGTH);
    const alive = new Uint8Array(cap);
    for (const [sid, id] of m._documentIds) {
        const row = ids.length;
        docSid[row] = sid;
        ids.push(id);
        alive[sid] = 1;
        // forEach skips holes, which stay NO_LENGTH.
        m._fieldLength.get(sid)?.forEach((len, f) => { if (f < nf) fieldLength[row * nf + f] = len; });
    }
    if (ids.some(id => id.includes('\n'))) return null;

    const labels: string[] = [];
    const fanout = new Grow(), termGroup = new Grow(), groupStart = new Grow(), sids = new Grow(), tfs = new Grow();
    const groupField: number[] = [];
    const tokenLength = new Uint32Array(nf * cap);
    let ok = true;

    const addTerm = (value: unknown): void => {
        termGroup.push(groupField.length);
        const packed = value instanceof PackedPostings ? value.packed : null;
        if (packed) {
            // Never opened: copy the ranges without building the Maps.
            const s = packed.src;
            for (let g = s.termGroup[packed.term]; g < s.termGroup[packed.term + 1]; g++) {
                const from = s.groupStart[g], to = s.groupStart[g + 1], f = s.groupField[g];
                groupField.push(f);
                groupStart.push(sids.n);
                sids.append(s.sid, from, to);
                tfs.append(s.tf, from, to);
                for (let p = from; p < to; p++) if (alive[s.sid[p]] === 1) tokenLength[f * cap + s.sid[p]] += s.tf[p];
            }
            return;
        }
        for (const [f, docs] of [...(value as FieldPostings)].sort((a, b) => a[0] - b[0])) {
            groupField.push(f);
            groupStart.push(sids.n);
            let prev = -1, sorted = true;
            for (const sid of docs.keys()) { if (sid < prev) { sorted = false; break; } prev = sid; }
            for (const [sid, tf] of sorted ? docs : [...docs].sort((a, b) => a[0] - b[0])) {
                sids.push(sid);
                tfs.push(tf);
                if (alive[sid] === 1) tokenLength[f * cap + sid] += tf;
            }
        }
    };
    const walk = (node: TreeNode): void => {
        fanout.push(node.size);
        for (const [label, child] of node) {
            labels.push(label);
            if (label === LEAF) { addTerm(child); continue; }
            if (label.includes('\n') || !(child instanceof Map)) { ok = false; return; }
            walk(child as TreeNode);
        }
    };
    walk(m._index._tree);
    if (!ok) return null;
    termGroup.push(groupField.length);
    groupStart.push(sids.n);

    return {
        codec: BM25_CODEC_VERSION,
        documentCount: m._documentCount, nextId: cap, dirtCount: m._dirtCount,
        fieldIds: { ...m._fieldIds }, avgFieldLength: [...m._avgFieldLength],
        docIds: ids.join('\n'), docSid, fieldLength,
        labels: labels.join('\n'), fanout: fanout.done(),
        termGroup: termGroup.done(), groupField: Uint8Array.from(groupField), groupStart: groupStart.done(),
        sid: sids.narrow(), tf: tfs.narrow(), tokenLength,
    };
}

// Load `p` into a new MiniSearch built with the same options as the saved one. Throws on an
// inconsistent record; the caller refits.
export function decodeInto(mini: unknown, p: PackedBm25): void {
    const m = miniState(mini);
    if (!m) throw new Error('MiniSearch internals changed');
    if (p.codec !== BM25_CODEC_VERSION) throw new Error(`bm25 codec ${p.codec}`);
    const nf = Object.keys(p.fieldIds).length;
    const terms = p.termGroup.length - 1;
    if (p.docSid.length * nf !== p.fieldLength.length || p.sid.length !== p.tf.length
        || p.groupStart.length !== p.groupField.length + 1 || p.groupStart[p.groupField.length] !== p.sid.length
        || p.termGroup[terms] !== p.groupField.length || p.tokenLength.length !== nf * p.nextId) {
        throw new Error('bm25 snapshot is inconsistent');
    }

    const ids = p.docSid.length ? p.docIds.split('\n') : [];
    if (ids.length !== p.docSid.length) throw new Error('bm25 snapshot is inconsistent');
    const documentIds = new Map<number, string>(), idToShortId = new Map<string, number>(), lengths = new Map<number, number[]>();
    for (let r = 0; r < ids.length; r++) {
        const sid = p.docSid[r];
        documentIds.set(sid, ids[r]);
        idToShortId.set(ids[r], sid);
        const L: number[] = [];
        for (let f = 0; f < nf; f++) { const x = p.fieldLength[r * nf + f]; if (x !== NO_LENGTH) L[f] = x; }
        lengths.set(sid, L);
    }

    const labels = p.labels.split('\n');
    let node = 0, edge = 0, term = 0;
    const build = (): TreeNode => {
        const out: TreeNode = new Map();
        for (let k = p.fanout[node++]; k > 0; k--) {
            const label = labels[edge++];
            if (label === undefined) throw new Error('bm25 snapshot is inconsistent');
            out.set(label, label === LEAF ? new PackedPostings(p, term++) : build());
        }
        return out;
    };
    const tree = p.fanout.length ? build() : new Map<string, unknown>();
    if (term !== terms || node !== p.fanout.length) throw new Error('bm25 snapshot is inconsistent');

    m._documentCount = p.documentCount;
    m._nextId = p.nextId;
    m._dirtCount = p.dirtCount;
    m._documentIds = documentIds;
    m._idToShortId = idToShortId;
    m._fieldIds = { ...p.fieldIds };
    m._fieldLength = lengths;
    m._avgFieldLength = [...p.avgFieldLength];
    m._index._tree = tree;
    m._index._size = undefined;
}

// ---- one-buffer form, for the synced .gz (search.ts emitCrossDeviceBm25) ----
// [u32 header length][header JSON][padding to 4][arrays, each padded to 4], little-endian.
const ARRAYS = ['docSid', 'fieldLength', 'fanout', 'termGroup', 'groupField', 'groupStart', 'sid', 'tf', 'tokenLength'] as const;
const KINDS = { Uint8Array, Uint16Array, Uint32Array } as const;
const pad4 = (n: number): number => (n + 3) & ~3;

export function packedToBytes(p: PackedBm25, extra: Record<string, unknown>): Uint8Array {
    const { docSid, fieldLength, fanout, termGroup, groupField, groupStart, sid, tf, tokenLength, ...scalars } = p;
    const arrays = { docSid, fieldLength, fanout, termGroup, groupField, groupStart, sid, tf, tokenLength };
    const head = new TextEncoder().encode(JSON.stringify({
        ...extra, scalars,
        arrays: ARRAYS.map(k => [arrays[k].constructor.name === 'Uint8Array' ? 'Uint8Array' : arrays[k].BYTES_PER_ELEMENT === 2 ? 'Uint16Array' : 'Uint32Array', arrays[k].length]),
    }));
    let size = 4 + pad4(head.length);
    for (const k of ARRAYS) size += pad4(arrays[k].byteLength);
    const out = new Uint8Array(size);
    new DataView(out.buffer).setUint32(0, head.length, true);
    out.set(head, 4);
    let off = 4 + pad4(head.length);
    for (const k of ARRAYS) {
        const a = arrays[k];
        out.set(new Uint8Array(a.buffer, a.byteOffset, a.byteLength), off);
        off += pad4(a.byteLength);
    }
    return out;
}

export function packedFromBytes(buf: ArrayBuffer): { packed: PackedBm25; extra: Record<string, unknown> } {
    const n = new DataView(buf).getUint32(0, true);
    if (n > buf.byteLength - 4) throw new Error('bm25 file is truncated');
    const { scalars, arrays, ...extra } = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n))) as
        { scalars: object; arrays: [keyof typeof KINDS, number][] } & Record<string, unknown>;
    let off = 4 + pad4(n);
    const got: Record<string, unknown> = {};
    ARRAYS.forEach((k, i) => {
        const [kind, len] = arrays[i];
        const a = new KINDS[kind](buf, off, len);
        got[k] = a;
        off += pad4(a.byteLength);
    });
    return { packed: { ...scalars, ...got } as unknown as PackedBm25, extra };
}
