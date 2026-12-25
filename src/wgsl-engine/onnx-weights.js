// Minimal ONNX weight reader. The WebGPU encoders use the same model files transformers.js caches,
// so there is no second artifact. Only initializers and a few node attributes are needed, hence a
// small protobuf walker instead of a dependency.
//
// Zero-copy: a tensor is a view into the model buffer. The token table stays on the CPU, where only
// the rows in use are dequantized.

// ── protobuf wire-format walker ────────────────────────────────────────────
function readVarint(buf, pos) {
    let result = 0, shift = 0, b;
    do {
        b = buf[pos++];
        // Multiply instead of shift: bitwise operators overflow at 32 bits.
        result += (b & 0x7f) * 2 ** shift;
        shift += 7;
    } while (b & 0x80);
    return [result, pos];
}

// Calls fn(fieldNo, wireType, value, start, end) for each field in buf[start,end).
// value: number for varint, byte POSITION for fixed32 (wire type 5), null for
// fixed64, [s,e] byte range for length-delimited.
function walk(buf, start, end, fn) {
    let pos = start;
    while (pos < end) {
        let key; [key, pos] = readVarint(buf, pos);
        const field = Math.floor(key / 8), wt = key & 7;
        if (wt === 0) { let v; [v, pos] = readVarint(buf, pos); fn(field, wt, v); }
        else if (wt === 1) { fn(field, wt, null); pos += 8; }
        else if (wt === 5) { fn(field, wt, pos); pos += 4; }
        else if (wt === 2) { let len; [len, pos] = readVarint(buf, pos); fn(field, wt, [pos, pos + len]); pos += len; }
        else throw new Error('unsupported wire type ' + wt + ' at ' + pos);
    }
}

const utf8 = new TextDecoder();
const str = (buf, [s, e]) => utf8.decode(buf.subarray(s, e));

function parseTensor(buf, range) {
    // ext: { offset, length } in the external data file; raw stays null until the loader reads it.
    const t = { name: '', dims: [], dataType: 0, raw: null, ext: null };
    walk(buf, range[0], range[1], (f, wt, v) => {
        if (f === 1) {
            if (wt === 0) t.dims.push(v);
            else walk(buf, v[0], v[1], (_f, _wt, d) => t.dims.push(d)); // packed
        } else if (f === 2) t.dataType = v;
        else if (f === 8) t.name = str(buf, v);
        else if (f === 9) t.raw = buf.subarray(v[0], v[1]);
        else if (f === 4 && wt === 2) t.raw = buf.subarray(v[0], v[1]);   // packed float_data == f32 LE
        else if (f === 13) {
            let k = '', val = '';
            walk(buf, v[0], v[1], (ef, _ewt, ev) => { if (ef === 1) k = str(buf, ev); else if (ef === 2) val = str(buf, ev); });
            t.ext = t.ext || { offset: 0, length: 0 };
            if (k === 'offset') t.ext.offset = +val; else if (k === 'length') t.ext.length = +val;
        }
    });
    return t;
}

function parseNode(buf, range) {
    const n = { name: '', op: '', inputs: [], attrs: {}, fattrs: {} };
    walk(buf, range[0], range[1], (f, wt, v) => {
        if (f === 1) n.inputs.push(str(buf, v));
        else if (f === 3) n.name = str(buf, v);
        else if (f === 4) n.op = str(buf, v);
        else if (f === 5) {
            let an = '', ai = null, af32 = null;
            walk(buf, v[0], v[1], (af, awt, av) => {
                if (af === 1) an = str(buf, av);
                else if (af === 3) ai = av; // int attribute
                else if (af === 2 && awt === 5) af32 = new DataView(buf.buffer, buf.byteOffset + av, 4).getFloat32(0, true);
            });
            if (ai !== null) n.attrs[an] = ai;
            if (af32 !== null) n.fattrs[an] = af32;
        }
    });
    return n;
}

function parseModel(bytes) {
    const buf = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    let graph = null;
    walk(buf, 0, buf.length, (f, wt, v) => { if (f === 7) graph = v; });
    if (!graph) throw new Error('no graph in model');
    const inits = new Map(), nodes = [];
    walk(buf, graph[0], graph[1], (f, wt, v) => {
        if (f === 1) nodes.push(parseNode(buf, v));
        else if (f === 5) { const t = parseTensor(buf, v); inits.set(t.name, t); }
    });
    return { inits, nodes };
}

// Copied because raw_data in the protobuf is not 4-byte aligned.
function f32(t) {
    const out = new Float32Array(t.raw.byteLength / 4);
    new Uint8Array(out.buffer).set(t.raw);
    return out;
}

// ── model-specific extraction ──────────────────────────────────────────────
// Returns:
//   emb:    { q: Uint8Array (int4, 2/byte, low nibble first, signed), scales: Uint8Array (f32 LE), vocab, hidden, blockSize }
//   embNorm, finalNorm: Float32Array(hidden)
//   layers[l]: { attnNorm (null for layer 0), mlpNorm, Wqkv, Wo, Wi, Wo2 }
//     where each W = { q: Uint8Array (N, K/bs, bs/2) u4 zp=8, scales: Uint8Array (N, K/bs) f32, N, K, bs }
export function loadGraniteWeights(bytes, config) {
    const { inits, nodes } = parseModel(bytes);
    const get = (name) => {
        const t = inits.get(name);
        if (!t) throw new Error('missing initializer ' + name);
        if (!t.raw) throw new Error('tensor ' + name + ' has no raw_data (external data unsupported)');
        return t;
    };
    const L = config.num_hidden_layers, H = config.hidden_size;
    const layers = Array.from({ length: L }, () => ({}));
    let emb = null;
    for (const n of nodes) {
        if (n.op === 'MatMulNBits') {
            const m = /layers\.(\d+)\/(attn|mlp)\/(Wqkv|Wo|Wi)/.exec(n.name);
            if (!m) throw new Error('unrecognized MatMulNBits ' + n.name);
            if (n.inputs.length > 3 && n.inputs[3]) throw new Error('zero points not supported');
            if (n.attrs.bits !== 4) throw new Error('only 4-bit supported');
            const key = m[2] === 'mlp' && m[3] === 'Wo' ? 'Wo2' : m[3];
            layers[+m[1]][key] = {
                q: get(n.inputs[1]).raw, scales: get(n.inputs[2]).raw,
                N: n.attrs.N, K: n.attrs.K, bs: n.attrs.block_size,
            };
        } else if (n.op === 'GatherBlockQuantized') {
            const q = get(n.inputs[0]), s = get(n.inputs[2]);
            if (q.dataType !== 22) throw new Error('embedding table must be INT4');
            if (n.attrs.quantize_axis !== 1 || n.attrs.gather_axis !== 0) throw new Error('unexpected GBQ axes');
            emb = { q: q.raw, scales: s.raw, vocab: q.dims[0], hidden: q.dims[1], blockSize: n.attrs.block_size };
        }
    }
    if (!emb || emb.hidden !== H) throw new Error('embedding table not found / wrong width');
    for (let l = 0; l < L; l++) {
        const p = '0.auto_model.layers.' + l + '.';
        layers[l].attnNorm = l === 0 ? null : f32(get(p + 'attn_norm.weight'));
        layers[l].mlpNorm = f32(get(p + 'mlp_norm.weight'));
        for (const k of ['Wqkv', 'Wo', 'Wi', 'Wo2']) if (!layers[l][k]) throw new Error('layer ' + l + ' missing ' + k);
    }
    return {
        emb,
        embNorm: f32(get('0.auto_model.embeddings.norm.weight')),
        finalNorm: f32(get('0.auto_model.final_norm.weight')),
        layers,
    };
}

// Copy the table out so the model buffer can be freed once the layer weights are on the GPU.
export function detachEmbedding(emb) {
    return { ...emb, q: emb.q.slice(), scales: emb.scales.slice() };
}

// Dequantize the embedding rows for `ids` into Float32Array(S*hidden). On the CPU by design: a query
// touches a few rows, so uploading the whole table to the GPU would be waste.
export function gatherEmbeddings(emb, ids) {
    const { q, scales, hidden, blockSize } = emb;
    const sv = new DataView(scales.buffer, scales.byteOffset, scales.byteLength);
    const nBlocks = hidden / blockSize;
    const out = new Float32Array(ids.length * hidden);
    for (let i = 0; i < ids.length; i++) {
        const id = ids[i];
        const rowByte = (id * hidden) / 2;
        for (let b = 0; b < nBlocks; b++) {
            const s = sv.getFloat32((id * nBlocks + b) * 4, true);
            for (let j = 0; j < blockSize; j++) {
                const e = b * blockSize + j;
                const byte = q[rowByte + (e >> 1)];
                let v = (e & 1) ? (byte >> 4) : (byte & 0x0f);
                if (v >= 8) v -= 16; // signed int4
                out[i * hidden + e] = v * s;
            }
        }
    }
    return out;
}

// ── EmbeddingGemma 2 (text tower) ──────────────────────────────────────────
// Reads both the onnx-community int4 export (asymmetric: packed uint4 zero points per block) and
// Seek's symmetric one (no zero points, INT4 table).
//
// readExternal(offset, length) -> Promise<Uint8Array>. Pass a Blob slicer, so the data file never
// sits in the JS heap.
//
// Returns:
//   emb: { q, scales, zp|null, signed, vocab, hidden, blockSize }   (CPU-resident)
//   ple, ep: W            (512 -> L*512 per-layer projection; 512 -> 768 output projection)
//   pleNorm, finalNorm: Float32Array(H); pleEps, finalEps, eps
//   layers[l]: { inNorm, qkvNorm, postAttn, preFf, postFf, pleNorm, scalar|null,
//                Wqkv, Wo, Wgu, Wdown, Wgate, Wproj, D, NKV, global }
//   W = { q (N, K/bs, bs/2) u4, scales (N, K/bs) f32, zp|null (N, K/bs/2) packed u4, N, K, bs }
const EG2_MM = { qkv_proj: 'Wqkv', o_proj: 'Wo', gate_up_proj: 'Wgu', down_proj: 'Wdown',
    per_layer_input_gate: 'Wgate', per_layer_projection: 'Wproj' };

// lazyTable: return only the token table's location (emb.lazy, emb.ext), for token-table.js. Falls
// back to a resident table when the graph holds it inline.
export async function loadEG2Weights(graphBytes, readExternal, { layers: L = 24, hidden: H = 512, heads: NH = 4, lazyTable = false, keep = null } = {}) {
    const { inits, nodes } = parseModel(graphBytes);
    const bytes = async (name) => {
        const t = inits.get(name);
        if (!t) throw new Error('missing initializer ' + name);
        if (!t.raw) {
            if (!t.ext) throw new Error('tensor ' + name + ' has no data');
            t.raw = await readExternal(t.ext.offset, t.ext.length);
        }
        return t;
    };
    const f32of = async (name) => f32(await bytes(name));
    const mm = async (n) => {
        if (n.attrs.bits !== 4) throw new Error('only 4-bit supported: ' + n.name);
        const W = { q: (await bytes(n.inputs[1])).raw, scales: (await bytes(n.inputs[2])).raw, zp: null,
            N: n.attrs.N, K: n.attrs.K, bs: n.attrs.block_size };
        if (n.inputs.length > 3 && n.inputs[3]) W.zp = (await bytes(n.inputs[3])).raw;
        return W;
    };
    const out = { layers: Array.from({ length: L }, () => ({})), eps: 1e-6 };
    const normEps = new Map();
    for (const n of nodes) {
        if (n.op === 'MatMulNBits') {
            const m = /layers\.(\d+)\/(?:attn|mlp|ple)\/(\w+?)\/MatMul/.exec(n.name);
            if (m) {
                if (!EG2_MM[m[2]]) throw new Error('unrecognized MatMulNBits ' + n.name);
                out.layers[+m[1]][EG2_MM[m[2]]] = await mm(n);
            } else if (n.name.includes('per_layer_model_projection')) out.ple = await mm(n);
            else if (n.name.includes('embedding_projection')) out.ep = await mm(n);
            else throw new Error('unrecognized MatMulNBits ' + n.name);
        } else if (n.op === 'GatherBlockQuantized') {
            const zpName = n.inputs.length > 3 && n.inputs[3] ? n.inputs[3] : null;
            const tq = inits.get(n.inputs[0]), ts = inits.get(n.inputs[2]), tz = zpName ? inits.get(zpName) : null;
            if (!tq || !ts) throw new Error('embedding table initializers missing');
            const signed = tq.dataType === 22;     // INT4 (Seek symmetric) or packed uint4
            const hidden = signed ? tq.dims[1] : tq.dims[1] * 2;
            const base = { signed, vocab: tq.dims[0], hidden, blockSize: n.attrs.block_size, hasZp: !!zpName };
            if (lazyTable && tq.ext && ts.ext && (!zpName || (tz && tz.ext))) {
                out.emb = { ...base, lazy: true, ext: { q: tq.ext, scales: ts.ext, zp: tz ? tz.ext : null } };
            } else {
                out.emb = { ...base, q: (await bytes(n.inputs[0])).raw, scales: (await bytes(n.inputs[2])).raw,
                    zp: zpName ? (await bytes(zpName)).raw : null };
            }
        } else if (n.op === 'SimplifiedLayerNormalization' && n.fattrs.epsilon !== undefined) {
            normEps.set(n.inputs[1], n.fattrs.epsilon);
        }
    }
    if (!out.emb || out.emb.hidden !== H) throw new Error('embedding table not found / wrong width');
    if (!out.ple || !out.ep) throw new Error('missing PLE or output projection');
    // The exporter folds constant gains into epsilons, so read each one from the graph.
    const epsOf = (name) => normEps.get(name) ?? out.eps;
    out.pleNorm = await f32of('model.ple.per_layer_projection_norm.weight');
    out.pleEps = epsOf('model.ple.per_layer_projection_norm.weight');
    out.finalNorm = await f32of('model.norm.weight');
    out.finalEps = epsOf('model.norm.weight');
    for (let l = 0; l < L; l++) {
        const p = 'model.layers.' + l + '.', Lw = out.layers[l];
        for (const k of Object.values(EG2_MM)) if (!Lw[k]) throw new Error('layer ' + l + ' missing ' + k);
        Lw.inNorm = await f32of(p + 'input_layernorm.weight');
        Lw.qkvNorm = await f32of(p + 'attn.qkv_norm.weight');
        Lw.postAttn = await f32of(p + 'post_attention_layernorm.weight');
        Lw.preFf = await f32of(p + 'pre_feedforward_layernorm.weight');
        Lw.postFf = await f32of(p + 'post_feedforward_layernorm.weight');
        Lw.pleNorm = await f32of(p + 'ple.post_per_layer_input_norm.weight');
        Lw.scalar = inits.has(p + 'layer_scalar') ? (await f32of(p + 'layer_scalar'))[0] : null;
        // Head geometry from the weights: Wo.K = NH*D, Wqkv.N = (NH + 2*NKV)*D.
        Lw.D = Lw.Wo.K / NH;
        Lw.NKV = (Lw.Wqkv.N / Lw.D - NH) / 2;
        Lw.global = Lw.NKV === 1;
    }
    // keep: load a subset of the layers (research). The last one kept must be the file's last layer:
    // its scalar is folded into the final-norm epsilon.
    if (keep) {
        if (keep[keep.length - 1] !== L - 1) throw new Error('keep must end with layer ' + (L - 1));
        out.layers = keep.map((i) => ({ ...out.layers[i], pleIdx: i }));
    }
    return out;
}

// Dequantize token-table rows for `ids` into Float32Array(ids.length * hidden), in either encoding.
export function gatherEmbeddingsEG2(emb, ids, out = null, outOff = 0) {
    const { q, scales, zp, signed, hidden, blockSize } = emb;
    const sv = new DataView(scales.buffer, scales.byteOffset, scales.byteLength);
    const nBlocks = hidden / blockSize, rowBytes = hidden / 2, zpRow = nBlocks / 2;
    out = out || new Float32Array(ids.length * hidden);
    for (let i = 0; i < ids.length; i++) {
        const id = ids[i], rb = id * rowBytes, ob = outOff + i * hidden;
        for (let b = 0; b < nBlocks; b++) {
            const s = sv.getFloat32((id * nBlocks + b) * 4, true);
            let z = 0;
            if (zp) { const zb = zp[id * zpRow + (b >> 1)]; z = (b & 1) ? (zb >> 4) : (zb & 15); }
            for (let j = 0; j < blockSize; j += 2) {
                const e = b * blockSize + j, byte = q[rb + (e >> 1)];
                let lo = byte & 15, hi = byte >> 4;
                if (signed) { if (lo >= 8) lo -= 16; if (hi >= 8) hi -= 16; }
                out[ob + e] = (lo - z) * s;
                out[ob + e + 1] = (hi - z) * s;
            }
        }
    }
    return out;
}

// ── Jina v5 nano (EuroBERT) ────────────────────────────────────────────────
// Reads Seek's symmetric GBQ4 export (seek-eval-pack/harness/jina_eff/export_onnx.py):
// seven MatMulNBits per layer, an INT4 GatherBlockQuantized table, norm gains.
// Fuses at load, by concatenating weight rows (each row's blocks are independent):
//   Wqkv = [q; k; v], with q's block scales * 1/8 (the 1/sqrt(64) attention scale,
//   a power of two, so exactly what scaling the scores would give)
//   Wgu  = [gate; up]
// Returns { emb, finalNorm, eps, ropeTheta, layers[l]: { inNorm, postNorm, Wqkv, Wo, Wgu, Wdown } }.
const JINA_MM = /layers\.(\d+)\/(?:self_attn|mlp)\/(q|k|v|o|gate|up|down)_proj\/MatMul/;

export async function loadJinaWeights(graphBytes, readExternal, { layers: L = 12, hidden: H = 768, lazyTable = false, ropeTheta = 1e6, eps = 1e-5 } = {}) {
    const { inits, nodes } = parseModel(graphBytes);
    const bytes = async (name) => {
        const t = inits.get(name);
        if (!t) throw new Error('missing initializer ' + name);
        if (!t.raw) {
            if (!t.ext) throw new Error('tensor ' + name + ' has no data');
            t.raw = await readExternal(t.ext.offset, t.ext.length);
        }
        return t;
    };
    const parts = Array.from({ length: L }, () => ({}));
    let emb = null;
    for (const n of nodes) {
        if (n.op === 'MatMulNBits') {
            const m = JINA_MM.exec(n.name);
            if (!m) throw new Error('unrecognized MatMulNBits ' + n.name);
            if (n.attrs.bits !== 4) throw new Error('only 4-bit supported: ' + n.name);
            if (n.inputs.length > 3 && n.inputs[3]) throw new Error('zero points not supported: ' + n.name);
            parts[+m[1]][m[2]] = { q: (await bytes(n.inputs[1])).raw, scales: f32((await bytes(n.inputs[2]))),
                N: n.attrs.N, K: n.attrs.K, bs: n.attrs.block_size };
        } else if (n.op === 'GatherBlockQuantized') {
            const tq = inits.get(n.inputs[0]), ts = inits.get(n.inputs[2]);
            if (!tq || !ts) throw new Error('embedding table initializers missing');
            if (tq.dataType !== 22) throw new Error('token table must be signed INT4');
            if (n.inputs.length > 3 && n.inputs[3]) throw new Error('token table zero points not supported');
            const base = { signed: true, vocab: tq.dims[0], hidden: tq.dims[1], blockSize: n.attrs.block_size, hasZp: false };
            emb = lazyTable && tq.ext && ts.ext
                ? { ...base, lazy: true, ext: { q: tq.ext, scales: ts.ext, zp: null } }
                : { ...base, q: (await bytes(n.inputs[0])).raw, scales: (await bytes(n.inputs[2])).raw, zp: null };
        }
    }
    if (!emb || emb.hidden !== H) throw new Error('embedding table not found / wrong width');
    const cat = (Ws, scaleFirst = 1) => {
        const K = Ws[0].K, bs = Ws[0].bs;
        if (Ws.some((W) => W.K !== K || W.bs !== bs)) throw new Error('fused weights disagree on K / block size');
        const q = new Uint8Array(Ws.reduce((a, W) => a + W.q.byteLength, 0));
        const sc = new Float32Array(Ws.reduce((a, W) => a + W.scales.length, 0));
        let qo = 0, so = 0;
        Ws.forEach((W, i) => {
            q.set(W.q, qo); qo += W.q.byteLength;
            if (i === 0 && scaleFirst !== 1) for (let j = 0; j < W.scales.length; j++) sc[so + j] = W.scales[j] * scaleFirst;
            else sc.set(W.scales, so);
            so += W.scales.length;
        });
        return { q, scales: new Uint8Array(sc.buffer), N: Ws.reduce((a, W) => a + W.N, 0), K, bs };
    };
    const asW = (W) => ({ ...W, scales: new Uint8Array(W.scales.buffer, W.scales.byteOffset, W.scales.byteLength) });
    const layers = [];
    for (let l = 0; l < L; l++) {
        const P = parts[l];
        for (const k of ['q', 'k', 'v', 'o', 'gate', 'up', 'down']) if (!P[k]) throw new Error('layer ' + l + ' missing ' + k + '_proj');
        const D = P.q.N / (H / 64);
        if (D !== 64) throw new Error('head dim ' + D);
        const pre = 'n.layers.' + l + '.';
        layers.push({
            Wqkv: cat([P.q, P.k, P.v], 1 / 8), Wo: asW(P.o), Wgu: cat([P.gate, P.up]), Wdown: asW(P.down),
            inNorm: f32(await bytes(pre + 'input_layernorm.weight')),
            postNorm: f32(await bytes(pre + 'post_attention_layernorm.weight')),
        });
    }
    return { emb, layers, finalNorm: f32(await bytes('n.norm.weight')), eps, ropeTheta };
}
