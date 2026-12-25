// Hand-written WebGPU (WGSL) encoder for jinaai/jina-embeddings-v5-text-nano-retrieval
// by Jina AI (model weights CC BY-NC 4.0, https://huggingface.co/jinaai)
// (EuroBERT: 12 layers, H=768, 12 heads x 64, no GQA, pre-norm RMSNorm, SwiGLU
// MLP 3072, RoPE theta 1e6, bidirectional attention, final RMSNorm, last-token
// pooling). Reads Seek's symmetric block-32 int4 export through loadJinaWeights.
// Reference: research/wgsl-encoder/ref_numpy_jina.py (same op order).
// Design rules as in engine-webgpu.js.
//
// Choices for low-power GPUs, relative to EG2:
//  - Rows are PACKED: a batch is its sequences back to back, no padding (rows = sum of lengths).
//    Only RoPE and attention need the per-row sequence map.
//  - RMSNorm is folded into the next matmul's input load: a small kernel writes 1/rms per row, and
//    the matmul reads x * rs[row] * gain[k]. The normalized activation is never stored.
//  - Residual adds happen in the matmul epilogue (o_proj, down_proj write y += acc).
//  - q/k/v and gate/up are fused into one matmul each; SwiGLU is fused into down_proj's load. The
//    1/sqrt(64) attention scale is folded into the q block scales (a power of two: exact).
//  - Last-layer pruning: last-token pooling reads one row per sequence, so after K and V the final
//    layer runs only for the B pooled rows.

const WG = 64;      // query matmul: output columns per workgroup
const TM = globalThis.__JINA_TM || 4;      // query matmul: rows per tile (multiple of 4)
const KSPLIT = globalThis.__JINA_KS || 4;  // query matmul: K-segments per workgroup
const BLK = 32;     // MatMulNBits block size
const MAXS = 512;
const QB = 64;      // flash attention: query rows per workgroup
const KT = 16;      // flash attention: keys per shared-memory tile
const MT = 64, NT = 64;  // tiled matmul: output tile

// rows = packed rows this pass; B = sequences; nblk = flash query blocks.
const DIMS = /* wgsl */ `
struct Dims { rows: u32, B: u32, nblk: u32, pad: u32 };
@group(0) @binding(0) var<uniform> dims: Dims;
`;

// Storage types. With 'shader-f16' the activations between kernels (q/k/v, attention output and
// scores, gate/up) are stored as f16, which halves their memory. The residual stream x stays f32
// because it accumulates over 12 layers. Kernels convert on load and store.
const en = (...t) => (t.includes('f16') ? 'enable f16;\n' : '');
const V4 = { f32: 'vec4f', f16: 'vec4h' };

// mode 0: rs[r] = 1/sqrt(mean(x^2) + eps)          (feeds a normed matmul load)
// mode 1: y[r]  = x[r] * that * w                    (final norm)
const RMS = DIMS + /* wgsl */ `
struct P { H: u32, eps: f32, mode: u32, pad: u32 };
@group(0) @binding(1) var<uniform> p: P;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read> w: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let r = wid.x;
  if (r >= dims.rows) { return; }
  let base = r * p.H;
  var s = 0.0;
  for (var i = lid.x; i < p.H; i += 64u) { let v = x[base + i]; s += v * v; }
  red[lid.x] = s; workgroupBarrier();
  for (var k = 32u; k > 0u; k >>= 1u) { if (lid.x < k) { red[lid.x] += red[lid.x + k]; } workgroupBarrier(); }
  let rs = 1.0 / sqrt(red[0] / f32(p.H) + p.eps);
  if (p.mode == 0u) { if (lid.x == 0u) { y[r] = rs; } return; }
  for (var i = lid.x; i < p.H; i += 64u) { y[base + i] = x[base + i] * rs * w[i]; }
}`;

// Shared by both matmul kernels. W: MatMulNBits u4, zero point 8 (symmetric).
//   inMode 0: x[r, k]
//   inMode 1: silu(x[r, k]) * x[r, K + k]            (SwiGLU, x = [gate | up])
//   inMode 2: x[r, k] * rs[r] * g[k]                 (RMSNorm folded in)
//   acc 1: y += result (residual)
const WDECL = (X, Y) => /* wgsl */ `
struct P { N: u32, K: u32, inMode: u32, acc: u32 };
@group(0) @binding(1) var<uniform> p: P;
@group(0) @binding(2) var<storage, read> x: array<${X}>;
@group(0) @binding(3) var<storage, read> wq: array<u32>;
@group(0) @binding(4) var<storage, read> sc: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<${Y}>;
@group(0) @binding(6) var<storage, read> rs: array<f32>;
@group(0) @binding(7) var<storage, read> g: array<f32>;
fn loadX(r: u32, k: u32) -> f32 {
  if (p.inMode == 1u) { let a = f32(x[r * 2u * p.K + k]); return a / (1.0 + exp(-a)) * f32(x[r * 2u * p.K + p.K + k]); }
  if (p.inMode == 2u) { return f32(x[r * p.K + k]) * rs[r] * g[k]; }
  return f32(x[r * p.K + k]);
}
fn store(o: u32, v: f32) { if (p.acc == 1u) { y[o] += ${Y}(v); } else { y[o] = ${Y}(v); } }`;

// Query-sized rows (see engine-webgpu-eg2.js): TM-row tiles, K split KS ways.
const TQ = TM / 4;
const matmul = (KS, X = 'f32', Y = 'f32') => en(X, Y) + DIMS + WDECL(X, Y) + /* wgsl */ `
var<workgroup> xt: array<vec4f, ${KS * BLK * TQ}>;
${KS > 1 ? `var<workgroup> part: array<vec4f, ${WG * TQ}>;` : ''}
@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let c = lid.x % ${WG / KS}u;
  let sp = lid.x / ${WG / KS}u;
  let n = wid.x * ${WG / KS}u + c;
  let r0 = wid.y * ${TM}u;
  let nbs = p.K / ${BLK * KS}u;
  let wr = n * (p.K / ${BLK}u) + sp * nbs;
  var acc: array<vec4f, ${TQ}>;
  for (var t = 0u; t < ${TQ}u; t++) { acc[t] = vec4f(0.0); }
  for (var b = 0u; b < nbs; b++) {
    for (var i = lid.x; i < ${KS * BLK * TQ}u; i += ${WG}u) {
      let rem = i % ${BLK * TQ}u;
      let kg = ((i / ${BLK * TQ}u) * nbs + b) * ${BLK}u + rem / ${TQ}u;
      var v = vec4f(0.0);
      for (var q = 0u; q < 4u; q++) {
        let r = r0 + (rem % ${TQ}u) * 4u + q;
        if (r < dims.rows) { v[q] = loadX(r, kg); }
      }
      xt[i] = v;
    }
    workgroupBarrier();
    if (n < p.N) {
      let s = sc[wr + b];
      let wb = (wr + b) * 4u;
      let xb = sp * ${BLK * TQ}u;
      for (var j = 0u; j < 4u; j++) {
        let word = wq[wb + j];
        for (var e = 0u; e < 8u; e++) {
          let wv = (f32((word >> (e * 4u)) & 15u) - 8.0) * s;
          let xo = xb + (j * 8u + e) * ${TQ}u;
          for (var t = 0u; t < ${TQ}u; t++) { acc[t] += wv * xt[xo + t]; }
        }
      }
    }
    workgroupBarrier();
  }
  ${KS > 1 ? `for (var t = 0u; t < ${TQ}u; t++) { part[lid.x * ${TQ}u + t] = acc[t]; }
  workgroupBarrier();
  if (sp != 0u || n >= p.N) { return; }
  for (var t = 0u; t < ${TQ}u; t++) {
    for (var k = 1u; k < ${KS}u; k++) { acc[t] += part[(c + k * ${WG / KS}u) * ${TQ}u + t]; }
  }` : 'if (n >= p.N) { return; }'}
  for (var t = 0u; t < ${TM}u; t++) {
    let r = r0 + t;
    if (r < dims.rows) { store(r * p.N + n, acc[t / 4u][t % 4u]); }
  }
}`;

// Indexing-sized rows: 64 x 64 register-tiled output per 128-thread workgroup.
const tiled = (X = 'f32', Y = 'f32') => en(X, Y) + DIMS + WDECL(X, Y) + /* wgsl */ `
var<workgroup> xs: array<vec4f, ${BLK * MT / 4}>;
var<workgroup> ws: array<vec4f, ${BLK * NT / 4}>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let n0 = wid.x * ${NT}u;
  let r0 = wid.y * ${MT}u;
  let nb = p.K / ${BLK}u;
  let tr = lid.x / 16u;
  let tc = lid.x % 16u;
  var acc: array<vec4f, 8>;
  for (var i = 0u; i < 8u; i++) { acc[i] = vec4f(0.0); }
  for (var b = 0u; b < nb; b++) {
    for (var t = 0u; t < 4u; t++) {
      let idx = lid.x + t * 128u;
      let k = idx % ${BLK}u;
      let r4 = idx / ${BLK}u;
      let kg = b * ${BLK}u + k;
      var v = vec4f(0.0);
      for (var q = 0u; q < 4u; q++) {
        let r = r0 + r4 * 4u + q;
        if (r < dims.rows) { v[q] = loadX(r, kg); }
      }
      xs[k * ${MT / 4}u + r4] = v;
    }
    if (lid.x < 64u) {
      let c4 = lid.x / 4u;
      let j = lid.x % 4u;
      var words: vec4u;
      var s: vec4f;
      for (var q = 0u; q < 4u; q++) {
        let wr = (n0 + c4 * 4u + q) * nb + b;
        words[q] = wq[wr * 4u + j];
        s[q] = sc[wr];
      }
      for (var e = 0u; e < 8u; e++) {
        let nib = vec4f((words >> vec4u(e * 4u)) & vec4u(15u)) - vec4f(8.0);
        ws[(j * 8u + e) * ${NT / 4}u + c4] = nib * s;
      }
    }
    workgroupBarrier();
    for (var k = 0u; k < ${BLK}u; k++) {
      let xa = xs[k * ${MT / 4}u + tr * 2u];
      let xb = xs[k * ${MT / 4}u + tr * 2u + 1u];
      let w = ws[k * ${NT / 4}u + tc];
      acc[0] += xa.x * w; acc[1] += xa.y * w; acc[2] += xa.z * w; acc[3] += xa.w * w;
      acc[4] += xb.x * w; acc[5] += xb.y * w; acc[6] += xb.z * w; acc[7] += xb.w * w;
    }
    workgroupBarrier();
  }
  for (var i = 0u; i < 8u; i++) {
    let r = r0 + tr * 8u + i;
    if (r < dims.rows) {
      let o = r * p.N + n0 + tc * 4u;
      for (var c = 0u; c < 4u; c++) { store(o + c, acc[i][c]); }
    }
  }
}`;

// Same bindings read as vec4: one load covers four K-neighbours of a row. Needs K % 4 == 0.
const WDECL4 = (X, Y) => /* wgsl */ `
struct P { N: u32, K: u32, inMode: u32, acc: u32 };
@group(0) @binding(1) var<uniform> p: P;
@group(0) @binding(2) var<storage, read> x: array<${V4[X]}>;
@group(0) @binding(3) var<storage, read> wq: array<vec4u>;
@group(0) @binding(4) var<storage, read> sc: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<${V4[Y]}>;
@group(0) @binding(6) var<storage, read> rs: array<f32>;
@group(0) @binding(7) var<storage, read> g: array<vec4f>;
fn loadX(r: u32, k4: u32) -> vec4f {
  let K4 = p.K / 4u;
  if (p.inMode == 1u) { let a = vec4f(x[r * 2u * K4 + k4]); return a / (1.0 + exp(-a)) * vec4f(x[r * 2u * K4 + K4 + k4]); }
  if (p.inMode == 2u) { return vec4f(x[r * K4 + k4]) * rs[r] * g[k4]; }
  return vec4f(x[r * K4 + k4]);
}
fn store(o: u32, v: vec4f) { if (p.acc == 1u) { y[o] += ${V4[Y]}(v); } else { y[o] = ${V4[Y]}(v); } }`;

// Wider register tile: 64 rows x 128 columns per 128-thread workgroup, 8 x 8 outputs per thread.
// Halves how often each X element is staged again. Requires N % 128 == 0.
//   f32: staged 16 deep (half a weight block) to stay inside 16 KiB of shared memory.
//   f16 (needs 'shader-f16'): a whole 32-deep block per stage. Products are summed in f16 only
//   within one block, then added to an f32 accumulator, which bounds the rounding error.
const MT2 = 64, NT2 = 128;
const wideTile = (f16, X = 'f32', Y = 'f32') => {
    const D = f16 ? BLK : BLK / 2, T = f16 ? 'vec4h' : 'vec4f', per = BLK / D, words = D / 8, sum = f16 ? 'pa' : 'acc';
    const lines = Array.from({ length: 8 }, (_, i) => {
        const xv = (i < 4 ? 'xa' : 'xb') + '.' + 'xyzw'[i % 4];
        return `${sum}[${i * 2}] += ${xv} * wa; ${sum}[${i * 2 + 1}] += ${xv} * wb;`;
    }).join('\n      ');
    return en(f16 ? 'f16' : '', X, Y) + DIMS + WDECL4(X, Y) + /* wgsl */ `
var<workgroup> xs: array<${T}, ${D * MT2 / 4}>;   // [k][row/4]
var<workgroup> ws: array<${T}, ${D * NT2 / 4}>;   // [k][col/4]
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let n0 = wid.x * ${NT2}u;
  let r0 = wid.y * ${MT2}u;
  let nb = p.K / ${BLK}u;
  let tr = li / 16u;
  let tc = li % 16u;
  var acc: array<vec4f, 16>;
  for (var i = 0u; i < 16u; i++) { acc[i] = vec4f(0.0); }
  for (var h = 0u; h < nb * ${per}u; h++) {
    let b = h / ${per}u;
    if (li < ${D * MT2 / 16}u) {
      let r4 = li / ${D / 4}u;
      let k4 = li % ${D / 4}u;
      var m: mat4x4f;
      for (var q = 0u; q < 4u; q++) {
        let r = r0 + r4 * 4u + q;
        if (r < dims.rows) { m[q] = loadX(r, h * ${D / 4}u + k4); }
      }
      m = transpose(m);
      for (var q = 0u; q < 4u; q++) { xs[(k4 * 4u + q) * ${MT2 / 4}u + r4] = ${T}(m[q]); }
    }
    for (var i = li; i < ${NT2 / 4 * words}u; i += 128u) {
      let c4 = i / ${words}u;
      let j = i % ${words}u;
      var w: vec4u;
      var s: vec4f;
      for (var q = 0u; q < 4u; q++) {
        let wr = (n0 + c4 * 4u + q) * nb + b;
        w[q] = wq[wr][(h % ${per}u) * ${words}u + j];
        s[q] = sc[wr];
      }
      for (var e = 0u; e < 8u; e++) {
        let nib = vec4f((w >> vec4u(e * 4u)) & vec4u(15u)) - vec4f(8.0);
        ws[(j * 8u + e) * ${NT2 / 4}u + c4] = ${T}(nib * s);
      }
    }
    workgroupBarrier();
    ${f16 ? 'var pa: array<vec4h, 16>;' : ''}
    for (var k = 0u; k < ${D}u; k++) {
      let xa = xs[k * ${MT2 / 4}u + tr * 2u];
      let xb = xs[k * ${MT2 / 4}u + tr * 2u + 1u];
      let wa = ws[k * ${NT2 / 4}u + tc * 2u];
      let wb = ws[k * ${NT2 / 4}u + tc * 2u + 1u];
      ${lines}
    }
    ${f16 ? 'for (var i = 0u; i < 16u; i++) { acc[i] += vec4f(pa[i]); }' : ''}
    workgroupBarrier();
  }
  for (var i = 0u; i < 8u; i++) {
    let r = r0 + tr * 8u + i;
    if (r < dims.rows) {
      let o = (r * p.N + n0 + tc * 8u) / 4u;
      store(o, acc[i * 2u]); store(o + 1u, acc[i * 2u + 1u]);
    }
  }
}`;
};

// Packed-sequence metadata, written per forward:
//   seqs[b]   = (first row, length)
//   rowSeq[r] = b
//   tail[b]   = first row + length - 1   (the pooled token)
//   qblk[i]   = (b, first query position) for the flash kernel
const SEQ = /* wgsl */ `
@group(0) @binding(2) var<storage, read> seqs: array<vec2u>;
@group(0) @binding(3) var<storage, read> rowSeq: array<u32>;
`;

// In-place rotate_half RoPE on the q and k heads of qkv [rows, 3H].
const rope = (A = 'f32') => en(A) + DIMS + SEQ + /* wgsl */ `
struct P { NH: u32, D: u32, pad0: u32, pad1: u32 };
@group(0) @binding(1) var<uniform> p: P;
@group(0) @binding(4) var<storage, read_write> qkv: array<${A}>;
@group(0) @binding(5) var<storage, read> cs: array<vec2f>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let hlf = p.D / 2u;
  let perRow = 2u * p.NH * hlf;
  let idx = (wid.y * 65535u + wid.x) * 64u + lid.x;
  if (idx >= dims.rows * perRow) { return; }
  let r = idx / perRow;
  let rem = idx % perRow;
  let hd = rem / hlf;              // 0..NH-1 q heads, NH..2NH-1 k heads
  let i = rem % hlf;
  let pos = r - seqs[rowSeq[r]].x;
  let t = cs[pos * hlf + i];
  let base = r * 3u * p.NH * p.D + hd * p.D;
  let a = f32(qkv[base + i]);
  let b = f32(qkv[base + i + hlf]);
  qkv[base + i] = ${A}(a * t.x - b * t.y);
  qkv[base + i + hlf] = ${A}(b * t.x + a * t.y);
}`;

// Per query row: one workgroup per (query, head). tail 1 (the pruned last layer): query = tail[wid.x],
// output row wid.x. q is pre-scaled (folded into Wq).
const attn = (A = 'f32') => en(A) + DIMS + SEQ + /* wgsl */ `
struct P { NH: u32, tail: u32, pad0: u32, pad1: u32 };
@group(0) @binding(1) var<uniform> p: P;
@group(0) @binding(4) var<storage, read> qkv: array<${A}>;
@group(0) @binding(5) var<storage, read> tail: array<u32>;
@group(0) @binding(6) var<storage, read_write> o: array<${A}>;
var<workgroup> sc: array<f32, ${MAXS}>;
var<workgroup> red: array<f32, 64>;
var<workgroup> q: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  if (p.tail == 0u && wid.x >= dims.rows) { return; }
  var r = wid.x;
  if (p.tail == 1u) { r = tail[wid.x]; }
  let hd = wid.y;
  let sq = seqs[rowSeq[r]];
  let H = p.NH * 64u;
  let W = 3u * H;
  q[lid.x] = f32(qkv[r * W + hd * 64u + lid.x]);
  workgroupBarrier();
  var mx = -3.0e38;
  for (var j = lid.x; j < sq.y; j += 64u) {
    let kb = (sq.x + j) * W + H + hd * 64u;
    var d = 0.0;
    for (var e = 0u; e < 64u; e += 4u) {
      d += dot(vec4f(q[e], q[e + 1u], q[e + 2u], q[e + 3u]), vec4f(${V4[A]}(qkv[kb + e], qkv[kb + e + 1u], qkv[kb + e + 2u], qkv[kb + e + 3u])));
    }
    sc[j] = d;
    mx = max(mx, d);
  }
  red[lid.x] = mx; workgroupBarrier();
  for (var k = 32u; k > 0u; k >>= 1u) { if (lid.x < k) { red[lid.x] = max(red[lid.x], red[lid.x + k]); } workgroupBarrier(); }
  let m = red[0];
  workgroupBarrier();
  var sum = 0.0;
  for (var j = lid.x; j < sq.y; j += 64u) { let e = exp(sc[j] - m); sc[j] = e; sum += e; }
  red[lid.x] = sum; workgroupBarrier();
  for (var k = 32u; k > 0u; k >>= 1u) { if (lid.x < k) { red[lid.x] += red[lid.x + k]; } workgroupBarrier(); }
  let inv = 1.0 / red[0];
  var acc = 0.0;
  let vo = 2u * H + hd * 64u + lid.x;
  for (var j = 0u; j < sq.y; j++) { acc += sc[j] * f32(qkv[(sq.x + j) * W + vo]); }
  o[wid.x * H + hd * 64u + lid.x] = ${A}(acc * inv);
}`;

// Flash attention, used when attnPath is 'flash': one workgroup per (query block of a sequence, head),
// one thread per query row. K/V tiles of KT keys are staged once per workgroup, and the softmax is
// rescaled once per tile, not once per key.
const flash = (A = 'f32') => en(A) + DIMS + SEQ + /* wgsl */ `
struct P { NH: u32, pad0: u32, pad1: u32, pad2: u32 };
@group(0) @binding(1) var<uniform> p: P;
@group(0) @binding(4) var<storage, read> qkv: array<${A}>;
@group(0) @binding(5) var<storage, read> qblk: array<vec2u>;
@group(0) @binding(6) var<storage, read_write> o: array<${A}>;
var<workgroup> kt: array<vec4f, ${KT * 16}>;
var<workgroup> vt: array<vec4f, ${KT * 16}>;
@compute @workgroup_size(${QB})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  if (wid.x >= dims.nblk) { return; }
  _ = rowSeq[0];                   // keeps the shared SEQ binding layout
  let blk = qblk[wid.x];
  let sq = seqs[blk.x];
  let hd = wid.y;
  let H = p.NH * 64u;
  let W = 3u * H;
  let i = blk.y + lid.x;
  let valid = i < sq.y;
  let r = sq.x + min(i, sq.y - 1u);
  var q: array<vec4f, 16>;
  var acc: array<vec4f, 16>;
  for (var e = 0u; e < 16u; e++) {
    let qb = r * W + hd * 64u + e * 4u;
    q[e] = vec4f(${V4[A]}(qkv[qb], qkv[qb + 1u], qkv[qb + 2u], qkv[qb + 3u]));
    acc[e] = vec4f(0.0);
  }
  var m = -3.0e38;
  var l = 0.0;
  var s: array<f32, ${KT}>;
  for (var j0 = 0u; j0 < sq.y; j0 += ${KT}u) {
    for (var t = lid.x; t < ${KT * 16}u; t += ${QB}u) {
      let j = j0 + t / 16u;
      let kb = (sq.x + min(j, sq.y - 1u)) * W + H + hd * 64u + (t % 16u) * 4u;
      kt[t] = vec4f(${V4[A]}(qkv[kb], qkv[kb + 1u], qkv[kb + 2u], qkv[kb + 3u]));
      vt[t] = vec4f(${V4[A]}(qkv[kb + H], qkv[kb + H + 1u], qkv[kb + H + 2u], qkv[kb + H + 3u]));
    }
    workgroupBarrier();
    let kend = min(${KT}u, sq.y - j0);
    var tm = m;
    for (var jj = 0u; jj < ${KT}u; jj++) {
      var d = -3.0e38;
      if (jj < kend) {
        d = 0.0;
        for (var e = 0u; e < 16u; e++) { d += dot(q[e], kt[jj * 16u + e]); }
      }
      s[jj] = d;
      tm = max(tm, d);
    }
    let c = exp(m - tm);
    l *= c;
    for (var e = 0u; e < 16u; e++) { acc[e] *= c; }
    m = tm;
    for (var jj = 0u; jj < kend; jj++) {
      let w = exp(s[jj] - m);
      l += w;
      for (var e = 0u; e < 16u; e++) { acc[e] += w * vt[jj * 16u + e]; }
    }
    workgroupBarrier();
  }
  if (valid) {
    let inv = 1.0 / l;
    let ob = (sq.x + i) * H + hd * 64u;
    for (var e = 0u; e < 16u; e++) {
      let v = ${V4[A]}(acc[e] * inv);
      o[ob + e * 4u] = v.x; o[ob + e * 4u + 1u] = v.y; o[ob + e * 4u + 2u] = v.z; o[ob + e * 4u + 3u] = v.w;
    }
  }
}`;

// GEMM attention for indexing: two register-tiled GEMMs per (sequence, head) around a stats pass.
//   'score': sc[b, h, i, j] = q_i . k_j            (q pre-scaled)
//   stats:   per (row, head) the max m and 1/sum exp(s - m)
//   'mix':   o_i = sum_j exp(sc[i, j] - m_i) / l_i * v_j   (softmax applied while staging)
// Sequence b's scores start at scoff[b] (sum of NH * len^2 before it).
const gemmDecl = (A) => /* wgsl */ `
struct P { NH: u32, pad0: u32, pad1: u32, pad2: u32 };
@group(0) @binding(1) var<uniform> p: P;
@group(0) @binding(2) var<storage, read> seqs: array<vec2u>;
@group(0) @binding(3) var<storage, read> scoff: array<u32>;
@group(0) @binding(4) var<storage, read> qkv: array<${A}>;
var<workgroup> xs: array<vec4f, ${BLK * MT / 4}>;
var<workgroup> ws: array<vec4f, ${BLK * NT / 4}>;
`;
// A: storage type of q/k/v, the scores and the output. The arithmetic is f32 either way: staging
// in f16 saves no buffer memory and drifts further from the f32 result.
const attnGemm = (kind, A = 'f32') => en(A) + DIMS + gemmDecl(A) + (kind === 'score'
    ? `@group(0) @binding(5) var<storage, read_write> sc: array<${A}>;`
    : `@group(0) @binding(5) var<storage, read> sc: array<${A}>;\n@group(0) @binding(6) var<storage, read> ms: array<vec2f>;\n@group(0) @binding(7) var<storage, read_write> o: array<${A}>;`) + /* wgsl */ `
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let b = wid.z / p.NH;
  let hd = wid.z % p.NH;
  if (b >= dims.B) { return; }
  let sq = seqs[b];
  let len = sq.y;
  let n0 = wid.x * ${NT}u;
  let r0 = wid.y * ${MT}u;
  let N = ${kind === 'score' ? 'len' : '64u'};
  if (r0 >= len || n0 >= N) { return; }
  let H = p.NH * 64u;
  let W = 3u * H;
  let base = scoff[b] + hd * len * len;
  let tr = lid.x / 16u;
  let tc = lid.x % 16u;
  let K = ${kind === 'score' ? '64u' : 'len'};
  var acc: array<vec4f, 8>;
  for (var i = 0u; i < 8u; i++) { acc[i] = vec4f(0.0); }
  for (var k0 = 0u; k0 < K; k0 += ${BLK}u) {
    for (var t = 0u; t < 4u; t++) {
      let idx = lid.x + t * 128u;
      let kk = idx % ${BLK}u;
      let k = k0 + kk;
      let q4 = idx / ${BLK}u;
      var a = vec4f(0.0);
      var w = vec4f(0.0);
      if (k < K) {
        for (var q = 0u; q < 4u; q++) {
          let i = r0 + q4 * 4u + q;
          let n = n0 + q4 * 4u + q;
          ${kind === 'score'
        ? `if (i < len) { a[q] = f32(qkv[(sq.x + i) * W + hd * 64u + k]); }
          if (n < len) { w[q] = f32(qkv[(sq.x + n) * W + H + hd * 64u + k]); }`
        : `if (i < len) { let st = ms[(sq.x + i) * p.NH + hd]; a[q] = exp(f32(sc[base + i * len + k]) - st.x) * st.y; }
          w[q] = f32(qkv[(sq.x + k) * W + 2u * H + hd * 64u + n]);`}
        }
      }
      xs[kk * ${MT / 4}u + q4] = a;
      ws[kk * ${NT / 4}u + q4] = w;
    }
    workgroupBarrier();
    for (var k = 0u; k < ${BLK}u; k++) {
      let xa = xs[k * ${MT / 4}u + tr * 2u];
      let xb = xs[k * ${MT / 4}u + tr * 2u + 1u];
      let w = ws[k * ${NT / 4}u + tc];
      acc[0] += xa.x * w; acc[1] += xa.y * w; acc[2] += xa.z * w; acc[3] += xa.w * w;
      acc[4] += xb.x * w; acc[5] += xb.y * w; acc[6] += xb.z * w; acc[7] += xb.w * w;
    }
    workgroupBarrier();
  }
  for (var i = 0u; i < 8u; i++) {
    let r = r0 + tr * 8u + i;
    if (r >= len) { continue; }
    for (var c = 0u; c < 4u; c++) {
      let n = n0 + tc * 4u + c;
      if (n < N) {
        ${kind === 'score' ? `sc[base + r * len + n] = ${A}(acc[i][c]);` : `o[(sq.x + r) * H + hd * 64u + n] = ${A}(acc[i][c]);`}
      }
    }
  }
}`;

// Row max and 1/sum for the GEMM path: one workgroup per (row, head).
const attnStats = (S = 'f32') => en(S) + DIMS + SEQ + /* wgsl */ `
struct P { NH: u32, pad0: u32, pad1: u32, pad2: u32 };
@group(0) @binding(1) var<uniform> p: P;
@group(0) @binding(4) var<storage, read> scoff: array<u32>;
@group(0) @binding(5) var<storage, read> sc: array<${S}>;
@group(0) @binding(6) var<storage, read_write> ms: array<vec2f>;
var<workgroup> red: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let r = wid.x;
  if (r >= dims.rows) { return; }
  let hd = wid.y;
  let b = rowSeq[r];
  let sq = seqs[b];
  let base = scoff[b] + (hd * sq.y + (r - sq.x)) * sq.y;
  var mx = -3.0e38;
  for (var j = lid.x; j < sq.y; j += 64u) { mx = max(mx, f32(sc[base + j])); }
  red[lid.x] = mx; workgroupBarrier();
  for (var k = 32u; k > 0u; k >>= 1u) { if (lid.x < k) { red[lid.x] = max(red[lid.x], red[lid.x + k]); } workgroupBarrier(); }
  let m = red[0];
  workgroupBarrier();
  var sum = 0.0;
  for (var j = lid.x; j < sq.y; j += 64u) { sum += exp(f32(sc[base + j]) - m); }
  red[lid.x] = sum; workgroupBarrier();
  for (var k = 32u; k > 0u; k >>= 1u) { if (lid.x < k) { red[lid.x] += red[lid.x + k]; } workgroupBarrier(); }
  if (lid.x == 0u) { ms[r * p.NH + hd] = vec2f(m, 1.0 / red[0]); }
}`;

// xt[b] = x[tail[b]]: the pooled rows, carried through the pruned last layer.
const GATHER = DIMS + /* wgsl */ `
struct P { H: u32, pad0: u32, pad1: u32, pad2: u32 };
@group(0) @binding(1) var<uniform> p: P;
@group(0) @binding(2) var<storage, read> tail: array<u32>;
@group(0) @binding(3) var<storage, read> x: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let b = wid.x;
  if (b >= dims.B) { return; }
  for (var i = lid.x; i < p.H; i += 64u) { y[b * p.H + i] = x[tail[b] * p.H + i]; }
}`;

// Rows from which the tiled kernel beats the query kernel, per matmul shape. The tiled kernel's K loop
// is serial, so a wide N pays off early and a deep K late. Tuned on a desktop GPU; phones would
// cross over at fewer rows.
const tiledFrom = (W) => (W.N >= 4096 ? 24 : W.N >= 1536 ? 48 : 96);

// warm(): rows of the throwaway forward (a typical query), and how long after the last forward the
// GPU still counts as awake. Queries get slower once it has idled longer than that.
const WARM_ROWS = 12, WARM_FOR_MS = 200;

export const JINA_PROMPTS = { query: 'Query: ', document: 'Document: ' };

export class WgslEncoderJina {
    // weights: loadJinaWeights() result. maxRows bounds the packed rows (sum of
    // sequence lengths) per forward; maxB bounds the sequences.
    static async create(weights, { device, maxRows = 128, maxS = MAXS, maxB = 16, ksMinK = 512, table = null, act16 = true } = {}) {
        if (weights.emb.lazy && !table) throw new Error('lazy token table needs a TokenTable');
        if (!device) {
            const adapter = await navigator.gpu?.requestAdapter();
            if (!adapter) throw new Error('WebGPU adapter unavailable');
            device = await adapter.requestDevice();
        }
        const e = new WgslEncoderJina();
        e.buffers = [];          // every buffer it creates, for release()
        e.ksMinK = ksMinK;
        e.table = table;
        // f16 activation storage (see en()): wherever the device has shader-f16, unless turned off.
        e.act16 = act16 && device.features.has('shader-f16');
        try {
            e.init(device, weights, maxRows, maxS, maxB);
        } catch (err) {
            e.release();     // the caller may build another engine on this device
            throw err;
        }
        return e;
    }

    init(device, weights, maxRows, maxS, maxB) {
        const H = weights.emb.hidden, L = weights.layers.length, NH = H / 64, I2 = weights.layers[0].Wgu.N;
        if (maxS > MAXS) throw new Error('maxS > ' + MAXS);
        if (weights.layers.some((Lw) => Lw.Wqkv.N !== 3 * H)) throw new Error('expected head dim 64, no GQA');
        this.device = device; this.weights = weights;
        this.H = H; this.NH = NH; this.maxRows = maxRows; this.maxS = maxS; this.maxB = maxB;
        const maxBlk = Math.ceil(maxRows / QB) + maxB;
        const S_ = GPUBufferUsage.STORAGE, CD = GPUBufferUsage.COPY_DST, CS = GPUBufferUsage.COPY_SRC;
        let gpuBytes = 0;
        const buf = (size, usage) => { gpuBytes += size; const b = device.createBuffer({ size: Math.max(16, size), usage }); this.buffers.push(b); return b; };
        const upload = (bytes, usage = S_ | CD) => {
            const n = (bytes.byteLength + 3) & ~3;
            const b = buf(n, usage);
            if (n === bytes.byteLength) device.queue.writeBuffer(b, 0, bytes.buffer, bytes.byteOffset, bytes.byteLength);
            else { const p = new Uint8Array(n); p.set(bytes); device.queue.writeBuffer(b, 0, p); }
            return b;
        };
        const uni = (fields) => {
            const ab = new ArrayBuffer(16), dv = new DataView(ab);
            fields.forEach(([t, v], i) => (t === 'f' ? dv.setFloat32(i * 4, v, true) : dv.setUint32(i * 4, v, true)));
            const b = buf(16, GPUBufferUsage.UNIFORM | CD);
            device.queue.writeBuffer(b, 0, ab);
            return b;
        };
        const u = (v) => ['u', v], f = (v) => ['f', v];

        const A = this.act16 ? 'f16' : 'f32', aB = this.act16 ? 2 : 4;

        // activations: full rows, then the B pooled rows of the pruned last layer
        this.dims = buf(16, GPUBufferUsage.UNIFORM | CD);
        this.dimsT = buf(16, GPUBufferUsage.UNIFORM | CD);
        this.x = buf(maxRows * H * 4, S_ | CD);
        this.rs = buf(maxRows * 4, S_);
        this.qkv = buf(maxRows * 3 * H * aB, S_);
        this.att = buf(maxRows * H * aB, S_);
        this.u = buf(maxRows * I2 * aB, S_);
        this.xT = buf(maxB * H * 4, S_);
        this.rsT = buf(maxB * 4, S_);
        this.attT = buf(maxB * H * aB, S_);
        this.uT = buf(maxB * I2 * aB, S_);
        this.out = buf(maxB * H * 4, S_ | CS);
        this.seqs = buf(maxB * 8, S_ | CD);
        this.rowSeq = buf(maxRows * 4, S_ | CD);
        this.tail = buf(maxB * 4, S_ | CD);
        this.qblk = buf(maxBlk * 8, S_ | CD);
        this.scoff = buf(maxB * 4, S_ | CD);
        this.ms = buf(maxRows * NH * 8, S_);
        this.sc = buf(maxRows * maxS * NH * aB, S_);    // GEMM attention scores: sum of NH * len^2 <= rows * maxS * NH
        // Two readback buffers, so a second forward can be submitted while the first is
        // still being read back (see forward()). Not counted in gpuBytes: 98 KB each.
        this.readbackFree = [0, 1].map(() => device.createBuffer({ size: maxB * H * 4, usage: GPUBufferUsage.MAP_READ | CD }));
        this.buffers.push(...this.readbackFree);
        this.readbackWait = [];
        this.turn = Promise.resolve();   // tail of the forwards preparing and submitting, in call order
        const activationBytes = gpuBytes;

        // f32 math as in the HF module: inv_freq and pos * inv_freq are rounded to f32.
        const half = 32, tbl = new Float32Array(maxS * half * 2);
        for (let i = 0; i < half; i++) {
            const inv = Math.fround(1 / Math.fround(Math.pow(weights.ropeTheta, (2 * i) / 64)));
            for (let pos = 0; pos < maxS; pos++) {
                const fr = Math.fround(pos * inv);
                tbl[(pos * half + i) * 2] = Math.cos(fr); tbl[(pos * half + i) * 2 + 1] = Math.sin(fr);
            }
        }
        this.rope = upload(new Uint8Array(tbl.buffer));
        const dummy = buf(16, S_);

        const pipe = (code) => device.createComputePipeline({
            layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint: 'main' },
        });
        const f16 = device.features.has('shader-f16');
        // Matmuls have the residual stream on one side and an activation on the other:
        // 'in' = activation -> x (o_proj, down_proj), 'out' = x -> activation.
        // An f16 engine skips the f32 tiles: one that fails its self-test is rebuilt in f32
        // instead (iframe-runner.ts seekF16Ladder).
        const f32Tiles = !this.act16;
        const mmSet = (X, Y) => ({ mm: pipe(matmul(1, X, Y)), mmK: pipe(matmul(KSPLIT, X, Y)), mmT: f32Tiles ? pipe(tiled(X, Y)) : null,
            mmT2: f32Tiles ? pipe(wideTile(false, X, Y)) : null, mmT3: f16 ? pipe(wideTile(true, X, Y)) : null });
        const mmIn = mmSet(A, 'f32'), mmOut = this.act16 ? mmSet('f32', A) : mmIn;
        const P = { rms: pipe(RMS), rope: pipe(rope(A)), attn: pipe(attn(A)), flash: pipe(flash(A)), gather: pipe(GATHER),
            score: pipe(attnGemm('score', A)), stats: pipe(attnStats(A)), mix: pipe(attnGemm('mix', A)) };
        const bg = (pl, bufs) => device.createBindGroup({
            layout: pl.getBindGroupLayout(0),
            entries: bufs.map((b, i) => ({ binding: i, resource: { buffer: b } })),
        });
        const wcache = new Map();
        const wbuf = (bytes) => { if (!wcache.has(bytes)) wcache.set(bytes, upload(bytes)); return wcache.get(bytes); };
        const fbuf = (arr) => wbuf(new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength));

        const ops = [];
        const eps = weights.eps;
        // rms stats (mode 0) or final norm (mode 1); tail = runs over the B pooled rows
        const rmsOp = (inBuf, w, outBuf, mode, tail = false) => ops.push({
            kind: 'norm', p: P.rms, g: bg(P.rms, [tail ? this.dimsT : this.dims, uni([u(H), f(eps), u(mode), u(0)]), inBuf, w ? fbuf(w) : dummy, outBuf]),
            grid: (rows, B) => [tail ? B : rows, 1, 1],
        });
        const mmOp = (inBuf, W, outBuf, { inMode = 0, acc = 0, rsBuf = dummy, gain = null, tail = false } = {}) => {
            // These closures live as long as the engine: capture N, never W, which would pin the CPU
            // copy of the weights.
            const N = W.N;
            const resid = (b) => b === this.x || b === this.xT;
            if (resid(inBuf) === resid(outBuf)) throw new Error('matmul must have the residual stream on exactly one side');
            const M = resid(outBuf) ? mmIn : mmOut;
            if (W.bs !== BLK) throw new Error('block size ' + W.bs);
            if (W.N % NT !== 0) throw new Error('N % ' + NT + ' != 0: ' + W.N);
            const bufs = [tail ? this.dimsT : this.dims, uni([u(W.N), u(W.K), u(inMode), u(acc)]), inBuf, wbuf(W.q), wbuf(W.scales), outBuf, rsBuf, gain ? fbuf(gain) : dummy];
            // Splitting K multiplies the workgroup count, which costs a wide output (gate/up) that
            // already has enough of them.
            const split = W.K >= this.ksMinK && W.N < 4096;
            const pl = split ? M.mmK : M.mm, cw = split ? WG / KSPLIT : WG;
            const op = { kind: 'matmul', p: pl, g: bg(pl, bufs), grid: (rows, B) => [Math.ceil(N / cw), Math.ceil((tail ? B : rows) / TM), 1] };
            if (!tail) {
                if (!f32Tiles && N % NT2 !== 0) throw new Error('N % ' + NT2 + ' != 0: ' + N);
                const t1 = f32Tiles && [{ p: M.mmT, g: bg(M.mmT, bufs), grid: (rows) => [N / NT, Math.ceil(rows / MT), 1] }];
                const t2 = f32Tiles && W.N % NT2 === 0 ? [{ p: M.mmT2, g: bg(M.mmT2, bufs), grid: (rows) => [N / NT2, Math.ceil(rows / MT2), 1] }] : t1;
                const t3 = M.mmT3 && W.N % NT2 === 0 ? [{ p: M.mmT3, g: bg(M.mmT3, bufs), grid: (rows) => [N / NT2, Math.ceil(rows / MT2), 1] }] : t2;
                const min = tiledFrom(W);
                op.alt = { use: (rows) => rows >= (this.tiledMinRows ?? min), list: () => (this.tile === 3 || !f32Tiles ? t3 : this.tile === 1 ? t1 : t2) };
            }
            ops.push(op);
        };
        const ropeG = (rows) => { const n = Math.ceil(rows * NH * 64 / 64); return [Math.min(n, 65535), Math.ceil(n / 65535), 1]; };

        // long-sequence attention, shared by every layer
        const aU = uni([u(NH), u(0), u(0), u(0)]), t64 = (n) => Math.ceil(n / 64);
        const flashL = [{ p: P.flash, g: bg(P.flash, [this.dims, aU, this.seqs, this.rowSeq, this.qkv, this.qblk, this.att]),
            grid: (rows, B, maxLen, nblk) => [nblk, NH, 1] }];
        const gemmL = [
            { p: P.score, g: bg(P.score, [this.dims, aU, this.seqs, this.scoff, this.qkv, this.sc]), grid: (rows, B, maxLen) => [t64(maxLen), t64(maxLen), B * NH] },
            { p: P.stats, g: bg(P.stats, [this.dims, aU, this.seqs, this.rowSeq, this.scoff, this.sc, this.ms]), grid: (rows) => [rows, NH, 1] },
            { p: P.mix, g: bg(P.mix, [this.dims, aU, this.seqs, this.scoff, this.qkv, this.sc, this.ms, this.att]), grid: (rows, B, maxLen) => [1, t64(maxLen), B * NH] },
        ];
        this.attnPath = 'gemm';
        // Register tile for indexing matmuls: 1 = 64x64 (8x4 per thread), 2 = 64x128 (8x8), 3 = 64x128
        // f16 (needs shader-f16). Ignored with f16 activations, which only build tile 3.
        this.tile = f16 ? 3 : 2;
        this.hasF16 = f16;

        weights.layers.forEach((Lw, l) => {
            const last = l === L - 1;
            rmsOp(this.x, null, this.rs, 0);
            mmOp(this.x, Lw.Wqkv, this.qkv, { inMode: 2, rsBuf: this.rs, gain: Lw.inNorm });
            ops.push({ kind: 'rope', p: P.rope, g: bg(P.rope, [this.dims, uni([u(NH), u(64), u(0), u(0)]), this.seqs, this.rowSeq, this.qkv, this.rope]), grid: ropeG });
            if (!last) {
                ops.push({ kind: 'attn', p: P.attn, g: bg(P.attn, [this.dims, uni([u(NH), u(0), u(0), u(0)]), this.seqs, this.rowSeq, this.qkv, this.tail, this.att]),
                    grid: (rows) => [rows, NH, 1],
                    alt: { use: (rows, B, maxLen) => maxLen >= this.flashMinS, list: () => (this.attnPath === 'flash' ? flashL : gemmL) } });
                mmOp(this.att, Lw.Wo, this.x, { acc: 1 });
                rmsOp(this.x, null, this.rs, 0);
                mmOp(this.x, Lw.Wgu, this.u, { inMode: 2, rsBuf: this.rs, gain: Lw.postNorm });
                mmOp(this.u, Lw.Wdown, this.x, { inMode: 1, acc: 1 });
            } else {
                // only the pooled rows continue past K / V
                ops.push({ kind: 'gather', p: P.gather, g: bg(P.gather, [this.dimsT, uni([u(H), u(0), u(0), u(0)]), this.tail, this.x, this.xT]), grid: (rows, B) => [B, 1, 1] });
                ops.push({ kind: 'attn', p: P.attn, g: bg(P.attn, [this.dims, uni([u(NH), u(1), u(0), u(0)]), this.seqs, this.rowSeq, this.qkv, this.tail, this.attT]),
                    grid: (rows, B) => [B, NH, 1] });
                mmOp(this.attT, Lw.Wo, this.xT, { acc: 1, tail: true });
                rmsOp(this.xT, null, this.rsT, 0, true);
                mmOp(this.xT, Lw.Wgu, this.uT, { inMode: 2, rsBuf: this.rsT, gain: Lw.postNorm, tail: true });
                mmOp(this.uT, Lw.Wdown, this.xT, { inMode: 1, acc: 1, tail: true });
            }
        });
        rmsOp(this.xT, weights.finalNorm, this.out, 1, true);
        // The ops' closures keep this scope alive, and the map's keys pin the weight bytes.
        wcache.clear();
        this.ops = ops;
        this.inFlight = 0;        // embed() calls not settled yet
        this.lastUse = -Infinity; // when the last forward finished (or a warm-up was submitted)
        this.tiledMinRows = null; // tests: one row count for every matmul instead of tiledFrom()
        this.flashMinS = 64;      // longest sequence at/above which attention uses attnPath, not the per-row kernel
        this.stats = { gpuBytes, activationBytes, weightBytes: gpuBytes - activationBytes, dispatches: ops.length, layers: L };
    }

    // seqs: token-id arrays (prompted, truncated, ending in EOS), packed into one pass. Returns B
    // unit Float32Array(768).
    async embed(seqs) {
        this.inFlight++;
        try { return await this.forward(seqs); } finally { this.inFlight--; this.lastUse = performance.now(); }
    }

    // Wake an idle GPU before a query: one query-sized forward over whatever the buffers hold, nothing
    // read back. Skipped while an embed is in flight or the GPU is awake. It can't change a later
    // vector, because every embed writes all the inputs it reads. Returns whether it dispatched.
    warm() {
        if (this.inFlight > 0 || performance.now() - this.lastUse < WARM_FOR_MS) return false;
        this.lastUse = performance.now();
        const q = this.device.queue, n = WARM_ROWS;
        q.writeBuffer(this.dims, 0, new Uint32Array([n, 1, 1, 0]));
        q.writeBuffer(this.dimsT, 0, new Uint32Array([1, 1, 1, 0]));
        q.writeBuffer(this.seqs, 0, new Uint32Array([0, n]));
        q.writeBuffer(this.rowSeq, 0, new Uint32Array(n));
        q.writeBuffer(this.tail, 0, new Uint32Array([n - 1]));
        const enc = this.device.createCommandEncoder();
        this.encode(enc, n, 1, n, 1);
        q.submit([enc.finish()]);
        return true;
    }

    encode(enc, rows, B, maxLen, nblk) {
        const pass = enc.beginComputePass();
        for (const o of this.ops) {
            if (this.skipKind === o.kind || this.skipKind === 'all') continue;      // profiling only: output is garbage
            const op = o.alt && o.alt.use(rows, B, maxLen) ? o.alt : o;
            for (const d of op.list ? op.list() : [op]) {
                pass.setPipeline(d.p); pass.setBindGroup(0, d.g);
                const [gx, gy, gz] = d.grid(rows, B, maxLen, nblk);
                pass.dispatchWorkgroups(gx, gy, gz);
            }
        }
        pass.end();
    }

    takeReadback() {
        if (this.readbackFree.length) return Promise.resolve(this.readbackFree.pop());
        return new Promise((resolve) => this.readbackWait.push(resolve));
    }

    giveReadback(rb) {
        const next = this.readbackWait.shift();
        if (next) next(rb); else this.readbackFree.push(rb);
    }

    // Up to two forwards may be in flight, so the GPU does not idle while the CPU prepares the next
    // one. Preparing and submitting must stay one at a time, in call order: every forward writes the
    // same input and activation buffers. Each has its own readback buffer; a third call waits for one.
    async forward(seqs) {
        const { device, H } = this;
        const B = seqs.length;
        const rows = seqs.reduce((a, s) => a + s.length, 0), maxLen = Math.max(...seqs.map((s) => s.length));
        if (maxLen > this.maxS || rows > this.maxRows || B > this.maxB) throw new Error(`batch ${B} seqs / ${rows} rows exceeds engine bounds ${this.maxRows} rows / ${this.maxS} seq / ${this.maxB} batch`);
        const before = this.turn;
        let done;
        this.turn = new Promise((resolve) => { done = resolve; });
        let rb = null;
        try {
            await before;
            rb = await this.takeReadback();
            const emb = new Float32Array(rows * H);
            let table = this.weights.emb, rowIds = seqs;
            if (this.table) { const t = await this.table.batch(seqs); table = t.emb; rowIds = t.seqs; }
            // Released during a wait: stop before writing to destroyed buffers.
            if (!this.weights) throw new Error('engine released');
            const seqMeta = new Uint32Array(B * 2), rowSeq = new Uint32Array(rows), tail = new Uint32Array(B), blk = [], scoff = new Uint32Array(B);
            let off = 0, so = 0;
            const seen = new Map();
            rowIds.forEach((ids, b) => {
                gatherEmbeddingsJina(table, ids, emb, off * H, seen);
                seqMeta[b * 2] = off; seqMeta[b * 2 + 1] = ids.length;
                rowSeq.fill(b, off, off + ids.length);
                tail[b] = off + ids.length - 1;
                for (let q0 = 0; q0 < ids.length; q0 += QB) blk.push(b, q0);
                scoff[b] = so; so += this.NH * ids.length * ids.length;
                off += ids.length;
            });
            const nblk = blk.length / 2;
            const q = device.queue;
            q.writeBuffer(this.x, 0, emb);
            q.writeBuffer(this.dims, 0, new Uint32Array([rows, B, nblk, 0]));
            q.writeBuffer(this.dimsT, 0, new Uint32Array([B, B, nblk, 0]));
            q.writeBuffer(this.seqs, 0, seqMeta);
            q.writeBuffer(this.rowSeq, 0, rowSeq);
            q.writeBuffer(this.tail, 0, tail);
            q.writeBuffer(this.qblk, 0, new Uint32Array(blk));
            q.writeBuffer(this.scoff, 0, scoff);

            const enc = device.createCommandEncoder();
            this.encode(enc, rows, B, maxLen, nblk);
            enc.copyBufferToBuffer(this.out, 0, rb, 0, B * H * 4);
            q.submit([enc.finish()]);
        } catch (e) {
            if (rb) this.giveReadback(rb);
            throw e;
        } finally {
            done();
        }
        let out;
        try {
            await rb.mapAsync(GPUMapMode.READ, 0, B * H * 4);
            out = new Float32Array(rb.getMappedRange(0, B * H * 4).slice(0));
            rb.unmap();
        } finally {
            this.giveReadback(rb);
        }
        const vecs = [];
        for (let b = 0; b < B; b++) {
            const v = out.subarray(b * H, (b + 1) * H);
            let n = 0; for (const x of v) n += x * x;
            n = Math.sqrt(n) || 1;
            vecs.push(Float32Array.from(v, (x) => x / n));
        }
        return vecs;
    }

    // Free this engine's buffers and keep the device (for the engine that replaces it). A
    // forward still in flight fails; the CPU weights are let go even if it never settles.
    release() {
        for (const b of this.buffers) b.destroy();
        this.buffers = []; this.ops = []; this.weights = null; this.table = null;
    }

    destroy() { this.device.destroy(); }
}

// Signed int4 table rows -> Float32 (no zero points). An index batch repeats many tokens, so a row
// already decoded in this call is copied.
export function gatherEmbeddingsJina(emb, ids, out, outOff = 0, seen = new Map()) {
    const { q, scales, hidden, blockSize } = emb;
    const sv = new DataView(scales.buffer, scales.byteOffset, scales.byteLength);
    const nBlocks = hidden / blockSize, rowBytes = hidden / 2, blkBytes = blockSize / 2;
    for (let i = 0; i < ids.length; i++) {
        const id = ids[i], ob = outOff + i * hidden, at = seen.get(id);
        if (at !== undefined) { out.copyWithin(ob, at, at + hidden); continue; }
        seen.set(id, ob);
        let o = ob, rb = id * rowBytes;
        for (let b = 0; b < nBlocks; b++) {
            const s = sv.getFloat32((id * nBlocks + b) * 4, true);
            for (const end = rb + blkBytes; rb < end; rb++) {
                const byte = q[rb];
                out[o++] = ((byte << 28) >> 28) * s;      // sign-extend each nibble
                out[o++] = ((byte << 24) >> 28) * s;
            }
        }
    }
    return out;
}
