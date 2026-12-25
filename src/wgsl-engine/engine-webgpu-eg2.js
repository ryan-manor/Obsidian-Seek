// Hand-written WebGPU encoder for google/embeddinggemma-2 (text tower): 24 layers, H=512, 4 query
// heads. Local layers: head dim 256, 2 KV heads; global layers (5, 11, 17, 23): head dim 512, 1 KV
// head. Per-head q/k/v RMSNorm, attention scale 1.0, GeGLU (gelu-tanh) MLP 2048, per-layer
// embeddings (PLE), layer scalars, mean pool, 512 -> 768 projection.
// Reference: research/wgsl-encoder/ref_numpy_eg2.py (same op order, same names).
// Design rules as in engine-webgpu.js.
//
// Differences from granite:
//  - RMSNORM adds the residual itself: EG2 normalizes the branch output, so a matmul can't
//    accumulate straight into x.
//  - The per-head q/k/v norm is the same kernel run in place over groups of D.
//  - The 512 -> 12288 PLE projection is never materialized (too big); each layer computes only its
//    own 512 columns through a weight-row offset.
//  - The gated load (inMode 1) is gelu_tanh(a) * b, for both GeGLU and the PLE gate.
//  - Weights may carry packed uint4 zero points or none (zp 8); chosen when the shader is built.
//  - The query matmul uses small tiles and splits K across threads (KSPLIT): on Apple desktop GPUs it
//    is limited by occupancy, not weight bandwidth. Re-tune TM / KSPLIT for phones.

import { gatherEmbeddingsEG2 } from './onnx-weights.js';

const WG = 64;      // matmul: output columns per workgroup
const TM = globalThis.__EG2_TM || 4;      // matmul: rows per workgroup tile (multiple of 4; the override is for tuning)
const BLK = 32;     // MatMulNBits block size (asserted at load)
const MAXS = 512;
const KSPLIT = globalThis.__EG2_KS || 4;  // K-segments per workgroup in the split matmul

const DIMS = /* wgsl */ `
struct Dims { rows: u32, S: u32, B: u32, pad: u32 };
@group(0) @binding(0) var<uniform> dims: Dims;
`;

// Packed-sequence metadata (all sequences back to back, no padding), written per forward:
// seqs[b] = (first row, length), rowSeq[r] = b, scoff[b] = where sequence b's NH x len x len
// score block starts.
const SEQ = /* wgsl */ `
@group(0) @binding(2) var<storage, read> seqs: array<vec2u>;
@group(0) @binding(3) var<storage, read> rowSeq: array<u32>;
`;

const GELU = /* wgsl */ `
// tanh's argument is clamped: some drivers evaluate tanh as (e^2a - 1) / (e^2a + 1),
// which is inf / inf = NaN once a passes ~44. tanh(+-10) is already +-1 in f32.
fn gelu(x: f32) -> f32 { return 0.5 * x * (1.0 + tanh(clamp(0.7978845608028654 * (x + 0.044715 * x * x * x), -10.0, 10.0))); }
`;

// y = x / sqrt(mean(x^2) + eps) * w over groups of D. One workgroup per group.
//   G     groups per row (1 for hidden-state norms; NH + 2*NKV for the q/k/v norm)
//   mode  0: y = n      1: y += n      2: y = (y + n) * scalar
//   oStride/oOff place the group in a wider output row (G == 1 only).
// inPlace: x and y are the same buffer (the q/k/v norm), bound once read_write.
const rmsnorm = (inPlace) => DIMS + /* wgsl */ `
struct P { D: u32, eps: f32, G: u32, mode: u32, oStride: u32, oOff: u32, scalar: f32, pad: u32 };
@group(0) @binding(1) var<uniform> p: P;
@group(0) @binding(2) var<storage, read> w: array<f32>;
${inPlace
        ? '@group(0) @binding(3) var<storage, read_write> y: array<f32>;'
        : '@group(0) @binding(3) var<storage, read> x: array<f32>;\n@group(0) @binding(4) var<storage, read_write> y: array<f32>;'}
var<workgroup> red: array<f32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let g = wid.x;
  if (g >= dims.rows * p.G) { return; }
  let base = g * p.D;
  var s = 0.0;
  for (var i = lid.x; i < p.D; i += 128u) { let v = ${inPlace ? 'y' : 'x'}[base + i]; s += v * v; }
  red[lid.x] = s; workgroupBarrier();
  for (var k = 64u; k > 0u; k >>= 1u) { if (lid.x < k) { red[lid.x] += red[lid.x + k]; } workgroupBarrier(); }
  let r = 1.0 / sqrt(red[0] / f32(p.D) + p.eps);
  let wb = (g % p.G) * p.D;
  ${inPlace
        ? 'for (var i = lid.x; i < p.D; i += 128u) { y[base + i] = y[base + i] * r * w[wb + i]; }'
        : `let ob = g * p.oStride + p.oOff;
  for (var i = lid.x; i < p.D; i += 128u) {
    let n = x[base + i] * r * w[wb + i];
    if (p.mode == 0u) { y[ob + i] = n; }
    else if (p.mode == 1u) { y[ob + i] += n; }
    else { y[ob + i] = (y[ob + i] + n) * p.scalar; }
  }`}
}`;

// Weight fetch shared by both matmul kernels. zp: packed uint4, one nibble per
// (row, block), low nibble first, rows padded to whole bytes (nb is even).
const wdecl = (hasZp) => /* wgsl */ `
struct P { N: u32, K: u32, nOff: u32, inMode: u32, oStride: u32, oOff: u32, pad0: u32, pad1: u32 };
@group(0) @binding(1) var<uniform> p: P;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read> wq: array<u32>;
@group(0) @binding(4) var<storage, read> sc: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;
${hasZp ? '@group(0) @binding(6) var<storage, read> zpq: array<u32>;' : ''}
fn zpOf(i: u32) -> f32 { ${hasZp ? 'return f32((zpq[i >> 3u] >> ((i & 7u) * 4u)) & 15u);' : 'return 8.0;'} }
fn loadX(r: u32, k: u32) -> f32 {
  if (p.inMode == 1u) { return gelu(x[r * 2u * p.K + k]) * x[r * 2u * p.K + p.K + k]; }
  return x[r * p.K + k];
}`;

// y[r, oOff + n] = x[r, :K] . W[nOff + n, :K], for query-sized row counts.
// Each weight block is decoded once per TM rows. KS > 1 also splits K: a workgroup owns WG/KS
// columns, each thread one (column, K-segment), and the partial sums meet in shared memory.
// Narrow, deep layers (o_proj, down_proj) would otherwise leave the GPU mostly idle.
const TQ = TM / 4;
const matmul = (hasZp, KS) => DIMS + GELU + wdecl(hasZp) + /* wgsl */ `
var<workgroup> xt: array<vec4f, ${KS * BLK * TQ}>;     // [split][k][row quad]
${KS > 1 ? `var<workgroup> part: array<vec4f, ${WG * TQ}>;` : ''}
@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let c = lid.x % ${WG / KS}u;
  let sp = lid.x / ${WG / KS}u;
  let n = wid.x * ${WG / KS}u + c;
  let r0 = wid.y * ${TM}u;
  let nbs = p.K / ${BLK * KS}u;                        // blocks per K-segment
  let wr = (p.nOff + n) * (p.K / ${BLK}u) + sp * nbs;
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
      let z = zpOf(wr + b);
      let wb = (wr + b) * 4u;
      let xb = sp * ${BLK * TQ}u;
      for (var j = 0u; j < 4u; j++) {
        let word = wq[wb + j];
        for (var e = 0u; e < 8u; e++) {
          let wv = (f32((word >> (e * 4u)) & 15u) - z) * s;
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
    if (r < dims.rows) { y[r * p.oStride + p.oOff + n] = acc[t / 4u][t % 4u]; }
  }
}`;

// Register-tiled variant for indexing-sized row counts (see engine-webgpu.js). Needs N % 64 == 0.
const MT = 64, NT = 64;
const matmulTiled = (hasZp) => DIMS + GELU + wdecl(hasZp) + /* wgsl */ `
var<workgroup> xs: array<vec4f, ${BLK * MT / 4}>;   // [k][row/4]
var<workgroup> ws: array<vec4f, ${BLK * NT / 4}>;   // [k][col/4]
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
      var z: vec4f;
      for (var q = 0u; q < 4u; q++) {
        let wr = (p.nOff + n0 + c4 * 4u + q) * nb + b;
        words[q] = wq[wr * 4u + j];
        s[q] = sc[wr];
        z[q] = zpOf(wr);
      }
      for (var e = 0u; e < 8u; e++) {
        let nib = vec4f((words >> vec4u(e * 4u)) & vec4u(15u)) - z;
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
      let o = r * p.oStride + p.oOff + n0 + tc * 4u;
      for (var c = 0u; c < 4u; c++) { y[o + c] = acc[i][c]; }
    }
  }
}`;

// Wider register tile: 64 rows x 128 columns per 128-thread workgroup, 8 x 8 outputs per thread.
// Halves how often each X element is staged again. Requires N % 128 == 0.
//   f32: staged 16 deep (half a weight block) to stay inside 16 KiB of shared memory.
//   f16 (needs 'shader-f16'): staged and multiplied in f16, which most GPUs run at twice the rate.
//   Products are summed in f16 only within one 32-term block, then added to an f32 accumulator;
//   measured EG2 values stay far below f16's maximum. The residual stream stays f32.
const MT2 = 64, NT2 = 128, KD = 16;
const accLines = (a) => Array.from({ length: 8 }, (_, i) => {
    const xv = (i < 4 ? 'xa' : 'xb') + '.' + 'xyzw'[i % 4];
    return `${a}[${i * 2}] += ${xv} * wa; ${a}[${i * 2 + 1}] += ${xv} * wb;`;
}).join('\n      ');
const tiledStore = /* wgsl */ `
  for (var i = 0u; i < 8u; i++) {
    let r = r0 + tr * 8u + i;
    if (r < dims.rows) {
      let o = r * p.oStride + p.oOff + n0 + tc * 8u;
      for (var c = 0u; c < 4u; c++) { y[o + c] = acc[i * 2u][c]; y[o + 4u + c] = acc[i * 2u + 1u][c]; }
    }
  }`;
const matmulTiled2 = (hasZp, f16) => (f16 ? 'enable f16;\n' : '') + DIMS + GELU + wdecl(hasZp) + /* wgsl */ `
var<workgroup> xs: array<${f16 ? 'vec4h' : 'vec4f'}, ${(f16 ? BLK : KD) * MT2 / 4}>;   // [k][row/4]
var<workgroup> ws: array<${f16 ? 'vec4h' : 'vec4f'}, ${(f16 ? BLK : KD) * NT2 / 4}>;   // [k][col/4]
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let n0 = wid.x * ${NT2}u;
  let r0 = wid.y * ${MT2}u;
  let nb = p.K / ${BLK}u;
  let tr = lid.x / 16u;
  let tc = lid.x % 16u;
  var acc: array<vec4f, 16>;
  for (var i = 0u; i < 16u; i++) { acc[i] = vec4f(0.0); }
  ${f16 ? `for (var b = 0u; b < nb; b++) {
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
      xs[k * ${MT2 / 4}u + r4] = vec4h(v);
    }
    {
      let c4 = lid.x / 4u;
      let j = lid.x % 4u;
      var words: vec4u;
      var s: vec4f;
      var z: vec4f;
      for (var q = 0u; q < 4u; q++) {
        let wr = (p.nOff + n0 + c4 * 4u + q) * nb + b;
        words[q] = wq[wr * 4u + j];
        s[q] = sc[wr];
        z[q] = zpOf(wr);
      }
      for (var e = 0u; e < 8u; e++) {
        let nib = vec4f((words >> vec4u(e * 4u)) & vec4u(15u)) - z;
        ws[(j * 8u + e) * ${NT2 / 4}u + c4] = vec4h(nib * s);
      }
    }
    workgroupBarrier();
    var pa: array<vec4h, 16>;
    for (var i = 0u; i < 16u; i++) { pa[i] = vec4h(0.0); }
    for (var k = 0u; k < ${BLK}u; k++) {
      let xa = xs[k * ${MT2 / 4}u + tr * 2u];
      let xb = xs[k * ${MT2 / 4}u + tr * 2u + 1u];
      let wa = ws[k * ${NT2 / 4}u + tc * 2u];
      let wb = ws[k * ${NT2 / 4}u + tc * 2u + 1u];
      ${accLines('pa')}
    }
    for (var i = 0u; i < 16u; i++) { acc[i] += vec4f(pa[i]); }
    workgroupBarrier();
  }` : `for (var h = 0u; h < nb * 2u; h++) {
    let b = h / 2u;
    for (var t = 0u; t < 2u; t++) {
      let idx = lid.x + t * 128u;
      let k = idx % ${KD}u;
      let r4 = idx / ${KD}u;
      let kg = h * ${KD}u + k;
      var v = vec4f(0.0);
      for (var q = 0u; q < 4u; q++) {
        let r = r0 + r4 * 4u + q;
        if (r < dims.rows) { v[q] = loadX(r, kg); }
      }
      xs[k * ${MT2 / 4}u + r4] = v;
    }
    {
      let c4 = lid.x / 4u;
      let j = lid.x % 4u;
      let wi = (h % 2u) * 2u + (j >> 1u);
      let sh = (j & 1u) * 16u;
      var words: vec4u;
      var s: vec4f;
      var z: vec4f;
      for (var q = 0u; q < 4u; q++) {
        let wr = (p.nOff + n0 + c4 * 4u + q) * nb + b;
        words[q] = wq[wr * 4u + wi];
        s[q] = sc[wr];
        z[q] = zpOf(wr);
      }
      for (var e = 0u; e < 4u; e++) {
        let nib = vec4f((words >> vec4u(sh + e * 4u)) & vec4u(15u)) - z;
        ws[(j * 4u + e) * ${NT2 / 4}u + c4] = nib * s;
      }
    }
    workgroupBarrier();
    for (var k = 0u; k < ${KD}u; k++) {
      let xa = xs[k * ${MT2 / 4}u + tr * 2u];
      let xb = xs[k * ${MT2 / 4}u + tr * 2u + 1u];
      let wa = ws[k * ${NT2 / 4}u + tc * 2u];
      let wb = ws[k * ${NT2 / 4}u + tc * 2u + 1u];
      ${accLines('acc')}
    }
    workgroupBarrier();
  }`}
${tiledStore}
}`;

// In-place rotate_half RoPE on the q and k heads of qkv [rows, (NH + 2*NKV) * D]
// (q heads, then k heads, are the first `heads` groups of D). Two tables, one per
// (head dim, theta): [maxS, D/2] of (cos, sin), precomputed on the CPU in f64.
const ROPE = DIMS + SEQ + /* wgsl */ `
struct P { heads: u32, D: u32, tableOff: u32, width: u32 };
@group(0) @binding(1) var<uniform> p: P;
@group(0) @binding(4) var<storage, read_write> qkv: array<f32>;
@group(0) @binding(5) var<storage, read> cs: array<vec2f>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let hlf = p.D / 2u;
  let perRow = p.heads * hlf;
  // 2-D dispatch: rows * perRow / 64 exceeds the 65535 per-dimension limit.
  let idx = (wid.y * 65535u + wid.x) * 64u + lid.x;
  if (idx >= dims.rows * perRow) { return; }
  let r = idx / perRow;
  let rem = idx % perRow;
  let hd = rem / hlf;
  let i = rem % hlf;
  let t = cs[p.tableOff + (r - seqs[rowSeq[r]].x) * hlf + i];
  let base = r * p.width + hd * p.D;
  let a = qkv[base + i];
  let b = qkv[base + i + hlf];
  qkv[base + i] = a * t.x - b * t.y;
  qkv[base + i + hlf] = b * t.x + a * t.y;
}`;

// One workgroup per (query row, query head). Scale is 1.0 (q and k are normalized per head), and
// query head h reads KV head h / (NH / NKV). At S <= 512 the sliding window masks nothing, so every
// layer is full attention.
const ATTN = DIMS + SEQ + /* wgsl */ `
struct P { NH: u32, NKV: u32, D: u32, pad: u32 };
@group(0) @binding(1) var<uniform> p: P;
@group(0) @binding(4) var<storage, read> qkv: array<f32>;
@group(0) @binding(5) var<storage, read_write> o: array<f32>;
var<workgroup> sc: array<f32, ${MAXS}>;
var<workgroup> red: array<f32, 64>;
var<workgroup> q: array<f32, 512>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let r = wid.x;
  let hd = wid.y;
  if (r >= dims.rows) { return; }
  let sq = seqs[rowSeq[r]];
  let len = sq.y;
  let D = p.D;
  let width = (p.NH + 2u * p.NKV) * D;
  let g = hd / (p.NH / p.NKV);
  let ko = p.NH * D + g * D;
  let vo = (p.NH + p.NKV) * D + g * D;
  for (var i = lid.x; i < D; i += 64u) { q[i] = qkv[r * width + hd * D + i]; }
  workgroupBarrier();
  var mx = -3.0e38;
  for (var j = lid.x; j < len; j += 64u) {
    let kb = (sq.x + j) * width + ko;
    var d = 0.0;
    for (var e = 0u; e < D; e++) { d += q[e] * qkv[kb + e]; }
    sc[j] = d;
    mx = max(mx, d);
  }
  red[lid.x] = mx; workgroupBarrier();
  for (var k = 32u; k > 0u; k >>= 1u) { if (lid.x < k) { red[lid.x] = max(red[lid.x], red[lid.x + k]); } workgroupBarrier(); }
  let m = red[0];
  workgroupBarrier();
  var sum = 0.0;
  for (var j = lid.x; j < len; j += 64u) { let e = exp(sc[j] - m); sc[j] = e; sum += e; }
  red[lid.x] = sum; workgroupBarrier();
  for (var k = 32u; k > 0u; k >>= 1u) { if (lid.x < k) { red[lid.x] += red[lid.x + k]; } workgroupBarrier(); }
  let inv = 1.0 / red[0];
  workgroupBarrier();
  for (var d = lid.x; d < D; d += 64u) {
    var acc = 0.0;
    for (var j = 0u; j < len; j++) { acc += sc[j] * qkv[(sq.x + j) * width + vo + d]; }
    o[r * p.NH * D + hd * D + d] = acc * inv;
  }
}`;

// Tiled attention for indexing-sized inputs. Head dims of 256 / 512 don't fit in registers, so
// granite's flash kernel is out; use two register-tiled GEMMs around a row softmax instead:
//   'score': sc[b, h, i, j] = q[i, :D] . k[j, :D]     (i, j < len of sequence b)
//   softmax over j < len (in place)
//   'mix':   o[i, :D]    = sc[b, h, i, :len] . v[:len, :D]
const attnGemm = (kind) => DIMS + /* wgsl */ `
struct P { NH: u32, NKV: u32, D: u32, pad: u32 };
@group(0) @binding(1) var<uniform> p: P;
@group(0) @binding(2) var<storage, read> seqs: array<vec2u>;
@group(0) @binding(3) var<storage, read> scoff: array<u32>;
@group(0) @binding(4) var<storage, read> qkv: array<f32>;
${kind === 'score'
        ? '@group(0) @binding(5) var<storage, read_write> sc: array<f32>;'
        : '@group(0) @binding(5) var<storage, read> sc: array<f32>;\n@group(0) @binding(6) var<storage, read_write> o: array<f32>;'}
var<workgroup> xs: array<vec4f, ${BLK * MT / 4}>;   // [k][row/4]
var<workgroup> ws: array<vec4f, ${BLK * NT / 4}>;   // [k][col/4]
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let D = p.D;
  let b = wid.z / p.NH;
  let hd = wid.z % p.NH;
  if (b >= dims.B) { return; }
  let sq = seqs[b];
  let len = sq.y;
  let width = (p.NH + 2u * p.NKV) * D;
  let g = hd / (p.NH / p.NKV);
  let qo = hd * D;
  let ko = p.NH * D + g * D;
  let vo = (p.NH + p.NKV) * D + g * D;
  let n0 = wid.x * ${NT}u;
  let r0 = wid.y * ${MT}u;
  let tr = lid.x / 16u;
  let tc = lid.x % 16u;
  let K = ${kind === 'score' ? 'D' : 'len'};
  let N = ${kind === 'score' ? 'len' : 'D'};
  if (r0 >= len || n0 >= N) { return; }   // uniform per workgroup: grid is sized by the longest sequence
  let base = scoff[b] + hd * len * len;
  var acc: array<vec4f, 8>;
  for (var i = 0u; i < 8u; i++) { acc[i] = vec4f(0.0); }
  for (var k0 = 0u; k0 < K; k0 += ${BLK}u) {
    for (var t = 0u; t < 4u; t++) {
      let idx = lid.x + t * 128u;
      let k = k0 + idx % ${BLK}u;
      let q4 = idx / ${BLK}u;
      var a = vec4f(0.0);
      var w = vec4f(0.0);
      if (k < K) {
        for (var q = 0u; q < 4u; q++) {
          let i = r0 + q4 * 4u + q;
          let n = n0 + q4 * 4u + q;
          ${kind === 'score'
        ? `if (i < len) { a[q] = qkv[(sq.x + i) * width + qo + k]; }
          if (n < len) { w[q] = qkv[(sq.x + n) * width + ko + k]; }`
        : `if (i < len) { a[q] = sc[base + i * len + k]; }
          w[q] = qkv[(sq.x + k) * width + vo + n];`}
        }
      }
      xs[(idx % ${BLK}u) * ${MT / 4}u + q4] = a;
      ws[(idx % ${BLK}u) * ${NT / 4}u + q4] = w;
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
        ${kind === 'score' ? 'sc[base + r * len + n] = acc[i][c];' : 'o[(sq.x + r) * p.NH * D + hd * D + n] = acc[i][c];'}
      }
    }
  }
}`;

// Row softmax over sequence b's score block, in place. One workgroup per (row, head).
const ATTN_SOFTMAX = DIMS + SEQ + /* wgsl */ `
struct P { NH: u32, NKV: u32, D: u32, pad: u32 };
@group(0) @binding(1) var<uniform> p: P;
@group(0) @binding(4) var<storage, read> scoff: array<u32>;
@group(0) @binding(5) var<storage, read_write> sc: array<f32>;
var<workgroup> red: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let r = wid.x;
  if (r >= dims.rows) { return; }
  let b = rowSeq[r];
  let sq = seqs[b];
  let len = sq.y;
  let base = scoff[b] + (wid.y * len + (r - sq.x)) * len;
  _ = p.NH;                        // keeps the shared attention uniform in the auto layout
  var mx = -3.0e38;
  for (var j = lid.x; j < len; j += 64u) { mx = max(mx, sc[base + j]); }
  red[lid.x] = mx; workgroupBarrier();
  for (var k = 32u; k > 0u; k >>= 1u) { if (lid.x < k) { red[lid.x] = max(red[lid.x], red[lid.x + k]); } workgroupBarrier(); }
  let m = red[0];
  workgroupBarrier();
  var sum = 0.0;
  for (var j = lid.x; j < len; j += 64u) { let e = exp(sc[base + j] - m); sc[base + j] = e; sum += e; }
  red[lid.x] = sum; workgroupBarrier();
  for (var k = 32u; k > 0u; k >>= 1u) { if (lid.x < k) { red[lid.x] += red[lid.x + k]; } workgroupBarrier(); }
  let inv = 1.0 / red[0];
  for (var j = lid.x; j < len; j += 64u) { sc[base + j] *= inv; }
}`;

// Mean over each sequence's tokens. The 512 -> 768 projection is linear, so it runs after this, on B
// rows.
const MEANPOOL = DIMS + /* wgsl */ `
struct P { H: u32, pad0: u32, pad1: u32, pad2: u32 };
@group(0) @binding(1) var<uniform> p: P;
@group(0) @binding(2) var<storage, read> seqs: array<vec2u>;
@group(0) @binding(3) var<storage, read> x: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let b = wid.x;
  if (b >= dims.B) { return; }
  let sq = seqs[b];
  let len = sq.y;
  for (var d = lid.x; d < p.H; d += 64u) {
    var acc = 0.0;
    for (var j = 0u; j < len; j++) { acc += x[(sq.x + j) * p.H + d]; }
    y[b * p.H + d] = acc / f32(max(len, 1u));
  }
}`;

export const EG2_PROMPTS = { query: 'task: search result | query: ', document: 'title: none | text: ' };

export class WgslEncoderEG2 {
    // weights: loadEG2Weights() result. maxRows bounds the packed rows (sum of sequence lengths);
    // maxB bounds B. table: a TokenTable (token-table.js), required when weights.emb is lazy.
    static async create(weights, { device, maxRows = 128, maxS = 128, maxB = 16, ksMinK = 512, table = null } = {}) {
        if (weights.emb.lazy && !table) throw new Error('lazy token table needs a TokenTable');
        if (!device) {
            const adapter = await navigator.gpu?.requestAdapter();
            if (!adapter) throw new Error('WebGPU adapter unavailable');
            device = await adapter.requestDevice();
        }
        const e = new WgslEncoderEG2();
        e.ksMinK = ksMinK;
        e.table = table;
        e.init(device, weights, maxRows, maxS, maxB);
        return e;
    }

    init(device, weights, maxRows, maxS, maxB) {
        const H = weights.emb.hidden, L = weights.layers.length, NH = weights.layers[0].Wo.K / weights.layers[0].D;
        const E = weights.ep.N, I2 = weights.layers[0].Wgu.N;
        if (maxS > MAXS) throw new Error('maxS > ' + MAXS);
        this.device = device; this.weights = weights;
        this.H = H; this.E = E; this.NH = NH; this.maxRows = maxRows; this.maxS = maxS; this.maxB = maxB;
        const hasZp = !!weights.ep.zp;
        const S_ = GPUBufferUsage.STORAGE, CD = GPUBufferUsage.COPY_DST, CS = GPUBufferUsage.COPY_SRC;
        let gpuBytes = 0;
        const buf = (size, usage) => { gpuBytes += size; return device.createBuffer({ size: Math.max(16, size), usage }); };
        const upload = (bytes, usage = S_ | CD) => {
            const n = (bytes.byteLength + 3) & ~3;          // zp rows can be 2 mod 4
            const b = buf(n, usage);
            if (n === bytes.byteLength) device.queue.writeBuffer(b, 0, bytes.buffer, bytes.byteOffset, bytes.byteLength);
            else { const p = new Uint8Array(n); p.set(bytes); device.queue.writeBuffer(b, 0, p); }
            return b;
        };
        // [type, value] list: 'u' u32, 'f' f32
        const uni = (fields) => {
            const ab = new ArrayBuffer(Math.max(16, fields.length * 4)), dv = new DataView(ab);
            fields.forEach(([t, v], i) => (t === 'f' ? dv.setFloat32(i * 4, v, true) : dv.setUint32(i * 4, v, true)));
            const b = buf(ab.byteLength, GPUBufferUsage.UNIFORM | CD);
            device.queue.writeBuffer(b, 0, ab);
            return b;
        };
        const u = (v) => ['u', v], f = (v) => ['f', v];

        // activations: allocated once, never grown
        const maxW = Math.max(...weights.layers.map((Lw) => Lw.Wqkv.N));
        const maxA = Math.max(...weights.layers.map((Lw) => Lw.Wo.K));
        this.dims = buf(16, GPUBufferUsage.UNIFORM | CD);
        this.dimsB = buf(16, GPUBufferUsage.UNIFORM | CD);    // rows = B, for the pooled projection
        this.x = buf(maxRows * H * 4, S_ | CD);
        this.x0 = buf(maxRows * H * 4, S_ | CD);              // token embeddings, kept for PLE
        this.h = buf(maxRows * H * 4, S_);
        this.t = buf(maxRows * H * 4, S_);
        this.qkv = buf(maxRows * maxW * 4, S_);
        this.att = buf(maxRows * maxA * 4, S_);
        this.u = buf(maxRows * I2 * 4, S_);
        this.pg = buf(maxRows * 2 * H * 4, S_);               // [gate | ple slice]
        this.sc = buf(maxRows * maxS * NH * 4, S_);           // packed scores: sum of NH * len^2 <= rows * maxS * NH
        this.seqs = buf(maxB * 8, S_ | CD);
        this.rowSeq = buf(maxRows * 4, S_ | CD);
        this.scoff = buf(maxB * 4, S_ | CD);
        this.pooled = buf(maxB * H * 4, S_);
        this.out = buf(maxB * E * 4, S_ | CS);
        this.readback = device.createBuffer({ size: maxB * E * 4, usage: GPUBufferUsage.MAP_READ | CD });
        const activationBytes = gpuBytes;

        const ropeOff = new Map(), parts = [];
        let off = 0;
        for (const Lw of weights.layers) {
            const key = Lw.D + ':' + Lw.global;
            if (ropeOff.has(key)) continue;
            const D = Lw.D, half = D / 2, theta = Lw.global ? 1e6 : 1e4, tbl = new Float32Array(maxS * half * 2);
            for (let pos = 0; pos < maxS; pos++) for (let i = 0; i < half; i++) {
                const fr = pos / Math.pow(theta, (2 * i) / D);
                tbl[(pos * half + i) * 2] = Math.cos(fr); tbl[(pos * half + i) * 2 + 1] = Math.sin(fr);
            }
            ropeOff.set(key, off); off += maxS * half; parts.push(tbl);
        }
        const all = new Float32Array(off * 2);
        parts.reduce((o, p) => (all.set(p, o), o + p.length), 0);
        this.rope = upload(new Uint8Array(all.buffer));

        const pipe = (code) => device.createComputePipeline({
            layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint: 'main' },
        });
        const P = { rn: pipe(rmsnorm(false)), rnI: pipe(rmsnorm(true)), mm: pipe(matmul(hasZp, 1)), mmK: pipe(matmul(hasZp, KSPLIT)), mmT: pipe(matmulTiled(hasZp)), mmT2: pipe(matmulTiled2(hasZp, false)),
            mmT3: device.features.has('shader-f16') ? pipe(matmulTiled2(hasZp, true)) : null,
            rope: pipe(ROPE), attn: pipe(ATTN), pool: pipe(MEANPOOL),
            score: pipe(attnGemm('score')), soft: pipe(ATTN_SOFTMAX), mix: pipe(attnGemm('mix')) };
        const bg = (pl, bufs) => device.createBindGroup({
            layout: pl.getBindGroupLayout(0),
            entries: bufs.map((b, i) => ({ binding: i, resource: { buffer: b } })),
        });
        const wcache = new Map();
        const wbuf = (bytes) => { if (!wcache.has(bytes)) wcache.set(bytes, upload(bytes)); return wcache.get(bytes); };

        const ops = [];
        // norm: inBuf -> outBuf (mode 0 write, 1 add, 2 add then * scalar)
        const rnOp = (inBuf, w, outBuf, { eps = weights.eps, mode = 0, scalar = 1, oStride = H, oOff = 0, dims = this.dims } = {}) => ops.push({
            kind: 'norm', p: P.rn, g: bg(P.rn, [dims, uni([u(H), f(eps), u(1), u(mode), u(oStride), u(oOff), f(scalar), u(0)]), wbuf(new Uint8Array(w.buffer)), inBuf, outBuf]),
            grid: (rows) => [rows, 1, 1],
        });
        const mmOp = (inBuf, W, outBuf, { inMode = 0, N = W.N, nOff = 0, oStride = N, oOff = 0, dims = this.dims, small = false } = {}) => {
            if (W.bs !== BLK) throw new Error('block size ' + W.bs);
            if (N % NT !== 0) throw new Error('N % ' + NT + ' != 0: ' + N);
            if (hasZp !== !!W.zp) throw new Error('mixed zero-point / symmetric weights');
            const bufs = [dims, uni([u(N), u(W.K), u(nOff), u(inMode), u(oStride), u(oOff), u(0), u(0)]), inBuf, wbuf(W.q), wbuf(W.scales), outBuf];
            if (hasZp) bufs.push(wbuf(W.zp));
            // split K where the layer is deep (ksMinK = Infinity disables)
            const split = W.K >= this.ksMinK;
            const pl = split ? P.mmK : P.mm, cw = split ? WG / KSPLIT : WG;
            const op = { kind: 'matmul', p: pl, g: bg(pl, bufs), grid: (rows) => [Math.ceil(N / cw), Math.ceil(rows / TM), 1] };
            if (!small) {
                // 1: 64x64 f32; 2: 64x128 f32; 3: 64x128 f16, the fastest (2 without shader-f16)
                const t1 = { p: P.mmT, g: bg(P.mmT, bufs), grid: (rows) => [N / NT, Math.ceil(rows / MT), 1] };
                const t2 = N % NT2 === 0 ? { p: P.mmT2, g: bg(P.mmT2, bufs), grid: (rows) => [N / NT2, Math.ceil(rows / MT2), 1] } : t1;
                const t3 = P.mmT3 && N % NT2 === 0 ? { p: P.mmT3, g: bg(P.mmT3, bufs), grid: t2.grid } : t2;
                op.alt = { use: (rows) => rows >= this.tiledMinRows, pick: () => (this.tile === 1 ? t1 : this.tile === 2 ? t2 : t3) };
            }
            ops.push(op);
        };

        weights.layers.forEach((Lw, l) => {
            const { D, NKV } = Lw, G = NH + 2 * NKV, width = G * D, heads = NH + NKV;
            rnOp(this.x, Lw.inNorm, this.h);
            mmOp(this.h, Lw.Wqkv, this.qkv);
            ops.push({ kind: 'norm', p: P.rnI, g: bg(P.rnI, [this.dims, uni([u(D), f(weights.eps), u(G), u(0), u(0), u(0), f(1), u(0)]), wbuf(new Uint8Array(Lw.qkvNorm.buffer)), this.qkv]),
                grid: (rows) => [rows * G, 1, 1] });
            ops.push({ kind: 'rope', p: P.rope, g: bg(P.rope, [this.dims, uni([u(heads), u(D), u(ropeOff.get(D + ':' + Lw.global)), u(width)]), this.seqs, this.rowSeq, this.qkv, this.rope]),
                grid: (rows) => { const n = Math.ceil(rows * heads * (D / 2) / 64); return [Math.min(n, 65535), Math.ceil(n / 65535), 1]; } });
            const aU = uni([u(NH), u(NKV), u(D), u(0)]), t64 = (S) => Math.ceil(S / 64);
            ops.push({ kind: 'attn', p: P.attn, g: bg(P.attn, [this.dims, aU, this.seqs, this.rowSeq, this.qkv, this.att]),
                grid: (rows) => [rows, NH, 1],
                // long sequences (indexing)
                seq: { use: (rows, S) => S >= this.tiledMinS, ops: [
                    { p: P.score, g: bg(P.score, [this.dims, aU, this.seqs, this.scoff, this.qkv, this.sc]), grid: (rows, S, B) => [t64(S), t64(S), B * NH] },
                    { p: P.soft, g: bg(P.soft, [this.dims, aU, this.seqs, this.rowSeq, this.scoff, this.sc]), grid: (rows) => [rows, NH, 1] },
                    { p: P.mix, g: bg(P.mix, [this.dims, aU, this.seqs, this.scoff, this.qkv, this.sc, this.att]), grid: (rows, S, B) => [D / 64, t64(S), B * NH] },
                ] } });
            mmOp(this.att, Lw.Wo, this.t);
            rnOp(this.t, Lw.postAttn, this.x, { mode: 1 });
            rnOp(this.x, Lw.preFf, this.h);
            mmOp(this.h, Lw.Wgu, this.u);
            mmOp(this.u, Lw.Wdown, this.t, { inMode: 1 });
            rnOp(this.t, Lw.postFf, this.x, { mode: 1 });
            // PLE: x = (x + norm(gelu(x Wgate^T) * ple_l . Wproj^T)) * layer_scalar,
            //      ple_l = norm_{pleEps}(x0 . Wple[l*H:(l+1)*H]^T)
            // pleIdx: the layer's index in the source model when a subset is loaded
            mmOp(this.x0, weights.ple, this.t, { N: H, nOff: (Lw.pleIdx ?? l) * H });
            rnOp(this.t, weights.pleNorm, this.pg, { eps: weights.pleEps, oStride: 2 * H, oOff: H });
            mmOp(this.x, Lw.Wgate, this.pg, { oStride: 2 * H });
            mmOp(this.pg, Lw.Wproj, this.t, { inMode: 1 });
            rnOp(this.t, Lw.pleNorm, this.x, Lw.scalar === null ? { mode: 1 } : { mode: 2, scalar: Lw.scalar });
        });
        rnOp(this.x, weights.finalNorm, this.h, { eps: weights.finalEps });
        ops.push({ kind: 'pool', p: P.pool, g: bg(P.pool, [this.dims, uni([u(H), u(0), u(0), u(0)]), this.seqs, this.h, this.pooled]),
            grid: (rows, S, B) => [B, 1, 1] });
        mmOp(this.pooled, weights.ep, this.out, { dims: this.dimsB, small: true });
        { const g0 = ops[ops.length - 1].grid; ops[ops.length - 1].grid = (rows, S, B) => g0(B); }
        this.ops = ops;
        this.tiledMinRows = 192;  // rows at/above which matmuls use a register-tiled kernel
        this.tile = 3;            // see mmOp
        this.f16 = !!P.mmT3;
        this.tiledMinS = 64;      // S at/above which attention uses the GEMM path
        this.stats = { gpuBytes, activationBytes, weightBytes: gpuBytes - activationBytes, dispatches: ops.length, hasZp, layers: L };
    }

    // seqs: token-id arrays (prompted, truncated), packed into one pass. Returns B unit
    // Float32Array(dim); dim < 768 is the Matryoshka prefix.
    async embed(seqs, dim = this.E) {
        const { device, H, E } = this;
        const B = seqs.length, S = Math.max(...seqs.map((s) => s.length));
        const rows = seqs.reduce((a, s) => a + s.length, 0);
        if (S > this.maxS || rows > this.maxRows || B > this.maxB) throw new Error(`batch ${B} seqs / ${rows} rows exceeds engine bounds ${this.maxRows} rows / ${this.maxS} seq / ${this.maxB} batch`);
        const emb = new Float32Array(rows * H);
        let table = this.weights.emb, rowIds = seqs;
        if (this.table) { const t = await this.table.batch(seqs); table = t.emb; rowIds = t.seqs; }
        const seqMeta = new Uint32Array(B * 2), rowSeq = new Uint32Array(rows), scoff = new Uint32Array(B);
        let off = 0, so = 0;
        rowIds.forEach((ids, b) => {
            gatherEmbeddingsEG2(table, ids, emb, off * H);
            seqMeta[b * 2] = off; seqMeta[b * 2 + 1] = ids.length;
            rowSeq.fill(b, off, off + ids.length);
            scoff[b] = so; so += this.NH * ids.length * ids.length;
            off += ids.length;
        });
        const q = device.queue;
        q.writeBuffer(this.x, 0, emb);
        q.writeBuffer(this.x0, 0, emb);
        q.writeBuffer(this.dims, 0, new Uint32Array([rows, S, B, 0]));
        q.writeBuffer(this.dimsB, 0, new Uint32Array([B, 1, B, 0]));
        q.writeBuffer(this.seqs, 0, seqMeta);
        q.writeBuffer(this.rowSeq, 0, rowSeq);
        q.writeBuffer(this.scoff, 0, scoff);

        const enc = device.createCommandEncoder();
        const pass = enc.beginComputePass();
        for (const o of this.ops) {
            if (this.skipKind === o.kind || this.skipKind === 'all') continue;      // profiling only: output is garbage
            const list = o.seq && o.seq.use(rows, S) ? o.seq.ops : [o.alt && o.alt.use(rows, S) ? o.alt.pick() : o];
            for (const op of list) {
                pass.setPipeline(op.p); pass.setBindGroup(0, op.g);
                const [gx, gy, gz] = op.grid(rows, S, B);
                pass.dispatchWorkgroups(gx, gy, gz);
            }
        }
        pass.end();
        enc.copyBufferToBuffer(this.out, 0, this.readback, 0, B * E * 4);
        device.queue.submit([enc.finish()]);
        await this.readback.mapAsync(GPUMapMode.READ, 0, B * E * 4);
        const out = new Float32Array(this.readback.getMappedRange(0, B * E * 4).slice(0));
        this.readback.unmap();
        const vecs = [];
        for (let b = 0; b < B; b++) {
            const v = out.subarray(b * E, b * E + dim);
            let n = 0; for (const x of v) n += x * x;
            n = Math.sqrt(n) || 1;
            vecs.push(Float32Array.from(v, (x) => x / n));
        }
        return vecs;
    }

    destroy() { this.device.destroy(); }
}
