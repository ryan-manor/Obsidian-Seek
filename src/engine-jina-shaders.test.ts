// The Jina engine's shaders against the buffers bound to them, on a stub device. WebGPU
// does not check element types: f16 bytes bound to an f32 array validate and give wrong
// vectors. Real vectors are checked in a browser (research/wgsl-encoder), not here.
import { describe, it, expect, beforeAll } from 'vitest';
// @ts-expect-error — plain JS engine source, no declaration file.
import { WgslEncoderJina } from './wgsl-engine/engine-webgpu-jina.js';

interface Buf { size: number; destroyed: boolean; destroy(): void }
interface Group { code: string; bufs: Buf[] }
type Engine = Record<'x' | 'xT' | 'qkv' | 'att' | 'attT' | 'u' | 'uT' | 'sc' | 'out', Buf> & { act16: boolean; release(): void; weights: unknown; ops: { p: { code: string }; g: Group }[] };

const H = 128, I = 256;
const mat = (N: number, K: number) => ({ N, K, bs: 32, q: new Uint8Array(N * K / 2), scales: new Uint8Array(N * K / 32 * 4) });
const weights = (gu = 2 * I) => ({
    emb: { hidden: H }, eps: 1e-5, ropeTheta: 1e6, finalNorm: new Float32Array(H),
    layers: [0, 1].map(() => ({ inNorm: new Float32Array(H), postNorm: new Float32Array(H), Wqkv: mat(3 * H, H), Wo: mat(H, H), Wgu: mat(gu, H), Wdown: mat(H, gu / 2) })),
});
function stub(f16: boolean) {
    const buffers: Buf[] = [], groups: Group[] = [], codes: string[] = [];
    const device = {
        features: new Set(f16 ? ['shader-f16'] : []),
        queue: { writeBuffer() {} },
        createBuffer: ({ size }: { size: number }) => { const b: Buf = { size, destroyed: false, destroy() { b.destroyed = true; } }; buffers.push(b); return b; },
        createShaderModule: ({ code }: { code: string }) => { codes.push(code); return { code }; },
        createComputePipeline: ({ compute }: { compute: { module: { code: string } } }) => ({ code: compute.module.code, getBindGroupLayout: () => compute.module.code }),
        createBindGroup: ({ layout, entries }: { layout: string; entries: { resource: { buffer: Buf } }[] }) => { const g = { code: layout, bufs: entries.map(e => e.resource.buffer) }; groups.push(g); return g; },
    };
    return { device, buffers, groups, codes };
}
const build = async (f16: boolean, opts: object = {}, w = weights()) => {
    const s = stub(f16);
    const enc = await WgslEncoderJina.create(w, { device: s.device, maxRows: 512, maxS: 512, maxB: 32, ...opts }) as Engine;
    return { ...s, enc };
};
// Scalar type each storage binding of a shader reads its buffer as.
const bindings = (code: string): Map<number, string> => {
    const out = new Map<number, string>();
    for (const m of code.matchAll(/@binding\((\d+)\) var<storage[^>]*> \w+: array<(\w+)>/g)) {
        out.set(+m[1], /^(f16|vec\dh)$/.test(m[2]) ? 'f16' : /^(f32|vec\df)$/.test(m[2]) ? 'f32' : /^(u32|vec\du)$/.test(m[2]) ? 'u32' : m[2]);
    }
    return out;
};
const typesOf = (groups: Group[], b: Buf): string[] =>
    [...new Set(groups.flatMap(g => g.bufs.flatMap((x, i) => (x === b ? [bindings(g.code).get(i) ?? 'uniform'] : []))))];

describe('Jina engine shaders and buffers', () => {
    beforeAll(() => { Object.assign(globalThis, { GPUBufferUsage: { STORAGE: 128, COPY_DST: 8, COPY_SRC: 4, UNIFORM: 64, MAP_READ: 1 } }); });

    for (const [name, f16, opts, want] of [
        ['f16 activations', true, {}, 'f16'], ['f32 activations on an f16 device', true, { act16: false }, 'f32'], ['a device without shader-f16', false, {}, 'f32'],
    ] as const) {
        it(`${name}: every shader reads a buffer as the type the others do`, async () => {
            const { enc, groups, buffers } = await build(f16, opts);
            expect(enc.act16).toBe(want === 'f16');
            for (const b of buffers) expect(typesOf(groups, b).length).toBeLessThanOrEqual(1);
            for (const k of ['qkv', 'att', 'attT', 'u', 'uT', 'sc'] as const) expect([k, typesOf(groups, enc[k])]).toEqual([k, [want]]);
            for (const k of ['x', 'xT', 'out'] as const) expect([k, typesOf(groups, enc[k])]).toEqual([k, ['f32']]);
            const by = want === 'f16' ? 2 : 4;
            expect([enc.qkv.size, enc.att.size, enc.u.size, enc.sc.size]).toEqual([512 * 3 * H * by, 512 * H * by, 512 * 2 * I * by, 512 * 512 * 2 * by]);
            expect([enc.attT.size, enc.uT.size, enc.x.size]).toEqual([32 * H * by, 32 * 2 * I * by, 512 * H * 4]);
        });
    }
    it('f16 appears only behind the enable directive, and never without the feature', async () => {
        for (const c of (await build(true)).codes) expect(/\bf16\b|vec\dh/.test(c.replace('enable f16;', ''))).toBe(c.startsWith('enable f16;'));
        for (const c of (await build(false)).codes) expect(c).not.toMatch(/f16|vec\dh/);
    });
    it('release() destroys every buffer, the readbacks included, and lets the weights go', async () => {
        const { enc, buffers } = await build(true);
        enc.release();
        expect(buffers.every(b => b.destroyed)).toBe(true);
        expect([enc.weights, enc.ops]).toEqual([null, []]);
    });
    it('a matrix the f16 tile cannot run: f16 refuses and frees its buffers, f32 builds', async () => {
        const s = stub(true), w = weights(2 * 96);
        await expect(WgslEncoderJina.create(w, { device: s.device })).rejects.toThrow('N % 128');
        expect(s.buffers.length > 0 && s.buffers.every(b => b.destroyed)).toBe(true);
        expect((await build(true, { act16: false }, w)).enc.act16).toBe(false);
    });
});
