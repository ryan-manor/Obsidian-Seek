// WgslEncoderJina.forward with a stub device: two forwards in flight, submitted in call
// order, each read back from its own buffer; a third waits for a buffer; a failure on any
// step hands the buffer back and lets the next forward run. Real vectors are checked in a
// browser (research/wgsl-encoder), not here.
import { describe, it, expect } from 'vitest';
// @ts-expect-error — plain JS engine source, no declaration file.
import { WgslEncoderJina } from './wgsl-engine/engine-webgpu-jina.js';

const H = 64;
interface Rb { id: number; map: { resolve(): void; reject(e: Error): void } | null; value: number }
function mk(opts: { table?: { batch(seqs: number[][]): Promise<unknown> } } = {}) {
    Object.assign(globalThis, { GPUMapMode: { READ: 1 } });
    const log: string[] = [];
    let submits = 0;
    const rbs: Rb[] = [0, 1].map(id => ({ id, map: null, value: 0 }));
    const readback = (rb: Rb) => ({
        rb,
        mapAsync: () => new Promise<void>((resolve, reject) => { rb.map = { resolve, reject }; }),
        getMappedRange: (_o: number, n: number) => new Float32Array(n / 4).fill(rb.value).buffer,
        unmap() { rb.map = null; },
    });
    const emb = { q: new Uint8Array(16 * H / 2).fill(0x11), scales: new Uint8Array(new Float32Array(16 * 2).fill(1).buffer), hidden: H, blockSize: 32 };
    const enc = Object.create(WgslEncoderJina.prototype) as Record<string, unknown> & { embed(s: number[][]): Promise<Float32Array[]> };
    Object.assign(enc, {
        device: {
            queue: { writeBuffer() {}, submit() { log.push(`submit${submits++}`); } },
            createCommandEncoder: () => ({
                beginComputePass: () => ({ setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }),
                // The pass's result is whatever number it was submitted as.
                copyBufferToBuffer: (_s: unknown, _o: number, dst: { rb: Rb }) => { dst.rb.value = submits + 1; log.push(`copy->rb${dst.rb.id}`); },
                finish: () => null,
            }),
        },
        ops: [], H, NH: 1, maxS: 512, maxRows: 2048, maxB: 32,
        weights: { emb }, table: opts.table ?? null,
        inFlight: 0, lastUse: -Infinity,
        readbackFree: rbs.map(readback), readbackWait: [], turn: Promise.resolve(),
    });
    return { enc, log, rbs };
}
const settle = (): Promise<void> => new Promise(r => setTimeout(r, 0));

describe('WgslEncoderJina.forward', () => {
    it('submits a second forward while the first is read back, and holds a third for a buffer', async () => {
        const { enc, log, rbs } = mk();
        const a = enc.embed([[1, 2, 3]]), b = enc.embed([[4, 5]]), c = enc.embed([[6]]);
        await settle();
        expect(log.filter(l => l.startsWith('submit'))).toEqual(['submit0', 'submit1']);
        const [first, second] = log.filter(l => l.startsWith('copy')).map(l => Number(l.slice(-1)));
        expect(first).not.toBe(second);
        // Out of order on purpose: the second forward's readback lands first.
        rbs[second].map!.resolve();
        const vb = await b;
        await settle();
        expect(log.filter(l => l.startsWith('submit'))).toEqual(['submit0', 'submit1', 'submit2']);
        rbs[first].map!.resolve();
        const va = await a;
        rbs[second].map!.resolve();
        const vc = await c;
        // Each got its own pass: unit vectors of 1/sqrt(H), one per sequence.
        for (const v of [va, vb, vc]) { expect(v.length).toBe(1); expect(v[0][0]).toBeCloseTo(1 / Math.sqrt(H), 6); }
        expect((enc as unknown as { readbackFree: unknown[] }).readbackFree.length).toBe(2);
        expect(enc.inFlight).toBe(0);
    });

    it('a failed readback gives its buffer back and the next forward runs', async () => {
        const { enc, rbs, log } = mk();
        const a = enc.embed([[1]]), b = enc.embed([[2]]), c = enc.embed([[3]]);
        await settle();
        const [first, second] = log.filter(l => l.startsWith('copy')).map(l => Number(l.slice(-1)));
        rbs[first].map!.reject(new Error('device lost'));
        await expect(a).rejects.toThrow('device lost');
        await settle();
        expect(log.filter(l => l.startsWith('submit')).length).toBe(3);
        rbs[second].map!.resolve();
        await b;
        rbs[first].map!.resolve();
        await c;
        expect((enc as unknown as { readbackFree: unknown[] }).readbackFree.length).toBe(2);
    });

    it('a failure before the submit gives the turn and the buffer to the next forward', async () => {
        let calls = 0;
        const emb = { q: new Uint8Array(16 * H / 2).fill(0x11), scales: new Uint8Array(new Float32Array(16 * 2).fill(1).buffer), hidden: H, blockSize: 32 };
        const table = { batch: async (seqs: number[][]) => { if (calls++ === 0) throw new Error('token table chunk 3 missing'); return { emb, seqs }; } };
        const { enc, rbs, log } = mk({ table });
        const a = enc.embed([[1]]), b = enc.embed([[2]]);
        await expect(a).rejects.toThrow('chunk 3 missing');
        await settle();
        expect(log.filter(l => l.startsWith('submit'))).toEqual(['submit0']);
        rbs[Number(log.find(l => l.startsWith('copy'))!.slice(-1))].map!.resolve();
        expect((await b).length).toBe(1);
        expect((enc as unknown as { readbackFree: unknown[] }).readbackFree.length).toBe(2);
    });

    it('rejects a batch over its bounds without taking a turn', async () => {
        const { enc, log } = mk();
        await expect(enc.embed([new Array(2049).fill(1)])).rejects.toThrow('exceeds engine bounds');
        expect(log).toEqual([]);
    });

    it('an engine released while a forward waits for its token rows rejects it and submits nothing', async () => {
        let go!: () => void;
        const rows = new Promise<void>(r => { go = r; });
        const { enc, log } = mk({ table: { batch: async (seqs) => { await rows; return { emb: (enc.weights as { emb: unknown } | null)?.emb, seqs }; } } });
        Object.assign(enc, { buffers: [] });
        const p = enc.embed([[1, 2]]);
        await settle();
        (enc as unknown as { release(): void }).release();
        go();
        await expect(p).rejects.toThrow('engine released');
        expect(log.filter(l => l.startsWith('submit'))).toEqual([]);
    });
});
