// Weight builds of one model, and the content id that tells them apart. IndexedDB is
// fake-indexeddb; the engine files are plain JS (no types), loaded as `any`.
import 'fake-indexeddb/auto';
import { describe, it, expect } from 'vitest';
import { EG2_GBQ4, JINA_BUILDS, JINA_GBQ4, ML97_GBQ4, identityRevision } from './model-registry';
import { buildChildScript } from './iframe-runner';

const load = async (file: string): Promise<any> => import(/* @vite-ignore */ new URL(`./wgsl-engine/${file}`, import.meta.url).href);
const reader = (data: Uint8Array) => async (o: number, l: number) => data.slice(o, o + l);

describe('JINA_BUILDS', () => {
    it('every build has its own self-test; every non-default build a distinct content id', () => {
        const ids = Object.entries(JINA_BUILDS).filter(([k]) => k).map(([, s]) => s.weightsId);
        expect(ids.every(i => /^w1-[0-9a-f]{32}$/.test(i ?? ''))).toBe(true);
        expect(new Set(ids).size).toBe(ids.length);
        for (const s of [...Object.values(JINA_BUILDS), EG2_GBQ4]) {
            expect(Math.hypot(...s.selfTest!.vec.slice(0, s.selfTest!.vec.length))).toBeCloseTo(1, 2);
        }
        for (const s of Object.values(JINA_BUILDS)) expect(s.selfTest!.vec.length).toBe(s.dim);
    });
    it('the self-tests reject each other\'s weights', () => {
        const a = JINA_GBQ4.selfTest!, b = JINA_BUILDS.bc12.selfTest!;
        expect(a.ids).toEqual(b.ids);
        expect(a.vec.reduce((s, x, i) => s + x * b.vec[i], 0)).toBeLessThan(a.minCos);
    });
    it('a build changes the index revision and nothing about download or layout', () => {
        const { weightsId, selfTest, matchScale: _m, label: _l, credit: _c, ...rest } = JINA_BUILDS.bc12;
        const { selfTest: _s, credit: _c0, ...base } = JINA_GBQ4;
        expect(rest).toEqual(base);
        expect(identityRevision(JINA_BUILDS.bc12)).toBe(weightsId);
        expect(identityRevision(JINA_GBQ4)).toBeNull();                       // deployed indexes stay valid
        expect(identityRevision(ML97_GBQ4)).toBe(ML97_GBQ4.revision);         // no content id: the hub commit
    });
    it('the child script carries the build\'s own self-test and expected weights', () => {
        const eg2Line = (s: string) => JSON.parse(/^const EG2 = (.*);$/m.exec(s)![1]);
        const bc12 = eg2Line(buildChildScript('cdn', 768, JINA_BUILDS.bc12));
        expect(bc12.weightsId).toBe(JINA_BUILDS.bc12.weightsId);
        expect(bc12.selftest.vec).toEqual(JINA_BUILDS.bc12.selfTest!.vec);
        const base = eg2Line(buildChildScript('cdn', 768, JINA_GBQ4));
        expect(base.weightsId).toBeNull();
        expect(base.selftest.vec).toEqual(JINA_GBQ4.selfTest!.vec);
    });
});

describe('modelFingerprint', () => {
    const graph = new Uint8Array([1, 2, 3]);
    const data = (seed: number) => Uint8Array.from({ length: 3_000_000 }, (_, i) => (i * 31 + (i >> 9) * seed) & 255);

    it('is stable, and differs for same-size data or a different graph', async () => {
        const { modelFingerprint } = await load('model-fingerprint.js');
        const a = data(1), b = data(2);
        const id = await modelFingerprint(graph, a.length, reader(a));
        expect(id).toBe(await modelFingerprint(graph, a.length, reader(a.slice())));
        expect(id).not.toBe(await modelFingerprint(graph, b.length, reader(b)));
        expect(id).not.toBe(await modelFingerprint(new Uint8Array([1, 2, 4]), a.length, reader(a)));
    });
    it('sees a change confined to one region (e.g. only the token table)', async () => {
        const { modelFingerprint } = await load('model-fingerprint.js');
        const a = data(1), b = a.slice();
        for (let i = 100_000; i < 200_000; i++) b[i] ^= 1;
        expect(await modelFingerprint(graph, a.length, reader(a))).not.toBe(await modelFingerprint(graph, b.length, reader(b)));
    });
    it('small files are hashed whole; a short read throws', async () => {
        const { modelFingerprint } = await load('model-fingerprint.js');
        const a = new Uint8Array(1000), b = a.slice(); b[777] = 1;
        expect(await modelFingerprint(graph, 1000, reader(a))).not.toBe(await modelFingerprint(graph, 1000, reader(b)));
        await expect(modelFingerprint(graph, 5000, reader(a))).rejects.toThrow('shorter');
    });
});

describe('idbSource (token-table cache)', () => {
    // hidden 32 / block 32: a row is 16 value bytes + one 4-byte scale.
    const vocab = 100, qLen = vocab * 16, sLen = vocab * 4;
    const emb = { vocab, hidden: 32, blockSize: 32, hasZp: false, ext: { q: { offset: 0 }, scales: { offset: qLen } } };
    const table = (fill: number) => new Uint8Array(qLen + sLen).fill(fill);

    it('a same-size re-export gets its own rows, also while the old store is open', async () => {
        const { idbSource } = await load('token-table.js');
        const { modelFingerprint } = await load('model-fingerprint.js');
        const graph = new Uint8Array(8);
        const open = async (fill: number) => {
            const read = reader(table(fill));
            return idbSource(emb, { key: await modelFingerprint(graph, qLen + sLen, read), read });
        };
        const old = await open(1), next = await open(2);
        expect([old.built, next.built]).toEqual([true, true]);
        expect((await next.readRows([0, 40, 99])).every((r: Uint8Array) => r.every(x => x === 2))).toBe(true);
        expect((await old.readRows([0, 40, 99])).every((r: Uint8Array) => r.every(x => x === 1))).toBe(true);
        const again = await open(2);
        expect(again.built).toBe(false);
        expect((await again.readRows([7]))[0][0]).toBe(2);
    });
    it('refuses to open without a content key', async () => {
        const { idbSource } = await load('token-table.js');
        await expect(idbSource(emb, { read: reader(table(1)) })).rejects.toThrow('content key');
    });
});

describe('credit', () => {
    it('every Jina build credits Jina AI and says how its weights differ', () => {
        for (const b of Object.values(JINA_BUILDS)) expect(b.credit).toMatchObject({ author: 'Jina AI', license: 'CC BY-NC 4.0' });
        expect(JINA_BUILDS.bc12.credit!.changes).toBe('vocabulary trimmed, further trained, quantized to int4');
        expect(JINA_BUILDS.bc12full.credit!.changes).toBe('further trained, quantized to int4');   // full vocab
    });
});
