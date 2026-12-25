// The engine ladder for Jina: Seek engine (WebGPU) -> ONNX Runtime WASM -> load failure
// (which the plugin turns into text-only search, text-only.test.ts). The ladder and the
// load-time self-test live in the iframe child script, so they are lifted out of the
// emitted text and run here, as iframe-runner.test.ts does for gpuStep. What a real GPU
// and a real ORT session do is research/wgsl-encoder/run-ladder-jina.mjs (Chrome).
import { describe, it, expect } from 'vitest';
import { buildChildScript } from './iframe-runner';
import { JINA_BUILDS, EG2_GBQ4, ML97_GBQ4 } from './model-registry';
import type { EngineSelfTest } from './model-registry';

const jina = buildChildScript('https://example.com/cdn', 768, JINA_BUILDS.bc12);
const lift = <T>(script: string, name: string): T => {
    const start = script.indexOf(`async function ${name}(`);
    expect(start).toBeGreaterThan(-1);
    const end = script.indexOf('\n}\n', start) + 2;
    // eslint-disable-next-line @typescript-eslint/no-implied-eval
    return new Function(script.slice(start, end) + `\nreturn ${name};`)() as T;
};

type Rung = { pipeline: unknown; device: string; engine: string; gpuAttempted: boolean; gpuError: string | null; info: unknown };
type Ladder = (kind: string, device: string, gpu: () => Promise<unknown>, cpu: () => Promise<{ pipeline: unknown; info: unknown }>, gpuBudgetMs?: number) => Promise<Rung>;
const seekLadder = lift<Ladder>(jina, 'seekLadder');
const CPU = { pipeline: 'cpu-pipe', info: { glue: 'plain', proxy: true } };

describe('seekLadder: which engine a Jina load lands on', () => {
    it('rung 1: the Seek engine loads, CPU is never touched', async () => {
        let cpu = 0;
        const r = await seekLadder('jina', 'wgsl-wasm', async () => 'gpu-pipe', async () => { cpu++; return CPU; });
        expect(r).toMatchObject({ pipeline: 'gpu-pipe', device: 'webgpu', engine: 'wgsl', gpuAttempted: true, gpuError: null });
        expect(cpu).toBe(0);
    });

    it('rung 2: a failed Seek engine load steps down to CPU and keeps the cause', async () => {
        for (const device of ['wgsl', 'wgsl-wasm']) {
            const r = await seekLadder('jina', device, async () => { throw new Error('jina self-test failed: cos NaN < 0.999'); }, async () => CPU);
            expect(r).toMatchObject({ pipeline: 'cpu-pipe', device: 'wasm', engine: 'ort', gpuAttempted: true, info: CPU.info });
            expect(r.gpuError).toContain('self-test failed');
        }
    });

    it("Force CPU and the crash demotion ('wasm') never try the GPU", async () => {
        let gpu = 0;
        const r = await seekLadder('jina', 'wasm', async () => { gpu++; return 'gpu-pipe'; }, async () => CPU);
        expect(gpu).toBe(0);
        expect(r).toMatchObject({ device: 'wasm', engine: 'ort', gpuAttempted: false, gpuError: null });
    });

    it('rung 3: both fail, the load rejects with both causes (the plugin goes text-only)', async () => {
        const p = seekLadder('jina', 'wgsl-wasm', async () => { throw new Error('navigator.gpu not present'); }, async () => { throw new Error('no available backend found'); });
        await expect(p).rejects.toThrow(/webgpu: Error: navigator\.gpu not present \|\| wasm: Error: no available backend found/);
    });

    it('a CPU-only failure (Force CPU) rejects with its own error', async () => {
        await expect(seekLadder('jina', 'wasm', async () => 'x', async () => { throw new Error('out of memory'); })).rejects.toThrow(/^out of memory$/);
    });

    it('a GPU rung that hangs past its budget still leaves the CPU rung its turn', async () => {
        const r = await seekLadder('jina', 'wgsl-wasm', () => new Promise(() => {}), async () => CPU, 20);
        expect(r.device).toBe('wasm');
        expect(r.gpuError).toMatch(/webgpu load exceeded/);
    });

    it('a GPU engine that arrives after its budget is destroyed, not held beside the CPU one', async () => {
        let destroyed = 0;
        const late = new Promise((res) => setTimeout(() => res({ destroy: () => { destroyed++; } }), 40));
        const r = await seekLadder('jina', 'wgsl-wasm', () => late, async () => CPU, 10);
        expect(r.device).toBe('wasm');
        await late; await Promise.resolve();
        expect(destroyed).toBe(1);
    });

    it('the budget does not apply where there is no CPU rung to save time for', async () => {
        const r = await seekLadder('eg2', 'wgsl', () => new Promise((res) => setTimeout(() => res('gpu-pipe'), 60)), async () => CPU, 20);
        expect(r.device).toBe('webgpu');
    });

    it('EG2 has no CPU rung: its GPU failure is the load failure, whatever was requested', async () => {
        let cpu = 0;
        for (const device of ['wgsl', 'wasm']) {
            await expect(seekLadder('eg2', device, async () => { throw new Error('no gpu'); }, async () => { cpu++; return CPU; })).rejects.toThrow(/^no gpu$/);
        }
        expect(cpu).toBe(0);
    });
});

type SelfTest = (enc: { tile: number } | null, st: EngineSelfTest, kind: string, embed: (ids: number[], label: string) => Promise<number[]>) => Promise<string | null>;
const seekSelfTest = lift<SelfTest>(jina, 'seekSelfTest');
const ST: EngineSelfTest = { text: 't', minCos: 0.999, ids: [1, 2, 3], vec: [1, 0, 0], long: { ids: Array.from({ length: 120 }, (_, i) => i), vec: [0, 1, 0] } };
const good = (ids: number[]): number[] => (ids.length > 64 ? [0, 1, 0] : [1, 0, 0]);
const bad = [0.6, 0.8, 0];

describe('seekSelfTest: the load-time check reaches the indexing kernels', () => {
    it('passes when both inputs match, and embeds the long one', async () => {
        const seen: number[] = [];
        const enc = { tile: 3 };
        expect(await seekSelfTest(enc, ST, 'jina', async (ids) => { seen.push(ids.length); return good(ids); })).toBeNull();
        expect(seen).toEqual([3, 120]);
        expect(enc.tile).toBe(3);
    });

    it('a wrong short vector fails the load (wrong weights, broken query kernels)', async () => {
        await expect(seekSelfTest({ tile: 3 }, ST, 'jina', async () => bad)).rejects.toThrow('jina self-test failed: cos');
    });

    it('only f16 wrong: switches to the f32 kernels, loads, and says so', async () => {
        const enc = { tile: 3 };
        const note = await seekSelfTest(enc, ST, 'jina', async (ids) => (ids.length > 64 && enc.tile === 3 ? bad : good(ids)));
        expect(enc.tile).toBe(2);
        expect(note).toMatch(/f16 indexing kernels failed the self-test .*running on the f32 kernels/);
    });

    it('an f16 forward that throws is treated the same', async () => {
        const enc = { tile: 3 };
        const note = await seekSelfTest(enc, ST, 'jina', async (ids) => {
            if (ids.length > 64 && enc.tile === 3) throw new Error('WGSL self-test (indexing kernels) timed out after 20000 ms');
            return good(ids);
        });
        expect(enc.tile).toBe(2);
        expect(note).toContain('timed out');
    });

    it('f16 and f32 both wrong: the load fails (and the ladder drops to CPU)', async () => {
        await expect(seekSelfTest({ tile: 3 }, ST, 'jina', async (ids) => (ids.length > 64 ? bad : good(ids))))
            .rejects.toThrow(/self-test \(indexing kernels\) failed: f16 cos .*; f32 cos /);
    });

    it('a device without shader-f16 (tile 2) has nothing to switch to', async () => {
        const enc = { tile: 2 };
        await expect(seekSelfTest(enc, ST, 'jina', async (ids) => (ids.length > 64 ? bad : good(ids))))
            .rejects.toThrow(/self-test \(indexing kernels\) failed: cos /);
        expect(enc.tile).toBe(2);
    });

    it('NaN output (a dead readback) fails, it does not pass a comparison by accident', async () => {
        await expect(seekSelfTest({ tile: 3 }, ST, 'jina', async () => [NaN, NaN, NaN])).rejects.toThrow('cos NaN');
    });

    it('a self-test with no long input (EG2) is the short check alone', async () => {
        const { long: _l, ...short } = ST;
        expect(await seekSelfTest({ tile: 3 }, short, 'eg2', async () => [1, 0, 0])).toBeNull();
    });
});

describe('the long self-test input of every Jina build', () => {
    it('is long enough for the tiled matmuls (96 rows) and GEMM attention (64 tokens), under the 512 cap', () => {
        for (const spec of Object.values(JINA_BUILDS)) {
            const long = spec.selfTest!.long!;
            expect(long.ids.length).toBeGreaterThanOrEqual(96);
            expect(long.ids.length).toBeLessThanOrEqual(512);
            expect(long.vec.length).toBe(spec.dim);
            expect(Math.hypot(...long.vec)).toBeCloseTo(1, 3);
            // Ends on the same end-of-sequence token as the short input: last-token pooling reads it.
            expect(long.ids[long.ids.length - 1]).toBe(spec.selfTest!.ids[spec.selfTest!.ids.length - 1]);
        }
    });
    it('differs between weight builds, so it also rejects the wrong weights', () => {
        const a = JINA_BUILDS[''].selfTest!.long!, b = JINA_BUILDS.bc12.selfTest!.long!;
        expect(a.vec).not.toEqual(b.vec);
    });
});

describe('child script wiring', () => {
    it('parses for every model (it is injected as text, so nothing else compiles it)', () => {
        for (const [dim, spec] of [[768, JINA_BUILDS.bc12], [768, JINA_BUILDS['']], [768, EG2_GBQ4], [ML97_GBQ4.dim, ML97_GBQ4]] as const) {
            // An async wrapper: the script is a module in the iframe (dynamic import, no top-level await).
            // eslint-disable-next-line @typescript-eslint/no-implied-eval
            expect(() => new Function('return async function () {' + buildChildScript('https://example.com/cdn', dim, spec) + '}')).not.toThrow();
        }
    });

    it('loadModel sends Seek-engine-only models down the ladder, and the long self-test rides the Jina spec', () => {
        const fn = jina.slice(jina.indexOf('async function loadModel('));
        expect(fn).toContain('await seekLadder(EG2.kind, requestedDevice,');
        expect(fn).toContain('() => loadWgslEG2(modelId, revision), () => loadOrtJina(modelId, revision)');
        expect(jina).toContain('"long":{"ids":[');
        expect(jina).toContain('=> seekSelfTest(isF16 ? null : e, isF16 ? { ...st, minCos: Math.max(st.minCos, F16_MIN_COS) } : st, EG2.kind,');
    });

    it('the CPU engine matches the Seek engine: same cap, prompts by role, last-token pooling, refuses other weights', () => {
        const cpu = jina.slice(jina.indexOf('async function loadOrtJina('), jina.indexOf('async function seekSelfTest('));
        expect(cpu).toContain('weightsId !== EG2.weightsId');
        expect(cpu).toContain("opts && opts.role === 'query' ? EG2.prompts.query : EG2.prompts.document");
        expect(cpu).toContain('ids.length > WGSL_MAX_S ? ids.slice(0, WGSL_MAX_S - 1).concat([ids[ids.length - 1]]) : ids');
        expect(cpu).toContain('h.data[(n - 1) * E + i]');
        expect(cpu).toContain('shim.tokenizer = (t) => s.tokenizer(EG2.prompts.document + t)');
        expect(cpu).toContain('await seekSelfTest(null, EG2.selftest,');
        // Never the tx.js pipeline, whose pooling is not mask-aware.
        expect(cpu).not.toContain('createPipeline');
        const session = jina.slice(jina.indexOf('async function ortJinaSession('), jina.indexOf('async function loadOrtJina('));
        expect(session).toContain('overrideGlueForWasm(tx.env)');
        expect(session).toContain("model_file_name: name, use_external_data_format: true");
    });

    it('granite is untouched: no Seek-only spec is injected and its own ladder is intact', () => {
        const granite = buildChildScript('https://example.com/cdn', ML97_GBQ4.dim, ML97_GBQ4);
        expect(granite).toContain('const EG2 = null;');
        expect(granite).toContain("const fallback = requestedDevice === 'wgsl-wasm' ? 'wasm' : 'auto';");
        expect(granite).toContain("gpuStep(enc.embed([WGSL_SELFTEST.ids]), 'self-test')");
    });
});

type F16Engine = { act16: boolean; release: () => void };
const seekF16Ladder = lift<(hasF16: boolean, make: (o: { act16?: boolean }) => Promise<F16Engine>, test: (e: F16Engine, isF16: boolean) => Promise<string | null>) => Promise<{ enc: F16Engine; note: string | null }>>(jina, 'seekF16Ladder');

describe('seekF16Ladder: f16 activations step down to an f32 engine', () => {
    const rig = () => {
        const made: F16Engine[] = [], released: F16Engine[] = [];
        const make = async (o: { act16?: boolean }): Promise<F16Engine> => {
            const e: F16Engine = { act16: o.act16 !== false, release: () => { released.push(e); } };
            made.push(e);
            return e;
        };
        return { made, released, make };
    };
    it('keeps the f16 engine when it passes', async () => {
        const r = rig(), flags: boolean[] = [];
        const out = await seekF16Ladder(true, r.make, async (_e, f) => { flags.push(f); return null; });
        expect([out.enc.act16, out.note, flags, r.made.length]).toEqual([true, null, [true], 1]);
    });
    it('a failed self-test frees the f16 engine, builds an f32 one, and says so', async () => {
        const r = rig(), flags: boolean[] = [];
        const out = await seekF16Ladder(true, r.make, async (e, f) => { flags.push(f); if (e.act16) throw new Error('cos 0.2'); return 'tile note'; });
        expect(out.enc.act16).toBe(false);
        expect(flags).toEqual([true, false]);
        expect(r.released).toEqual([r.made[0]]);
        expect(out.note).toMatch(/f16 activations failed .*cos 0\.2.*f32 activations; tile note/);
    });
    it('an f16 engine that cannot be built steps down to f32, not to the CPU', async () => {
        const r = rig();
        const out = await seekF16Ladder(true, async (o) => { if (o.act16 !== false) throw new Error('no such tile'); return r.make(o); }, async () => null);
        expect(out.enc.act16).toBe(false);
        expect(out.note).toContain('no such tile');
    });
    it('both failing fails the load with both causes', async () => {
        await expect(seekF16Ladder(true, rig().make, async (e) => { throw new Error(e.act16 ? 'half' : 'full'); })).rejects.toThrow(/f16 activations: .*half.*f32 activations: .*full/);
    });
    it('without f16 (EG2, or a device that lacks it): one engine, one attempt, the error untouched', async () => {
        const r = rig();
        await expect(seekF16Ladder(false, r.make, async () => { throw new Error('bad'); })).rejects.toThrow(/^bad$/);
        expect(r.made.length).toBe(1);
    });
});
