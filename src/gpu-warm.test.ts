// GPU warm-up ahead of a debounced query: when the modal asks for it, and when each
// layer below declines. The latency itself is measured in a browser, not here.
import { afterEach, describe, it, expect, vi } from 'vitest';
import { SeekSearchModal } from './search-modal';
import { LocalEmbedder } from './embedder';
import { IframeRunner } from './iframe-runner';
// @ts-expect-error — plain JS engine source, no declaration file.
import { WgslEncoderJina } from './wgsl-engine/engine-webgpu-jina.js';

afterEach(() => { vi.useRealTimers(); vi.unstubAllGlobals(); });

describe('search modal', () => {
    function mk() {
        const calls: string[] = [];
        const orch = { warmEmbedder: () => { calls.push(`warm@${Date.now()}`); } };
        const modal = new SeekSearchModal({} as never, orch as never, {} as never,
            { ready: true, promise: Promise.resolve(), ensure: () => Promise.resolve() }, {} as never);
        const m = modal as unknown as { runSearch: (q: string) => Promise<void>; renderEmpty: () => void; scheduleSearch: (q: string) => void };
        m.runSearch = async () => { calls.push(`search@${Date.now()}`); };
        m.renderEmpty = () => { /* no DOM */ };
        return { type: (q: string) => m.scheduleSearch(q), calls };
    }

    it('warms once per typing burst, 50 ms before the debounced search', async () => {
        vi.useFakeTimers({ now: 0 });
        const { type, calls } = mk();
        type('w'); await vi.advanceTimersByTimeAsync(80);
        type('we'); await vi.advanceTimersByTimeAsync(80);
        type('wee'); await vi.advanceTimersByTimeAsync(1000);
        expect(calls).toEqual(['warm@260', 'search@310']);
    });

    it('clearing the query cancels both', async () => {
        vi.useFakeTimers({ now: 0 });
        const { type, calls } = mk();
        type('w'); await vi.advanceTimersByTimeAsync(50);
        type(''); await vi.advanceTimersByTimeAsync(1000);
        expect(calls).toEqual([]);
    });
});

describe('LocalEmbedder.warm', () => {
    function mk(loaded: boolean, engine: 'ort' | 'wgsl') {
        const e = new LocalEmbedder();
        let release!: () => void;
        const gate = new Promise<void>(r => { release = r; });
        const runner = {
            warm: vi.fn(),
            embedBatch: async () => { await gate; return { vectors: [], latencyMs: 1 }; },
        };
        Object.assign(e as unknown as Record<string, unknown>, { runner, _loaded: loaded, _engine: engine });
        return { e, runner, release };
    }

    it('only with the Seek engine loaded', () => {
        for (const [loaded, engine, n] of [[false, 'wgsl', 0], [true, 'ort', 0], [true, 'wgsl', 1]] as const) {
            const { e, runner } = mk(loaded, engine);
            e.warm();
            expect(runner.warm).toHaveBeenCalledTimes(n);
        }
    });

    it('not while an index batch is embedding', async () => {
        const { e, runner, release } = mk(true, 'wgsl');
        const batch = e.embedBatch(['a']);
        e.warm();
        expect(runner.warm).not.toHaveBeenCalled();
        release(); await batch;
        e.warm();
        expect(runner.warm).toHaveBeenCalledTimes(1);
    });
});

describe('IframeRunner.warm', () => {
    it('posts one message and leaves nothing pending; a no-op without an iframe', () => {
        const r = new IframeRunner();
        r.warm();
        const postMessage = vi.fn();
        Object.assign(r as unknown as Record<string, unknown>, { iframe: { contentWindow: { postMessage } } });
        r.warm();
        expect(postMessage).toHaveBeenCalledTimes(1);
        expect((r as unknown as { pending: Map<string, unknown> }).pending.size).toBe(0);
    });
});

describe('Jina engine warm()', () => {
    function mk() {
        const submit = vi.fn();
        const pass = { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups: vi.fn(), end() {} };
        const enc = Object.create(WgslEncoderJina.prototype) as Record<string, unknown> & { warm(): boolean; embed(s: number[][]): Promise<unknown> };
        Object.assign(enc, {
            device: { queue: { submit, writeBuffer() {} }, createCommandEncoder: () => ({ beginComputePass: () => pass, finish: () => null }) },
            ops: [{ kind: 'norm', p: 0, g: 0, grid: (rows: number) => [rows, 1, 1] }],
            inFlight: 0, lastUse: -Infinity,
        });
        return { enc, submit, pass };
    }

    it('submits when idle, then not again while the GPU is awake', () => {
        const now = vi.spyOn(performance, 'now').mockReturnValue(5000);
        const { enc, submit, pass } = mk();
        expect(enc.warm()).toBe(true);
        expect(pass.dispatchWorkgroups).toHaveBeenCalledWith(12, 1, 1);
        now.mockReturnValue(5199);
        expect(enc.warm()).toBe(false);
        now.mockReturnValue(5200);
        expect(enc.warm()).toBe(true);
        expect(submit).toHaveBeenCalledTimes(2);
        now.mockRestore();
    });

    it('declines during a forward and right after it', async () => {
        const { enc, submit } = mk();
        let release!: () => void;
        enc.forward = () => new Promise<void>(r => { release = r; });
        const p = enc.embed([[1]]);
        expect(enc.warm()).toBe(false);
        release(); await p;
        expect(enc.warm()).toBe(false);
        expect(submit).not.toHaveBeenCalled();
    });
});
