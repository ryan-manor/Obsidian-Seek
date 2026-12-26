// The GPU process dies under the loaded model, or while it loads. Real embedder and iframe runner; the
// iframe is a list of the messages it was sent.
import { Platform } from 'obsidian';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { LocalEmbedder } from './embedder';
import { IframeRunner } from './iframe-runner';
import { Scenario } from './test-harness/scenario';

type Msg = { id: string; type: string };
function boot(state: { loaded: boolean; device: 'webgpu' | 'wasm'; loading?: boolean }) {
    const e = new LocalEmbedder();
    const r = new IframeRunner();
    const sent: Msg[] = [];
    Object.assign(r, { iframe: { contentWindow: { postMessage: (m: Msg) => sent.push(m) } } });
    Object.assign(e, { runner: r, _loaded: state.loaded, _device: state.device, _loadPromise: state.loading ? new Promise(() => {}) : null });
    return { e, r, sent };
}

describe('deviceLost', () => {
    it('drops the dead engine, so the next use loads a new one', () => {
        const { e } = boot({ loaded: true, device: 'webgpu' });
        e.deviceLost();
        expect(e.loaded).toBe(false);
    });

    it('rejects an embed in flight as recoverable', async () => {
        const { e } = boot({ loaded: true, device: 'webgpu' });
        const p = e.embedBatch(['x']);
        const check = expect(p).rejects.toMatchObject({ code: 'DEVICE_LOST' });
        e.deviceLost();
        await check;
    });

    it('leaves a load alone: the child moves to the CPU by itself', async () => {
        const { e, r, sent } = boot({ loaded: false, device: 'webgpu', loading: true });
        const p = r.load('some/repo', 'auto', 'q4', true);
        e.deviceLost();
        const pending = (r as unknown as { pending: Map<string, { resolve(v: unknown): void }> }).pending;
        pending.get(sent[0].id)!.resolve({ device: 'wasm' });
        await expect(p).resolves.toEqual({ device: 'wasm' });
    });

    it('does not take down a CPU engine', () => {
        const { e } = boot({ loaded: true, device: 'wasm' });
        e.deviceLost();
        expect(e.loaded).toBe(true);
    });
});

describe('a query whose GPU is lost', () => {
    let s: Scenario | null = null;
    afterEach(async () => { await s?.teardown(); s = null; });

    it('still answers on keywords; any other embed failure is reported', async () => {
        s = new Scenario();
        await s.boot();
        s.vault.write('music.md', 'concert setlist and tour dates', 1000);
        await s.coldStart();
        const embed = vi.fn(async () => { throw Object.assign(new Error('webgpu device lost'), { code: 'DEVICE_LOST' }); });
        Object.assign(s.embedder, { embed });
        expect((await s.orch.search('setlist', 5)).results.map(r => r.note_path)).toEqual(['music.md']);
        embed.mockRejectedValueOnce(new Error('boom'));
        await expect(s.orch.search('setlist', 5)).rejects.toThrow('boom');
    });
});

describe('an index pass whose GPU is lost while it counts tokens', () => {
    let s: Scenario | null = null;
    afterEach(async () => { Platform.isMobile = false; await s?.teardown(); s = null; });

    // Phones run one flush at a time, so no flush is there to reload the model for the count.
    it.each([1, 2, 4])('still indexes every note (lost at count %i)', async at => {
        Platform.isMobile = true;
        s = new Scenario();
        await s.boot();
        const N = 200;
        for (let i = 0; i < N; i++) s.vault.write(`n${i}.md`, `note ${i} about sourdough starters and baking`, 1000);
        let model = true, tokenizer = true, calls = 0;
        const embedBatch = s.embedder.embedBatch.bind(s.embedder);
        const recycle = vi.fn(async () => { model = tokenizer = true; });
        Object.defineProperty(s.embedder, 'loaded', { get: () => model });
        Object.assign(s.embedder, {
            recycle,
            ensureTokenizer: async () => { tokenizer = true; },
            tokenCounts: async (texts: string[]) => {
                if (!tokenizer) throw new Error('Neither model nor tokenizer loaded.');
                if (++calls === at) {
                    model = tokenizer = false;
                    throw Object.assign(new Error('webgpu device lost'), { code: 'DEVICE_LOST' });
                }
                return texts.map(() => 300);
            },
            embedBatch: async (texts: string[], bucket?: number) => {
                if (!model) throw new Error('Model not loaded.');
                return embedBatch(texts, bucket);
            },
        });
        await s.orch.reindexAll();
        expect(await s.store.listFileRecords()).toHaveLength(N);
        expect(recycle).toHaveBeenCalledTimes(1);
    });
});
