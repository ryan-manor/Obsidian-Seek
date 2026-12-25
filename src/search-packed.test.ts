import 'fake-indexeddb/auto';
import { afterEach, describe, it, expect } from 'vitest';
import { Platform } from 'obsidian';
import { packedFlushBefore } from './search';
import { ACTIVE_MODEL_SPEC } from './model-registry';
import { Scenario } from './test-harness/scenario';

describe('packedFlushBefore', () => {
    it('never flushes an empty buffer, even for an oversize chunk', () => {
        expect(packedFlushBefore(0, 0, 2000, 1024, 32)).toBe(false);
    });
    it('flushes before a chunk would overflow the token cap', () => {
        expect(packedFlushBefore(900, 3, 125, 1024, 32)).toBe(true);
        expect(packedFlushBefore(900, 3, 124, 1024, 32)).toBe(false);
    });
    it('flushes at the sequence cap regardless of tokens', () => {
        expect(packedFlushBefore(320, 32, 10, 1024, 32)).toBe(true);
        expect(packedFlushBefore(310, 31, 10, 1024, 32)).toBe(false);
    });
});

describe('a reindex packs to the device row budget', () => {
    const engine = ACTIVE_MODEL_SPEC.engine, isMobile = Platform.isMobile;
    let s: Scenario | null = null;
    afterEach(async () => { ACTIVE_MODEL_SPEC.engine = engine; Platform.isMobile = isMobile; await s?.teardown(); s = null; });

    // Ten one-chunk notes of 200 tokens each; returns the tokens in every dispatch.
    async function dispatchTokens(mobile: boolean, seekEngine = false): Promise<number[]> {
        ACTIVE_MODEL_SPEC.engine = 'jina';
        Platform.isMobile = mobile;
        s = new Scenario();
        await s.boot();
        if (seekEngine) (s.embedder as unknown as { engine: string }).engine = 'wgsl';
        for (let i = 0; i < 10; i++) s.vault.write(`n${i}.md`, `note ${i} about sourdough starters and baking`, 1000);
        s.embedder.tokenCounts = (async (texts: string[]) => texts.map(() => 200)) as typeof s.embedder.tokenCounts;
        const sizes: number[] = [];
        const orig = s.embedder.embedBatch.bind(s.embedder);
        s.embedder.embedBatch = (async (texts: string[]) => { sizes.push(texts.length * 200); return orig(texts); }) as typeof s.embedder.embedBatch;
        await s.orch.reindexAll();
        return sizes;
    }

    it('mobile: at most 512', async () => {
        expect(await dispatchTokens(true)).toEqual([400, 400, 400, 400, 400]);
    });
    it('desktop, Seek engine: at most 2048', async () => {
        expect(await dispatchTokens(false, true)).toEqual([2000]);
    });
    it('desktop, CPU rung: at most 1024', async () => {
        expect(await dispatchTokens(false)).toEqual([1000, 1000]);
    });
    it('mobile, Seek engine: still 512', async () => {
        expect(await dispatchTokens(true, true)).toEqual([400, 400, 400, 400, 400]);
    });
});
