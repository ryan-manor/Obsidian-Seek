// The whole-vault passes that only need chunk ids (sidecar hydrate, compaction) answer an
// unchanged note from its file record instead of re-chunking and re-tokenizing it. These
// pin that the shortcut gives the same ids, and every case where it must not be taken.
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { Scenario } from './test-harness/scenario';
import { packChunks } from './small-note';
import { MarkdownChunker } from './chunker';
import type { ReChunkedNote } from './sidecar-sync';

const para = (w: string): string => Array.from({ length: 40 }, (_, i) => `${w}${i}`).join(' ');
const NOTES: Record<string, string> = {
    'A.md': `# One\n\n${para('alpha')}\n\n## Two\n\n${para('beta')}`,
    'B.md': `---\ntags: [x]\n---\n\n${para('gamma')}\n\n${para('delta')}`,
    'C.md': 'tiny',
};
interface Oracles {
    reChunkLive(existing: Set<string>): Promise<ReChunkedNote[]>;
    collectLiveIds(): Promise<{ ids: Set<string>; complete: boolean }>;
}

describe('live-id passes', () => {
    let s: Scenario;
    let orch: Oracles;
    const existing = async (): Promise<Set<string>> => new Set((await s.store.listAllMeta()).map(c => c.chunk_id));
    const paths = async (): Promise<string[]> => (await orch.reChunkLive(await existing())).map(n => n.notePath).sort();

    beforeEach(async () => {
        s = new Scenario();
        for (const [p, body] of Object.entries(NOTES)) s.vault.write(p, body, 1000);
        await s.boot();
        await s.coldStart();
        orch = s.orch as unknown as Oracles;
    });
    afterEach(() => s.teardown());

    it('an unchanged vault costs no tokenizer call, and an iCloud re-stamp does not either', async () => {
        const count = vi.spyOn(s.embedder, 'tokenCounts');
        expect(await paths()).toEqual([]);
        s.vault.touch('A.md', 9000);
        expect(await paths()).toEqual([]);
        const live = await orch.collectLiveIds();
        expect(live).toEqual({ ids: await existing(), complete: true });
        expect(count).not.toHaveBeenCalled();
    });

    it('re-chunks the edited note only, with the ids indexing would write', async () => {
        s.vault.write('A.md', NOTES['A.md'] + '\n\n' + para('new'), 2000);
        const got = await orch.reChunkLive(await existing());
        expect(got.map(n => n.notePath)).toEqual(['A.md']);
        const want = await packChunks(new MarkdownChunker().chunkContent(NOTES['A.md'] + '\n\n' + para('new'), 'A.md'), t => s.embedder.tokenCounts(t));
        expect(got[0].chunks.map(c => c.chunk_id)).toEqual(want.chunks.map(c => c.chunk_id));
        const live = await orch.collectLiveIds();
        for (const c of want.chunks) expect(live.ids.has(c.chunk_id)).toBe(true);
    });

    it('re-chunks a note with a missing row, a failed embed, or no content hash', async () => {
        const rec = async (p: string) => (await s.store.getFileRecord(p))!;
        const have = await existing();
        have.delete((await rec('A.md')).chunk_ids[0]);
        await s.store.putFileRecord({ ...await rec('B.md'), embedFailedChunks: 1 });
        const { contentHash: _drop, ...legacy } = await rec('C.md');
        await s.store.putFileRecord(legacy);
        expect((await orch.reChunkLive(have)).map(n => n.notePath).sort()).toEqual(['A.md', 'B.md', 'C.md']);
    });

    it('re-chunks everything when the index is on another chunker identity', async () => {
        const meta = await s.store.getMeta();
        await s.store.setMeta({ ...meta, chunkerVersion: (meta.chunkerVersion ?? 0) - 1 });
        const slow = await orch.collectLiveIds();
        expect(await paths()).toEqual(['A.md', 'B.md', 'C.md']);
        await s.store.setMeta(meta);
        expect(await orch.collectLiveIds()).toEqual(slow);      // both routes, same ids
        await s.store.setMeta({ ...meta, chunking: 'para1:other' });
        expect(await paths()).toEqual(['A.md', 'B.md', 'C.md']);
    });

    it('a tokenizer that cannot load fails the hydrate instead of reporting no notes', async () => {
        s.vault.write('A.md', 'edited ' + para('x'), 2000);
        vi.spyOn(s.embedder, 'ensureTokenizer').mockRejectedValue(new Error('no tokenizer'));
        await expect(orch.reChunkLive(await existing())).rejects.toThrow('no tokenizer');
        expect((await orch.collectLiveIds()).complete).toBe(false);
    });
});
