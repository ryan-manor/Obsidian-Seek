// The 1.3 → 2.0 upgrade: a 384-d Granite index opened by a build that embeds at 768-d.
// Until the reindex, search is keyword-only, edits wait and deletes apply; after it, the
// index carries this build's identity and dense results are back.
import { afterEach, expect, it, vi } from 'vitest';
import { LivePlugin, MIN } from './test-harness/live-plugin';
import { hashVec } from './test-harness/scenario';
import { EMBEDDING_DIM } from './embedder';
import { ML97_GBQ4 } from './model-registry';
import { identityFromMeta, identityMatches, pluginIdentity } from './identity';

let h: LivePlugin;
afterEach(async () => { await h.stop(); });

const graniteVec = (t: string): Float32Array => {
    const v = hashVec(t).slice(0, ML97_GBQ4.dim);
    v[0] += 0.01;                                   // never all zeros
    const n = Math.hypot(...v);
    return v.map(x => x / n);
};

it.each([true, false])('a Granite index is searched by keywords until the reindex (model loaded: %s)', async (loaded) => {
    expect(EMBEDDING_DIM).not.toBe(ML97_GBQ4.dim);
    h = new LivePlugin();
    const { s } = h;
    const boot = s.boot.bind(s);
    s.boot = async () => {
        await boot();
        s.embedder.embedBatch = (async (t: string[]) => ({ vectors: t.map(graniteVec), iframeLatencyMs: 0 })) as unknown as typeof s.embedder.embedBatch;
    };
    await h.start({
        'pixel.md': 'the verge reviews the new google pixel phone camera',
        'music.md': 'imogene heap concert setlist and tour dates',
        'gone.md': 'soon deleted note about gardens',
    });
    await s.store.setMeta({ ...await s.store.getMeta(), modelId: ML97_GBQ4.repo, revision: ML97_GBQ4.revision!, embeddingDim: ML97_GBQ4.dim, chunkerVersion: 12 });
    s.embedder.embedBatch = (async (t: string[]) => { h.embedded.push(...t); return { vectors: t.map(hashVec), iframeLatencyMs: 0 }; }) as unknown as typeof s.embedder.embedBatch;
    h.setLoaded(loaded);

    const before = (await s.orch.search('pixel camera', 5)).results;
    expect(before[0].note_path).toBe('pixel.md');
    expect(before.every(r => r.lexicalOnly)).toBe(true);

    h.write('pixel.md', 'the verge reviews the new google pixel phone camera again with zoom');
    h.remove('gone.md');
    await h.wait(10 * MIN);
    await h.wait(10 * MIN);
    expect(h.embedded).toEqual([]);
    expect(await h.indexed('gone.md')).toBeNull();
    expect(await s.store.getMeta()).toMatchObject({ modelId: ML97_GBQ4.repo, embeddingDim: ML97_GBQ4.dim });

    await h.settle();
    vi.useRealTimers();
    h.setLoaded(true);
    await s.orch.reindexAll();
    expect(identityMatches(identityFromMeta(await s.store.getMeta()), pluginIdentity())).toBe(true);
    const after = (await s.orch.search('pixel camera zoom', 5)).results;
    expect(after[0].note_path).toBe('pixel.md');
    expect(after[0].lexicalOnly).toBeFalsy();
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'Date'] });   // stop() expects them
}, 20_000);
