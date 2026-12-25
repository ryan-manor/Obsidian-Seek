// Unit tests for the production model-delivery registry: active-spec selection
// (debug override vs shipped default) and the parent-side Cache-API eviction that
// reclaims the models of earlier releases. Pure — no DOM/iframe; the Cache
// API is a structural fake injected as CacheStorage.

import { describe, it, expect } from 'vitest';
import type { SeekSettings } from './types';
import {
    ACTIVE_MODEL_SPEC,
    ML97_GBQ4,
    JINA_BUILDS,
    MANUAL_FIRST_INDEX,
    MODEL_REGISTRY,
    SHIPPED_MODELS,
    activeModelSpec,
    resolveOverrideSpec,
    shouldEvictCacheUrl,
    evictStaleModelCaches,
    isCacheUrlForRepo,
    deleteModelCaches,
} from './model-registry';

const GRANITE_REPO = ML97_GBQ4.repo;
// Only modelRepoOverride / modelRevisionOverride are read; the rest is irrelevant.
const settings = (o: Partial<SeekSettings> = {}): SeekSettings => o as unknown as SeekSettings;

const hfUrl = (repo: string, file = 'onnx/model_q4.onnx') =>
    `https://huggingface.co/${repo}/resolve/main/${file}`;

describe('activeModelSpec / resolveOverrideSpec', () => {
    it('no override → shipped default spec', () => {
        expect(activeModelSpec(settings())).toBe(ACTIVE_MODEL_SPEC);
        expect(activeModelSpec(settings())).toBe(JINA_BUILDS.bc12full);
    });

    it('empty / whitespace override → still the default', () => {
        expect(resolveOverrideSpec(settings({ modelRepoOverride: '' }))).toBeNull();
        expect(resolveOverrideSpec(settings({ modelRepoOverride: '   ' }))).toBeNull();
        expect(activeModelSpec(settings({ modelRepoOverride: '  ' }))).toBe(ACTIVE_MODEL_SPEC);
    });

    it('override repo wins and becomes identity (key === repo), trimmed', () => {
        const s = activeModelSpec(settings({ modelRepoOverride: '  acme/my-embed  ' }));
        expect(s.repo).toBe('acme/my-embed');
        expect(s.key).toBe('acme/my-embed');   // identity = override repo → drifts vs stored index
        expect(s.dim).toBe(ACTIVE_MODEL_SPEC.dim); // the build's stored width
        expect(s.dtype).toBe(ML97_GBQ4.dtype);
    });

    it('revision override threads through (else null)', () => {
        expect(resolveOverrideSpec(settings({ modelRepoOverride: 'a/b' }))!.revision).toBeNull();
        expect(resolveOverrideSpec(settings({ modelRepoOverride: 'a/b', modelRevisionOverride: 'deadbeef' }))!.revision)
            .toBe('deadbeef');
    });
});

describe('the shipped model', () => {
    it('downloads from its own public repo at a pinned commit', () => {
        expect(ACTIVE_MODEL_SPEC.repo).toBe('tooape/jina-embeddings-v5-text-nano-retrieval-seek-GBQ4-ONNX');
        expect(ACTIVE_MODEL_SPEC.key).toBe(ACTIVE_MODEL_SPEC.repo);
        expect(ACTIVE_MODEL_SPEC.revision).toMatch(/^[0-9a-f]{40}$/);
        expect(ACTIVE_MODEL_SPEC.weightsId).toBeTruthy();
    });
    it('is registered under its key, and indexes a new vault by itself', () => {
        for (const [k, s] of Object.entries(MODEL_REGISTRY)) expect(s.key).toBe(k);
        expect(MANUAL_FIRST_INDEX).toBe(false);
    });
});

describe('SHIPPED_MODELS', () => {
    // Fails when the model changes: append the new one, and leave the older entries alone.
    it('ends with the model this version ships', () => {
        const { repo, revision } = ACTIVE_MODEL_SPEC;
        expect(SHIPPED_MODELS[SHIPPED_MODELS.length - 1]).toEqual({ repo, revision });
    });

    it('lists each model once, pinned to a commit', () => {
        const ids = SHIPPED_MODELS.map(m => `${m.repo}@${m.revision}`);
        expect(new Set(ids).size).toBe(ids.length);
        for (const m of SHIPPED_MODELS) expect(m.revision).toMatch(/^[0-9a-f]{40}$/);
    });
});

describe('shouldEvictCacheUrl', () => {
    const at = (repo: string, sha: string) => `https://huggingface.co/${repo}/resolve/${sha}/x.onnx`;
    const m = (repo: string, revision: string) => ({ repo, revision });

    it('evicts an earlier model, keeps the active and unknown ones', () => {
        expect(shouldEvictCacheUrl(at(GRANITE_REPO, ML97_GBQ4.revision!), ACTIVE_MODEL_SPEC)).toBe(true);
        expect(shouldEvictCacheUrl(at(ACTIVE_MODEL_SPEC.repo, ACTIVE_MODEL_SPEC.revision!), ACTIVE_MODEL_SPEC)).toBe(false);
        expect(shouldEvictCacheUrl(hfUrl('tooape/a-future-model'), ACTIVE_MODEL_SPEC)).toBe(false);
        expect(shouldEvictCacheUrl(hfUrl('other-plugin/model'), ACTIVE_MODEL_SPEC)).toBe(false);
    });

    it('a new commit in the same repo evicts only the older commit', () => {
        const shipped = [m('a/m', 'old'), m('a/m', 'new')];
        expect(shouldEvictCacheUrl(at('a/m', 'old'), m('a/m', 'new'), shipped)).toBe(true);
        expect(shouldEvictCacheUrl(at('a/m', 'new'), m('a/m', 'new'), shipped)).toBe(false);
        expect(shouldEvictCacheUrl(at('a/m', 'newer'), m('a/m', 'new'), shipped)).toBe(false);
    });

    it('keeps a newer commit of a repo it has retired', () => {
        expect(shouldEvictCacheUrl(at(GRANITE_REPO, 'newer'), ACTIVE_MODEL_SPEC)).toBe(false);
    });

    it('never evicts the running model, nor the shipped one under an override', () => {
        expect(shouldEvictCacheUrl(at(GRANITE_REPO, ML97_GBQ4.revision!), { repo: GRANITE_REPO, revision: null })).toBe(false);
        expect(shouldEvictCacheUrl(at(GRANITE_REPO, ML97_GBQ4.revision!), ML97_GBQ4)).toBe(false);
        const override = { repo: 'acme/x', revision: null };
        expect(shouldEvictCacheUrl(at(ACTIVE_MODEL_SPEC.repo, ACTIVE_MODEL_SPEC.revision!), override)).toBe(false);
        expect(shouldEvictCacheUrl(at('a/m', 'new'), override, [m('a/m', 'old'), m('a/m', 'new')])).toBe(false);
    });

    it('ignores non-HF URLs, and matches the repo as a path segment', () => {
        expect(shouldEvictCacheUrl('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.2.0', ACTIVE_MODEL_SPEC)).toBe(false);
        expect(shouldEvictCacheUrl(at('a/m-2', 'x'), ACTIVE_MODEL_SPEC, [m('a/m', 'x'), m('b/n', 'y')])).toBe(false);
    });
});

describe('isCacheUrlForRepo', () => {
    it('matches HF resolve URLs for the repo, ignores others', () => {
        expect(isCacheUrlForRepo(hfUrl(GRANITE_REPO), GRANITE_REPO)).toBe(true);
        expect(isCacheUrlForRepo(hfUrl(GRANITE_REPO, 'config.json'), GRANITE_REPO)).toBe(true);
        expect(isCacheUrlForRepo(hfUrl('tooape/other'), GRANITE_REPO)).toBe(false);
        expect(isCacheUrlForRepo('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.2.0', GRANITE_REPO)).toBe(false);
    });
});

// Structural CacheStorage fake — one named cache holding {url} request stand-ins.
function fakeCaches(urls: string[], present = true) {
    let reqs = urls.map(url => ({ url }));
    const cache = {
        keys: async () => reqs.slice(),
        delete: async (req: { url: string }) => {
            const before = reqs.length;
            reqs = reqs.filter(r => r.url !== req.url);
            return reqs.length < before;
        },
    };
    return {
        remaining: () => reqs.map(r => r.url),
        cs: {
            has: async () => present,
            open: async () => cache,
        } as unknown as CacheStorage,
    };
}

describe('evictStaleModelCaches', () => {
    it("deletes only earlier releases' models, keeps the active one, unknown ones and the runtime", async () => {
        const keep = [
            hfUrl(ACTIVE_MODEL_SPEC.repo),
            hfUrl('tooape/a-future-model'),
            'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.2.0',
        ];
        const old = `https://huggingface.co/${GRANITE_REPO}/resolve/${ML97_GBQ4.revision}`;
        const f = fakeCaches([...keep, `${old}/onnx/model_q4.onnx`, `${old}/config.json`]);
        expect(await evictStaleModelCaches(f.cs, ACTIVE_MODEL_SPEC)).toEqual({ seen: 5, deleted: 2 });
        expect(f.remaining()).toEqual(keep);
    });

    it('no-ops cleanly when the transformers cache is absent', async () => {
        const f = fakeCaches([], /* present */ false);
        expect(await evictStaleModelCaches(f.cs, ACTIVE_MODEL_SPEC)).toEqual({ seen: 0, deleted: 0 });
    });
});

describe('deleteModelCaches', () => {
    it('deletes only the given repo, keeps other repos + runtime', async () => {
        const f = fakeCaches([
            hfUrl(GRANITE_REPO),
            hfUrl(GRANITE_REPO, 'config.json'),
            hfUrl('tooape/other-model'),
            'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.2.0',
        ]);
        const res = await deleteModelCaches(f.cs, GRANITE_REPO);
        expect(res.seen).toBe(4);
        expect(res.deleted).toBe(2);                            // both of its entries
        expect(f.remaining()).not.toContain(hfUrl(GRANITE_REPO));
        expect(f.remaining()).toContain(hfUrl('tooape/other-model'));
        expect(f.remaining()).toContain('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.2.0');
    });

    it('no-ops cleanly when the transformers cache is absent', async () => {
        const f = fakeCaches([], /* present */ false);
        expect(await deleteModelCaches(f.cs, GRANITE_REPO)).toEqual({ seen: 0, deleted: 0 });
    });
});
