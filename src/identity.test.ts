// Identity foundation (Phase 1): pluginIdentity() faithfully gathers the compiled
// version constants, identityMatches() gates the LOCAL dense index on exactly the
// re-embed-invalidating fields (and ignores the ones handled elsewhere), and
// expectationFor() slices the narrower cross-device sidecar expectation.

import { describe, it, expect } from 'vitest';
import { pluginIdentity, deltaMustWait, identityMatches, identityFromMeta, shouldStampLiveIdentity, identityHealEligibility, carriedModelFields, type IndexIdentity } from './identity';
import type { MetaConfig } from './index-store';
import { setParagraphChunks } from './para-chunks';
import { DB_VERSION } from './index-store';
import { ACTIVE_MODEL_SPEC } from './model-registry';
import { LEGACY_ENGLISH_MODEL_ID } from './embedder';
import { CHUNKER_VERSION } from './chunker';
import { ANALYZER_VERSION } from './bm25';
import { SIDECAR_FORMAT } from './sidecar';
import { MODEL_ID, MODEL_REVISION, INDEX_REVISION, EMBEDDING_DIM } from './embedder';
import { expectationFor, metaAccepts, peerHealPending, type SidecarMeta } from './sidecar-meta';

describe('pluginIdentity', () => {
    it('gathers every compiled version constant verbatim', () => {
        expect(pluginIdentity()).toEqual({
            dbVersion: DB_VERSION,
            chunkerVersion: CHUNKER_VERSION,
            analyzerVersion: ANALYZER_VERSION,
            sidecarFormat: SIDECAR_FORMAT,
            modelId: MODEL_ID,
            revision: INDEX_REVISION,
            dim: EMBEDDING_DIM,
        });
        // The stamp is the content id, so moving the pinned commit does not force a reindex.
        expect(INDEX_REVISION).toBe(ACTIVE_MODEL_SPEC.weightsId);
        expect(INDEX_REVISION).not.toBe(MODEL_REVISION);
    });
});

describe('identityMatches (local dense-index gate)', () => {
    const base = (): IndexIdentity => ({
        dbVersion: 11,
        chunkerVersion: 5,
        analyzerVersion: 'a1',
        sidecarFormat: 2,
        modelId: 'repo/model',
        revision: 'sha1',
        dim: 384,
    });

    it('accepts two identical identities', () => {
        expect(identityMatches(base(), base())).toBe(true);
    });

    it('rejects a change to any dense-invalidating field (forces re-embed/re-hydrate)', () => {
        const mutations: Array<(i: IndexIdentity) => void> = [
            i => { i.chunkerVersion = 6; },
            i => { i.modelId = 'repo/other'; },
            i => { i.revision = 'sha2'; },
            i => { i.revision = null; }, // pinned → track-main is a real model change
            i => { i.dim = 512; },
        ];
        for (const mutate of mutations) {
            const b = base();
            mutate(b);
            expect(identityMatches(base(), b)).toBe(false);
        }
    });

    it('IGNORES analyzerVersion / dbVersion / sidecarFormat — none is a re-embed trigger', () => {
        const mutations: Array<(i: IndexIdentity) => void> = [
            i => { i.analyzerVersion = 'a2'; }, // → BM25 refit from intact bodies, not a nuke
            i => { i.dbVersion = 12; }, // → IndexedDB onupgradeneeded handles it structurally
            i => { i.sidecarFormat = 3; }, // → cross-device gate (metaAccepts) only
        ];
        for (const mutate of mutations) {
            const b = base();
            mutate(b);
            expect(identityMatches(base(), b)).toBe(true);
        }
    });
});

describe('expectationFor (cross-device sidecar slice)', () => {
    it('slices the four cross-device fields from an identity', () => {
        const id = pluginIdentity();
        expect(expectationFor(id)).toEqual({
            modelId: id.modelId,
            revision: id.revision,
            chunkerVersion: id.chunkerVersion,
            dim: id.dim,
        });
    });

    it('defaults to the live plugin identity', () => {
        expect(expectationFor()).toEqual(expectationFor(pluginIdentity()));
    });

    it('accepts a producer meta written at the live identity', () => {
        const id = pluginIdentity();
        const meta: SidecarMeta = {
            format: id.sidecarFormat,
            modelId: id.modelId,
            revision: id.revision,
            chunkerVersion: id.chunkerVersion,
            dim: id.dim,
            deviceId: 'devA',
            lastFullReindex: null,
        };
        expect(metaAccepts(meta, expectationFor(id))).toBe(true);
    });

    it('refuses a producer one chunker version behind', () => {
        const id = pluginIdentity();
        const meta: SidecarMeta = {
            format: id.sidecarFormat,
            modelId: id.modelId,
            revision: id.revision,
            chunkerVersion: id.chunkerVersion - 1,
            dim: id.dim,
            deviceId: 'devB',
            lastFullReindex: null,
        };
        expect(metaAccepts(meta, expectationFor(id))).toBe(false);
    });
});

describe('identityFromMeta (stored index → identity, for the local gate)', () => {
    const cur = pluginIdentity();

    it('a meta stamped at the current build matches pluginIdentity', () => {
        const meta = {
            embeddingDim: cur.dim,
            lastIndexedAt: '2026-06-20T00:00:00Z',
            schemaVersion: DB_VERSION,
            modelId: cur.modelId,
            chunkerVersion: cur.chunkerVersion,
            analyzerVersion: cur.analyzerVersion,
            revision: cur.revision,
        } as MetaConfig;
        expect(identityMatches(identityFromMeta(meta), cur)).toBe(true);
    });

    it('a legacy meta (no identity fields) is forced to a mismatch → rebuild', () => {
        const meta = {
            embeddingDim: cur.dim,
            lastIndexedAt: '2026-06-01T00:00:00Z',
            schemaVersion: DB_VERSION,
            // no modelId / chunkerVersion / analyzerVersion / revision
        } as MetaConfig;
        const stored = identityFromMeta(meta);
        expect(stored.chunkerVersion).toBe(-1); // sentinel: no real version is negative
        expect(stored.modelId).toBe(LEGACY_ENGLISH_MODEL_ID);
        expect(stored.revision).toBe(null);
        expect(identityMatches(stored, cur)).toBe(false);
    });

    it('an index one chunker version behind mismatches (the orphan-pileup case)', () => {
        const meta = {
            embeddingDim: cur.dim,
            lastIndexedAt: '2026-06-19T00:00:00Z',
            schemaVersion: DB_VERSION,
            modelId: cur.modelId,
            chunkerVersion: cur.chunkerVersion - 1,
            analyzerVersion: cur.analyzerVersion,
            revision: cur.revision,
        } as MetaConfig;
        expect(identityMatches(identityFromMeta(meta), cur)).toBe(false);
    });

    it('a same-repo revision change mismatches even though modelId is unchanged', () => {
        const meta = {
            embeddingDim: cur.dim,
            lastIndexedAt: '2026-06-19T00:00:00Z',
            schemaVersion: DB_VERSION,
            modelId: cur.modelId,
            chunkerVersion: cur.chunkerVersion,
            analyzerVersion: cur.analyzerVersion,
            revision: (cur.revision ?? '') + '-different',
        } as MetaConfig;
        expect(identityMatches(identityFromMeta(meta), cur)).toBe(false);
    });
});

// The exact gap CI missed: a fresh large vault builds its first index through the
// INCREMENTAL catch-up path (reconcileOnLoad → drainCatchUp), not a `full` reindex.
// The pre-fix stamp condition (`mode === 'full'`) therefore left a populated index with
// NO identity, which identityFromMeta maps to a guaranteed mismatch → the version gate
// re-launched a full reindex on every poll (the spurious-heal loop).
describe('shouldStampLiveIdentity (cold-build stamp gate)', () => {
    it('a full reindex always claims the live identity, empty or not', () => {
        expect(shouldStampLiveIdentity('full', true)).toBe(true);
        expect(shouldStampLiveIdentity('full', false)).toBe(true);
    });

    it('a cold first-build (incremental on an EMPTY store) claims it — the fix', () => {
        expect(shouldStampLiveIdentity('incremental', true)).toBe(true);
    });

    it('an ordinary delta (incremental on a NON-empty store) carries prevMeta forward', () => {
        // Legacy-index safety: a non-empty store with no identity is an older-version
        // index that MUST stay stale so the gate rebuilds it — never self-stamp current.
        expect(shouldStampLiveIdentity('incremental', false)).toBe(false);
    });

    it('END-TO-END: a stamped cold build satisfies the gate; the buggy one loops it', () => {
        const cur = pluginIdentity();
        // Post-fix: the cold incremental build writes the live identity into meta, so
        // the very next identity poll is satisfied → no heal.
        const stamped = {
            embeddingDim: cur.dim,
            lastIndexedAt: '2026-06-21T00:00:00Z',
            schemaVersion: DB_VERSION,
            modelId: cur.modelId,
            chunkerVersion: cur.chunkerVersion,
            analyzerVersion: cur.analyzerVersion,
            revision: cur.revision,
        } as MetaConfig;
        expect(identityMatches(identityFromMeta(stamped), cur)).toBe(true);

        // Pre-fix: the cold build copied an empty store's absent identity → undefined,
        // which the gate reads as stale forever. This is the loop the fix removes.
        const buggy = {
            embeddingDim: cur.dim,
            lastIndexedAt: '2026-06-21T00:00:00Z',
            schemaVersion: DB_VERSION,
            // chunkerVersion / revision / modelId written as `undefined` by the bug
        } as MetaConfig;
        expect(identityMatches(identityFromMeta(buggy), cur)).toBe(false);
    });
});

// The embed-free in-place heal gate (reconcileIdentityInPlace's arm selection): which
// version-mismatched indexes are SAFE to stamp current (chunks already byte-identical
// to a reindex) vs which are genuinely old and must reindex. The dangerous mistake the
// gate must never make is stamping a CROSS-MODEL index current (wrong dense scores).
describe('identityHealEligibility (in-place heal gate)', () => {
    const cur = pluginIdentity();
    const base = {
        embeddingDim: cur.dim,
        lastIndexedAt: '2026-06-21T00:00:00Z',
        schemaVersion: DB_VERSION,
    };

    it('UNSTAMPED but current model+dim (the cold-build bug artifact) → eligible', () => {
        // The exact BEIR shape: modelId stamped, chunkerVersion/revision absent.
        const beir = { ...base, modelId: cur.modelId } as MetaConfig;
        expect(identityHealEligibility(beir, { modelId: cur.modelId, dim: cur.dim })).toBe('eligible');
        // Weights with a content id (the shipped model): no revision recorded = unknown weights.
        expect(identityHealEligibility(beir)).toBe('stale');
        expect(identityHealEligibility({ ...beir, revision: cur.revision })).toBe('eligible');
    });

    it('PRESENT chunkerVersion (a real stamped identity the gate found differing) → stale', () => {
        // Old chunker, current model — must reindex, never stamp (stale chunk space).
        const oldChunker = { ...base, modelId: cur.modelId, chunkerVersion: cur.chunkerVersion - 1 } as MetaConfig;
        expect(identityHealEligibility(oldChunker)).toBe('stale');
        // Even the CURRENT chunkerVersion present routes to 'stale' here: we only reach
        // this gate on a mismatch, so a present-and-current chunker means some OTHER field
        // (model/revision/dim) differs → genuinely needs a reindex.
        const stampedButBumped = { ...base, modelId: cur.modelId, chunkerVersion: cur.chunkerVersion } as MetaConfig;
        expect(identityHealEligibility(stampedButBumped)).toBe('stale');
    });

    it('CROSS-MODEL guard: unstamped but a different / absent modelId → stale (never stamp old vectors current)', () => {
        const wrongModel = { ...base, modelId: LEGACY_ENGLISH_MODEL_ID } as MetaConfig;
        expect(identityHealEligibility(wrongModel)).toBe('stale');
        // Pre-2026-06-10 index: no modelId at all (undefined) → not the current model → stale.
        const noModel = { ...base } as MetaConfig;
        expect(identityHealEligibility(noModel)).toBe('stale');
    });

    it('DIM guard: unstamped, current model, but a different embedding dim → stale', () => {
        const wrongDim = { ...base, embeddingDim: cur.dim + 128, modelId: cur.modelId } as MetaConfig;
        expect(identityHealEligibility(wrongDim)).toBe('stale');
    });

    it('honours an injected live identity (so the gate tracks future model/dim ships)', () => {
        const idx = { ...base, modelId: 'next-gen-model' } as MetaConfig;
        expect(identityHealEligibility(idx, { modelId: 'next-gen-model', dim: cur.dim })).toBe('eligible');
        expect(identityHealEligibility(idx, { modelId: cur.modelId, dim: cur.dim })).toBe('stale');
    });
});

describe('carriedModelFields (incremental meta write: modelId + dim as a pair)', () => {
    it('an ordinary delta carries BOTH from prevMeta, never the live dim (the "jina + 384" bug)', () => {
        expect(carriedModelFields({ modelId: 'jina', embeddingDim: 768 }, null))
            .toEqual({ modelId: 'jina', embeddingDim: 768 });
    });
    it('a cold build takes BOTH from live only when prevMeta has no model stamped', () => {
        expect(carriedModelFields({ embeddingDim: 384 }, { modelId: 'granite', dim: 384 }))
            .toEqual({ modelId: 'granite', embeddingDim: 384 });
        // The embed path already stamped the real embedder's model: keep that pair.
        expect(carriedModelFields({ modelId: 'test-model', embeddingDim: 768 }, { modelId: 'granite', dim: 384 }))
            .toEqual({ modelId: 'test-model', embeddingDim: 768 });
    });
    it('a legacy unstamped index stays unstamped on a delta', () => {
        expect(carriedModelFields({ embeddingDim: 384 }, null))
            .toEqual({ modelId: undefined, embeddingDim: 384 });
    });
});

describe('peerHealPending (calm "syncing" banner gate)', () => {
    const expect_ = expectationFor();
    const current = (deviceId: string): SidecarMeta => ({
        format: SIDECAR_FORMAT, modelId: expect_.modelId, revision: expect_.revision,
        chunkerVersion: expect_.chunkerVersion, dim: expect_.dim, deviceId, lastFullReindex: null,
    });

    it('a peer at a DIFFERENT model/dim is not a heal in flight (the softlock)', () => {
        const other = { ...current('mobile'), modelId: 'some-other-model', dim: expect_.dim * 2 };
        expect(peerHealPending([{ deviceId: 'mobile', meta: other }], 'desktop', expect_)).toBe(false);
    });
    it('a peer at an older chunker is not a heal in flight', () => {
        const old = { ...current('mobile'), chunkerVersion: expect_.chunkerVersion - 1 };
        expect(peerHealPending([{ deviceId: 'mobile', meta: old }], 'desktop', expect_)).toBe(false);
    });
    it('a peer at the current identity IS a heal in flight', () => {
        expect(peerHealPending([{ deviceId: 'mobile', meta: current('mobile') }], 'desktop', expect_)).toBe(true);
    });
    it('a peer whose meta is absent/torn (mid-sync) gets the benefit of the doubt', () => {
        expect(peerHealPending([{ deviceId: 'mobile', meta: null }], 'desktop', expect_)).toBe(true);
    });
    it('self never counts, and no peers means no heal', () => {
        expect(peerHealPending([{ deviceId: 'desktop', meta: current('desktop') }], 'desktop', expect_)).toBe(false);
        expect(peerHealPending([], 'desktop', expect_)).toBe(false);
    });
});

// New weights under an unchanged repo name: only the revision moves.
describe('a weight change on the same model', () => {
    const cur = pluginIdentity();
    const old = { ...cur, revision: null };
    const next = { ...cur, revision: 'w1-new' };
    const stored = { modelId: cur.modelId, embeddingDim: cur.dim, chunkerVersion: cur.chunkerVersion, revision: null, lastIndexedAt: 'x', schemaVersion: DB_VERSION } as MetaConfig;

    it('is a local identity mismatch, and not one the in-place heal may stamp over', () => {
        expect(identityMatches(identityFromMeta(stored), old)).toBe(true);
        expect(identityMatches(identityFromMeta(stored), next)).toBe(false);
        expect(identityHealEligibility(stored)).toBe('stale');
    });
    it('refuses sidecar vectors in both directions and is not a heal in flight', () => {
        const peer = (revision: string | null): SidecarMeta => ({ ...expectationFor({ ...cur, revision }), format: SIDECAR_FORMAT, deviceId: 'peer', lastFullReindex: null });
        expect(metaAccepts(peer(null), expectationFor(next))).toBe(false);
        expect(metaAccepts(peer('w1-new'), expectationFor(old))).toBe(false);
        expect(metaAccepts(peer('w1-new'), expectationFor(next))).toBe(true);
        expect(peerHealPending([{ deviceId: 'peer', meta: peer(null) }], 'me', expectationFor(next))).toBe(false);
    });
    it('a rebuild cut off on other (or unknown) weights is not healed in place', () => {
        const live = { modelId: cur.modelId, dim: cur.dim, contentId: 'w1-new' };
        const cut = { modelId: cur.modelId, embeddingDim: cur.dim } as MetaConfig;
        expect(identityHealEligibility({ ...cut, revision: 'w1-new' }, live)).toBe('eligible');
        expect(identityHealEligibility({ ...cut, revision: 'w1-old' }, live)).toBe('stale');
        expect(identityHealEligibility(cut, live)).toBe('stale');
    });
    it('deltaMustWait: an ordinary delta must wait, a cold build must not', () => {
        const live = { modelId: 'm', revision: 'w1-new', hasContentId: true };
        const at = (revision: string | null | undefined, chunkerVersion: number | undefined = 12) => ({ modelId: 'm', revision, chunkerVersion });
        expect(deltaMustWait(at('w1-new'), live, false)).toBe(false);
        expect(deltaMustWait(at(null), live, false)).toBe(true);
        expect(deltaMustWait(at('w1-old'), live, false)).toBe(true);
        expect(deltaMustWait({ modelId: 'other', revision: 'w1-new', chunkerVersion: 12 }, live, false)).toBe(true);
        expect(deltaMustWait(at(null), live, true)).toBe(false);
        // Never stamped: refused only when the live weights are identified by content.
        const bare = { modelId: 'm' };
        expect(deltaMustWait(bare, live, false)).toBe(true);
        expect(deltaMustWait(bare, { ...live, revision: 'sha', hasContentId: false }, false)).toBe(false);
    });
});

describe('the paragraphChunks setting is part of the identity', () => {
    const stamp = (id: IndexIdentity): MetaConfig => ({ modelId: id.modelId, embeddingDim: id.dim, chunkerVersion: id.chunkerVersion, chunking: id.chunking, revision: id.revision, lastIndexedAt: 'x', schemaVersion: DB_VERSION });
    const off = pluginIdentity();
    setParagraphChunks(true);
    const on = pluginIdentity(), onSidecar = expectationFor();
    setParagraphChunks(false);

    it('off is exactly the old identity: same fields, nobody reindexes', () => {
        expect(off.chunking).toBeUndefined();
        expect('chunking' in expectationFor()).toBe(false);
        const { chunking: _, ...before } = stamp(off);                         // a meta from an older build
        expect(identityMatches(identityFromMeta(before), pluginIdentity())).toBe(true);
    });
    it('a toggle in either direction mismatches, holds deltas back and is not healed in place', () => {
        expect(on.chunkerVersion).toBe(off.chunkerVersion);
        expect(identityMatches(identityFromMeta(stamp(off)), on)).toBe(false);
        expect(identityMatches(identityFromMeta(stamp(on)), off)).toBe(false);
        const live = (id: IndexIdentity) => ({ modelId: id.modelId, revision: id.revision, chunking: id.chunking, hasContentId: false });
        expect(deltaMustWait(stamp(off), live(on), false)).toBe(true);
        expect(deltaMustWait(stamp(on), live(off), false)).toBe(true);
        expect(deltaMustWait(stamp(on), live(on), false)).toBe(false);
        const cut = { modelId: off.modelId, embeddingDim: off.dim } as MetaConfig;
        expect(identityHealEligibility(cut, { modelId: off.modelId, dim: off.dim, chunking: on.chunking })).toBe('stale');
    });
    it('sidecars hydrate only between devices with the same setting', () => {
        const peer = (e: object) => ({ ...e, format: SIDECAR_FORMAT, deviceId: 'peer', lastFullReindex: null }) as SidecarMeta;
        expect(metaAccepts(peer(onSidecar), expectationFor())).toBe(false);
        expect(metaAccepts(peer(expectationFor()), onSidecar)).toBe(false);
        expect(metaAccepts(peer(onSidecar), onSidecar)).toBe(true);
    });
});
