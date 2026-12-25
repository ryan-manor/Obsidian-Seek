// The index's version identity: the build fingerprint behind every "is this index still valid?" gate.
// Shipping a new version is one constant bump in its home module.
//
// Two gates compare DIFFERENT slices of it, on purpose:
//   - Local index: identityMatches() below. A mismatch means the stored vectors or chunk_ids are
//     unusable, so re-embed or re-hydrate this device.
//   - Cross-device sidecar: metaAccepts() in sidecar-meta.ts (expectation from expectationFor()).
//     Narrower: a producer on another dbVersion or analyzerVersion still has reproducible ids and
//     comparable vectors, so its sidecar must hydrate. Merging the gates would refuse it.

import { DB_VERSION, type MetaConfig } from './index-store';
import { ACTIVE_MODEL_SPEC } from './model-registry';
import { CHUNKER_VERSION } from './chunker';
import { chunkingProfile } from './para-chunks';
import { ANALYZER_VERSION } from './bm25';
import { SIDECAR_FORMAT } from './sidecar';
import { MODEL_ID, INDEX_REVISION, EMBEDDING_DIM, LEGACY_ENGLISH_MODEL_ID } from './embedder';

export interface IndexIdentity {
    dbVersion: number; // IndexedDB schema (index-store.ts) — enforced natively by IDB's onupgradeneeded
    chunkerVersion: number; // chunk content+suffix derivation (chunker.ts) — feeds both embed bytes AND chunk_id
    chunking?: string; // opt-in chunking on top of chunkerVersion (para-chunks.ts); absent = default
    analyzerVersion: string; // BM25 token space / scoring (bm25.ts) — lexical-only, esbuild-injected ('dev' under vitest)
    sidecarFormat: number; // cross-device file protocol (sidecar.ts)
    modelId: string; // embedding model repo (embedder.ts)
    revision: string | null; // which weights: content id, or pinned commit sha, or null = track main (embedder.ts INDEX_REVISION)
    dim: number; // embedding dimension (embedder.ts)
}

// Call it, never read it at module load: index-store and this module import each other, so the
// constants may not be initialized yet at load time.
export function pluginIdentity(): IndexIdentity {
    return {
        dbVersion: DB_VERSION,
        chunkerVersion: CHUNKER_VERSION,
        chunking: chunkingProfile(),
        analyzerVersion: ANALYZER_VERSION,
        sidecarFormat: SIDECAR_FORMAT,
        modelId: MODEL_ID,
        revision: INDEX_REVISION,
        dim: EMBEDDING_DIM,
    };
}

// The LOCAL dense-index gate. Compares only the fields whose change makes re-embedding or re-hydrating
// the only honest recovery:
//
//   chunkerVersion: chunk text and suffix feed the embedded text and the chunk_id
//   chunking: same, for the paragraph passages; absent and '' are equal
//   modelId, revision: vectors from different weights are not comparable
//   dim: guards a model/dim misconfiguration
//
// Deliberately EXCLUDED, since a mismatch must not trigger a re-embed:
//
//   analyzerVersion: lexical only. search.ts refits BM25 from the stored chunk bodies.
//   dbVersion: IndexedDB enforces it itself through onupgradeneeded.
//   sidecarFormat: governs the cross-device files (metaAccepts), not the local index.
export function identityMatches(a: IndexIdentity, b: IndexIdentity): boolean {
    return (
        a.chunkerVersion === b.chunkerVersion &&
        (a.chunking ?? '') === (b.chunking ?? '') &&
        a.modelId === b.modelId &&
        a.revision === b.revision &&
        a.dim === b.dim
    );
}

// The identity a STORED index reports. Fields missing from legacy or torn metas map to values that
// guarantee a mismatch, so an unstamped index is rebuilt and never silently accepted:
//   chunkerVersion ?? -1: no real CHUNKER_VERSION is negative
//   modelId ?? LEGACY: an unstamped index can only come from that model
//   revision ?? null: does not match a build with pinned weights
export function identityFromMeta(meta: MetaConfig): IndexIdentity {
    return {
        dbVersion: meta.schemaVersion,
        chunkerVersion: meta.chunkerVersion ?? -1,
        chunking: meta.chunking,
        analyzerVersion: meta.analyzerVersion ?? '',
        sidecarFormat: SIDECAR_FORMAT,
        modelId: meta.modelId ?? LEGACY_ENGLISH_MODEL_ID,
        revision: meta.revision ?? null,
        dim: meta.embeddingDim,
    };
}

// Should an index-write pass STAMP the live identity into its meta (and refit the dense-cosine
// background), or carry the prior meta's fields forward?
//
//   - A FULL reindex always stamps.
//   - An INCREMENTAL pass keeps prevMeta, so a few changed files can't mark a stale index as current.
//     Exception: the store was empty when the pass began, so everything it writes is from this build.
//     Without that exception a cold build stays unstamped and the gate reindexes forever.
//
// The trigger must be "store was empty", never "prevMeta lacks identity": a NON-empty store without
// identity is a LEGACY index, and stamping it would pass off old vectors as current.
export function shouldStampLiveIdentity(mode: 'full' | 'incremental', storeWasEmpty: boolean): boolean {
    return mode === 'full' || storeWasEmpty;
}

// Must an incremental pass leave changed notes alone until the full reindex, because what it would write
// does not belong beside what is stored? Two cases: other weights, or other chunking.
//
// Weights: modelId alone is not enough, since new weights can keep the repo name and move only the
// revision. chunk_ids hash text, so old and new vectors share ids. The flush after such a delta would
// write sidecar meta at the NEW identity over shards of OLD vectors, and rebuildFromSidecar would
// accept them.
//
// `live.modelId` is the loaded embedder's. An index with neither revision nor chunkerVersion was never
// stamped (a build cut off early, or legacy). It is refused only when the live weights have a content
// id, because nothing else says what its vectors came from. An empty store has nothing to mix with.
//
// Chunking: the vectors are fine, but the same restamp makes rebuildFromSidecar accept this device's
// half-converted shards, and every long note not yet edited drops out of search. Waiting also makes a
// toggle that is undone before the reindex free.
export function deltaMustWait(
    meta: Pick<MetaConfig, 'modelId' | 'chunkerVersion' | 'revision' | 'chunking'>,
    live: { modelId: string; revision: string | null; chunking?: string; hasContentId: boolean },
    storeWasEmpty: boolean,
): boolean {
    if ((meta.modelId ?? LEGACY_ENGLISH_MODEL_ID) !== live.modelId) return true;
    if (storeWasEmpty) return false;
    if ((meta.chunking ?? '') !== (live.chunking ?? '')) return true;
    if (meta.revision === undefined && meta.chunkerVersion === undefined) return live.hasContentId;
    return (meta.revision ?? null) !== live.revision;
}

// Can a version-mismatched index be healed without embedding (stamp the live identity in place), or must
// it take the full reindex / wait path? Decides from the stored meta alone whether stamping is SAFE;
// reconcileIdentityInPlace (search.ts) then proves the files are unchanged and does the I/O.
//
//   'stale': a PRESENT chunkerVersion (a real stamp that the gate found differing), or a stored
//     modelId/dim other than the live build's. The second is the CROSS-MODEL GUARD: vectors from
//     another model must never be stamped current, because the results would be garbage, not just old.
//   'eligible': merely UNSTAMPED, same model and dim. chunkerVersion can't be verified without
//     re-chunking (the tokenizer cost this avoids on mobile), so it is assumed current. Worst case is
//     stale chunk BOUNDARIES. Weights with a content id are stricter: reindexAllInner records the
//     revision and chunking when it resets the store, so a cut-off rebuild says what it used, and one
//     that says nothing or something else is 'stale'.
export function identityHealEligibility(
    meta: Pick<MetaConfig, 'chunkerVersion' | 'modelId' | 'embeddingDim' | 'revision' | 'chunking'>,
    live: { modelId: string; dim: number; contentId?: string; chunking?: string } = { modelId: MODEL_ID, dim: EMBEDDING_DIM, contentId: ACTIVE_MODEL_SPEC.weightsId, chunking: chunkingProfile() },
): 'stale' | 'eligible' {
    if (meta.chunkerVersion !== undefined) return 'stale';                 // present, differing → genuinely old
    if (meta.modelId !== live.modelId || meta.embeddingDim !== live.dim) return 'stale'; // cross-model guard
    if (live.contentId && meta.revision !== live.contentId) return 'stale';              // same model, other weights
    if ((meta.chunking ?? '') !== (live.chunking ?? '')) return 'stale';
    return 'eligible';
}

// The (modelId, embeddingDim) pair an INCREMENTAL meta write should record. Both describe the same stored
// vectors, so take BOTH from prevMeta or (cold first build, `live` given) BOTH from the live build.
// Mixing them records a meta that describes no real index.
export function carriedModelFields(
    prev: Pick<MetaConfig, 'modelId' | 'embeddingDim'>,
    live: { modelId: string; dim: number } | null,
): { modelId: string | undefined; embeddingDim: number } {
    // A stamped prev wins: on a cold-build delta the embed path already wrote the ACTUAL embedder's
    // modelId, which can differ from `live` (the build constant).
    if (prev.modelId != null) return { modelId: prev.modelId, embeddingDim: prev.embeddingDim };
    if (live) return { modelId: live.modelId, embeddingDim: live.dim };
    // Legacy unstamped index on an ordinary delta: leave it as stored so the gate still sees it as legacy.
    return { modelId: undefined, embeddingDim: prev.embeddingDim };
}
