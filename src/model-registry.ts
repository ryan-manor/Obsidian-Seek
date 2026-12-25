// Registry of the embedding models Seek can run, plus pure helpers for picking the active one
// and evicting a previous model's bytes.
//
// The model can't be bundled (marketplace plugins ship only main.js/manifest/css), so it is
// fetched from the HF CDN into the Cache API: per device, never synced. On iOS that is the only
// store that can hold it: requestUrl can't stream ~100 MB on mobile and a plugin can't write
// outside the vault.
//
// `repo` is the index's drift identity (embedder.ts MODEL_ID), so pointing ACTIVE_MODEL_KEY at
// another repo forces a full reindex. The sidecar version gate also checks identityRevision, so
// devices can't mix vectors from different weights. When the shipped repo or revision changes,
// append the new one to SHIPPED_MODELS, which is also what evicts the old one.

import type { Dtype, SeekSettings } from './types';
import type { MatchScale } from './dense-stats';
import { WGSL_SELFTEST_EG2 } from './wgsl-selftest-eg2';
import { WGSL_SELFTEST_JINA } from './wgsl-selftest-jina';
import { WGSL_SELFTEST_JINA_BC12 } from './wgsl-selftest-jina-bc12';
import { WGSL_SELFTEST_JINA_BC12FULL } from './wgsl-selftest-jina-bc12full';
import { TABLE_MEAN_JINA_BC12FULL } from './table-mean-jina-bc12full';

// One fixed input and the vector ONNX Runtime gives for it on ONE set of weights. The
// engine embeds it at load and refuses to run below minCos. `long` (Jina) is a second input of
// 96+ tokens, so the load also runs the kernels indexing uses: see seekSelfTest in
// iframe-runner.ts.
export interface EngineSelfTest { text: string; minCos: number; ids: number[]; vec: number[]; long?: { ids: number[]; vec: number[] } }

export interface ModelSpec {
    // Stable identity for storage namespacing. Equals `repo` for shipped models.
    key: string;
    // HF hub id (or a full base URL), used as the load base.
    repo: string;
    // Pinned commit sha: every download url uses it. null = track main. It is also the
    // index's revision stamp when the spec has no weightsId (identityRevision).
    revision: string | null;
    // Paths under the repo root. For 'eg2' / 'jina' this is the download list
    // (modelDownloadFiles); for other models the iframe derives the files from dtype.
    files: string[];
    // Shown in Settings instead of the repo name. The repo is part of the index identity,
    // so renaming that forces a reindex; this can change freely.
    label?: string;
    // Download size, for Settings.
    sizeMB?: number;
    dim: number;
    dtype: Dtype;
    // Encoder architecture, when it is not the default (granite / ModernBERT through
    // transformers.js or the Seek engine). 'eg2' = google/embeddinggemma-2 text tower: runs ONLY
    // on the Seek engine, with no ONNX Runtime fallback. 'jina' = jina-embeddings-v5-text-nano:
    // the Seek engine, then ONNX Runtime WASM, then text-only search (iframe-runner.ts
    // seekLadder, text-only.ts).
    engine?: 'eg2' | 'jina';
    // Prepended before tokenizing (the model card's retrieval prompts).
    prompts?: { query: string; document: string };
    // ONNX graph and its external weight file, relative to the repo root.
    graphFile?: string;
    dataFile?: string;
    // Content id of the weights (wgsl-engine/model-fingerprint.js). When set, it and not the hub
    // commit is the index's revision stamp (identityRevision), so new weights under the same repo
    // name force a rebuild on every device, and the engine refuses to load any other weights.
    // Never used to build a download url.
    weightsId?: string;
    // Mean of the token table's 128,000 text rows, base64 float32. Belongs to the weights.
    // Present = the build can pick preview sentences from the table (table-preview.ts).
    tableMean?: string;
    // Result floor and Matching % for these weights (dense-stats.ts). Cosine scales differ
    // per model, so new weights need new constants. Absent = no floor, corpus-relative %.
    matchScale?: MatchScale;
    // Upstream credit, shown in Settings. Set it when the upstream license requires one.
    credit?: { model: string; author: string; url: string; changes: string; license: string; licenseUrl: string };
    // Belongs to the weights, not to the architecture. Required for 'eg2' / 'jina'.
    selfTest?: EngineSelfTest;
}

// What the index records as "which weights".
export function identityRevision(spec: Pick<ModelSpec, 'revision' | 'weightsId'>): string | null {
    return spec.weightsId ?? spec.revision;
}

// granite-embedding-97m-multilingual-r2, int4 body and int4 embedding table. Built with
// `SEEK_MODEL=granite`.
export const ML97_GBQ4: ModelSpec = {
    key: 'tooape/granite-embedding-97m-multilingual-r2-GBQ4-ONNX',
    repo: 'tooape/granite-embedding-97m-multilingual-r2-GBQ4-ONNX',
    // Pinned so two devices can't mix vector spaces if the repo's `main` moves. Changing it
    // forces a full reindex and re-downloads the model (the resolve URL is the cache key).
    revision: '54db88c5667bd79b4aea24ea6027a7ef45a7bbb5',
    files: [
        'config.json',
        'tokenizer.json',
        'tokenizer_config.json',
        'special_tokens_map.json',
        'onnx/model_q4.onnx',
    ],
    dim: 384,
    dtype: 'q4',
};

// EXPERIMENTAL: google/embeddinggemma-2 text tower, symmetric block-32 int4 export, on the Seek
// engine only. 768-d Matryoshka output stored at `dim` (slice + renormalize in the iframe). NOT
// PUBLISHED: `repo` is the name it would ship under; load it through SEEK_MODEL_DIR, the
// LOCAL_MODEL base (embedder.ts) or a model-repo override.
export const EG2_GBQ4: ModelSpec = {
    key: 'tooape/embeddinggemma-2-GBQ4-ONNX',
    repo: 'tooape/embeddinggemma-2-GBQ4-ONNX',
    revision: null,
    files: [
        'tokenizer.json',
        'tokenizer_config.json',
        'onnx/model_gbq4_sym.onnx',
        'onnx/model_gbq4_sym.onnx_data',
    ],
    dim: 512,
    dtype: 'q4',
    engine: 'eg2',
    prompts: { query: 'task: search result | query: ', document: 'title: none | text: ' },
    graphFile: 'onnx/model_gbq4_sym.onnx',
    dataFile: 'onnx/model_gbq4_sym.onnx_data',
    selfTest: WGSL_SELFTEST_EG2,
};

// Weights derived from jina-embeddings-v5-text-nano-retrieval by Jina AI, licensed
// CC BY-NC 4.0 (non-commercial; Seek's MIT license does not cover them).
// https://huggingface.co/jinaai/jina-embeddings-v5-text-nano-retrieval
//
// The base spec of JINA_BUILDS: Seek's symmetric block-32 int4 export, 768-d output (last-token
// pooled), on the Seek engine with ONNX Runtime WASM as the CPU rung (same vectors, far slower).
// These weights are the untrained model with the vocab trimmed to 91k rows. NOT PUBLISHED:
// loaded through SEEK_MODEL_DIR.
export const JINA_GBQ4: ModelSpec = {
    key: 'tooape/jina-embeddings-v5-text-nano-trim91k-GBQ4-ONNX',
    repo: 'tooape/jina-embeddings-v5-text-nano-trim91k-GBQ4-ONNX',
    revision: null,
    files: [
        'tokenizer.json',
        'tokenizer_config.json',
        'onnx/model_gbq4_sym.onnx',
        'onnx/model_gbq4_sym.onnx_data',
    ],
    dim: 768,
    dtype: 'q4',
    engine: 'jina',
    prompts: { query: 'Query: ', document: 'Document: ' },
    graphFile: 'onnx/model_gbq4_sym.onnx',
    dataFile: 'onnx/model_gbq4_sym.onnx_data',
    credit: {
        model: 'jina-embeddings-v5-text-nano-retrieval',
        author: 'Jina AI',
        url: 'https://huggingface.co/jinaai/jina-embeddings-v5-text-nano-retrieval',
        changes: 'vocabulary trimmed, quantized to int4',
        license: 'CC BY-NC 4.0',
        licenseUrl: 'https://creativecommons.org/licenses/by-nc/4.0/',
    },
    selfTest: WGSL_SELFTEST_JINA,
};

// Weight builds of the Jina model, picked with SEEK_MODEL_BUILD (esbuild define). Only the
// default, bc12full, is on the hub; the others need SEEK_MODEL_DIR. To add one: export the
// weights, run research/wgsl-encoder/gen_fixtures_jina.py and gen_selftest_jina.mjs, add a line.
//   ''         the untrained model. No weightsId: existing indexes carry revision null, and
//              giving it one would force a reindex for the same vectors. Its self-test still
//              rejects other weights.
//   bc12       distilled + quantization-aware trained.
//   bc12full   bc12's encoder weights with the full 128,256-row vocab and Jina's own
//              tokenizer.json. Changing its repo name forces a reindex; moving `revision` to a
//              commit with the same weights only downloads them again.

// Fit on bc12; valid for bc12full too, whose cosines are the same.
const BC12_MATCH: MatchScale = { floor: 0.375, mid: 0.62, scale: 0.13 };
export const JINA_BUILDS: Record<string, ModelSpec> = {
    '': JINA_GBQ4,
    bc12: { ...JINA_GBQ4, label: 'Jina v5 nano (bc12)', weightsId: WGSL_SELFTEST_JINA_BC12.weightsId, selfTest: WGSL_SELFTEST_JINA_BC12, matchScale: BC12_MATCH, credit: { ...JINA_GBQ4.credit!, changes: 'vocabulary trimmed, further trained, quantized to int4' } },
    bc12full: {
        ...JINA_GBQ4,
        key: 'tooape/jina-embeddings-v5-text-nano-retrieval-seek-GBQ4-ONNX',
        repo: 'tooape/jina-embeddings-v5-text-nano-retrieval-seek-GBQ4-ONNX',
        revision: 'd5bfc03a884dd627a7083bfe9e8b76981bec3a54',
        label: 'Jina v5 nano', sizeMB: 150, weightsId: WGSL_SELFTEST_JINA_BC12FULL.weightsId, selfTest: WGSL_SELFTEST_JINA_BC12FULL,
        tableMean: TABLE_MEAN_JINA_BC12FULL, matchScale: BC12_MATCH, credit: { ...JINA_GBQ4.credit!, changes: 'further trained, quantized to int4' },
    },
};
declare const __SEEK_MODEL_BUILD__: string | undefined;
const MODEL_BUILD = typeof __SEEK_MODEL_BUILD__ === 'string' ? __SEEK_MODEL_BUILD__ : 'bc12full';
const JINA_ACTIVE = JINA_BUILDS[MODEL_BUILD];
// Falling back to the untrained spec would stamp the wrong weights. esbuild.config.mjs also
// fails the build; this covers any other bundler (the eval).
if (!JINA_ACTIVE) throw new Error(`unknown SEEK_MODEL_BUILD '${MODEL_BUILD}'`);

export const MODEL_REGISTRY: Record<string, ModelSpec> = {
    [ML97_GBQ4.key]: ML97_GBQ4,
    [EG2_GBQ4.key]: EG2_GBQ4,
    [JINA_ACTIVE.key]: JINA_ACTIVE,
};

// The model Seek ships with. Build-time switch: `SEEK_MODEL=eg2|granite npm run build` (esbuild
// define). Absent (the default build, and vitest) = Jina.
declare const __SEEK_MODEL__: string | undefined;
const BUILD_MODEL = typeof __SEEK_MODEL__ === 'string' ? __SEEK_MODEL__ : '';
export const ACTIVE_MODEL_KEY = BUILD_MODEL === 'eg2' ? EG2_GBQ4.key : BUILD_MODEL === 'granite' ? ML97_GBQ4.key : JINA_ACTIVE.key;

// Test builds only. SEEK_MODEL_DIR (esbuild define) = a folder holding the model repo layout,
// loaded through Obsidian's resource scheme instead of the hub repo. Absolute = desktop only;
// vault-relative also works on mobile.
declare const __SEEK_MODEL_DIR__: string | undefined;
export const BUILD_MODEL_DIR = typeof __SEEK_MODEL_DIR__ === 'string' ? __SEEK_MODEL_DIR__ : '';
// EG2 builds never start the first index on their own: with an empty index, startup reconcile
// and edit flushes do nothing until a manual reindex (Settings).
export const MANUAL_FIRST_INDEX = BUILD_MODEL === 'eg2';

// The active spec, ignoring any settings override.
export const ACTIVE_MODEL_SPEC = MODEL_REGISTRY[ACTIVE_MODEL_KEY];

// One-off spec from the debug-only settings override, or null. Its identity is the override
// repo, so loading it drifts against the stored index like a real model switch.
export function resolveOverrideSpec(settings: SeekSettings): ModelSpec | null {
    const repo = settings.modelRepoOverride?.trim();
    if (!repo) return null;
    return {
        key: repo,
        repo,
        revision: settings.modelRevisionOverride?.trim() || null,
        files: ML97_GBQ4.files, // assumes the standard transformers.js repo layout
        // The width stored, not the repo's own: the iframe slices a wider output to it and
        // throws on a narrower one.
        dim: ACTIVE_MODEL_SPEC.dim,
        dtype: ML97_GBQ4.dtype,
    };
}

export function activeModelSpec(settings: SeekSettings): ModelSpec {
    return resolveOverrideSpec(settings) ?? ACTIVE_MODEL_SPEC;
}

export const modelSizeMB = (spec: ModelSpec): number => spec.sizeMB ?? 100;

// Files to download as their own step before the load, or null when transformers.js
// fetches them inside it (granite, whose GPU steps are bounded one by one instead) or
// when the load is not from the hub (a local base url, a debug override).
export function modelDownloadFiles(spec: ModelSpec, loadId: string): string[] | null {
    if (!spec.engine || loadId !== spec.repo || loadId.includes('://')) return null;
    return [...new Set([...spec.files, 'config.json'])];
}

// ---- Cache-API eviction (parent-side; orchestrated from main.ts) --------------
// transformers.js keys cached files by the HF resolve URL
// `https://huggingface.co/<repo>/resolve/<rev>/<file>`.

export const TRANSFORMERS_CACHE_NAME = 'transformers-cache';

// Every model a public release has downloaded, oldest first; the last is this version's.
// Append only, never edit an entry: the older ones are what eviction deletes. An old model can
// only come back as a new commit, or vaults on the version in between delete it.
export const SHIPPED_MODELS: readonly { repo: string; revision: string }[] = [
    { repo: 'tooape/granite-embedding-97m-multilingual-r2-GBQ4-ONNX', revision: '54db88c5667bd79b4aea24ea6027a7ef45a7bbb5' },
    { repo: 'tooape/jina-embeddings-v5-text-nano-retrieval-seek-GBQ4-ONNX', revision: 'd5bfc03a884dd627a7083bfe9e8b76981bec3a54' },
];

// True if `url` is an HF model fetch for the exact commit an earlier release shipped. Vaults on one
// device share the cache and may run different Seek versions, so anything this version does not
// know (a newer model, another plugin's) is kept. So is the running model (a granite build).
export function shouldEvictCacheUrl(
    url: string,
    active: Pick<ModelSpec, 'repo' | 'revision'>,
    shipped: typeof SHIPPED_MODELS = SHIPPED_MODELS,
): boolean {
    return shipped.slice(0, -1).some(old => {
        const running = old.repo === active.repo && (!active.revision || active.revision === old.revision);
        return !running && isCacheUrlForRepo(url, old.repo) && url.includes(`/resolve/${old.revision}/`);
    });
}

export interface EvictionResult { seen: number; deleted: number }

// True if `url` is an HF model fetch for exactly `repo`.
export function isCacheUrlForRepo(url: string, repo: string): boolean {
    if (!url.includes('huggingface.co') || !url.includes('/resolve/')) return false;
    return url.includes(`/${repo}/resolve/`);
}

// Delete the active model's cached bytes (settings "Delete model"), leaving the runtime and
// other repos. Best-effort: seen === 0 means the parent can't see the iframe's cache (iPhone).
export async function deleteModelCaches(
    caches: CacheStorage,
    repo: string,
): Promise<EvictionResult> {
    if (!(await caches.has(TRANSFORMERS_CACHE_NAME))) return { seen: 0, deleted: 0 };
    const cache = await caches.open(TRANSFORMERS_CACHE_NAME);
    const reqs = await cache.keys();
    let deleted = 0;
    for (const req of reqs) {
        if (isCacheUrlForRepo(req.url, repo)) {
            // One rejected delete must not strand the rest of the model's bytes.
            try { if (await cache.delete(req)) deleted++; } catch { /* skip this key */ }
        }
    }
    return { seen: reqs.length, deleted };
}

// Delete cached files of models earlier releases shipped. Best-effort: with no visible cache it
// returns {0,0} and the OS reclaims the old bytes. The caller logs `seen`.
export async function evictStaleModelCaches(
    caches: CacheStorage,
    active: Pick<ModelSpec, 'repo' | 'revision'>,
): Promise<EvictionResult> {
    if (!(await caches.has(TRANSFORMERS_CACHE_NAME))) return { seen: 0, deleted: 0 };
    const cache = await caches.open(TRANSFORMERS_CACHE_NAME);
    const reqs = await cache.keys();
    let deleted = 0;
    for (const req of reqs) {
        if (shouldEvictCacheUrl(req.url, active)) {
            if (await cache.delete(req)) deleted++;
        }
    }
    return { seen: reqs.length, deleted };
}

// ---- Cache-API download probe (read-only; for the settings model status) -------
export interface ModelCacheStatus {
    // The ONNX weights are in the Cache API, not just the small JSON configs of an aborted
    // fetch. Survives reloads. Distinct from "loaded into memory".
    downloaded: boolean;
    // navigator.storage persistence: true = won't be evicted under pressure, false = may be,
    // null = API unavailable.
    persisted: boolean | null;
}

// Read-only probe of whether the model is cached. Matches URL fragments, because the revision
// segment varies by load path. Never throws, so it can't blank the settings tab. On iPhone the
// parent may not see the iframe's cache; the caller then falls back to the model-delivery log.
export async function probeModelDownloaded(
    caches: CacheStorage,
    spec: ModelSpec,
): Promise<ModelCacheStatus> {
    let persisted: boolean | null = null;
    try {
        if (typeof navigator !== 'undefined' && navigator.storage?.persisted) {
            persisted = await navigator.storage.persisted();
        }
    } catch { /* unsupported / private mode */ }
    try {
        if (!(await caches.has(TRANSFORMERS_CACHE_NAME))) return { downloaded: false, persisted };
        const cache = await caches.open(TRANSFORMERS_CACHE_NAME);
        const reqs = await cache.keys();
        // Weights present = fully downloaded; configs alone = an aborted fetch.
        const weightFile = spec.dataFile ?? spec.files.find(f => f.endsWith('.onnx')) ?? spec.files[spec.files.length - 1];
        const downloaded = reqs.some(r =>
            r.url.includes(`/${spec.repo}/resolve/`) && r.url.includes(weightFile));
        return { downloaded, persisted };
    } catch {
        return { downloaded: false, persisted };
    }
}
