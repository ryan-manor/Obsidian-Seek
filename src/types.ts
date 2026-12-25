// Core types for Seek: chunk model, settings and their migrations, NDJSON log schema.

export type Device = 'webgpu' | 'wasm';
// 'wgsl' = Seek engine (hand-written WebGPU encoder), falling back to the ORT
// ladder. 'wgsl-wasm' = Seek engine, falling back straight to CPU (iPhone, Android).
export type RequestedDevice = Device | 'auto' | 'wgsl' | 'wgsl-wasm';
export type Dtype = 'q4f16' | 'q4' | 'q8' | 'fp32';

// Bump when a LogEntry shape changes; it is stamped into load entries and the report. Log files
// outlive plugin versions, so old rows must still parse: only add optional fields, never change
// what an existing one means, and note on the field what absence means ("vN" = added in N).
// Old rows may carry fields of removed features: hubGateFired, hubTopDegree, specTriggered.
export const LOG_SCHEMA_VERSION = 24;

// ---- chunk model ----

export interface ChunkMetadata {
    tags: string[];
    aliases: string[];
    created: string | null;
    modified: string | null;
    // Frontmatter values by key: the store behind `[key:value]` filters and the BM25 properties
    // field. Scalars are string-coerced; lists stay string[] and match if any element matches.
    // tags and aliases are not repeated here (they have their own fields).
    properties: Record<string, string | string[]>;
}

// Structured filters that parseQuery() (query-parser.ts) extracts from a raw query. A null
// QueryFilters means the query had no inline operators. `tagsMatchAll` is always set: a note must
// carry every tag in the query.
export interface QueryFilters {
    tags: string[] | null;
    tagsMatchAll: boolean;
    // An array holds the values of a repeated key; a note must match all of them.
    frontmatter: Record<string, string | string[]> | null;
    includePaths: string[] | null;
    // `[price>50]` / `[price<200]` / `[price=160]`, value a finite number. Applies only to
    // properties declared Number (see FilterContext). `>` and `<` include the bound. Null = none.
    numeric: Array<{ key: string; op: '<' | '>' | '='; value: number }> | null;
    // `after:D` / `before:D`, as raw parseDateMs-able strings. Both EXCLUDE the typed period
    // (query-parser.ts periodBoundsMs). They read the Recency date field (FilterContext.dateField),
    // so they bind only when Recency is on.
    dateAfter: string | null;
    dateBefore: string | null;
    // Keys compared with an operator although not declared Number (`[pageType<notes]`). The
    // matcher then returns 0 results rather than silently substring-matching. Null = none.
    numericTypeMismatch: string[] | null;
    // Bare-word negation (`-term`): normalized tokens; a note is excluded if any appears in its
    // title or content. Applied per note in search(), because compileMatcher sees only metadata.
    exclude: string[] | null;
}

// Vault facts the pure parser/matcher can't read themselves (they never import `obsidian`).
// search.ts resolves this once per query. No ctx = permissive: any key may compare, dates
// use `created`.
export interface FilterContext {
    // The date field `before:`/`after:` target. null when Recency is off: the parser then
    // leaves a typed `before:`/`after:` as plain search text.
    dateField: { key: RecencyKeyChoice; createdProp: string } | null;
    // Properties declared Number in Obsidian's type registry (prop-types.ts).
    numericKeys: Set<string>;
}

export interface Chunk {
    chunk_id: string;
    title: string;            // hierarchical: "Note Title > H1 > H2"
    content: string;
    note_path: string;
    heading_path: string[];
    metadata: ChunkMetadata;
    // 1-based lines in the raw note file, frontmatter included, so they work directly with
    // editor.setCursor and scrollIntoView. The chunker shifts its body offsets back to these.
    start_line: number;
    end_line: number;
    // True only on the chunk of a note with no body text. Its vector is just the title, a near
    // neighbour of any content-free query, so the ranker floors its dense score; BM25's title
    // weight keeps it findable. search.ts alignCandidate also sets it, on a copy, for a
    // candidate with no usable vector.
    lexicalOnly?: boolean;
    // Title for display on the parts of a split section: `<title> (part N)` or `(passage N)`.
    // Absent on whole chunks (fall back to `title`). Keep the marker out of `title`, which is
    // embedded, BM25-indexed and hashed into chunk_id.
    displayTitle?: string;
    // Note-level frontmatter values (chunker.ts buildDenseSuffix), the same on every chunk of
    // the note. A chunk_id input only: the embedded suffix is derived per chunk by
    // goForwardDenseParts. Absent when no value qualifies.
    denseSuffix?: string;
    // Raw substrings cleanDenseBody dropped from this chunk's section: wikilink targets behind
    // aliases and URLs (dense-clean.ts extractLinkTerms). Folded into the BM25 `content` field
    // only, so `theverge.com` still matches a clipping that links it. Not embedded, not in
    // snippets and not in chunk_id, so equal ids can carry different link_terms. Parts of a
    // split section all carry the section's whole value.
    link_terms?: string;
}

// One searchable section of a `.base` file (base-extractor.ts): one per indexable view plus a
// base-level entry. chunker.ts chunkBase turns each into a Chunk.
export interface BaseView {
    // The view's display name (goes into the title and heading_path), or null for the
    // base-level entry.
    viewName: string | null;
    // Base name, inherited top-level filter literals, this view's own literals and the view
    // name, deduped. Never empty.
    content: string;
}

// A chunk without its body text: what the `chunk_meta` store and the resident search frame
// hold. Bodies live in `chunk_body` and are fetched when needed (snippets, `-term`
// negation, BM25 refit).
export type ChunkMeta = Omit<Chunk, 'content'>;

// User settings (Plugin.saveData). The orchestrator holds this same object, so a change
// applies to the next search. Fields described as "per search" need no reindex or refit.
export interface SeekSettings {
    // Dense weight: hybrid = w*dense_norm + (1-w)*bm25_norm. 1 = pure semantic, 0 = pure
    // lexical. Per search. Values stored under settingsRev < 2 are on another scale
    // (migrateSettings).
    denseWeight: number;

    // Additive title/alias boost (fusion.ts titleMatchBoost): applies when every query token matches
    // the title or an alias, scaled by how much of it the query covers. Stages are in settings-tab.ts
    // TITLE_VALUE. Ranking gains level off at the default; beyond it, a title hit (even a partial
    // prefix, "car" for Carboni's) jumps notes with better bodies on exploratory queries. Per search.
    navTitleBoost: number;

    // Which date "recent" means, vault-wide: recency score, recency candidates, browse order
    // and before:/after: all read it through fusion.ts recencyDate, so they cannot disagree.
    // 'modified' = file mtime at indexing: the only date every note has, but sync, vault copies
    // and bulk edits churn it. 'created' = the createdProp property, opt-in. Per search.
    recencyKey: RecencyKeyChoice;

    // Frontmatter property holding a note's creation date. `created` is only a convention;
    // other vaults use `date created`, `created_at` and so on. Picked from the vault's
    // date-typed properties (prop-types.ts), never free text. Strict: a note without it has no
    // date, with no filename or mtime fallback. Per search.
    createdProp: string;

    // Weight of the additive recency term: final = hybrid + epsilon*recency + titleBoost, with
    // recency in [0,1], so this is the most a brand-new note can gain. 0 = off. Stages (paired
    // with the half-life below) are in settings-tab.ts RECENCY_VALUE. Above about 0.1 a fresh
    // note can pass a clearly better older one. Per search.
    recencyEpsilon: number;

    // Age in days at which the recency signal halves (fusion.ts computeRecencyScore). Undated
    // notes score 0. Do not shorten it to 7-30 days for a "browse by date" feel: the far field
    // drops to zero, and when nothing matches well recency then orders the whole result list
    // by date. Per search.
    recencyHalfLifeDays: number;

    // Typo tolerance. Edit distance scales with term length and skips CJK and digit-bearing
    // tokens (bm25.ts FUZZY_BY_LENGTH). Per search.
    fuzzyEnabled: boolean;

    // Prefix matching on the last query token only, 3 chars or more: it is the one still being
    // typed (bm25.ts PREFIX_LAST_TOKEN). Per search.
    prefixLastToken: boolean;

    // Query-side synonym expansion from note aliases (synonyms.ts), at a discount. Hidden.
    // A token shared by more than one alias class, or above synonyms.ts SYNONYM_DF_CEILING, is
    // never expanded. The dictionary rebuilds with the BM25 cache; no reindex.
    synonymExpansion: boolean;

    // Phrase-trigger expansion mined from the vault's piped wikilinks (link-dict.ts, synonyms.ts
    // matchPhrases): `[[Query Understanding|QU]]` lets "query understanding" also query QU.
    // Hidden. The dictionary is built on the first search with this on (or seek:search
    // synv2=true), so off costs nothing.
    synonymsV2: boolean;

    // Index frontmatter property values as a BM25 field (bm25.ts extractPropertiesText), so
    // "san francisco restaurants" finds a note that says so only in its properties. A toggle
    // refits BM25 on the next search; no embedding reindex.
    searchableProperties: boolean;

    // Index the section heading path as a BM25 field. Without it heading words are invisible to
    // BM25: neither `title` nor the section content carries them there. Hidden. A toggle refits
    // BM25 on the next search; no embedding reindex.
    headingsField: boolean;

    // "Boosted BM25" preset: aliases 9, tags 2, headings 4 (search.ts bm25FieldBoosts). It also
    // forces the headings field on, which refits BM25. Under `bm25f` the boosts are ignored and
    // only that indexing half applies.
    boostedBm25: boolean;

    // BM25F lexical model (bm25f.ts): one saturation and one IDF per term across fields. Off =
    // MiniSearch's per-field sum, kept for A/B (per query: seek:search bm25f=false). Per search:
    // both models read the same index. Hidden.
    bm25f: boolean;

    // Soft AND: scale each doc's BM25 by the fraction of distinct query terms it matched
    // (bm25.ts BM25_COVERAGE_POW), so a page matching one of two terms can't win on that term
    // alone. No effect on single-term queries. Never zeroes a partial match; a hard AND loses
    // too much recall. Per search.
    bm25Coverage: boolean;

    // Honor Obsidian's "Excluded files" (metadataCache.isUserIgnored): moving a note into an
    // ignored folder drops its chunks, moving it out re-indexes it. EXCLUDED_PREFIXES applies
    // regardless. Takes effect on the next reindex or delta.
    honorIgnoredFolders: boolean;

    // Index `.base` files as well as markdown. Takes effect on the next reindex or delta. Both
    // the collection (search.ts indexableFiles) and the file watcher (main.ts isIndexableFile)
    // must gate on it.
    indexBases: boolean;

    // Split sections over 192 tokens into 96-256 token passages (para-chunks.ts), each its own
    // vector, BM25 document and result. Off = one chunk per section up to 512 tokens. Part of
    // the index identity (identity.ts `chunking`), so a toggle marks the index stale until a
    // full reindex, on every device that reads this data.json (each picks it up at plugin load).
    paragraphChunks: boolean;

    // Score line per result in the search modal (Matching %, recency, title boost). Hidden, and
    // the toggle disabled, until the vault has MATCH_STRENGTH_MIN_NOTES notes and a full pass
    // has produced dense background stats. Applies when the modal next opens.
    showScores: boolean;

    // Diagnostic only, no UI. On = log the 50-deep ranking trace per search and the
    // index-progress rows. Off = the top 10 and no progress rows, to bound the append-only log.
    verboseTrace: boolean;

    // Replace paths, titles and query text in the diagnostic report with salted tokens
    // (redact.ts). On by default because the report is made to be pasted into a public issue.
    // Turn it off to investigate relevance, where the query and the notes are the evidence.
    redactReport: boolean;

    // Show the keyboard-hint footer in the search modal. Applies when the modal next opens.
    showHotkeyHints: boolean;

    // Where ⌘/Ctrl+Enter or ⌘/Ctrl+click opens a result, with the modal kept open. A plain open
    // always replaces the current tab. Mobile coerces this to 'tab' (search-modal.ts
    // altOpenTarget): it has no splits or popouts, but a desktop choice can arrive by sync.
    altOpenLocation: AltOpenLocation;

    // Hidden: re-broadcast settled searches and result opens on the workspace event bus, for a
    // companion logger plugin (main.ts emitSeekSearch). Any installed plugin can subscribe, so
    // the public build ships it off: promote.config.mjs rewrites the default below and fails the
    // promotion if an ON default survives.
    searchEventRelay: boolean;

    // The compute backend is deliberately not a setting: it belongs to the device, and data.json
    // syncs, so an iPad's WebGPU choice would leak onto an iPhone. It lives in per-device
    // localStorage (platform.ts resolveDevice / getBackendOverride).

    // Write the vector index to vault files too (sidecar.ts, sidecar-sync.ts). Vault files sync
    // between devices and survive iOS IndexedDB eviction, so a fresh or evicted device hydrates
    // instead of re-embedding. Costs MBs of synced files. Obsidian Sync carries them only with
    // plugin-file sync enabled. Hidden.
    sidecarEnabled: boolean;

    // Where the sidecar folder lives. 'config' = `.obsidian/plugins/<id>/index`, with
    // `.obsidian` literal and not vault.configDir: the Override Config Folder is per device and
    // never synced, so resolving against it made devices read different paths and find nothing.
    // 'visible' = a folder at the vault root, for Obsidian Sync with a renamed config folder,
    // which never receives `.obsidian/`.
    sidecarIndexLocation: SidecarIndexLocation;

    // Settings-schema revision for one-time migrations (migrateSettings, plus the sidecar move
    // in main.ts onload). A data.json without it is rev 1.
    settingsRev: number;

    // Debug-only: load this Hugging Face repo instead of the shipped model. It becomes the
    // index's model identity, so switching it needs a full reindex like a real model swap.
    modelRepoOverride?: string;
    modelRevisionOverride?: string;
}

// See SeekSettings.recencyKey.
export type RecencyKeyChoice = 'created' | 'modified';

// See SeekSettings.altOpenLocation. Values mirror workspace.getLeaf()'s PaneType.
export type AltOpenLocation = 'tab' | 'split' | 'window';

// See SeekSettings.sidecarIndexLocation.
export type SidecarIndexLocation = 'config' | 'visible';

export const DEFAULT_SETTINGS: SeekSettings = {
    denseWeight: 0.9,          // also the Default search strategy (settings-tab.ts STRATEGY_VALUE)
    navTitleBoost: 0.15,       // keep equal to the Default stage (settings-tab.ts TITLE_VALUE)
    recencyKey: 'modified',
    createdProp: 'created',
    recencyEpsilon: 0,         // recency ships off
    recencyHalfLifeDays: 180,
    fuzzyEnabled: true,
    prefixLastToken: true,
    synonymExpansion: true,
    synonymsV2: false,
    searchableProperties: true,
    headingsField: true,
    boostedBm25: false,
    bm25f: true,
    bm25Coverage: true,
    honorIgnoredFolders: true,
    indexBases: true,
    paragraphChunks: true,
    showScores: false,
    verboseTrace: false,
    redactReport: true,
    showHotkeyHints: true,
    altOpenLocation: 'tab',
    searchEventRelay: false,   // OFF (hidden): workspace-event relay for a companion logger plugin; set true in data.json to enable — see field comment
    sidecarEnabled: true,
    sidecarIndexLocation: 'config',
    settingsRev: 15,           // bump with a migration in migrateSettings and the stamp at its end
};

// One-time migrations keyed on the persisted settingsRev, applied to the raw data.json before it
// is merged over DEFAULT_SETTINGS: otherwise a stale persisted value wins over a changed default.
// A new key needs none, because Object.assign backfills it. Mutates and returns `raw`.
//
// The rev-4 sidecar file move does disk I/O, so it lives in main.ts onload.
const LEGACY_BM25F_KNOB_KEYS = ['bm25fTitle', 'bm25fAliases', 'bm25fProperties', 'bm25fBody', 'bm25fK1'] as const;

export function migrateSettings(raw: Partial<SeekSettings>): Partial<SeekSettings> {
    const fromRev = raw.settingsRev ?? 1;
    // Rev 2: denseWeight changed scale. Drop the old value so the default takes over.
    if (raw.denseWeight !== undefined && fromRev < 2) delete raw.denseWeight;
    // Rev 5: three hidden toggles become ON for everyone (their UI is gone). The two numbers
    // move only from the exact old default, so a hand-tuned value survives. A leftover 0.8
    // navTitleBoost would otherwise read as the "High" stage.
    if (fromRev < 5) {
        raw.synonymExpansion = true;
        raw.headingsField = true;
        raw.sidecarEnabled = true;
        if (raw.navTitleBoost === undefined || raw.navTitleBoost === 0.8) raw.navTitleBoost = 0.5;
        if (raw.recencyEpsilon === undefined || raw.recencyEpsilon === 0.02) raw.recencyEpsilon = 0;
    }
    // Rev 6: `debugMode` was renamed `showScores`. Carry the user's choice over and drop the
    // old key.
    if (fromRev < 6) {
        const legacy = raw as { debugMode?: boolean };
        if (raw.showScores === undefined && legacy.debugMode !== undefined) raw.showScores = legacy.debugMode;
        delete legacy.debugMode;
    }
    // Rev 7: searchableProperties defaults ON. A deliberate `false` can't be told apart from the
    // old default, so it moves too.
    if (fromRev < 7 && (raw.searchableProperties === undefined || raw.searchableProperties === false)) {
        raw.searchableProperties = true;
    }
    // Rev 8: denseWeight default 0.80 -> 0.85. Only the exact old default moves.
    if (fromRev < 8 && raw.denseWeight === 0.80) raw.denseWeight = 0.85;
    // Rev 9: the Recency "High" stage's half-life is 90, not 270. The stage picker reads only
    // epsilon, so a leftover 270 would still show as High. Only that stage ever wrote 270.
    if (fromRev < 9 && raw.recencyHalfLifeDays === 270) raw.recencyHalfLifeDays = 90;
    // Rev 10 and 11: drop the keys of two removed features.
    if (fromRev < 10) delete (raw as { hubBonus?: number }).hubBonus;
    if (fromRev < 11) delete (raw as { specificityBoost?: number }).specificityBoost;
    // Same for advPreviews, a removed toggle: previews by meaning are always on.
    delete (raw as { advPreviews?: boolean }).advPreviews;
    // Rev 12: title boost stages moved, Default 0.5 -> 0.25 and High 0.8 -> 0.5. The settings
    // tab only writes stage values, so map each old one to the new; anything else is hand-tuned.
    if (fromRev < 12) {
        // else-if: High's new value is Default's old one.
        if (raw.navTitleBoost === 0.5) raw.navTitleBoost = 0.25;
        else if (raw.navTitleBoost === 0.8) raw.navTitleBoost = 0.5;
    }
    // Rev 13: the Search strategy dropdown wrote a hard-coded 0.8, undoing rev 8. `< 14`, not `< 13`:
    // an older build on a synced device can still write 0.8 under a rev-13 stamp. From rev 14 on, 0.8
    // can be a deliberate pick.
    if (fromRev < 14 && raw.denseWeight === 0.8) raw.denseWeight = 0.85;
    // Rev 15: title boost stages moved again, Default 0.25 -> 0.15 and High 0.5 -> 0.25. Must run
    // after rev 12, so an older install passes through both and stays on the stage it picked.
    if (fromRev < 15) {
        if (raw.navTitleBoost === 0.25) raw.navTitleBoost = 0.15;
        else if (raw.navTitleBoost === 0.5) raw.navTitleBoost = 0.25;
        // Search strategy stages: Default 0.85 -> 0.90, Keyword weighted 0.30 -> 0.65. Must run after
        // the 0.80 repair above, so older installs land on 0.90 too.
        if (raw.denseWeight === 0.85) raw.denseWeight = 0.9;
        else if (raw.denseWeight === 0.3) raw.denseWeight = 0.65;
    }
    // The BM25F knobs are per-query only (seek:search title= aliases= props= body= k1=). Drop
    // persisted copies from old builds. Idempotent, so it needs no rev.
    for (const k of LEGACY_BM25F_KNOB_KEYS) delete (raw as Record<string, unknown>)[k];
    // Never downgrade the stamp: a data.json synced from a newer Seek must keep its rev, or that
    // device re-runs its migrations, and the conditional moves misfire the second time.
    raw.settingsRev = Math.max(fromRev, 15);
    return raw;
}

// Below this many notes the dense background can't be calibrated, so match strength is not shown.
export const MATCH_STRENGTH_MIN_NOTES = 200;

export interface ScoredChunk extends Chunk {
    score: number;
    ranking_signals: {
        dense: number;
        bm25: number;
        hybrid: number;
        recency: number;
        title_boost: number;
        // Raw cosine (query · chunk), before the lexical-only floor and the per-query
        // normalization behind `dense`. `dense` always crowns a winner, even when nothing
        // matches; this says whether the dense channel found anything.
        denseRaw: number;
        // Display only, never a ranking input: denseRaw relative to the corpus background, in
        // [0,1] (dense-stats.ts calibratedConfidence). Absent without background stats, which
        // need a full reindex.
        confidence?: number;
    };
    snippet?: string;
    // Set when display-chunk selection swapped this row's chunk: the id of the chunk that
    // actually ranked the note. score and ranking_signals stay that chunk's.
    rank_chunk_id?: string;
    // Inputs to the open-position decision (open-position.ts decideOpenAt),
    // set by the main search path. Absent on filter-only browse results.
    open_signals?: OpenSignals;
}

// headingCov: share of query content tokens (synonyms included) in the
// displayed chunk's heading_path, the note's "# Title" H1 excluded. margin:
// hybrid(displayed chunk) minus the best hybrid among the note's other pooled
// chunks (pool minimum if none). Absent when the displayed chunk's hybrid is
// unknown (display swap with the chunk missing from the pool, empty pool): the
// open decision then allows only a heading jump.
export interface OpenSignals {
    headingCov: number;
    margin?: number;
}

// ---- heap + memory ----

export interface HeapMB {
    mb: number | null;
    available: boolean;
}

// performance.memory is Chromium-only: on iOS WebKit and Safari this is { mb: null, available: false }.
export function snapshotHeap(): HeapMB {
    const mem = (performance as unknown as { memory?: { usedJSHeapSize: number } }).memory;
    if (!mem) return { mb: null, available: false };
    return { mb: mem.usedJSHeapSize / 1e6, available: true };
}

export function heapDelta(before: HeapMB, after: HeapMB): number | null {
    if (before.mb == null || after.mb == null) return null;
    return after.mb - before.mb;
}

// `heapMB` is null on iOS. `storageMB` is navigator.storage.estimate().usage: on-disk IDB plus
// Cache API bytes, which works on iOS. It is not heap, but shows whether data reached disk.
export interface MemorySnapshot {
    heapMB: number | null;
    storageMB: number | null;
    timestampMs: number;
}

export async function snapshotMemory(): Promise<MemorySnapshot> {
    const heap = snapshotHeap();
    let storageMB: number | null = null;
    if (typeof navigator !== 'undefined' && navigator.storage?.estimate) {
        try {
            const est = await navigator.storage.estimate();
            storageMB = est.usage != null ? est.usage / 1e6 : null;
        } catch { /* swallow */ }
    }
    return {
        heapMB: heap.mb,
        storageMB,
        timestampMs: performance.now(),
    };
}

export function memoryDelta(before: MemorySnapshot, after: MemorySnapshot): {
    heapDeltaMB: number | null;
    storageDeltaMB: number | null;
    elapsedMs: number;
} {
    return {
        heapDeltaMB: before.heapMB != null && after.heapMB != null ? after.heapMB - before.heapMB : null,
        storageDeltaMB: before.storageMB != null && after.storageMB != null ? after.storageMB - before.storageMB : null,
        elapsedMs: after.timestampMs - before.timestampMs,
    };
}

// ---- distribution stats ----

// Summary of a sample, so the log does not carry raw arrays.
export interface DistributionStats {
    n: number;
    min: number;
    max: number;
    mean: number;
    p50: number;
    p95: number;
}

export function distributionStats(samples: number[]): DistributionStats | null {
    if (samples.length === 0) return null;
    const sorted = [...samples].sort((a, b) => a - b);
    const sum = sorted.reduce((s, v) => s + v, 0);
    const pick = (q: number) => sorted[Math.min(sorted.length - 1, Math.floor((q / 100) * (sorted.length - 1)))];
    return {
        n: sorted.length,
        min: sorted[0],
        max: sorted[sorted.length - 1],
        mean: sum / sorted.length,
        p50: pick(50),
        p95: pick(95),
    };
}

// ---- log entry types (NDJSON schema) ----

export interface InitEntry {
    type: 'init';
    timestamp: string;
    schemaVersion: number;
    buildTimestamp: string;
    transformersVersion: string;
    cdnUrl: string;
    iframeReady: boolean;
    // Wall time of the iframe build. 0 = the iframe was already live, not an instant build.
    initMs: number;
    pluginVersion: string;
    error: string | null;
}

export interface AdapterLimits {
    maxBufferSize: number | null;
    maxStorageBufferBindingSize: number | null;
    maxComputeWorkgroupSizeX: number | null;
    maxComputeInvocationsPerWorkgroup: number | null;
}

export interface PlatformEntry {
    type: 'platform';
    timestamp: string;
    isMobile: boolean;
    userAgent: string;
    iosVersion: number | null;
    gpuAvailable: boolean;
    gpuAdapterDescription: string | null;
    // true = software (SwiftShader-class) adapter, e.g. hardware acceleration is off: ORT's
    // WebGPU init then typically fails although gpuAvailable is true. null = not exposed.
    gpuIsFallbackAdapter: boolean | null;
    gpuAdapterLimits: AdapterLimits | null;
    storageUsedMB: number | null;
    storageQuotaMB: number | null;
    persistGranted: boolean | null;
    heapAvailable: boolean;        // false on iOS WebKit
    measureMemoryAvailable: boolean; // performance.measureUserAgentSpecificMemory exists
    crossOriginIsolated: boolean;  // required for measureUserAgentSpecificMemory
}

export interface LoadEntry {
    type: 'load';
    timestamp: string;
    requestedDevice: RequestedDevice;
    actualDevice: Device;
    // Engine that loaded, and why a requested 'wgsl' load fell back.
    engine?: 'ort' | 'wgsl';
    wgslError?: string | null;
    dtype: Dtype;
    // Dimension after MRL slicing, as stored. The model's native output can be larger.
    embeddingDim: number;
    coldStartMs: number;
    // Wall time of the ORT WebGPU warmup (one dispatch per batch x seq shape), included in
    // coldStartMs. null = no warmup ran: either skipped because the shaders are already
    // compiled (warmupSkipped true), or not needed on this engine (warmupSkipped false).
    warmupMs: number | null;
    warmupSkipped: boolean;
    heapBeforeMB: number | null;
    heapAfterMB: number | null;
    heapDeltaMB: number | null;
    storageBeforeMB: number | null;
    storageAfterMB: number | null;
    storageDeltaMB: number | null;
    webgpuAttempted: boolean;
    webgpuFailed: boolean;
    webgpuError: string | null;
    // ort-wasm glue override: 'jspi' | 'asyncify' (WebKit WebGPU) or 'plain' (wasm; the only
    // build with the CPU GatherBlockQuantized kernel). null = no override.
    glue: string | null;
    // WASM path only: true = the session runs in ort-web's proxy worker, off the main thread.
    // false with proxyAttempted = the worker failed (proxyError) and wasm runs in-thread.
    proxy: boolean;
    proxyAttempted: boolean;
    proxyError: string | null;
    // Query-only-GPU mode: present on the wasm load that an indexing batch forced off WebGPU.
    // swapMs = dispose + rebuild + wasm load.
    gpuQuerySwap?: { from: Device; swapMs: number };
    pass: boolean;
    checks: string[];
}

export interface IndexProgressEntry {
    type: 'index-progress';
    timestamp: string;
    phase: 'scan' | 'chunk' | 'embed' | 'bm25' | 'commit';
    filesSeen: number;
    filesTotal: number;
    chunksEmitted: number;
    elapsedMs: number;
    heapMB: number | null;
    storageMB: number | null;
}

export interface IndexCompleteEntry {
    type: 'index-complete';
    timestamp: string;
    mode: 'full' | 'incremental';
    // What produced these vectors.
    dtype: Dtype;
    embeddingDim: number;
    filesIndexed: number;          // files started (the input length on a full reindex)
    // The files whose record was actually written: excludes empty, skipped and deferred ones.
    // The catch-up drain measures forward progress by it.
    committedFilePaths: string[];
    chunksIndexed: number;
    vectorsWritten: number;
    filesSkippedError: number;
    // The subset of filesSkippedError that hit QuotaExceededError. Separate because the
    // remedy is freeing disk space; it gets its own Notice.
    filesSkippedQuota?: number;
    // Files committed with a failure marker: some chunks failed every embed retry and were
    // left out, the rest stay searchable. Also counted in filesSkippedError.
    filesQuarantined?: number;
    chunksFailedEmbed?: number;
    // Files never started because a burst budget (maxFiles / budgetMs / shouldContinue) cut
    // the pass short. The drain in main.ts re-fires on it. 0 on a full reindex.
    filesDeferred?: number;
    // Embed sessions torn down and rebuilt mid-run after a failed or unusable batch
    // (embedder.recycle). 0 on a healthy run.
    embedRecycles: number;
    // token-budget.ts: chunks over the 512-token window that were split, and inputs that still
    // exceed it (only titles that fill the window) and so get truncated.
    tokenBudgetSplits?: number;
    tokenBudgetOverBudget?: number;
    // Token-count round trips to the iframe this pass, and the wall time spent waiting on
    // them (part of chunkDurationMs). documentHidden = the main window was hidden at the
    // start of the pass or at any point during it. Optional: absent before v23.
    tokenCountCalls?: number;
    tokenCountWaitMs?: number;
    documentHidden?: boolean;
    embedDurationMs: number;
    chunkDurationMs: number;
    bm25DurationMs: number;
    commitDurationMs: number;
    totalDurationMs: number;
    heapDeltaMB: number | null;
    storageDeltaMB: number | null;
    // From totalDurationMs.
    chunksPerSec: number;
    filesPerSec: number;
    // Chunk + embed + commit per file.
    perFileWallMs: DistributionStats | null;
    chunksPerFile: DistributionStats | null;
    // As reported by transformers.js inside the iframe.
    embedBatchLatencyMs: DistributionStats | null;
    // Total time spent waiting on the compositor pacer between dispatches. High in a hidden
    // window, where embed work takes far longer than its compute.
    paceWaitMs?: number;
    pass: boolean;
    // The user paused a full reindex. Started files are committed; the rest have no record, so
    // computeDelta reports them dirty and resume embeds exactly those. Not a completed index:
    // getIndexStats leaves it out of lastFullAt.
    paused?: boolean;
    checks: string[];
}

// Outcome of the in-place cache patch of one reindexDelta pass. Separate from index-complete,
// which is written before applyDelta runs. A declined patch costs a full O(corpus) cache rebuild.
// Searches wait on the write mutex inside ensureFrame, so mutexHoldMs shows up in their idbReadMs.
export interface DeltaApplyEntry {
    type: 'delta-apply';
    timestamp: string;
    appliedIncrementally: boolean;
    // deltaFallback slug ('cold caches', 'removal-mismatch', ...) when the patch was tried and
    // declined.
    fallbackReason?: string;
    // Why it was not tried: 'carry-over' or 'quarantine-unwind', both of which bypass the
    // change-set.
    skippedBecause?: string;
    // Cache-level removals. A re-indexed row counts here and in `added`, so removed ≈ added is
    // churn, not loss.
    removed: number;
    added: number;
    metaPatches: number;
    applyDeltaMs?: number;
    // Wall time the write mutex was held for the whole critical section.
    mutexHoldMs: number;
}

export interface SearchEntry {
    type: 'search';
    timestamp: string;
    query: string;
    topK: number;
    // The text actually embedded and BM25-scored, after stripping inline operators, and the
    // filters taken from them (null = none).
    cleanedQuery: string;
    filters: QueryFilters | null;
    // Wall time per stage. They sum to at most totalMs; the rest is scheduling.
    //   idbReadMs        resident frame + binary index (near 0 once cached)
    //   binaryMs         sign-bit scan over all chunks
    //   selectFetchMs    int8 vectors of the candidate union (near 0 when resident)
    //   alignMs          pairing candidates with their vectors
    //   cosineMs         exact cosine over the union
    idbReadMs: number;
    binaryMs: number;
    selectFetchMs: number;
    alignMs: number;
    queryEmbedMs: number;
    iframeEmbedMs: number;
    // Keyword-only search: the model could not load.
    textOnly?: boolean;
    cosineMs: number;
    bm25Ms: number;
    bm25CacheHit: boolean;
    fusionMs: number;
    snippetMs: number;
    totalMs: number;
    totalChunks: number;
    // *TopN/M/K are the configured caps. *Count are the ids each arm added that the arms before
    // it (binary, then bm25, then recency) had not. candidateUnionSize is their sum, the set
    // that gets reranked.
    binaryTopN: number;
    bm25TopM: number;
    recencyTopK: number;
    binaryCount: number;
    bm25Count: number;
    recencyCount: number;
    candidateUnionSize: number;
    // False = this search paid an IDB walk over the binary store.
    binaryCacheHit: boolean;
    rawDenseTop5: Array<{ chunk_id: string; score: number }>;
    rawBm25Top5: Array<{ chunk_id: string; score: number }>;
    // Ranking trace: top 10, or up to 50 with verboseTrace. `rank` is the rank within the
    // candidate union, not across all chunks. The name is kept for log-schema stability.
    fusedTop50: Array<{
        chunk_id: string;
        note_path: string;
        rank: number;
        score: number;
        dense: number;
        // See ScoredChunk ranking_signals.denseRaw.
        denseRaw: number;
        bm25: number;
        recency: number;
        title_boost: number;
        title: string;
    }>;
    alpha: number;             // settings.denseWeight
    // Holds recencyEpsilon. The name is kept for log-schema stability; the oldest rows hold a
    // different blend weight.
    recencyWeight: number;
    recencyKey?: RecencyKeyChoice;
    // Never written any more; kept so old rows parse.
    blendMode?: 'linear' | 'rrf';
    rrfK?: number;
    // The levers in force for this search. Absent = off.
    bm25Coverage?: boolean;
    prefixLastToken?: boolean;
    synonymExpansion?: boolean;
    // synonymsV2: the setting or the seek:search synv2 override.
    synonymsV2?: boolean;
    // Phrase mates fired. Written only with synonymsV2 on, so 0 means "on, but the dictionary
    // is empty or no phrase matched".
    phraseMatesFired?: number;
    searchableProperties?: boolean;
    headingsField?: boolean;
    // v20: the model that scored this search. Absent = 'sum'.
    lexicalModel?: 'bm25f' | 'sum';
    // v20: written only under bm25f.
    bm25fKnobs?: { title: number; aliases: number; properties: number; body: number; k1: number };
    // Theoretical BM25 bound the fusion divided by (bm25.ts getQueryBound). 0 = no bound, so
    // fusion used the empirical max. max(rawBm25)/bound is the lexical channel's confidence.
    bm25Bound?: number;
    // v24: results with no strong keyword sentence (asked), how many got a preview from the
    // token table (picked, 0 on a timeout or with no table), and the wait. Absent =
    // every result had a strong match.
    advPreviews?: { asked: number; picked: number; ms: number };
    // v19: results whose displayed chunk is not the ranking chunk. Written only when non-empty.
    displaySwaps?: Array<{ note_path: string; rank_chunk_id: string; display_chunk_id: string }>;
    // Joins click entries to this row.
    searchId: string;
}

// Emitted when the user opens a result, with the top-10 chunk ids they chose from. `dwellMs` is
// the time from search completion to the click.
export interface ClickEntry {
    type: 'click';
    timestamp: string;
    searchId: string;
    query: string;
    chunk_id: string;        // the RANKING chunk (joins fusedTop50), even when another was displayed
    displayChunkId?: string; // v19: present only when the shown/opened chunk differed
    note_path: string;
    rank: number;            // 1-based rank in the deduped result list shown
    score: number;
    dense: number;
    bm25: number;
    recency: number;
    title_boost: number;
    titleNavOpen: boolean;
    dwellMs: number;
    shownTop10: string[];
    openMethod?: OpenMethod;
    // Open-position decision (open-position.ts), logged to tune its thresholds from clicks.
    openAt?: 'top' | 'chunk';
    openReason?: OpenReason;
    startLine?: number;
    headingCov?: number;
    margin?: number;
}

export type OpenReason = 'title-nav' | 'above-fold' | 'heading' | 'margin' | 'not-distinct' | 'no-signals';

// How a search-modal result was opened (search-modal.ts openMethodFor).
export type OpenMethod = 'click' | 'mod-click' | 'tap' | 'enter' | 'mod-enter';

export interface ErrorEntry {
    type: 'error';
    timestamp: string;
    context: string;
    message: string;
    stack: string | null;
    // How often this message has fired this session. Repeats are written only at 2, 4, 8, ...
    // Absent = a first or only occurrence.
    repeated?: number;
}

export interface ResetEntry {
    type: 'reset';
    timestamp: string;
    droppedDatabase: string;
    chunksDeleted: number;
    vectorsDeleted: number;
    durationMs: number;
    pass: boolean;
    checks: string[];
}

// Main-thread tasks seen by PerformanceObserver. Around 250 ms the user perceives a stutter.
export interface LongTaskEntry {
    type: 'long-task';
    timestamp: string;
    durationMs: number;
    startTimeMs: number;
    // Always 'unknown' (TaskAttributionTiming.name is a constant in the spec). Kept so old rows
    // parse; read `culprit`.
    attribution: string | null;
    // Which frame ran the task (PerformanceLongTaskTiming.name): 'self' = this window (Obsidian,
    // another plugin or Seek); 'same-origin-descendant' / 'cross-origin-descendant' = an iframe,
    // Seek's embedder being one of several; else 'multiple-contexts' / 'unknown'.
    culprit?: string | null;
    // The iframe of a descendant-frame task. Cross-origin frames report empty. containerSrc
    // names the guilty one.
    containerType?: string | null;
    containerId?: string | null;
    containerName?: string | null;
    containerSrc?: string | null;
    // The Seek phase the task overlapped (task-context.ts), or 'idle' = none. Rows from before
    // plugin 1.0.7 label every phase 'idle': treat those as unknown.
    context: string;
}

// Written on visibility changes and `pagehide`: if iOS kills the WebView under memory pressure,
// the last one shows the state it died in.
export interface MemoryPressureEntry {
    type: 'memory-pressure';
    timestamp: string;
    event: 'visibility-hidden' | 'pagehide' | 'visibility-visible';
    heapMB: number | null;
    storageMB: number | null;
    persisted: boolean;
}

// Emitted when the embedder is torn down to release the iframe's WASM heap, which never shrinks
// within a page. 'background' = before iOS can kill a backgrounded app. The next load's
// coldStartMs is the price.
export interface ModelLifecycleEntry {
    type: 'model-lifecycle';
    timestamp: string;
    event: 'unload';
    reason: 'idle' | 'background';
    // The model, or a tokenizer loaded alone for hydration. Absent = 'model'.
    scope?: 'model' | 'tokenizer';
    heapMB: number | null;
}

// ---- crash forensics ----

// One synchronous localStorage breadcrumb: an async log append is lost when the process dies.
// Keep it tiny, because the whole ring is rewritten on every beat.
export interface ForensicBreadcrumb {
    t: string;                       // ISO timestamp
    type: string;                    // 'session-start' | 'visibility-hidden' | 'index-flush' | ...
    vis: 'visible' | 'hidden';       // at write time
    detail?: Record<string, number | string | boolean | null>;
}

// How bootInspect() classifies an unclean prior session:
//   crash-while-indexing-foreground: memory ceiling (jetsam under a GPU or heap burst).
//   crash-while-indexing-hidden: iOS background-GPU termination.
//   crash-while-loading-foreground: died while an engine was loading (not downloading). Counts
//     toward the GPU demotion like a foreground indexing kill.
//   evicted-while-hidden: ordinary iOS eviction of a suspended app, not a bug.
//   crash-foreground: visible, but not indexing or loading.
//   unknown: no breadcrumbs.
export type CrashVerdict =
    | 'crash-while-indexing-foreground'
    | 'crash-while-indexing-hidden'
    | 'crash-while-loading-foreground'
    | 'evicted-while-hidden'
    | 'crash-foreground'
    | 'unknown';

// Logged at boot when the previous session left no clean-end marker.
export interface CrashDetectedEntry {
    type: 'crash-detected';
    timestamp: string;
    // The session that died, not the one logging this.
    deadSessionId: string;
    verdict: CrashVerdict;
    // Last breadcrumb before death, and the time from it to this boot.
    lastBeat: ForensicBreadcrumb | null;
    gapSeconds: number | null;
    // Tail of the ring, most recent last.
    breadcrumbs: ForensicBreadcrumb[];
}

// The volatile fields only: cheaper than the full platform probe.
export interface StorageSnapshotEntry {
    type: 'storage-snapshot';
    timestamp: string;
    context: string;
    storageUsedMB: number | null;
    storageQuotaMB: number | null;
    heapMB: number | null;
}

// Logged when a cold start takes 5 s or more, which suggests the model cache was evicted. A low
// storageUsedMB confirms it; otherwise suspect a slow disk or thermal throttling.
export interface EvictionSuspectedEntry {
    type: 'eviction-suspected';
    timestamp: string;
    coldStartMs: number;
    actualDevice: Device;
    dtype: Dtype;
    storageUsedMB: number | null;
    storageQuotaMB: number | null;
    persisted: boolean | null;
}

// Result of the one-shot probe whether the iframe can fetch a vault resource URL.
export interface AppLocalFetchEntry {
    type: 'app-local-fetch';
    timestamp: string;
    result: 'ok' | 'blocked' | 'unknown';
    // The URL tried (`app://local/...` on desktop, `capacitor://localhost/...` on iOS).
    url: string;
    httpStatus: number | null;
    bodyMatched: boolean | null;
    error: string | null;
}

// Emitted once per successful model load. `persisted` = navigator.storage.persisted().
// `cacheSeen` / `cacheEvicted` report the sweep of stale models from the transformers cache;
// cacheSeen 0 means the parent window can't see the iframe's cache partition.
export interface ModelDeliveryEntry {
    type: 'model-delivery';
    timestamp: string;
    key: string;
    repo: string;
    revision: string | null;
    persisted: boolean | null;
    cacheSeen: number;
    cacheEvicted: number;
}

// ---- runtime profile (wall-time decomposition) ----
//
// One cell per (batchSize, seqBucket): where the wall time goes, not throughput. `postMs` is the
// GPU->CPU readback of last_hidden_state, not pooling or normalization. `pipelineTotalMs` runs the
// production pipeline() on the same inputs; tokenize + forward + post should roughly equal it.
export interface ProfileCell {
    batchSize: number;
    seqBucket: number;
    reps: number;
    tokenizeMs: DistributionStats | null;
    forwardMs: DistributionStats | null;
    postMs: DistributionStats | null;
    pipelineTotalMs: DistributionStats | null;
    // From the p50s.
    forwardSharePct: number | null;
    tokenizeSharePct: number | null;
    // Forward p50 / batchSize.
    perTextForwardMs: number | null;
}

export interface EmbedProfileEntry {
    type: 'embed-profile';
    timestamp: string;
    schemaVersion: number;
    device: Device;
    dtype: Dtype;
    transformersVersion: string;
    cells: ProfileCell[];
    // Across the whole run. This path deliberately does not dispose output tensors, so a
    // climbing value points to a tensor leak.
    heapDeltaMB: number | null;
    elapsedMs: number;
    notes: string;
}

// Never written any more; kept so old rows parse.
export interface Phase5SmokeEntry {
    type: 'phase5-smoke';
    timestamp: string;
    stage: string;
    [key: string]: string | number | boolean | undefined;
}

// WebGPU device event relayed from the iframe (kind: webgpu-device-created / webgpu-device-lost /
// webgpu-uncaptured-error). device-lost tells a GPU-process death, which the page survives, from a
// WebContent kill, which is silent. Also written to the forensics breadcrumbs, which survive both.
export interface WebgpuEventEntry {
    type: 'webgpu-event';
    timestamp: string;
    kind: string;
    [key: string]: string | number | boolean | null | undefined;
}

// Sidecar hydrate diagnostics. `phase` names the step: 'sidecar-hydrate-scan' = which producer
// files reached this device, 'sidecar-hydrate' = the result, and others. Array fields are flattened to `<key>Count`.
export interface SidecarHydrateEntry {
    type: 'sidecar-hydrate';
    timestamp: string;
    phase: string;
    [key: string]: string | number | boolean | null | undefined;
}

// Stamped on every entry by logger.append(). In old logs without it, a missing deviceId reads as
// 'legacy'.
export interface LogMeta {
    deviceId?: string;
    sessionId?: string;
}

// Intersecting the union with LogMeta keeps `.type` discrimination while exposing deviceId and
// sessionId on any LogEntry.
export type LogEntry = (
    | InitEntry
    | PlatformEntry
    | LoadEntry
    | EmbedProfileEntry
    | IndexProgressEntry
    | IndexCompleteEntry
    | SearchEntry
    | ClickEntry
    | ErrorEntry
    | ResetEntry
    | LongTaskEntry
    | MemoryPressureEntry
    | ModelLifecycleEntry
    | CrashDetectedEntry
    | StorageSnapshotEntry
    | EvictionSuspectedEntry
    | AppLocalFetchEntry
    | ModelDeliveryEntry
    | Phase5SmokeEntry
    | WebgpuEventEntry
    | SidecarHydrateEntry
    | DeltaApplyEntry
) & LogMeta;
