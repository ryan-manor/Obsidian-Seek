// SearchOrchestrator: owns chunk -> embed -> store -> search.
// reindexAll() drops and rebuilds the index; reindexDelta() applies file changes in place.

import { formatProgress, LARGE_NOTE_CHUNKS } from './reindex-progress';
import type { App } from 'obsidian';
import { Notice, TFile } from 'obsidian'; // value imports: reindexDelta uses `instanceof TFile`; the quota gate toasts
import type { Chunk, ChunkMeta, ScoredChunk, SearchEntry, IndexCompleteEntry, IndexProgressEntry, ResetEntry, DeltaApplyEntry, QueryFilters, FilterContext, SeekSettings, MemorySnapshot } from './types';
import { snapshotMemory, memoryDelta, distributionStats } from './types';
import { MarkdownChunker, cyrb53Hex, frontmatterOutdated, FRONTMATTER_REV } from './chunker';
import { cleanDenseText } from './dense-clean';
import { extractBaseDocs } from './base-extractor';
import { bm25fParamsFrom, type Bm25fKnobs } from './bm25f';
import { MultiFieldBM25, DEFAULT_FIELD_BOOSTS, PREFIX_LAST_TOKEN, FUZZY_BY_LENGTH, ANALYZER_VERSION, BM25_COVERAGE_POW, processQueryTerm } from './bm25';
import { buildSynonymMap, chunkDeclaresAlias, buildPhraseMap, matchPhrases, SYNONYM_WEIGHT, type SynonymMap, type PhraseSynonymMap } from './synonyms';
import { aggregateLinkPairs, mineLinkPairsByPath, mineLinkPairsForPaths, type LinkPairCount } from './link-dict';
import { TaskContextTracker } from './task-context';
import { rank, cosineScores, DEFAULT_RANKING_CONFIG } from './ranker';
import { memoizeFuzzyGet } from './fuzzy-memo';
import { browseOrder, parseDateMs, recencyDate } from './fusion';
import { IndexStore, nukeDatabase, classifyFileDelta, findOrphanChunkIds, isStoreClosedError, isQuotaError, stripContent, META_SCHEMA_VERSION, type MetaConfig, type FileRecord } from './index-store';
import { INDEX_QUOTA_MSG } from './index-notice';
import { LocalEmbedder, EMBEDDING_DIM, LEGACY_ENGLISH_MODEL_ID, MODEL_ID, PLUGIN_VERSION, type EmbedBatchTimed } from './embedder';
import { SeekLogger } from './logger';
import { Forensics } from './forensics';
import { selectIndexBucket, EG2_MAX_B, WGSL_MAX_ROWS } from './iframe-runner';
import { ACTIVE_MODEL_SPEC, activeModelSpec } from './model-registry';
import { embedInput, type CountTokens, type TokenBudgetResult } from './token-budget';
import { packChunks } from './small-note';
import { packTogether, LOOKAHEAD_FILES, LOOKAHEAD_BYTES, LOOKAHEAD_READ_MS } from './pack-lookahead';
import { childParts, type ChildIndex, type ChildSpec, type DenseExp } from './dense-exp';
import { binaryCandidates, concatPacked, signBitsFromInt8 } from './binary';
import { selectTopNIndices, topNOfScores } from './select';
import { poolCaps, POOL_FLOORS } from './pool';
import { BinaryScorerWorker, binaryCandidatesAsync } from './binary-scorer';
import { quantizeInt8, dequantizeInt8, cosineInt8Rows, cosineInt8Vecs, isUsableVector, type QuantVec } from './quant';
import { VecReservoir, denseBgStats, calibratedConfidence, matchSignals, passesMatchFloor, BG_RESERVOIR, MIN_BG_SAMPLE } from './dense-stats';
import { bulkAppend, clearDevice, jsonlPathFor, scanJsonl, sidecarDirSignature, shouldReconcileSidecar, staleSidecarFormat, SIDECAR_FORMAT, bm25PathFor, legacyBm25PathFor, writeBytesAtomic, ensureDir, listSidecarDeviceIds, listDeviceShards, compactDevice, coalesceSmallShards, type CompactResult, type CoalesceResult, type TierBytes } from './sidecar';
import { writeDeviceMeta, readDeviceMeta, metaAccepts, expectationFor, peerHealPending, type SidecarMeta, type MetaExpectation } from './sidecar-meta';
import { hydrateFromSidecar, rankAcceptedProducers, probePeerAhead, type ReChunkedNote, type HydrateResult, type HydrateDeps } from './sidecar-sync';
import { identityMatches, identityFromMeta, pluginIdentity, deltaMustWait, shouldStampLiveIdentity, identityHealEligibility, carriedModelFields, type IndexIdentity } from './identity';
import { embedOrder, nextDeferred, newReindexJob, parseReindexJob, pickJoinableJob, producerFreshForJob, type ReindexJob } from './reindex-job';
import { gzipBytes, gunzipToBuffer, gzipAvailable } from './gzip';
import { packedFromBytes, packedToBytes } from './bm25-codec';
import { IndexCoordinator } from './index-coordinator';
import { CompositorPacer, cheapYield } from './pacer';
import { embedPipelineDepth, embedRowBudget, isMobilePlatform, residentInt8Enabled } from './platform';
import { parseQuery, compileMatcher, excludedNotePaths } from './query-parser';
import { buildPassageTerms, passageWindow, type PassageTerm } from './passage';
import { planTablePreviews, pickTableSentences, TABLE_SCORE_TIMEOUT_MS } from './table-preview';
import { pickDisplayChunk, DISPLAY_POOL_DEPTH } from './display-chunk';
import { attachOpenSignals } from './open-position';
import { enumerateNumberPropertyNames } from './prop-types';

// Per-bucket rolling buffers. Each chunk goes into a buffer keyed by its own seq bucket (from its
// exact token count), flushed when it reaches rollingBatchFor(), with the remainder carried across
// files. Dispatches then pad only to their own bucket, and every (batch, seq) shape stays inside
// WARMUP_BATCH_SIZES; an unwarmed shape risks ORT-Web's SafeInt overflow.
//
// A dispatch can't be preempted once queued on Metal, so the largest one sets the worst UI stall,
// and long buckets cost ~O(seq^2). Hence a roughly constant batch*seq instead of a flat batch size.
// ROLLING_BUDGET is that target: {512:1, 384:1, 256:2, 192:3, 128:4, 96:5, <=64:8}.
// Lower = shorter stalls, more dispatches. ROLLING_MAX is the warmed ceiling.
const ROLLING_BUDGET = 512;
const ROLLING_MAX = 8;
// WASM shares this sizing: a larger batch there gains no throughput and lengthens the synchronous
// main-thread stall per dispatch.
export function rollingBatchFor(bucket: number): number {
    return Math.max(1, Math.min(ROLLING_MAX, Math.round(ROLLING_BUDGET / bucket)));
}

// Jina and EG2 pack rows without padding, so one buffer serves all lengths. Per-dispatch cost is mostly
// fixed, so each dispatch is filled to the engine's caps (embedRowBudget rows, EG2_MAX_B sequences). The
// worst UI stall is the forwards in flight (embedPipelineDepth).
export const PACKED_KEY = 512;   // the buffer key, also the max_length safety cap the iframe receives
export function packedFlushBefore(bufTokens: number, bufLen: number, nextTokens: number, maxTokens: number, maxSeqs: number): boolean {
    return bufLen > 0 && (bufLen >= maxSeqs || bufTokens + nextTokens > maxTokens);
}

// How often to emit a progress entry during indexing (every N committed files).
const PROGRESS_EVERY = 25;
// Longest the counter may sit silent while files are committing; a silent counter reads as a stall
// and gets the app force-quit.
const PROGRESS_MAX_SILENCE_MS = 2500;
const PROGRESS_UI_MS = 500;   // min gap between per-dispatch progress lines

// A full reindex pauses between files while the user types or a query embed is in flight, then resumes; it
// must never abort. The max wait is only a guard against a wedged signal: searchActive expires on its own
// (main.ts), a leaked query-in-flight count does not.
const FULL_PREEMPT_POLL_MS = 250;
const FULL_PREEMPT_MAX_WAIT_MS = 2 * 60_000;
// Consecutive cap expiries, with the signal never seen true, before the pass stops pausing at all.
// Three in a row means a leaked query-in-flight count. Without this the cap applies per file, and a
// wedged signal stretches a large reindex to hours while it holds the write mutex.
const FULL_PREEMPT_WEDGE_EPISODES = 3;

// Minimum spacing between "storage full" toasts: every retried pass hits the quota again.
const QUOTA_NOTICE_MIN_INTERVAL_MS = 5 * 60_000;

// Machine-generated files at the vault root. Every plugin write bumps their mtime, so recency would
// lift them above real matches.
const EXCLUDED_PATHS = new Set([
    'seek-report.md',
    'seek-report.json',
]);

// Honor Obsidian's "Excluded files" setting, which vault.getMarkdownFiles() ignores. The API is not
// in the public typings: prefer metadataCache.isUserIgnored() (Obsidian's own matcher), and fall back
// to the raw userIgnoreFilters list on builds without it.
function isUserIgnored(app: App, path: string): boolean {
    const mc = app.metadataCache as unknown as { isUserIgnored?: (p: string) => boolean };
    if (typeof mc.isUserIgnored === 'function') return mc.isUserIgnored(path);
    const getConfig = (app.vault as unknown as { getConfig?: (k: string) => unknown }).getConfig;
    const filters = (typeof getConfig === 'function'
        ? getConfig.call(app.vault, 'userIgnoreFilters')
        : null) as string[] | null;
    if (!Array.isArray(filters)) return false;
    return filters.some(filter => {
        // /pattern/ is Obsidian's regex form.
        if (filter.length > 1 && filter.startsWith('/') && filter.endsWith('/')) {
            try { return new RegExp(filter.slice(1, -1)).test(path); } catch { return false; }
        }
        // Otherwise a path prefix: the file itself or anything under it.
        return path === filter || path.startsWith(filter.endsWith('/') ? filter : filter + '/');
    });
}

// The single index-membership predicate. Exported so code offering a value taken from a note (filter
// pill, autocomplete) can check that the note is indexed: metadataCache ignores "Excluded files", so
// such a value could otherwise match nothing.
export function shouldIndexPath(app: App, settings: SeekSettings, path: string): boolean {
    if (EXCLUDED_PATHS.has(path)) return false;
    if (settings.honorIgnoredFolders && isUserIgnored(app, path)) return false;
    return true;
}

// Per-call recency overrides from the seek:search CLI; an absent field means use this.settings. Never
// write them into settings: that object is shared with concurrent searches.
export interface SearchOverride {
    epsilon?: number;
    halfLifeDays?: number;
}

// Per-call experiment overrides from the seek:search CLI. Same rules as SearchOverride.
export interface ExperimentOverride {
    synonymsV2?: boolean;
    // BM25F vs the legacy per-field-sum model (seek:search bm25f=true|false).
    bm25f?: boolean;
    // BM25F knobs (seek:search title= aliases= props= body= k1=), layered over the settings values.
    // Only consulted when BM25F is on.
    bm25fKnobs?: Partial<Bm25fKnobs>;
    // Dense-channel experiments (dense-exp.ts). Absent = shipped behaviour.
    dense?: DenseExp;
}

// One committed chunk waiting to be written to the sidecar.
type SidecarPending = { id: string; tiers: TierBytes; mtime: number };

// A pass's deferred sidecar flush, run by flushSidecarAfterPass once the write mutex releases, so file IO
// doesn't hold it. Every field is captured inside the mutex, so the flush writes exactly what the pass
// indexed.
interface SidecarFlushJob {
    pending: SidecarPending[];
    mode: 'full' | 'incremental';
    bgMean: number | undefined;
    bgStd: number | undefined;
    identity: IndexIdentity;
    // The cross-device reindex job as of this pass (reindex-job.ts), or null. While set, the sidecar is
    // a partial index: the flush publishes the job and withholds lastFullReindex.
    reindexJob: ReindexJob | null;
}

// Vectors per read + append when finishing a rebuild's sidecar (~0.8 MB at 768-d).
const SIDECAR_BACKFILL_PAGE = 1000;

export class SearchOrchestrator {
    private app: App;
    private store: IndexStore;
    private embedder: LocalEmbedder;
    private logger: SeekLogger;
    // Crash forensics (synchronous breadcrumbs). Null in tests or if creation failed.
    private forensics: Forensics | null;
    // Long-task attribution spans, owned by the plugin; null in tests. Lets the longtask observer
    // attribute the orchestrator's own heavy phases.
    private taskCtx: TaskContextTracker | null;
    private chunker = new MarkdownChunker();
    // Live reference: the plugin mutates this same object when settings change.
    private settings: SeekSettings;
    // Write mutex, in-flight delta gate, cache generation, sidecar location. See IndexCoordinator.
    private coord: IndexCoordinator;

    // Off-thread stage-1 binary scorer (desktop only; synchronous fallback elsewhere).
    private binaryWorker: BinaryScorerWorker;

    // Set once in dispose(). A reindex still embedding at unload keeps running after onunload closed the
    // store, so the embed loop polls this; otherwise every remaining file throws "IndexStore not
    // opened". Never reset: a re-enable builds a new instance.
    private disposed = false;

    // Paths that failed to read (e.g. an undownloaded iCloud placeholder) -> epoch ms their backoff expires.
    // The file's record is not updated, so without this computeDelta reports it dirty forever and
    // reconcileIdentityInPlace stays 'drained'. A full reindex clears the map.
    private static readonly UNREADABLE_QUARANTINE_MS = 30 * 60 * 1000; // 30 min
    private unreadableQuarantine = new Map<string, number>();

    // Paths whose IDB commit failed (on iOS, usually the OS killing transactions when the app is
    // backgrounded). The file stays dirty and the catch-up drain retries it; the backoff stops a
    // deterministic failure from being retried on every drain. After the last step the path is parked
    // until its mtime moves, a full reindex, or a reload (in-memory). A successful commit clears it.
    static readonly COMMIT_RETRY_BACKOFF_MS = [60_000, 10 * 60_000, 60 * 60_000];
    private commitFailures = new Map<string, { attempts: number; until: number; mtime: number }>();

    private noteCommitFailure(file: TFile): void {
        const prev = this.commitFailures.get(file.path);
        // A content change since the last failure starts a fresh budget.
        const attempts = prev && prev.mtime === file.stat.mtime ? prev.attempts + 1 : 1;
        const steps = SearchOrchestrator.COMMIT_RETRY_BACKOFF_MS;
        const until = attempts <= steps.length ? Date.now() + steps[attempts - 1] : Number.POSITIVE_INFINITY;
        this.commitFailures.set(file.path, { attempts, until, mtime: file.stat.mtime });
        if (until === Number.POSITIVE_INFINITY) {
            console.warn(`[seek] commit failed ${attempts}× — parking until the note changes or the next full reindex: ${file.path}`);
        }
    }

    // True inside the backoff window. An edit (mtime moved) lifts it immediately.
    private isCommitBackedOff(f: TFile): boolean {
        const e = this.commitFailures.get(f.path);
        if (!e) return false;
        if (f.stat.mtime !== e.mtime) { this.commitFailures.delete(f.path); return false; }
        return Date.now() < e.until;
    }

    // When the earliest backed-off commit retry is due, or null (parked paths don't count). main.ts arms a
    // catch-up timer from it, well before the periodic backstop. `skip`: paths the drain is holding back,
    // whose retry would find nothing to do.
    nextCommitRetryAt(skip?: ReadonlySet<string>): number | null {
        let next: number | null = null;
        for (const [path, e] of this.commitFailures) {
            if (skip?.has(path)) continue;
            if (Number.isFinite(e.until) && (next === null || e.until < next)) next = e.until;
        }
        return next;
    }

    // Last "storage full" Notice (epoch ms); see QUOTA_NOTICE_MIN_INTERVAL_MS.
    private lastQuotaNoticeAt = 0;

    // How often, and why, applyDelta declined the incremental patch and forced a full cache rebuild.
    // Only reported on the 'delta-fallback' forensics beat.
    private readonly deltaFallbackCounts = new Map<string, number>();

    private isQuarantined(path: string): boolean {
        const until = this.unreadableQuarantine.get(path);
        return until !== undefined && Date.now() < until;
    }

    // Called when an indexable file can't be read. Logs once per quarantine spell, not per retry.
    private quarantineUnreadable(path: string): void {
        const isNew = !this.unreadableQuarantine.has(path);
        this.unreadableQuarantine.set(path, Date.now() + SearchOrchestrator.UNREADABLE_QUARANTINE_MS);
        if (isNew) console.warn(`[seek] quarantining persistently unreadable file (will retry on backoff / next full reindex): ${path}`);
    }

    constructor(app: App, store: IndexStore, embedder: LocalEmbedder, logger: SeekLogger, settings: SeekSettings, forensics: Forensics | null = null, indexDir: string | null = null, taskCtx: TaskContextTracker | null = null) {
        this.app = app;
        this.store = store;
        this.embedder = embedder;
        this.logger = logger;
        this.settings = settings;
        this.forensics = forensics;
        this.taskCtx = taskCtx;
        this.coord = new IndexCoordinator(indexDir, settings);
        this.binaryWorker = new BinaryScorerWorker();
        this.hiddenDoc?.addEventListener('visibilitychange', this.onHiddenChange);
    }

    // Whether the window was hidden at any point of the current index pass (logged as documentHidden). The
    // main window's document, not activeDocument: the model iframe lives there. Null under Node.
    private readonly hiddenDoc: Document | null = typeof document === 'undefined' ? null : window.document;
    private hiddenDuringPass = false;
    private readonly onHiddenChange = (): void => { if (this.hiddenDoc?.hidden) this.hiddenDuringPass = true; };

    // Files prepared together by an index pass (pack-lookahead.ts); 1 = one at a time.
    // A field so a test can compare the two.
    private lookaheadFiles = LOOKAHEAD_FILES;

    // Called from onunload: releases the scorer's Worker and stops any in-flight reindex.
    dispose(): void {
        this.disposed = true;
        this.binaryWorker.dispose();
        this.hiddenDoc?.removeEventListener('visibilitychange', this.onHiddenChange);
        // A pending idle persist would otherwise run toPacked against this dead orchestrator.
        if (this.pendingPersistIdle !== null && typeof cancelIdleCallback === 'function') {
            cancelIdleCallback(this.pendingPersistIdle);
            this.pendingPersistIdle = null;
        }
        if (this.bm25PersistTimer !== null) window.clearTimeout(this.bm25PersistTimer);
    }

    // Cache generation, bumped on every index mutation. The plugin's drift recovery uses it to suppress
    // repeat escalation: a degraded index re-trips drift on every keystroke, and an equal generation
    // means nothing changed since the last escalation.
    currentGeneration(): number {
        return this.coord.generation;
    }

    // True while a critical section holds the write mutex or an off-mutex sidecar flush is in flight.
    // The flush half matters: otherwise a second full reindex could start before the first one's flush
    // lands, which would then append the whole prior corpus behind the second's clearDevice. Searches
    // and deltas never consult this.
    isWriting(): boolean {
        return this.coord.isWriting() || this.sidecarFlushesInFlight > 0;
    }

    // Full reindex: drop the database and re-embed everything, serialized against deltas.
    async reindexAll(onProgress?: (msg: string) => void, opts: { shouldContinue?: () => boolean; isPaused?: () => boolean } = {}): Promise<IndexCompleteEntry> {
        let result: IndexCompleteEntry;
        try {
            const inner = await this.coord.runExclusive(() => this.reindexAllInner(onProgress, opts.shouldContinue, opts.isPaused));
            result = inner.entry;
            // Awaited, so "reindexAll resolved" implies "sidecar flushed".
            await this.flushSidecarAfterPass(inner.sidecarJob);
        } catch (e) {
            // On a full disk the pass's own meta writes can throw too, not only commitFile, and by then the
            // nuke has dropped the previous index. Show the storage-full message, then rethrow.
            if (isQuotaError(e)) {
                this.forensics?.beat('index-quota-exhausted', { files: 0, mode: 'full-pass-write' });
                this.quotaToast();
            }
            throw e;
        }
        // Off the mutex. A search arriving first does the same build itself (see warmCaches).
        void this.warmCaches('full-reindex');
        return result;
    }

    // Rate-limited storage-full toast.
    private quotaToast(): void {
        if (Date.now() - this.lastQuotaNoticeAt < QUOTA_NOTICE_MIN_INTERVAL_MS) return;
        this.lastQuotaNoticeAt = Date.now();
        new Notice(INDEX_QUOTA_MSG, 10000);
    }

    // ── Off-mutex sidecar flush ──
    // Runs after the pass releases the write mutex, so searches and queued deltas don't wait on sidecar
    // file IO. Callers still await it: "pass resolved" implies "sidecar flushed".
    //
    // Jobs are chained strictly FIFO. The sidecar dir lock already makes each file operation safe, but
    // not the order of two whole read-meta -> write-meta -> append sequences: unchained, pass A's older
    // meta could land after pass B's. Cross-process order is not guaranteed (iCloud offers none); the
    // sidecar protocol's mtime-keyed resolution handles that.
    //
    // One interleave remains, a full pass's clearDevice racing a prior delta's flush, and it is benign:
    // leftover records are reclaimable by compactDevice, and the seq floor survives either order.
    private sidecarFlushChain: Promise<void> = Promise.resolve();
    // The cross-device rebuild this device is part of (reindex-job.ts), or null. Mirrored in IDB
    // (survives reload) and in this device's sidecar meta (visible to peers).
    private reindexJob: ReindexJob | null = null;
    // Consecutive dispatches whose every vector was unusable even after a recycle.
    // Spans passes: a mobile catch-up burst may dispatch only one chunk.
    private deadDispatches = 0;
    // Flushes queued or running; see isWriting().
    private sidecarFlushesInFlight = 0;

    private flushSidecarAfterPass(job: SidecarFlushJob | null): Promise<void> {
        if (!job) return Promise.resolve();
        this.sidecarFlushesInFlight++;
        // Keep this .catch even though runSidecarFlush is written never to reject: one rejected link would
        // wedge the chain for good and replace a successful pass's result with the stale error.
        const run = this.sidecarFlushChain
            .then(() => this.runSidecarFlush(job))
            .catch(() => {})
            .finally(() => { this.sidecarFlushesInFlight--; });
        this.sidecarFlushChain = run;
        return run;
    }

    // Best-effort: a sidecar failure must never fail the already-committed IDB index.
    private async runSidecarFlush(job: SidecarFlushJob): Promise<void> {
        // A disposed orchestrator must not write. After a disable and re-enable the new instance has its own
        // dir-lock map, so the two writers would not exclude each other and could republish a shard seq with
        // different bytes. Skipping only delays durability; hydrate heals it.
        if (this.disposed) return;
        // The setting can be toggled off between the pass and this flush.
        if (!this.coord.sidecarOn()) return;
        try {
            const adapter = this.app.vault.adapter;
            // writeDeviceMeta does not create parent dirs and runs first below, so on a fresh install it would
            // fail with ENOENT and abort the whole flush.
            await ensureDir(adapter, this.coord.dir!);
            // Write meta BEFORE shard+jsonl; the three writes are not one transaction. A crash after meta leaves
            // meta without data, which re-embeds next pass. The other order leaves data without meta, which the
            // null-meta gate refuses, so the sidecar can't hydrate until a full reindex.
            const prior = await readDeviceMeta(adapter, this.coord.dir!, this.logger.deviceId);
            // A SIDECAR_FORMAT bump alone does not force a full reindex (identityMatches excludes it). Wipe
            // stale-format shards first, or an incremental flush would stamp the current format over bytes in the
            // old record stride, and compaction and peers would decode them as corrupt. A full pass already
            // cleared the device, so prior is null there.
            if (staleSidecarFormat(prior, job.identity.sidecarFormat)) {
                await clearDevice(adapter, this.coord.dir!, this.logger.deviceId, { preserveSeqFloor: true });
            }
            await writeDeviceMeta(adapter, this.coord.dir!, {
                // From the identity source, NOT embedder.modelId, which is '' until a model load.
                ...expectationFor(job.identity),
                format: job.identity.sidecarFormat,
                deviceId: this.logger.deviceId,
                // Mid-job the sidecar is partial: finishReindexJob sets lastFullReindex, and peers see the job.
                lastFullReindex: job.reindexJob ? null : job.mode === 'full' ? new Date().toISOString() : (prior?.lastFullReindex ?? null),
                bgMean: job.bgMean,
                bgStd: job.bgStd,
                ...(job.reindexJob ? { reindexJob: job.reindexJob } : {}),
            });
            await bulkAppend(adapter, this.coord.dir!, this.logger.deviceId, job.pending);
        } catch (e) {
            // Guarded so a logging failure can't reject this method.
            await this.logger.appendError('sidecar-commit', e).catch(() => {});
        }
    }

    private async reindexAllInner(onProgress?: (msg: string) => void, shouldContinue?: () => boolean, isPaused?: () => boolean): Promise<{ entry: IndexCompleteEntry; sidecarJob: SidecarFlushJob | null }> {
        const overallStart = performance.now();
        const memBefore = await snapshotMemory();

        // A full reindex retries every file, including quarantined ones.
        this.unreadableQuarantine.clear();
        this.commitFailures.clear();

        // Close our own connection first, or it blocks deleteDatabase.
        const resetStart = performance.now();
        this.store.close();
        const pre = await nukeDatabase(this.store.dbName);   // per-vault DB, never another vault's
        await this.store.open();   // no arg: reuses the name from onload's open(appId)
        // Stamp the full identity now, not only at pass end: everything written from here is by this build.
        // Otherwise a pass cut off by a quit leaves an index that reads as version-stale at next boot, and
        // the identity gate nukes it instead of offering Resume.
        const resetId = pluginIdentity();
        await this.store.setMeta({
            embeddingDim: EMBEDDING_DIM,
            lastIndexedAt: null,
            schemaVersion: META_SCHEMA_VERSION,
            modelId: this.embedder.modelId,
            chunkerVersion: resetId.chunkerVersion,
            analyzerVersion: resetId.analyzerVersion,
            revision: resetId.revision,
            chunking: resetId.chunking,
        });
        const resetEntry: ResetEntry = {
            type: 'reset',
            timestamp: new Date().toISOString(),
            droppedDatabase: this.store.dbName,
            chunksDeleted: pre.chunks,
            vectorsDeleted: pre.embeddings,
            durationMs: parseFloat((performance.now() - resetStart).toFixed(2)),
            pass: true,
            checks: [
                `✅ dropped database "${this.store.dbName}"`,
                `ℹ️ removed ${pre.chunks} chunks, ${pre.embeddings} vectors, ${pre.files} file records`,
            ],
        };
        await this.logger.append(resetEntry);

        // Skip Seek's own output (EXCLUDED_PATHS) and Obsidian's "Excluded files".
        const allFiles = this.indexableFiles();
        const skipped: string[] = [];
        const files = allFiles.filter(f => {
            const include = this.shouldIndex(f.path);
            if (!include) skipped.push(f.path);
            return include;
        });
        if (skipped.length > 0) {
            /* no per-run action on skipped paths */
        }
        // Most recently modified first. The index is queryable as it fills, and a phone may never finish a
        // full pass, so order decides coverage too.
        files.sort((a, b) => b.stat.mtime - a.stat.mtime);
        await this.emitProgress('scan', 0, files.length, 0, performance.now() - overallStart);
        // Tag this rebuild as a cross-device job AFTER the nuke, which drops any prior job row. Cleared when
        // the pass completes unpaused; a pause keeps it, so a reload restores Resume and peers can join.
        await this.setReindexJob(newReindexJob(this.logger.deviceId, files.length));

        // In full mode shouldContinue pauses between files; see the budget parameter below.
        const result = await this.embedAndCommitFiles(files, 'full', onProgress, overallStart, memBefore, { shouldContinue, isPaused });

        // Invalidate again on completion. A search during the rebuild caches the frame and binary index off
        // the partial store, and those caches are keyed on generation only, so they would stay partial.
        this.invalidateBm25Cache();
        return result;
    }

    // Shared embed + commit engine for reindexAll (whole vault, after the nuke) and reindexDelta (the
    // changed files). The post-index WebGPU pool reclaim is 'full' only: a small delta never grows the
    // pool, and the teardown takes seconds. Callers pass `files` sorted most recent first.
    private async embedAndCommitFiles(
        files: TFile[],
        mode: 'full' | 'incremental',
        onProgress: ((msg: string) => void) | undefined,
        overallStart: number,
        memBefore: MemorySnapshot,
        // Omitted options mean unbounded.
        //   budgetMs: wall-clock ceiling, incremental only. The caller caps the file count.
        //   shouldContinue: false while the app is hidden or a search is live. Incremental aborts (files stay
        //     dirty); full pauses between files and resumes, because it must finish.
        //   isPaused: the user's Pause, a hard stop in both modes, polled before every file and dispatch.
        //     Buffered chunks are dropped and their notes stay dirty; committed notes are kept. The store is
        //     still open, so the tail runs.
        //   storeWasEmpty: the caller's snapshot from before phase 1. Never re-derive it here: carry-over or
        //     hydration may already have committed chunks.
        //   addsSink: receives only rows that landed in IDB.
        //   removedSink, removedBodiesSink, metaPatchSink: together they enable the per-file chunk diff, and
        //     report its removals and metadata patches for applyDelta.
        budget: {
            budgetMs?: number; shouldContinue?: () => boolean; addsSink?: DeltaAdd[]; storeWasEmpty?: boolean;
            isPaused?: () => boolean;
            removedSink?: string[]; removedBodiesSink?: Map<string, string>;
            metaPatchSink?: Array<{ id: string; meta: ChunkMeta }>;
        } = {},
    ): Promise<{ entry: IndexCompleteEntry; sidecarJob: SidecarFlushJob | null; quarantineUnwound: number }> {
        // Files commit atomically once their last chunk's vector lands. Batching: see ROLLING_BUDGET.
        let totalChunks = 0;
        // Id-stable rows a chunk diff kept without embedding. A metadata-only pass has totalChunks 0, which
        // the pass gate below must not read as "no chunks produced".
        let chunksReconciled = 0;
        let totalVectors = 0;
        let chunkMs = 0;
        this.hiddenDuringPass = this.hiddenDoc?.hidden ?? false;
        let tokenCountCalls = 0;      // token-count round trips to the iframe
        let tokenCountWaitMs = 0;     // wall time awaiting them, inside chunkMs
        let embedMs = 0;
        let paceWaitMs = 0;   // cumulative pacer waits between dispatches
        let commitMs = 0;
        let filesSkippedError = 0;
        let filesSkippedQuota = 0;   // subset of filesSkippedError: disk full
        let preemptWaitMs = 0;       // full mode only: time paused for live search
        let preemptExpiries = 0;     // consecutive episode-cap expiries with the signal never true
        let preemptWedged = false;   // signal judged stuck; no more pauses this pass
        let embedRecycles = 0;
        let filesCommitted = 0;
        let embedderDead = false;   // the session emits only unusable vectors; the pass stopped early (files stay dirty)
        let pausedOut = false;   // the user paused, or a dead embedder ended a full pass
        // Latches, so one true reading stops every later stage of the pass.
        const pauseHit = (): boolean => {
            if (!pausedOut && budget.isPaused?.()) pausedOut = true;
            return pausedOut;
        };
        // Paths whose record was actually written. The drain shrinks its work-list by exactly this set. Don't
        // derive it from processedFiles: empty and failed files commit nothing.
        const committedFilePaths: string[] = [];
        let processedFiles = 0;   // files started, for the burst budget and filesDeferred
        let lastProgress = 0;
        let lastProgressAt = performance.now();
        let lastUiProgressAt = performance.now();
        let tokenBudgetSplits = 0;
        let tokenBudgetOverBudget = 0;
        // Files committed with a failure marker, and the chunks they lost. `quarantined` lets the pass-end
        // mass-failure gate unwind markers: one failed chunk can't be told from a wedged environment
        // (device lost, app backgrounded), but volume can, since content failures are rare.
        let filesQuarantined = 0;
        let chunksFailedEmbed = 0;
        const quarantined: Array<{ path: string; kept: number }> = [];
        // Check lines minted before `checks` exists; spliced in when it is built.
        const checksExtra: string[] = [];
        // On a truly empty store this pass sees the whole corpus, so sawWholeCorpus below lets it stamp the
        // live identity and compute the dense background; otherwise the identity gate would read the absent
        // fields as stale and force a full reindex. Gate strictly on emptiness, never on "prevMeta lacks
        // identity": a non-empty store without one is a legacy index that must stay stale.
        const storeWasEmpty = budget.storeWasEmpty ?? false;
        // Corpus dense-cosine background (dense-stats.ts): running sum for the mean, uniform sample for
        // sigma. Only a pass that sees every vector produces stats; others carry the prior values forward.
        const bgSum = new Float64Array(EMBEDDING_DIM);
        let bgN = 0;
        const reservoir = new VecReservoir(BG_RESERVOIR);
        // int8 rows of every committed chunk, packaged into one SidecarFlushJob after the loop: one shard per
        // pass, not one per file. A full reindex clears this device's sidecar first so the run replaces it.
        // An incremental pass only appends; stale records never resolve on hydrate (ids are intersected with
        // the live vault) and only cost disk until compactOwnSidecar or the next full reindex.
        const sidecarPending: SidecarPending[] = [];
        if (this.coord.sidecarOn() && mode === 'full') {
            try {
                // preserveSeqFloor: the rebuild must allocate shard numbers above every shard deleted here. A peer
                // may still hold the old file and would resolve fresh jsonl refs against stale bytes.
                await clearDevice(this.app.vault.adapter, this.coord.dir!, this.logger.deviceId, { preserveSeqFloor: true });
            } catch (e) {
                await this.logger.appendError('sidecar-clear', e);
            }
            // Advertise the rebuild now, so peers stop treating this device as a complete producer.
            await this.publishOwnJobMeta({}, { fresh: true });
            // Reap other devices' files whose identity differs from this build. Sync-safe: metaAccepts already
            // refuses them for hydration, and an un-updated device re-creates its own. Best-effort.
            try {
                await this.reapDeadIdentitySidecars();
            } catch (e) {
                await this.logger.appendError('sidecar-reap', e);
            }
        }
        // iOS exposes no heap numbers, so breadcrumbs carry cumulative dispatches and padded tokens
        // (batch * seq, the GPU working-set driver). Deaths clustering at similar volume point to a memory
        // ceiling; deaths at random volume while hidden are background kills.
        let fDispatches = 0;
        let fPaddedTokens = 0;
        this.forensics?.beat('index-start', { mode, filesTotal: files.length });

        const perFileWallMs: number[] = [];
        const chunksPerFile: number[] = [];
        const embedBatchLatencyMs: number[] = [];

        // A file in flight. `remaining` counts unresolved chunks; the file commits when it hits 0.
        interface FileState {
            file: (typeof files)[number];
            // Path at READ time, the one the chunks carry. A rename during the embed changes file.path; a record
            // under the new path would strand the rows under the old one.
            path: string;
            chunks: Chunk[];
            vectors: (Float32Array | null)[];
            remaining: number;
            hadError: boolean;
            fileStart: number;
            // mtime from READ time. The commit lands much later; stamping the mtime at commit would mark an edit
            // made in between as indexed, and computeDelta would skip it.
            mtimeMs: number;
            // cyrb53 of the bytes read, so computeDelta can tell an edit from an mtime-only re-stamp.
            contentHash: string;
            // Set when a diff plan ran; `chunks` then holds only the ids to embed. allChunkIds = every live id in
            // document order, keepIds = those whose rows stayed in IDB. The record gets allChunkIds in (keepIds
            // or committed), so a failed embed drops out of it.
            allChunkIds?: string[];
            keepIds?: Set<string>;
        }
        // A chunk waiting in a buffer. tokens = its exact count: wasm pads to the batch max, so the
        // paddedTokens counter needs real lengths.
        interface Pending { fs: FileState; slot: number; input: string; tokens: number; }

        // Notes with chunks still unresolved. On a pause, the partly embedded ones are
        // what the user stopped: they go to the back of the job's queue.
        const openFiles = new Set<FileState>();

        // bucket → chunks awaiting a flush. Created lazily on first use.
        const buffers = new Map<number, Pending[]>();
        // Jina and EG2 run on the Seek engine only, so the spec alone decides the buffering.
        const packed = ACTIVE_MODEL_SPEC.engine === 'jina' || ACTIVE_MODEL_SPEC.engine === 'eg2';
        // The larger row budget and the second dispatch in flight are for the Seek engine, not the CPU rung.
        // Read at every flush, not once: a recycle can reload the model one rung down.
        const seekEngine = (): boolean => this.embedder.engine === 'wgsl';
        const rowBudget = (): number => seekEngine() ? embedRowBudget() : Math.min(embedRowBudget(), WGSL_MAX_ROWS);
        const pipelineDepth = (): number => packed && seekEngine() ? embedPipelineDepth() : 1;
        let packedTokens = 0;   // tokens currently held in the packed buffer

        // One pacer for the whole run, so consecutive fast flushes can share an idle window.
        const pacer = new CompositorPacer();

        // Context for embed-failure logs: separates a content failure (token counts) from an environment one
        // (device, glue). Counts only, never chunk text, because reports are shared. Put it in the context,
        // not the message: appendError dedups on the message.
        const dispatchInfo = (inputs: string[], bucket: number, tokens?: number[]): string => {
            const glue = this.embedder.glue;
            return ` n=${inputs.length} bucket=${bucket} dev=${this.embedder.device}${glue ? `/${glue}` : ''}`
                + (tokens && tokens.length === inputs.length ? ` tok=[${tokens.join(',')}]` : '')
                + ` chars=[${inputs.map(t => t.length).join(',')}]`;
        };

        // Counts recycles. A recycle disposes the iframe and any other dispatch in flight, so one sent under
        // an older count is lost, whatever it came back with. While `recycling`, send nothing early: the
        // model is not loaded, and the failure would read as that batch's own.
        let recycleGen = 0;
        let recycling = false;
        // No engine could reload the model: stop the pass with its files still dirty.
        // Going on would solo-fail every chunk and commit the files as clean without them.
        const recycleOrStop = async (): Promise<void> => {
            recycleGen++;
            recycling = true;
            try { await this.embedder.recycle(); } catch (e) { embedderDead = true; throw e; } finally { recycling = false; }
        };
        // Synchronous breadcrumb BEFORE the dispatch: if it kills the process, the ring's last entry names
        // the batch shape and the cumulative volume.
        const beatDispatch = (inputs: string[], bucket: number, tokens?: number[]): void => {
            fDispatches++;
            // wasm pads to the batch max, not the bucket.
            fPaddedTokens += (this.embedder.device === 'wasm' && tokens?.length === inputs.length)
                ? Math.max(...tokens) * inputs.length
                : bucket * inputs.length;
            this.forensics?.beat('index-flush', {
                bucket, n: inputs.length, dispatches: fDispatches,
                paddedTokens: fPaddedTokens, filesCommitted, chunks: totalChunks,
            });
        };
        // A dispatch already on its way (flushBucket sends the next one early).
        interface SentBatch { p: Promise<EmbedBatchTimed>; gen: number }
        const sendBatch = (inputs: string[], bucket: number, tokens: number[]): SentBatch => {
            beatDispatch(inputs, bucket, tokens);
            const p = this.embedder.embedBatch(inputs, bucket);
            p.catch(() => { /* read by embedOneBatch, possibly much later */ });
            return { p, gen: recycleGen };
        };
        // Embed one batch, then pace. A failed dispatch recycles the embedder and retries once: an ORT WebGPU
        // session stays poisoned once its int32 buffer accounting overflows. A second failure throws. A null
        // row = that input never produced a usable vector.
        const embedOneBatch = async (inputs: string[], bucket: number, label: string, tokens?: number[], sent?: SentBatch): Promise<Array<Float32Array | null>> => {
            if (!sent) beatDispatch(inputs, bucket, tokens);
            let result: EmbedBatchTimed | null;
            const recyclesBefore = embedRecycles;
            try {
                // Sent early, but the dispatch ahead recycled: this one was disposed with the old iframe or
                // ran on the replaced session, so a failure is not its own. Unless it came back whole, send
                // it again; after a pause or a dead embedder return all null (runFlush commits nothing).
                const lost = (): boolean => !!sent && sent.gen !== recycleGen && !this.disposed;
                try {
                    result = await (sent ? sent.p : this.embedder.embedBatch(inputs, bucket));
                } catch (e) {
                    if (!lost()) throw e;
                    result = null;
                }
                if (lost() && !(result && result.vectors.every(isUsableVector))) {
                    if (embedderDead || pauseHit()) return inputs.map(() => null);
                    beatDispatch(inputs, bucket, tokens);
                    result = await this.embedder.embedBatch(inputs, bucket);
                }
                if (!result) throw new Error('embedBatch returned nothing');
            } catch (e) {
                // Teardown rejects the in-flight RPC as 'DISPOSED'. Recycling then would load a fresh iframe and
                // model into an unloaded plugin, so unwind instead. Other errors recycle and retry.
                if ((e as { code?: string } | null)?.code === 'DISPOSED') throw e;
                await this.logger.appendError(`embedBatch-recycle:${label}${dispatchInfo(inputs, bucket, tokens)}`, e);
                if (pauseHit()) throw e;   // no model reload + retry after a pause; runFlush drops the batch
                await recycleOrStop();
                embedRecycles++;
                result = await this.embedder.embedBatch(inputs, bucket);
            }
            // A NaN or all-zero row is a failed forward pass the engine didn't report. Recycle and retry once,
            // keep every row good in either attempt, and return null for the rest so resolveChunk quarantines
            // them instead of storing a dead vector.
            let vectors = result.vectors.map(v => isUsableVector(v) ? v : null);
            if (vectors.includes(null) && pauseHit()) return vectors;   // runFlush drops the batch
            if (vectors.includes(null) && embedRecycles === recyclesBefore) {
                await this.logger.appendError(`embedBatch-unusable:${label}${dispatchInfo(inputs, bucket, tokens)}`,
                    new Error('embedBatch returned unusable vectors (non-finite or all-zero) — recycling'));
                await recycleOrStop();
                embedRecycles++;
                result = await this.embedder.embedBatch(inputs, bucket);
                vectors = result.vectors.map((v, i) => isUsableVector(v) ? v : vectors[i]);
            }
            // Every row dead on a fresh session is the device, not the content: stop with the files still dirty
            // rather than quarantine healthy notes. A lone chunk can't tell the two apart, so it takes two in a
            // row.
            if (vectors.every(v => v === null)) {
                this.deadDispatches++;
                if (inputs.length > 1 || this.deadDispatches > 1) embedderDead = true;
            } else {
                this.deadDispatches = 0;
            }
            embedBatchLatencyMs.push(result.iframeLatencyMs);
            // Yield to the compositor between dispatches. Timed separately so pacing that dwarfs compute shows.
            const paceStart = performance.now();
            await pacer.pace();
            paceWaitMs += performance.now() - paceStart;
            return vectors;
        };

        // Atomic per-file commit: chunks, vectors and file-record in ONE transaction, so a mid-commit kill
        // can't strand chunks without a record.
        //
        // Embed-failure quarantine: a file with hadError commits the chunks that did embed, and its record
        // carries a failure marker (see FileRecord). Without a record the file stays dirty, and a chunk that
        // always fails re-runs the recycle cascade on every poll and keeps reconcileIdentityInPlace
        // 'drained'. The marker holds the file clean until an edit, a release bump, a full reindex or a peer
        // hydrate; the healthy chunks stay searchable.
        const commitFile = async (fs: FileState): Promise<void> => {
            const commitStart = performance.now();
            const failed = fs.hadError ? fs.vectors.reduce((n, v) => n + (v === null ? 1 : 0), 0) : 0;
            const chunks = failed === 0 ? fs.chunks : fs.chunks.filter((_, i) => fs.vectors[i] !== null);
            // Derive both tiers once, sign bits from the int8 row as a hydrating device does, so IDB and the
            // sidecar hold identical bytes.
            const fp32 = failed === 0 ? fs.vectors as Float32Array[]
                : fs.vectors.filter((v): v is Float32Array => v !== null);
            // Accumulate the corpus background from exactly the vectors the index holds.
            for (const v of fp32) {
                bgN++;
                for (let d = 0; d < v.length; d++) bgSum[d] += v[d];
                reservoir.add(v);
            }
            const derived = fp32.map(v => { const q = quantizeInt8(v); return { q, bin: signBitsFromInt8(q.q) }; });
            // A diffed file's record lists kept rows plus landed embeds, in document order. A failed embed's id
            // is absent either way.
            const committedIds = new Set(chunks.map(c => c.chunk_id));
            const recordIds = fs.allChunkIds && fs.keepIds
                ? fs.allChunkIds.filter(id => fs.keepIds!.has(id) || committedIds.has(id))
                : chunks.map(c => c.chunk_id);
            await this.store.putBatchQuantized(chunks, derived, {
                note_path: fs.path,
                // Read-time snapshot, not fs.file.stat.mtime (see FileState.mtimeMs).
                mtimeMs: fs.mtimeMs,
                chunk_ids: recordIds,
                contentHash: fs.contentHash,
                ...(failed > 0 ? { embedFailedChunks: failed, embedFailPluginVersion: PLUGIN_VERSION } : {}),
            });
            // After the IDB write, so the sink only holds rows that landed.
            if (budget.addsSink) pushDeltaAdds(budget.addsSink, chunks, derived);
            if (this.coord.sidecarOn()) {
                for (let i = 0; i < chunks.length; i++) {
                    sidecarPending.push({
                        id: chunks[i].chunk_id,
                        tiers: derived[i].q,
                        mtime: fs.mtimeMs,
                    });
                }
            }
            commitMs += performance.now() - commitStart;
            totalChunks += chunks.length;
            totalVectors += chunks.length;
            perFileWallMs.push(performance.now() - fs.fileStart);
        };

        // Write one vector back; commit the file when its last chunk lands. null = embed failure: commitFile
        // then stores the healthy chunks plus a failure marker.
        const resolveChunk = async (p: Pending, vec: Float32Array | null): Promise<void> => {
            p.fs.vectors[p.slot] = vec;
            if (vec === null) p.fs.hadError = true;
            if (--p.fs.remaining > 0) return;
            openFiles.delete(p.fs);
            const failed = p.fs.hadError ? p.fs.vectors.reduce((n, v) => n + (v === null ? 1 : 0), 0) : 0;
            if (p.fs.hadError) {
                // Counts go in the context so the constant message dedups across files.
                await this.logger.appendError(`indexFile-incomplete:${p.fs.file.path} failed=${failed}/${p.fs.chunks.length}`,
                    new Error('one or more chunks failed to embed — quarantined (retries on edit / new release / full reindex)'));
            }
            try {
                await commitFile(p.fs);
                // Count only after the commit landed; a failed commit takes the catch's filesSkippedError++ instead.
                // The mass unwind below relies on filesQuarantined counting records actually written.
                if (p.fs.hadError) {
                    // A quarantined file is missing content, so it counts toward the pass gate's skip rate.
                    filesSkippedError++;
                    filesQuarantined++;
                    chunksFailedEmbed += failed;
                    quarantined.push({ path: p.fs.file.path, kept: p.fs.chunks.length - failed });
                } else {
                    filesCommitted++;
                }
                this.commitFailures.delete(p.fs.file.path);
                // Quarantined files too: their record is written, so the drain must not feed them back.
                committedFilePaths.push(p.fs.path);
            } catch (ce) {
                // A closed store (onunload, or another instance deleting the DB) fails every later commit the same
                // way. Abort the pass after one error; any other commit failure skips just that file.
                if (isStoreClosedError(ce)) throw ce;
                filesSkippedError++;
                // Disk full is the disk, not the note: count it separately so the pass-end gate can say so, and
                // apply no per-note backoff, so catch-up heals as soon as space frees. It can clear mid-pass, so
                // don't abort.
                if (isQuotaError(ce)) filesSkippedQuota++;
                else this.noteCommitFailure(p.fs.file);
                await this.logger.appendError(`commitFile:${p.fs.file.path}`, ce);
            }
        };

        // One flush after its batch left the buffer: the dispatch (`sent` if already sent), recovery and
        // commits. If the batch fails, each chunk is embedded solo, so one bad chunk costs only its own file.
        const runFlush = async (bucket: number, batch: Pending[], sent?: SentBatch): Promise<void> => {
            // Sent early, and the dispatch ahead of it found the embedder dead.
            if (embedderDead) return;
            let vectors: Array<Float32Array | null> | null = null;
            try {
                vectors = await embedOneBatch(batch.map(p => p.input), bucket, `b${bucket}`, batch.map(p => p.tokens), sent);
            } catch (e) {
                // Teardown must unwind the whole pass: the solo path would quarantine healthy files.
                if ((e as { code?: string } | null)?.code === 'DISPOSED') throw e;
                await this.logger.appendError(`flushBucket:${bucket}${dispatchInfo(batch.map(p => p.input), bucket, batch.map(p => p.tokens))}`, e);
            }
            if (embedderDead || (pauseHit() && (!vectors || vectors.includes(null)))) {
                // Fall through: nothing from this batch commits. On a pause, a failed
                // dispatch was never retried, so it must not quarantine its notes.
            } else if (vectors) {
                for (let i = 0; i < batch.length; i++) await resolveChunk(batch[i], vectors[i]);
            } else {
                for (const p of batch) {
                    if (pauseHit()) break;
                    try {
                        const v = await embedOneBatch([p.input], bucket, `b${bucket}-solo`, [p.tokens]);
                        if (embedderDead || (v[0] === null && pauseHit())) break;
                        await resolveChunk(p, v[0]);
                    } catch (se) {
                        if ((se as { code?: string } | null)?.code === 'DISPOSED') throw se;
                        await this.logger.appendError(`soloChunk:${p.fs.file.path}${dispatchInfo([p.input], bucket, [p.tokens])}`, se);
                        if (pauseHit()) break;
                        await resolveChunk(p, null);
                    }
                }
            }
            // Progress per dispatch, not per file: a huge note commits nothing for a long time, and a frozen
            // counter reads as a hang. Not during a soft preempt: its "paused while you search" line must
            // stay up.
            if (!pausedOut && !preemptWaiting && onProgress && performance.now() - lastUiProgressAt >= PROGRESS_UI_MS) {
                lastUiProgressAt = performance.now();
                const cur = batch[batch.length - 1].fs;
                const total = cur.chunks.length;
                onProgress(formatProgress(filesCommitted, totalChunks,
                    cur.remaining > 0 && total >= LARGE_NOTE_CHUNKS ? { done: total - cur.remaining, total } : null));
            }
        };

        // The flush still running behind the packer when pipelineDepth is 2: its
        // dispatch, recovery and commits. Settled when no flush is running.
        let flushAhead: Promise<void> = Promise.resolve();
        let preemptWaiting = false;   // the per-file loop is in its soft-preempt wait

        // Send a bucket's next batch as one dispatch; runFlush does the rest. At pipelineDepth 2 this returns
        // when the PREVIOUS flush has finished, so the packer fills the next dispatch while this one is on
        // the GPU. Everything after the send still runs one flush at a time, in order. A flush that throws
        // rejects the next flushBucket call or settleFlushes. embedMs is only the time the packer was
        // blocked.
        const flushBucket = async (bucket: number): Promise<void> => {
            const buf = buffers.get(bucket);
            if (!buf || buf.length === 0) return;
            if (embedderDead || pauseHit()) { buf.length = 0; return; }   // files stay record-less = dirty
            const batch = buf.splice(0, packed ? buf.length : rollingBatchFor(bucket));
            if (packed) packedTokens = 0;
            const embedStart = performance.now();
            try {
                // One at a time (and while a recycle runs): wait for this flush itself.
                const early = pipelineDepth() >= 2 && !recycling;
                const sent = early ? sendBatch(batch.map(p => p.input), bucket, batch.map(p => p.tokens)) : undefined;
                const before = flushAhead;
                flushAhead = before.then(() => runFlush(bucket, batch, sent));
                flushAhead.catch(() => { /* thrown to the packer by the await on it */ });
                await (early ? before : flushAhead);
            } finally {
                embedMs += performance.now() - embedStart;
            }
        };
        // Wait for the flush still running behind the packer, if any.
        const settleFlushes = async (): Promise<void> => {
            const start = performance.now();
            try { await flushAhead; } finally { embedMs += performance.now() - start; }
        };

        // Every token-count round trip of the pass goes through here, so the log entry can
        // say how much of the chunk phase was waiting on the iframe.
        const countTokens: CountTokens = async texts => {
            tokenCountCalls++;
            const start = performance.now();
            try {
                try { return await this.embedder.tokenCounts(texts); } catch (e) {
                    // The flush behind the packer may be recycling the embedder, which rejects pending RPCs.
                    // Let it finish and ask once more: skipping the note would leave it out of a pass that
                    // reports as complete.
                    const running = flushAhead;
                    let recycled = recycling;
                    const gen = recycleGen;
                    await running.catch(() => { /* surfaces at the next flush */ });
                    recycled ||= gen !== recycleGen;
                    if (this.disposed || embedderDead) throw e;
                    if (!recycled) {
                        // A lost GPU drops the tokenizer with the model. Bring back just the tokenizer: the next
                        // flush reloads the model, but one only comes if notes keep getting counted.
                        if (this.embedder.loaded) throw e;
                        await this.embedder.ensureTokenizer();
                    }
                    return await this.embedder.tokenCounts(texts);
                }
            } finally { tokenCountWaitMs += performance.now() - start; }
        };

        // Lookahead: read, chunk and pack a window of files with merged token counts (pack-lookahead.ts),
        // only to save waiting. Each file still takes its own turn, with every check, in the loop below; one
        // not usable from `prepared` by then goes through the one-file path.
        interface Prepared {
            path: string; mtimeMs: number; size: number;
            content: string; chunks: Chunk[]; budgeted: TokenBudgetResult; wallMs: number;
        }
        const prepared = new Map<TFile, Prepared>();
        let preparedEnd = 0;   // index of the first file no window has covered yet
        // Not under budgetMs (mobile bursts): the budget is checked between files, and work
        // done ahead for files the burst then drops would be repeated by the next one.
        const lookahead = budget.budgetMs === undefined ? this.lookaheadFiles : 1;
        const prepareFrom = async (from: number): Promise<void> => {
            const windowStart = performance.now();
            prepared.clear();
            const read: Array<Omit<Prepared, 'budgeted' | 'wallMs'> & { file: TFile }> = [];
            let bytes = 0;
            let i = from;
            for (; i < files.length && i - from < lookahead; i++) {
                const file = files[i];
                // The caps bound how long a pause or a search waits for the window: isPaused and
                // shouldContinue are only polled at each file's own turn.
                if (i > from && (this.disposed || bytes + file.stat.size > LOOKAHEAD_BYTES
                    || performance.now() - windowStart > LOOKAHEAD_READ_MS)) break;
                bytes += file.stat.size;
                // Before the read, like the loop's own snapshot.
                const { mtime: mtimeMs, size } = file.stat;
                const path = file.path;
                try {
                    const content = await this.app.vault.cachedRead(file);
                    const chunkStart = performance.now();
                    const chunks = this.chunksFor(content, path, new Date(mtimeMs).toISOString());
                    chunkMs += performance.now() - chunkStart;
                    read.push({ file, path, mtimeMs, size, content, chunks });
                } catch { /* the file's own turn repeats and reports it */ }
            }
            preparedEnd = i;
            const packStart = performance.now();
            const packedFiles = await packTogether(read.map(r => r.chunks), countTokens);
            chunkMs += performance.now() - packStart;
            const wallMs = (performance.now() - windowStart) / Math.max(1, read.length);
            read.forEach(({ file, ...r }, k) => {
                const budgeted = packedFiles[k];
                if (budgeted) prepared.set(file, { ...r, budgeted, wallMs });
            });
        };
        // The file's prepared chunks, if they are still what its turn would produce: same
        // path (a rename changes chunk ids), same mtime and size, not deleted.
        const takePrepared = (file: TFile): Prepared | undefined => {
            const p = prepared.get(file);
            prepared.delete(file);
            return p && p.path === file.path && p.mtimeMs === file.stat.mtime && p.size === file.stat.size
                && this.app.vault.getAbstractFileByPath(file.path) ? p : undefined;
        };

        // If the loop or the drain throws, the flush behind the packer must end before the pass does: the
        // caller releases the write lock, and no commit may land after that. (Body not re-indented.)
        try {
        for (const [fileIndex, file] of files.entries()) {
            // Plugin unloaded mid-pass: stop before committing to a store that is closing. Meta stamped for the
            // partial index is still correct, and the next load's catch-up finishes it.
            if (this.disposed) break;
            // Manual pause (isPaused on `budget`). The drain below drops whatever is still buffered; a commit
            // is one IDB transaction, so nothing is torn.
            if (pauseHit()) break;
            if (embedderDead) break;
            // Incremental burst budget: stop starting files once time is up or the user is active. Same loop-top
            // break as pause; the caller caps the file count.
            if (mode === 'incremental'
                && ((budget.budgetMs !== undefined && performance.now() - overallStart > budget.budgetMs)
                    || (budget.shouldContinue !== undefined && !budget.shouldContinue()))) {
                break;
            }
            // Full-mode soft preempt: wait between files, then resume, never abort. Nothing new starts; at
            // most two dispatches already in flight finish. Searches don't wait on a full pass (it never sets
            // currentDelta), so pausing here is what frees the GPU for the query.
            if (mode === 'full' && budget.shouldContinue !== undefined && !preemptWedged
                && !budget.shouldContinue()) {
                const waitStart = performance.now();
                this.forensics?.beat('index-preempt-wait', { filesCommitted, chunks: totalChunks });
                // Say why the counter froze; see PROGRESS_MAX_SILENCE_MS.
                preemptWaiting = true;
                onProgress?.(`Indexed ${filesCommitted} files · ${totalChunks} chunks — paused while you search…`);
                while (!budget.shouldContinue() && !this.disposed && !pauseHit()
                    && performance.now() - waitStart < FULL_PREEMPT_MAX_WAIT_MS) {
                    await new Promise(resolve => setTimeout(resolve, FULL_PREEMPT_POLL_MS));
                }
                preemptWaiting = false;
                preemptWaitMs += performance.now() - waitStart;
                if (this.disposed || pausedOut) break;
                if (!budget.shouldContinue()) {
                    // Cap expired with the signal still false; see FULL_PREEMPT_WEDGE_EPISODES.
                    if (++preemptExpiries >= FULL_PREEMPT_WEDGE_EPISODES) {
                        preemptWedged = true;
                        console.warn('[seek] full-reindex preempt signal never released across '
                            + `${preemptExpiries} episodes — treating it as wedged; no more pauses this pass`);
                        this.forensics?.beat('index-preempt-wedged', { filesCommitted, episodes: preemptExpiries });
                    }
                } else {
                    preemptExpiries = 0;
                }
            }
            processedFiles++;
            if (lookahead > 1 && fileIndex >= preparedEnd) await prepareFrom(fileIndex);
            const ahead = takePrepared(file);
            // Backdated by the file's share of its window, so perFileWallMs still covers it.
            const fileStart = performance.now() - (ahead?.wallMs ?? 0);
            // Before the read; see FileState.mtimeMs.
            const mtimeMs = file.stat.mtime;
            let fileChunks: Chunk[];
            let contentHash = '';
            let content: string;
            try {
                content = ahead ? ahead.content : await this.app.vault.cachedRead(file);
            } catch (e) {
                // Read error, e.g. an undownloaded iCloud placeholder. The previous record and rows survive, so the
                // last indexed version stays searchable, but its stale mtime would re-report the file on every
                // computeDelta: quarantine it (see unreadableQuarantine).
                filesSkippedError++;
                await this.logger.appendError(`indexFile:${file.path}`, e);
                this.quarantineUnreadable(file.path);
                continue;
            }
            try {
                contentHash = cyrb53Hex(content);
                const modifiedIso = new Date(mtimeMs).toISOString();
                const chunkStart = performance.now();
                fileChunks = ahead ? ahead.chunks : this.chunksFor(content, file.path, modifiedIso);
                chunkMs += performance.now() - chunkStart;
            } catch (e) {
                // A chunker problem, not a read failure, so no quarantine: future attempts stay allowed.
                filesSkippedError++;
                await this.logger.appendError(`indexFile:${file.path}`, e);
                continue;
            }

            if (fileChunks.length === 0) {
                chunksPerFile.push(0); // empty / all below min_chunk_chars
                // An edit that emptied the note must drop its rows and record here, or the old content stays
                // searchable and the file stays dirty. Capture bodies first so applyDelta can remove rows exactly.
                if (mode === 'incremental' && budget.removedSink) {
                    if (budget.removedBodiesSink) await this.captureRemovalBodies(file.path, budget.removedBodiesSink);
                    budget.removedSink.push(...await this.store.deleteFile(file.path));
                }
                continue;
            }

            // Token-budget enforcement: re-pack any chunk whose embed input exceeds the model window, and take
            // the exact count of every final input for buffer routing. Tokenizer-only, so counted as chunk time.
            let budgeted: TokenBudgetResult;
            try {
                const tbStart = performance.now();
                budgeted = ahead ? ahead.budgeted : await packChunks(fileChunks, countTokens);
                chunkMs += performance.now() - tbStart;
            } catch (e) {
                filesSkippedError++;
                await this.logger.appendError(`tokenBudget:${file.path}`, e);
                continue;
            }
            fileChunks = budgeted.chunks;
            tokenBudgetSplits += budgeted.splits;
            tokenBudgetOverBudget += budgeted.overBudget;
            chunksPerFile.push(fileChunks.length);

            // Diff the post-budget ids against the stored record. Unchanged chunks keep their rows and vectors,
            // so they stay searchable through the pass and only the edited ones are embedded. Incremental only:
            // after a full reindex's nuke there is no record to diff against.
            let embedChunks = fileChunks;
            let embedCounts = budgeted.counts;
            let keepIds: Set<string> | undefined;
            const allChunkIds = fileChunks.map(c => c.chunk_id);
            // All THREE sinks gate the diff: a partially wired caller would update IDB metadata but silently drop
            // the matching frame-row patches.
            if (mode === 'incremental' && budget.removedSink && budget.removedBodiesSink && budget.metaPatchSink) {
                try {
                    const plan = await this.diffFileAgainstStore(file.path, fileChunks, {
                        addsSink: budget.addsSink,
                        removedSink: budget.removedSink,
                        removedBodiesSink: budget.removedBodiesSink,
                        metaPatchSink: budget.metaPatchSink,
                    });
                    if (plan) {
                        keepIds = plan.keepIds;
                        chunksReconciled += plan.keepIds.size;
                        const nextChunks: Chunk[] = [];
                        const nextCounts: number[] = [];
                        for (let i = 0; i < fileChunks.length; i++) {
                            if (plan.embedIds.has(fileChunks[i].chunk_id)) {
                                nextChunks.push(fileChunks[i]);
                                nextCounts.push(budgeted.counts[i]);
                            }
                        }
                        embedChunks = nextChunks;
                        embedCounts = nextCounts;
                    }
                } catch (e) {
                    // The diff is an optimization. On failure drop all the file's old rows (its undiffed stale ids would
                    // otherwise survive as ghost results) and re-embed everything; bodies may be uncaptured, so
                    // applyDelta declines into a full rebuild. Dedup against ids the diff removed before it threw: the
                    // record deleteFile reads still lists them.
                    await this.logger.appendError(`chunkDiff:${file.path}`, e);
                    const alreadyRemoved = new Set(budget.removedSink);
                    const dropped = await this.store.deleteFile(file.path).catch(() => [] as string[]);
                    budget.removedSink.push(...dropped.filter(id => !alreadyRemoved.has(id)));
                    embedChunks = fileChunks;
                    embedCounts = budgeted.counts;
                    keepIds = undefined;
                }
            }

            // Every id is stable. commitFile only runs when a buffered chunk resolves, so write the record here
            // or the file stays dirty forever.
            if (keepIds && embedChunks.length === 0) {
                try {
                    await this.store.putBatchQuantized([], [], {
                        note_path: file.path, mtimeMs,
                        chunk_ids: allChunkIds.filter(id => keepIds.has(id)),
                        contentHash,
                    });
                    filesCommitted++;
                    committedFilePaths.push(file.path);
                    perFileWallMs.push(performance.now() - fileStart);
                } catch (e) {
                    // The record did not advance, so the file stays dirty and retries next pass.
                    await this.logger.appendError(`recordOnlyCommit:${file.path}`, e);
                }
                continue;
            }

            const fs: FileState = {
                file, path: embedChunks[0].note_path, chunks: embedChunks,
                vectors: new Array<Float32Array | null>(embedChunks.length).fill(null),
                remaining: embedChunks.length, hadError: false, fileStart,
                mtimeMs, contentHash,
                ...(keepIds ? { allChunkIds, keepIds } : {}),
            };
            openFiles.add(fs);
            for (let slot = 0; slot < embedChunks.length; slot++) {
                if (pausedOut) break;   // latched by the flush below: abort this note
                const c = embedChunks[slot];
                const input = embedInput(c);
                // The bucket is the smallest warmed size >= the exact token count, so nothing truncates (except the
                // logged oversize-title case).
                if (packed) {
                    // One buffer, flushed BEFORE a chunk would overflow the engine's caps.
                    const tok = embedCounts[slot];
                    if (packedFlushBefore(packedTokens, buffers.get(PACKED_KEY)?.length ?? 0, tok, rowBudget(), EG2_MAX_B)) {
                        await flushBucket(PACKED_KEY);
                    }
                    let pbuf = buffers.get(PACKED_KEY);
                    if (!pbuf) { pbuf = []; buffers.set(PACKED_KEY, pbuf); }
                    pbuf.push({ fs, slot, input, tokens: tok });
                    packedTokens += tok;
                    continue;
                }
                const bucket = selectIndexBucket(embedCounts[slot]);
                let buf = buffers.get(bucket);
                if (!buf) { buf = []; buffers.set(bucket, buf); }
                buf.push({ fs, slot, input, tokens: embedCounts[slot] });
                if (buf.length >= rollingBatchFor(bucket)) await flushBucket(bucket);
            }

            // Count COMMITTED files, the honest "searchable so far" signal. Report by file count or elapsed
            // time: early files are much slower on iPhone WASM (JSC tier-up), and a frozen counter there gets a
            // healthy run force-quit.
            const progressOverdue = performance.now() - lastProgressAt >= PROGRESS_MAX_SILENCE_MS;
            if (filesCommitted > lastProgress && (filesCommitted - lastProgress >= PROGRESS_EVERY || progressOverdue)) {
                lastProgress = filesCommitted;
                lastProgressAt = performance.now();
                // Drop the caches so a search mid-reindex sees the files committed so far. A delta invalidates once
                // at its end instead.
                if (mode === 'full') this.invalidateBm25Cache();
                onProgress?.(formatProgress(filesCommitted, totalChunks));
                this.forensics?.beat('index-progress', { filesCommitted, filesTotal: files.length, chunks: totalChunks });
                await this.emitProgress('embed', filesCommitted, files.length, totalChunks, performance.now() - overallStart);
            }
        }

        // Drain every partial buffer; most files' last chunk lands here. Skipped when disposed: the store is
        // closing, and the next reindex repairs.
        if (!this.disposed) for (const bucket of buffers.keys()) {
            while ((buffers.get(bucket)?.length ?? 0) > 0) await flushBucket(bucket);
        }
        await settleFlushes();
        } catch (e) {
            await flushAhead.catch(() => { /* e is the error to report */ });
            throw e;
        }

        // A dead embedder ends a full pass like a manual pause: what landed is kept and the job stays
        // resumable.
        if (embedderDead) {
            if (mode === 'full') pausedOut = true;
            checksExtra.push(`⚠️ embedder returned only unusable vectors after a recycle — stopped after ${filesCommitted} file(s); the rest stay dirty and retry later`);
            await this.logger.appendError('embedder-dead', new Error('every vector unusable after a recycle — pass stopped'));
        }

        // Mass-failure gate. A device-lost storm or an app backgrounded mid-pass fails every in-flight file,
        // and quarantining those would hide them from search until the next release. Real content failures are
        // rare, so above the cap unwind the markers: deleteFile drops each record and its partial chunks, and
        // the files stay dirty to retry. The floor of 3 lets a small vault still quarantine a bad file.
        const quarantineCap = Math.max(3, Math.ceil(files.length * 0.02));
        let quarantineUnwound = 0;
        if (filesQuarantined > quarantineCap) {
            const unwoundPaths = new Set(quarantined.map(q => q.path));
            for (const q of quarantined) {
                try {
                    await this.store.deleteFile(q.path);
                    totalChunks -= q.kept;
                    totalVectors -= q.kept;
                } catch (e) {
                    if (isStoreClosedError(e)) throw e;
                    unwoundPaths.delete(q.path);   // record survived, still quarantined
                    await this.logger.appendError(`quarantine-unwind:${q.path}`, e);
                }
            }
            // Unwound files are dirty again, so they are not committed progress.
            for (let i = committedFilePaths.length - 1; i >= 0; i--) {
                if (unwoundPaths.has(committedFilePaths[i])) committedFilePaths.splice(i, 1);
            }
            filesQuarantined -= unwoundPaths.size;
            quarantineUnwound = unwoundPaths.size;
            checksExtra.push(`⚠️ mass embed failure (${quarantined.length} files > cap ${quarantineCap}) — environmental, not content: unwound ${unwoundPaths.size} quarantine record(s); files stay dirty and retry on the next pass`);
        }
        // Storage full: retries can't fix it, and the affected files stay dirty and heal once space frees.
        // Without this signal the drain would re-fire with no hint of the cause.
        if (filesSkippedQuota > 0) {
            checksExtra.push(`⚠️ storage full: ${filesSkippedQuota} file(s) failed to commit with QuotaExceededError — free up disk space; the files stay dirty and catch up automatically`);
            this.forensics?.beat('index-quota-exhausted', { files: filesSkippedQuota, mode });
            this.quotaToast();
        }
        if (preemptWaitMs > 500) {
            checksExtra.push(`ℹ️ paused ${(preemptWaitMs / 1000).toFixed(1)} s for live search activity (full-reindex soft preempt)`);
        }
        // A user pause leaves a partial index; resume embeds only the files still dirty.
        if (pausedOut && !embedderDead) {
            checksExtra.push(`⏸️ paused by user after ${filesCommitted} file(s) · ${totalChunks} chunk(s) — remaining files stay dirty and finish on resume`);
        }
        onProgress?.(formatProgress(filesCommitted, totalChunks));
        await this.emitProgress('embed', files.length, files.length, totalChunks, performance.now() - overallStart);

        // Computed here, before the sidecar job is packaged, so the device meta can carry the background to
        // hydrate-only peers.
        const prevMeta = await this.store.getMeta();
        // A full pass or cold first build saw every vector, so it recomputes the background (cleared below
        // MIN_BG_SAMPLE) and claims the live identity. A delta saw too few and carries the prior values. A
        // mobile cold build's first burst stamps the identity with a null background, which peers' sidecars
        // later supply.
        const sawWholeCorpus = shouldStampLiveIdentity(mode, storeWasEmpty);
        const bgStats = sawWholeCorpus ? denseBgStats(bgSum, bgN, reservoir.sample) : null;
        const bgMean = sawWholeCorpus ? bgStats?.mean : prevMeta.bgMean;
        const bgStd = sawWholeCorpus ? bgStats?.std : prevMeta.bgStd;
        // Shared by the sidecar meta and the local meta commit.
        const identity = pluginIdentity();

        // Advance the cross-device job: a full pass completes it (null, so the flush stamps lastFullReindex)
        // or pauses it; an incremental pass adds its committed files to the display count.
        //
        // The sidecar flush is only packaged here, since this runs inside the write mutex. If the setMeta
        // below throws, the job is lost: durability lags, but hydrate intersects ids, so nothing dangles.
        if (this.reindexJob) {
            const j = this.reindexJob;
            const aborted = pausedOut && !embedderDead
                ? [...openFiles].filter(f => f.remaining < f.chunks.length).map(f => f.file.path)
                : [];
            const { deferred: prevDeferred, ...rest } = j;
            const deferred = nextDeferred(prevDeferred, committedFilePaths, aborted);
            const base = { ...rest, ...(deferred ? { deferred } : {}) };
            await this.setReindexJob(mode === 'full'
                ? (pausedOut ? { ...base, done: filesCommitted, state: 'paused' } : null)
                : { ...base, done: Math.min(j.total, j.done + committedFilePaths.length) });
        }
        const sidecarJob: SidecarFlushJob | null =
            this.coord.sidecarOn() && sidecarPending.length > 0
                ? { pending: sidecarPending, mode, bgMean, bgStd, identity, reindexJob: this.reindexJob }
                : null;

        // BM25 is fitted by warmCaches after the pass, so its time is not part of this entry.
        const bm25Ms = 0;

        const commitFinalStart = performance.now();
        await this.store.setMeta({
            // modelId and dim travel as a pair (identity.ts carriedModelFields).
            ...(sawWholeCorpus
                ? { modelId: this.embedder.modelId, embeddingDim: EMBEDDING_DIM }
                : carriedModelFields(prevMeta, null)),
            lastIndexedAt: new Date().toISOString(),
            schemaVersion: META_SCHEMA_VERSION,
            // An ordinary delta keeps prevMeta's identity, so it can't stamp a stale index as current. A cold
            // first build must stamp, or its undefined identity triggers a needless full reindex.
            chunkerVersion: sawWholeCorpus ? identity.chunkerVersion : prevMeta.chunkerVersion,
            analyzerVersion: sawWholeCorpus ? identity.analyzerVersion : prevMeta.analyzerVersion,
            revision: sawWholeCorpus ? identity.revision : prevMeta.revision,
            chunking: sawWholeCorpus ? identity.chunking : prevMeta.chunking,
            bgMean,
            bgStd,
        });
        commitMs += performance.now() - commitFinalStart;

        const memAfter = await snapshotMemory();
        const totalMs = performance.now() - overallStart;
        const memD = memoryDelta(memBefore, memAfter);

        // Guards division by zero on an empty vault.
        const seconds = totalMs / 1000;
        const chunksPerSec = seconds > 0 ? totalChunks / seconds : 0;
        const filesPerSec = seconds > 0 ? files.length / seconds : 0;

        const checks: string[] = [
            `✅ indexed ${files.length} files → ${totalChunks} chunks → ${totalVectors} vectors`,
            `ℹ️ embed: ${embedMs.toFixed(0)} ms, chunk: ${chunkMs.toFixed(0)} ms, commit: ${commitMs.toFixed(0)} ms`,
            `ℹ️ token counts: ${tokenCountCalls} round trips, ${tokenCountWaitMs.toFixed(0)} ms waiting; window ${this.hiddenDuringPass ? 'was hidden during the run' : 'visible throughout'}`,
            `ℹ️ total wall time: ${totalMs.toFixed(0)} ms`,
            `ℹ️ throughput: ${chunksPerSec.toFixed(1)} chunks/s, ${filesPerSec.toFixed(1)} files/s`,
        ];
        // Buffering effectiveness: vectors per forward pass.
        const embedDispatches = embedBatchLatencyMs.length;
        const effectiveBatch = embedDispatches > 0 ? totalVectors / embedDispatches : 0;
        checks.push(`ℹ️ embed: ${embedDispatches} dispatches, effective batch ≈ ${effectiveBatch.toFixed(1)} (${packed ? `packed ≤${rowBudget()} tok, max ${EG2_MAX_B}` : `budget ${ROLLING_BUDGET}, max ${ROLLING_MAX}`})`);
        if (mode === 'full') {
            checks.push(bgStats
                ? `ℹ️ dense background: μ=${bgStats.mean.toFixed(4)} σ=${bgStats.std.toFixed(4)} (${bgN} vecs, calibration on)`
                : `ℹ️ dense background: ${bgN} vecs < ${MIN_BG_SAMPLE} — calibration off`);
        }
        // A few malformed files are tolerable; a large fraction is systemic (e.g. the ORT overflow cascade)
        // and must fail the run.
        const skipRate = files.length > 0 ? filesSkippedError / files.length : 0;
        const SKIP_RATE_FAIL = 0.02; // fraction of files skipped
        if (embedRecycles > 0) checks.push(`♻️ recycled embed session ${embedRecycles}× — ORT WebGPU overflow recovery (see embedder.recycle)`);
        if (filesSkippedError > 0) {
            const tag = skipRate > SKIP_RATE_FAIL ? '❌' : '⚠️';
            checks.push(`${tag} ${filesSkippedError}/${files.length} file(s) skipped due to error (${(skipRate * 100).toFixed(1)}%) — see error log`);
        }
        if (filesQuarantined > 0) {
            checks.push(`⚠️ ${filesQuarantined} file(s) quarantined (${chunksFailedEmbed} chunk(s) failed to embed after solo retry) — healthy chunks committed + searchable; retried on edit / new release / full reindex`);
        }
        checks.push(...checksExtra);
        // The flush runs after this entry is logged, so its time is not in commitDurationMs.
        if (sidecarJob) checks.push(`ℹ️ sidecar: ${sidecarJob.pending.length} tier record(s) queued for off-mutex flush`);
        if (totalChunks === 0 && chunksReconciled === 0) checks.push('⚠️ no chunks produced — vault may be empty or all files below min_chunk_chars');
        // Splits are normal. overBudget means an input still truncates (its title alone fills the window).
        checks.push(`ℹ️ token budget: ${tokenBudgetSplits} chunk(s) re-packed to ≤512 tokens`);
        if (tokenBudgetOverBudget > 0) {
            checks.push(`⚠️ ${tokenBudgetOverBudget} embed input(s) still over the 512-token window (title alone ~fills it) — dense tail truncated for those`);
        }
        if (memD.storageDeltaMB != null) checks.push(`ℹ️ storage delta: +${memD.storageDeltaMB.toFixed(1)} MB on disk (IDB)`);

        // Reclaim the WebGPU buffer pool. Indexing grows ORT-Web's off-heap pool and it never shrinks, while
        // queries need only the batch-1 pool; a device teardown via recycle() is the only way to drop it.
        // Best-effort: a failure must not fail a good index. Skipped on a pause, since resume would rebuild
        // the same pool within seconds.
        if (mode === 'full' && !pausedOut && this.embedder.device === 'webgpu') {
            const recycleStart = performance.now();
            try {
                await this.embedder.recycle();
                checks.push(`🧹 released WebGPU buffer pool post-index (${(performance.now() - recycleStart).toFixed(0)} ms) — reclaims the indexing high-water-mark to the query floor`);
            } catch (e) {
                await this.logger.appendError('post-index-recycle', e);
                checks.push(`⚠️ post-index GPU pool release failed (non-fatal): ${e}`);
            }
        }

        const entry: IndexCompleteEntry = {
            type: 'index-complete',
            timestamp: new Date().toISOString(),
            mode,
            dtype: this.embedder.dtype,
            embeddingDim: EMBEDDING_DIM,
            // Not files.length: a budgeted burst may start fewer than it was handed (see filesDeferred).
            filesIndexed: processedFiles,
            // Files whose record was written. Differs from filesIndexed when a file is empty, skipped or deferred.
            committedFilePaths,
            chunksIndexed: totalChunks,
            vectorsWritten: totalVectors,
            filesSkippedError,
            filesSkippedQuota,
            filesQuarantined,
            chunksFailedEmbed,
            filesDeferred: files.length - processedFiles,
            embedRecycles,
            tokenBudgetSplits,
            tokenBudgetOverBudget,
            tokenCountCalls,
            tokenCountWaitMs: parseFloat(tokenCountWaitMs.toFixed(2)),
            documentHidden: this.hiddenDuringPass,
            chunkDurationMs: parseFloat(chunkMs.toFixed(2)),
            embedDurationMs: parseFloat(embedMs.toFixed(2)),
            bm25DurationMs: parseFloat(bm25Ms.toFixed(2)),
            commitDurationMs: parseFloat(commitMs.toFixed(2)),
            totalDurationMs: parseFloat(totalMs.toFixed(2)),
            heapDeltaMB: memD.heapDeltaMB,
            storageDeltaMB: memD.storageDeltaMB,
            chunksPerSec: parseFloat(chunksPerSec.toFixed(2)),
            filesPerSec: parseFloat(filesPerSec.toFixed(2)),
            perFileWallMs: distributionStats(perFileWallMs),
            chunksPerFile: distributionStats(chunksPerFile),
            embedBatchLatencyMs: distributionStats(embedBatchLatencyMs),
            paceWaitMs: parseFloat(paceWaitMs.toFixed(2)),
            pass: (totalChunks > 0 || chunksReconciled > 0 || (pausedOut && !embedderDead)) && skipRate <= SKIP_RATE_FAIL,
            paused: pausedOut,
            checks,
        };
        // Closes the indexing window: a death after this reads as background eviction, not an index crash.
        this.forensics?.beat('index-complete', {
            mode, filesCommitted, chunks: totalChunks,
            dispatches: fDispatches, paddedTokens: fPaddedTokens,
        });
        await this.logger.append(entry);
        return { entry, sidecarJob, quarantineUnwound };
    }

    // Shared by the full-reindex scan and every incremental path, which must agree on membership. Moving
    // a note into an excluded folder is therefore a soft delete.
    private shouldIndex(path: string): boolean {
        return shouldIndexPath(this.app, this.settings, path);
    }

    // The candidate set for every collection site, including the sidecar liveness checks (reChunkLive,
    // collectLiveIds): they must agree or base chunk_ids drift. Obsidian Bases (.base) are indexed too;
    // main.ts's file watcher gates on the same two extensions.
    private indexableFiles(): TFile[] {
        const md = this.app.vault.getMarkdownFiles();
        if (!this.settings.indexBases) return md;
        const bases = this.app.vault.getFiles().filter(f => f.extension === 'base');
        return bases.length === 0 ? md : [...md, ...bases];
    }

    // Notes a full reindex will cover: the progress denominator. The raw vault count
    // includes ignored folders, which never index.
    countIndexable(): number {
        return this.indexableFiles().filter(f => this.shouldIndex(f.path)).length;
    }

    // Content -> chunks for one file. A .base file is a YAML view definition, so it becomes synthetic
    // docs (extractBaseDocs + chunkBase). Every chunk-producing site must call this, not chunkContent,
    // so a base chunk's id is the same wherever it is derived.
    private chunksFor(content: string, path: string, modifiedIso: string | null): Chunk[] {
        if (path.endsWith('.base')) {
            return this.chunker.chunkBase(extractBaseDocs(content, path), path, modifiedIso);
        }
        return this.chunker.chunkContent(content, path, undefined, modifiedIso);
    }

    // After an update that reads more frontmatter, make the notes it affects read as changed, so the next
    // drain re-chunks them. Once per device and FRONTMATTER_REV. Compares Obsidian's cached frontmatter
    // with the stored chunks, so no note is read. The old rows stay searchable until replaced. Returns
    // the count.
    async requeueOutdatedFrontmatter(): Promise<number> {
        const key = `seek:frontmatter-rev:${this.store.dbName}`;
        try { if (this.app.loadLocalStorage(key) === FRONTMATTER_REV) return 0; }
        catch { return 0; }   // can't record that it ran, so it would repeat on every load
        const { n, uncached } = await this.coord.runExclusive(async () => {
            const live = (await this.store.listFileRecords()).flatMap(rec => {
                const f = this.app.vault.getAbstractFileByPath(rec.note_path);
                return f instanceof TFile && f.extension === 'md' && rec.chunk_ids.length > 0 ? [{ rec, f }] : [];
            });
            const metas = await this.store.getChunkMetasByIds(live.map(({ rec }) => rec.chunk_ids[0]));
            let n = 0, uncached = 0;
            for (const { rec, f } of live) {
                const cache = this.app.metadataCache.getFileCache(f);
                if (!cache) uncached++;
                const stored = metas.get(rec.chunk_ids[0]);
                // No frontmatter in the cache can also mean invalid YAML: leave the row until the note is edited.
                if (!cache?.frontmatter || !stored || !frontmatterOutdated(cache.frontmatter, stored)) continue;
                // No hash and an impossible mtime: classifyFileDelta says 'dirty', also after a restart.
                await this.store.putFileRecord({ ...rec, mtimeMs: -1, contentHash: undefined });
                n++;
            }
            return { n, uncached };
        });
        // Obsidian had not cached every note yet: check again on the next load.
        if (uncached === 0) try { this.app.saveLocalStorage(key, FRONTMATTER_REV); } catch { /* repeats; harmless */ }
        return n;
    }

    // Diff the persisted index against the live vault; idempotent. dirty = indexable files that changed
    // or were never indexed. deleted = indexed paths that are gone or no longer indexable.
    async computeDelta(): Promise<{ dirty: string[]; deleted: string[] }> {
        const records = await this.store.listFileRecords();
        const stored = new Map<string, FileRecord>();
        for (const r of records) stored.set(r.note_path, r);

        const live = this.indexableFiles().filter(f => this.shouldIndex(f.path));
        const livePaths = new Set(live.map(f => f.path));

        // A moved mtime does not mean an edit: iCloud and Drive re-stamp synced files, every couple of
        // seconds on iOS, and re-embedding those would jank the phone and drive jetsam kills.
        // classifyFileDelta compares content hashes, reading only files whose mtime moved.
        const dirty: string[] = [];
        for (const f of live) {
            // Quarantined: it would otherwise report dirty forever (see unreadableQuarantine).
            if (this.isQuarantined(f.path)) continue;
            // Same for a failed commit inside its backoff.
            if (this.isCommitBackedOff(f)) continue;
            let decision: 'dirty' | 'clean';
            try {
                decision = await this.classifyLiveFile(f, stored.get(f.path));
            } catch {
                decision = 'dirty';   // unreadable: let the embed path decide
                this.quarantineUnreadable(f.path); // one attempt now, then back off
            }
            if (decision === 'dirty') dirty.push(f.path);
        }
        const deleted: string[] = [];
        for (const path of stored.keys()) {
            if (!livePaths.has(path)) deleted.push(path);
        }
        return { dirty, deleted };
    }

    // The one "did this file really change?" rule, shared by computeDelta and enqueueIfDirty
    // (flush-queue.ts). Reads the bytes only when the mtime moved, so a re-stamped file with the same content
    // is 'clean'. Throws if the file can't be read; callers decide what that means.
    async classifyLiveFile(f: TFile, prev: FileRecord | undefined): Promise<'dirty' | 'clean'> {
        const quick = classifyFileDelta(prev, f.stat.mtime, undefined, PLUGIN_VERSION);
        if (quick !== 'check-bytes') return quick;
        const hash = cyrb53Hex(await this.app.vault.cachedRead(f));
        return classifyFileDelta(prev, f.stat.mtime, hash, PLUGIN_VERSION) === 'dirty' ? 'dirty' : 'clean';
    }

    // Heal an index that is merely UNSTAMPED, without re-embedding. enforceIndexIdentity (main.ts) calls
    // this after the sidecar peer hydrate and before the full-reindex (desktop) or wait (mobile) fallback.
    //
    //   'stale'   - genuinely old: meta carries a differing chunker, model or dim.
    //   'stamped' - same model and dim, every file unchanged: live identity stamped in place.
    //   'drained' - some files drifted and are still behind (mobile, or model not loaded). Nothing is
    //               stamped; the deferred files are missing from results, never wrong.
    //
    // SAFETY: computeDelta proves the files are unchanged, not that the current model made the chunks.
    // The stamp therefore requires a model and dim match: old vectors stamped current would give wrong
    // dense scores. An absent chunkerVersion can't be checked without re-chunking, so it is assumed
    // current; the worst case is stale chunk boundaries, fixed by the next edit of that file.
    async reconcileIdentityInPlace(): Promise<'stale' | 'stamped' | 'drained'> {
        // A failure here is usually a teardown race; 'stale' lets the caller's fallback retry. Logged because
        // a persistent fault would cost a reindex on every poll.
        const meta = await this.store.getMeta().catch(e => {
            console.warn('[seek] reconcileIdentityInPlace: meta unreadable, treating as stale', e);
            return null;
        });
        if (!meta) return 'stale';

        // Only an unstamped index of the current model and dim is eligible (identity.ts).
        if (identityHealEligibility(meta) === 'stale') return 'stale';

        let delta = await this.computeDelta();
        if (delta.dirty.length || delta.deleted.length) {
            // Catch up the drifted files. Never force a model load here; that is the caller's job. reindexDelta
            // takes its own write mutex, so don't nest this under one.
            const embed = !isMobilePlatform() && this.embedder.loaded;
            await this.reindexDelta(delta.dirty, delta.deleted, { embed });
            delta = await this.computeDelta();
            if (delta.dirty.length || delta.deleted.length) return 'drained'; // still behind, don't stamp
        }

        // Stamp under the write mutex. The background is recomputed from the stored int8 vectors: close
        // enough for display, and not a ranking input.
        await this.coord.runExclusive(async () => {
            const bg = await this.bgStatsFromStore();
            const id = pluginIdentity();
            const m = await this.store.getMeta();
            await this.store.setMeta({
                ...m,
                embeddingDim: EMBEDDING_DIM,
                modelId: m.modelId ?? MODEL_ID,
                chunkerVersion: id.chunkerVersion,
                analyzerVersion: id.analyzerVersion,
                revision: id.revision,
                chunking: id.chunking,
                bgMean: bg?.mean ?? m.bgMean,
                bgStd: bg?.std ?? m.bgStd,
            });
        });
        this.bgStatsGen = -1;        // invalidate the cached background accessor
        this.invalidateBm25Cache();  // the next search rebuilds against the stamped meta
        return 'stamped';
    }

    // Incremental index update, under the write mutex. Two phases:
    //   1. Structural: drop deleted and moved-out paths. Always runs, even with a cold model.
    //   2. Embed: re-chunk and diff the dirty paths, embedding only what changed. Skipped when
    //      opts.embed is false: the old version stays searchable and computeDelta re-finds the file.
    // Sets currentDelta for its critical section, so a concurrent search's frame rebuild waits instead of
    // reading a half-committed delta. `embedded` is null when the embed phase didn't run.
    async reindexDelta(
        dirtyPaths: string[],
        deletedPaths: string[],
        // maxFiles caps how many files this call embeds; budgetMs, shouldContinue and isPaused are described
        // on embedAndCommitFiles. Omitted = unbounded. Don't wire onProgress to a Notice: live progress
        // belongs in the settings tab.
        opts: { embed: boolean; maxFiles?: number; budgetMs?: number; shouldContinue?: () => boolean; isPaused?: () => boolean; onProgress?: (msg: string) => void },
    ): Promise<{ deletedPaths: number; deletedChunks: number; embedded: IndexCompleteEntry | null; deferredEmbed: number; sidecarHydrated: number; carriedOver: number; committedPaths: string[] }> {
        // Set by applyDelta. A successful in-place patch is itself the warm, so warmCaches is skipped.
        let appliedIncrementally = false;
        // Captured by closure, not returned, so the .finally below flushes it even if a later step throws.
        let sidecarJob: SidecarFlushJob | null = null;
        // Patch outcome, logged as 'delta-apply' after the mutex releases.
        let deltaTelemetry: Omit<DeltaApplyEntry, 'type' | 'timestamp'> | null = null;
        const result = await this.coord.runExclusive(async () => {
            const mutexStart = performance.now();
            let release!: () => void;
            this.coord.currentDelta = new Promise<void>(r => { release = r; });
            try {
                // Snapshot emptiness BEFORE phase 1. If a cold build commits nothing through the engine (all files
                // hydrated or carried over), the meta stamp below is the only one and must claim the live identity.
                const storeWasEmpty = (await this.store.count()).chunks === 0;
                // Carry-over: harvest vectors of chunks about to be removed, keyed by embed text, so a moved note
                // isn't re-embedded. Must precede phase 1, which deletes them.
                const carryOver = new Map<string, QuantVec>();
                const wantCarryOver = opts.embed && this.embedder.loaded;
                if (wantCarryOver) await this.harvestCarryOverInto(carryOver, deletedPaths);

                // Change-set for the incremental cache path. removedIds means "rows the CACHES must drop", not "rows
                // gone from IDB": the chunk diff's reindex-row ids keep their IDB rows and also appear in `adds`.
                const removedIds: string[] = [];
                const adds: DeltaAdd[] = [];
                // Chunk bodies captured BEFORE deleteFile, so applyDelta's removeExact can rebuild each removed doc.
                // Skipped when the caches are cold: that pass does a full rebuild anyway.
                const removedBodies = new Map<string, string>();
                const wantRemovalBodies = !!(this.frameCache && this.bm25Cache);
                // Id-stable chunks whose non-BM25 metadata drifted (line numbers, dates). IDB is already updated;
                // applyDelta swaps the frame rows.
                const metaPatches: Array<{ id: string; meta: ChunkMeta }> = [];
                // Phase 1: structural drops.
                let deletedChunks = 0;
                for (const path of deletedPaths) {
                    if (wantRemovalBodies) await this.captureRemovalBodies(path, removedBodies);
                    const ids = await this.store.deleteFile(path);
                    deletedChunks += ids.length;
                    removedIds.push(...ids);
                }

                // Phase 2: embed dirty files. Re-classify under the mutex: a path queued during a full reindex was
                // judged against a missing record (iCloud re-stamps mtimes on every foreground) and may be clean now.
                const indexable: string[] = [];
                for (const p of dirtyPaths) {
                    if (!this.shouldIndex(p)) continue;
                    const f = this.app.vault.getAbstractFileByPath(p);
                    if (!(f instanceof TFile)) continue;
                    let decision: 'dirty' | 'clean' = 'dirty';
                    try { decision = await this.classifyLiveFile(f, await this.store.getFileRecord(p)); }
                    catch { /* unreadable → let the embed path decide, as before */ }
                    if (decision === 'dirty') indexable.push(p);
                }
                let embedded: IndexCompleteEntry | null = null;
                let deferredEmbed = 0;
                let sidecarHydrated = 0;
                let carriedOver = 0;
                let engineUnwound = 0;
                // Paths committed this burst; computed after the embed block for drainCatchUp.
                let committedPaths: string[] = [];
                // Model-drift guard: if the loaded model or weights differ from what built the index (identity.ts
                // deltaMustWait), embedding now would mix vector spaces in one index. Defer instead: old versions
                // stay searchable and the files stay dirty until a full reindex.
                const modelDrift = opts.embed && this.embedder.loaded
                    && deltaMustWait(await this.store.getMeta(), {
                        modelId: this.embedder.modelId,
                        revision: pluginIdentity().revision,
                        chunking: pluginIdentity().chunking,
                        hasContentId: ACTIVE_MODEL_SPEC.weightsId != null,
                    }, storeWasEmpty);
                if (opts.embed && !modelDrift && indexable.length > 0) {
                    const allDirty = indexable
                        .map(p => this.app.vault.getAbstractFileByPath(p))
                        .filter((f): f is TFile => f instanceof TFile);
                    // Most recent first, notes a Pause aborted last (ReindexJob.deferred), then the maxFiles
                    // cut. Files past the cut stay dirty for a later burst, and their old chunks stay
                    // searchable.
                    allDirty.sort(embedOrder(this.reindexJob?.deferred));
                    const toEmbed = opts.maxFiles !== undefined ? allDirty.slice(0, opts.maxFiles) : allDirty;
                    // Only deleted paths (moves) are harvested for carry-over: a same-path edit reuses vectors through the
                    // engine's diff. Never pre-delete a dirty file's rows; the diff, carryOverHydrate and dedupViaSidecar
                    // each delete stale rows per file, so old chunks stay searchable until replaced.
                    const carried: SidecarPending[] = [];
                    const afterCarry = await this.carryOverHydrate(toEmbed, carryOver, carried);
                    // The reused vectors sit under NEW ids (chunk ids are path-salted), so
                    // the sidecar needs them too. Packaged here, not with the engine's job:
                    // a pure move embeds nothing, and a later throw must not lose them.
                    if (this.coord.sidecarOn() && carried.length > 0) {
                        const m = await this.store.getMeta();
                        sidecarJob = {
                            pending: carried, mode: 'incremental', bgMean: m.bgMean, bgStd: m.bgStd,
                            identity: pluginIdentity(), reindexJob: this.reindexJob,
                        };
                    }
                    carriedOver = toEmbed.length - afterCarry.length;
                    // Hydrate files a peer already embedded instead of re-embedding. Takes the removal sinks to drop and
                    // report rows the hydrated chunk set no longer references.
                    const remaining = await this.dedupViaSidecar(afterCarry, adds, removedIds, removedBodies, metaPatches);
                    sidecarHydrated = afterCarry.length - remaining.length;
                    remaining.sort(embedOrder(this.reindexJob?.deferred));
                    if (remaining.length > 0) {
                        const overallStart = performance.now();
                        const memBefore = await snapshotMemory();
                        // The slice above already enforced maxFiles.
                        const engineOut = await this.embedAndCommitFiles(remaining, 'incremental', opts.onProgress, overallStart, memBefore,
                            // storeWasEmpty is the pass-start snapshot, not a count() after hydration.
                            {
                                budgetMs: opts.budgetMs, shouldContinue: opts.shouldContinue, isPaused: opts.isPaused, addsSink: adds, storeWasEmpty,
                                removedSink: removedIds, removedBodiesSink: removedBodies, metaPatchSink: metaPatches,
                            });
                        embedded = engineOut.entry;
                        // One flush for both. The engine may have advanced the reindex job,
                        // so a carried-only job picks up the current one.
                        if (engineOut.sidecarJob) {
                            sidecarJob = { ...engineOut.sidecarJob, pending: [...carried, ...engineOut.sidecarJob.pending] };
                        } else if (sidecarJob) {
                            sidecarJob = { ...sidecarJob as SidecarFlushJob, reindexJob: this.reindexJob };
                        }
                        engineUnwound = engineOut.quarantineUnwound;
                    }
                    // Paths now clean, so the drain advances by real progress: carried over, hydrated, or committed by the
                    // engine. Never use a prefix of `remaining`: empty or skipped files commit nothing, and dropping
                    // them from the work-list would make the outer sweep re-find them forever.
                    const afterCarrySet = new Set(afterCarry.map(f => f.path));
                    const remainingSet = new Set(remaining.map(f => f.path));
                    committedPaths = [
                        ...toEmbed.filter(f => !afterCarrySet.has(f.path)).map(f => f.path),   // carried over
                        ...afterCarry.filter(f => !remainingSet.has(f.path)).map(f => f.path), // sidecar-hydrated
                        ...(embedded?.committedFilePaths ?? []),                              // embedded and committed
                    ];
                } else {
                    deferredEmbed = indexable.length;
                }

                // Every store mutation must reach the in-memory caches: patch them in place under this mutex, or
                // invalidate for a full rebuild when the patch can't safely apply.
                const mutated = deletedChunks > 0 || deletedPaths.length > 0 || embedded || sidecarHydrated > 0 || carriedOver > 0;
                if (mutated) {
                    // Carry-over commits and a mass-failure unwind both bypass the change-set, so rebuild from IDB.
                    const skippedBecause = carriedOver > 0 ? 'carry-over'
                        : engineUnwound > 0 ? 'quarantine-unwind' : undefined;
                    let applyDeltaMs: number | undefined;
                    this.lastDeltaFallbackReason = null;
                    if (!skippedBecause) {
                        const applyStart = performance.now();
                        appliedIncrementally = await this.applyDelta(adds, removedIds, removedBodies, metaPatches);
                        applyDeltaMs = performance.now() - applyStart;
                    }
                    if (!appliedIncrementally) this.invalidateBm25Cache();
                    deltaTelemetry = {
                        appliedIncrementally,
                        ...(skippedBecause ? { skippedBecause } : {}),
                        ...(!skippedBecause && !appliedIncrementally && this.lastDeltaFallbackReason
                            ? { fallbackReason: this.lastDeltaFallbackReason } : {}),
                        removed: removedIds.length,
                        added: adds.length,
                        metaPatches: metaPatches.length,
                        ...(applyDeltaMs !== undefined ? { applyDeltaMs: parseFloat(applyDeltaMs.toFixed(2)) } : {}),
                        mutexHoldMs: 0,   // stamped in the finally, for the whole hold
                    };
                }
                // Stamp only when the corpus changed. Rewriting identical meta on every no-op delta is pure write
                // amplification, and bm25StampMatches tolerates a drifted lastIndexedAt.
                if (mutated) {
                    const prevMeta = await this.store.getMeta();
                    // Only a cold first build claims the live identity here; the engine usually stamped it already, except
                    // when every file was hydrated or carried over. A non-empty store keeps its identity: a legacy index
                    // must stay stale so the gate rebuilds it.
                    const live = shouldStampLiveIdentity('incremental', storeWasEmpty) ? pluginIdentity() : null;
                    await this.store.setMeta({
                        // modelId and dim travel as a pair (identity.ts carriedModelFields).
                        ...carriedModelFields(prevMeta, live),
                        lastIndexedAt: new Date().toISOString(),
                        schemaVersion: META_SCHEMA_VERSION,
                        // Only a full or cold pass refits the background (dense-stats.ts).
                        chunkerVersion: live ? live.chunkerVersion : prevMeta.chunkerVersion,
                        analyzerVersion: live ? live.analyzerVersion : prevMeta.analyzerVersion,
                        revision: live ? live.revision : prevMeta.revision,
                        chunking: live ? live.chunking : prevMeta.chunking,
                        bgMean: prevMeta.bgMean,
                        bgStd: prevMeta.bgStd,
                    });
                }
                // deferredEmbed > 0 means the WHOLE embed phase was skipped (cold model or drift); the drain loop
                // reads it as "no forward progress". Budget deferral shows up as remaining dirty files instead.
                return { deletedPaths: deletedPaths.length, deletedChunks, embedded, deferredEmbed, sidecarHydrated, carriedOver, committedPaths };
            } finally {
                if (deltaTelemetry) deltaTelemetry.mutexHoldMs = parseFloat((performance.now() - mutexStart).toFixed(2));
                release();
                this.coord.currentDelta = null;
            }
        }).finally(() =>
            // After the mutex releases, but before reindexDelta settles. flushSidecarAfterPass never rejects, so
            // it can't mask the critical section's error.
            this.flushSidecarAfterPass(sidecarJob));
        // Fire-and-forget, off the mutex. The local copy restores TS narrowing lost to the closure assignment.
        const patchOutcome: Omit<DeltaApplyEntry, 'type' | 'timestamp'> | null = deltaTelemetry;
        if (patchOutcome !== null) {
            const entry: DeltaApplyEntry = Object.assign(
                { type: 'delta-apply' as const, timestamp: new Date().toISOString() }, patchOutcome);
            void this.logger.append(entry).catch(() => {});
        }
        // Rebuild now, off the mutex, rather than on the next search.
        if (!appliedIncrementally
            && (result.deletedChunks > 0 || result.deletedPaths > 0 || result.embedded || result.sidecarHydrated > 0 || result.carriedOver > 0)) {
            void this.warmCaches('delta');
        } else if (appliedIncrementally) {
            // The patch kept the caches warm; re-persist (throttled) so the next cold start loads a fresh blob.
            // Past the ghost-dirt threshold a rebuild runs instead and persists itself.
            if (!this.reconcileGhostDirt()) this.maybePersistResidentBm25();
        }
        return result;
    }

    // Ghost-dirt valve. Ghost guards leave a few tombstoned postings, which searches clean as they walk
    // them, so small dirt is left alone. Never call MiniSearch's vacuum(): it holds a live tree iterator
    // across timer yields, a concurrent commit or search can invalidate it, and a REJECTED vacuum never
    // resets _currentVacuum, wedging every later vacuum on that instance. Past the threshold, invalidate
    // and rebuild. Returns true when a rebuild was started (it persists itself).
    private static readonly GHOST_DIRT_REFIT_THRESHOLD = 64;
    private reconcileGhostDirt(): boolean {
        const bm = this.bm25Cache;
        if (!bm) return false;
        const dirt = bm.dirtCount;
        if (dirt === 0) return false;
        this.forensics?.beat('ghost-dirt', { dirt, refit: dirt >= SearchOrchestrator.GHOST_DIRT_REFIT_THRESHOLD });
        if (dirt < SearchOrchestrator.GHOST_DIRT_REFIT_THRESHOLD) return false;
        this.invalidateBm25Cache();
        void this.warmCaches('ghost-dirt');
        return true;
    }

    // Must run BEFORE deleteFile(). Ids are content hashes, so a captured body matches what add() indexed.
    // A read failure leaves the body missing, and applyDelta then declines into a full rebuild.
    private async captureRemovalBodies(path: string, sink: Map<string, string>): Promise<void> {
        try {
            const rec = await this.store.getFileRecord(path);
            if (!rec || rec.chunk_ids.length === 0) return;
            for (const [id, body] of await this.store.getBodiesMap(rec.chunk_ids)) sink.set(id, body);
        } catch { /* handled at applyDelta as 'removal-body-missing' */ }
    }

    // Chunk-diff plan for one dirty file; null = no stored record, embed everything. Stale rows are
    // deleted (bodies captured first) and each id-stable chunk is one of:
    //   untouched   - identical ChunkMeta.
    //   meta-patch  - only non-BM25 metadata drifted (line numbers, dates): IDB meta refreshed here,
    //                 frame row swapped by applyDelta.
    //   reindex-row - BM25-indexed metadata drifted (e.g. an inline #tag elsewhere in the note): the row
    //                 is removed and re-added with its STORED vector.
    // Vector reuse requires comparing embedInput old vs new, NOT equal ids: the embedded suffix reads
    // metadata the id hash covers only lossily (a property KEY rename changes the embed text, not the id).
    // Read failures throw; the caller falls back to a wholesale delete and re-embed.
    private async diffFileAgainstStore(
        path: string,
        fileChunks: Chunk[],
        budget: { addsSink?: DeltaAdd[]; removedSink: string[]; removedBodiesSink: Map<string, string>; metaPatchSink: Array<{ id: string; meta: ChunkMeta }> },
    ): Promise<{ keepIds: Set<string>; embedIds: Set<string> } | null> {
        const rec = await this.store.getFileRecord(path);
        if (!rec || rec.chunk_ids.length === 0) return null;
        const newIds = new Set(fileChunks.map(c => c.chunk_id));
        const staleIds = rec.chunk_ids.filter(id => !newIds.has(id));
        const oldIdSet = new Set(rec.chunk_ids);
        // The sink gets ids after the IDB delete, so it only holds applied rows.
        if (staleIds.length > 0) {
            for (const [id, body] of await this.store.getBodiesMap(staleIds)) budget.removedBodiesSink.set(id, body);
            await this.store.deleteChunksByIds(staleIds);
            budget.removedSink.push(...staleIds);
        }
        const keepIds = new Set<string>();
        const embedIds = new Set<string>();
        const stable: Chunk[] = [];
        for (const c of fileChunks) {
            if (oldIdSet.has(c.chunk_id)) stable.push(c);
            else embedIds.add(c.chunk_id);
        }
        if (stable.length > 0) {
            const oldMetas = await this.store.getChunkMetasByIds(stable.map(c => c.chunk_id));
            const metaPuts: ChunkMeta[] = [];
            // Collect reindex rows so their vectors are read in ONE transaction: a whole-note tag edit puts nearly
            // every chunk here, inside the write mutex.
            const reindexRows: Chunk[] = [];
            for (const c of stable) {
                const old = oldMetas.get(c.chunk_id);
                if (!old) { embedIds.add(c.chunk_id); continue; }   // meta row missing (torn IDB): re-embed heals
                // Equal ids guarantee equal bodies, so stored meta + this body reproduces the old embed text.
                if (embedInput({ ...old, content: c.content ?? '' }) !== embedInput(c)) {
                    embedIds.add(c.chunk_id);
                    continue;
                }
                const next = stripContent(c);
                if (chunkMetaEqual(old, next)) { keepIds.add(c.chunk_id); continue; }
                if (MultiFieldBM25.docFieldsEqual(old, next)) {
                    metaPuts.push(next);
                    budget.metaPatchSink.push({ id: c.chunk_id, meta: next });
                    keepIds.add(c.chunk_id);
                } else {
                    reindexRows.push(c);
                }
            }
            if (reindexRows.length > 0) {
                const tiers = await this.store.getTiersByIds(reindexRows.map(c => c.chunk_id));
                for (let i = 0; i < reindexRows.length; i++) {
                    const c = reindexRows[i];
                    const tier = tiers[i];
                    if (!tier) { embedIds.add(c.chunk_id); continue; }   // vector row missing: re-embed heals
                    // removeExact rebuilds the removed doc from the OLD meta (the frame row) and this body.
                    metaPuts.push(stripContent(c));
                    budget.removedBodiesSink.set(c.chunk_id, c.content ?? '');
                    budget.removedSink.push(c.chunk_id);
                    budget.addsSink?.push({ chunk: c, q: tier.q, bin: tier.sign });
                    keepIds.add(c.chunk_id);
                }
            }
            if (metaPuts.length > 0) await this.store.putChunkMetas(metaPuts);
        }
        return { keepIds, embedIds };
    }

    // Patch the live BM25 index and resident frame in place from a delta's change-set. false = the caller
    // must invalidate and rebuild. Every "can't safely apply" case returns false: slow, never wrong.
    //
    // MUST run inside reindexDelta's critical section: a search waits on currentDelta in ensureFrame, so
    // it sees the old caches or the fully patched ones, never a mix.
    private async applyDelta(
        adds: DeltaAdd[],
        removedIds: string[],
        removedBodies: ReadonlyMap<string, string>,
        metaPatches: ReadonlyArray<{ id: string; meta: ChunkMeta }> = [],
    ): Promise<boolean> {
        const frame = this.frameCache;
        const bm = this.bm25Cache;
        if (!frame || !bm) return this.deltaFallback('cold caches');
        if (frame.generation !== this.coord.generation
            || this.bm25CacheGeneration !== this.coord.generation) return this.deltaFallback('stale cache generation');
        // An index-shape change alters the BM25 field set.
        if (this.bm25CacheProps !== this.settings.searchableProperties
            || this.bm25CacheHeadings !== (this.settings.headingsField || this.settings.boostedBm25)) {
            return this.deltaFallback('index-shape settings changed');
        }
        // Dim guard: a vector whose dim differs from the resident block means a model change.
        if (frame.residentInt8 && adds.some(a => a.q.q.length !== frame.embDim)) {
            return this.deltaFallback('embedding dim mismatch');
        }

        // Resolve every removal's doc BEFORE mutating, so a missing body declines with the caches untouched.
        // Ids with no live row are already gone.
        const removals: Array<{ row: number; meta: ChunkMeta; body: string }> = [];
        for (const id of removedIds) {
            const row = bm.rowOf(id);
            if (row === undefined) continue;
            const body = removedBodies.get(id);
            if (body === undefined) return this.deltaFallback('removal-body-missing');
            removals.push({ row, meta: frame.orderedChunks[row], body });
        }

        // Removes first, then adds, so a re-commit of the same content-hash id never collides with a live
        // row. removeExact() drops ids from idToIdx, hence the rows captured above. A throw leaves the
        // patch half-applied, so catch it and decline into a rebuild; an escaped throw would crash-loop.
        // `fresh` = the adds left after the duplicate filter, declared here for the success log.
        let fresh: DeltaAdd[] = [];
        // Whether an alias-bearing note was touched; if not, the synonym dictionary can't have changed. Checked
        // on removes and adds, so an alias edit trips it from either side.
        let aliasDictDirty = false;
        // Note paths touched. Piped links live in body text, invisible in chunk metadata, so any touched note
        // re-mines its link pairs at the commit below.
        const touchedPaths = new Set<string>();
        try {
            const removeRows: number[] = [];
            for (const r of removals) {
                removeRows.push(r.row);
                if (chunkDeclaresAlias(r.meta)) aliasDictDirty = true;
                if (r.meta.note_path) touchedPaths.add(r.meta.note_path);
                // 'mismatch' means the doc could not be rebuilt as indexed. It is then half-removed, so the whole patch
                // is suspect.
                if (bm.removeExact(r.meta, r.body) === 'mismatch') return this.deltaFallback('removal-mismatch');
            }
            tombstoneFrameRows(frame, removeRows);
            // Drop adds already live or repeated in the batch (see freshDeltaAdds). After the removes, so edit
            // re-commits survive. The SAME list feeds bm.add and appendFrameRows, keeping the rows aligned.
            fresh = freshDeltaAdds(adds, id => bm.rowOf(id) !== undefined);
            if (!aliasDictDirty) aliasDictDirty = fresh.some(a => chunkDeclaresAlias(a.chunk));
            for (const a of fresh) {
                if (a.chunk.note_path) touchedPaths.add(a.chunk.note_path);
            }
            for (const a of fresh) bm.add(a.chunk, a.chunk.content ?? '');
            appendFrameRows(frame, fresh);
            // Meta patches: same id, row and vector, so only the frame row is swapped. A missing row means the
            // frame diverged; decline.
            for (const p of metaPatches) {
                const row = bm.rowOf(p.id);
                if (row === undefined) return this.deltaFallback('meta-patch-row-missing');
                frame.orderedChunks[row] = p.meta;
            }
        } catch (e) {
            // Mobile has no devtools, so write to the device log too.
            console.error('[seek] applyDelta threw mid-patch — dropping to full rebuild', e);
            void this.logger.appendError('applyDelta-patch', e).catch(() => {});
            return this.deltaFallback('exception during patch');
        }

        // Verify the row spaces still line up after the patch.
        if (!frameBm25Coherent(frame, bm)) {
            console.error('[seek] applyDelta produced an incoherent frame/BM25 row space');
            return this.deltaFallback('row-space drift');
        }

        // Too many tombstones: rebuild densely.
        const n = frame.orderedChunks.length;
        if (n > 0 && frame.tombstoneCount / n >= COMPACTION_TOMBSTONE_FRACTION) {
            return this.deltaFallback('compaction due', { tombstones: frame.tombstoneCount, rows: n });
        }

        // Bump the generation, then re-stamp the patched caches so the next search uses them.
        this.coord.bumpGeneration();
        frame.generation = this.coord.generation;
        this.stampBm25Cache(bm.size);
        // The synonym dictionary derives only from alias-bearing notes, so other edits skip the rebuild. Built
        // over live rows only. Its document-frequency guard goes slightly stale between alias edits.
        if (this.settings.synonymExpansion && aliasDictDirty) {
            const liveChunks = frame.tombstoneCount === 0
                ? frame.orderedChunks
                : frame.orderedChunks.filter((_, i) => frame.validRows[i]);
            this.synonymCache = buildSynonymMap(liveChunks, t => bm.termDocFraction(t));
        }
        // Re-mine exactly the touched paths. A deleted, excluded or link-free note yields no entry and must
        // drop its stale pairs, since a stale pair is a wrong match. stampBm25Cache nulled phraseCache, so
        // ensureBm25 rebuilds it. A cold linkPairCache has nothing to patch.
        if (this.linkPairCache && touchedPaths.size > 0) {
            const mined = mineLinkPairsForPaths(this.app, p => shouldIndexPath(this.app, this.settings, p), touchedPaths);
            for (const p of touchedPaths) {
                const pairs = mined.get(p);
                if (pairs) this.linkPairCache.set(p, pairs);
                else this.linkPairCache.delete(p);
            }
        }
        // The caller re-persists the patched index after the mutex (maybePersistResidentBm25). Surface absorbed
        // duplicates: they signal a hydrate/cache divergence.
        const filtered = adds.length - fresh.length;
        if (filtered > 0) console.warn(`[seek] applyDelta absorbed ${filtered} already-live/in-batch duplicate add(s) — hydrate/cache divergence`);
        return true;
    }

    // Log why the incremental path declined and tell the caller to rebuild fully. `reason` must be a
    // STABLE slug, since it keys deltaFallbackCounts; per-call values go in `detail`.
    // lastDeltaFallbackReason is the latest slug, for the delta-apply entry.
    private lastDeltaFallbackReason: string | null = null;
    private deltaFallback(reason: string, detail?: Record<string, unknown>): false {
        this.lastDeltaFallbackReason = reason;
        const n = (this.deltaFallbackCounts.get(reason) ?? 0) + 1;
        this.deltaFallbackCounts.set(reason, n);
        // Consoles are invisible on mobile; the beat is the field-observable channel.
        console.info(`[seek] applyDelta fallback: ${reason} — full cache rebuild (×${n} this session)`
            + (detail ? ` ${JSON.stringify(detail)}` : ''));
        this.forensics?.beat('delta-fallback', { reason, sessionCount: n, ...detail });
        return false;
    }

    // Drift handler for the QUERY path (applyDelta returns false instead): drops the caches and re-warms,
    // so a silent row-space mis-join becomes a visible rebuild.
    private coherenceDriftCount = 0;          // log only
    private lastCoherenceWarmAt = -Infinity;  // performance.now() of the last drift re-warm
    // Injected by the plugin, which owns the recovery scheduler (runDriftRecovery) and indexHealth.
    private onPersistentDrift?: () => void;
    setPersistentDriftHandler(fn: () => void): void {
        this.onPersistentDrift = fn;
    }
    private onCoherenceDrift(where: string): void {
        this.coherenceDriftCount++;
        const now = performance.now();
        const { warm } = coherenceDriftDecision(now, this.lastCoherenceWarmAt, COHERENCE_DRIFT_COOLDOWN_MS);
        // Always drop the suspect caches: a mismatched frame/BM25 must never serve. Only the re-warm is
        // rate-limited.
        this.invalidateBm25Cache();
        if (!warm) {
            // Tripped again inside the cooldown means a persistent mis-join, and rebuilding inline would thrash
            // (fatal on mobile). The next search rebuilds lazily.
            console.error(`[seek] frame/BM25 drift at ${where} re-tripped within ${COHERENCE_DRIFT_COOLDOWN_MS / 1000}s (trip #${this.coherenceDriftCount}) — escalating to embed-free recovery`);
            // The plugin's bounded recovery ladder. It suppresses repeats per generation, so calling it on every
            // trip is cheap.
            this.onPersistentDrift?.();
            return;
        }
        this.lastCoherenceWarmAt = now;
        console.error(`[seek] frame/BM25 row-space drift detected at ${where} — dropping caches for a full rebuild (trip #${this.coherenceDriftCount})`);
        void this.warmCaches('coherence-drift');
    }

    // Rebuild the IDB index from the sidecar without re-embedding (iOS eviction, fresh device). Under the
    // write mutex. Re-chunks the live vault to reproduce ids and writes only what IDB lacks, so it is
    // idempotent. null = sidecar off.
    async hydrateSidecar(): Promise<HydrateResult | null> {
        if (!this.coord.sidecarOn()) return null;
        // Read outside the mutex: a race only costs the identity stamp below.
        const wasEmpty = (await this.store.count()).chunks === 0;
        const result = await this.coord.runExclusive(() =>
            hydrateFromSidecar(this.hydrateDeps(existing => this.reChunkLive(existing))),
        );
        this._peerAhead = result.peerAhead; // refresh the "newer index exists" signal
        // Hydrated onto an EMPTY index, every chunk came from a producer at the current identity, so stamp it.
        // Unstamped, a hydrate-only device would fail the boot identity gate and rebuild or wait for a
        // desktop. Never stamp a non-empty index: it may hold stale orphans the gate has to see.
        if (wasEmpty && result && result.hydrated > 0) {
            const id = pluginIdentity();
            const m = await this.store.getMeta();
            await this.store.setMeta({ ...m, modelId: m.modelId ?? MODEL_ID, chunkerVersion: id.chunkerVersion, analyzerVersion: id.analyzerVersion, revision: id.revision, chunking: id.chunking });
        }
        // Inherit display calibration only when this device has none; a local full reindex's stats describe
        // this index better.
        if (result && result.bgMean != null && result.bgStd != null) {
            const m = await this.store.getMeta();
            if (m.bgMean == null) {
                await this.store.setMeta({ ...m, bgMean: result.bgMean, bgStd: result.bgStd });
                this.bgStatsGen = -1;
            }
        }
        if (result && result.hydrated > 0) {
            this.invalidateBm25Cache();
            void this.warmCaches('hydrate');
            this.warnedStranded = false; // populated again: re-arm the empty-index warning
        } else if (result) {
            // Restored nothing; if the index is also empty, searches would silently return no results.
            await this.warnIfIndexStranded(result);
        }
        return result;
    }

    // Nuke this device's IDB, then hydrate it from the synced sidecar. Loads the tokenizer only, so it is
    // the mobile-safe alternative to a full reindex. Clears stale chunks, since reChunkLive reproduces
    // only the current chunker's ids; local-only chunks return from this device's own shard or catch-up.
    //
    // SAFETY: refuses to nuke unless a compatible complete producer is present, or a sidecar that has not
    // synced yet would leave the index empty.
    async rebuildFromSidecar(): Promise<HydrateResult | null> {
        if (!this.coord.sidecarOn()) return null;
        const expect = expectationFor();
        // Same freshness filter as the hydrate (reindex-job.ts rule 2); otherwise a peer that predates our
        // rebuild would be skipped AFTER the nuke, leaving the index empty. completeOnly: a producer
        // mid-rebuild may hold only a few percent of the vault.
        const producers = await rankAcceptedProducers(this.app.vault.adapter, this.coord.dir!, expect, {
            completeOnly: true,
            accept: meta => producerFreshForJob(meta, this.reindexJob, this.logger.deviceId),
        });
        if (producers.length === 0) {
            // Do NOT nuke. acceptedProducers:0 tells the caller the sidecar hasn't synced yet.
            return { scanned: 0, needed: 0, hydrated: 0, skippedPartialNotes: 0, refusedProducers: 0, acceptedProducers: 0, peerAhead: false, hydratedNotePaths: [] };
        }
        // Under the write mutex, so nothing races the close/delete/open window. MODEL_ID, NOT
        // embedder.modelId, which is '' on a cold mobile embedder.
        await this.coord.runExclusive(async () => {
            this.store.close();
            await nukeDatabase(this.store.dbName);
            await this.store.open();
            const id = pluginIdentity();
            await this.store.setMeta({ embeddingDim: EMBEDDING_DIM, lastIndexedAt: null, schemaVersion: META_SCHEMA_VERSION, modelId: MODEL_ID, chunkerVersion: id.chunkerVersion, analyzerVersion: id.analyzerVersion, revision: id.revision, chunking: id.chunking });
            // The nuke dropped the job row. Restore it, or a paused rebuild would un-pause at the next reload.
            if (this.reindexJob) await this.setReindexJob(this.reindexJob);
        });
        // hydrateSidecar takes its own mutex; the empty store forces a full reconcile.
        this.invalidateBm25Cache();
        return this.hydrateSidecar();
    }

    // Corpus background from the stored int8 vectors; the drift from fp32 is below display tolerance.
    private async bgStatsFromStore(): Promise<{ mean: number; std: number } | null> {
        const { vecs } = await this.store.listAllEmbeddings();
        const bgSum = new Float64Array(EMBEDDING_DIM);
        let bgN = 0;
        const reservoir = new VecReservoir(BG_RESERVOIR);
        for (const qv of vecs) {
            const v = dequantizeInt8(qv.q, qv.s);
            bgN++;
            for (let d = 0; d < v.length; d++) bgSum[d] += v[d];
            reservoir.add(v);
        }
        return denseBgStats(bgSum, bgN, reservoir.sample);
    }

    // ── Cross-device reindex job (reindex-job.ts) ──
    getReindexJob(): ReindexJob | null { return this.reindexJob; }

    private async setReindexJob(job: ReindexJob | null): Promise<void> {
        this.reindexJob = job;
        try {
            await this.store.setReindexJob(job);
        } catch (e) {
            await this.logger.appendError('reindex-job-persist', e).catch(() => {});
        }
    }

    // Boot: restore the job from IDB. One still 'running' was cut off mid-pass, so it returns 'paused' and
    // the user resumes it.
    async loadReindexJob(): Promise<ReindexJob | null> {
        let job: ReindexJob | undefined;
        try {
            job = parseReindexJob(await this.store.getReindexJob());
        } catch {
            job = undefined;
        }
        if (!job) { this.reindexJob = null; return null; }
        if (job.state === 'running') {
            job = { ...job, state: 'paused' };
            await this.setReindexJob(job);
            await this.publishOwnJobMeta();
        } else {
            this.reindexJob = job;
        }
        return job;
    }

    // Rewrite this device's sidecar meta for the current job (or none), keeping the other fields. Chained
    // behind in-flight flushes so it can't interleave a pass's meta write. Best-effort.
    private publishOwnJobMeta(extra: Partial<SidecarMeta> = {}, opts: { fresh?: boolean } = {}): Promise<void> {
        if (!this.coord.sidecarOn()) return Promise.resolve();
        const run = this.sidecarFlushChain.then(async () => {
            if (this.disposed || !this.coord.sidecarOn()) return;
            const adapter = this.app.vault.adapter;
            const dir = this.coord.dir!;
            const id = pluginIdentity();
            await ensureDir(adapter, dir);
            // fresh: the sidecar was just cleared for a rebuild, and the meta clearDevice kept (for its seqFloor)
            // describes the old vectors. Spreading it would advertise the job under the old identity, and peers
            // on this build would refuse to join.
            const prior = opts.fresh ? null : await readDeviceMeta(adapter, dir, this.logger.deviceId);
            const base: SidecarMeta = prior ?? {
                ...expectationFor(id),
                format: id.sidecarFormat,
                deviceId: this.logger.deviceId,
                lastFullReindex: null,
            };
            const next: SidecarMeta = { ...base, ...extra };
            if (this.reindexJob) {
                next.reindexJob = this.reindexJob;
                next.lastFullReindex = null;
            } else {
                delete next.reindexJob;
            }
            await writeDeviceMeta(adapter, dir, next);
        }).catch(e => this.logger.appendError('reindex-job-publish', e).catch(() => {}));
        this.sidecarFlushChain = run;
        return run;
    }

    // Pause during a resume / join drain: the job stays, resumable here or on a peer.
    async markReindexJobPaused(): Promise<void> {
        if (!this.reindexJob || this.reindexJob.state === 'paused') return;
        await this.setReindexJob({ ...this.reindexJob, state: 'paused' });
        await this.publishOwnJobMeta();
    }

    // Resume (owner or joiner): advertise the job as running again.
    async markReindexJobRunning(): Promise<void> {
        if (!this.reindexJob || this.reindexJob.state === 'running') return;
        await this.setReindexJob({ ...this.reindexJob, state: 'running' });
        await this.publishOwnJobMeta();
    }

    // The remainder drained, so do what a completed full pass does: recompute calibration over the WHOLE
    // index, stamp lastFullReindex, drop the job, publish the BM25 blob.
    //
    // Returns false and keeps the job when the sidecar can't be completed: peers read a sidecar without a
    // job as a whole index and may replace theirs with it.
    async finishReindexJob(): Promise<boolean> {
        if (!this.reindexJob) return false;
        if (!(await this.backfillJobSidecar(this.reindexJob))) return false;
        const bg = await this.coord.runExclusive(async () => {
            const stats = await this.bgStatsFromStore();
            const m = await this.store.getMeta();
            await this.store.setMeta({
                ...m,
                lastIndexedAt: new Date().toISOString(),
                bgMean: stats?.mean ?? m.bgMean,
                bgStd: stats?.std ?? m.bgStd,
            });
            return stats;
        });
        await this.setReindexJob(null);
        await this.publishOwnJobMeta({
            lastFullReindex: new Date().toISOString(),
            ...(bg ? { bgMean: bg.mean, bgStd: bg.std } : {}),
        });
        this.bgStatsGen = -1;
        this.invalidateBm25Cache();
        void this.warmCaches('full-reindex');   // also publishes the now-complete BM25 blob
        return true;
    }

    // Publish every indexed chunk no participant's sidecar holds. A full pass keeps its sidecar records in
    // memory until it ends, so one cut off by a quit leaves its committed notes in IDB only.
    private async backfillJobSidecar(job: ReindexJob): Promise<boolean> {
        if (!this.coord.sidecarOn()) return true;
        return (await this.publishMissing(job, 'reindex-job-backfill')) !== null;
    }

    // Publish chunks IDB holds but no accepted sidecar does: older builds never published moved notes, and a
    // failed flush leaves the same gap. Only for a device whose own sidecar is a finished full index; any
    // other is expected to be partial. Returns the chunks published, or null if it could not run or finish.
    async backfillOwnSidecar(): Promise<number | null> {
        if (!this.coord.sidecarOn() || this.reindexJob) return null;
        const own = await readDeviceMeta(this.app.vault.adapter, this.coord.dir!, this.logger.deviceId);
        if (!own || staleSidecarFormat(own) || own.reindexJob || !own.lastFullReindex) return 0;
        // Vectors from another model or chunker must not go out under this build's meta.
        if (!identityMatches(identityFromMeta(await this.store.getMeta()), pluginIdentity())) return 0;
        return this.publishMissing(null, 'sidecar-backfill');
    }

    private publishMissing(job: ReindexJob | null, errorKey: string): Promise<number | null> {
        const run = this.sidecarFlushChain.then(async () => {
            if (this.disposed) return null;
            if (!this.coord.sidecarOn()) return 0;
            const adapter = this.app.vault.adapter;
            const dir = this.coord.dir!;
            const devs = await rankAcceptedProducers(adapter, dir, expectationFor(), {
                accept: meta => producerFreshForJob(meta, job, this.logger.deviceId),
            });
            const published = (await scanJsonl(adapter, devs.map(d => jsonlPathFor(dir, d)))).map;
            const missing: Array<{ id: string; mtime: number }> = [];
            for (const f of await this.store.listFileRecords()) {
                for (const id of f.chunk_ids) if (!published.has(id)) missing.push({ id, mtime: f.mtimeMs });
            }
            let sent = 0;
            for (let i = 0; i < missing.length; i += SIDECAR_BACKFILL_PAGE) {
                if (this.disposed) return null;
                const page = missing.slice(i, i + SIDECAR_BACKFILL_PAGE);
                const vecs = await this.store.getQuantByIds(page.map(m => m.id));
                const rows = page.flatMap((m, k) => {
                    const v = vecs[k];
                    return v && v.s > 0 ? [{ id: m.id, tiers: v, mtime: m.mtime }] : [];
                });
                await bulkAppend(adapter, dir, this.logger.deviceId, rows);
                sent += rows.length;
            }
            return sent;
        }).catch(async e => {
            await this.logger.appendError(errorKey, e).catch(() => {});
            return null;
        });
        this.sidecarFlushChain = run.then(() => {});
        return run;
    }

    // A peer's rebuild this device could join, or null. Reads only producer metas. Version-incompatible
    // peers can't be joined: their chunk ids aren't reproducible here.
    async findJoinableJob(): Promise<{ job: ReindexJob; deviceId: string } | null> {
        if (!this.coord.sidecarOn()) return null;
        const adapter = this.app.vault.adapter;
        const dir = this.coord.dir!;
        const expect = expectationFor();
        const metas: SidecarMeta[] = [];
        let ownLastFull: string | null = null;
        for (const dev of await listSidecarDeviceIds(adapter, dir).catch(() => [] as string[])) {
            const meta = await readDeviceMeta(adapter, dir, dev);
            if (!meta) continue;
            if (dev === this.logger.deviceId) { ownLastFull = meta.lastFullReindex; continue; }
            if (metaAccepts(meta, expect)) metas.push(meta);
        }
        return pickJoinableJob(metas, this.logger.deviceId, this.reindexJob, ownLastFull);
    }

    // Join a peer's rebuild: drop this device's index and sidecar output, adopt the job, and hydrate what
    // the participants already embedded. The caller drains the remainder through catch-up, tagged with
    // the same job so the owner's resume hydrates it.
    async joinReindexJob(job: ReindexJob): Promise<HydrateResult | null> {
        await this.coord.runExclusive(async () => {
            this.store.close();
            await nukeDatabase(this.store.dbName);
            await this.store.open();
            // Stamp the live identity on the empty store, as rebuildFromSidecar does; an unstamped non-empty index
            // reads as legacy to the boot gate.
            const id = pluginIdentity();
            await this.store.setMeta({ embeddingDim: EMBEDDING_DIM, lastIndexedAt: null, schemaVersion: META_SCHEMA_VERSION, modelId: MODEL_ID, chunkerVersion: id.chunkerVersion, analyzerVersion: id.analyzerVersion, revision: id.revision, chunking: id.chunking });
            await this.setReindexJob({ ...job, done: 0, state: 'running' });
            if (this.coord.sidecarOn()) {
                try {
                    await clearDevice(this.app.vault.adapter, this.coord.dir!, this.logger.deviceId, { preserveSeqFloor: true });
                } catch (e) {
                    await this.logger.appendError('sidecar-clear', e);
                }
            }
        });
        this.unreadableQuarantine.clear();
        this.commitFailures.clear();
        this.invalidateBm25Cache();
        await this.publishOwnJobMeta({}, { fresh: true });
        const result = await this.hydrateSidecar();
        if (this.reindexJob && result) {
            await this.setReindexJob({ ...this.reindexJob, done: Math.min(this.reindexJob.total, result.hydratedNotePaths.length) });
        }
        return result;
    }

    // Can a peer's sidecar heal this version-stale index without embedding? Drives the "syncing" banner,
    // which has no reindex button, so it must not fire for a peer that can NEVER hydrate this build.
    // Reads only producer metas; the rule is peerHealPending (sidecar-meta.ts).
    async peerSidecarPresent(): Promise<boolean> {
        if (!this.coord.sidecarOn()) return false;
        const adapter = this.app.vault.adapter;
        const dir = this.coord.dir!;
        const peers: Array<{ deviceId: string; meta: SidecarMeta | null }> = [];
        for (const id of await listSidecarDeviceIds(adapter, dir)) {
            if (id === this.logger.deviceId) continue;
            const meta = await readDeviceMeta(adapter, dir, id);
            // The hydrate would skip a peer that predates our rebuild.
            if (meta && !producerFreshForJob(meta, this.reindexJob, this.logger.deviceId)) continue;
            // Nor does a paused rebuild count: nothing moves until someone resumes it.
            if (meta?.reindexJob?.state === 'paused') continue;
            peers.push({ deviceId: id, meta });
        }
        return peerHealPending(peers, this.logger.deviceId, expectationFor());
    }

    // Delete every chunk no file record references: orphans from a swapped record or a missed delete, which
    // would surface stale content. No embedding, so it is mobile-safe; batched under the write mutex and
    // abortable, so it never blocks a search for long. Version-bump orphans are the identity gate's job.
    async sweepOrphanChunks(opts: { shouldContinue?: () => boolean } = {}): Promise<{ removed: number; completed: boolean }> {
        // Snapshot ids and references TOGETHER under the write mutex. Hydrate flushes chunk batches before
        // their file records land, so an unlocked snapshot could delete just-hydrated chunks.
        const orphans = await this.coord.runExclusive(async () => {
            const allIds = await this.store.getAllChunkIds();
            const referenced = new Set<string>();
            for (const rec of await this.store.listFileRecords()) {
                for (const id of rec.chunk_ids) referenced.add(id);
            }
            return findOrphanChunkIds(allIds, referenced);
        });
        if (orphans.length === 0) return { removed: 0, completed: true };
        const BATCH = 500;
        let deleted = 0;
        let completed = true;
        for (let i = 0; i < orphans.length; i += BATCH) {
            if (opts.shouldContinue && !opts.shouldContinue()) { completed = false; break; }
            const batch = orphans.slice(i, i + BATCH);
            await this.coord.runExclusive(() => this.store.deleteChunksByIds(batch));
            deleted += batch.length;
        }
        if (deleted > 0) {
            this.invalidateBm25Cache();
            void this.warmCaches('orphan-sweep');
        }
        return { removed: deleted, completed };
    }

    // Remove other devices' sidecar files whose identity differs from this build, or whose meta is missing
    // or torn. No current device can hydrate from them, and an un-updated device re-creates its own.
    //
    // Enumerate with listSidecarDeviceIds (all artifact types), NOT jsonl alone: clearDevice is not atomic
    // and sync moves each file separately, so a dead device's jsonl can be gone while its shards linger.
    private async reapDeadIdentitySidecars(): Promise<number> {
        if (!this.coord.sidecarOn()) return 0;
        const dir = this.coord.dir!;
        const adapter = this.app.vault.adapter;
        const expect = expectationFor();
        let reaped = 0;
        for (const dev of await listSidecarDeviceIds(adapter, dir)) {
            if (dev === this.logger.deviceId) continue;     // never self
            if (metaAccepts(await readDeviceMeta(adapter, dir, dev), expect)) continue; // current peer: keep
            await clearDevice(adapter, dir, dev);
            reaped++;
        }
        return reaped;
    }

    // Post-recovery check: rebuild the frame and BM25 from IDB and assert their row spaces agree. false =
    // drift survived the rebuild, i.e. a corrupt IDB; the plugin then sets indexHealth 'degraded'.
    async verifyCoherent(): Promise<boolean> {
        const frame = await this.ensureFrame();
        if (!frame) return true;
        await this.ensureBm25(frame.orderedChunks);
        if (!this.bm25Cache) return true;
        return frameBm25Coherent(frame, this.bm25Cache, true);
    }

    // Sidecar-dir signature at the last successful reconcile. Also in localStorage: an iOS crash-relaunch
    // loop would otherwise re-chunk the whole vault on every load.
    private lastReconcileSig: string | null = null;

    // App#saveLocalStorage scopes by vault. Keep dbName in the key: two Seek builds installed in the SAME
    // vault share that scope.
    private reconcileSigKey(): string {
        return `seek:reconcile-sig:${this.store.dbName}`;
    }

    private loadPersistedReconcileSig(): string | null {
        try {
            const v: unknown = this.app.loadLocalStorage(this.reconcileSigKey());
            return typeof v === 'string' ? v : null;
        }
        catch { return null; }   // unavailable (private mode, quota): in-memory gating only
    }

    private persistReconcileSig(sig: string): void {
        this.lastReconcileSig = sig;
        try { this.app.saveLocalStorage(this.reconcileSigKey(), sig); }
        catch { /* best-effort; in-memory cache still gates this session */ }
    }

    // A count() failure reads as empty: a needless sweep costs time, a skipped recovery costs all results.
    private async indexIsEmpty(): Promise<boolean> {
        try { return (await this.store.count()).files === 0; }
        catch { return true; }
    }

    // Indexed chunk count, or null when the store can't be read yet. The modal shows its "not indexed" copy
    // only on a confirmed 0, so a warming index is never mislabeled.
    async indexedChunkCount(): Promise<number | null> {
        try { return (await this.store.count()).chunks; }
        catch { return null; }
    }

    // Gated whole-vault reconcile, for the onload sweep and the periodic poll. Skips the re-chunk when the
    // sidecar dir is unchanged since the last reconcile, but always sweeps when the store is empty (iOS
    // eviction, fresh device). The manual reconcile command and drift recovery call hydrateSidecar()
    // directly: explicit intent must not be gated.
    async reconcileSidecarIfChanged(): Promise<HydrateResult | null> {
        if (!this.coord.sidecarOn()) return null;
        const sig = await sidecarDirSignature(this.app.vault.adapter, this.coord.dir!, this.logger.deviceId);
        const prev = this.lastReconcileSig ?? this.loadPersistedReconcileSig();
        if (!shouldReconcileSidecar(sig, prev, await this.indexIsEmpty())) {
            // _peerAhead resets with every new orchestrator and only hydrateSidecar refreshes it. Recover it from
            // producer metas, or the peer-ahead banner and mobile embed stop would vanish after a relaunch.
            this._peerAhead = await probePeerAhead(this.app.vault.adapter, this.coord.dir!, expectationFor());
            return null;
        }
        const result = await this.hydrateSidecar();
        this.persistReconcileSig(sig);
        return result;
    }

    // The chunk ids of a note whose record provably lists what re-chunking would produce, or null. Ids
    // depend only on (path, bytes, chunker identity), so it requires: this build's chunker identity,
    // unchanged bytes, no failed embeds, and every listed row still in the store.
    // existing null = rows not checked (compaction only asks which ids are live).
    private async currentNoteIds(existing: Set<string> | null): Promise<(f: TFile) => Promise<string[] | null>> {
        const [meta, id] = [await this.store.getMeta(), pluginIdentity()];
        if (meta.chunkerVersion !== id.chunkerVersion || (meta.chunking ?? '') !== (id.chunking ?? '')) return async () => null;
        const records = new Map((await this.store.listFileRecords()).map(r => [r.note_path, r]));
        return async f => {
            const rec = records.get(f.path);
            if (!rec || rec.contentHash === undefined || rec.embedFailedChunks || rec.chunk_ids.length === 0) return null;
            if (existing && !rec.chunk_ids.every(c => existing.has(c))) return null;
            // Unreadable: the caller's own read reports it.
            const state = await this.classifyLiveFile(f, rec).catch(() => 'dirty');
            return state === 'clean' ? rec.chunk_ids : null;
        };
    }

    // Re-chunk every live indexable file: the id source for a full hydrate. MUST run the same pipeline as
    // embedAndCommitFiles (chunksFor, then packChunks): the token-budget split creates new contents and
    // so new ids, and without it every split note would miss the sidecar and re-embed on device.
    // Loads the tokenizer only. Notes already indexed in full are skipped (currentNoteIds); re-chunking
    // the whole vault for one peer edit takes seconds on a phone, under the write mutex.
    private async reChunkLive(existing: Set<string>): Promise<ReChunkedNote[]> {
        const current = await this.currentNoteIds(existing);
        const out: ReChunkedNote[] = [];
        for (const f of this.indexableFiles().filter(f => this.shouldIndex(f.path))) {
            if (await current(f)) continue;
            // Loaded lazily, and outside the try: without a tokenizer the hydrate must fail, not report an empty
            // vault.
            await this.embedder.ensureTokenizer();
            const mtimeMs = f.stat.mtime;   // before the read; see FileState.mtimeMs
            let content: string;
            let chunks: Chunk[];
            try {
                content = await this.app.vault.cachedRead(f);
                chunks = this.chunksFor(content, f.path, new Date(mtimeMs).toISOString());
            } catch {
                continue;
            }
            if (chunks.length === 0) continue;
            try {
                chunks = (await packChunks(chunks, ts => this.embedder.tokenCounts(ts))).chunks;
            } catch (e) {
                // Skip this note; catch-up embeds it later. Never abort the whole hydrate.
                await this.logger.appendError(`reChunkLive-tokenBudget:${f.path}`, e);
                continue;
            }
            if (chunks.length > 0) out.push({ notePath: f.path, mtimeMs, chunks, contentHash: cyrb53Hex(content) });
        }
        return out;
    }

    // Live chunk ids for sidecar compaction, plus whether the set is COMPLETE. Must run the same id
    // pipeline as reChunkLive (chunksFor, then packChunks), or live chunks count as dead. Unlike hydrate,
    // compaction DELETES on this, so any skipped note sets complete:false and the caller aborts and
    // retries later. Empty notes have no ids and don't count as skips.
    private async collectLiveIds(): Promise<{ ids: Set<string>; complete: boolean }> {
        const ids = new Set<string>();
        // Unchanged notes answer from their file record; the rest are re-chunked.
        const current = await this.currentNoteIds(null).catch(() => async () => null);
        let complete = true;
        let sinceYield = 0;
        for (const f of this.indexableFiles().filter(f => this.shouldIndex(f.path))) {
            // Yield every few files; the whole-vault pass is otherwise a solid CPU burn. cheapYield, NOT the rIC
            // pacer: this runs inside compactDevice's dir lock, and a long rIC wait would starve a concurrent
            // flush's append.
            if (++sinceYield >= 8) { sinceYield = 0; await cheapYield(); }
            const known = await current(f);
            if (known) { for (const id of known) ids.add(id); continue; }
            try {
                await this.embedder.ensureTokenizer();
            } catch (e) {
                // E.g. model files mid-sync on a cold mobile launch: report incomplete so the caller retries.
                await this.logger.appendError('collectLiveIds-ensureTokenizer', e);
                return { ids, complete: false };
            }
            let content: string;
            try {
                content = await this.app.vault.cachedRead(f);
            } catch (e) {
                // E.g. an iCloud file not downloaded yet: unsafe to delete. Logged with the path, as the likeliest
                // cause of a persistent 'incomplete-rechunk'.
                complete = false;
                await this.logger.appendError(`collectLiveIds-read:${f.path}`, e);
                continue;
            }
            let chunks = this.chunksFor(content, f.path, new Date(f.stat.mtime).toISOString());
            if (chunks.length === 0) continue; // empty note: no ids, not a skip
            try {
                chunks = (await packChunks(chunks, ts => this.embedder.tokenCounts(ts))).chunks;
            } catch (e) {
                complete = false;
                await this.logger.appendError(`collectLiveIds-tokenBudget:${f.path}`, e);
                continue;
            }
            for (const c of chunks) ids.add(c.chunk_id);
        }
        return { ids, complete };
    }

    // Compact this device's own sidecar (jsonl + shards) once it has enough dead bytes. A byte copy without
    // the model (peak: one source and one dest shard), so it is safe on mobile, and it is the only automatic
    // reclaim for a device that stays offline. Returns null when the sidecar is off.
    async compactOwnSidecar(): Promise<CompactResult | null> {
        if (!this.coord.sidecarOn()) return null;
        const adapter = this.app.vault.adapter;
        const dir = this.coord.dir!;
        const dev = this.logger.deviceId;

        // A SIDECAR_FORMAT bump forces no reindex (identity.ts), so a stale-format sidecar can sit on disk
        // indefinitely. compactDevice() decodes with the current stride: every old record would fail its CRC
        // and be shed as corrupt. Check our own meta first and wipe explicitly; incremental commits refill it.
        const ownMeta = await readDeviceMeta(adapter, dir, dev);
        if (staleSidecarFormat(ownMeta)) {
            // Count the shards before wiping, so forensics shows which path dropped them to zero.
            const preWipe = await listDeviceShards(adapter, dir, dev);
            const bytesBefore = preWipe.reduce((sum, s) => sum + s.size, 0);
            await clearDevice(adapter, dir, dev, { preserveSeqFloor: true });
            this.forensics?.beat('sidecar-compact', {
                reason: 'format-mismatch', shardsBefore: preWipe.length, shardsAfter: 0,
                bytesBefore, bytesAfter: 0,
            });
            return { compacted: false, reason: 'format-mismatch', recordsBefore: 0, recordsAfter: 0, bytesBefore, bytesAfter: 0, shed: 0, shardsBefore: preWipe.length, shardsAfter: 0 };
        }

        // Higher floor on mobile, where the rewrite IO costs more.
        const floor = isMobilePlatform() ? 4 * 1024 * 1024 : 2 * 1024 * 1024;
        // Don't pre-gate on total shard bytes here. compactDevice reclaims crash-orphaned shards BEFORE its
        // own floor check, so a caller-side gate would leave a small device's leaked shards forever.
        //
        // collectLiveIds runs INSIDE compactDevice's dir lock, so its snapshot excludes concurrent appends.
        const result = await compactDevice(adapter, dir, dev, () => this.collectLiveIds(), { minDeadRatio: 0.5, minShardBytes: floor });
        // shardsBefore trending high while the reason stays below-floor or below-ratio means the compaction
        // trigger is too loose.
        this.forensics?.beat('sidecar-compact', {
            reason: result.reason ?? 'none', shardsBefore: result.shardsBefore, shardsAfter: result.shardsAfter,
            bytesBefore: result.bytesBefore, bytesAfter: result.bytesAfter,
        });
        // Our own files are excluded from sidecarDirSignature, so this should be a no-op; it guards against
        // compaction ever touching another artifact.
        if (result.compacted) {
            try {
                this.persistReconcileSig(await sidecarDirSignature(adapter, dir, dev));
            } catch (e) {
                await this.logger.appendError('compact-sig-refresh', e);
            }
        }
        return result;
    }

    // Fold accumulated small shards into dense ones. A byte copy needing no live-id set, so it is safe on
    // every reconcile poll; below the count gate it costs one directory listing. SKIPS a stale-format
    // sidecar: records must be decoded with their own stride, and compactOwnSidecar handles the wipe.
    async coalesceOwnSidecar(): Promise<CoalesceResult | null> {
        if (!this.coord.sidecarOn()) return null;
        const adapter = this.app.vault.adapter;
        const dir = this.coord.dir!;
        const dev = this.logger.deviceId;
        if (staleSidecarFormat(await readDeviceMeta(adapter, dir, dev))) return null;
        const result = await coalesceSmallShards(adapter, dir, dev);
        if (result.coalesced) {
            // Only when a fold ran, or every poll would flood the forensics ring.
            this.forensics?.beat('sidecar-coalesce', {
                smallShards: result.smallShards, shardsBefore: result.shardsBefore, shardsAfter: result.shardsAfter,
                bytesMoved: result.bytesMoved, shed: result.shed, skippedLines: result.skippedLines,
            });
            // Same guard as in compactOwnSidecar.
            try {
                this.persistReconcileSig(await sidecarDirSignature(adapter, dir, dev));
            } catch (e) {
                await this.logger.appendError('coalesce-sig-refresh', e);
            }
        }
        return result;
    }

    // Version-gate refusals already warned this session, keyed `${device}:${reason}`.
    private warnedRefusals = new Set<string>();

    // True when the last scan refused a producer with a HIGHER chunkerVersion: another device's index is
    // too new for this build. The plugin shows the "update Seek" banner and, on mobile, stops embedding
    // chunks it would discard on update. Refreshed per scan.
    private _peerAhead = false;
    get peerAhead(): boolean { return this._peerAhead; }

    // Text-only search (text-only.ts): no engine could load the model, so queries rank on the lexical arms
    // alone. Set and cleared by the plugin. Nothing is indexed in this state: the plugin holds edits
    // back rather than store a stand-in for missing vectors.
    private _textOnly = false;
    get textOnly(): boolean { return this._textOnly; }
    setTextOnly(on: boolean): void { this._textOnly = on; }

    // A refusal is expected and heals itself (e.g. the other device hasn't re-embedded after a
    // CHUNKER_VERSION bump), so warn once and don't log an error.
    private warnRefusedProducer(dev: string, meta: SidecarMeta | null, expect: MetaExpectation): void {
        const reason = !meta
            ? 'missing/unreadable meta'
            : [
                  meta.format !== SIDECAR_FORMAT ? `format ${meta.format}≠${SIDECAR_FORMAT}` : '',
                  meta.modelId !== expect.modelId ? `model ${meta.modelId}≠${expect.modelId}` : '',
                  meta.revision !== expect.revision ? `weights ${meta.revision}≠${expect.revision}` : '',
                  (meta.chunking ?? '') !== (expect.chunking ?? '') ? `chunking ${meta.chunking ?? 'default'}≠${expect.chunking ?? 'default'}` : '',
                  meta.chunkerVersion !== expect.chunkerVersion ? `chunker v${meta.chunkerVersion}≠v${expect.chunkerVersion}` : '',
                  meta.dim !== expect.dim ? `dim ${meta.dim}≠${expect.dim}` : '',
              ]
                  .filter(Boolean)
                  .join(', ');
        const key = `${dev}:${reason}`;
        if (this.warnedRefusals.has(key)) return;
        this.warnedRefusals.add(key);
        console.warn(`[seek] skipping sidecar producer ${dev} (${reason}) — its index predates this device; will hydrate once that device re-embeds`);
        // One log entry, not an error, so device reports still show the refusal.
        void this.logger.append({ type: 'sidecar-hydrate', timestamp: new Date().toISOString(), phase: 'version-gate-refused', device: dev, reason }).catch(() => {});
    }

    // Set after warning once that the index is empty and the sidecar restored nothing; cleared when a
    // hydrate repopulates the index.
    private warnedStranded = false;

    // Sidecar on, yet the index is still empty after a hydrate: every search returns nothing, with no
    // error. Happens when iOS evicted the IDB and no producer has synced, or the index dir never reached
    // this device. Report it once, with the likely cause.
    private async warnIfIndexStranded(result: HydrateResult): Promise<void> {
        if (this.warnedStranded) return;
        const { chunks } = await this.store.count();
        if (chunks > 0) return; // populated, nothing stranded
        this.warnedStranded = true;
        const cause =
            result.refusedProducers > 0
                ? `all ${result.refusedProducers} sidecar producer(s) were version-refused — the other device's plugin/model is out of date`
                : result.skippedPartialNotes > 0
                  ? `sidecar files are still arriving (${result.skippedPartialNotes} note(s) only partially synced)`
                  : result.acceptedProducers === 0
                    ? 'no sidecar index files were found here — deleted, or no other device has synced its index to this folder yet'
                    : 'the sidecar held nothing this device could reproduce';
        console.error(
            `[seek] index is EMPTY and the sidecar restored nothing — search will return no results. ` +
                `Cause: ${cause}. Fix: run a full reindex on this device, or let another device's sidecar sync in.`,
        );
        // Consoles are invisible on mobile, which is where eviction happens.
        void this.logger
            .append({
                type: 'sidecar-hydrate',
                timestamp: new Date().toISOString(),
                phase: 'index-stranded',
                cause,
                refusedProducers: result.refusedProducers,
                acceptedProducers: result.acceptedProducers,
                skippedPartialNotes: result.skippedPartialNotes,
            })
            .catch(() => {});
    }

    // Shared HydrateDeps; only the re-chunk source varies. addsSink also surfaces each hydrated chunk into
    // the delta change-set; only dedupViaSidecar passes it, since hydrateSidecar invalidates and warms.
    private hydrateDeps(reChunk: (existing: Set<string>) => Promise<ReChunkedNote[]>, addsSink?: DeltaAdd[]): HydrateDeps {
        return {
            adapter: this.app.vault.adapter,
            indexDir: this.coord.dir!,
            expect: expectationFor(),
            reChunk,
            existingIds: async () => new Set(await this.store.getAllChunkIds()),
            putQuantized: async (chunks, tiers, files) => {
                await this.store.putBatchQuantized(chunks, tiers, files);
                // After the IDB write, so the sink holds only rows that landed.
                if (addsSink) pushDeltaAdds(addsSink, chunks, tiers);
            },
            onRefusedProducer: (dev, meta, expect) => this.warnRefusedProducer(dev, meta, expect),
            // Mid-rebuild, hydrate only from vectors that postdate the job (reindex-job.ts rule 2).
            acceptProducer: meta => producerFreshForJob(meta, this.reindexJob, this.logger.deviceId),
            log: (msg, detail) => {
                // Consoles are invisible on mobile, so persist to the log. Arrays become counts to fit the entry's
                // scalar index signature.
                const flat: Record<string, string | number | boolean | null> = {};
                if (detail && typeof detail === 'object') {
                    for (const [k, v] of Object.entries(detail as Record<string, unknown>)) {
                        if (Array.isArray(v)) flat[`${k}Count`] = v.length;
                        else if (v == null || typeof v === 'string' || typeof v === 'number' || typeof v === 'boolean') flat[k] = v ?? null;
                        else flat[k] = String(v);
                    }
                }
                void this.logger.append({ type: 'sidecar-hydrate', timestamp: new Date().toISOString(), phase: msg, ...flat }).catch(() => {});
            },
        };
    }

    // Hydrate dirty files a peer already embedded and return those that still need the model. A miss just
    // embeds. After a note hydrates, old ids its new chunk set dropped are deleted and reported through
    // the removal sinks, as in the engine's diff.
    private async dedupViaSidecar(
        files: TFile[],
        addsSink?: DeltaAdd[],
        removedSink?: string[],
        removedBodiesSink?: Map<string, string>,
        metaPatchSink?: Array<{ id: string; meta: ChunkMeta }>,
    ): Promise<TFile[]> {
        if (!this.coord.sidecarOn() || files.length === 0) return files;
        // Ids must match what indexing produced, so apply the token-budget split (see reChunkLive).
        await this.embedder.ensureTokenizer();
        const notes: ReChunkedNote[] = [];
        for (const f of files) {
            const mtimeMs = f.stat.mtime;   // before the read; see FileState.mtimeMs
            let content: string;
            let chunks: Chunk[];
            try {
                content = await this.app.vault.cachedRead(f);
                chunks = this.chunksFor(content, f.path, new Date(mtimeMs).toISOString());
            } catch {
                continue;
            }
            if (chunks.length === 0) continue;
            try {
                chunks = (await packChunks(chunks, ts => this.embedder.tokenCounts(ts))).chunks;
            } catch (e) {
                await this.logger.appendError(`dedupViaSidecar-tokenBudget:${f.path}`, e);
                continue;
            }
            if (chunks.length > 0) notes.push({ notePath: f.path, mtimeMs, chunks, contentHash: cyrb53Hex(content) });
        }
        if (notes.length === 0) return files;
        // Already inside reindexDelta's runExclusive: call the engine directly, NOT hydrateSidecar, which would
        // re-enter the mutex. Read old records and metas BEFORE the hydrate overwrites them.
        const oldRecs = new Map<string, FileRecord>();
        const oldStableMetas = new Map<string, ChunkMeta>();
        for (const n of notes) {
            const rec = await this.store.getFileRecord(n.notePath).catch(() => null);
            if (!rec) continue;
            oldRecs.set(n.notePath, rec);
            const newIdSet = new Set(n.chunks.map(c => c.chunk_id));
            const stableIds = rec.chunk_ids.filter(id => newIdSet.has(id));
            if (stableIds.length > 0) {
                try {
                    for (const [id, m] of await this.store.getChunkMetasByIds(stableIds)) oldStableMetas.set(id, m);
                } catch { /* classification degrades to nothing; the engine path heals on the next edit */ }
            }
        }
        const res = await hydrateFromSidecar(this.hydrateDeps(async () => notes, addsSink));
        this._peerAhead = res.peerAhead; // refresh the "newer index exists" signal
        const done = new Set(res.hydratedNotePaths);
        // The hydrate rewrote every row and pushed them all into addsSink, but freshDeltaAdds drops ids still
        // live in the row space. Without the lanes below, an id-stable chunk whose metadata drifted would
        // keep a stale frame/BM25 doc FOREVER, since the next diff finds IDB already up to date.
        //   stale id: delete, plus a removal entry.
        //   id-stable, non-BM25 drift: metaPatchSink.
        //   id-stable, BM25 drift: a removal entry; it frees the row, so the hydrate's own add survives.
        const newChunksByPath = new Map(notes.map(n => [n.notePath, n.chunks]));
        for (const p of res.hydratedNotePaths) {
            const rec = oldRecs.get(p);
            const newChunks = newChunksByPath.get(p);
            if (!rec || !newChunks) continue;
            const newIdSet = new Set(newChunks.map(c => c.chunk_id));
            const stale = rec.chunk_ids.filter(id => !newIdSet.has(id));
            try {
                if (stale.length > 0) {
                    if (removedBodiesSink) {
                        for (const [id, body] of await this.store.getBodiesMap(stale)) removedBodiesSink.set(id, body);
                    }
                    await this.store.deleteChunksByIds(stale);
                    removedSink?.push(...stale);
                }
                for (const c of newChunks) {
                    const old = oldStableMetas.get(c.chunk_id);
                    if (!old) continue;                       // new: the hydrate's add covers it
                    const next = stripContent(c);
                    if (chunkMetaEqual(old, next)) continue;
                    if (MultiFieldBM25.docFieldsEqual(old, next)) {
                        metaPatchSink?.push({ id: c.chunk_id, meta: next });
                    } else if (removedSink && removedBodiesSink) {
                        removedBodiesSink.set(c.chunk_id, c.content ?? '');
                        removedSink.push(c.chunk_id);
                    }
                }
            } catch (e) {
                await this.logger.appendError(`sidecarDedup-stale-cleanup:${p}`, e);
            }
        }
        return files.filter(f => !done.has(f.path));
    }

    // Carry-over: harvest the vectors of chunks about to be removed, keyed by EMBED TEXT. A move changes the
    // path-salted chunk_id but not the vector. Must run BEFORE the rows are deleted.
    private async harvestCarryOverInto(
        map: Map<string, QuantVec>,
        paths: string[],
    ): Promise<void> {
        const seen = new Set<string>();
        for (const path of paths) {
            if (seen.has(path)) continue;
            seen.add(path);
            try {
                const rec = await this.store.getFileRecord(path);
                if (!rec || rec.chunk_ids.length === 0) continue;
                const tiers = await this.store.getTiersByIds(rec.chunk_ids);
                for (const t of tiers) {
                    if (t) map.set(embedInput(t.chunk), t.q);
                }
            } catch (e) {
                // Only an optimization: a failure must NEVER abort the delta, which would drop the edit. The file
                // re-embeds instead.
                await this.logger.appendError(`carryOver-harvest:${path}`, e);
            }
        }
    }

    // If EVERY chunk's embed text is in the carry-over map, commit the file with the reused vectors and drop
    // it from the embed set; otherwise the whole file falls through. Committed rows go into sidecarSink for
    // the pass's sidecar flush.
    private async carryOverHydrate(
        files: TFile[],
        carryOver: Map<string, QuantVec>,
        sidecarSink: SidecarPending[],
    ): Promise<TFile[]> {
        if (carryOver.size === 0 || files.length === 0) return files;
        // The chunk ids depend on the token-budget split.
        await this.embedder.ensureTokenizer();
        const done = new Set<string>();
        for (const f of files) {
            const mtimeMs = f.stat.mtime;   // before the read; see FileState.mtimeMs
            let content: string;
            let chunks: Chunk[];
            try {
                content = await this.app.vault.cachedRead(f);
                chunks = this.chunksFor(content, f.path, new Date(mtimeMs).toISOString());
            } catch { continue; }
            if (chunks.length === 0) continue;
            try {
                chunks = (await packChunks(chunks, ts => this.embedder.tokenCounts(ts))).chunks;
            } catch (e) {
                await this.logger.appendError(`carryOver-tokenBudget:${f.path}`, e);
                continue;
            }
            if (chunks.length === 0) continue;
            const tiers = chunks.map(c => carryOver.get(embedInput(c)));
            if (tiers.some(t => t === undefined)) continue;   // not fully covered: embed normally
            // Read the old record BEFORE the overwrite: rows the new chunk set no longer references must be
            // deleted or they become ghost results. No change-set entries, since carry-over forces a rebuild.
            const oldRec = await this.store.getFileRecord(f.path).catch(() => null);
            // One atomic transaction, as in commitFile.
            try {
                await this.store.putBatchQuantized(chunks, tiers.map(q => ({ q: q!, bin: signBitsFromInt8(q!.q) })),
                    { note_path: f.path, mtimeMs, chunk_ids: chunks.map(c => c.chunk_id), contentHash: cyrb53Hex(content) });
            } catch (e) {
                // Don't abort the burst. The file stays out of `done` and goes through the normal embed path, whose
                // catch classifies quota errors.
                await this.logger.appendError(`carryOver-commit:${f.path}`, e);
                continue;
            }
            chunks.forEach((c, i) => sidecarSink.push({ id: c.chunk_id, tiers: tiers[i]!, mtime: mtimeMs }));
            if (oldRec) {
                const newIdSet = new Set(chunks.map(c => c.chunk_id));
                const stale = oldRec.chunk_ids.filter(id => !newIdSet.has(id));
                if (stale.length > 0) {
                    await this.store.deleteChunksByIds(stale)
                        .catch(e => this.logger.appendError(`carryOver-stale-cleanup:${f.path}`, e));
                }
            }
            done.add(f.path);
        }
        return files.filter(f => !done.has(f.path));
    }

    private async emitProgress(
        phase: IndexProgressEntry['phase'],
        filesSeen: number,
        filesTotal: number,
        chunksEmitted: number,
        elapsedMs: number,
    ): Promise<void> {
        // High volume and already in the crash-forensics ring, so log it only under verboseTrace.
        if (!this.settings.verboseTrace) return;
        // Storage too, since iOS exposes no heap numbers.
        const mem = await snapshotMemory();
        const entry: IndexProgressEntry = {
            type: 'index-progress',
            timestamp: new Date().toISOString(),
            phase,
            filesSeen,
            filesTotal,
            chunksEmitted,
            elapsedMs: parseFloat(elapsedMs.toFixed(2)),
            heapMB: mem.heapMB,
            storageMB: mem.storageMB,
        };
        await this.logger.append(entry);
    }

    // Per-search FilterContext: the vault's Number-typed properties and the date field before:/after: use.
    // dateField is null when recency is off, which tells the parser to leave before:/after: as text.
    private buildFilterContext(override?: SearchOverride): FilterContext {
        const epsilon = override?.epsilon ?? this.settings.recencyEpsilon;
        const recencyOn = epsilon > 0;
        return {
            dateField: recencyOn
                ? { key: this.settings.recencyKey, createdProp: this.settings.createdProp }
                : null,
            numericKeys: enumerateNumberPropertyNames(this.app),
        };
    }

    // Whether search() will embed this query. Filters on their own are a browse.
    queryNeedsModel(query: string): boolean {
        return parseQuery(query, this.buildFilterContext()).cleanedQuery !== '';
    }

    // Two-stage search. S0: resident frame, cached by generation. S1: union of binary, BM25 and recency
    // candidates. S2: exact cosine over the union's int8 rows, then fusion. S3: per-note dedup, snippets,
    // log. Keep all three S1 arms: BM25 and recency recover relevant chunks that dense misses.
    async search(query: string, topK = 10, override?: SearchOverride, expOverride?: ExperimentOverride): Promise<{ results: ScoredChunk[]; entry: SearchEntry }> {
        const t0 = performance.now();
        const searchId = `${Date.now()}-${query.slice(0, 20)}`;

        // cleanedQuery is the text to embed and BM25; filters drive the match mask (null = plain query). The
        // same filterCtx goes to compileMatcher, so parse and match agree on types and date field.
        const filterCtx = this.buildFilterContext(override);
        const { cleanedQuery, filters } = parseQuery(query, filterCtx);

        // S0: resident frame. All S1 arms and S2 index into it, so "candidate index i" has one meaning. Rows
        // without a chunk are dropped in ensureFrame. A cached frame costs no IDB reads.
        const idbStart = performance.now();
        const frameWasCached = !!(this.frameCache && this.frameCache.generation === this.coord.generation);
        const frame = await this.ensureFrame();
        const idbReadMs = performance.now() - idbStart;
        // Frame and binary index are built together, so one flag covers both.
        const binaryCacheHitFlag = frameWasCached;

        if (!frame) {
            const entry: SearchEntry = this.emptySearchEntry(query, cleanedQuery, filters, topK, searchId, idbReadMs, performance.now() - t0);
            this.logSearch(entry);
            return { results: [], entry };
        }

        const orderedChunks = frame.orderedChunks;
        const orderedIds = frame.orderedIds;
        const activePacked = frame.activePacked;
        const bytesPerVec = frame.bytesPerVec;
        const residentInt8 = frame.residentInt8;
        const residentScales = frame.residentScales;
        const embDim = frame.embDim;
        const frameGen = frame.generation;

        // Candidate-pool caps (pool.ts). Tombstoned rows don't count, so churn doesn't inflate the pool.
        const liveN = orderedChunks.length - frame.tombstoneCount;
        const caps = poolCaps(liveN);

        // Filter by mask at candidate SELECTION, never by shrinking orderedChunks: the BM25 and binary indexes
        // cover the full corpus and must stay valid across filtered queries.
        const matcher = filters ? compileMatcher(filters, filterCtx) : null;
        // Frame liveness and the inline filter in one mask, so every consumer (scan, selection arms, browse,
        // negation) skips tombstoned rows. undefined only when the frame is fully live and unfiltered.
        const buildMask = async (): Promise<boolean[] | undefined> => {
            let mask = buildSelectionMask(orderedChunks, frame.validRows, frame.tombstoneCount, matcher);

        // Note-level negation (`-term`). compileMatcher is a per-chunk metadata predicate and can't express
        // "drop the whole note if any chunk contains X", so resolve it here and AND it into the mask.
        if (filters?.exclude && filters.exclude.length > 0) {
            // The frame holds no bodies, so read them all. Paid only on a `-term` query.
            const bodyMap = await this.store.getBodiesMap(orderedIds);
                const excludedNotes = excludedNotePaths(orderedChunks, filters.exclude, id => bodyMap.get(id));
                if (excludedNotes.size > 0) {
                    if (!mask) mask = new Array<boolean>(orderedChunks.length).fill(true);
                    for (let i = 0; i < orderedChunks.length; i++) {
                        if (mask[i] && excludedNotes.has(orderedChunks[i].note_path ?? '')) {
                            mask[i] = false;
                        }
                    }
                }
            }
            return mask;
        };
        const maskTombstones = frame.tombstoneCount;
        let mask = await buildMask();

        // Filter-only query (e.g. "#meetings"): a BROWSE, ordered by browseOrder's recency sort. Keep it
        // independent of rank() and RankingConfig, so ranking changes can't alter browse order. Scores are 0
        // because nothing is scored.
        if (cleanedQuery === '') {
            const matchedChunks: ChunkMeta[] = [];
            for (let i = 0; i < orderedChunks.length; i++) {
                if (!mask || mask[i]) matchedChunks.push(orderedChunks[i]);
            }
            // Dedup by note inline; dedupByPath would need a ScoredChunk copy of every match.
            const seenPaths = new Set<string>();
            const results: ScoredChunk[] = [];
            for (const c of browseOrder(matchedChunks, this.settings.recencyKey, this.settings.createdProp)) {
                if (seenPaths.has(c.note_path)) continue;
                seenPaths.add(c.note_path);
                results.push({
                    ...c,
                    content: '',   // hydrated below from chunk_body
                    score: 0,
                    ranking_signals: { dense: 0, bm25: 0, hybrid: 0, recency: 0, title_boost: 0, denseRaw: 0 },
                });
                if (results.length >= topK) break;
            }
            await this.hydrateBodies(results);
            for (const r of results) r.snippet = makeSnippet(r.content, [], 200);
            const entry = this.emptySearchEntry(query, cleanedQuery, filters, topK, searchId, idbReadMs, performance.now() - t0);
            entry.totalChunks = orderedChunks.length;
            entry.candidateUnionSize = matchedChunks.length;
            entry.recencyCount = matchedChunks.length;
            this.logSearch(entry);
            return { results, entry };
        }

        // S0.5: query embedding. Document text is cleaned by the chunker before embedding, so the query must go
        // through cleanDenseText too, or the vectors drift on wikilinks, URLs and markdown. BM25 keeps the raw
        // cleanedQuery: seekTokenize splits that syntax the same way on both sides.
        const qStart = performance.now();
        // The zero vector is never scored (denseUsable is false); it only keeps the shapes below.
        const textOnly = this._textOnly;
        const noVector = { vector: new Float32Array(EMBEDDING_DIM), iframeLatencyMs: 0 };
        // A GPU lost mid-query must not blank the keyword results. The next query reloads the model.
        const embedded = textOnly ? noVector
            : await this.embedder.embed(cleanDenseText(cleanedQuery)).catch((e: unknown) => {
                if ((e as { code?: string } | null)?.code !== 'DEVICE_LOST') throw e;
                return noVector;
            });
        let queryVec = embedded.vector;
        const dx = expOverride?.dense;
        const iframeEmbedMs = embedded.iframeLatencyMs;
        const queryEmbedMs = performance.now() - qStart;
        // A delta that ran during the embed tombstones rows in this same frame. The mask
        // above predates it (and is undefined on a frame that had no holes), so a note
        // deleted meanwhile would still rank.
        if (frame.tombstoneCount !== maskTombstones) mask = await buildMask();

        // A NaN/Inf query vector (WASM fault, torn model load) makes every comparison false, which looks like
        // silent ranking corruption. embed() doesn't cache such a vector, so a retry re-embeds.
        //
        // Both gates below DEGRADE to lexical-only search. Never return early here: a broken dense arm must not
        // blank the BM25 results.
        let denseUsable = !textOnly;
        if (denseUsable && !isUsableVector(queryVec)) {
            await this.logger.appendError(
                'searchQueryVectorNonFinite',
                new Error(`Query embedding is non-finite or all-zero (dim ${queryVec.length}) — corrupt embedder output; retry the search.`),
            );
            denseUsable = false;
        }

        // The scorer throws if the live model's dim differs from the packed index. Log the fix and skip dense.
        if (denseUsable && bytesPerVec !== ((queryVec.length + 7) >> 3)) {
            await this.logger.appendError(
                'searchDimMismatch',
                new Error(
                    `Binary index was packed for ${bytesPerVec * 8}-d vectors but the loaded model emits ` +
                    `${queryVec.length}-d. Reindex in Settings to rebuild.`,
                ),
            );
            denseUsable = false;
        }

        // S1a: binary candidates. The asymmetric score is a biased estimate of cosine, so use it only to pick
        // the top N. Dispatched as a promise so the worker's scan overlaps the BM25 and recency work below;
        // worker and fallback return identical indices.
        const binaryStart = performance.now();
        const binaryPromise = denseUsable
            ? binaryCandidatesAsync(
                this.binaryWorker, frameGen, queryVec, activePacked,
                // Not orderedChunks.length: a delta during the query embed grows that array
                // in place, and the scan throws on a row count the captured buffer lacks.
                activePacked.length / bytesPerVec, bytesPerVec, dx?.binaryN ?? caps.binary, mask ?? null,
            )
            : Promise.resolve<number[]>([]);

        // S1b: BM25 candidates, in the same index space as the binary arm.
        const bm25Start = performance.now();
        // Cold cache: try the persisted snapshot, then the cross-device blob, before fitting. The guard keeps a
        // warm keystroke off IDB. bm25Ms times whichever ran.
        if (!this.bm25CacheValid(orderedChunks)) await this.loadBm25(orderedChunks);
        const bm25CacheHit = await this.ensureBm25(orderedChunks);
        // The frame and BM25 are about to be indexed by one row id, so check they still line up. applyDelta
        // already verifies this, so a trip should be impossible; if one happens, return nothing this time and
        // rebuild rather than serve mis-joined scores.
        if (this.bm25Cache && !frameBm25Coherent(frame, this.bm25Cache)) {
            this.onCoherenceDrift('search');
            const entry = this.emptySearchEntry(query, cleanedQuery, filters, topK, searchId, idbReadMs, performance.now() - t0);
            this.logSearch(entry);
            return { results: [], entry };
        }
        // Words looked up on recent keystrokes are not looked up again (fuzzy-memo.ts).
        memoizeFuzzyGet((this.bm25Cache as unknown as { mini?: { _index?: unknown } } | null)?.mini?._index, frameGen);
        const synEnabled = this.settings.synonymExpansion;
        // Mates for the title gate and the open-position heading signal; null when there are none.
        const titleSynonyms = synEnabled && this.synonymCache && this.synonymCache.mates.size > 0
            ? this.synonymCache.mates
            : null;
        // The per-call override wins over the setting. The phrase dictionary is built on the first search that
        // needs it (ensurePhraseCache).
        const synV2 = expOverride?.synonymsV2 ?? this.settings.synonymsV2;
        // Same precedence. Score-time only: both lexical models read the same MiniSearch index.
        const useBm25f = expOverride?.bm25f ?? this.settings.bm25f;
        // bm25fParamsFrom fills defaults and clamps. The BM25 bound memo is keyed by the params VALUE, so an
        // override can't be served a stale bound.
        const bfParams = useBm25f ? bm25fParamsFrom({ ...expOverride?.bm25fKnobs }) : undefined;
        // MiniSearch's processTerm hook sees one token at a time, so phrases are matched here and their mates
        // passed through the synonyms option. Scans cleanedQuery, so filter syntax never feeds it.
        const phraseCache = synV2 ? this.ensurePhraseCache() : null;
        const phraseMates = phraseCache ? matchPhrases(cleanedQuery, phraseCache) : [];
        // Coverage = fraction of distinct query terms a doc matched (soft AND). Applied in the candidate loop
        // below; SELECTION (bm25TopIdx) uses unweighted scores, so coverage reorders without losing recall.
        const { scores: bm25Scores, coverage: bm25Coverage, bound: bm25Bound } = this.bm25Cache!.getScoresWithCoverage(cleanedQuery, {
            boosts: this.bm25FieldBoosts(),
            // BM25F reads its own params.weights and ignores `boosts`.
            ...(bfParams && { bm25f: bfParams }),
            // Explicit on/off, because the index bakes in fuzzy:false and prefix:false. See FUZZY_BY_LENGTH and
            // PREFIX_LAST_TOKEN in bm25.ts.
            fuzzy: this.settings.fuzzyEnabled ? FUZZY_BY_LENGTH : false,
            prefix: this.settings.prefixLastToken ? PREFIX_LAST_TOKEN : false,
            // Alias mates and phrase mates share one override at the same discount.
            ...(((synEnabled && this.synonymCache && this.synonymCache.mates.size > 0) || phraseMates.length > 0) && {
                synonyms: {
                    map: synEnabled && this.synonymCache ? this.synonymCache.mates : new Map<string, string[]>(),
                    weight: SYNONYM_WEIGHT,
                    ...(phraseMates.length > 0 && { phraseMates }),
                },
            }),
        });
        // Matches only: a zero-score row is nobody's candidate, and would drag down the pool minimum that
        // rank() floors body-less notes to.
        const bm25TopIdx = topNOfScores(bm25Scores, caps.bm25, mask, 0);
        const bm25Ms = performance.now() - bm25Start;

        // S1c: recency candidates, newest first by the field the reranker scores on. Only for COVERAGE of recent
        // notes; the recency weighting happens in rank().
        const recencyTopIdx = this.topByRecency(orderedChunks, caps.recency, mask);

        // binaryMs spans dispatch to await, so it includes the overlap and is not raw scan cost.
        let binaryTopIdx = await binaryPromise;
        // Dense experiments (dense-exp.ts; all off by default)
        let childBest: Float64Array | null = null;
        if (dx && denseUsable && residentInt8 && residentScales) {
            const N = dx.binaryN ?? caps.binary;
            const live = (i: number): boolean => (!mask || mask[i]) && !orderedChunks[i].lexicalOnly;
            const children = dx.child ? await this.ensureChildIndex(frame, dx.child) : null;
            const scan = (qv: Float32Array): number[] => {
                childBest = null;
                let top = dx.exactPool
                    ? selectTopNIndices(orderedChunks.length, N, (() => { const s = dotAll(qv, residentInt8, residentScales); return (i: number) => s[i]; })(), live)
                    : null;
                if (children) {
                    let cs: Float64Array;
                    if (dx.childBinary) {
                        // Rows of filtered-out notes are dropped after the cut.
                        cs = new Float64Array(children.n).fill(-Infinity);
                        const d = qv.length;
                        for (const j of children.n ? binaryCandidates(qv, children.packed, children.n, bytesPerVec, dx.childBinary, null) : []) {
                            cs[j] = cosineScores(qv, [dequantizeInt8(children.q.subarray(j * d, (j + 1) * d), children.s[j])])[0];
                        }
                    } else cs = dotAll(qv, children.q, children.s);
                    const best = new Float64Array(orderedChunks.length).fill(-Infinity);
                    for (let j = 0; j < children.n; j++) if (cs[j] > best[children.parent[j]]) best[children.parent[j]] = cs[j];
                    childBest = best;
                    top = (top ?? binaryTopIdx).concat(selectTopNIndices(best.length, N, i => best[i], i => best[i] > -Infinity && live(i)));
                }
                return top ?? binaryTopIdx;
            };
            binaryTopIdx = scan(queryVec);
            if (dx.prf) {
                // Rocchio with a softmax-weighted centroid of the top-k dense hits, one per note.
                const p = dx.prf;
                const row = (i: number): Float32Array => dequantizeInt8(residentInt8.subarray(i * embDim, (i + 1) * embDim), residentScales[i]);
                const own = binaryTopIdx.map(i => ({ i, v: Math.max(cosineScores(queryVec, [row(i)])[0], childBest ? childBest[i] : -Infinity) })).sort((a, b) => b.v - a.v);
                const seen = new Set<string>();
                const hits = own.filter(h => live(h.i) && !seen.has(orderedChunks[h.i].note_path) && !!seen.add(orderedChunks[h.i].note_path)).slice(0, p.k);
                let lexTop = 0;
                for (const i of bm25TopIdx) lexTop = Math.max(lexTop, bm25Bound > 0 ? bm25Scores[i] * Math.pow(bm25Coverage[i], BM25_COVERAGE_POW) / bm25Bound : 0);
                if (hits.length && lexTop <= (p.maxBm25 ?? Infinity) && hits[0].v >= (p.minTop1 ?? -Infinity)) {
                    const w = hits.map(h => Math.exp((h.v - hits[0].v) / p.tau));
                    const W = w.reduce((a, b) => a + b, 0);
                    const c = new Float32Array(embDim);
                    hits.forEach((h, j) => { const v = row(h.i); for (let d = 0; d < embDim; d++) c[d] += v[d] * w[j] / W; });
                    const unit = (v: Float32Array): Float32Array => { let n = 0; for (const x of v) n += x * x; n = Math.sqrt(n); return v.map(x => x / n); };
                    const cu = unit(c);
                    queryVec = unit(queryVec.map((x, d) => p.alpha * x + (1 - p.alpha) * cu[d]));
                    const first = binaryTopIdx;
                    binaryTopIdx = first.concat(dx.exactPool || children ? scan(queryVec)
                        : binaryCandidates(queryVec, activePacked, orderedChunks.length, bytesPerVec, N, mask ?? null));
                }
            }
        }
        const binaryMs = performance.now() - binaryStart;

        // S1 union. Each count is the arm's unique contribution after the arms before it.
        const unionSet = new Set<number>();
        for (const i of binaryTopIdx) unionSet.add(i);
        const binaryCount = unionSet.size;
        for (const i of bm25TopIdx) unionSet.add(i);
        const bm25Count = unionSet.size - binaryCount;
        for (const i of recencyTopIdx) unionSet.add(i);
        const recencyCount = unionSet.size - binaryCount - bm25Count;
        const candidateIndices = Array.from(unionSet);

        // S2 prep: int8 vectors for the union. The resident block is read in place; without it (over budget, or
        // mobile before fillResidentInt8) they come from IDB, null for a missing row. Same bytes, same scores.
        const fetchStart = performance.now();
        const useResident = denseUsable && residentInt8 !== null && residentScales !== null;
        const fetched = denseUsable && !useResident
            ? await this.store.getQuantByIds(candidateIndices.map(i => orderedIds[i]))
            : null;
        const selectFetchMs = performance.now() - fetchStart;

        // A missing or mismatched vector makes the candidate lexicalOnly instead of dropping it (see
        // alignCandidate); rank() then floors its dense score. With an unusable query vector that is every
        // candidate, so the dense channel goes flat.
        const alignStart = performance.now();
        const candidateChunks: ChunkMeta[] = [];
        const candidateBm25: number[] = [];
        const applyCoverage = this.settings.bm25Coverage;
        for (let i = 0; i < candidateIndices.length; i++) {
            const idx = candidateIndices[i];
            // A delta during the query embed may have appended rows the captured block lacks.
            const storedDim = useResident
                ? (idx < residentScales!.length ? embDim : undefined)
                : fetched?.[i]?.q.length;
            candidateChunks.push(alignCandidate(orderedChunks[idx], storedDim, queryVec.length));
            // Soft AND: discount a partial match by coverage^BM25_COVERAGE_POW (bm25.ts), so a match on one rare
            // term can't outrank full coverage. No-op at full coverage, never 0 for a partial match.
            candidateBm25.push(applyCoverage ? bm25Scores[idx] * Math.pow(bm25Coverage[idx], BM25_COVERAGE_POW) : bm25Scores[idx]);
        }
        const alignMs = performance.now() - alignStart;

        // S2 score: exact cosine over the candidate set
        const cosineStart = performance.now();
        // Zeros, not cosine: a NaN query vector would poison every score.
        const denseScoresCand = !denseUsable || (useResident && embDim !== queryVec.length)
            ? new Float64Array(candidateIndices.length)
            : useResident
                ? cosineInt8Rows(queryVec, residentInt8!, residentScales!, candidateIndices)
                : cosineInt8Vecs(queryVec, fetched!);
        if (dx && denseUsable) this.applyDenseExp(dx, denseScoresCand, candidateChunks, candidateIndices, childBest, frame, queryVec);
        const cosineMs = performance.now() - cosineStart;

        // S2 fuse and rank, over settings-driven levers.
        const rankConfig = {
            ...DEFAULT_RANKING_CONFIG,
            alpha: this.settings.denseWeight,
            titleBoost: this.settings.navTitleBoost,
            // Read fresh each query, so a settings change needs no reindex. Overrides: see SearchOverride.
            recencyEpsilon: override?.epsilon ?? this.settings.recencyEpsilon,
            recencyHalfLifeDays: override?.halfLifeDays ?? this.settings.recencyHalfLifeDays,
            recencyKey: this.settings.recencyKey,
            createdProp: this.settings.createdProp,
            // Title-gate typo tolerance: a query token absent from the lexical index may match a title token within
            // the same FUZZY_BY_LENGTH budget as BM25 (fusion.ts TitleFuzzy).
            ...(this.settings.fuzzyEnabled && this.bm25Cache && {
                titleFuzzy: (tok: string) => {
                    const cache = this.bm25Cache;
                    if (!cache || cache.hasIndexedTerm(tok)) return 0;
                    return FUZZY_BY_LENGTH(tok) || 0;
                },
            }),
            // The alias dictionary BM25 used, so "lr ..." covers a "... Lightroom" title (fusion.ts TitleSynonyms).
            ...(titleSynonyms && { titleSynonyms }),
        };
        const fusionStart = performance.now();
        // Rank the FULL union, not a multiple of topK: one large note can fill a small pool and starve
        // dedupByPath of unique notes.
        const rankPoolSize = candidateChunks.length;
        const { results: rankedPool, breakdown } = rank(
            candidateChunks,
            denseScoresCand,
            new Float64Array(candidateBm25),
            cleanedQuery,
            rankPoolSize,
            rankConfig,
            // Theoretical bound from the same pass; fusion falls back to the empirical max when it is 0.
            bm25Bound,
        );
        const fusionMs = performance.now() - fusionStart;

        // ---- S3: dedup + snippet ----------------------------------------
        // Result floor (dense-stats.ts MatchScale): drops notes that match too weakly, without reordering the
        // rest. Skipped without a scale or a query vector. Must run before the topK cut: recency can rank a
        // weak note above a strong one, and a small-topK caller needs the next note that passes.
        const matchScale = denseUsable ? activeModelSpec(this.settings).matchScale : undefined;
        const results = matchScale
            ? dedupByPath(rankedPool, Infinity)
                .filter(r => passesMatchFloor(matchSignals(r, this.settings.navTitleBoost), matchScale))
                .slice(0, topK)
            : dedupByPath(rankedPool, topK);

        // rank() left content as a '' placeholder; fetch the bodies snippets and highlighting need.
        await this.hydrateBodies(results, rankedPool);

        // Display-only confidence: raw cosine relative to the corpus background. Never a ranking input. Stays
        // undefined when the index has no stats.
        const bgStats = await this.getDenseBgStats();
        if (bgStats) {
            for (const r of results) {
                r.ranking_signals.confidence = calibratedConfidence(
                    r.ranking_signals.denseRaw, bgStats.mean, bgStats.std);
            }
        }

        const snippetStart = performance.now();
        // IDF from the index that ranked these results, so the snippet window weights terms the same way.
        const passageTerms = buildPassageTerms(
            cleanedQuery, t => this.bm25Cache?.termDocFraction(t) ?? 0);
        // Display-only: may show a sibling chunk covering more of the query (display-chunk.ts). Rank, score and
        // signals stay the ranking chunk's.
        const displaySwaps = await this.selectDisplayChunks(results, rankedPool, passageTerms);
        const adv = await this.advPreviewStarts(cleanedQuery, results, passageTerms);
        results.forEach((r, i) => { r.snippet = makeSnippet(r.content, passageTerms, 200, adv?.starts.get(i)); });
        // Computed on the DISPLAYED chunk's heading, since that is where a jump lands (open-position.ts).
        attachOpenSignals(results, rankedPool, cleanedQuery, titleSynonyms);
        const snippetMs = performance.now() - snippetStart;

        // Telemetry. The raw top 5s are over the CANDIDATE set, before fusion.
        const rawDenseTop5 = topKByScore(denseScoresCand, candidateChunks, 5);
        const rawBm25Top5 = topKByScore(new Float64Array(candidateBm25), candidateChunks, 5);
        // The report renders 10 rows; verboseTrace keeps up to 50 for offline eval. The name `fusedTop50` stays
        // for log-schema stability.
        const traceDepth = this.settings.verboseTrace ? 50 : 10;
        const fusedTop50 = rankedPool.slice(0, traceDepth).map((r, i) => ({
            chunk_id: r.chunk_id,
            note_path: r.note_path,
            rank: i + 1,
            score: r.score,
            dense: r.ranking_signals.dense,
            denseRaw: r.ranking_signals.denseRaw,
            bm25: r.ranking_signals.bm25,
            recency: r.ranking_signals.recency,
            title_boost: r.ranking_signals.title_boost,
            title: r.title,
        }));

        const totalMs = performance.now() - t0;
        const entry: SearchEntry = {
            type: 'search',
            timestamp: new Date().toISOString(),
            query, topK,
            cleanedQuery, filters,
            idbReadMs: parseFloat(idbReadMs.toFixed(2)),
            binaryMs: parseFloat(binaryMs.toFixed(2)),
            selectFetchMs: parseFloat(selectFetchMs.toFixed(2)),
            alignMs: parseFloat(alignMs.toFixed(2)),
            queryEmbedMs: parseFloat(queryEmbedMs.toFixed(2)),
            iframeEmbedMs: parseFloat(iframeEmbedMs.toFixed(2)),
            ...(textOnly ? { textOnly: true } : {}),
            cosineMs: parseFloat(cosineMs.toFixed(2)),
            bm25Ms: parseFloat(bm25Ms.toFixed(2)),
            bm25CacheHit,
            fusionMs: parseFloat(fusionMs.toFixed(2)),
            snippetMs: parseFloat(snippetMs.toFixed(2)),
            totalMs: parseFloat(totalMs.toFixed(2)),
            totalChunks: orderedChunks.length,
            binaryTopN: caps.binary,
            bm25TopM: caps.bm25,
            recencyTopK: caps.recency,
            binaryCount,
            bm25Count,
            recencyCount,
            candidateUnionSize: candidateChunks.length,
            binaryCacheHit: binaryCacheHitFlag,
            rawDenseTop5,
            rawBm25Top5,
            fusedTop50,
            alpha: rankConfig.alpha,
            recencyWeight: rankConfig.recencyEpsilon,
            recencyKey: rankConfig.recencyKey,
            bm25Coverage: applyCoverage,
            prefixLastToken: this.settings.prefixLastToken,
            synonymExpansion: synEnabled,
            // Written only when on, so a 0 count means "on, but nothing fired".
            ...(synV2 && { synonymsV2: true, phraseMatesFired: phraseMates.length }),
            searchableProperties: this.settings.searchableProperties,
            headingsField: this.settings.headingsField,
            lexicalModel: useBm25f ? 'bm25f' : 'sum',
            ...(bfParams && {
                bm25fKnobs: {
                    title: bfParams.weights.title, aliases: bfParams.weights.aliases,
                    properties: bfParams.weights.properties, body: bfParams.weights.content, k1: bfParams.k1,
                },
            }),
            // 0 = no bound, so fusion used the empirical max. max(rawBm25)/bm25Bound is the lexical confidence.
            bm25Bound: parseFloat(bm25Bound.toFixed(4)),
            ...(displaySwaps.length > 0 && { displaySwaps }),
            ...(adv && { advPreviews: { asked: adv.asked, picked: adv.starts.size, ms: parseFloat(adv.ms.toFixed(2)) } }),
            searchId,
        };
        this.logSearch(entry);
        this.fillResidentInt8(frame);

        // Do NOT trigger catch-up here. An embed per keystroke lands on the iOS WebContent process at its
        // busiest and gets it killed; the plugin drains once the query settles or the
        // modal closes (main.ts onSearchActivity, onQueryInFlight).

        return { results, entry };
    }

    // Results don't wait for the log line: an append is three file calls, which cross the native bridge on
    // mobile. The logger orders appends and handles its own errors.
    private logSearch(entry: SearchEntry): void {
        void this.logger.append(entry).catch(() => {});
    }

    // Child-passage vectors for the DenseExp.child experiment, built in memory and never persisted.
    private childIndexes = new Map<string, ChildIndex>();
    private async ensureChildIndex(frame: ResidentFrame, spec: ChildSpec): Promise<ChildIndex> {
        const key = `${frame.generation}|${spec.min}|${spec.max}|${spec.over}`;
        const hit = this.childIndexes.get(key);
        if (hit) return hit;
        const bodies = await this.store.getBodiesMap(frame.orderedIds);
        const parent: number[] = [], quants: QuantVec[] = [], signs: Uint8Array[] = [];
        for (let i = 0; i < frame.orderedChunks.length; i++) {
            const m = frame.orderedChunks[i];
            if (m.lexicalOnly) continue;
            const parts = await childParts({ ...m, content: bodies.get(m.chunk_id) ?? '' } as Chunk, ts => this.embedder.tokenCounts(ts), spec);
            if (!parts.length) continue;
            const { vectors } = await this.embedder.embedBatch(parts.map(embedInput));
            for (const v of vectors) { const q = quantizeInt8(v); parent.push(i); quants.push(q); signs.push(signBitsFromInt8(q.q)); }
        }
        const d = frame.embDim, q = new Int8Array(quants.length * d), s = new Float64Array(quants.length);
        quants.forEach((v, j) => { q.set(v.q, j * d); s[j] = v.s; });
        const out: ChildIndex = { key, n: quants.length, parent: Int32Array.from(parent), q, s, packed: concatPacked(signs, frame.bytesPerVec) };
        this.childIndexes.set(key, out);
        console.log(`[seek] child index ${key}: ${out.n} vectors for ${new Set(parent).size} of ${frame.orderedChunks.length} chunks`);
        return out;
    }

    private noteMeans: { gen: number; row: Int32Array; vecs: Float32Array[] } | null = null;
    private applyDenseExp(
        dx: DenseExp, scores: Float64Array, chunks: ChunkMeta[], rows: number[],
        childBest: Float64Array | null, frame: ResidentFrame, qv: Float32Array,
    ): void {
        if (childBest) {
            const pen = dx.childPenalty ?? 0, m = dx.childMix ?? 0;
            for (let i = 0; i < scores.length; i++) {
                const c = childBest[rows[i]];
                if (c === -Infinity) continue;
                scores[i] = dx.childOnly ? c : (1 - m) * Math.max(scores[i], c - pen) + m * scores[i];
            }
        }
        if (dx.noteMean && frame.residentInt8 && frame.residentScales) {
            if (this.noteMeans?.gen !== frame.generation) {
                const d = frame.embDim, idx = new Map<string, number>(), vecs: Float32Array[] = [], row = new Int32Array(frame.orderedChunks.length);
                frame.orderedChunks.forEach((c, i) => {
                    let k = idx.get(c.note_path);
                    if (k === undefined) { k = vecs.length; idx.set(c.note_path, k); vecs.push(new Float32Array(d)); }
                    row[i] = k;
                    for (let j = 0; j < d; j++) vecs[k][j] += frame.residentInt8![i * d + j] * frame.residentScales![i];
                });
                for (const v of vecs) { let n = 0; for (const x of v) n += x * x; n = Math.sqrt(n) || 1; for (let j = 0; j < d; j++) v[j] /= n; }
                this.noteMeans = { gen: frame.generation, row, vecs };
            }
            const nm = this.noteMeans;
            for (let i = 0; i < scores.length; i++) scores[i] = (1 - dx.noteMean) * scores[i] + dx.noteMean * cosineScores(qv, [nm.vecs[nm.row[rows[i]]]])[0];
        }
        if (dx.second) {
            const by = new Map<string, number[]>();
            let mean = 0;
            chunks.forEach((c, i) => { mean += scores[i] / scores.length; const l = by.get(c.note_path); if (l) l.push(i); else by.set(c.note_path, [i]); });
            for (const l of by.values()) {
                if (l.length < 2) continue;
                l.sort((a, b) => scores[b] - scores[a]);
                scores[l[0]] += dx.second * Math.max(0, scores[l[1]] - mean);
            }
        }
    }

    // Stage-1 resident binary index, loaded once per generation. One contiguous buffer for cache-friendly
    // scoring (binary.ts concatPacked).
    private binaryIndex: {
        ids: string[];
        packed: Uint8Array;
        bytesPerVec: number;
        generation: number;
    } | null = null;

    // Returns true if served from cache, false if IDB was read.
    private async ensureBinaryIndex(expectedChunkCount: number): Promise<boolean> {
        if (
            this.binaryIndex &&
            this.binaryIndex.generation === this.coord.generation
        ) {
            return true;
        }
        const { ids, packed } = await this.store.listAllBinary();
        if (ids.length === 0) {
            // Empty vault or no binary rows; the caller treats null as "no candidates".
            this.binaryIndex = null;
            return false;
        }
        const bytesPerVec = packed[0].length;
        const concat = concatPacked(packed, bytesPerVec);
        this.binaryIndex = {
            ids,
            packed: concat,
            bytesPerVec,
            generation: this.coord.generation,
        };
        // A large divergence means a half-filled or corrupted index.
        if (Math.abs(ids.length - expectedChunkCount) > expectedChunkCount * 0.05) {
            console.warn(
                `[seek] binary index has ${ids.length} rows vs ${expectedChunkCount} chunks ` +
                `(>5% divergence) — consider Full reindex`,
            );
        }
        return false;
    }

    // Resident frame, cached per generation. Query-INDEPENDENT: filters apply as a mask downstream, never by
    // reshaping it. Row-space contract: see ResidentFrame. residentInt8 is null when the embeddings are
    // missing or inconsistent, over budget, or not filled yet (mobile); stage 2 then reads from IDB.
    private frameCache: ResidentFrame | null = null;

    // Corpus dense background (dense-stats.ts), cached per generation. DISPLAY-only confidence; null when
    // the index has no stats.
    private bgStatsCache: { mean: number; std: number } | null = null;
    private bgStatsGen = -1;

    private async getDenseBgStats(): Promise<{ mean: number; std: number } | null> {
        if (this.bgStatsGen === this.coord.generation) return this.bgStatsCache;
        const m = await this.store.getMeta();
        this.bgStatsCache = (m.bgMean != null && m.bgStd != null && m.bgStd > 0)
            ? { mean: m.bgMean, std: m.bgStd }
            : null;
        this.bgStatsGen = this.coord.generation;
        return this.bgStatsCache;
    }

    // Returns the resident frame, building it on a cache miss. null = no usable index.
    private async ensureFrame(): Promise<ResidentFrame | null> {
        // Wait out any delta: a multi-file delta isn't one transaction. Loop, since a new one can start before
        // we wake. During a full reindex currentDelta is null, so a partial read is allowed (queryable as it
        // fills).
        while (this.coord.currentDelta) { try { await this.coord.currentDelta; } catch { /* delta logged it */ } }
        if (this.frameCache && this.frameCache.generation === this.coord.generation) {
            return this.frameCache;
        }
        // One build per generation: a concurrent caller joins it instead of repeating the read.
        const generation = this.coord.generation;
        if (this.frameBuilding?.generation === generation) return this.frameBuilding.done;
        const done = this.buildFrame().finally(() => { if (this.frameBuilding?.done === done) this.frameBuilding = null; });
        this.frameBuilding = { generation, done };
        return done;
    }
    private frameBuilding: { generation: number; done: Promise<ResidentFrame | null> } | null = null;

    private async buildFrame(): Promise<ResidentFrame | null> {
        // A full reindex can COMPLETE during the awaits below, since it doesn't set currentDelta. Without the
        // re-checks, a frame built off the partial store would be stamped with the new generation and served
        // as fresh.
        const buildGeneration = this.coord.generation;
        const chunks = await this.store.listAllMeta();
        await this.ensureBinaryIndex(chunks.length);
        if (chunks.length === 0 || !this.binaryIndex) {
            // Index moved on mid-read: rebuild instead of caching.
            if (shouldDiscardPartialFrame(buildGeneration, this.coord.generation)) return this.ensureFrame();
            this.frameCache = null;
            return null;
        }
        const chunkByIdMap = new Map<string, ChunkMeta>();
        for (const c of chunks) chunkByIdMap.set(c.chunk_id, c);

        const rawIds = this.binaryIndex.ids;
        const rawPacked = this.binaryIndex.packed;
        const bytesPerVec = this.binaryIndex.bytesPerVec;

        const orderedChunks: ChunkMeta[] = [];
        const orderedIds: string[] = [];
        // One memcpy per surviving row; trimmed at the end.
        const filteredPacked = new Uint8Array(rawIds.length * bytesPerVec);
        let filteredCount = 0;
        for (let i = 0; i < rawIds.length; i++) {
            const c = chunkByIdMap.get(rawIds[i]);
            if (!c) continue;
            orderedChunks.push(c);
            orderedIds.push(rawIds[i]);
            filteredPacked.set(
                rawPacked.subarray(i * bytesPerVec, (i + 1) * bytesPerVec),
                filteredCount * bytesPerVec,
            );
            filteredCount++;
        }
        if (filteredCount < rawIds.length) {
            console.warn(`[seek] dropped ${rawIds.length - filteredCount} orphan binary rows (no chunk sibling) — index may be partially backfilled`);
        }
        const activePacked = filteredCount === rawIds.length
            ? rawPacked
            : filteredPacked.subarray(0, filteredCount * bytesPerVec);

        // Resident int8 rows aligned to orderedIds, so stage 2 needn't read IDB per keystroke. Over the memory
        // budget, don't read them at all: the fallback scores identically. Mobile never reads them here,
        // because the first search is waiting on this path; fillResidentInt8 loads them afterwards.
        // embDim is estimated from bytesPerVec, close enough for the budget.
        let resident: ReturnType<typeof buildResidentRerankBlock> = null;
        if (!isMobilePlatform() && residentInt8Enabled(orderedIds.length, bytesPerVec * 8)) {
            const { ids: embIds, vecs: embVecs } = await this.store.listAllEmbeddings();
            const embById = new Map<string, QuantVec>();
            for (let i = 0; i < embIds.length; i++) embById.set(embIds[i], embVecs[i]);
            resident = buildResidentRerankBlock(orderedIds, embById);
        } else {
            /* resident stays null: stage 2 reads candidates from IDB */
        }

        // The index moved on while assembling: discard and rebuild. Converges in one extra pass.
        if (shouldDiscardPartialFrame(buildGeneration, this.coord.generation)) return this.ensureFrame();
        this.frameCache = {
            orderedChunks, orderedIds, activePacked, bytesPerVec,
            residentInt8: resident ? resident.int8 : null,
            residentScales: resident ? resident.scales : null,
            embDim: resident ? resident.embDim : 0,
            // A cold build is dense and fully live; incremental deltas mutate these.
            validRows: new Array<boolean>(orderedChunks.length).fill(true),
            tombstoneCount: 0,
            // The generation this was BUILT against, never one that advanced during the awaits.
            generation: buildGeneration,
        };
        return this.frameCache;
    }

    // Mobile: load the resident int8 block in the background after a search has served its results. Paged,
    // with a yield between pages, so it never holds the thread and only one page of rows is alive at once.
    //
    // Gives up if the frame changes underneath; the next search starts over. An incomplete tier is not
    // retried for the same generation. Rows deleted since the frame was built may be missing, which is
    // fine because no search selects them.
    private residentFill: { generation: number; done: Promise<void> } | null = null;
    private static readonly RESIDENT_FILL_PAGE = 512;
    private fillResidentInt8(frame: ResidentFrame): void {
        if (!isMobilePlatform() || frame.residentInt8 || this.disposed) return;
        const n = frame.orderedIds.length, generation = frame.generation;
        if (this.residentFill?.generation === generation || !residentInt8Enabled(n, frame.bytesPerVec * 8)) return;
        const current = (): boolean => !this.disposed && this.frameCache === frame && frame.generation === generation
            && this.residentFill === fill;
        const run = async (): Promise<void> => {
            await cheapYield();                     // let the results paint first
            const rowOf = new Map<string, number>();
            frame.orderedIds.forEach((id, i) => { if (frame.validRows[i]) rowOf.set(id, i); });
            let int8: Int8Array | null = null, dim = 0, filled = 0;
            const scales = new Float64Array(n);
            for (let after: string | null = null; ;) {
                if (!current()) return;
                const page: { ids: string[]; vecs: QuantVec[] } = await this.store.getEmbeddingsPage(after, SearchOrchestrator.RESIDENT_FILL_PAGE);
                if (!current()) return;
                for (let k = 0; k < page.ids.length; k++) {
                    const row = rowOf.get(page.ids[k]);
                    if (row === undefined) continue;
                    const v = page.vecs[k];
                    if (!int8) { dim = v.q.length; int8 = new Int8Array(n * dim); }
                    if (v.q.length !== dim) return;
                    int8.set(v.q, row * dim);
                    scales[row] = v.s;
                    filled++;
                }
                if (page.ids.length < SearchOrchestrator.RESIDENT_FILL_PAGE) break;
                after = page.ids[page.ids.length - 1];
                await cheapYield();
            }
            if (!int8 || filled !== rowOf.size || !current()) return;
            frame.residentInt8 = int8;
            frame.residentScales = scales;
            frame.embDim = dim;
        };
        const fill = { generation, done: Promise.resolve() };
        this.residentFill = fill;
        fill.done = run().catch(e => { console.warn('[seek] resident int8 fill failed (searches keep reading candidates from IDB)', e); });
    }

    // Called with the model unload (mobile, idle or backgrounded), when memory matters more than the next
    // query's latency. The next search refills it.
    releaseResidentInt8(): void {
        this.residentFill = null;
        const frame = this.frameCache;
        if (!frame || !isMobilePlatform()) return;
        frame.residentInt8 = null;
        frame.residentScales = null;
        frame.embDim = 0;
    }

    // True if the resident BM25 cache matches the live generation and index shape. searchableProperties and
    // the headings field change the indexed fields, so flipping either forces a refit.
    private bm25CacheValid(orderedChunks: ChunkMeta[]): boolean {
        return !!(
            this.bm25Cache &&
            this.bm25CacheGeneration === this.coord.generation &&
            this.bm25CacheChunkCount === orderedChunks.length &&
            this.bm25CacheProps === this.settings.searchableProperties &&
            this.bm25CacheHeadings === (this.settings.headingsField || this.settings.boostedBm25)
        );
    }

    // Call after building the cache by fit or load. Drops the dictionaries derived from its frequencies.
    private bm25Saved = false;   // the store holds this exact index
    private stampBm25Cache(chunkCount: number): void {
        this.bm25Saved = false;
        this.bm25CacheGeneration = this.coord.generation;
        this.bm25CacheChunkCount = chunkCount;
        this.bm25CacheProps = this.settings.searchableProperties;
        this.bm25CacheHeadings = this.settings.headingsField || this.settings.boostedBm25;
        this.synonymCache = null;
        // linkPairCache is KEPT: it derives from metadataCache, not this index.
        this.phraseCache = null;
    }

    private async ensureBm25(orderedChunks: ChunkMeta[]): Promise<boolean> {
        const hit = this.bm25CacheValid(orderedChunks);
        if (!hit) {
            const propsEnabled = this.settings.searchableProperties;
            // The boostedBm25 preset boosts headings, which does nothing unless they are indexed.
            const headingsEnabled = this.settings.headingsField || this.settings.boostedBm25;
            // Attribute the refit's long tasks, the classic cold-start freeze.
            this.taskCtx?.push('bm25-warm');
            try {
                // The frame holds no bodies, so a refit reads them all; a snapshot load or warm cache avoids this.
                const bodies = await this.store.getBodiesMap(orderedChunks.map(c => c.chunk_id));
                // fitAsync yields with cheapYield, NOT the rIC pacer, because a search may be waiting. Assign the cache
                // only once complete: a partial index must never be visible to a concurrent search. fit throws if
                // orderedChunks has holes; the loader guarantees it doesn't.
                const built = await new MultiFieldBM25().fitAsync(orderedChunks, bodies,
                    { searchableProperties: propsEnabled, headingsField: headingsEnabled }, cheapYield);
                this.bm25Cache = built;
                this.stampBm25Cache(orderedChunks.length);
            } finally {
                this.taskCtx?.pop('bm25-warm');
            }
        }
        // BM25F needs one O(postings) sweep; pay it with the build, not in the first keystroke. Idempotent. A
        // per-query bm25f=true with the setting off builds it lazily.
        if (this.settings.bm25f) this.bm25Cache?.warmBm25f();
        if (this.settings.synonymExpansion && !this.synonymCache) {
            // Reads frequencies from the index just built.
            this.synonymCache = buildSynonymMap(orderedChunks, t => this.bm25Cache!.termDocFraction(t));
        }
        return hit;
    }

    // Phrase dictionary, built only when a search has synonymsV2 on; the first such search pays for it (warm
    // it before an A/B). Mines the in-memory metadataCache, which is empty until Obsidian resolves it:
    // inert, not wrong. Call after ensureBm25, so the synonym dictionary it reads is fresh.
    private ensurePhraseCache(): PhraseSynonymMap | null {
        if (!this.bm25Cache) return null;
        if (!this.linkPairCache) {
            this.linkPairCache = mineLinkPairsByPath(this.app, p => shouldIndexPath(this.app, this.settings, p));
        }
        if (!this.phraseCache) {
            this.phraseCache = buildPhraseMap(
                aggregateLinkPairs(this.linkPairCache.values()),
                t => this.bm25Cache!.termDocFraction(t),
                this.synonymCache ?? undefined,
            );
        }
        return this.phraseCache;
    }

    // Cold start: load a BM25 snapshot instead of refitting over all bodies (seconds on a phone). Local
    // store first, then a peer's published artifact. Concurrent callers join one load. If nothing loads the
    // cache stays cold and the caller refits. Callers must guard on bm25CacheValid.
    //
    // Snapshots are accepted on analyzer/model/dim/shape only (bm25StampMatches), so one may be older than
    // the frame: postings of deleted chunks are skipped when scoring, and missing chunks are added here.
    //
    // `exact`: accept only a local snapshot saved after the last commit. A tolerant load can miss a
    // metadata-only change (same id, new tags), which a phone accepts to avoid a refit.
    private bm25Loading: { generation: number; done: Promise<void> } | null = null;
    private loadBm25(orderedChunks: ChunkMeta[], exact = false): Promise<void> {
        const generation = this.coord.generation;
        if (this.bm25Loading?.generation === generation) return this.bm25Loading.done;
        const done = (async () => {
            const local = await this.readLocalBm25(orderedChunks, exact);
            const bm = local ?? (exact ? null : await this.readCrossDeviceBm25(orderedChunks));
            if (!bm) return;
            const missing = bm.missingRows();
            if (missing.length > orderedChunks.length * SearchOrchestrator.BM25_FILL_MAX_SHARE) return;
            if (missing.length > 0) {
                const bodies = await this.store.getBodiesMap(missing.map(r => orderedChunks[r].chunk_id));
                for (const r of missing) bm.fillMissing(orderedChunks[r], bodies.get(orderedChunks[r].chunk_id) ?? '');
            }
            // The index moved on while reading: these rows describe the old frame.
            if (this.coord.generation !== generation || this.bm25CacheValid(orderedChunks)) return;
            this.bm25Cache = bm;
            this.stampBm25Cache(orderedChunks.length);
            this.bm25Saved = local !== null && missing.length === 0;
            // Save what was fetched or filled in, once things are quiet.
            if (!this.bm25Saved) this.maybePersistResidentBm25();
        })().catch(e => {
            // Stay cold; ensureBm25 refits.
            console.warn('[seek] persisted BM25 load failed (refitting)', e);
        }).finally(() => { if (this.bm25Loading?.done === done) this.bm25Loading = null; });
        this.bm25Loading = { generation, done };
        return done;
    }
    private static readonly BM25_FILL_MAX_SHARE = 0.25;   // above this a refit is cleaner and no slower

    private bm25IndexShape(): { searchableProperties: boolean; headingsField: boolean } {
        return { searchableProperties: this.settings.searchableProperties, headingsField: this.settings.headingsField || this.settings.boostedBm25 };
    }

    // Persistable once the index is whole: a finished pass (lastIndexedAt), or a device filled from the
    // sidecar, which has a chunkerVersion but never ran a pass. Not during a rebuild.
    private bm25Persistable(meta: MetaConfig): boolean {
        return !this.reindexJob && (!!meta.lastIndexedAt || meta.chunkerVersion !== undefined);
    }

    private async readLocalBm25(orderedChunks: ChunkMeta[], exact: boolean): Promise<MultiFieldBM25 | null> {
        const rec = await this.store.getBm25();
        if (!rec?.packed) return null;
        const meta = await this.store.getMeta();
        const live = buildBm25Stamp(meta, orderedChunks.length, this.settings);
        if (!this.bm25Persistable(meta) || !bm25StampMatches(rec.stamp, live)) return null;
        if (exact && (rec.stamp as Bm25PersistStamp).lastIndexedAt !== live.lastIndexedAt) return null;
        try {
            return new MultiFieldBM25().fromPacked(rec.packed, orderedChunks, this.bm25IndexShape());
        } catch (e) {
            console.warn('[seek] local BM25 snapshot unusable', e);
            return null;
        }
    }

    // A peer's published artifact, for a device with no local snapshot (fresh install, iOS eviction). Needs
    // a populated frame, not a local full reindex. Tries producers freshest first and skips those without
    // a loadable file: mobile never writes one, and a file can be torn.
    private async readCrossDeviceBm25(orderedChunks: ChunkMeta[]): Promise<MultiFieldBM25 | null> {
        const dir = this.coord.dir;
        if (!this.coord.sidecarOn() || !gzipAvailable() || !dir || orderedChunks.length === 0) return null;
        const adapter = this.app.vault.adapter;
        const live = buildBm25Stamp(await this.store.getMeta(), orderedChunks.length, this.settings);
        for (const dev of await rankAcceptedProducers(adapter, dir, expectationFor(), { completeOnly: true })) {
            try {
                const bytes = await adapter.readBinary(bm25PathFor(dir, dev)).catch(() => null);
                if (!bytes) continue;
                const { packed, extra } = packedFromBytes(await gunzipToBuffer(bytes));
                if (!bm25StampMatches(extra.stamp, live)) continue;
                return new MultiFieldBM25().fromPacked(packed, orderedChunks, this.bm25IndexShape());
            } catch (e) {
                console.warn(`[seek] cross-device BM25 load from ${dev} failed, trying next`, e);
            }
        }
        return null;
    }

    // Persist the BM25 index so the next cold start can skip the fit. Best-effort.
    private async persistBm25(orderedChunks: ChunkMeta[]): Promise<void> {
        try {
            const bm = this.bm25Cache;
            if (!bm) return;
            const meta = await this.store.getMeta();
            if (!this.bm25Persistable(meta)) return;
            const packed = bm.toPacked();
            if (!packed) return;
            const generation = this.coord.generation;
            await this.store.putBm25(packed, buildBm25Stamp(meta, orderedChunks.length, this.settings));
            if (this.bm25Cache === bm && this.coord.generation === generation) this.bm25Saved = true;
        } catch (e) {
            console.warn('[seek] BM25 persist failed (cold start will refit)', e);
        }
    }

    // Publish this device's gzipped BM25 snapshot to the sidecar, so a fresh or evicted peer loads it instead
    // of refitting. Desktop only: mobile must not write a multi-MB file while it can be killed for memory.
    // Best-effort. Consumers validate the stamp.
    //
    // Runs after a full reindex, and after any warm whose build would refuse the published file, or an
    // analyzer change would leave every phone refitting until the next full reindex.
    private async emitCrossDeviceBm25(orderedChunks: ChunkMeta[], afterFullPass: boolean): Promise<void> {
        if (!this.coord.sidecarOn() || isMobilePlatform() || !gzipAvailable()) return;
        if (this.reindexJob) return;   // a partial BM25 must not be published
        const dir = this.coord.dir, bm = this.bm25Cache;
        if (!dir || !bm) return;
        try {
            const meta = await this.store.getMeta();
            if (!meta.lastIndexedAt) return;
            const stamp = buildBm25Stamp(meta, orderedChunks.length, this.settings);
            // clearDevice removes the file but not the stamp, hence the exists check.
            if (!afterFullPass && bm25StampMatches(await this.store.getBm25Published(), stamp)
                && await this.app.vault.adapter.exists(bm25PathFor(dir, this.logger.deviceId))) return;
            const packed = bm.toPacked();
            if (!packed) return;
            const gz = await gzipBytes(packedToBytes(packed, { stamp }));
            const adapter = this.app.vault.adapter;
            // writeBinary doesn't create parent dirs, and this can run before any shard write made the dir.
            await ensureDir(adapter, dir);
            await writeBytesAtomic(adapter, bm25PathFor(dir, this.logger.deviceId), gz);
            await this.store.putBm25Published(stamp);
            const legacy = legacyBm25PathFor(dir, this.logger.deviceId);
            if (await adapter.exists(legacy)) await adapter.remove(legacy);
        } catch (e) {
            await this.logger.appendError('emitCrossDeviceBm25', e).catch(() => {});
        }
    }

    // Throttled re-persist of the resident BM25 index, so an incremental patch doesn't leave the disk copy
    // stale. Needs no model or body read, so it is safe on cold mobile. The throttle limits write volume;
    // staleness between writes is harmless, since the load tolerates it.
    private lastBm25PersistMs = Number.NEGATIVE_INFINITY;
    private static readonly BM25_PERSIST_THROTTLE_MS = 30_000;
    private maybePersistResidentBm25(): void {
        const rf = this.frameCache;
        if (!rf || rf.generation !== this.coord.generation) return;
        if (!this.bm25CacheValid(rf.orderedChunks)) return;
        const now = performance.now();
        const wait = this.lastBm25PersistMs + SearchOrchestrator.BM25_PERSIST_THROTTLE_MS - now;
        if (wait > 0) {
            // One trailing write, so the saved index reflects the last commit of a burst.
            this.bm25PersistTimer ??= window.setTimeout(() => {
                this.bm25PersistTimer = null;
                if (!this.disposed) this.maybePersistResidentBm25();
            }, wait);
            return;
        }
        this.lastBm25PersistMs = now;
        // Serializing is one synchronous O(index) block, so run it in an idle slot when the window is visible.
        // The guards above are stale by then, so the callback re-checks disposal and generation. The throttle
        // keeps at most one pending, and dispose() cancels it.
        const run = (): void => {
            this.pendingPersistIdle = null;
            if (this.disposed) return;
            const live = this.frameCache;
            if (!live || live.generation !== this.coord.generation) return;
            void this.persistBm25(live.orderedChunks);
        };
        if (typeof activeDocument === 'undefined' || activeDocument.hidden) {
            run();
            return;
        }
        if (typeof requestIdleCallback !== 'function') {   // WKWebView has no rIC: never inside the search that got us here
            window.setTimeout(run, 1500);
            return;
        }
        this.pendingPersistIdle = requestIdleCallback(() => run(), { timeout: 5000 });
    }
    private pendingPersistIdle: number | null = null;
    private bm25PersistTimer: number | null = null;

    // Rebuild the query caches after an index mutation, so the next search doesn't pay for it. Correctness
    // never depends on this: it uses the same ensureFrame/ensureBm25 as search, and a delta landing
    // mid-warm bumps the generation, which fails the stale build's check.
    //
    // Cold mobile (model unloaded) must NOT run the eager build: reading every body freezes the phone. It
    // only re-persists an already warm cache. When the modal opens, the user is about to query, so it
    // loads snapshots but still never fits.
    private warming = false;
    // The search modal is about to run a debounced query: wake the GPU for its embed.
    warmEmbedder(): void { this.embedder.warm(); }

    async warmCaches(trigger: string): Promise<void> {
        // Safe to return: invalidateBm25Cache() bumps the generation BEFORE its paired warmCaches(), so the warm
        // in flight sees it in its loop guard and rebuilds.
        if (this.warming) return;
        // Load only on cold mobile; see the method comment.
        const loadOnly = isMobilePlatform() && !this.embedder.loaded;
        const coldStart = trigger === 'modal-open' || trigger === 'model-load';
        if (loadOnly && trigger !== 'modal-open') {
            // Persist if resident, never build.
            this.maybePersistResidentBm25();
            return;
        }
        this.warming = true;
        // Record what asked for the rebuild.
        this.forensics?.beat('bm25-warm-start', { trigger });
        try {
            // Loop until the cache matches the LIVE generation: an invalidation can land during ensureFrame's IDB
            // reads. Deltas are serialized and debounced, so this converges.
            let warmedChunks: ChunkMeta[] | null = null;
            do {
                const frame = await this.ensureFrame();
                if (!frame) break;
                if (coldStart && !this.bm25CacheValid(frame.orderedChunks)) await this.loadBm25(frame.orderedChunks, !isMobilePlatform());
                if (loadOnly && !this.bm25CacheValid(frame.orderedChunks)) return;   // nothing to load: the query decides
                await this.ensureBm25(frame.orderedChunks);
                if (loadOnly) return;
                warmedChunks = frame.orderedChunks;
            } while (this.bm25CacheGeneration !== this.coord.generation);
            // Fire-and-forget; persistBm25 checks the index is whole and handles its own errors.
            if (warmedChunks && this.bm25CacheGeneration === this.coord.generation) {
                if (!this.bm25Saved) void this.persistBm25(warmedChunks);
                // Deltas don't republish: the consumer fills in what the file predates.
                void this.emitCrossDeviceBm25(warmedChunks, trigger === 'full-reindex');
            }
        } catch (e) {
            // Never throw; the next search rebuilds lazily.
            console.warn('[seek] cache re-warm failed (next search rebuilds lazily)', e);
        } finally {
            this.warming = false;
        }
    }

    // Results come from body-less frame rows, so fetch their bodies for makeSnippet and the modal's
    // click-time highlight. `pool` lets the same read bring the siblings selectDisplayChunks compares next.
    private async hydrateBodies(results: ScoredChunk[], pool: ScoredChunk[] = []): Promise<void> {
        if (results.length === 0) return;
        const siblings = [...this.displaySiblings(results, pool).values()].flat();
        const bodies = await this.bodiesOf([...results, ...siblings].map(c => c.chunk_id));
        for (let i = 0; i < results.length; i++) results[i].content = bodies[i] ?? '';
    }

    // Bodies of recently shown chunks: consecutive keystrokes mostly show the same notes. A chunk_id hashes
    // its own text, so an entry can't go stale. Bounded by count.
    private bodyCache = new Map<string, string>();
    private static readonly BODY_CACHE_MAX = 512;
    private async bodiesOf(ids: string[]): Promise<Array<string | null>> {
        const cache = this.bodyCache;
        const found = new Map<string, string>();
        const missing: string[] = [];
        for (const id of new Set(ids)) {
            const hit = cache.get(id);
            if (hit === undefined) { missing.push(id); continue; }
            found.set(id, hit);
            cache.delete(id);           // re-insert: most recent last
            cache.set(id, hit);
        }
        if (missing.length > 0) {
            const bodies = await this.store.getBodiesByIds(missing);
            missing.forEach((id, i) => {
                const body = bodies[i];
                if (body == null) return;
                found.set(id, body);
                cache.set(id, body);
            });
            while (cache.size > SearchOrchestrator.BODY_CACHE_MAX) cache.delete(cache.keys().next().value as string);
        }
        return ids.map(id => found.get(id) ?? null);
    }

    // Per result note, its other chunks that ranked in the top DISPLAY_POOL_DEPTH.
    private displaySiblings(results: ScoredChunk[], rankedPool: ScoredChunk[]): Map<string, ScoredChunk[]> {
        const byPath = new Map<string, ScoredChunk[]>();
        for (const r of results) if (!r.note_path.endsWith('.base')) byPath.set(r.note_path, []);
        const rankIds = new Set(results.map(r => r.chunk_id));
        for (const c of rankedPool.slice(0, DISPLAY_POOL_DEPTH)) if (!rankIds.has(c.chunk_id)) byPath.get(c.note_path)?.push(c);
        return byPath;
    }

    // Replace each result in place with its display chunk (display-chunk.ts). Skips .base results: their
    // heading_path selects which view opens. A swapped row keeps the ranking chunk's score and signals,
    // and records its id in rank_chunk_id for click telemetry.
    private async selectDisplayChunks(
        results: ScoredChunk[],
        rankedPool: ScoredChunk[],
        terms: PassageTerm[],
    ): Promise<Array<{ note_path: string; rank_chunk_id: string; display_chunk_id: string }>> {
        const swaps: Array<{ note_path: string; rank_chunk_id: string; display_chunk_id: string }> = [];
        if (terms.length === 0) return swaps;
        const byPath = this.displaySiblings(results, rankedPool);
        const need = [...byPath.values()].flat();
        if (need.length === 0) return swaps;
        const bodies = await this.bodiesOf(need.map(c => c.chunk_id));   // already read by hydrateBodies
        // A sibling with no stored body would win on its heading alone, then render an empty snippet.
        const sibs = new Map<string, ScoredChunk>();
        need.forEach((c, i) => { const b = bodies[i]; if (b != null) sibs.set(c.chunk_id, { ...c, content: b }); });
        for (let i = 0; i < results.length; i++) {
            const r = results[i];
            const pool = byPath.get(r.note_path);
            if (!pool) continue;
            const siblings = pool.flatMap(c => sibs.get(c.chunk_id) ?? []);
            const d = pickDisplayChunk(r, siblings, terms, snippetPlainText);
            if (d === r) continue;
            results[i] = { ...d, score: r.score, ranking_signals: r.ranking_signals, rank_chunk_id: r.chunk_id };
            swaps.push({ note_path: r.note_path, rank_chunk_id: r.chunk_id, display_chunk_id: d.chunk_id });
        }
        return swaps;
    }

    // Adv previews (table-preview.ts): result index → where its preview starts, for the
    // results whose keyword match is weak. null = none is. Never throws and never waits
    // past TABLE_SCORE_TIMEOUT_MS: a result left out keeps its keyword preview.
    private async advPreviewStarts(
        query: string, results: ScoredChunk[], terms: PassageTerm[],
    ): Promise<{ asked: number; starts: Map<number, number>; ms: number } | null> {
        const t0 = performance.now();
        const plan = planTablePreviews(
            query, results.map(r => snippetPlainText(r.content)), terms, t => this.bm25Cache?.termDocFraction(t) ?? 0);
        if (!plan) return null;
        let timer: ReturnType<typeof setTimeout> | undefined;
        const late = new Promise<null>(res => { timer = setTimeout(() => res(null), TABLE_SCORE_TIMEOUT_MS); });
        const ask = async () => { try { return await this.embedder.tableScores(plan.request); } catch { return null; } };
        const scores = await Promise.race([ask(), late]);
        clearTimeout(timer);
        return {
            asked: plan.targets.length,
            starts: scores ? pickTableSentences(plan, scores) : new Map<number, number>(),
            ms: performance.now() - t0,
        };
    }

    private topByRecency(chunks: ChunkMeta[], k: number, mask?: boolean[] | null): number[] {
        // Must use the same recencyDate accessor as the ranker, or this arm admits notes the ranker scores as
        // old. NaN = no parseable date = not eligible. Order: date desc, index asc.
        return topNOfScores(this.recencyDates(chunks), k, mask, -Infinity);
    }

    // Every row's recency date in ms, parsed once per generation and date setting, since parsing them per
    // keystroke grows with the corpus. Keyed on the array too: a search still holding a replaced frame
    // must not leave that frame's row order behind under the new generation.
    private recencyDatesCache: { chunks: ChunkMeta[]; generation: number; key: string; dates: Float64Array } | null = null;
    private recencyDates(chunks: ChunkMeta[]): Float64Array {
        const { recencyKey, createdProp } = this.settings;
        const key = `${recencyKey}|${createdProp}`;
        const hit = this.recencyDatesCache;
        if (hit && hit.chunks === chunks && hit.generation === this.coord.generation && hit.key === key && hit.dates.length === chunks.length) return hit.dates;
        const dates = new Float64Array(chunks.length);
        for (let i = 0; i < chunks.length; i++) {
            // parseDateMs, as the scorer and browseOrder do: a wrapped `[[2026-12-20]]` has a date in all three.
            dates[i] = parseDateMs(recencyDate(chunks[i], recencyKey, createdProp)) ?? NaN;
        }
        this.recencyDatesCache = { chunks, generation: this.coord.generation, key, dates };
        return dates;
    }

    private emptySearchEntry(
        query: string,
        cleanedQuery: string,
        filters: QueryFilters | null,
        topK: number,
        searchId: string,
        idbReadMs: number,
        totalMs: number,
    ): SearchEntry {
        return {
            type: 'search',
            timestamp: new Date().toISOString(),
            query, topK,
            cleanedQuery, filters,
            idbReadMs: parseFloat(idbReadMs.toFixed(2)),
            binaryMs: 0,
            selectFetchMs: 0,
            alignMs: 0,
            queryEmbedMs: 0, iframeEmbedMs: 0,
            cosineMs: 0,
            bm25Ms: 0, bm25CacheHit: false,
            fusionMs: 0, snippetMs: 0,
            totalMs: parseFloat(totalMs.toFixed(2)),
            totalChunks: 0,
            binaryTopN: POOL_FLOORS.binary,
            bm25TopM: POOL_FLOORS.bm25,
            recencyTopK: POOL_FLOORS.recency,
            binaryCount: 0, bm25Count: 0, recencyCount: 0,
            candidateUnionSize: 0,
            binaryCacheHit: false,
            rawDenseTop5: [], rawBm25Top5: [], fusedTop50: [],
            alpha: this.settings.denseWeight,
            recencyWeight: this.settings.recencyEpsilon,
            recencyKey: this.settings.recencyKey,
            searchId,
        };
    }

    // BM25 cache; validity rule in bm25CacheValid.
    private bm25Cache: MultiFieldBM25 | null = null;
    private bm25CacheGeneration = -1;
    private bm25CacheChunkCount = -1;
    private bm25CacheProps = false;    // index shape the cache was fit with
    private bm25CacheHeadings = false;

    // Alias synonym dictionary (synonyms.ts). Built with the BM25 cache, whose frequencies it reads, and
    // only when synonymExpansion is on.
    private synonymCache: SynonymMap | null = null;

    // Phrase dictionaries, built by ensurePhraseCache only when synonymsV2 is on. phraseCache reads BM25
    // frequencies, so stampBm25Cache nulls it. linkPairCache (note path -> its piped link pairs) comes
    // from app.metadataCache, so a re-stamp keeps it and applyDelta patches the touched paths; only
    // invalidateBm25Cache drops it.
    private phraseCache: PhraseSynonymMap | null = null;
    private linkPairCache: Map<string, LinkPairCount[]> | null = null;

    // Per-field boosts, applied at query time; the index doesn't depend on them.
    private bm25FieldBoosts(): Record<string, number> {
        // BM25F ignores these, so under BM25F the preset only forces heading indexing (ensureBm25).
        if (!this.settings.boostedBm25) return DEFAULT_FIELD_BOOSTS;
        // "Boosted BM25" preset: lift the name and structure fields, trim noisy tags.
        return { ...DEFAULT_FIELD_BOOSTS, aliases: 9.0, tags: 2.0, headings: 4.0 };
    }

    // Invalidates EVERY query cache, not just BM25: they all follow the shared generation.
    invalidateBm25Cache(): void {
        this.bm25Cache = null;
        this.bm25CacheGeneration = -1;
        this.bm25CacheChunkCount = -1;
        this.synonymCache = null;
        this.phraseCache = null;
        this.linkPairCache = null;
        this.binaryIndex = null;
        this.recencyDatesCache = null;
        this.bodyCache.clear();
        this.residentFill = null;
        // The generation bump already invalidates the frame; this frees its memory now.
        this.frameCache = null;
        this.coord.bumpGeneration();
    }
}

// Whether a candidate's stored vector is usable (storedDim undefined = no row). If not, rank it as
// lexicalOnly instead of dropping it, since BM25 may have ranked it first. Returns a COPY then: the
// orderedChunks entry is shared across queries and must never be mutated.
export function alignCandidate(
    ch: ChunkMeta,
    storedDim: number | undefined,
    queryDim: number,
): ChunkMeta {
    return storedDim === queryDim ? ch : { ...ch, lexicalOnly: true };
}

// Resident int8 block for a frame: block row j = orderedIds[j] = activePacked row j. null when the
// store is empty or any row lacks a same-dim embedding; the caller then reads from IDB.
// Scales are Float64, NOT Float32: rounding them would make scores differ from the on-disk {q,s} path.
export function buildResidentRerankBlock(
    orderedIds: string[],
    embById: Map<string, QuantVec>,
): { int8: Int8Array; scales: Float64Array; embDim: number } | null {
    const n = orderedIds.length;
    if (n === 0) return null;
    const first = embById.get(orderedIds[0]);
    const embDim = first ? first.q.length : 0;
    if (embDim === 0) return null;
    const int8 = new Int8Array(n * embDim);
    const scales = new Float64Array(n);
    for (let j = 0; j < n; j++) {
        const qv = embById.get(orderedIds[j]);
        if (!qv || qv.q.length !== embDim) return null;   // all or nothing
        int8.set(qv.q, j * embDim);
        scales[j] = qv.s;
    }
    return { int8, scales, embDim };
}

// The query-time row space. Row i is orderedChunks[i], orderedIds[i], activePacked[i*bytesPerVec..],
// residentInt8[i*embDim..], residentScales[i], validRows[i], and the row BM25's idToIdx gives that id.
// One index joins them all, so appendFrameRows/tombstoneFrameRows must change in lockstep with
// MultiFieldBM25.add/removeExact. tombstoneCount = rows with validRows false, awaiting compaction.
export interface ResidentFrame {
    orderedChunks: ChunkMeta[];
    orderedIds: string[];
    activePacked: Uint8Array;
    bytesPerVec: number;
    residentInt8: Int8Array | null;
    residentScales: Float64Array | null;
    embDim: number;
    validRows: boolean[];
    tombstoneCount: number;
    generation: number;
}

// Exhaustive float-query x int8-doc dot product over a contiguous block.
export function dotAll(q: Float32Array, docs: Int8Array, scales: Float64Array): Float64Array {
    const d = q.length, n = scales.length, out = new Float64Array(n);
    for (let i = 0, o = 0; i < n; i++, o += d) {
        let a = 0, b = 0, c = 0, e = 0;
        for (let j = 0; j < d; j += 4) {
            a += q[j] * docs[o + j]; b += q[j + 1] * docs[o + j + 1];
            c += q[j + 2] * docs[o + j + 2]; e += q[j + 3] * docs[o + j + 3];
        }
        out[i] = (a + b + c + e) * scales[i];
    }
    return out;
}

// One committed chunk's data, as needed to append it to the live frame and BM25 index.
export interface DeltaAdd {
    chunk: Chunk;       // content feeds BM25's body, the rest is frame meta
    q: QuantVec;        // resident block row
    bin: Uint8Array;    // sign bits (activePacked row)
}

// Full ChunkMeta equality. JSON compare works because both sides come from the chunker and structured
// clone preserves key order. A false "changed" only costs a cheap meta patch.
export function chunkMetaEqual(a: ChunkMeta, b: ChunkMeta): boolean {
    return JSON.stringify(a) === JSON.stringify(b);
}

// Append committed chunks and their tiers to a change-set. Shared by commitFile and the sidecar
// hydrate. chunks[i] aligns with tiers[i].
export function pushDeltaAdds(sink: DeltaAdd[], chunks: Chunk[], tiers: { q: QuantVec; bin: Uint8Array }[]): void {
    for (let i = 0; i < chunks.length; i++) {
        sink.push({ chunk: chunks[i], q: tiers[i].q, bin: tiers[i].bin });
    }
}

// Drop adds whose id is already live in BM25, or repeated in the batch. After an IDB/cache divergence
// (crash, partial commit) a hydrate can re-add ids the live index holds; MiniSearch THROWS on a
// duplicate id, which would abort applyDelta mid-patch on every reconcile.
//
// Skipping is safe because a chunk_id hashes its content, so a live id means the same chunk. MUST run
// AFTER the removes, or an edit re-committing the same id is dropped. Feed the SAME list to bm.add and
// appendFrameRows, or the row spaces diverge.
export function freshDeltaAdds(adds: DeltaAdd[], isLive: (id: string) => boolean): DeltaAdd[] {
    const out: DeltaAdd[] = [];
    const seen = new Set<string>();
    for (const a of adds) {
        const id = a.chunk.chunk_id;
        if (seen.has(id) || isLive(id)) continue;
        seen.add(id);
        out.push(a);
    }
    return out;
}

// Strip body text for the frame (mirrors index-store.stripContent).
function frameMetaOf(c: Chunk): ChunkMeta {
    const { content, ...meta } = c;
    void content;
    return meta;
}

// Append committed chunks to a live frame IN PLACE, reallocating once per burst. The binary and metadata
// tiers must always grow, or the binary scan's rows shift against the frame. The int8 block grows only
// if present, and may slightly exceed its budget until the next rebuild. Rows are numbered in array
// order, matching MultiFieldBM25.add.
export function appendFrameRows(frame: ResidentFrame, adds: DeltaAdd[]): void {
    if (adds.length === 0) return;
    const oldRows = frame.orderedIds.length;
    const k = adds.length;
    const bpv = frame.bytesPerVec;

    const newPacked = new Uint8Array((oldRows + k) * bpv);
    newPacked.set(frame.activePacked.subarray(0, oldRows * bpv), 0);
    for (let j = 0; j < k; j++) newPacked.set(adds[j].bin, (oldRows + j) * bpv);
    frame.activePacked = newPacked;

    if (frame.residentInt8 && frame.residentScales) {
        const d = frame.embDim;
        const newInt8 = new Int8Array((oldRows + k) * d);
        newInt8.set(frame.residentInt8.subarray(0, oldRows * d), 0);
        const newScales = new Float64Array(oldRows + k);
        newScales.set(frame.residentScales.subarray(0, oldRows), 0);
        for (let j = 0; j < k; j++) {
            newInt8.set(adds[j].q.q, (oldRows + j) * d);
            newScales[oldRows + j] = adds[j].q.s;
        }
        frame.residentInt8 = newInt8;
        frame.residentScales = newScales;
    }

    for (let j = 0; j < k; j++) {
        frame.orderedChunks.push(frameMetaOf(adds[j].chunk));
        frame.orderedIds.push(adds[j].chunk.chunk_id);
        frame.validRows.push(true);
    }
}

// Mark rows not live. Their bytes stay as holes that validRows masks out. Idempotent and
// bounds-checked, so a stale or repeated row can't skew tombstoneCount.
export function tombstoneFrameRows(frame: ResidentFrame, rows: number[]): void {
    for (const row of rows) {
        if (row >= 0 && row < frame.validRows.length && frame.validRows[row]) {
            frame.validRows[row] = false;
            frame.tombstoneCount++;
        }
    }
}

// Live rows AND the optional filter. undefined ONLY when fully live and unfiltered; callers test
// `!mask ||`, so a frame with tombstones must always return a mask.
export function buildSelectionMask(
    orderedChunks: ChunkMeta[],
    validRows: boolean[],
    tombstoneCount: number,
    matcher: ((c: ChunkMeta) => boolean) | null,
): boolean[] | undefined {
    if (!matcher && tombstoneCount === 0) return undefined;
    const n = orderedChunks.length;
    const mask = new Array<boolean>(n);
    for (let i = 0; i < n; i++) {
        mask[i] = validRows[i] && (matcher ? matcher(orderedChunks[i]) : true);
    }
    return mask;
}

// Rebuild densely once this fraction of rows are tombstones.
export const COMPACTION_TOMBSTONE_FRACTION = 0.25;
// Rows sampled by frameBm25Coherent.
export const COHERENCE_SAMPLES = 8;
// A drift that trips again within this window of the last rebuild counts as persistent: the re-warm is
// suppressed, or one bad delta loops on rebuilds.
export const COHERENCE_DRIFT_COOLDOWN_MS = 30_000;

// Pure decision for that breaker, split out for tests. invalidate is ALWAYS true: a mismatched
// frame/BM25 must never serve. warm is allowed once the cooldown has passed.
export function coherenceDriftDecision(
    now: number, lastWarmAt: number, cooldownMs: number,
): { invalidate: boolean; warm: boolean } {
    return { invalidate: true, warm: now - lastWarmAt >= cooldownMs };
}

// True = discard and rebuild the frame: the index generation advanced while it was being assembled, so
// it may be partial. Split out for tests.
export function shouldDiscardPartialFrame(buildGen: number, currentGen: number): boolean {
    return currentGen !== buildGen;
}

// Whether to escalate drift recovery for this index state. Keyed on generation: a degraded index trips
// drift on every keystroke, so escalate once and re-arm only when the index changes. health is for
// the caller's UI and deliberately not consulted.
export interface DriftRecoveryState {
    running: boolean;
    health: 'healthy' | 'recovering' | 'degraded';
    lastRecoveryGen: number;   // generation last escalated for; -1 = never
    currentGen: number;
}
export function driftRecoveryDecision(s: DriftRecoveryState): { schedule: boolean } {
    if (s.running) return { schedule: false };
    if (s.currentGen === s.lastRecoveryGen) return { schedule: false };
    return { schedule: true };
}

// The BM25 surface the drift detector reads; an interface so it can be tested without an engine.
export interface RowSpaceProbe {
    readonly size: number;       // rows including tombstones (== frame.orderedChunks.length)
    readonly liveCount: number;  // rows not tombstoned
    rowOf(id: string): number | undefined;
}

// Do the frame and BM25 agree on row numbering? One index addresses both at query time, so a drift
// returns plausible but wrong scores with no error. O(1) count checks plus a sampled id-to-row check
// (every row when full). On false the caller must drop the caches and rebuild.
export function frameBm25Coherent(frame: ResidentFrame, probe: RowSpaceProbe, full = false): boolean {
    const n = frame.orderedChunks.length;
    if (probe.size !== n) return false;
    if (frame.orderedIds.length !== n || frame.validRows.length !== n) return false;
    if (probe.liveCount !== n - frame.tombstoneCount) return false;
    if (n === 0) return true;
    // Live rows only; tombstones have no BM25 entry.
    const samples = full ? n : Math.min(COHERENCE_SAMPLES, n);
    for (let s = 0; s < samples; s++) {
        const i = full ? s : Math.floor((s * (n - 1)) / Math.max(1, samples - 1));
        if (!frame.validRows[i]) continue;
        if (probe.rowOf(frame.orderedIds[i]) !== i) return false;
    }
    return true;
}

// Identity of a persisted BM25 index: what must match to load it instead of refitting. analyzerVersion is
// a build-time hash of the analyzer sources; it must gate because a loaded index keeps its OWN postings
// but uses the CURRENT analyzer, unchecked. lastIndexedAt and chunkCount are written but not gated
// (see bm25StampMatches). Don't gate on generation: it resets every process.
export interface Bm25PersistStamp {
    analyzerVersion: string;
    modelId: string;
    embeddingDim: number;
    lastIndexedAt: string;
    chunkCount: number;
    props: boolean;
    headings: boolean;
}

export function buildBm25Stamp(meta: MetaConfig, chunkCount: number, settings: SeekSettings): Bm25PersistStamp {
    return {
        analyzerVersion: ANALYZER_VERSION,
        modelId: meta.modelId ?? LEGACY_ENGLISH_MODEL_ID,
        embeddingDim: meta.embeddingDim,
        lastIndexedAt: meta.lastIndexedAt ?? '',
        chunkCount,
        props: settings.searchableProperties,
        headings: settings.headingsField || settings.boostedBm25,
    };
}

export function bm25StampMatches(stored: unknown, live: Bm25PersistStamp): boolean {
    if (!stored || typeof stored !== 'object') return false;
    const s = stored as Partial<Bm25PersistStamp>;
    // Tolerant on purpose: lastIndexedAt and chunkCount change on every delta, and gating on them would force
    // an all-bodies refit on nearly every cold start (a long freeze on mobile). A stale snapshot is safe:
    // ids are content hashes, so scoring skips postings whose id isn't live, and new chunks are at worst
    // missing from lexical results until filled in (loadBm25), NEVER wrong.
    return s.analyzerVersion === live.analyzerVersion
        && s.modelId === live.modelId
        && s.embeddingDim === live.embeddingDim
        && s.props === live.props
        && s.headings === live.headings;
}

// Keep the highest-scoring chunk per note, up to topK notes. Expects a sorted pool.
function dedupByPath(rankedPool: ScoredChunk[], topK: number): ScoredChunk[] {
    const seenPaths = new Set<string>();
    const out: ScoredChunk[] = [];
    for (const r of rankedPool) {
        if (seenPaths.has(r.note_path)) continue;
        seenPaths.add(r.note_path);
        out.push(r);
        if (out.length >= topK) break;
    }
    return out;
}

function topKByScore(scores: Float64Array, chunks: ChunkMeta[], k: number): Array<{ chunk_id: string; score: number }> {
    return topNOfScores(scores, k).map(i => ({ chunk_id: chunks[i].chunk_id, score: scores[i] }));
}

// The plain text a reader would see. Run BEFORE choosing the snippet window, so a term found only inside
// a URL can't pull the window into it. Display only; indexing uses the raw content.
//   ![[img]] / ![alt](url) -> ''       (no readable text)
//   --- / *** / ___        -> ''       (often right under an H1, where it would lead the snippet)
//   [[target|alias]]       -> alias
//   [[target#section]]     -> target
//   [text](url)            -> text
function snippetPlainText(md: string): string {
    return md
        .replace(/!\[\[[^\]]*?\]\]/g, '')                       // ![[image]] embed
        .replace(/!\[[^\]]*?\]\([^)]*?\)/g, '')                 // ![alt](url) image
        .replace(/^[ \t]*([-*_])(?:[ \t]*\1){2,}[ \t]*$/gm, '') // --- / *** / ___ rule
        .replace(/\[\[([^\]]+?)\]\]/g, (_m, inner: string) =>
            inner.includes('|') ? inner.slice(inner.lastIndexOf('|') + 1) : (inner.split('#')[0] || inner))
        .replace(/\[([^\]]*?)\]\([^)]*?\)/g, '$1');  // [text](url) → text
}

// The window is the passage that scores best on BM25 over sentences with the live index's IDF (passage.ts),
// so it shows why the chunk matched lexically. Empty `terms` (browse, dense-only) yields the chunk head.
// `from` (adv previews) is the start of a sentence already chosen by meaning.
function makeSnippet(content: string, terms: PassageTerm[], maxLen: number, from?: number): string {
    const text = snippetPlainText(content);
    const { start, end } = from === undefined
        ? passageWindow(text, terms, maxLen)
        : { start: from, end: Math.min(text.length, from + maxLen) };
    let snippet = text.slice(start, end).replace(/\s+/g, ' ').trim();
    if (start > 0) snippet = '…' + snippet;
    if (end < text.length) snippet = snippet + '…';
    return snippet;
}
