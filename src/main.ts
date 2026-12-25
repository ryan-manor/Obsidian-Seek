// Seek plugin entry: commands, the seek:search CLI handler, the obsidian://seek deep link,
// settings, and incremental-indexing triggers.

import { formatCliText } from './cli-output';
import { Modal, Notice, Plugin, TFile } from 'obsidian';
import type { App } from 'obsidian';
import { LocalEmbedder, LOCAL_MODEL, LEGACY_ENGLISH_MODEL_ID } from './embedder';
import { activeModelSpec, resolveOverrideSpec, evictStaleModelCaches, deleteModelCaches, probeModelDownloaded, BUILD_MODEL_DIR, MANUAL_FIRST_INDEX } from './model-registry';
import { pluginIdentity, identityMatches, identityFromMeta, deltaMustWait } from './identity';
import { sweepOrphanTmpFiles } from './sidecar';
import type { SeekSettings, IndexCompleteEntry, ModelDeliveryEntry, SearchEntry, ScoredChunk, Device } from './types';
import { DEFAULT_SETTINGS, migrateSettings } from './types';
import { IndexStore, indexDbPrefix } from './index-store';
import { SeekLogger } from './logger';
import { Forensics } from './forensics';
import { RecentSearches } from './recents';
import { SearchOrchestrator, driftRecoveryDecision, shouldIndexPath, type SearchOverride, type ExperimentOverride } from './search';
import type { ReindexJob } from './reindex-job';
import type { Bm25fKnobs } from './bm25f';
import { SeekNativeModal, useNativeSearch } from './native-modal';
import { SeekSearchModal, isTitleNav, openSignalFields, resultOpenDecision, scrollLeafForOpen, type IndexBanner, type ResultOpenInfo } from './search-modal';
import {
    buildNoteLink,
    insertLinkInEditor,
    isInsertableMarkdownFile,
    resolveInsertLinkAlias,
    resolveInsertLinkSubpath,
} from './insert-link';
import { indexBannerSpec, INDEX_STALE_MSG, INDEX_SYNCING_MSG, INDEX_PEER_AHEAD_MSG, INDEX_SLOW_CPU_MSG, type DegradedReason } from './index-notice';
import { textOnlyFallback, TEXT_ONLY_BANNER_MSG, TEXT_ONLY_RETRY_LABEL, TEXT_ONLY_RETRYING_MSG, TEXT_ONLY_NOTICE, TEXT_ONLY_INDEX_BLOCKED, NETWORK_BANNER_MSG, NETWORK_NOTICE, NETWORK_RETRY_MAX, isNetworkFailure, networkRetryDelayMs, type TextOnlyState } from './text-only';
import { SeekSettingTab } from './settings-tab';
import { collectPlatformInfo, isMobilePlatform, resolveDevice, recordActiveBackend, maybeDemoteOnCrash, clearWebgpuCrashStrikes, clearWebgpuLoadStrikes, isUnexpectedGpuLoss } from './platform';
import { CompositorPacer } from './pacer';
import { shouldUnloadEmbedder, type UnloadGateState } from './embedder-lifecycle';
import { drainCatchUp, CATCHUP_MAX_FILES_PER_BURST, CATCHUP_BURST_BUDGET_MS } from './catchup';
import { FlushQueue, isIndexableFile, BULK_DELTA_THRESHOLD, type FlushHost } from './flush-queue';
import { ReconcilePoll, type PollHost } from './reconcile-poll';
import { TaskContextTracker, type TaskContext } from './task-context';
import type { LongTaskEntry, MemoryPressureEntry, StorageSnapshotEntry, EvictionSuspectedEntry, AppLocalFetchEntry } from './types';

// Ribbon action tooltip, and part of the ribbon item's persisted id (`<pluginId>:<title>`).
// Never change it: that resets every user's quick-access pick and hide/reorder state.
export const RIBBON_TITLE = 'Seek search';

// PerformanceObserver fires for any task >= 50 ms, which would flood the log. 250 ms is
// roughly where the user perceives a stutter.
const LONG_TASK_THRESHOLD_MS = 250;

// Mobile-only embedder unload (maybeUnloadEmbedder) after this long without model use. A
// pending edit flush is protected by the unload predicate, not by the size of this constant.
const IDLE_UNLOAD_MS = 3 * 60 * 1000;
// Tokenizer-only iframes (hydrate, no model). Must exceed the 5-minute ReconcilePoll, or a peer
// that flushes every poll costs a 25 MB tokenizer re-parse per tick. Background unload still
// frees them at once.
const TOKENIZER_IDLE_UNLOAD_MS = 10 * 60 * 1000;

const UNLOAD_CHECK_MS = 60 * 1000;


// DTOs returned to the settings tab by getIndexStats() / getModelStatus().
export interface IndexStats {
    files: number;
    chunks: number;
    // storageMB is the WHOLE origin (index, model, every other plugin). indexMB / modelMB come
    // from the non-standard usageDetails ({ indexedDB, caches }), null when unavailable. They are
    // origin-shared too, but Seek dominates each.
    storageMB: number | null;
    indexMB: number | null;
    modelMB: number | null;
    // From the newest index-complete log entry with mode 'full'. Timestamp and duration must
    // come from the same run. Null if no full run survives in the (rotatable) log.
    lastFullAt: string | null;
    lastFullDurationMs: number | null;
    // Last index of any mode, from store meta.
    lastUpdatedAt: string | null;
    // The index has a calibrated dense background (bgMean/bgStd), without which there is no
    // match strength. Gates the "Display scores" toggle.
    calibrated: boolean;
}
export interface ModelStatus {
    downloaded: boolean;
    persisted: boolean | null;
    name: string;
    dim: number;
    // Loaded from a folder shipped with the plugin (SEEK_MODEL_DIR), not downloaded.
    bundled: boolean;
}

export default class SeekPlugin extends Plugin implements FlushHost, PollHost {
    embedder = new LocalEmbedder();
    store = new IndexStore();
    logger!: SeekLogger;
    orchestrator!: SearchOrchestrator;
    // Mutate in place on settings change: the orchestrator holds this same reference.
    settings: SeekSettings = { ...DEFAULT_SETTINGS };

    // Resolves once the model is loaded. Lazy: the first search or reindex triggers it, so
    // startup doesn't spend ~250 MB of RAM.
    private modelLoadPromise: Promise<void> | null = null;
    // Non-null = text-only search: the last model load failed on every engine
    // (text-only.ts has the policy). In memory only, so each session tries again.
    textOnly: TextOnlyState | null = null;
    private textOnlyNotified = false;
    private crashStrike = false;
    private netRetries = 0;
    private netRetryAt = 0;
    private netRetryTimer = 0;
    private textOnlyRetry: Promise<boolean> | null = null;
    get textOnlyState(): TextOnlyState | null { return this.textOnly; }

    // Observers and global handlers, torn down on unload so they don't leak into the next
    // plugin reload.
    private longTaskObserver: PerformanceObserver | null = null;
    // Task contexts are spans, not a scalar: they overlap (a search during a reindex), and the
    // longtask observer delivers entries only after a task ends, so attribution needs interval
    // overlap. current() is the top of the stack.
    private readonly taskCtx = new TaskContextTracker();
    private get currentTaskContext(): TaskContext | 'idle' {
        return this.taskCtx.current();
    }
    pushTaskContext(c: TaskContext): void {
        this.taskCtx.push(c);
    }
    popTaskContext(c: TaskContext): void {
        this.taskCtx.pop(c);
    }
    private onError: ((e: ErrorEvent) => void) | null = null;
    private onUnhandledRejection: ((e: PromiseRejectionEvent) => void) | null = null;
    private onVisibilityChange: (() => void) | null = null;
    private onPageHide: (() => void) | null = null;
    // The document visibilitychange is bound to. activeDocument can change to a popout between
    // load and unload, so unbind through this ref.
    private visibilityDoc: Document | null = null;
    // Crash forensics (forensics.ts). Null only during early onload.
    private forensics: Forensics | null = null;
    // Recent searches (recents.ts). Null only during early onload.
    private recents: RecentSearches | null = null;

    private readonly flushQueue = new FlushQueue(this);
    private readonly reconcilePoll = new ReconcilePoll(this);
    private lastActiveFile: TFile | null = null;
    private lastModelUseAt = 0;                  // epoch ms of the last ensureModelLoaded; drives the idle-unload timer (mobile)
    catchUpPending = false;              // cold-mobile deferred an embed
    catchUpRunning = false;              // runCatchUp re-entrancy guard
    // Manual pause of a rebuild. pauseIndexing() sets the request; the full pass and the resume/join
    // drain poll it before every dispatch and abort, leaving the note in flight dirty. `indexPaused`
    // latches only after the pass returns paused.
    private indexPauseRequested = false;         // set by pauseIndexing(), consumed by the pass / resume
    indexPaused = false;
    get isIndexPaused(): boolean { return this.indexPaused; }
    // The cross-device rebuild this device is part of (reindex-job.ts).
    get reindexJob(): ReindexJob | null { return this.orchestrator?.getReindexJob() ?? null; }
    // Called with each progress line of a running rebuild job's drain, and with no
    // argument when the job's state may have changed. The settings tab subscribes while
    // open, so a drain restarted in the background still paints.
    onReindexJobProgress: ((msg?: string) => void) | null = null;
    private joinStarting = false;                // a join is loading the model; Pause cancels it
    private catchUpRefire = false;               // app came back while a drain was still unwinding
    // One-shot timer for the next commit-failure retry (SearchOrchestrator
    // commit backoff), so a transient abort retries in ~1 min, not 20.
    private commitRetryTimer: number | null = null;
    // Files in the incremental pass now running (a flush or the catch-up drain); 0 when idle. Lets the
    // settings card tell a small update from a full rebuild.
    incrementalFiles = 0;
    // Drift auto-recovery: the orchestrator reports persistent frame/BM25 row-space drift and we
    // run a bounded, embed-free ladder (sidecar hydrate, warm, verify), at most once per index
    // generation (driftRecoveryDecision).
    private driftRecoveryPending = false;        // a persistent-drift escalation is queued for a safe window
    private driftRecoveryRunning = false;        // runDriftRecovery re-entrancy guard
    private lastDriftRecoveryGen = -1;                     // coord generation we last escalated for; -1 = never
    private indexHealth: 'healthy' | 'recovering' | 'degraded' = 'healthy';
    get indexHealthState(): 'healthy' | 'recovering' | 'degraded' { return this.indexHealth; }
    // Why the index is unhealthy, so the banner can say the true thing per cause
    // (index-notice.ts). Cleared on every return to 'healthy'. 'peer-ahead' is set by
    // applyPeerAheadBanner.
    private degradedReason: DegradedReason = null;
    // The local index is version-stale and a peer's current-version sidecar is present, so it
    // will hydrate us on a later poll. Drives the "syncing" banner (see indexBannerSpec for why
    // indexHealth can't). Cleared on every heal.
    private peerSyncPending = false;
    // Limits the "update Seek" toast to once per peer-ahead spell.
    private peerAheadNotified = false;
    private slowCpuNotified = false;
    // Notes withoutHeldNotes last held back. Their commit retries stay due, so arming one
    // would drain again every second.
    private heldNotes: ReadonlySet<string> = new Set();
    // Limits the identity-mismatch log and toast to once per stale spell (the gate re-checks on every
    // poll). Cleared when the identity heals.
    private identityHealNotified = false;
    // Keeps the 5-min poll from stacking a second heal on a running one.
    private identityHealInFlight = false;

    // Read by the settings status card.
    get isIndexing(): boolean { return this.currentTaskContext === 'indexing'; }

    // The backend the embedder actually loaded on, or null before the first load. Not
    // resolveDevice(), which returns the request and can fall back.
    get activeBackend(): Device | null {
        return this.embedder.loaded ? this.embedder.device : null;
    }
    // Engine behind activeBackend: 'wgsl' = the Seek WebGPU encoder.
    get activeEngine(): 'ort' | 'wgsl' | null {
        return this.embedder.loaded ? this.embedder.engine : null;
    }

    // Non-null while an incremental pass is in flight. Covers the catch-up drain, which runs
    // under the 'catchup' context and so is invisible to isIndexing.
    get incrementalWork(): { files: number } | null {
        return this.incrementalFiles > 0 ? { files: this.incrementalFiles } : null;
    }
    private searchActiveTimestamp: number | null = null;     // last activity ping (modal open / keystroke), null = no live query session
    private static readonly SEARCH_ACTIVE_MAX_AGE_MS = 60_000;
    // Queries running right now (onQueryInFlight). Falls only when a query completes, unlike the
    // keystroke-timed searchActive. A count, not a boolean, so overlapping callers can't clear
    // each other's signal; every caller must emit balanced true/false edges.
    private queryInFlightCount = 0;
    // Expires after a max age: a modal torn down without onClose would otherwise latch this true
    // and starve catch-up until restart. Every keystroke re-stamps it.
    private get searchActive(): boolean {
        if (this.searchActiveTimestamp === null) return false;
        if (Date.now() - this.searchActiveTimestamp > SeekPlugin.SEARCH_ACTIVE_MAX_AGE_MS) {
            this.searchActiveTimestamp = null;
            return false;
        }
        return true;
    }

    // The gate every indexing path honours, because the query must win the shared iOS thread. The
    // in-flight count matters: a slow mobile query embed can outlast the typing session.
    get indexingBlocked(): boolean {
        return this.searchActive || this.queryInFlightCount > 0;
    }

    async onload() {
        // Before any tokenizer/model RPC (the sidecar hydrate loads a tokenizer first).
        this.embedder.loadBase = this.buildModelBase();
        // Register the ribbon icon before any await: phones resolve the navbar's quick-access item
        // against the ribbon list once, at layout-ready, so an icon added later can come up
        // missing. See RIBBON_TITLE; guarded by main-ribbon.test.ts.
        this.addRibbonIcon('search', RIBBON_TITLE, () => {
            if (!this.orchestrator) { new Notice('Seek: still loading, try again in a moment'); return; }
            this.openSearchModal();
        });
        this.logger = new SeekLogger(this.app, this.manifest.id);
        // Fire-and-forget, but chained in order so each step sees the files already in the
        // log folder.
        void this.logger.migrateRootFiles()
            .then(() => this.logger.rotateIfOversize())
            .then(() => this.logger.pruneOrphanLogs())
            .catch(e => this.logger.appendError('logger-onload-maintenance', e).catch(() => {}));
        // Merge over defaults so new keys appear, mutating in place (see `settings`).
        const raw = ((await this.loadData()) ?? {}) as Partial<SeekSettings>;
        // Read before migrateSettings overwrites settingsRev. Rev 4 pins the sidecar path to the
        // literal '.obsidian'; the file move runs further below.
        const migrateSidecarPath = (raw.settingsRev ?? 1) < 4;
        // Must run before the Object.assign so migrated values win over the persisted ones.
        migrateSettings(raw);
        Object.assign(this.settings, DEFAULT_SETTINGS, raw);
        await this.saveData(this.settings);
        // Scope the index DB per vault: IndexedDB is shared by every vault window (one Electron
        // origin), so with an unscoped name one vault's reindex destroys another's index. appId is
        // Obsidian's stable per-vault id, not in the public typings. The vault-name fallback
        // breaks on rename.
        const appId = (this.app as unknown as { appId?: string }).appId;
        const vaultScope = appId ?? this.app.vault.getName();
        // Scoped by plugin id too, so a second Seek build in this vault owns a separate database.
        await this.store.open(vaultScope, indexDbPrefix(this.manifest.id));

        // Crash forensics: synchronous localStorage breadcrumbs, the only way a jetsam kill becomes
        // visible, since async log appends die with the process. Scoped by plugin id and vault:
        // localStorage is shared across vaults on mobile and with co-installed builds.
        this.forensics = new Forensics(`${this.manifest.id}:${vaultScope}`, this.logger.deviceId, this.logger.sessionId);
        this.recents = new RecentSearches(`${this.manifest.id}:${vaultScope}`);
        const crash = this.forensics.bootInspect();
        if (crash) {
            await this.logger.append(crash);
            // Must run on every boot: it can demote this device from WebGPU to WASM, so the next reindex
            // doesn't walk into the same kill. A first strike stays on the GPU. Don't add a generic
            // "previous session ended uncleanly" toast: iOS never fires onunload on a suspend-kill, so
            // ordinary reopens classify as evicted-while-hidden and would show it nearly every time.
            const demote = maybeDemoteOnCrash(crash.verdict);
            if (demote === 'strike') {
                this.crashStrike = true;   // the toast waits until the reindex job's state is known
            } else if (demote === 'demoted') {
                new Notice('Seek: indexing on the GPU closed Obsidian twice, so this device now indexes on the CPU. You can switch back in Settings → Seek.', 10000);
            }
        }

        // GPU lifecycle events from the iframe. device-lost is the only JS-visible way to tell a
        // GPU-process death (the page survives) from a WebContent kill (silence). Write the
        // synchronous forensics beat first, in case the page is about to die too.
        this.embedder.onIframeEvent = (event) => {
            const kind = typeof event.kind === 'string' ? event.kind : 'webgpu-event';
            const detail: Record<string, number | string | boolean | null> = {};
            for (const [k, v] of Object.entries(event)) {
                if (k !== 'kind') detail[k] = v;
            }
            this.forensics?.beat(kind, detail);
            void this.logger.append({
                type: 'webgpu-event',
                timestamp: new Date().toISOString(),
                kind,
                ...detail,
            });
            // The in-flight embedBatch would hang on the dead device until the RPC timeout. Reject
            // it now, as recoverable, so the embed catch rebuilds the device.
            if (isUnexpectedGpuLoss(event) && !this.unloading) {
                this.embedder.failInflight('webgpu device lost');
            }
        };

        // Bring the sign-bit store in line with the int8 store. Usually a no-op. Awaited because
        // the first search assumes the binary index is loadable.
        try {
            await this.store.backfillBinaryIfMissing();
        } catch (e) {
            // Not fatal: the user can rebuild via "Full reindex".
            await this.logger.appendError('binary-backfill', e);
        }

        // Resolved from a literal config-folder name, not this.manifest.dir: that follows the
        // per-device Override Config Folder, so producer and consumer could read different paths
        // and silently find nothing.
        const sidecarIndexDir = this.resolveSidecarIndexDir();
        // The pre-rev-4 path, used only to migrate an existing index off it.
        const legacySidecarDir = this.manifest.dir ? `${this.manifest.dir}/index` : null;
        this.orchestrator = new SearchOrchestrator(this.app, this.store, this.embedder, this.logger, this.settings, this.forensics, sidecarIndexDir, this.taskCtx);
        // Fires when frame/BM25 drift survives the cooldown. The plugin owns scheduling and gating.
        this.orchestrator.setPersistentDriftHandler(() => this.onPersistentDrift());
        this.addSettingTab(new SeekSettingTab(this.app, this));

        this.wireIncrementalIndexing();
        // Sidecar restore, then the mtime-diff sweep, in that order: on a cold or evicted device
        // computeDelta would otherwise read an empty store, mark the whole vault dirty and re-embed
        // what the sidecar already holds. Off the load path so plugin load never blocks.
        void (async () => {
            let identityHandled = false;
            // Keep this span: it sets `busy` in the unload gate. Without it an idle or background unload
            // can tear the tokenizer down mid-hydrate, and later notes fall back to an on-device re-embed.
            this.pushTaskContext('reconcile');
            try {
                // One-time move of an index written under the old active-override path. Must run
                // before hydrate reads the new location.
                if (this.settings.sidecarEnabled && migrateSidecarPath
                    && this.settings.sidecarIndexLocation === 'config'
                    && legacySidecarDir && legacySidecarDir !== sidecarIndexDir) {
                    await this.migrateSidecarFiles(legacySidecarDir, sidecarIndexDir);
                }
                if (this.settings.sidecarEnabled && sidecarIndexDir) await sweepOrphanTmpFiles(this.app.vault.adapter, sidecarIndexDir, this.logger.deviceId);
                // Restore a paused rebuild before anything can drain, or a reload turns "paused" into
                // an automatic catch-up. A job cut off mid-run comes back paused too.
                if (await this.orchestrator.loadReindexJob()) this.indexPaused = true;
                if (this.crashStrike) {
                    this.crashStrike = false;
                    new Notice(this.indexPaused
                        ? 'Seek: Obsidian closed unexpectedly, and the reindex is paused. Resume it in Settings → Seek.'
                        : 'Seek: Obsidian closed unexpectedly while the search model was in use. Seek will carry on where it stopped.', 8000);
                }
                // Gate before any catch-up: never re-chunk or re-embed onto an index built under a
                // different chunker, model, revision or dim.
                identityHandled = await this.enforceIndexIdentity();
                if (!identityHandled) {
                    // The persisted dir-signature lets a relaunch with an unchanged vault skip the
                    // whole-vault re-chunk; an empty or evicted store still forces the recovery sweep.
                    await this.orchestrator.reconcileSidecarIfChanged();
                    // The sidecar was just scanned, so the peer-ahead signal is fresh.
                    this.applyPeerAheadBanner();
                }
            } catch (e) {
                await this.logger.appendError('sidecar-hydrate-onload', e).catch(() => {});
            } finally {
                this.popTaskContext('reconcile');
            }
            // After hydrate, so a working setup is never interrupted.
            await this.maybeSteerSidecarLocation().catch(() => {});
            // Backstop for everything changed while Seek wasn't watching. Skipped when the identity gate
            // took over: never re-chunk onto a stale index. External edits then wait for the user's
            // reindex, which covers them. Also skipped for a restored paused rebuild, whose remainder is
            // dirty on purpose; Resume's own diff covers it.
            if (!identityHandled && !this.indexPaused) await this.reconcileOnLoad();
        })();

        // Synced sidecar files don't fire vault events (.obsidian/ is hidden), so poll for them.
        // A cheap dir signature skips the re-chunk when nothing new arrived.
        this.registerInterval(window.setInterval(() => void this.reconcilePoll.tick(), 5 * 60 * 1000));

        // Mobile only: the WASM heap ratchet is a mobile problem, and on desktop a cold reload
        // after every idle would only add latency.
        if (isMobilePlatform()) {
            this.registerInterval(window.setInterval(() => {
                // Tokenizer-only use (sidecar hydrate, compaction) never calls ensureModelLoaded.
                const lastUse = Math.max(this.lastModelUseAt, this.embedder.lastTokenizerUseAt);
                const threshold = this.embedder.loaded ? IDLE_UNLOAD_MS : TOKENIZER_IDLE_UNLOAD_MS;
                if (Date.now() - lastUse >= threshold) this.maybeUnloadEmbedder('idle');
            }, UNLOAD_CHECK_MS));
        }

        this.wireGlobalErrorHandlers();
        this.wireLongTaskObserver();
        this.wireMemoryPressureHandlers();

        // Init the iframe off the blocking onload path. An early search coalesces onto this same
        // memoized init, so there is no race.
        void this.embedder.init()
            .then(async (initEntry) => {
                await this.logger.writeInit(initEntry);
                await this.logger.append(initEntry);

                const platformInfo = await collectPlatformInfo();
                await this.logger.append(platformInfo);

                // Drops in storageUsedMB across sessions are the canary for Cache API / IDB eviction.
                await this.emitStorageSnapshot('boot');

                // `app://local/...` capability probe, once per session.
                if (initEntry.iframeReady) {
                    this.runAppLocalProbe().catch(e => this.logger.appendError('app-local-probe', e));
                }

                // A dead iframe means no search will work, which is worth a toast. Success is silent.
                if (!initEntry.iframeReady || initEntry.error) {
                    new Notice(
                        `Seek: search engine failed to start${initEntry.error ? ` (${initEntry.error.slice(0, 80)})` : ''}. See Settings → Seek → Generate logging report.`,
                        8000,
                    );
                }
            })
            .catch(e => this.logger.appendError('embedder-init-onload', e).catch(() => {}));

        // Ask iOS / Safari not to evict the model cache and index under memory pressure.
        if (navigator.storage?.persist) {
            navigator.storage.persist().catch(e => {
                console.warn('[seek] navigator.storage.persist() failed:', e);
            });
        }

        // ---- Commands ----

        this.addCommand({
            // Obsidian prefixes command ids with the plugin id, so don't repeat it here.
            id: 'search',
            name: 'Search',
            callback: () => this.openSearchModal(),
        });

        // ---- obsidian://seek deep-link --------------------------------
        // `obsidian://seek?query=<urlencoded>[&mode=open][&vault=<name>]`. Works on every platform,
        // unlike the CLI bridge below. Default mode opens the modal and runs the query;
        // `mode=open` runs it headless and opens the top hit's note. The parameter is `mode`
        // because ObsidianProtocolData reserves `action`.
        // Keep the scheme READ-ONLY: any web page can fire an obsidian:// URL, so never expose a
        // write, reindex or config action here.
        // Other build ids get their own namespace so they can't shadow `seek`.
        const cliNs = this.manifest.id === 'seek' || this.manifest.id === 'seek-prototype' ? 'seek' : this.manifest.id;
        this.registerObsidianProtocolHandler(cliNs, (params) => {
            // Params arrive percent-decoded. The producer must encode `#`, which is both the URL
            // fragment delimiter and Seek's tag sigil.
            const query = typeof params.query === 'string' ? params.query : '';
            if (params.mode === 'open') void this.openTopResult(query);
            else this.openSearchModal(query);
        });

        // Search is the only palette command on purpose: a full reindex drops and re-embeds the whole
        // vault, too destructive for a fuzzy palette match, so it sits behind a confirm in Settings.

        // ---- Headless CLI query handler --------------------------------
        // `obsidian seek:search query="..." [limit=N] [format=text|json]`.
        // registerCliHandler comes from the obsidian-cli companion: it is not in the API typings and is
        // absent on mobile, hence the cast and the guard. The handler must RETURN a string, which the
        // bridge pipes to stdout; an addCommand callback returns void and can't feed the CLI.
        const registerCliHandler = (this as unknown as {
            registerCliHandler?: (
                id: string,
                description: string,
                params: Record<string, { value?: string; description: string; required: boolean }>,
                handler: (args: Record<string, string | boolean | undefined>) => Promise<string>,
            ) => void;
        }).registerCliHandler;

        if (typeof registerCliHandler === 'function') {
            registerCliHandler.call(
                this,
                `${cliNs}:search`,
                'Seek on-device semantic search (hybrid BM25 + dense embeddings + recency)',
                {
                    query: { value: '<text>', description: 'Search query (supports inline filters: #tag, tag:, path:, [k:v], dates)', required: true },
                    limit: { value: '<n>', description: 'Max results (default: 10)', required: false },
                    format: { value: 'text|json', description: 'Output format (default: text — readable list; json for programmatic use)', required: false },
                    recencyWeight: { value: '<ε>', description: 'Override recency weight ε for THIS query only (additive; default = setting). Not persisted — for scrobbling recency configs.', required: false },
                    recencyHalflife: { value: '<days>', description: 'Override recency half-life in days for THIS query only (default = setting). Not persisted.', required: false },
                    synv2: { value: 'true|false', description: 'Override synonyms v2 (phrase-trigger expansion) for THIS query only. Not persisted — for A/B probes; the first synv2=true call builds the dictionary.', required: false },
                    bm25f: { value: 'true|false', description: 'Override the lexical model for THIS query only: true = BM25F, false = the legacy per-field-sum BM25. Not persisted — for A/B probes.', required: false },
                    title: { value: '<w>', description: 'BM25F title weight for THIS query only (0–20; default 10). Not persisted.', required: false },
                    aliases: { value: '<w>', description: 'BM25F aliases weight for THIS query only (0–12; default 6). Not persisted.', required: false },
                    props: { value: '<w>', description: 'BM25F properties weight for THIS query only (0–10; default 4). Not persisted.', required: false },
                    body: { value: '<w>', description: 'BM25F body (content; tags + headings follow) weight for THIS query only (0–4; default 1). Not persisted.', required: false },
                    k1: { value: '<k1>', description: 'BM25F k1 saturation for THIS query only (0.5–10; default 5). Not persisted.', required: false },
                },
                // Flag params arrive as the strings "true"/"false", not booleans.
                async (args: Record<string, string | boolean | undefined>): Promise<string> => {
                    const query = typeof args.query === 'string' ? args.query : '';
                    const asJson = args.format === 'json';
                    // JSON callers get a parseable {error}, humans get a one-liner.
                    const fail = (msg: string): string =>
                        asJson ? JSON.stringify({ error: msg, results: [] }) : `Seek error: ${msg}`;

                    if (!query) return fail('query is required');
                    // Captured: a `this.` null-check doesn't narrow inside the closure below.
                    const orchestrator = this.orchestrator;
                    if (!orchestrator) return fail('Seek not initialized — plugin still loading');

                    const parsedLimit = typeof args.limit === 'string' ? parseInt(args.limit, 10) : NaN;
                    const topK = Number.isFinite(parsedLimit) && parsedLimit > 0 ? parsedLimit : 10;

                    // Per-query overrides, passed as an argument. Never write them into
                    // this.settings: that object is shared with every concurrent search.
                    const ovEps = typeof args.recencyWeight === 'string' ? parseFloat(args.recencyWeight) : NaN;
                    const ovHl = typeof args.recencyHalflife === 'string' ? parseFloat(args.recencyHalflife) : NaN;
                    const epsOk = Number.isFinite(ovEps) && ovEps >= 0;
                    const hlOk = Number.isFinite(ovHl) && ovHl > 0;
                    const override: SearchOverride | undefined =
                        epsOk || hlOk
                            ? {
                                  ...(epsOk ? { epsilon: ovEps } : {}),
                                  ...(hlOk ? { halfLifeDays: ovHl } : {}),
                              }
                            : undefined;
                    // Absent or garbage: the setting rules.
                    const flag = (v: unknown): boolean | undefined =>
                        v === 'true' || v === true ? true : v === 'false' || v === false ? false : undefined;
                    const synv2 = flag(args.synv2);
                    // BM25F knob overrides. Garbage is ignored, ranges are clamped in bm25fParamsFrom.
                    // Any knob implies BM25F for this query unless bm25f=false.
                    const num = (v: unknown): number | undefined => {
                        const x = typeof v === 'string' ? parseFloat(v) : NaN;
                        return Number.isFinite(x) ? x : undefined;
                    };
                    const knobs: Partial<Bm25fKnobs> = {};
                    for (const [arg, key] of [['title', 'title'], ['aliases', 'aliases'], ['props', 'properties'], ['body', 'body'], ['k1', 'k1']] as const) {
                        const x = num(args[arg]);
                        if (x !== undefined) knobs[key] = x;
                    }
                    const hasKnobs = Object.keys(knobs).length > 0;
                    const bm25f = flag(args.bm25f) ?? (hasKnobs ? true : undefined);
                    const expOverride: ExperimentOverride | undefined =
                        synv2 !== undefined || bm25f !== undefined
                            ? {
                                  ...(synv2 !== undefined ? { synonymsV2: synv2 } : {}),
                                  ...(bm25f !== undefined ? { bm25f } : {}),
                                  ...(hasKnobs ? { bm25fKnobs: knobs } : {}),
                              }
                            : undefined;

                    try {
                        // A running catch-up drain or bulk flush yields at its next batch boundary.
                        const { results } = await this.withQueryInFlight(async () => {
                            // Block on the model load: there is no modal to overlap the cold start.
                            await this.ensureSearchReady();
                            return orchestrator.search(query, topK, override, expOverride);
                        });

                        if (asJson) {
                            const mapped = results.map(r => {
                                const base: Record<string, unknown> = {
                                    path: r.note_path,
                                    // displayTitle carries the "(part N)" marker on split chunks.
                                    title: r.displayTitle ?? r.title,
                                    score: r.score,
                                    excerpt: r.snippet ?? '',
                                };
                                return base;
                            });
                            return JSON.stringify({ results: mapped, query, count: mapped.length });
                        }

                        // ---- default: text (rank, score, path:lines › heading, excerpt)
                        return formatCliText(query, results);
                    } catch (err) {
                        return fail(err instanceof Error ? err.message : String(err));
                    }
                },
            );

            registerCliHandler.call(
                this,
                `${cliNs}:insert-link`,
                'Seek search and insert a link to a result at the active editor cursor',
                {
                    query: { value: '<text>', description: 'Search query (supports inline filters: #tag, tag:, path:, [k:v], dates)', required: true },
                    rank: { value: '<n>', description: '1-based result rank to link (default: 1)', required: false },
                    alias: { value: '<text>', description: 'Optional link display text ([[note|alias]])', required: false },
                },
                async (args: Record<string, string | boolean | undefined>): Promise<string> => {
                    const query = typeof args.query === 'string' ? args.query : '';
                    if (!query) return 'Seek error: query is required';
                    const orchestrator = this.orchestrator;
                    if (!orchestrator) return 'Seek error: Seek not initialized — plugin still loading';

                    const parsedRank = typeof args.rank === 'string' ? parseInt(args.rank, 10) : NaN;
                    const rank = Number.isFinite(parsedRank) && parsedRank > 0 ? parsedRank : 1;
                    const explicitAlias = typeof args.alias === 'string' && args.alias.trim()
                        ? args.alias.trim()
                        : undefined;
                    const alias = resolveInsertLinkAlias(explicitAlias);

                    try {
                        const { results } = await this.withQueryInFlight(async () => {
                            await this.ensureSearchReady();
                            return orchestrator.search(query, rank);
                        });
                        const hit = results[rank - 1];
                        if (!hit) return `Seek error: no result at rank ${rank} for "${query}"`;
                        const file = this.app.vault.getAbstractFileByPath(hit.note_path);
                        if (!(file instanceof TFile) || !isInsertableMarkdownFile(file)) {
                            return `Seek error: result is not a markdown note (${hit.note_path})`;
                        }
                        // Same link as the modal's insert (insertResultLink), but into the note that
                        // is active now: a script gets an error, never a guess at the note.
                        const titleNav = isTitleNav(hit, this.settings.navTitleBoost);
                        const link = buildNoteLink(this.app, file, {
                            subpath: resolveInsertLinkSubpath(hit.heading_path, titleNav, file.basename),
                            alias,
                        });
                        const inserted = insertLinkInEditor(this.app, link);
                        if (!inserted.ok) return `Seek error: ${inserted.reason}`;
                        return link;
                    } catch (err) {
                        return `Seek error: ${err instanceof Error ? err.message : String(err)}`;
                    }
                },
            );
        }
    }

    // Set first in onunload so async callbacks (device-lost) can't resurrect the iframe.
    private unloading = false;

    onunload() {
        this.unloading = true;
        window.clearTimeout(this.netRetryTimer);
        // First and synchronous: a session not closed here reads as a crash at next boot.
        this.forensics?.markCleanEnd();
        if (this.commitRetryTimer !== null) { window.clearTimeout(this.commitRetryTimer); this.commitRetryTimer = null; }
        this.embedder.teardown();
        this.orchestrator?.dispose();
        this.store.close();
        if (this.longTaskObserver) {
            try { this.longTaskObserver.disconnect(); } catch { /* swallow */ }
            this.longTaskObserver = null;
        }
        if (this.onError) window.removeEventListener('error', this.onError);
        if (this.onUnhandledRejection) window.removeEventListener('unhandledrejection', this.onUnhandledRejection);
        if (this.onVisibilityChange && this.visibilityDoc) this.visibilityDoc.removeEventListener('visibilitychange', this.onVisibilityChange);
        if (this.onPageHide) window.removeEventListener('pagehide', this.onPageHide);
        this.flushQueue.dispose();
    }

    // ── Sidecar index location ──────────────────────────────────────────────
    // The literal default, not vault.configDir: every device must resolve the same synced
    // sidecar path. maybeSteerSidecarLocation compares vault.configDir against it.
    private static readonly DEFAULT_CONFIG_DIR = `.obsidian`;
    // Per plugin id, so a co-installed build can't write into another build's folder. Uses the
    // literal `.obsidian` for the reason above.
    private get sidecarConfigDir(): string { return `.obsidian/plugins/${this.manifest.id}/index`; }
    private get sidecarVisibleDir(): string { return `${this.manifest.name} Index`; }

    private resolveSidecarIndexDir(): string {
        return this.settings.sidecarIndexLocation === 'visible'
            ? this.sidecarVisibleDir
            : this.sidecarConfigDir;
    }

    // One-time move of an index written under the old active-override path. Idempotent and
    // non-fatal: a failed move leaves the source, and the next reindex repopulates.
    private async migrateSidecarFiles(from: string, to: string): Promise<void> {
        const adapter = this.app.vault.adapter;
        const ls = await adapter.list(from).catch(() => null);
        if (!ls || ls.files.length === 0) return; // nothing written under the old path
        if (!(await adapter.exists(to).catch(() => false))) await adapter.mkdir(to).catch(() => {});
        for (const path of ls.files) {
            const dest = `${to}/${path.slice(path.lastIndexOf('/') + 1)}`;
            // Never clobber the new location: it is authoritative.
            if (await adapter.exists(dest).catch(() => false)) continue;
            try {
                await adapter.rename(path, dest);
            } catch (e) {
                await this.logger.appendError('sidecar-migrate-file', e).catch(() => {});
            }
        }
    }

    // Obsidian Sync never delivers the hidden '.obsidian/' to a device with a renamed config
    // folder, so suggest the visible folder there. Other sync services carry it. Shown once per
    // device.
    private async maybeSteerSidecarLocation(): Promise<void> {
        if (!this.settings.sidecarEnabled) return;
        if (this.settings.sidecarIndexLocation !== 'config') return; // already opted in / steered
        const configDir = this.app.vault.configDir;
        if (configDir === SeekPlugin.DEFAULT_CONFIG_DIR) return;         // the literal path syncs fine
        // Obsidian Sync writes sync.json into the active config folder.
        const onObsidianSync = await this.app.vault.adapter.exists(`${configDir}/sync.json`).catch(() => false);
        if (!onObsidianSync) return;
        const flagKey = `${this.manifest.id}-sidecar-steer-shown`;
        if (window.localStorage.getItem(flagKey)) return;
        window.localStorage.setItem(flagKey, '1');
        new Notice(
            `Seek: Obsidian Sync won't deliver the hidden index to a renamed config folder ("${configDir}"). ` +
            "Set Seek's index location to “Visible folder” (Settings → Seek → Sync) to sync embeddings across your devices.",
            12000,
        );
    }

    // Settings "Download now": fetch, cache and load the model ahead of going offline. No-op if
    // already loaded.
    async prewarmModel(): Promise<void> {
        // Text-only: ensureModelLoaded fails fast, so a download request is a retry.
        if (this.textOnly || this.textOnlyRetry) {
            if (!(await this.retryModelLoad())) new Notice('Seek: the search model still could not load. Search stays keyword-only.', 6000);
            return;
        }
        await this.ensureModelLoaded();
    }

    // True while a retry out of text-only is walking the ladder.
    get textOnlyRetrying(): boolean { return this.textOnlyRetry !== null; }

    // Release the embedder when it's safe (embedder-lifecycle.ts). The next search reloads it.
    // Nulling modelLoadPromise is required: ensureModelLoaded checks it before `loaded` and
    // would hand back a resolved promise for a model that's gone.
    private maybeUnloadEmbedder(reason: 'idle' | 'background'): void {
        // A tokenizer-only iframe counts as resident: most mobile sessions never load the model.
        const modelLoaded = this.embedder.loaded;
        const gate: UnloadGateState = {
            loaded: modelLoaded || this.embedder.tokenizerLoaded,
            busy: this.currentTaskContext !== 'idle',
            queryActive: this.indexingBlocked,
            running: this.flushQueue.flushing || this.catchUpRunning || this.driftRecoveryRunning,
            // A paused rebuild's catch-up isn't imminent: don't hold the model for it.
            pending: (this.catchUpPending && !this.indexPaused) || this.driftRecoveryPending
                || this.flushQueue.pending,
        };
        if (!shouldUnloadEmbedder(reason, gate)) return;
        this.embedder.teardown();
        this.orchestrator?.releaseResidentInt8();
        this.modelLoadPromise = null;
        const heap = (performance as unknown as { memory?: { usedJSHeapSize: number } }).memory;
        void this.logger.append({
            type: 'model-lifecycle',
            timestamp: new Date().toISOString(),
            event: 'unload',
            reason,
            scope: modelLoaded ? 'model' : 'tokenizer',
            heapMB: heap ? heap.usedJSHeapSize / 1e6 : null,
        }).catch(() => {});
        // Synchronous too: the async log line can be lost to a background kill.
        this.forensics?.beat(reason === 'idle' ? 'model-unload-idle' : 'model-unload-bg');
    }

    ensureModelLoaded(): Promise<void> {
        // Every search and embed path comes through here, so the idle-unload timer counts from
        // this stamp, including on the already-loaded path.
        this.lastModelUseAt = Date.now();
        if (this.embedder.loaded) return Promise.resolve();
        if (this.modelLoadPromise) return this.modelLoadPromise;
        // Text-only: the ladder already failed this session, so don't walk it again on every
        // edit flush. retryModelLoad() is the way back.
        if (this.textOnly) return Promise.reject(new Error(`search model unavailable (keyword-only search): ${this.textOnly.error}`));

        const load = (async () => {
            // The load is main-thread-heavy; attribute its long tasks.
            this.pushTaskContext('model-load');
            try {
                // Warm the frame and BM25 caches while the model loads: warmCaches reads the store,
                // not the model.
                void this.orchestrator.warmCaches('model-load');
                // LOCAL_MODEL dev override: load from a vault folder. getResourcePath appends a
                // `?<ts>` cache-buster, stripped so transformers.js can join paths onto the base.
                const ra = this.app.vault.adapter as unknown as { getResourcePath?: (p: string) => string };
                let localBase = LOCAL_MODEL.enabled && ra.getResourcePath
                    ? ra.getResourcePath(LOCAL_MODEL.vaultRelPath).split('?')[0].replace(/\/+$/, '')
                    : undefined;
                const buildBase = this.buildModelBase();
                if (buildBase) { this.embedder.loadBase = buildBase; localBase = buildBase; }
                if (LOCAL_MODEL.enabled && !localBase) {
                    await this.logger.appendError('local-model', new Error('getResourcePath unavailable; using remote MODEL_ID'));
                }
                // spec.repo is the CDN load base and also the index's drift identity (MODEL_ID).
                const spec = activeModelSpec(this.settings);
                // On ORT's WebGPU path the iframe swaps in a webgpuInit-capable wasm glue for
                // WebKit (iframe-runner.ts overrideWebkitGlueForWebgpu). A failed load poisons the
                // tx.js module instance, so the WASM fallback runs on a fresh one.
                const requestedDevice = resolveDevice();
                // Bracket the load with beats, so a kill inside it is attributed to 'model-load'.
                this.forensics?.beat('model-load-start', { device: requestedDevice, model: spec.repo });
                this.embedder.onEngineLoad = (phase, device) => {
                    // Provisional: a kill during the load leaves no other record of the backend.
                    if (phase === 'start') recordActiveBackend(requestedDevice === 'wasm' ? 'wasm' : 'webgpu');
                    else if (device) recordActiveBackend(device);
                    if (device === 'webgpu') clearWebgpuLoadStrikes();
                    this.forensics?.beat(`engine-load-${phase}`, { device: device ?? requestedDevice });
                };
                const entry = await this.embedder.load(requestedDevice, LOCAL_MODEL.enabled ? LOCAL_MODEL.dtype : spec.dtype, buildBase ? spec.repo : (localBase ?? spec.repo), localBase ? null : spec.revision);
                this.forensics?.beat('model-load-done', { device: entry.actualDevice, dtype: entry.dtype, coldStartMs: Math.round(entry.coldStartMs) });
                recordActiveBackend(entry.actualDevice);
                await this.logger.append(entry);
                await this.warnOnModelIndexDrift();
                // CDN models only: ask for Cache API persistence and evict a previous model's bytes.
                // Works from the parent because the iframe is not sandboxed and shares the cache
                // partition. cacheSeen === 0 in the log means the parent can't see that cache.
                if (!localBase) {
                    let persisted: boolean | null = null;
                    try { persisted = await navigator.storage.persist(); }
                    catch { /* private mode / unsupported */ }
                    let evicted = { seen: 0, deleted: 0 };
                    try {
                        if (typeof caches !== 'undefined') evicted = await evictStaleModelCaches(caches, spec.repo);
                    } catch (e) {
                        await this.logger.appendError('model-evict', e);
                    }
                    await this.logger.append({
                        type: 'model-delivery',
                        timestamp: new Date().toISOString(),
                        key: spec.key,
                        repo: spec.repo,
                        revision: spec.revision,
                        persisted,
                        cacheSeen: evicted.seen,
                        cacheEvicted: evicted.deleted,
                    });
                }
                // Eviction canary, as its own event so the report can count them.
                if (entry.coldStartMs >= 5000) {
                    await this.emitEvictionSuspected(entry);
                }
                // No toast either way: the modal glyph signals readiness, and a degraded load goes
                // to the console and the log.
                if (!entry.pass) {
                    console.warn(`[seek] model loaded with warnings on ${entry.actualDevice} — see the logging report (Settings → Seek).`);
                }
                this.orchestrator?.setTextOnly(false);
            } catch (e) {
                await this.logger.appendError('ensureModelLoaded', e);
                // A load cut short on purpose (plugin unload, Delete model) says nothing
                // about whether an engine can load.
                const cutShort = this.unloading || (e as { code?: string } | null)?.code === 'DISPOSED';
                if (!cutShort && textOnlyFallback(activeModelSpec(this.settings))) this.enterTextOnly(e);
                throw e;
            } finally {
                this.popTaskContext('model-load');
            }
        })();
        // Only an in-flight load is memoized. Kept after it settled, the promise would
        // vouch for a model that a failed embedder.recycle() has since lost.
        this.modelLoadPromise = load;
        const settled = () => { if (this.modelLoadPromise === load) this.modelLoadPromise = null; };
        load.then(settled, settled);
        return load;
    }

    // Every engine failed: serve keyword-only search until a load succeeds (text-only.ts). Drop
    // the failed attempt's iframe so it holds no half-built session or WASM heap.
    private enterTextOnly(e: unknown): void {
        const error = e instanceof Error ? e.message : String(e);
        const network = isNetworkFailure(error, window.navigator?.onLine !== false);
        this.textOnly = { error, since: Date.now(), network };
        if (network) {
            const delay = networkRetryDelayMs(this.netRetries);
            this.netRetryAt = Date.now() + delay;
            // Events alone are not enough: a weak signal fires none, and one inside the delay is dropped.
            window.clearTimeout(this.netRetryTimer);
            this.netRetryTimer = window.setTimeout(() => this.retryAfterNetwork(), Math.max(delay, 10_000));
        }
        this.orchestrator?.setTextOnly(true);
        try { this.embedder.teardown(); } catch { /* nothing resident */ }
        this.forensics?.beat('text-only');
        if (!this.textOnlyNotified) {
            this.textOnlyNotified = true;
            new Notice(network ? NETWORK_NOTICE : TEXT_ONLY_NOTICE, 8000);
        }
    }

    // After a failed download: on a timer, back online, or back in the app.
    private retryAfterNetwork(): void {
        if (!this.textOnly?.network || this.textOnlyRetry || this.unloading) return;
        if (this.netRetries >= NETWORK_RETRY_MAX || Date.now() < this.netRetryAt) return;
        // Hidden or offline: do not spend a try, the foreground / online event comes back here.
        if (window.navigator?.onLine === false || this.visibilityDoc?.visibilityState === 'hidden') return;
        this.netRetries++;
        void this.retryModelLoad();
    }

    // For search: resolves when the model is loaded OR the plugin is text-only, in
    // which case the orchestrator ranks on keywords and never asks for an embed.
    // Rejects only where there is no text-only rung (textOnlyFallback is false).
    private ensureSearchReady(): Promise<void> {
        if (this.textOnly && !this.modelLoadPromise) return Promise.resolve();
        return this.ensureModelLoaded().catch((e) => { if (!this.textOnly) throw e; });
    }

    // The open modal's per-query gate. While the orchestrator is text-only (a retry in flight
    // included) it embeds nothing, so a query has nothing to wait for.
    private ensureModalReady(): Promise<void> {
        return this.orchestrator.textOnly ? Promise.resolve() : this.ensureSearchReady();
    }

    // Walk the whole ladder again; true when a model is loaded afterwards. Single-flight. The
    // orchestrator stays text-only meanwhile, so the open modal keeps answering on keywords, and
    // a headless query waits for the outcome. `again`: the caller changed something (the compute
    // setting) after the in-flight retry started, so if that one fails, walk the ladder once more.
    retryModelLoad(opts?: { again?: boolean }): Promise<boolean> {
        if (this.textOnlyRetry) {
            const inFlight = this.textOnlyRetry;
            return opts?.again ? inFlight.then((ok) => ok || this.retryModelLoad()) : inFlight;
        }
        if (!this.textOnly) return Promise.resolve(this.embedder.loaded);
        this.textOnly = null;
        this.textOnlyRetry = this.ensureModelLoaded().then(() => {
            // Edits held back while text-only are embedded now.
            this.catchUpPending = true;
            this.runCatchUp();
            return true;
        }, () => false).finally(() => { this.textOnlyRetry = null; });
        return this.textOnlyRetry;
    }

    async saveSettings(): Promise<void> {
        await this.saveData(this.settings);
    }

    // Once per session: model drift can't self-heal without a reindex.
    private modelDriftWarned = false;
    // Resource URL of the SEEK_MODEL_DIR folder (model-registry.ts BUILD_MODEL_DIR), or null.
    // An absolute path is served through the same origin prefix as any vault resource URL.
    private buildModelBase(): string | null {
        const ra = this.app.vault.adapter as unknown as { getResourcePath?: (p: string) => string };
        if (!BUILD_MODEL_DIR || !ra.getResourcePath) return null;
        if (!BUILD_MODEL_DIR.startsWith('/')) {
            return ra.getResourcePath(BUILD_MODEL_DIR.replace(/\/+$/, '')).split('?')[0].replace(/\/+$/, '');
        }
        const prefix = ra.getResourcePath('x').match(/^[a-z]+:\/\/[^/]+\//)?.[0];
        return prefix ? prefix + encodeURI(BUILD_MODEL_DIR.replace(/^\/+|\/+$/g, '')) : null;
    }

    // Settings: Paragraph passages. Marks the index stale through the ordinary identity gate.
    // With the sidecar off that gate does not run, so show the notice here.
    async onChunkingSettingChanged(): Promise<void> {
        await this.saveSettings();
        await this.orchestrator.applyChunkingSetting();
        if (await this.enforceIndexIdentity() || this.settings.sidecarEnabled) return;
        const meta = await this.store.getMeta().catch(() => null);
        if (meta?.lastIndexedAt && !identityMatches(identityFromMeta(meta), pluginIdentity())) new Notice(INDEX_STALE_MSG, 0);
    }

    async enforceIndexIdentity(): Promise<boolean> {
        // Sidecar off: only the warn-only check runs (warnOnModelIndexDrift).
        if (!this.settings.sidecarEnabled) return false;
        // A debug override keys the loaded model off the override while the identity keys off the
        // shipped MODEL_ID, so the cascade would loop.
        if (resolveOverrideSpec(this.settings)) return false;
        // A heal is already running. Report "handled" so the caller skips the normal catch-up.
        if (this.identityHealInFlight) return true;
        // A build or delta is running: its meta is mid-stamp, so an identity check would race it and could
        // "heal" an index about to stamp itself current. Not handled; the next poll rechecks. ReconcilePoll
        // checks isIndexBusy() first, so this covers the other callers.
        if (this.orchestrator.isWriting()) return false;

        const meta = await this.store.getMeta().catch(() => null);
        if (!meta) return false; // store unreadable mid-teardown; the 5-min poll rechecks
        // An empty index isn't stale. Use the count, NOT lastIndexedAt: a hydrate-only device
        // holds chunks with a null lastIndexedAt.
        if ((await this.store.count()).chunks === 0) return false;

        if (identityMatches(identityFromMeta(meta), pluginIdentity())) {
            this.identityHealNotified = false; // re-arm reporting
            // Scoped to 'version' so a concurrent 'drift' degradation isn't cleared here.
            if (this.degradedReason === 'version') { this.indexHealth = 'healthy'; this.degradedReason = null; this.peerSyncPending = false; }
            return false;
        }

        const cur = pluginIdentity();
        const firstReport = !this.identityHealNotified;
        this.identityHealNotified = true;
        if (firstReport) {
            await this.logger.appendError('index-identity-mismatch', new Error(
                `stored chunker=${meta.chunkerVersion} model=${meta.modelId} rev=${meta.revision} chunking=${meta.chunking ?? 'default'} dim=${meta.embeddingDim}` +
                ` → build chunker=${cur.chunkerVersion} model=${cur.modelId} rev=${cur.revision} chunking=${cur.chunking ?? 'default'} dim=${cur.dim}`)).catch(() => {});
        }

        this.identityHealInFlight = true;
        try {
            // 1. Hydrate from a matching peer (embed-free). With no compatible producer this
            //    returns acceptedProducers:0 without touching the index.
            const rebuilt = await this.orchestrator.rebuildFromSidecar();
            if (rebuilt && rebuilt.acceptedProducers > 0) {
                this.identityHealNotified = false; // healed
                if (this.degradedReason === 'version') { this.indexHealth = 'healthy'; this.degradedReason = null; this.peerSyncPending = false; }
                return true;
            }

            // 1b. No matching peer: stamp an index that is unstamped but provably current (same
            //     model and dim, files unchanged). Seconds instead of a full re-embed. Only a
            //     genuinely old index ('stale') falls through.
            const healed = await this.orchestrator.reconcileIdentityInPlace();
            if (healed === 'stamped') {
                this.identityHealNotified = false;
                this.indexHealth = 'healthy';
                this.degradedReason = null;
                this.peerSyncPending = false;
                return true;
            }
            if (healed === 'drained') {
                // Healed, but a few edits are deferred (model not loaded). The catch-up drain and a
                // later poll finish and stamp it.
                this.indexHealth = 'degraded';
                // Leave degradedReason alone: this is not an old-format index, so it must not raise
                // the stale banner, and a concurrent 'drift' reason should persist.
                return true;
            }

            // 2. A genuinely old index and nothing to heal it from. Never auto-reindex here, on any
            //    platform: a re-embed leaves search partial while it runs and can get a phone killed, so
            //    it needs the user's consent. Mark the index version-stale and let the modal banner carry
            //    the action. It stays searchable meanwhile, by keywords only if the vector width changed.
            //    The embed-free heals above retry on every poll.
            //
            //    A peer sidecar that is present but not at this identity yet is still syncing and will
            //    hydrate us: 'recovering', nothing to do. Only without a peer is it 'degraded'.
            const peerComing = await this.orchestrator.peerSidecarPresent();
            this.indexHealth = peerComing ? 'recovering' : 'degraded';
            this.degradedReason = 'version';
            this.peerSyncPending = peerComing;
            if (firstReport) {
                // Syncing self-heals, so its toast is brief; the stale one is sticky (duration 0).
                if (peerComing) new Notice(INDEX_SYNCING_MSG, 8000);
                else new Notice(INDEX_STALE_MSG, 0);
            }
            return true;
        } finally {
            this.identityHealInFlight = false;
        }
    }

    // True while the index is being built or mutated. ReconcilePoll skips its tick then, so a build
    // longer than the poll interval is never healed or reconciled out from under itself.
    // identityHealInFlight is separate: enforceIndexIdentity reports it as handled, not busy.
    isIndexBusy(): boolean {
        return this.catchUpRunning || this.flushQueue.flushing || this.driftRecoveryRunning
            || (this.orchestrator?.isWriting() ?? false);
    }

    // Write the diagnostic report (seek-report.json plus a seek-report.md summary) and open the
    // summary.
    async openLoggingReport(): Promise<void> {
        try {
            const path = await this.logger.writeReport(this.settings.redactReport);
            const file = this.app.vault.getAbstractFileByPath(path);
            if (file instanceof TFile) await this.app.workspace.getLeaf(false).openFile(file);
            new Notice(`Seek: report written to ${path} (summary) and seek-report.json (full data)`, 6000);
        } catch (e) {
            await this.logger.appendError('generate-log', e);
            new Notice('Seek: could not write the logging report. See the developer console.', 6000);
        }
    }

    // Runs after every model load: vectors from a different model than the index's make dense
    // scores garbage, so tell the user to reindex. An unstamped index reads as
    // LEGACY_ENGLISH_MODEL_ID.
    private async warnOnModelIndexDrift(): Promise<void> {
        if (this.modelDriftWarned) return;
        try {
            const meta = await this.store.getMeta();
            if (meta.lastIndexedAt === null) return;     // empty index: the first reindex stamps it
            const indexModel = meta.modelId ?? LEGACY_ENGLISH_MODEL_ID;
            const revision = pluginIdentity().revision;
            if (deltaMustWait(meta, {
                modelId: this.embedder.modelId, revision,
                chunking: meta.chunking,   // not a model question; the identity gate reports it
                hasContentId: activeModelSpec(this.settings).weightsId != null,
            }, false)) {
                this.modelDriftWarned = true;
                new Notice(
                    'Seek: the index was built with a different embedding model. Until you reindex in ' +
                    'Settings → Seek → Index, search may only match keywords and edits are not indexed.',
                    15000,
                );
                await this.logger.appendError('model-index-drift', new Error(
                    `index=${indexModel}@${meta.revision} loaded=${this.embedder.modelId}@${revision}`));
            }
        } catch { /* meta unavailable (store closed mid-teardown) — next load rechecks */ }
    }

    // ---- Incremental indexing ----
    //
    // Leaving a note queues it if it changed, and an idle debounce flushes the queue, so nothing is
    // indexed mid-edit. Backgrounding (hidden, pagehide, window blur) flushes at once: it is the last
    // safe write window on iOS. Creates, deletes, renames and external modifies are watched directly.
    // flush-queue.ts decides per flush what to embed now and what to defer.
    //
    // The catch-up drain embeds what was deferred: after each flush and when a search ends, never per
    // keystroke. reconcileOnLoad and ReconcilePoll backstop anything missed.
    //
    // Two guards make external events safe, keep both: the debounce is capped (nextFlushDelay), or a
    // trickling sync never drains; and a modify is checked against the stored FileRecord, or an iCloud
    // mtime re-stamp of unchanged notes would re-embed them.
    private wireIncrementalIndexing(): void {
        this.lastActiveFile = this.app.workspace.getActiveFile();

        // Index the note you LEAVE, not the one you arrive at.
        this.registerEvent(this.app.workspace.on('active-leaf-change', () => {
            const left = this.lastActiveFile;
            this.lastActiveFile = this.app.workspace.getActiveFile();
            if (left) void this.flushQueue.enqueueIfDirty(left);
        }));

        // External edits. Same debounce as 'create': both need an embed.
        this.registerEvent(this.app.vault.on('modify', (f) => {
            if (!(f instanceof TFile) || !isIndexableFile(f, this.settings.indexBases)) return;
            // Skip the open note: every autosave fires modify, which would re-arm the debounce
            // mid-thought. active-leaf-change and the blur handler own it, so nothing is dropped.
            if (f.path === this.app.workspace.getActiveFile()?.path) return;
            void this.flushQueue.enqueueIfDirty(f);
        }));

        this.registerEvent(this.app.vault.on('create', (f) => {
            if (f instanceof TFile && isIndexableFile(f, this.settings.indexBases)) this.flushQueue.created(f);
        }));
        this.registerEvent(this.app.vault.on('delete', (f) => {
            if (!(f instanceof TFile) || !isIndexableFile(f, this.settings.indexBases)) return;
            this.flushQueue.removed(f.path);
        }));
        this.registerEvent(this.app.vault.on('rename', (f, oldPath) => {
            this.flushQueue.renamed(oldPath, f instanceof TFile && isIndexableFile(f, this.settings.indexBases) ? f : null);
        }));

        // Desktop alt-tab: same intent as visibilitychange:hidden.
        this.registerDomEvent(window, 'blur', () => this.flushOnBackground());
    }

    // Capture the note being edited (it may never have fired active-leaf-change) and flush now,
    // before the OS can reclaim the WebView.
    private flushOnBackground(): void {
        const active = this.app.workspace.getActiveFile();
        const flushed = active
            ? this.flushQueue.enqueueIfDirty(active).then(() => this.flushQueue.flush())
            : this.flushQueue.flush();
        // Free the model before iOS can kill the backgrounded WebView. Chained after the flush so
        // the unload predicate sees its settled state.
        if (isMobilePlatform()) void flushed.then(() => this.maybeUnloadEmbedder('background')).catch(() => {});
    }

    // Startup diff of the persisted index against the vault. Deletes and moves apply now, model-free.
    // Edits are deferred on every platform: a model load at startup would cost ~250 MB even if the user
    // never searches, so the first search's load drives the embed through runCatchUp.
    private async reconcileOnLoad(): Promise<void> {
        if (!this.orchestrator) return;
        this.pushTaskContext('reconcile');
        try {
            if (MANUAL_FIRST_INDEX && (await this.store.count()).chunks === 0) return;
            const { dirty, deleted } = await this.orchestrator.computeDelta();
            if (dirty.length === 0 && deleted.length === 0) return;
            await this.orchestrator.reindexDelta(dirty, deleted, { embed: false });
            if (dirty.length > 0) this.catchUpPending = true;
        } catch (e) {
            await this.logger.appendError('reconcileOnLoad', e).catch(() => {});
        } finally {
            this.popTaskContext('reconcile');
        }
    }

    // Session signal from the modal: opening and each keystroke = active (pauses the drain);
    // query settled or modal closed = inactive, which triggers it.
    private onSearchActivity(active: boolean): void {
        this.searchActiveTimestamp = active ? Date.now() : null;
        // A safe window: drive both deferred drains. Each is a no-op without pending work.
        if (!active) { this.runCatchUp(); this.runDriftRecovery(); }
    }

    // Query-lifecycle signal (see queryInFlightCount): true when a query embed starts, false when
    // its results settle. The last one out triggers the drains. The max(0) absorbs an unbalanced
    // false, e.g. from a torn-down modal.
    private onQueryInFlight(inFlight: boolean): void {
        this.queryInFlightCount = Math.max(0, this.queryInFlightCount + (inFlight ? 1 : -1));
        if (this.queryInFlightCount === 0) { this.runCatchUp(); this.runDriftRecovery(); }
    }

    // Run a headless query (CLI, deep link) under the same gate as the modal, so a running drain
    // or bulk flush yields at its next batch boundary. The finally edge restarts it.
    private async withQueryInFlight<T>(fn: () => Promise<T>): Promise<T> {
        this.onQueryInFlight(true);
        try {
            return await fn();
        } finally {
            this.onQueryInFlight(false);
        }
    }

    // Banner spec for the search modal, or null when there is nothing to say. The modal
    // re-evaluates it on each open.
    private indexNotice(): IndexBanner | null {
        // Text-only outranks the index-state banners: it changes what every result means.
        if (this.textOnly) {
            return {
                message: this.textOnly.network ? NETWORK_BANNER_MSG : TEXT_ONLY_BANNER_MSG, tone: 'warn', showAction: false, textOnly: true,
                action: { label: TEXT_ONLY_RETRY_LABEL, busyMessage: TEXT_ONLY_RETRYING_MSG, run: () => this.retryModelLoad() },
            };
        }
        return indexBannerSpec(this.indexHealth, this.degradedReason, this.peerSyncPending);
    }

    // Mirror of enforceIndexIdentity: this index matches the build, but a peer's sidecar was refused
    // for a newer chunkerVersion, so the fix is updating Seek, not reindexing. Call after every
    // reconcile or hydrate. Never overwrite a 'version' or 'drift' reason (a real local problem), and
    // clear only a banner set here.
    applyPeerAheadBanner(): void {
        const ahead = this.orchestrator?.peerAhead ?? false;
        if (ahead) {
            if (this.degradedReason === 'version' || this.degradedReason === 'drift') return;
            this.indexHealth = 'degraded';
            this.degradedReason = 'peer-ahead';
            if (!this.peerAheadNotified) {
                this.peerAheadNotified = true;
                new Notice(INDEX_PEER_AHEAD_MSG, 8000);
            }
        } else {
            this.peerAheadNotified = false;
            if (this.degradedReason === 'peer-ahead') { this.indexHealth = 'healthy'; this.degradedReason = null; }
        }
    }

    // ── Companion Seek Logger event relay ────────────────────────────────────
    // Re-broadcasts settled searches and result-opens on the workspace event bus for the separate
    // "seek-logger" plugin, which harvests usage for offline evals. No listeners without it. A
    // listener throw must never reach the search or open path. Gated by the hidden
    // searchEventRelay setting.
    private emitSeekSearch(entry: SearchEntry, shown: ScoredChunk[]): void {
        if (!this.settings.searchEventRelay) return;
        try {
            (this.app.workspace as unknown as { trigger(name: string, ...data: unknown[]): void }).trigger('seek:search', {
                v: 1,
                searchId: entry.searchId,
                timestamp: entry.timestamp,
                query: entry.query,
                cleanedQuery: entry.cleanedQuery,
                filters: entry.filters,
                topK: entry.topK,
                identity: {
                    ...pluginIdentity(),
                    pluginVersion: this.manifest.version,
                    alpha: entry.alpha,
                    recencyWeight: entry.recencyWeight,
                    recencyKey: entry.recencyKey,
                    bm25Coverage: entry.bm25Coverage,
                    prefixLastToken: entry.prefixLastToken,
                    synonymExpansion: entry.synonymExpansion,
                    searchableProperties: entry.searchableProperties,
                    headingsField: entry.headingsField,
                    bm25Bound: entry.bm25Bound,
                },
                // `rank` is the display rank, not the candidate-union rank fusedTop50 carries.
                // chunk_id is the DISPLAYED chunk; rank_chunk_id, present only on a display-chunk
                // swap, is the chunk that ranked the note (joins fusedTop50 / ClickEntry).
                shown: shown.map((r, i) => ({
                    rank: i + 1,
                    chunk_id: r.chunk_id,
                    ...(r.rank_chunk_id && { rank_chunk_id: r.rank_chunk_id }),
                    note_path: r.note_path,
                    title: r.title,
                    score: r.score,
                    dense: r.ranking_signals.dense,
                    denseRaw: r.ranking_signals.denseRaw,
                    bm25: r.ranking_signals.bm25,
                    recency: r.ranking_signals.recency,
                    title_boost: r.ranking_signals.title_boost,
                    start_line: r.start_line,
                    heading_path: r.heading_path,
                    snippet: r.snippet,
                })),
            });
        } catch (e) {
            console.error('[seek] seek:search relay failed:', e);
        }
    }

    private emitSeekOpen(info: ResultOpenInfo): void {
        if (!this.settings.searchEventRelay) return;
        const { r, rank, titleNavOpen, newTab, openTarget, searchId, dwellMs, openMethod, decision } = info;
        try {
            (this.app.workspace as unknown as { trigger(name: string, ...data: unknown[]): void }).trigger('seek:result-open', {
                v: 1,
                searchId,
                timestamp: new Date().toISOString(),
                chunk_id: r.chunk_id,
                ...(r.rank_chunk_id && { rank_chunk_id: r.rank_chunk_id }),
                note_path: r.note_path,
                rank,
                score: r.score,
                dense: r.ranking_signals.dense,
                bm25: r.ranking_signals.bm25,
                recency: r.ranking_signals.recency,
                title_boost: r.ranking_signals.title_boost,
                titleNavOpen,
                dwellMs,
                newTab,
                openTarget,
                // click | mod-click | tap | enter | mod-enter. Additive, still v:1.
                openMethod,
                // Open-position verdict (open-position.ts) and its inputs. Additive, still v:1.
                openAt: decision.openAt,
                openReason: decision.reason,
                ...openSignalFields(r),
                start_line: r.start_line,
                heading_path: r.heading_path,
            });
        } catch (e) {
            console.error('[seek] seek:result-open relay failed:', e);
        }
    }

    // Opens the modal without waiting for the model, which can take seconds to load cold. The
    // load starts now, overlapping the user's typing, and the modal awaits it when a query runs.
    private openSearchModal(initialQuery = ''): void {
        this.pushTaskContext('search');
        try {
            // Text-only counts as ready: there is nothing to wait for.
            const wasLoaded = this.embedder.loaded || (this.textOnly !== null && !this.textOnlyRetry);
            const loadPromise = this.ensureSearchReady();
            loadPromise.catch(() => { /* logged in ensureModelLoaded */ });
            const modal = new SeekSearchModal(
                this.app,
                this.orchestrator,
                this.logger,
                // Text-only answers on keywords at once.
                { ready: wasLoaded, promise: loadPromise, ensure: () => this.ensureModalReady() },
                this.settings,
                (active) => this.onSearchActivity(active),
                (inFlight) => this.onQueryInFlight(inFlight),
                () => this.indexNotice(),
                initialQuery,
                this.recents,
                (entry, shown) => this.emitSeekSearch(entry, shown),
                (info) => this.emitSeekOpen(info),
            );
            // iPhone with Obsidian's native interface: host it in a SuggestModal,
            // the only modal type that gets the native search bar.
            if (useNativeSearch()) new SeekNativeModal(this.app, modal).open();
            else modal.open();
        } catch (e) {
            this.logger.appendError('seek-search:open', e).catch(() => {});
            new Notice('Seek: search failed to open. See the developer console.');
        } finally {
            // Modal lifecycle isn't observable from here; pop after open().
            this.popTaskContext('search');
        }
    }

    // Headless deep-link target (obsidian://seek?query=...&mode=open): run the query and open the
    // top hit. An empty query falls back to the modal.
    private async openTopResult(query: string): Promise<void> {
        if (!query.trim()) { this.openSearchModal(); return; }
        const orchestrator = this.orchestrator;
        if (!orchestrator) { new Notice('Seek: still loading, try again in a moment'); return; }
        const notice = new Notice(`Seek: searching “${query}”…`, 0);
        this.pushTaskContext('search');
        try {
            const { results } = await this.withQueryInFlight(async () => {
                // Block on the model load: there is no modal to overlap the cold start.
                await this.ensureSearchReady();
                return orchestrator.search(query, 1);
            });
            notice.hide();
            const top = results[0];
            if (!top) { new Notice(`Seek: no results for “${query}”`); return; }
            const file = this.app.vault.getAbstractFileByPath(top.note_path);
            if (!(file instanceof TFile)) { new Notice(`Seek: top result not on disk (${top.note_path})`); return; }
            // Same landing as a modal click on this row.
            const leaf = this.app.workspace.getLeaf(false);
            await leaf.openFile(file);
            scrollLeafForOpen(leaf, top, resultOpenDecision(top, this.settings.navTitleBoost));
        } catch (e) {
            notice.hide();
            this.logger.appendError('seek:protocol-open', e).catch(() => {});
            new Notice('Seek: could not open the result. See the developer console.');
        } finally {
            this.popTaskContext('search');
        }
    }

    // Fire-and-forget catch-up drain. A cheap no-op unless something was deferred, the model is
    // warm and the window is safe.
    runCatchUp(): void {
        void this.drainCatchUpCore();
    }

    // The awaitable core of runCatchUp(), also used by resume and join. Bounded bursts on mobile
    // (catchup.ts), one unbounded burst on desktop. pending:true means a later trigger must
    // re-fire. onProgress streams the "Indexed N files" line to the settings tab.
    private async drainCatchUpCore(onProgress?: (msg: string) => void): Promise<{ pending: boolean }> {
        if (!this.catchUpPending || this.catchUpRunning || !this.embedder.loaded || !this.orchestrator) return { pending: this.catchUpPending };
        // The remainder of a paused rebuild is dirty on purpose. Checked here because every
        // trigger funnels through; Resume clears the latch before it drains.
        if (this.indexPaused) return { pending: this.catchUpPending };
        if (this.indexPauseRequested) {   // Pause landed before the drain began (a join's hydrate)
            await this.latchPaused();
            return { pending: true };
        }
        if (activeDocument.hidden || this.indexingBlocked) return { pending: this.catchUpPending };   // never start in a bad window
        // See peerAheadDefer in flushDirty. catchUpPending stays set, so the drain resumes once the
        // user updates Seek.
        if (isMobilePlatform() && this.orchestrator.peerAhead) return { pending: this.catchUpPending };
        this.catchUpRunning = true;
        const orchestrator = this.orchestrator;
        const mobile = isMobilePlatform();
        const pacer = new CompositorPacer();
        const progress = (msg: string): void => {
            onProgress?.(msg);
            if (orchestrator.getReindexJob()?.state === 'running') this.onReindexJobProgress?.(msg);
        };
        this.pushTaskContext('catchup');
        try {
            const { pending } = await drainCatchUp({
                // Feed the status card with the remaining backlog, not the first count.
                computeDelta: async () => {
                    const delta = await orchestrator.computeDelta();
                    const dirty = await this.withoutHeldNotes(delta.dirty);
                    this.incrementalFiles = dirty.length;
                    return { ...delta, dirty };
                },
                reindexDelta: (d, del, opts) => orchestrator.reindexDelta(d, del, { ...opts, onProgress: progress }),
                isHidden: () => activeDocument.hidden,
                isSearchActive: () => this.indexingBlocked,
                isPaused: () => this.indexPauseRequested,
                pace: () => pacer.pace(),
                maxFiles: mobile ? CATCHUP_MAX_FILES_PER_BURST : undefined,
                budgetMs: mobile ? CATCHUP_BURST_BUDGET_MS : undefined,
            });
            this.catchUpPending = pending;
            if (this.indexPauseRequested) {
                if (pending) {
                    await this.latchPaused();
                    return { pending };
                }
                this.indexPauseRequested = false;   // the last note landed first: nothing left to pause
            }
            // Emptying the backlog of a live rebuild (a resume or a join) completes the job:
            // whole-index calibration, lastFullReindex, the BM25 blob.
            const job = orchestrator.getReindexJob();
            if (!pending && !this.indexPaused && job?.state === 'running') {
                await orchestrator.finishReindexJob();
            }
            if (!pending && this.embedder.device === 'webgpu') clearWebgpuCrashStrikes();
            return { pending };
        } catch (e) {
            await this.logger.appendError('runCatchUp', e).catch(() => {});
            this.catchUpPending = true;  // unknown state: let a later trigger retry
            if (this.indexPauseRequested) await this.latchPaused();
            return { pending: true };
        } finally {
            this.incrementalFiles = 0;
            this.popTaskContext('catchup');
            this.catchUpRunning = false;
            this.onReindexJobProgress?.();
            if (this.catchUpRefire) {
                this.catchUpRefire = false;
                this.runCatchUp();
            }
            // A retry that failed again sits in a longer backoff step now.
            this.armCommitRetry();
        }
    }

    // A phone running the model on its CPU, where a full index can take hours.
    get slowCpuPhone(): boolean {
        return isMobilePlatform() && this.embedder.device === 'wasm';
    }

    // On such a phone a mostly unindexed vault waits for the user to start it (their rebuild
    // has a running job). Only never-indexed notes are held: edits to indexed ones go
    // through. Held notes do not count as pending, so the model can unload; ReconcilePoll
    // and the next start look again.
    private async withoutHeldNotes(dirty: string[]): Promise<string[]> {
        this.heldNotes = new Set();
        if (!this.slowCpuPhone || dirty.length <= BULK_DELTA_THRESHOLD || this.orchestrator?.getReindexJob()?.state === 'running') return dirty;
        const indexed = new Set((await this.store.listFileRecords()).map(r => r.note_path));
        const known = dirty.filter(p => indexed.has(p));
        const missing = dirty.length - known.length;
        if (missing <= BULK_DELTA_THRESHOLD || missing <= indexed.size) return dirty;
        if (!this.slowCpuNotified) { this.slowCpuNotified = true; new Notice(INDEX_SLOW_CPU_MSG, 15000); }
        this.heldNotes = new Set(dirty.filter(p => !indexed.has(p)));
        return known;
    }

    // Stop a rebuild now: the full pass, or the drain of a resume or join. The note being embedded is
    // aborted; only the dispatch already on the device still runs. Committed notes stay searchable, the
    // rest stay dirty. An ordinary catch-up of edited notes has no job and is not pausable.
    pauseIndexing(): void {
        const jobRunning = this.reindexJob?.state === 'running';
        if (!this.isIndexing && !jobRunning && !this.indexPaused && !this.joinStarting) return;
        this.indexPauseRequested = true;
        // Between drains (search open, app was hidden) nothing is polling: latch here.
        if (jobRunning && !this.isIndexing && !this.catchUpRunning) void this.latchPaused();
    }

    private async latchPaused(): Promise<void> {
        this.indexPauseRequested = false;
        this.indexPaused = true;
        await this.orchestrator?.markReindexJobPaused();
        this.onReindexJobProgress?.();
    }

    // Back in the foreground: restart what hiding the app stopped. drainCatchUp returns `pending` when
    // hidden and nothing else re-fires it. A rebuild reloads the model if iOS took it; plain pending
    // edits wait for a warm one.
    private resumeOnForeground(): void {
        if (this.catchUpRunning) { this.catchUpRefire = true; return; }
        if (!this.catchUpPending || this.indexPaused) return;
        if (this.embedder.loaded) { this.runCatchUp(); return; }
        if (this.reindexJob?.state !== 'running') return;
        this.ensureModelLoaded().then(() => this.runCatchUp(),
            e => this.logger.appendError('foreground-resume', e).catch(() => {}));
    }

    // Notes a full reindex will cover (settings progress denominator).
    countIndexable(): number { return this.orchestrator?.countIndexable() ?? 0; }

    // Resume a paused reindex by draining the remainder through catch-up. computeDelta finds the
    // un-embedded files plus anything changed during the pause. Resolves when the remainder drains
    // or a stop condition defers it to a background trigger.
    async resumeIndexing(onProgress?: (msg: string) => void): Promise<void> {
        if (!this.indexPaused || !this.orchestrator) return;
        this.indexPauseRequested = false;
        // Model first: a failed load must leave the rebuild paused, not advertised to peers as
        // running.
        try {
            await this.ensureModelLoaded();
        } catch (e) {
            new Notice('Seek: the model could not load, so the rebuild stays paused.', 6000);
            throw e;
        }
        if (!this.indexPaused) return;
        if (this.indexPauseRequested) { this.indexPauseRequested = false; return; }   // paused again while the model loaded
        this.indexPaused = false;
        await this.orchestrator.markReindexJobRunning();
        this.catchUpPending = true;
        const { pending } = await this.drainCatchUpCore(onProgress);
        // Fully drained = full coverage. If deferred, leave health as-is.
        if (!pending) {
            this.indexHealth = 'healthy';
            this.degradedReason = null;
        }
    }

    // A peer's rebuild this device can continue, or null. Reads producer metas only.
    async findJoinableReindex(): Promise<{ job: ReindexJob; deviceId: string } | null> {
        if (!this.orchestrator) return null;
        return this.orchestrator.findJoinableJob().catch(() => null);
    }

    // Continue a peer's rebuild here (reindex-job.ts): drop this device's index, hydrate what the
    // participants already embedded, then embed the rest through the catch-up drain.
    async joinPeerReindex(job: ReindexJob, onProgress?: (msg: string) => void): Promise<void> {
        if (!this.orchestrator) return;
        if (this.orchestrator.isWriting()) {
            new Notice('Seek: indexing is already running.', 4000);
            return;
        }
        // Model first: joining drops this device's index, and a device whose model
        // cannot load would be left with only what hydrated and no way to finish.
        this.indexPauseRequested = false;
        this.joinStarting = true;
        try {
            await this.ensureModelLoaded();
        } catch (e) {
            new Notice('Seek: the model could not load, so this device kept its index.', 6000);
            throw e;
        } finally {
            this.joinStarting = false;
        }
        if (this.indexPauseRequested) { this.indexPauseRequested = false; return; }   // paused first: keep this index
        if (this.orchestrator.isWriting()) return;
        this.indexPaused = false;
        this.pushTaskContext('indexing');
        try {
            await this.orchestrator.joinReindexJob(job);
        } finally {
            this.popTaskContext('indexing');
        }
        this.catchUpPending = true;
        const { pending } = await this.drainCatchUpCore(onProgress);
        if (!pending) {
            this.indexHealth = 'healthy';
            this.degradedReason = null;
        }
    }

    // Persistent-drift escalation from the orchestrator. At most once per index generation, so a
    // degraded index tripping drift on every keystroke doesn't re-arm recovery; any later mutation
    // bumps the generation.
    private onPersistentDrift(): void {
        if (!this.orchestrator) return;
        const currentGen = this.orchestrator.currentGeneration();
        const { schedule } = driftRecoveryDecision({
            running: this.driftRecoveryRunning,
            health: this.indexHealth,
            lastRecoveryGen: this.lastDriftRecoveryGen,
            currentGen,
        });
        if (!schedule) return;
        this.lastDriftRecoveryGen = currentGen;
        this.driftRecoveryPending = true;
        this.runDriftRecovery();
    }

    // The embed-free recovery ladder: sidecar hydrate, warm, verify. Never re-embed here; that is
    // not the fix for a row-space coupling bug. Doesn't need the model loaded. On exhaustion it
    // sets indexHealth 'degraded' and logs, with no Notice.
    private runDriftRecovery(): void {
        if (!this.driftRecoveryPending || this.driftRecoveryRunning || !this.orchestrator) return;
        if (activeDocument.hidden || this.indexingBlocked) return;   // never start in a bad window
        this.driftRecoveryRunning = true;
        this.indexHealth = 'recovering';
        const orchestrator = this.orchestrator;
        void (async () => {
            // The generation verifyCoherent evaluated; -1 until we reach verify. A reindex or delta
            // can land mid-verify (we don't hold the write mutex) and then owns the outcome, so
            // commit our verdict only if this generation is still live, or a stale 'degraded' sticks.
            let verifiedGen = -1;
            try {
                // Reconcile IDB against the vault. Null no-op when the sidecar is off. Holds the
                // write mutex, so it can't overlap a reindex's store.close().
                await orchestrator.hydrateSidecar();
                // Rebuild frame and BM25 from one IDB snapshot. A no-op on cold mobile, where the
                // verify below rebuilds them.
                await orchestrator.warmCaches('drift-recovery');
                verifiedGen = orchestrator.currentGeneration();
                const ok = await orchestrator.verifyCoherent();
                if (orchestrator.currentGeneration() !== verifiedGen) {
                    // Raced: the other writer owns the outcome. Leave health and the suppression key
                    // untouched, so the new generation can re-arm recovery.
                } else {
                    this.commitDriftHealth(ok ? 'healthy' : 'degraded', verifiedGen);
                    if (ok) {
                        /* intentionally empty: the re-couple succeeded and is already committed as 'healthy' above — nothing further to do */
                    } else {
                        console.error('[seek] drift auto-recovery exhausted (embed-free warm + sidecar reconcile did not re-couple the frame/BM25 row space) — indexHealth=degraded; a full reindex recovers it');
                    }
                }
            } catch (e) {
                // verifyCoherent throws if a concurrent reindex closed the store mid-read, so degrade
                // only on a genuine failure.
                if (verifiedGen < 0) {
                    // Threw before verify (e.g. a hydrate failure).
                    this.commitDriftHealth('degraded', orchestrator.currentGeneration());
                    await this.logger.appendError('runDriftRecovery', e).catch(() => {});
                } else if (orchestrator.currentGeneration() === verifiedGen) {
                    // Generation unchanged: a real failure, e.g. a corrupt store.
                    this.commitDriftHealth('degraded', verifiedGen);
                    await this.logger.appendError('runDriftRecovery', e).catch(() => {});
                } else {
                    // A concurrent writer owns the outcome. Expected, so not logged as an error.
                }
            } finally {
                this.driftRecoveryPending = false;
                this.driftRecoveryRunning = false;
            }
        })();
    }

    // Commit a drift-recovery verdict. Set health and the suppression key together, for the same
    // generation: re-reading currentGeneration() here could suppress a state we never verified.
    private commitDriftHealth(health: 'healthy' | 'degraded', gen: number): void {
        this.indexHealth = health;
        // Tag the cause so the banner never shows the version-stale copy for drift. This can overwrite a
        // 'version' reason; the next ReconcilePoll re-detects that mismatch and restores it.
        this.degradedReason = health === 'degraded' ? 'drift' : null;
        this.lastDriftRecoveryGen = gen;
    }

    // Full reindex: drop the index and re-embed the vault. User-initiated only; automatic recovery
    // must stay embed-free. skipConfirm: the caller already confirmed. onProgress: the settings
    // tab's live progress. Returns whether a pass ran: false when refused, declined or failed.
    async runFullReindex(opts?: { skipConfirm?: boolean; onProgress?: (msg: string) => void }): Promise<boolean> {
        // Refuse to stack: the write mutex would queue a second full rebuild behind the first.
        if (this.orchestrator.isWriting()) {
            new Notice('Seek: a reindex is already running.', 4000);
            return false;
        }
        if (this.textOnly) {
            new Notice(TEXT_ONLY_INDEX_BLOCKED, 8000);
            return false;
        }
        if (!opts?.skipConfirm) {
            const message = 'This will delete the existing Seek index and re-embed every markdown file in this vault.\nProceed?';
            if (!(await new ConfirmModal(this.app, message).openAndConfirm())) return false;
            // Re-check: another reindex could have started while the dialog was open.
            if (this.orchestrator.isWriting()) {
                new Notice('Seek: a reindex is already running.', 4000);
                return false;
            }
        }

        new Notice('Seek: full reindex starting…', 4000);
        this.pushTaskContext('indexing');
        this.flushQueue.hold();
        let completed = false;
        try {
            this.indexPauseRequested = false;   // fresh run; clear any stale request
            await this.ensureModelLoaded();
            if (this.indexPauseRequested) {     // paused before the old index was dropped: keep it
                this.indexPauseRequested = false;
                new Notice('Seek: reindex stopped before it began. Your index is unchanged.', 6000);
                return false;
            }
            this.orchestrator.invalidateBm25Cache();
            this.indexPaused = false;                     // supersede a paused rebuild, or catch-up stays blocked
            const result = await this.orchestrator.reindexAll(opts?.onProgress, {
                // The pass pauses between files while a query is live, then resumes; it never aborts.
                shouldContinue: () => !this.indexingBlocked,
                // Manual pause: aborts the pass mid-note; returns paused (below).
                isPaused: () => this.indexPauseRequested,
            });
            // A paused pass is a PARTIAL index, so skip the health and version resets below.
            if (result.paused) {
                this.indexPauseRequested = false;
                this.indexPaused = true;
                new Notice(`Seek: indexing paused after ${result.committedFilePaths.length} notes. Resume to finish.`, 6000);
                return true;
            }
            completed = true;
            // Counts read back from the store, so the toast agrees with the settings card:
            // filesIndexed includes failed commits, and identical sections of a note collapse to
            // one stored row.
            const stored = await this.store.count().catch(() => null);
            const failed = result.filesIndexed - result.committedFilePaths.length;
            if (result.pass && this.embedder.device === 'webgpu') clearWebgpuCrashStrikes();
            const summary = [
                result.pass ? '✅' : '❌',
                `${stored?.files ?? result.committedFilePaths.length} files`,
                `${(result.totalDurationMs / 1000).toFixed(1)} s`,
                ...(failed > 0 ? [`${failed} to retry`] : []),
            ].join(' · ');
            new Notice(`Seek reindex: ${summary}`, 10000);

            await this.emitStorageSnapshot('post-reindex');
            // A full reindex is the terminal recovery: clear all health state.
            this.indexHealth = 'healthy';
            this.degradedReason = null;
            this.peerSyncPending = false;
            // Re-arm version reporting.
            this.identityHealNotified = false;
            return true;
        } catch (e) {
            await this.logger.appendError('seek-full-reindex', e);
            new Notice('Seek reindex: ❌ failed. See the logging report (Settings → Seek).', 10000);
            return false;
        } finally {
            this.popTaskContext('indexing');
            this.indexPauseRequested = false;   // a Pause after the last note must not hit a later drain
            this.flushQueue.release(completed);
            if (completed) {
                this.armCommitRetry();
            }
        }
    }

    // One-shot catch-up for the earliest due commit retry. A fire in a bad window re-arms a
    // minute later. A path whose backoff is exhausted never arms anything.
    private armCommitRetry(): void {
        const at = this.orchestrator?.nextCommitRetryAt(this.heldNotes) ?? null;
        if (at === null) return;
        if (this.commitRetryTimer !== null) window.clearTimeout(this.commitRetryTimer);
        this.commitRetryTimer = window.setTimeout(() => {
            this.commitRetryTimer = null;
            if (activeDocument.hidden || this.catchUpRunning) {
                this.commitRetryTimer = window.setTimeout(() => { this.commitRetryTimer = null; this.armCommitRetry(); }, 60_000);
                return;
            }
            this.catchUpPending = true;
            this.runCatchUp();
        }, Math.max(0, at - Date.now()) + 1_000);
    }

    // Snapshot for the settings Index status card. Each source is guarded on its own, so one
    // failure degrades one field rather than blanking the card.
    async getIndexStats(): Promise<IndexStats> {
        let files = 0, chunks = 0;
        try { const c = await this.store.count(); files = c.files; chunks = c.chunks; } catch { /* index not open yet */ }
        let storageMB: number | null = null, indexMB: number | null = null, modelMB: number | null = null;
        if (navigator.storage?.estimate) {
            try {
                const est = await navigator.storage.estimate();
                storageMB = est.usage != null ? est.usage / 1e6 : null;
                // Non-standard, see IndexStats.
                const details = (est as { usageDetails?: Record<string, number> }).usageDetails;
                if (details) {
                    if (typeof details.indexedDB === 'number') indexMB = details.indexedDB / 1e6;
                    if (typeof details.caches === 'number') modelMB = details.caches / 1e6;
                }
            } catch { /* unsupported */ }
        }
        // A folder-loaded model isn't in the Cache API: report the folder, not the cache
        // (which may hold another Seek build's download).
        if (BUILD_MODEL_DIR) {
            const bytes = await this.bundledModelBytes().catch(() => null);
            modelMB = bytes != null && bytes > 0 ? bytes / 1e6 : null;
        }
        // Stamp and duration from the same full entry, see IndexStats.
        let lastFullAt: string | null = null;
        let lastFullDurationMs: number | null = null;
        try {
            const entries = await this.logger.readAll();
            for (let i = entries.length - 1; i >= 0; i--) {
                if (entries[i].type !== 'index-complete') continue;
                const ic = entries[i] as IndexCompleteEntry;
                if (ic.mode !== 'full') continue;
                // A paused pass covered only part of the corpus.
                if (ic.paused) continue;
                lastFullAt = ic.timestamp;
                lastFullDurationMs = ic.totalDurationMs;
                break;
            }
        } catch { /* log unreadable */ }
        // Calibrated = background stats with σ > 0, as in SearchOrchestrator.getDenseBgStats.
        let lastUpdatedAt: string | null = null;
        let calibrated = false;
        try {
            const meta = await this.store.getMeta();
            lastUpdatedAt = meta.lastIndexedAt;
            calibrated = meta.bgMean != null && meta.bgStd != null && meta.bgStd > 0;
        } catch { /* meta unreadable */ }
        return { files, chunks, storageMB, indexMB, modelMB, lastFullAt, lastFullDurationMs, lastUpdatedAt, calibrated };
    }

    // Bytes of the SEEK_MODEL_DIR folder. Vault-relative folders only (the adapter can't see
    // outside the vault); null when unknown. 0 = no files yet: the folder syncs separately from
    // main.js.
    async bundledModelBytes(): Promise<number | null> {
        if (!BUILD_MODEL_DIR || BUILD_MODEL_DIR.startsWith('/')) return null;
        const adapter = this.app.vault.adapter;
        let total = 0;
        const walk = async (dir: string, depth: number): Promise<void> => {
            const listed = await adapter.list(dir);
            for (const f of listed.files) total += (await adapter.stat(f))?.size ?? 0;
            if (depth < 3) for (const d of listed.folders) await walk(d, depth + 1);
        };
        try { await walk(BUILD_MODEL_DIR.replace(/\/+$/, ''), 0); } catch { /* folder missing or mid-sync: report what was counted */ }
        return total;
    }

    // Download status for the settings Model section, not "loaded into memory". The parent may not
    // see the iframe's cache on iPhone, so after the cache probe this falls back to a loaded
    // embedder, then to the last model-delivery log entry. Never throws.
    async getModelStatus(): Promise<ModelStatus> {
        const spec = activeModelSpec(this.settings);
        const name = spec.label ?? (spec.repo.includes('/') ? spec.repo.split('/')[1] : spec.repo);
        // A folder build never touches the Cache API, which may hold another Seek build's
        // download. Its status is whether the folder's files are there.
        if (BUILD_MODEL_DIR) {
            const bytes = await this.bundledModelBytes();
            return { downloaded: this.embedder.loaded || (bytes ?? 0) > 0, persisted: null, name, dim: spec.dim, bundled: true };
        }
        let downloaded = false, persisted: boolean | null = null;
        if (typeof caches !== 'undefined') {
            const st = await probeModelDownloaded(caches, spec);
            downloaded = st.downloaded; persisted = st.persisted;
        }
        if (!downloaded) {
            if (this.embedder.loaded) {
                downloaded = true;
            } else {
                try {
                    const entries = await this.logger.readAll();
                    for (let i = entries.length - 1; i >= 0; i--) {
                        if (entries[i].type === 'model-delivery') {
                            const d = entries[i] as ModelDeliveryEntry;
                            if (d.cacheSeen > 0 && d.repo === spec.repo) downloaded = true;
                            break;
                        }
                    }
                } catch { /* log unreadable */ }
            }
        }
        return { downloaded, persisted, name, dim: spec.dim, bundled: false };
    }

    // Settings "Delete model": remove the active model's cached bytes and the in-memory copy. The
    // next search re-downloads it. On iPhone the parent may not see the iframe's cache, and the
    // bytes can survive until reload.
    async deleteModel(): Promise<{ deleted: number }> {
        const spec = activeModelSpec(this.settings);
        let deleted = 0;
        // First, so a download in flight cannot store a file after the sweep. Always, even if
        // the sweep then fails: getModelStatus() counts a loaded embedder as "downloaded".
        // The memo goes too, or ensureModelLoaded hands back the deleted model's promise.
        this.embedder.teardown();
        this.modelLoadPromise = null;
        try {
            if (typeof caches !== 'undefined') {
                deleted = (await deleteModelCaches(caches, spec.repo)).deleted;
            }
        } catch (e) {
            await this.logger.appendError('model-delete', e);
            throw e instanceof Error ? e : new Error(String(e));
        }
        // Otherwise getModelStatus() would read the previous load's cacheSeen > 0 as downloaded.
        await this.logger.append({
            type: 'model-delivery',
            timestamp: new Date().toISOString(),
            key: spec.key,
            repo: spec.repo,
            revision: spec.revision,
            persisted: null,
            cacheSeen: 0,
            cacheEvicted: deleted,
        });
        return { deleted };
    }

    // ---- Global observers ----

    // Catch errors that escape the explicit try/catch sites.
    private wireGlobalErrorHandlers(): void {
        this.onError = (e: ErrorEvent) => {
            // Only errors that look like ours. The renderer carries other plugins' errors too, and
            // logging those as Seek's is worse than missing one.
            const src = (e.filename ?? '') + ' ' + (e.message ?? '');
            if (!/seek|transformers|webgpu/i.test(src)) return;
            this.logger.appendError('window.onerror', e.error ?? new Error(e.message)).catch(() => {});
        };
        this.onUnhandledRejection = (e: PromiseRejectionEvent) => {
            const reason = e.reason instanceof Error ? e.reason : new Error(String(e.reason));
            const stackStr = reason.stack ?? '';
            if (!/seek|transformers|webgpu/i.test(stackStr) && !/seek|transformers|webgpu/i.test(reason.message)) return;
            this.logger.appendError('unhandledrejection', reason).catch(() => {});
        };
        window.addEventListener('error', this.onError);
        window.addEventListener('unhandledrejection', this.onUnhandledRejection);
    }

    // Log each longtask over LONG_TASK_THRESHOLD_MS with the task context it overlapped.
    private wireLongTaskObserver(): void {
        interface PolyfillObserver {
            new(cb: (list: { getEntries(): PerformanceEntry[] }) => void): PerformanceObserver;
        }
        const Ctor = (window as unknown as { PerformanceObserver?: PolyfillObserver }).PerformanceObserver;
        if (!Ctor) return;
        try {
            this.longTaskObserver = new Ctor(list => {
                for (const entry of list.getEntries()) {
                    if (entry.duration < LONG_TASK_THRESHOLD_MS) continue;
                    // `attribution[0].name` is always 'unknown' by spec. `entry.name` says which frame
                    // ('self' or a descendant iframe) and the container* fields name it.
                    const attrSrc = entry as unknown as {
                        attribution?: Array<{
                            name?: string; containerType?: string;
                            containerId?: string; containerName?: string; containerSrc?: string;
                        }>;
                    };
                    const attr = attrSrc.attribution?.[0];
                    const logEntry: LongTaskEntry = {
                        type: 'long-task',
                        timestamp: new Date().toISOString(),
                        durationMs: parseFloat(entry.duration.toFixed(2)),
                        startTimeMs: parseFloat(entry.startTime.toFixed(2)),
                        attribution: attr?.name ?? null,
                        culprit: entry.name || null,
                        containerType: attr?.containerType || null,
                        containerId: attr?.containerId || null,
                        containerName: attr?.containerName || null,
                        // Cap: an iframe src can be a multi-KB data: URL. It can also carry the vault
                        // path, so the report's redaction covers it.
                        containerSrc: attr?.containerSrc?.slice(0, 120) || null,
                        // By span overlap at task time: the observer fires only after the task ends.
                        context: this.taskCtx.attribute(entry.startTime, entry.duration),
                    };
                    this.logger.append(logEntry).catch(() => {});
                }
            });
            this.longTaskObserver.observe({ entryTypes: ['longtask'] });
        } catch (e) {
            // 'longtask' isn't supported everywhere (Safari before 16).
            console.warn('[seek] longtask observer unavailable:', e);
        }
    }

    // iOS can kill the WebView while it is backgrounded, so record state when we lose foreground.
    private wireMemoryPressureHandlers(): void {
        const emit = async (event: MemoryPressureEntry['event']) => {
            const heap = (performance as unknown as { memory?: { usedJSHeapSize: number } }).memory;
            const heapMB = heap ? heap.usedJSHeapSize / 1e6 : null;
            let storageMB: number | null = null;
            let persisted = false;
            if (navigator.storage?.estimate) {
                try {
                    const est = await navigator.storage.estimate();
                    storageMB = est.usage != null ? est.usage / 1e6 : null;
                } catch { /* swallow */ }
            }
            if (navigator.storage?.persisted) {
                try { persisted = await navigator.storage.persisted(); } catch { /* swallow */ }
            }
            const entry: MemoryPressureEntry = {
                type: 'memory-pressure',
                timestamp: new Date().toISOString(),
                event,
                heapMB,
                storageMB,
                persisted,
            };
            await this.logger.append(entry);
        };
        this.onVisibilityChange = () => {
            if (this.visibilityDoc?.visibilityState === 'hidden') {
                // Synchronous beat first: the async emit can be lost to a background kill.
                this.forensics?.beat('visibility-hidden');
                emit('visibility-hidden').catch(() => {});
                this.flushOnBackground();
            }
            else if (this.visibilityDoc?.visibilityState === 'visible') {
                this.forensics?.beat('visibility-visible');
                emit('visibility-visible').catch(() => {});
                this.resumeOnForeground();
                this.retryAfterNetwork();
            }
        };
        this.onPageHide = () => {
            this.forensics?.beat('pagehide');
            emit('pagehide').catch(() => {});
            this.flushOnBackground();
        };
        this.visibilityDoc = activeDocument;
        this.visibilityDoc.addEventListener('visibilitychange', this.onVisibilityChange);
        this.registerDomEvent(window, 'online', () => this.retryAfterNetwork());
        window.addEventListener('pagehide', this.onPageHide);
    }

    // Logged when cold start exceeded the 5 s mobile budget. A low storageUsedMB at the same
    // instant confirms the cache was emptied, rather than thermal throttling. Never throws.
    private async emitEvictionSuspected(load: import('./types').LoadEntry): Promise<void> {
        let storageUsedMB: number | null = null;
        let storageQuotaMB: number | null = null;
        let persisted: boolean | null = null;
        if (navigator.storage?.estimate) {
            try {
                const est = await navigator.storage.estimate();
                storageUsedMB = est.usage != null ? est.usage / 1e6 : null;
                storageQuotaMB = est.quota != null ? est.quota / 1e6 : null;
            } catch { /* swallow */ }
        }
        if (navigator.storage?.persisted) {
            try { persisted = await navigator.storage.persisted(); } catch { /* swallow */ }
        }
        const entry: EvictionSuspectedEntry = {
            type: 'eviction-suspected',
            timestamp: new Date().toISOString(),
            coldStartMs: load.coldStartMs,
            actualDevice: load.actualDevice,
            dtype: load.dtype,
            storageUsedMB,
            storageQuotaMB,
            persisted,
        };
        await this.logger.append(entry);
    }

    // One-shot capability probe: can the iframe fetch a vault file through
    // adapter.getResourcePath()? Gates streaming model shards that way instead of by postMessage.
    private async runAppLocalProbe(): Promise<void> {
        const adapter = this.app.vault.adapter;
        // Use the plugin's own folder: always present and hidden. A path elsewhere would leave a
        // visible folder in the user's vault.
        const dir = this.manifest.dir;
        if (!dir) return;
        const PROBE_PATH = `${dir}/.seek-applocal-probe`;
        const PROBE_BODY = 'seek-probe-v1';

        let url = '';
        try {
            await adapter.write(PROBE_PATH, PROBE_BODY);
            // `app://local/...` on desktop, `capacitor://localhost/...` on mobile.
            const ra = adapter as unknown as { getResourcePath?: (p: string) => string };
            url = ra.getResourcePath ? ra.getResourcePath(PROBE_PATH) : '';
        } catch (e) {
            const entry: AppLocalFetchEntry = {
                type: 'app-local-fetch',
                timestamp: new Date().toISOString(),
                result: 'unknown',
                url,
                httpStatus: null,
                bodyMatched: null,
                error: `probe setup failed: ${e}`,
            };
            await this.logger.append(entry);
            return;
        }

        if (!url) {
            const entry: AppLocalFetchEntry = {
                type: 'app-local-fetch',
                timestamp: new Date().toISOString(),
                result: 'unknown',
                url: '',
                httpStatus: null,
                bodyMatched: null,
                error: 'adapter.getResourcePath unavailable',
            };
            await this.logger.append(entry);
            return;
        }

        const fr = await this.embedder.appLocalFetch(url);
        const bodyMatched = fr.body == null ? null : fr.body === PROBE_BODY;
        const entry: AppLocalFetchEntry = {
            type: 'app-local-fetch',
            timestamp: new Date().toISOString(),
            result: fr.ok && bodyMatched === true ? 'ok' : 'blocked',
            url,
            httpStatus: fr.status,
            bodyMatched,
            error: fr.error,
        };
        await this.logger.append(entry);
    }

    // Lightweight storage snapshot, cheaper than the full platform probe.
    private async emitStorageSnapshot(context: string): Promise<void> {
        let storageUsedMB: number | null = null;
        let storageQuotaMB: number | null = null;
        if (navigator.storage?.estimate) {
            try {
                const est = await navigator.storage.estimate();
                storageUsedMB = est.usage != null ? est.usage / 1e6 : null;
                storageQuotaMB = est.quota != null ? est.quota / 1e6 : null;
            } catch { /* swallow */ }
        }
        const heap = (performance as unknown as { memory?: { usedJSHeapSize: number } }).memory;
        const heapMB = heap ? heap.usedJSHeapSize / 1e6 : null;
        const entry: StorageSnapshotEntry = {
            type: 'storage-snapshot',
            timestamp: new Date().toISOString(),
            context,
            storageUsedMB,
            storageQuotaMB,
            heapMB,
        };
        await this.logger.append(entry);
    }
}

// Minimal confirm dialog. window.confirm() is unreliable on mobile (the WebView can suppress
// it). Resolves false on Cancel or any dismissal.
class ConfirmModal extends Modal {
    private settled = false;
    private resolve: ((value: boolean) => void) | null = null;

    constructor(app: App, private readonly message: string) {
        super(app);
    }

    openAndConfirm(): Promise<boolean> {
        return new Promise<boolean>((resolve) => {
            this.resolve = resolve;
            this.open();
        });
    }

    onOpen(): void {
        for (const line of this.message.split('\n')) {
            this.contentEl.createEl('p', { text: line });
        }
        const buttons = this.contentEl.createDiv({ cls: 'modal-button-container' });
        const proceed = buttons.createEl('button', { text: 'Proceed', cls: 'mod-cta' });
        proceed.addEventListener('click', () => this.settle(true));
        const cancel = buttons.createEl('button', { text: 'Cancel' });
        cancel.addEventListener('click', () => this.settle(false));
    }

    onClose(): void {
        // Dismissed without a button = Cancel.
        this.settle(false);
    }

    private settle(value: boolean): void {
        if (this.settled) return;
        this.settled = true;
        this.resolve?.(value);
        this.close();
    }
}

