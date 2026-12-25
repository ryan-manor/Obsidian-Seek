// The 5-minute background poll. Sidecar files arriving from another device fire no vault events,
// so this looks for them, and does the once-per-session sidecar chores.
import type { LocalEmbedder } from './embedder';
import type { SeekLogger } from './logger';
import { isMobilePlatform } from './platform';
import type { SearchOrchestrator } from './search';
import type { TaskContext } from './task-context';

// The stranded-delta check scans every file record, so it runs far less often than the poll.
const CATCHUP_REARM_INTERVAL_MS = 20 * 60 * 1000;

// Per session. Each incomplete compaction re-chunks the whole vault; 3 lets a file that is still
// syncing clear.
const COMPACT_MAX_INCOMPLETE_RETRIES = 3;
const COALESCE_MAX_FAILURES = 3;

export interface PollHost {
    readonly orchestrator: SearchOrchestrator;
    readonly embedder: LocalEmbedder;
    readonly logger: SeekLogger;
    readonly catchUpRunning: boolean;
    readonly indexPaused: boolean;
    catchUpPending: boolean;
    isIndexBusy(): boolean;
    enforceIndexIdentity(): Promise<boolean>;
    applyPeerAheadBanner(): void;
    runCatchUp(): void;
    pushTaskContext(c: TaskContext): void;
    popTaskContext(c: TaskContext): void;
}

// `Done` and `Failed` latch for the session. `Running` guards a step that outlives a poll tick.
export class ReconcilePoll {
    private orphanSweepDone = false;
    private orphanSweepRunning = false;
    private backfillDone = false;
    private compactDone = false;
    private compactRunning = false;
    private compactIncompleteRetries = 0;
    private coalesceFailed = false;
    private coalesceFailures = 0;
    private coalesceRunning = false;
    private lastCatchUpRearmAt = 0;

    constructor(private readonly host: PollHost) {}

    // Periodic sidecar poll. Runs the identity gate first, so a device waiting for a peer heals
    // as soon as a matching sidecar arrives.
    async tick(): Promise<void> {
        // A hidden phone app gets a second or two of background wake: too short for a poll, and
        // iOS aborts its transactions on the way back to sleep (index-store.ts isSuspendAbort).
        if (isMobilePlatform() && activeDocument.hidden) return;
        // Span the whole poll: attributes its jank, and `busy` keeps the mobile idle unload from
        // tearing the tokenizer down mid-compaction.
        this.host.pushTaskContext('reconcile');
        try {
            // Never poll during a build or delta: its meta is mid-stamp. The next tick handles it.
            if (this.host.isIndexBusy()) return;
            if (await this.host.enforceIndexIdentity()) return;
            await this.host.orchestrator.reconcileSidecarIfChanged();
            // The sidecar was just scanned, so the peer-ahead signal is fresh.
            this.host.applyPeerAheadBanner();
            // Orphan chunks come from same-version churn (a missed delete event, a file record
            // overwritten by hydrate). If backgrounded mid-sweep, the next tick resumes it.
            if (!this.orphanSweepDone && !this.orphanSweepRunning) {
                this.orphanSweepRunning = true;
                try {
                    const { completed } = await this.host.orchestrator.sweepOrphanChunks({ shouldContinue: () => !activeDocument.hidden });
                    if (completed) this.orphanSweepDone = true;
                } finally {
                    this.orphanSweepRunning = false;
                }
            }
            // Chunks this device indexed but never wrote to its sidecar. Latched even on failure: the
            // gap is a durability lag, and the next session tries again.
            if (!this.backfillDone) {
                this.backfillDone = true;
                await this.host.orchestrator.backfillOwnSidecar();
            }
            // Compact this device's own sidecar. A model-free byte copy, so mobile-safe.
            if (!this.compactDone && !this.compactRunning) {
                this.compactRunning = true;
                try {
                    const r = await this.host.orchestrator.compactOwnSidecar();
                    if (r?.compacted) {
                        // A shed record's shard was unreadable, so that note needs a re-embed to be
                        // searchable again. Expected zero.
                        if (r.shed > 0) await this.host.logger.appendError('sidecar-compaction-shed', new Error(`shed ${r.shed} corrupt/unreadable record(s)`)).catch(() => {});
                    } else if (r && r.reason === 'incomplete-rechunk') {
                        // Usually transient, but every retry re-chunks the whole vault, and an
                        // un-downloaded iCloud file would repeat that on every poll. Cap it.
                        this.compactIncompleteRetries++;
                        if (this.compactIncompleteRetries >= COMPACT_MAX_INCOMPLETE_RETRIES) {
                            this.compactDone = true;
                            await this.host.logger.appendError('sidecar-compaction-retry-cap', new Error(
                                `live-id re-chunk incomplete ${this.compactIncompleteRetries}× — a file is persistently unreadable or the tokenizer keeps failing (see collectLiveIds-* errors); deferring compaction to the next session`)).catch(() => {});
                        }
                    }
                    // null = sidecar off: don't latch, it may be enabled later this session.
                    if (r && r.reason !== 'incomplete-rechunk') this.compactDone = true;
                } catch (e) {
                    // Latch off: a hard failure (disk full) would re-run the re-chunk every poll.
                    await this.host.logger.appendError('sidecar-compaction', e).catch(() => {});
                    this.compactDone = true;
                } finally {
                    this.compactRunning = false;
                }
            }
            // Every tick: fold the small per-flush shards into dense ones. A byte copy with no
            // re-chunk, and below its count gate it costs one directory listing.
            if (!this.coalesceFailed && !this.coalesceRunning) {
                this.coalesceRunning = true;
                try {
                    const c = await this.host.orchestrator.coalesceOwnSidecar();
                    // Unreadable own-shard bytes for a live id. Expected zero.
                    if (c && c.shed > 0) await this.host.logger.appendError('sidecar-coalesce-shed', new Error(`shed ${c.shed} corrupt/unreadable record(s)`)).catch(() => {});
                    // Log torn jsonl lines: the rewrite just removed them for good.
                    if (c && c.skippedLines > 0) await this.host.logger.appendError('sidecar-coalesce-skipped-lines', new Error(`rewrite dropped ${c.skippedLines} unparseable jsonl line(s)`)).catch(() => {});
                } catch (e) {
                    await this.host.logger.appendError('sidecar-coalesce', e).catch(() => {});
                    if (++this.coalesceFailures >= COALESCE_MAX_FAILURES) {
                        this.coalesceFailed = true;
                        await this.host.logger.appendError('sidecar-coalesce-retry-cap', new Error(`coalesce failed ${this.coalesceFailures}× — latching off for the session`)).catch(() => {});
                    }
                } finally {
                    this.coalesceRunning = false;
                }
            }
            await this.rearmCatchUpIfStranded();
        } catch (e) {
            await this.host.logger.appendError('periodic-reconcile', e).catch(() => {});
        } finally {
            this.host.popTaskContext('reconcile');
        }
    }

    // Backstop for a stranded delta: a missed event or a drain that gave up can leave work
    // outstanding with catchUpPending false, and nothing else re-arms it until the next plugin
    // load. Skipped while the model is cold: a timer must not pull in ~250 MB the user never
    // asked for, and reconcileOnLoad catches that work next launch.
    private async rearmCatchUpIfStranded(): Promise<void> {
        if (this.host.catchUpPending || this.host.catchUpRunning) return;
        // The remainder of a paused reindex is dirty on purpose; resumeIndexing() owns it.
        if (this.host.indexPaused) return;
        if (!this.host.embedder.loaded || !this.host.orchestrator) return;
        if (activeDocument.hidden) return;
        const now = Date.now();
        if (now - this.lastCatchUpRearmAt < CATCHUP_REARM_INTERVAL_MS) return;
        this.lastCatchUpRearmAt = now;
        const { dirty, deleted } = await this.host.orchestrator.computeDelta();
        if (dirty.length === 0 && deleted.length === 0) return;
        // Pass the flag, not the delta: drainCatchUp re-diffs on its own.
        this.host.catchUpPending = true;
        this.host.runCatchUp();
    }
}
