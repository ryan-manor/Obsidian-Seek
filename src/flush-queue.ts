// Live edits on their way to the index: which notes changed this session, and when to index
// them. The plugin feeds it vault events. In memory only: the durable signal is a note's mtime
// against its stored FileRecord, which the startup sweep and the catch-up drain diff.
import { Notice, TFile, type App } from 'obsidian';
import type { LocalEmbedder } from './embedder';
import { nextFlushDelay } from './flush-schedule';
import type { IndexStore } from './index-store';
import type { SeekLogger } from './logger';
import { MANUAL_FIRST_INDEX } from './model-registry';
import { isMobilePlatform } from './platform';
import { shouldIndexPath, type SearchOrchestrator } from './search';
import type { TaskContext } from './task-context';
import type { TextOnlyState } from './text-only';
import type { SeekSettings } from './types';

// Deletes and moves need no model, and a dead search result is jarring, so they skip the
// 5-minute edit debounce.
const STRUCT_FLUSH_MS = 1500;

// A delta larger than this is a bulk import (paste, sync, git checkout), not an edit.
export const BULK_DELTA_THRESHOLD = 50;

// The plugin state a flush reads and writes. Always read through the host: the orchestrator,
// settings and model state change during a session.
export interface FlushHost {
    readonly app: App;
    readonly settings: SeekSettings;
    readonly store: IndexStore;
    readonly embedder: LocalEmbedder;
    readonly logger: SeekLogger;
    readonly orchestrator: SearchOrchestrator;
    readonly textOnly: TextOnlyState | null;
    readonly indexingBlocked: boolean;
    readonly slowCpuPhone: boolean;
    catchUpPending: boolean;
    incrementalFiles: number;
    ensureModelLoaded(): Promise<void>;
    runCatchUp(): void;
    pushTaskContext(c: TaskContext): void;
    popTaskContext(c: TaskContext): void;
}

// Markdown always, .base files when `indexBases` is on. Must agree with the orchestrator's
// indexableFiles.
export function isIndexableFile(f: TFile, indexBases: boolean): boolean {
    if (f.extension === 'md') return true;
    return indexBases && f.extension === 'base';
}

export class FlushQueue {
    private readonly dirty = new Set<string>();
    private readonly deleted = new Set<string>();
    private idleTimer: number | null = null;     // edits
    private structTimer: number | null = null;   // deletes and moves
    private firstDirtyAt = 0;                    // epoch ms of the oldest un-flushed edit; 0 = none
    private running = false;
    // Non-null during a full reindex. The store is filling, so every note not yet committed
    // would classify dirty; hold the paths and classify them when the pass ends.
    private held: Set<string> | null = null;

    constructor(private readonly host: FlushHost) {}

    get flushing(): boolean { return this.running; }
    // Work queued or a flush scheduled.
    get pending(): boolean {
        return this.dirty.size > 0 || this.deleted.size > 0 || this.idleTimer != null || this.structTimer != null;
    }

    created(f: TFile): void {
        this.dirty.add(f.path);
        this.scheduleFlush();
    }

    removed(path: string): void {
        this.deleted.add(path);
        this.dirty.delete(path);
        this.flushStructuralSoon();
    }

    // Covers rename, move, and move into an ignored folder (a soft delete); reindexDelta decides
    // by destination. `to` is null when the new file is not indexable.
    renamed(from: string, to: TFile | null): void {
        this.removed(from);
        if (to) this.dirty.add(to.path);
    }

    hold(): void { this.held = new Set(); }

    // `reclassify` after a completed pass. A paused or failed one drops the paths: resume and the
    // stranded-delta backstop diff the whole vault.
    release(reclassify: boolean): void {
        const held = this.held;
        this.held = null;
        if (!held || !reclassify) return;
        for (const p of held) {
            const f = this.host.app.vault.getAbstractFileByPath(p);
            if (f instanceof TFile) void this.enqueueIfDirty(f);
        }
    }

    dispose(): void {
        if (this.idleTimer != null) window.clearTimeout(this.idleTimer);
        if (this.structTimer != null) window.clearTimeout(this.structTimer);
    }

    // Enqueue a note only if it changed since we indexed it, so reading notes never triggers an
    // embed. When the mtime moved, classifyLiveFile also hashes the bytes: iCloud re-stamps
    // mtimes of unchanged notes in bulk.
    async enqueueIfDirty(file: TFile | null): Promise<void> {
        if (!file || !isIndexableFile(file, this.host.settings.indexBases)) return;
        const orchestrator = this.host.orchestrator;
        if (!orchestrator) return;
        // Excluded notes never get a record, so they would classify dirty on every modify.
        if (!shouldIndexPath(this.host.app, this.host.settings, file.path)) return;
        if (this.held) { this.held.add(file.path); return; }
        try {
            const stored = await this.host.store.getFileRecord(file.path);
            // Unreadable: queue it and let the embed path decide, as computeDelta does.
            const decision = await orchestrator.classifyLiveFile(file, stored).catch(() => 'dirty' as const);
            if (decision === 'dirty') {
                this.dirty.add(file.path);
                this.scheduleFlush();
            }
        } catch (e) {
            await this.host.logger.appendError('enqueueIfDirty', e).catch(() => {});
        }
    }

    // Debounce for edits, capped by the oldest un-flushed enqueue. See flush-schedule.ts.
    private scheduleFlush(): void {
        const now = Date.now();
        if (this.firstDirtyAt === 0) this.firstDirtyAt = now;
        if (this.idleTimer != null) window.clearTimeout(this.idleTimer);
        const delay = nextFlushDelay(now, this.firstDirtyAt);
        this.idleTimer = window.setTimeout(() => { this.idleTimer = null; void this.flush(); }, delay);
    }

    // Short debounce for deletes and moves. See STRUCT_FLUSH_MS.
    private flushStructuralSoon(): void {
        if (this.structTimer != null) window.clearTimeout(this.structTimer);
        this.structTimer = window.setTimeout(() => { this.structTimer = null; void this.flush(); }, STRUCT_FLUSH_MS);
    }

    // Drain the queues through one reindexDelta. Deletes and moves always apply. A deferred
    // embed leaves the note's old version searchable until catch-up re-embeds it.
    async flush(): Promise<void> {
        if (this.running || !this.host.orchestrator) {
            // The running flush took its snapshot before these items arrived, so re-arm for them.
            // Only when no timer is pending, to avoid stacking.
            if (this.running && (this.dirty.size > 0 || this.deleted.size > 0)
                && this.idleTimer == null && this.structTimer == null) {
                this.scheduleFlush();
            }
            return;
        }
        if (this.dirty.size === 0 && this.deleted.size === 0) return;
        if (MANUAL_FIRST_INDEX && (await this.host.store.count()).chunks === 0) {
            this.dirty.clear(); this.deleted.clear();       // nothing indexed yet: the manual reindex covers these
            return;
        }
        this.running = true;
        this.host.pushTaskContext('indexing');
        const orchestrator = this.host.orchestrator;
        try {
            const dirty = [...this.dirty];
            const deleted = [...this.deleted];
            this.host.incrementalFiles = dirty.length;
            // Snapshot mtimes so the cleanup below can tell a flushed version from one re-edited
            // during the await; a blind delete would lose the second edit. -1 = the file vanished
            // (handled by deletedQueue).
            const dirtyMtimes = new Map<string, number>();
            for (const p of dirty) {
                const f = this.host.app.vault.getAbstractFileByPath(p);
                dirtyMtimes.set(p, f instanceof TFile ? f.stat.mtime : -1);
            }
            const bulk = dirty.length > BULK_DELTA_THRESHOLD;
            // Cold model: mobile always defers (jetsam). Desktop defers only a bulk flush, since a
            // background sync shouldn't force a ~250 MB load; a small delta means the user is in
            // that note.
            const coldMobile = isMobilePlatform() && !this.host.embedder.loaded;
            const coldDesktopBulk = !isMobilePlatform() && !this.host.embedder.loaded && bulk;
            // Text-only: no engine can embed. Deletes and renames still apply.
            const textOnlyDefer = this.host.textOnly !== null;
            // A newer-version peer index exists, so anything embedded now is discarded once the
            // user updates Seek. Mobile only: desktop embedding isn't jetsam-bound, and a desktop
            // is the fleet's heal path.
            const peerAheadDefer = isMobilePlatform() && (this.host.orchestrator?.peerAhead ?? false);
            // A bulk flush on a phone's CPU goes to the drain, which embeds in short bursts and
            // holds a first index the user did not start.
            const slowCpuBulk = bulk && this.host.slowCpuPhone;
            let deferEmbed = coldMobile || coldDesktopBulk || peerAheadDefer || textOnlyDefer || slowCpuBulk;
            if (!deferEmbed) {
                try {
                    await this.host.ensureModelLoaded();
                } catch (e) {
                    // This load failed on every engine: carry on text-only so deletes still apply.
                    if (!this.host.textOnly) throw e;
                    deferEmbed = true;
                }
            }

            if (bulk) {
                // A live query preempts the embed at the next file, releasing the write mutex. The
                // remainder keeps its old chunks and stays dirty for the drain.
                if (!deferEmbed) new Notice(`Seek: indexing ${dirty.length} changed notes…`, 4000);
                const result = await orchestrator.reindexDelta(dirty, deleted, {
                    embed: !deferEmbed,
                    shouldContinue: () => !this.host.indexingBlocked,
                });
                // Report what committed, which may be partial.
                if (!deferEmbed && result.embedded) {
                    new Notice(`Seek: indexed ${result.embedded.committedFilePaths.length} changed notes`, 5000);
                }
                // Pick up whatever the embed left undone; if nothing, this costs one empty diff.
                this.host.catchUpPending = true;
                this.host.runCatchUp();
            } else {
                // A query must win the shared iOS thread here too. A preempted note stays dirty,
                // and runCatchUp fires when the query completes.
                await orchestrator.reindexDelta(dirty, deleted, {
                    embed: !deferEmbed,
                    shouldContinue: () => !this.host.indexingBlocked,
                });
                if ((deferEmbed || this.host.indexingBlocked) && dirty.length > 0) this.host.catchUpPending = true;
                this.host.runCatchUp();
            }

            // Clear only what we snapshotted, and only dirty paths not re-edited mid-flush.
            for (const p of deleted) this.deleted.delete(p);
            for (const p of dirty) {
                const f = this.host.app.vault.getAbstractFileByPath(p);
                const current = f instanceof TFile ? f.stat.mtime : -1;
                if (current === dirtyMtimes.get(p)) this.dirty.delete(p);
            }
            // Only if the queue emptied: a partial drain keeps its original deadline, or each one
            // would hand the remainder a fresh wait.
            if (this.dirty.size === 0) this.firstDirtyAt = 0;
        } catch (e) {
            await this.host.logger.appendError('flushDirty', e).catch(() => {});
        } finally {
            this.host.incrementalFiles = 0;
            this.host.popTaskContext('indexing');
            this.running = false;
        }
    }
}
