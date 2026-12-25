// State shared by the indexing and searching sides of SearchOrchestrator.

import type { SeekSettings } from './types';

export class IndexCoordinator {
    private writeLock: Promise<unknown> = Promise.resolve();
    // Set only while a delta is changing the store, null otherwise. ensureFrame waits on it, because a
    // multi-file delta is not one transaction and could be read half applied. Not set during a full
    // reindex, which searches are meant to read as it fills.
    currentDelta: Promise<void> | null = null;
    private _generation = 0;
    // Writers running inside runExclusive (0 or 1). The reconcile poll checks isWriting() so it never
    // starts an identity heal while a long reindex is still running.
    private _activeWriters = 0;

    // indexDir: sidecar directory, or null when it can't be resolved. settings is the live object the
    // plugin mutates, so toggles apply to the next operation.
    constructor(
        private indexDir: string | null,
        private settings: SeekSettings,
    ) {}

    // Caches built from the index are keyed on this. Bumped on every index mutation, only through
    // SearchOrchestrator.invalidateBm25Cache().
    get generation(): number {
        return this._generation;
    }

    bumpGeneration(): void {
        this._generation++;
    }

    isWriting(): boolean {
        return this._activeWriters > 0;
    }

    // Sidecar persistence is configured and enabled.
    sidecarOn(): boolean {
        return this.indexDir !== null && this.settings.sidecarEnabled;
    }

    // Non-null whenever sidecarOn() is true.
    get dir(): string | null {
        return this.indexDir;
    }

    // FIFO mutex for all index mutations. Without it a full reindex would delete the DB under a running
    // delta. A failed operation must not wedge the queue, so its rejection is swallowed here.
    async runExclusive<T>(fn: () => Promise<T>): Promise<T> {
        const prev = this.writeLock;
        let release!: () => void;
        this.writeLock = new Promise<void>(r => {
            release = r;
        });
        await prev.catch(() => {
            /* prior op logged its own failure */
        });
        // After acquiring the lock, so a queued writer doesn't count.
        this._activeWriters++;
        try {
            return await fn();
        } finally {
            this._activeWriters--;
            release();
        }
    }
}
