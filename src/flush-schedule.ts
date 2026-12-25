// Flush-delay policy for the incremental dirty queue.
//
// The edit debounce resets on every enqueue, so flipping back into a note never flushes
// mid-thought. A sync that dribbles files in slower than the idle window would then push the
// deadline out forever, so the reset is capped at MAX_DIRTY_WAIT_MS from the first enqueue.

// Idle debounce for edits: the wait after the last enqueue.
export const IDLE_FLUSH_MS = 5 * 60 * 1000;

// Ceiling on how long the oldest un-flushed enqueue may sit. Long enough that a normal
// writing session coalesces into one flush.
export const MAX_DIRTY_WAIT_MS = 15 * 60 * 1000;

// Delay (ms) until the next FlushQueue.flush. `firstDirtyAtMs` is when the oldest un-flushed
// enqueue landed, 0 if there was none. Past the ceiling this returns 0, so the flush still goes
// through the caller's setTimeout and never runs synchronously.
export function nextFlushDelay(
    nowMs: number,
    firstDirtyAtMs: number,
    idleMs: number = IDLE_FLUSH_MS,
    maxWaitMs: number = MAX_DIRTY_WAIT_MS,
): number {
    if (firstDirtyAtMs <= 0) return idleMs;
    const remaining = maxWaitMs - (nowMs - firstDirtyAtMs);
    return Math.max(0, Math.min(idleMs, remaining));
}
