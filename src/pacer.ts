// CompositorPacer: spaces out GPU embed dispatches during a full reindex.
//
// WebGPU work shares one GPU queue with the window compositor, and web code has no GPU priority
// control, so a sustained reindex makes the UI stutter. The only lever is when work is enqueued.
// requestIdleCallback fires only when the renderer has no pending frame work, which gives
// backpressure for free. Don't use requestAnimationFrame: it fires right before the compositor needs
// the GPU.
//
// Fallbacks: scheduler.yield(), then setTimeout(0). iOS WKWebView has only the last.

// After this long without an idle window, requestIdleCallback fires anyway, so steady interaction
// can't stall the reindex forever.
const IDLE_TIMEOUT_MS = 1000;

// scheduler.yield() is missing from the DOM lib types.
type YieldScheduler = { yield: () => Promise<void> };
function schedulerYield(): Promise<void> | null {
    const s = (activeWindow as { scheduler?: Partial<YieldScheduler> }).scheduler;
    return typeof s?.yield === 'function' ? s.yield() : null;
}

// Yield for paths the user is waiting on (the cold-search BM25 fit). An idle wait there could cost
// up to IDLE_TIMEOUT_MS per yield; this costs a few ms.
export function cheapYield(): Promise<void> {
    const yielded = schedulerYield();
    if (yielded) return yielded;
    return new Promise<void>(resolve => window.setTimeout(() => resolve(), 0));
}

export class CompositorPacer {
    // Deadline from the last idle callback, else null. The platform caps a slice at about 50 ms.
    private deadline: IdleDeadline | null = null;

    // Call once per embed batch. Resolves at once while the current idle slice has time left,
    // otherwise after the next one.
    async pace(): Promise<void> {
        if (this.deadline && this.deadline.timeRemaining() > 0) return;
        this.deadline = await this.nextSlice();
    }

    private nextSlice(): Promise<IdleDeadline | null> {
        // A hidden window produces no frames, so requestIdleCallback only fires on its timeout and every
        // batch would stall. scheduler.yield is also exempt from hidden-tab timer throttling.
        if (typeof activeDocument !== 'undefined' && activeDocument.hidden) {
            return cheapYield().then(() => null);
        }
        if (typeof requestIdleCallback === 'function') {
            return new Promise<IdleDeadline | null>(resolve =>
                requestIdleCallback(deadline => resolve(deadline), { timeout: IDLE_TIMEOUT_MS }),
            );
        }
        const yielded = schedulerYield();
        if (yielded) return yielded.then(() => null);
        return new Promise<IdleDeadline | null>(resolve => window.setTimeout(() => resolve(null), 0));
    }
}
