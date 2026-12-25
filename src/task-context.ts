// Attributes PerformanceObserver longtask entries to the plugin phase running WHEN THE TASK RAN,
// not when the entry was delivered: delivery comes after the task ends, by which time the phase may
// have popped.
//
// push()/pop() record spans on the performance.now() clock, the one longtask entry.startTime uses.
// attribute() picks the span with the largest overlap; ties go to the latest-started, so a nested
// phase wins over its parent. No overlap is 'idle'.
//
// pop() closes the LAST OPEN span of the caller's context, not strictly the top of a stack, so
// interleaved async phases unwind correctly.

// A type and not an enum, so LongTaskEntry.context stays a plain string in the NDJSON log.
export type TaskContext =
    | 'search'       // query path: modal keystroke → results
    | 'indexing'     // full reindex, incremental flush, or delta embed
    | 'catchup'      // deferred-embed drain (runCatchUp)
    | 'model-load'   // embedder load: fetch + wasm compile + session init + warmup
    | 'bm25-warm'    // BM25 cache build/refit (the cold-start fit)
    | 'reconcile';   // periodic/onload reconcile: sidecar scan, orphan sweep, compaction

interface Span {
    c: TaskContext;
    start: number;
    end: number | null;   // null = still open
}

// Closed spans older than this are pruned. Longtask delivery lags by a frame or two.
const SPAN_RETENTION_MS = 120_000;
// Hard cap, so a push storm degrades attribution instead of growing memory.
const MAX_SPANS = 256;

export class TaskContextTracker {
    private spans: Span[] = [];
    // Injectable for tests.
    constructor(private readonly now: () => number = () => performance.now()) {}

    push(c: TaskContext): void {
        this.prune();
        this.spans.push({ c, start: this.now(), end: null });
    }

    pop(c: TaskContext): void {
        for (let i = this.spans.length - 1; i >= 0; i--) {
            const s = this.spans[i];
            if (s.c === c && s.end === null) {
                s.end = this.now();
                return;
            }
        }
        // A double pop: harmless.
    }

    // The most recently opened span still open: what is running NOW. attribute() answers what was
    // running THEN.
    current(): TaskContext | 'idle' {
        for (let i = this.spans.length - 1; i >= 0; i--) {
            if (this.spans[i].end === null) return this.spans[i].c;
        }
        return 'idle';
    }

    // `startMs` is the entry's startTime, on the performance.now() timebase.
    attribute(startMs: number, durationMs: number): TaskContext | 'idle' {
        const taskEnd = startMs + durationMs;
        let best: Span | null = null;
        let bestOverlap = 0;
        for (const s of this.spans) {
            const spanEnd = s.end ?? Number.POSITIVE_INFINITY;
            const overlap = Math.min(taskEnd, spanEnd) - Math.max(startMs, s.start);
            if (overlap <= 0) continue;
            if (overlap > bestOverlap || (best !== null && overlap === bestOverlap && s.start > best.start)) {
                best = s;
                bestOverlap = overlap;
            }
        }
        return best ? best.c : 'idle';
    }

    private prune(): void {
        if (this.spans.length < 64) return;
        const cutoff = this.now() - SPAN_RETENTION_MS;
        this.spans = this.spans.filter(s => s.end === null || s.end >= cutoff);
        // Still over the cap: drop the oldest CLOSED spans. Never drop an open one, or its pop is
        // orphaned.
        if (this.spans.length >= MAX_SPANS) {
            let excess = this.spans.length - MAX_SPANS + 1;
            this.spans = this.spans.filter(s => {
                if (excess > 0 && s.end !== null) { excess--; return false; }
                return true;
            });
        }
    }
}
