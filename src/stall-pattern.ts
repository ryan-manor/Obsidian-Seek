// Finds main-thread stalls that repeat on a fixed period. A steady period means an interval timer,
// which rules out everything event-driven.
// Use startTimeMs, not `timestamp`: it is monotonic, while `timestamp` is written when the observer
// delivers, after the task has ended.

export interface PeriodicStall {
    /** The repeating interval, in ms. */
    periodMs: number;
    /** How many stalls fall on it. */
    count: number;
    /** Worst deviation from the period across the run — the "is this a clock?" number. */
    jitterMs: number;
    /** Typical stall length, for the cost side of the sentence. */
    medianDurationMs: number;
}

interface StallLike { startTimeMs: number; durationMs: number }

// Minimum stalls in a run. Three equal gaps are unlikely to be chance.
const MIN_RUN = 4;

// Allowed drift of a gap. Generous because a busy main thread delays timers; the reported jitter
// shows how clock-like the run was.
function toleranceFor(periodMs: number): number {
    return Math.max(250, periodMs * 0.02);
}

// Longest run of near-equally spaced stalls, among the heavy ones only (at least half the worst, and
// 1 s): ordinary short UI work would break up the run.
export function detectPeriodicStalls(tasks: StallLike[]): PeriodicStall | null {
    if (tasks.length < MIN_RUN) return null;
    const worst = Math.max(...tasks.map(t => t.durationMs));
    const floor = Math.max(1000, worst / 2);
    const heavy = tasks.filter(t => t.durationMs >= floor).sort((a, b) => a.startTimeMs - b.startTimeMs);
    if (heavy.length < MIN_RUN) return null;

    const gaps = heavy.slice(1).map((t, i) => t.startTimeMs - heavy[i].startTimeMs);

    // Longest window of gaps within tolerance of its mean. Runs are contiguous, since a timer fires
    // until it is cleared.
    let best: { start: number; len: number; period: number; jitter: number } | null = null;
    for (let i = 0; i < gaps.length; i++) {
        let sum = 0;
        for (let j = i; j < gaps.length; j++) {
            const nextSum = sum + gaps[j];
            const mean = nextSum / (j - i + 1);
            let jitter = 0;
            for (let k = i; k <= j; k++) jitter = Math.max(jitter, Math.abs(gaps[k] - mean));
            if (jitter > toleranceFor(mean)) break;
            sum = nextSum;
            const len = j - i + 1;
            if (!best || len > best.len) best = { start: i, len, period: mean, jitter };
        }
    }
    if (!best || best.len + 1 < MIN_RUN) return null;

    const run = heavy.slice(best.start, best.start + best.len + 1);
    const durations = run.map(t => t.durationMs).sort((a, b) => a - b);
    return {
        periodMs: best.period,
        count: run.length,
        jitterMs: best.jitter,
        medianDurationMs: durations[Math.floor(durations.length / 2)],
    };
}

// States the inference, not just the numbers: "an interval timer" is the useful part.
export function describePeriodicStalls(p: PeriodicStall): string {
    const period = p.periodMs >= 60_000
        ? `${(p.periodMs / 60_000).toFixed(1)} min`
        : `${(p.periodMs / 1000).toFixed(1)} s`;
    const jitter = p.jitterMs < 1000 ? `±${p.jitterMs.toFixed(0)} ms` : `±${(p.jitterMs / 1000).toFixed(1)} s`;
    return `⏱ **Periodic stall detected** — ${p.count} stalls of ~${(p.medianDurationMs / 1000).toFixed(1)} s `
        + `on a fixed ${period} period (${jitter} jitter). A clock that regular is an interval timer, `
        + `not a reaction to your editing; check the \`culprit\` field on those rows for the frame that owns it.`;
}
