// Cross-device reindex job: the shared identity of one full rebuild. The device running it
// persists the job in IndexedDB and publishes it in its sidecar meta, so a rebuild survives a
// reload and a peer can join it: drop its own index, hydrate what participants already
// embedded, and embed the rest under the same job id.
//
// A job's output is a partial index, hence two rules:
//   1. A producer whose meta carries a job must not supply corpus-global artifacts (bgMean/
//      bgStd, the BM25 blob): they cover a fraction of the vault. Its chunks still hydrate.
//   2. While this device has a job, it hydrates only from producers whose vectors postdate the
//      job. Otherwise the rebuild refills itself with the stale vectors it is replacing.

export interface ReindexJob {
    id: string;          // unique per rebuild: `${owner}:${startedAt}`
    owner: string;
    startedAt: string;     // ISO; the freshness floor for rule 2
    total: number;       // notes in the vault when the rebuild started (progress denominator)
    done: number;               // notes this device has committed under the job (display only)
    state: 'running' | 'paused';
    // Notes the user's Pause aborted mid-embed, oldest abort first. Still dirty, so they
    // are embedded like any other; they just go last, so one huge note that made the
    // user pause can't stall every resume. Dropped as each commits.
    deferred?: string[];
}

// The queue after a pass: committed notes leave, newly aborted ones go to the back.
export function nextDeferred(prev: string[] | undefined, committed: string[], aborted: string[]): string[] | undefined {
    const gone = new Set([...committed, ...aborted]);
    const next = [...(prev ?? []).filter(p => !gone.has(p)), ...aborted];
    return next.length > 0 ? next : undefined;
}

// Embed order: most recently modified first, deferred notes after everything else.
export function embedOrder(deferred: string[] | undefined): (a: { path: string; stat: { mtime: number } }, b: { path: string; stat: { mtime: number } }) => number {
    const rank = new Map((deferred ?? []).map((p, i) => [p, i + 1]));
    return (a, b) => (rank.get(a.path) ?? 0) - (rank.get(b.path) ?? 0) || b.stat.mtime - a.stat.mtime;
}

// Minimal structural view of a producer meta (avoids a cycle with sidecar-meta.ts).
export interface JobMetaView {
    deviceId: string;
    lastFullReindex: string | null;
    reindexJob?: ReindexJob;
}

export function newReindexJob(owner: string, total: number, now: Date = new Date()): ReindexJob {
    const startedAt = now.toISOString();
    return { id: `${owner}:${startedAt}`, owner, startedAt, total, done: 0, state: 'running' };
}

// Validate an untrusted value (a synced meta file, an IDB row). Anything torn or hand-edited
// degrades to "no job".
export function parseReindexJob(x: unknown): ReindexJob | undefined {
    if (!x || typeof x !== 'object') return undefined;
    const j = x as Record<string, unknown>;
    if (typeof j.id !== 'string' || !j.id) return undefined;
    if (typeof j.owner !== 'string' || !j.owner) return undefined;
    if (typeof j.startedAt !== 'string' || Number.isNaN(Date.parse(j.startedAt))) return undefined;
    const total = typeof j.total === 'number' && Number.isFinite(j.total) && j.total >= 0 ? Math.floor(j.total) : 0;
    const done = typeof j.done === 'number' && Number.isFinite(j.done) && j.done >= 0 ? Math.floor(j.done) : 0;
    const state = j.state === 'paused' ? 'paused' : 'running';
    const deferred = Array.isArray(j.deferred) ? j.deferred.filter((p): p is string => typeof p === 'string') : [];
    return {
        id: j.id, owner: j.owner, startedAt: j.startedAt, total, done: Math.min(done, total || done), state,
        ...(deferred.length > 0 ? { deferred } : {}),
    };
}

// Rule 1: a producer mid-rebuild holds a partial index.
export function isPartialProducer(meta: JobMetaView | null | undefined): boolean {
    return !!meta?.reindexJob;
}

// Rule 2: may this device (with `job` active, or none) hydrate from `meta`?
// With no active job, every version-compatible producer is allowed.
export function producerFreshForJob(meta: JobMetaView, job: ReindexJob | null | undefined, selfId: string): boolean {
    if (!job) return true;
    if (meta.deviceId === selfId) return true;                           // own sidecar was cleared at job start, so it is all job output
    if (meta.reindexJob?.id === job.id) return true;        // a fellow participant
    const full = meta.lastFullReindex ? Date.parse(meta.lastFullReindex) : NaN;
    const start = Date.parse(job.startedAt);
    return !Number.isNaN(full) && !Number.isNaN(start) && full >= start;  // a peer rebuilt from scratch after we started
}

// The peer job this device could join, if any; the newest wins. Skips jobs we already
// participate in and jobs our own later full reindex has superseded.
export function pickJoinableJob(
    metas: JobMetaView[],
    selfId: string,
    localJob: ReindexJob | null | undefined,
    localLastFullReindex: string | null | undefined,
): { job: ReindexJob; deviceId: string } | null {
    const localFull = localLastFullReindex ? Date.parse(localLastFullReindex) : NaN;
    let best: { job: ReindexJob; deviceId: string } | null = null;
    for (const m of metas) {
        if (m.deviceId === selfId || !m.reindexJob) continue;
        const job = m.reindexJob;
        if (localJob && localJob.id === job.id) continue;
        if (!Number.isNaN(localFull) && localFull >= Date.parse(job.startedAt)) continue;
        if (!best || Date.parse(job.startedAt) > Date.parse(best.job.startedAt)) best = { job, deviceId: m.deviceId };
    }
    return best;
}

// Device ids are `<mobile|desktop>-<hash>` (logger.ts resolveDeviceId); tablets are mobile.
export function deviceKindLabel(deviceId: string): string {
    const kind = deviceId.split('-')[0];
    if (kind === 'mobile') return 'a mobile device';
    if (kind === 'desktop') return 'a computer';
    return 'another device';
}

// Notes done while a drain runs. `done` already holds every finished burst, and a
// progress line counts only its own burst (3 notes on mobile), so add them.
export function resumeDone(job: ReindexJob, filesThisPass: number): number {
    return Math.min(job.total, job.done + filesThisPass);
}
