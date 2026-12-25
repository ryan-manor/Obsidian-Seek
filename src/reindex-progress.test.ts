import { describe, it, expect } from 'vitest';
import { formatProgress, parseProgress } from './reindex-progress';
import { embedOrder, nextDeferred, parseReindexJob, resumeDone, type ReindexJob } from './reindex-job';

const job: ReindexJob = { id: 'x', owner: 'x', startedAt: '2026-12-23T01:37:44.870Z', total: 3530, done: 1485, state: 'running' };

describe('reindex progress', () => {
    it('round-trips', () => {
        expect(parseProgress(formatProgress(1484, 4900))).toEqual({ files: 1484, part: null });
        expect(parseProgress(formatProgress(1484, 4900, { done: 312, total: 846 }))).toEqual({ files: 1484, part: { done: 312, total: 846 } });
        expect(parseProgress('something else')).toBeNull();
    });
    it('a resume counts up across bursts', () => {
        expect(resumeDone(job, 3)).toBe(1488);
        expect(resumeDone({ ...job, done: 1488 }, 3)).toBe(1491);
        expect(resumeDone({ ...job, done: 3529 }, 3)).toBe(3530);
    });
});

describe('deferred notes', () => {
    it('leave when committed, and go to the back when aborted again', () => {
        expect(nextDeferred(undefined, ['a'], ['big'])).toEqual(['big']);
        expect(nextDeferred(['big', 'huge'], [], ['big'])).toEqual(['huge', 'big']);
        expect(nextDeferred(['big'], ['big'], [])).toBeUndefined();
    });
    it('sort after everything else', () => {
        const f = (path: string, mtime: number) => ({ path, stat: { mtime } });
        const files = [f('huge', 9), f('old', 1), f('big', 8), f('new', 5)].sort(embedOrder(['big', 'huge']));
        expect(files.map(x => x.path)).toEqual(['new', 'old', 'big', 'huge']);
    });
    it('survive the round trip through storage, and junk is dropped', () => {
        expect(parseReindexJob({ ...job, deferred: ['big', 7] })?.deferred).toEqual(['big']);
        expect(parseReindexJob({ ...job, deferred: 'x' })).toEqual(job);
    });
});
