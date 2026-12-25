// Cross-device reindex job: the pure rules (reindex-job.ts).
import { describe, it, expect } from 'vitest';
import { newReindexJob, parseReindexJob, isPartialProducer, producerFreshForJob, pickJoinableJob, deviceKindLabel, type JobMetaView, type ReindexJob } from './reindex-job';

const T0 = '2026-12-01T22:00:00.000Z';
const job = (over: Partial<ReindexJob> = {}): ReindexJob => ({ id: `desktop-a:${T0}`, owner: 'desktop-a', startedAt: T0, total: 100, done: 10, state: 'paused', ...over });

describe('parseReindexJob', () => {
    it('round-trips a valid job', () => {
        const j = newReindexJob('desktop-a', 42, new Date(T0));
        expect(parseReindexJob(JSON.parse(JSON.stringify(j)))).toEqual(j);
        expect(j.id).toBe(`desktop-a:${T0}`);
    });
    it('rejects torn shapes instead of half-parsing them', () => {
        expect(parseReindexJob(null)).toBeUndefined();
        expect(parseReindexJob({ id: 'x', owner: 'y' })).toBeUndefined();          // no startedAt
        expect(parseReindexJob({ id: 'x', owner: 'y', startedAt: 'nope' })).toBeUndefined();
    });
    it('normalizes junk counts and unknown states', () => {
        expect(parseReindexJob({ id: 'x', owner: 'y', startedAt: T0, total: -3, done: 'a', state: 'weird' }))
            .toEqual({ id: 'x', owner: 'y', startedAt: T0, total: 0, done: 0, state: 'running' });
    });
});

describe('producer rules', () => {
    const meta = (over: Partial<JobMetaView>): JobMetaView => ({ deviceId: 'mobile-b', lastFullReindex: null, ...over });

    it('rule 1: a producer advertising a job is partial', () => {
        expect(isPartialProducer(meta({ reindexJob: job() }))).toBe(true);
        expect(isPartialProducer(meta({ lastFullReindex: T0 }))).toBe(false);
    });

    it('rule 2: with no local job every producer is eligible', () => {
        expect(producerFreshForJob(meta({ lastFullReindex: '2020-01-01T00:00:00Z' }), null, 'desktop-a')).toBe(true);
    });

    it('rule 2: mid-job only self, fellow participants, and post-start full rebuilds are eligible', () => {
        const j = job();
        expect(producerFreshForJob(meta({ deviceId: 'desktop-a' }), j, 'desktop-a')).toBe(true);
        expect(producerFreshForJob(meta({ reindexJob: j }), j, 'desktop-a')).toBe(true);
        expect(producerFreshForJob(meta({ lastFullReindex: '2026-12-01T23:00:00Z' }), j, 'desktop-a')).toBe(true);
        expect(producerFreshForJob(meta({ lastFullReindex: '2026-11-30T17:33:45Z' }), j, 'desktop-a')).toBe(false);   // the stale phone index
        expect(producerFreshForJob(meta({ reindexJob: job({ id: 'other' }) }), j, 'desktop-a')).toBe(false);
    });
});

describe('pickJoinableJob', () => {
    it('offers a peer job the device has not joined or superseded', () => {
        const metas: JobMetaView[] = [{ deviceId: 'desktop-a', lastFullReindex: null, reindexJob: job() }];
        expect(pickJoinableJob(metas, 'mobile-b', null, '2026-11-30T17:33:45Z')).toEqual({ job: job(), deviceId: 'desktop-a' });
    });
    it('skips own meta, an already-joined job, and a job older than our own full rebuild', () => {
        const metas: JobMetaView[] = [{ deviceId: 'desktop-a', lastFullReindex: null, reindexJob: job() }];
        expect(pickJoinableJob(metas, 'desktop-a', null, null)).toBeNull();
        expect(pickJoinableJob(metas, 'mobile-b', job(), null)).toBeNull();
        expect(pickJoinableJob(metas, 'mobile-b', null, '2026-12-01T23:00:00Z')).toBeNull();
    });
    it('prefers the newest of several advertised jobs', () => {
        const newer = job({ id: 'n', owner: 'desktop-c', startedAt: '2026-12-02T00:00:00.000Z' });
        const metas: JobMetaView[] = [
            { deviceId: 'desktop-a', lastFullReindex: null, reindexJob: job() },
            { deviceId: 'desktop-c', lastFullReindex: null, reindexJob: newer },
        ];
        expect(pickJoinableJob(metas, 'mobile-b', null, null)?.deviceId).toBe('desktop-c');
    });
});

it('labels device kinds from the id prefix', () => {
    expect(deviceKindLabel('desktop-ebd03abc')).toBe('a computer');
    expect(deviceKindLabel('mobile-a12c9175')).toBe('a mobile device');
    expect(deviceKindLabel('weird')).toBe('another device');
});
