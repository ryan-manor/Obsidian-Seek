import { describe, it, expect } from 'vitest';
import { resultDate } from './result-date';
import type { ChunkMetadata } from './types';

const meta = (o: Partial<ChunkMetadata>): ChunkMetadata =>
    ({ tags: [], created: null, modified: null, properties: {}, ...o }) as ChunkMetadata;
// Local noon, so the expected day holds in any time zone.
const modified = new Date(2026, 11, 26, 12).toISOString();

describe('resultDate', () => {
    it('shows `created` by default', () => {
        expect(resultDate(meta({ created: '2026-05-19', modified }), 'created')).toEqual({ label: 'created', date: '2026-05-19' });
    });

    it('reads and names the chosen property, not `created`', () => {
        const m = meta({ created: '2020-01-01', modified, properties: { published: ['2026-05-19'] } });
        expect(resultDate(m, 'published')).toEqual({ label: 'published', date: '2026-05-19' });
    });

    it('falls back to the modified date when the property is missing or not a date', () => {
        const want = { label: 'modified', date: '2026-12-26' };
        expect(resultDate(meta({ modified }), 'created')).toEqual(want);
        expect(resultDate(meta({ created: '2020-01-01', modified }), 'published')).toEqual(want);
        expect(resultDate(meta({ created: 'someday', modified }), 'created')).toEqual(want);
        expect(resultDate(meta({ created: '2026-13-01', modified }), 'created')).toEqual(want);
    });

    it('does not guess a day from a value that is not a full date', () => {
        for (const v of ['2026', '5', 'Chapter 3', 'May 2026']) {
            expect(resultDate(meta({ modified, properties: { date: v } }), 'date')).toEqual({ label: 'modified', date: '2026-12-26' });
        }
    });

    it('keeps the written day of a timestamp, and reads a linked date', () => {
        expect(resultDate(meta({ created: '2026-05-19T00:00:00.000Z' }), 'created')?.date).toBe('2026-05-19');
        expect(resultDate(meta({ properties: { day: ' 2026-05-19T00:00:00Z' } }), 'day')?.date).toBe('2026-05-19');
        expect(resultDate(meta({ properties: { day: ['[[2026-05-19]]'] } }), 'day')?.date).toBe('2026-05-19');
    });

    it('shows nothing without any date', () => {
        expect(resultDate(meta({}), 'created')).toBeNull();
        expect(resultDate(undefined, 'created')).toBeNull();
    });
});
