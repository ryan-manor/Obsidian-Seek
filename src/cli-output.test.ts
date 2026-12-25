import { describe, expect, it } from 'vitest';
import { formatCliText, formatLocation, type CliResult } from './cli-output';

const hit = (over: Partial<CliResult> = {}): CliResult => ({
    note_path: 'Notes/Ranking.md',
    score: 0.91234,
    heading_path: ['Findings', 'Recency'],
    start_line: 42,
    end_line: 58,
    snippet: 'A short excerpt.',
    ...over,
});

describe('formatLocation', () => {
    it('gives path, line range and headings', () => {
        expect(formatLocation(hit())).toBe('Notes/Ranking.md:42-58 › Findings > Recency');
    });
    it('drops a leading heading that repeats the file name', () => {
        expect(formatLocation(hit({ heading_path: ['ranking', 'Recency'] }))).toBe('Notes/Ranking.md:42-58 › Recency');
        expect(formatLocation(hit({ heading_path: ['Ranking'] }))).toBe('Notes/Ranking.md:42-58');
    });
    it('prints one number for a one-line section', () => {
        expect(formatLocation(hit({ end_line: 42, heading_path: [] }))).toBe('Notes/Ranking.md:42');
    });
    it('gives no lines for a .base result', () => {
        expect(formatLocation(hit({ note_path: 'Places.base', heading_path: ['Places', 'Map'], start_line: 1, end_line: 1 })))
            .toBe('Places.base › Map');
    });
});

describe('formatCliText', () => {
    it('prints two lines per result, with the whole excerpt on one line', () => {
        const long = `${'word '.repeat(40)}end`;
        expect(formatCliText('q', [hit({ snippet: 'a\n  b' }), hit({ snippet: long }), hit({ snippet: '' })])).toBe([
            'Seek · "q" · 3 results',
            '1. 0.912 Notes/Ranking.md:42-58 › Findings > Recency',
            '  a b',
            '2. 0.912 Notes/Ranking.md:42-58 › Findings > Recency',
            `  ${long}`,
            '3. 0.912 Notes/Ranking.md:42-58 › Findings > Recency',
        ].join('\n'));
    });
    it('says so when there are no results', () => {
        expect(formatCliText('q', [])).toBe('Seek · "q" · no results');
    });
});
