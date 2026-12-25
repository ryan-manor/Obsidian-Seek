// Text output of the seek:search CLI. Kept out of main.ts so it can be tested
// without the Obsidian runtime.
//
// Read mostly by agents, so every result names the SECTION that matched: its line
// range (raw-file lines, frontmatter included) lets the caller read that section
// instead of the whole note. A long section split into parts keeps the range of the
// whole section, so a long note without headings gives a wide range.

import type { ScoredChunk } from './types';

export type CliResult = Pick<ScoredChunk, 'note_path' | 'score' | 'heading_path' | 'start_line' | 'end_line' | 'snippet'>;

const oneLine = (s: string): string => s.replace(/\s+/g, ' ').trim();

// `path:42-58 › Section > Subsection`. A leading heading that repeats the file
// name is dropped. A .base result has no real line position, so it gets none.
export function formatLocation(r: CliResult): string {
    const isBase = /\.base$/i.test(r.note_path);
    const lines = isBase || !(r.start_line > 0)
        ? ''
        : r.end_line > r.start_line ? `:${r.start_line}-${r.end_line}` : `:${r.start_line}`;
    const basename = (r.note_path.split('/').pop() ?? '').replace(/\.[^.]+$/, '');
    let headings = (r.heading_path ?? []).map(oneLine).filter(Boolean);
    if (headings[0]?.toLowerCase() === basename.toLowerCase()) headings = headings.slice(1);
    return `${r.note_path}${lines}${headings.length > 0 ? ` › ${headings.join(' > ')}` : ''}`;
}

export function formatCliText(query: string, results: readonly CliResult[]): string {
    if (results.length === 0) return `Seek · "${query}" · no results`;
    const out = [`Seek · "${query}" · ${results.length} result${results.length === 1 ? '' : 's'}`];
    results.forEach((r, i) => {
        out.push(`${i + 1}. ${r.score.toFixed(3)} ${formatLocation(r)}`);
        const excerpt = oneLine(r.snippet ?? '');
        if (excerpt) out.push(`  ${excerpt}`);
    });
    return out.join('\n');
}
