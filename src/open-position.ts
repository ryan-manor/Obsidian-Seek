// Where a clicked result opens: the top of the note, or the matched chunk.
//
// Fusion is mostly dense, so for a query about the WHOLE note the winning chunk is often an
// arbitrary section. Jump to it only if both hold, else land at the top:
//   - below the fold: start_line > OPEN_JUMP_MIN_LINE (about one screen).
//   - the section is distinct: its heading names the query (headingCov), or the displayed chunk
//     beats the note's runner-up by a clear hybrid gap (margin).
// Title-nav (TITLE_NAV_COVERAGE_MIN, search-modal.ts) wins outright.
//
// start_line is a raw-file line, so long frontmatter eats into the fold allowance. Fixing that
// needs a stored body offset, which is a CHUNKER_VERSION change.
//
// The thresholds are starting guesses; ClickEntry logs the inputs for tuning.

import { headingCoverage, type TitleSynonyms } from './fusion';
import type { OpenReason, OpenSignals, ScoredChunk } from './types';

export const OPEN_JUMP_MIN_LINE = 25;
export const OPEN_HEADING_COV_MIN = 0.5;
export const OPEN_MARGIN_MIN = 0.10;

export interface OpenDecision {
    openAt: 'top' | 'chunk';
    reason: OpenReason;
}

export function decideOpenAt(
    titleNav: boolean,
    startLine: number,
    signals: OpenSignals | undefined,
): OpenDecision {
    if (titleNav) return { openAt: 'top', reason: 'title-nav' };
    if (!(startLine > OPEN_JUMP_MIN_LINE)) return { openAt: 'top', reason: 'above-fold' };
    if (!signals) return { openAt: 'top', reason: 'no-signals' };
    if (signals.headingCov >= OPEN_HEADING_COV_MIN) return { openAt: 'chunk', reason: 'heading' };
    if (signals.margin !== undefined && signals.margin >= OPEN_MARGIN_MIN) return { openAt: 'chunk', reason: 'margin' };
    return { openAt: 'top', reason: 'not-distinct' };
}

type PoolChunk = Pick<ScoredChunk, 'chunk_id' | 'note_path'> & { ranking_signals: { hybrid: number } };

// Sets r.open_signals on each result. `pool` is the full ranked candidate list, before per-note
// dedup, so it holds a note's runner-up chunk if stage 1 retrieved one.
//
// Both signals describe the DISPLAYED chunk, since that is where a jump lands. On a display swap
// (rank_chunk_id set) r's ranking_signals still belong to the ranking chunk, so the displayed
// chunk's own hybrid is read from the pool; if it is not there, margin is left out, never borrowed.
// The ranking chunk then counts as the runner-up, so a swapped chunk can usually jump only on its
// heading.
//
// With no other chunk of the note in the pool, the runner-up is the pool's lowest hybrid: nothing
// else in the note was even a candidate, which is itself a clear margin.
export function attachOpenSignals(
    results: ScoredChunk[],
    pool: readonly PoolChunk[],
    query: string,
    synonyms: TitleSynonyms | null,
): void {
    if (results.length === 0) return;
    let poolMin = Infinity;
    const want = new Map<string, string>(); // note_path -> displayed chunk id
    for (const r of results) want.set(r.note_path, r.chunk_id);
    const own = new Map<string, number>();      // displayed chunk id -> pool hybrid
    const runnerUp = new Map<string, number>(); // note_path -> best other hybrid
    for (const c of pool) {
        const h = c.ranking_signals.hybrid;
        if (!Number.isFinite(h)) continue;
        if (h < poolMin) poolMin = h;
        const shownId = want.get(c.note_path);
        if (shownId === undefined) continue;
        if (c.chunk_id === shownId) {
            if (!own.has(shownId)) own.set(shownId, h);
            continue;
        }
        const prev = runnerUp.get(c.note_path);
        if (prev === undefined || h > prev) runnerUp.set(c.note_path, h);
    }
    for (const r of results) {
        const headingCov = headingCoverage(query, r.heading_path, synonyms, noteNames(r));
        const mine = r.rank_chunk_id !== undefined ? own.get(r.chunk_id) : r.ranking_signals.hybrid;
        const second = runnerUp.get(r.note_path) ?? poolMin;
        const margin = mine !== undefined && Number.isFinite(mine) && Number.isFinite(second)
            ? mine - second
            : undefined;
        r.open_signals = margin === undefined ? { headingCov } : { headingCov, margin };
    }
}

// Basename + aliases: the names a "# Title" H1 restates (headingCoverage).
function noteNames(r: Pick<ScoredChunk, 'note_path' | 'metadata'>): string[] {
    let base = r.note_path.split('/').pop() ?? '';
    if (base.toLowerCase().endsWith('.md')) base = base.slice(0, -3);
    const aliases = r.metadata?.aliases;
    return Array.isArray(aliases) ? [base, ...aliases.map(String)] : [base];
}
