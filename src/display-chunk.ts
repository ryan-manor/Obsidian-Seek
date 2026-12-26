// Which chunk of a result note the modal SHOWS (snippet, breadcrumb, scroll target), decoupled from
// the chunk that RANKED it. Display-only: runs after dedupByPath and never touches score, order or
// ranking_signals.
//
// The best-FUSED chunk is mostly a dense pick, and for a multi-term query it is often a lateral
// match (a "Related Pages" list) while a sibling carries more of the query.
//
//   - Candidates are the note's chunks among the top DISPLAY_POOL_DEPTH fused chunks.
//   - Coverage counts distinct query terms in the chunk's OWN heading and body. Ancestor headings
//     and the note title are shared by siblings, so they can't discriminate.
//   - Switch ONLY to STRICTLY more terms; ties keep the ranking chunk, and among better chunks the
//     higher fused score wins. Not IDF-weighted, which swaps one weak match for another.
// Terms are the snippet's PassageTerm regexes, so a "hit" is what the snippet will mark.

import type { PassageTerm } from './passage';
import { nextWord } from './word-match';

export const DISPLAY_POOL_DEPTH = 50;

export interface DisplayCandidate {
    chunk_id: string;
    heading_path: string[];
    content: string;
    score: number;
}

export function distinctTermHits(text: string, terms: PassageTerm[]): number {
    const lower = text.toLowerCase();
    let hits = 0;
    for (const t of terms) {
        t.re.lastIndex = 0;
        if (nextWord(t.re, lower)) hits++;
    }
    return hits;
}

// '' for the chunk before the first heading.
export function ownHeading(c: { heading_path: string[] }): string {
    return c.heading_path.length > 0 ? c.heading_path[c.heading_path.length - 1] : '';
}

// `plain` projects markdown to reader text, so a term found only in a URL or link target can't win.
export function pickDisplayChunk<C extends DisplayCandidate>(
    rank: C,
    siblings: C[],
    terms: PassageTerm[],
    plain: (md: string) => string,
): C {
    if (terms.length === 0 || siblings.length === 0) return rank;
    const cover = (c: C): number => distinctTermHits(ownHeading(c) + '\n' + plain(c.content), terms);
    let best = rank;
    let bestHits = cover(rank);
    if (bestHits === terms.length) return rank;
    for (const c of siblings) {
        if (c.chunk_id === rank.chunk_id) continue;
        const h = cover(c);
        if (h > bestHits || (h === bestHits && best !== rank && c.score > best.score)) {
            best = c;
            bestHits = h;
        }
    }
    return best;
}
