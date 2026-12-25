// Small-note collapse. The chunker splits on every heading, so a short note becomes several one-sentence
// chunks that all open the same screen. This pass merges such a note into ONE chunk.
//
//   - Only notes the chunker emitted as 2+ chunks; `.base` files are untouched.
//   - Only when the WHOLE collapsed body is <= SMALL_NOTE_TOKENS by the model's own tokenizer, special
//     tokens included. Small sections inside a bigger note stay as chunked.
//   - The result has the note title (with aliases), an empty heading_path, and every section in document
//     order preceded by its headings as plain text, so no heading word is lost.
//
// It must run BEFORE enforceTokenBudget, and every producer path (index, sidecar hydrate, live re-chunk)
// must derive the same chunk_ids, so call packChunks below, never enforceTokenBudget directly.
//
// Mirror: seek-eval-pack harness/small_note.py. src/fixtures/small-note-parity.json pins the parity.

import type { Chunk } from './types';
import { INDEX_EXP } from './dense-exp';
import { activePassageSpec, paragraphPass } from './para-chunks';
import { chunkIdFor } from './chunker';
import { enforceTokenBudget, memoCounter, type CountTokens, type TokenBudgetResult } from './token-budget';

export const SMALL_NOTE_TOKENS = 64;

// Cheap pre-filter before the tokenizer. 16 chars/token is far above real text, so a longer body cannot be
// under the limit. Part of the rule, mirrored in Python.
export const SMALL_NOTE_MAX_CHARS = SMALL_NOTE_TOKENS * 16;

// The collapsed body for one note's chunks, in order. Headings are not in a chunk's `content`, so prefix
// each chunk with the heading_path entries not written yet. Keyed by path PREFIX, not by text: two
// different "Notes" headings both survive, and a shared parent is written once.
export function collapsedBody(chunks: Chunk[]): string {
    const written = new Set<string>();
    const pieces: string[] = [];
    for (const c of chunks) {
        const heads: string[] = [];
        for (let i = 0; i < c.heading_path.length; i++) {
            const key = c.heading_path.slice(0, i + 1).join('\u0000');
            if (!written.has(key)) {
                written.add(key);
                heads.push(c.heading_path[i]);
            }
        }
        const text = heads.length > 0 ? `${heads.join('\n')}\n${c.content}` : c.content;
        if (text) pieces.push(text);
    }
    return pieces.join('\n\n');
}

// `Base | a1 | a2 > H1 > H2` -> `Base | a1 | a2`.
function noteTitle(c: Chunk): string {
    if (c.heading_path.length === 0) return c.title;
    const tail = ` > ${c.heading_path.join(' > ')}`;
    return c.title.endsWith(tail) ? c.title.slice(0, -tail.length) : c.title;
}

function collapse(chunks: Chunk[], content: string): Chunk {
    const first = chunks[0];
    const title = noteTitle(first);
    const linkTerms = chunks.map(c => c.link_terms).filter(Boolean).join(' ');
    return {
        chunk_id: chunkIdFor(first.note_path, title, content, first.denseSuffix),
        title,
        content,
        note_path: first.note_path,
        heading_path: [],
        metadata: first.metadata,
        start_line: Math.min(...chunks.map(c => c.start_line)),
        end_line: Math.max(...chunks.map(c => c.end_line)),
        ...(first.denseSuffix && { denseSuffix: first.denseSuffix }),
        ...(linkTerms && { link_terms: linkTerms }),
    };
}

// Collapse every qualifying note in `chunks` (whole notes, in chunker order). Other chunks pass through
// as the same objects, in place.
export async function collapseSmallNotes(chunks: Chunk[], countTokens: CountTokens): Promise<Chunk[]> {
    // Consecutive chunks of one note: the chunker emits them contiguously.
    const groups: Chunk[][] = [];
    for (const c of chunks) {
        const last = groups[groups.length - 1];
        if (last && last[0].note_path === c.note_path) last.push(c);
        else groups.push([c]);
    }

    const candidates: Array<{ group: number; content: string }> = [];
    for (let g = 0; g < groups.length; g++) {
        const group = groups[g];
        if (group.length < 2 || group[0].note_path.endsWith('.base')) continue;
        const content = collapsedBody(group);
        if (content.length > SMALL_NOTE_MAX_CHARS * (INDEX_EXP.smallNote / SMALL_NOTE_TOKENS)) continue;
        candidates.push({ group: g, content });
    }
    if (candidates.length === 0) return chunks;

    const counts = await countTokens(candidates.map(c => c.content));
    const replace = new Map<number, Chunk>();
    candidates.forEach((cand, i) => {
        if (counts[i] <= INDEX_EXP.smallNote) replace.set(cand.group, collapse(groups[cand.group], cand.content));
    });
    if (replace.size === 0) return chunks;

    const out: Chunk[] = [];
    for (let g = 0; g < groups.length; g++) {
        const merged = replace.get(g);
        if (merged) out.push(merged);
        else out.push(...groups[g]);
    }
    return out;
}

// The producer pipeline after chunkContent: small-note collapse, the token budget, then paragraph passages
// when that setting is on. Every path whose chunk_ids must match the index goes through this function.
export async function packChunks(chunks: Chunk[], countTokens: CountTokens): Promise<TokenBudgetResult> {
    countTokens = memoCounter(countTokens);
    const r = await enforceTokenBudget(await collapseSmallNotes(chunks, countTokens), countTokens, INDEX_EXP.tokenBudget);
    const spec = INDEX_EXP.paraChunks ?? activePassageSpec();
    return spec ? paragraphPass(r, countTokens, spec) : r;
}
