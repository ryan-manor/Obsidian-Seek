// Paragraph passages: the `paragraphChunks` setting.
//
// A long section's single vector averages several topics. With the setting on, every chunk over `over` tokens
// is replaced by passages of whole paragraphs. A passage is an ordinary chunk: same title, its own id,
// vector, BM25 document and result row.
//
// It runs last in packChunks (small-note.ts), on chunks already inside the token budget:
//   - paragraphs are grouped in order until a group holds `min` tokens, or the next one would take it
//     over `max`,
//   - a short tail (under half of `min`) joins the group before it,
//   - fences, tables and callouts are single atoms, cut only when one alone is over `max`, as
//     token-budget.ts does it,
//   - passages do not overlap. Text repeats only where enforceTokenBudget's seam overlap put it.
//
// Any change to what comes out needs a new PROFILE tag. It is part of the index identity, so it forces a
// rebuild only for users who have the setting on, where CHUNKER_VERSION would force everybody.

import type { Chunk } from './types';
import { parseAtoms } from './atoms';
import { chunkIdFor } from './chunker';
import { embedInput, enforceTokenBudget, gatedCounter, TOKEN_BUDGET, type CountTokens, type TokenBudgetResult } from './token-budget';

// `max` counts the whole embed input (title and suffix included), `min` the passage's own
// text, `over` the embed input of the chunk being split.
export interface PassageSpec { min: number; max: number; over: number }

export const PARAGRAPH_PASSAGES: PassageSpec = { min: 96, max: 256, over: 192 };
const PROFILE = `para1:${PARAGRAPH_PASSAGES.min}/${PARAGRAPH_PASSAGES.max}/${PARAGRAPH_PASSAGES.over}`;

// Not read from settings at each use: the chunker and pluginIdentity() must agree for a whole index pass,
// and a toggle can land in the middle of one. The orchestrator sets this at construction and then only
// under its write mutex (applyChunkingSetting).
let enabled = false;
export function setParagraphChunks(on: boolean): void { enabled = on; }
export function activePassageSpec(): PassageSpec | null { return enabled ? PARAGRAPH_PASSAGES : null; }
// The index-identity tag. undefined = default chunking, so an index without the field still matches.
export function chunkingProfile(): string | undefined { return enabled ? PROFILE : undefined; }

// The passages of one chunk, or [] when it stays whole. `tokens` is the exact count of embedInput(c).
export async function splitPassages(c: Chunk, tokens: number, countTokens: CountTokens, spec: PassageSpec): Promise<Chunk[]> {
    if (tokens <= spec.over || c.note_path.endsWith('.base')) return [];
    const atoms = parseAtoms(c.content);
    if (atoms.length === 0) return [];
    const count = gatedCounter(countTokens, TOKEN_BUDGET);
    const [empty, ...n] = await count([embedInput({ ...c, content: '' }), ...atoms.map(a => a.text)]);
    const room = Math.max(32, spec.max - empty);

    const groups: string[] = [];
    let cur: string[] = [], sum = 0;
    const flush = (): void => { if (cur.length) groups.push(cur.join('\n\n')); cur = []; sum = 0; };
    for (let i = 0; i < atoms.length; i++) {
        if (cur.length && sum + n[i] > room) flush();
        cur.push(atoms[i].text);
        sum += n[i];
        if (sum >= spec.min) flush();
    }
    if (cur.length && groups.length && sum < spec.min / 2) {
        groups[groups.length - 1] += '\n\n' + cur.join('\n\n');
        cur = [];
    }
    flush();
    // Exact recount; re-splits a group (or a lone atom) that is still over `max`.
    const { chunks } = await enforceTokenBudget(groups.map(content => ({ ...c, content })), countTokens, spec.max);
    return chunks.length > 1 ? chunks : [];
}

// Replace every long chunk of a packed note by its passages, counts kept exact.
export async function paragraphPass(r: TokenBudgetResult, countTokens: CountTokens, spec: PassageSpec): Promise<TokenBudgetResult> {
    const chunks: Chunk[] = [], counts: number[] = [];
    // Parts of an over-budget section share overlap paragraphs, which can yield the same passage twice:
    // same id, so one row.
    const seen = new Set<string>();
    for (let i = 0; i < r.chunks.length; i++) {
        const c = r.chunks[i];
        const parts = await splitPassages(c, r.counts[i], countTokens, spec);
        if (parts.length === 0) { chunks.push(c); counts.push(r.counts[i]); continue; }
        const own: Chunk[] = [];
        parts.forEach((p, k) => {
            const chunk_id = chunkIdFor(p.note_path, p.title, p.content, p.denseSuffix);
            if (seen.has(chunk_id)) return;
            seen.add(chunk_id);
            own.push({ ...p, chunk_id, displayTitle: `${c.displayTitle ?? c.title} (passage ${k + 1})` });
        });
        chunks.push(...own);
        if (own.length) counts.push(...await countTokens(own.map(embedInput)));
    }
    return { ...r, chunks, counts };
}
