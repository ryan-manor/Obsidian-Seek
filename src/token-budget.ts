// Token budget: every chunk's embed input must fit the 512-token window. Anything past it is truncated
// and invisible to dense retrieval. enforceTokenBudget re-splits oversize chunks here, and search.ts
// routes each chunk to a seq bucket by its exact count, never a char estimate.
//
// This is the ONLY splitter in the pipeline. Units are atoms (atoms.ts). An atom over the budget splits
// by its structure: fences at lines with the fence reopened, tables at rows with the header repeated,
// callouts at lines, paragraphs by tokens.
//
// Estimates only make the greedy pack cheap. Every emitted part is recounted with the model's own
// tokenizer, because BPE counts are not additive across joins.
//
// Two guards against space-padded text. A multi-MB padded pipe table costs the tokenizer gigabytes per
// call and kills the renderer (on iOS, jetsam). Both affect the DENSE channel only: stored content,
// chunk_ids, BM25 and snippets keep the original text.
//   1. collapsePadding shrinks long horizontal-whitespace runs in every counted or embedded text.
//   2. gatedCounter answers with a char estimate for text that is over budget by construction, so
//      the tokenizer never sees it.

import type { Chunk } from './types';
import { chunkIdFor, goForwardDenseParts } from './chunker';
import { INDEX_EXP } from './dense-exp';
import { parseAtoms, type Atom } from './atoms';

// Exact batch token counter, special tokens included, using the same tokenizer as the forward pass
// (LocalEmbedder.tokenCounts; tests inject a fake).
export type CountTokens = (texts: string[]) => Promise<number[]>;

// Remembers texts already counted. The packChunks steps ask for the same texts again, and every ask is
// a round trip to the iframe plus a tokenizer run. Make one per packChunks call and drop it after.
export function memoCounter(countTokens: CountTokens): CountTokens {
    const memo = new Map<string, number>();
    return async (texts: string[]): Promise<number[]> => {
        const ask = [...new Set(texts)].filter(t => !memo.has(t));
        if (ask.length > 0) {
            const counts = await countTokens(ask);
            ask.forEach((t, i) => memo.set(t, counts[i]));
        }
        return texts.map(t => memo.get(t)!);
    };
}

// The dense embed window: the last rung of SEQ_BUCKETS. Mirrored by hand, because importing
// iframe-runner here would drag its template string into tests.
export const TOKEN_BUDGET = 512;

// Horizontal-whitespace runs at least this long collapse to one space in the dense channel. 16 is past
// any code indentation worth embedding. Shorter runs pass through, so lowering it changes embed inputs
// and needs a CHUNKER_VERSION bump.
export const PAD_RUN_MIN = 16;
const PAD_RUN_RE = new RegExp(`[ \\t]{${PAD_RUN_MIN},}`, 'g');

// Horizontal only: newlines stay, so atom boundaries survive.
export function collapsePadding(text: string): string {
    return text.replace(PAD_RUN_RE, ' ');
}

// Upper bound on chars per token for COLLAPSED text. Only whitespace runs get past about 10, and no vocab
// piece approaches 64, so len > budget * 64 implies count > budget. It also means the first `budget`
// tokens lie within the first budget * 64 chars, which makes the embedInput cap lossless.
export const MAX_COLLAPSED_CHARS_PER_TOKEN = 64;

// Estimator for gated texts only, the same ratio as selectBucket (iframe-runner.ts). It overstates sparse
// text, which is the safe direction: hardSplitByTokens just cuts smaller heads.
const CHARS_PER_TOKEN_EST = 4.5;

// Collapses every text before counting, and answers with an estimate for any still over the gate. The
// estimate is always > budget, so callers decide as they would on an exact count. enforceTokenBudget
// wraps once, and every count below it inherits both guards.
export function gatedCounter(countTokens: CountTokens, budget: number): CountTokens {
    const gate = budget * MAX_COLLAPSED_CHARS_PER_TOKEN;
    return async (texts: string[]): Promise<number[]> => {
        const out = new Array<number>(texts.length);
        const passIdx: number[] = [];
        const pass: string[] = [];
        for (let i = 0; i < texts.length; i++) {
            const t = collapsePadding(texts[i]);
            if (t.length > gate) {
                out[i] = Math.max(budget + 1, Math.ceil(t.length / CHARS_PER_TOKEN_EST));
            } else {
                passIdx.push(i);
                pass.push(t);
            }
        }
        if (pass.length) {
            const counts = await countTokens(pass);
            for (let j = 0; j < pass.length; j++) out[passIdx[j]] = counts[j];
        }
        return out;
    };
}

// Below this content budget (title nearly fills the window) packing would
// emit hundred-sliver chunks; treat the title as pathological instead.
const MIN_CONTENT_BUDGET = 32;

// When one section splits into parts, each later part starts with up to this fraction of the content
// budget in trailing paragraphs of the previous part, so a query whose answer straddles the cut meets
// one chunk with both sides. Never crosses a heading boundary. 0 disables it.
const OVERLAP_FRACTION = 0.15;
// Headroom, in tokens, between seed + first fresh atom and the budget, so BPE join costs don't make the
// verify loop demote a seeded group. If it is ever too small, the result is a redundant seed-only
// part, never a budget breach.
const OVERLAP_JOIN_SLACK = 4;

// THE embed-input composition: `title\n\ncontent`, then `\n\nsuffix`. Indexing, counting and vector
// reuse (search.ts) all go through it, so the counted and embedded text cannot drift.
export function embedInput(c: Chunk): string {
    // Title and suffix are derived per chunk, so split parts dedup against their own body. The stored
    // c.denseSuffix is a chunk_id input only and is not embedded.
    const { title, suffix } = goForwardDenseParts(c);
    const base = `${title}\n\n${c.content}`;
    const full = suffix && INDEX_EXP.embedStyle !== 'nosuffix' ? `${base}\n\n${suffix}` : base;
    // The cap only cuts text past the truncation point (see MAX_COLLAPSED_CHARS_PER_TOKEN), and only
    // over-budget chunks can reach it.
    return collapsePadding(full).slice(0, TOKEN_BUDGET * MAX_COLLAPSED_CHARS_PER_TOKEN);
}

export interface TokenBudgetResult {
    chunks: Chunk[];
    // Exact token count of each chunk's embed input, parallel to `chunks`. Picks the seq bucket.
    counts: number[];
    // Input chunks that had to be re-split (telemetry).
    splits: number;
    // Outputs still over budget: a title that nearly fills the window, or an atom that cannot be split
    // further. They truncate at the cap.
    overBudget: number;
}

export async function enforceTokenBudget(
    chunks: Chunk[],
    countTokens: CountTokens,
    budget = TOKEN_BUDGET,
): Promise<TokenBudgetResult> {
    // Every count below, splitChunk included, goes through the collapsed, gated counter.
    countTokens = gatedCounter(countTokens, budget);
    const counts = chunks.length ? await countTokens(chunks.map(embedInput)) : [];
    const outChunks: Chunk[] = [];
    const outCounts: number[] = [];
    let splits = 0;
    let overBudget = 0;

    for (let i = 0; i < chunks.length; i++) {
        if (counts[i] <= budget) {
            outChunks.push(chunks[i]);
            outCounts.push(counts[i]);
            continue;
        }
        splits++;
        const r = await splitChunk(chunks[i], counts[i], countTokens, budget);
        overBudget += r.overBudget;
        outChunks.push(...r.parts);
        outCounts.push(...r.counts);
    }
    return { chunks: outChunks, counts: outCounts, splits, overBudget };
}

interface SplitResult {
    parts: Chunk[];
    counts: number[];
    overBudget: number;
}

async function splitChunk(
    chunk: Chunk,
    originalCount: number,
    countTokens: CountTokens,
    budget: number,
): Promise<SplitResult> {
    // Reserve for the title and suffix that wrap EVERY part. Both dedup against the part's own body,
    // so derive them against an EMPTY body for the worst case; a real part's can only be shorter.
    // Reserving less truncates the suffix, which comes last.
    const worst = goForwardDenseParts({ ...chunk, content: '' });
    const [titleCount] = await countTokens([`${worst.title}\n\n`]);
    const [suffixCount] = worst.suffix ? await countTokens([`\n\n${worst.suffix}`]) : [0];
    const overhead = titleCount + suffixCount;
    const contentBudget = budget - overhead;
    if (contentBudget < MIN_CONTENT_BUDGET) {
        // A title can't be split: emit unchanged, let the cap truncate, and report it. Takes an alias
        // pile-up of about 500 tokens.
        return { parts: [chunk], counts: [originalCount], overBudget: 1 };
    }

    // Split any single atom over the content budget before packing.
    let units: Atom[] = parseAtoms(chunk.content);
    {
        const unitCounts = await countTokens(units.map(u => u.text));
        const expanded: Atom[] = [];
        for (let i = 0; i < units.length; i++) {
            if (unitCounts[i] <= contentBudget) expanded.push(units[i]);
            else expanded.push(...await splitAtom(units[i], countTokens, contentBudget));
        }
        units = expanded;
    }

    // Greedy pack on per-unit counts. Each one includes the special tokens that the composed input
    // pays once, so the sum overestimates and the verify loop rarely demotes.
    const unitCounts = await countTokens(units.map(u => u.text));
    const overlapCap = Math.round(contentBudget * OVERLAP_FRACTION);
    const groups: Atom[][] = [];
    let cur: Atom[] = [];
    let curCounts: number[] = [];
    let curSum = 0;
    for (let i = 0; i < units.length; i++) {
        if (cur.length && overhead + curSum + unitCounts[i] > budget) {
            groups.push(cur);
            // Seed the next group with trailing paragraphs of the one just closed, limited by
            // overlapCap and by the room beside the atom that caused the break. No room means no
            // overlap. Seed atoms are copies: every atom still has one home group and `i` always
            // advances, so coverage and termination hold.
            const room = budget - overhead - unitCounts[i] - OVERLAP_JOIN_SLACK;
            const seed = overlapSeed(cur, curCounts, Math.min(overlapCap, room));
            cur = seed.atoms;
            curCounts = seed.counts;
            curSum = seed.sum;
        }
        cur.push(units[i]);
        curCounts.push(unitCounts[i]);
        curSum += unitCounts[i];
    }
    if (cur.length) groups.push(cur);

    // Verify: recount each composed input. Over budget with several units: demote the last into its own
    // group (strictly smaller, so it terminates). With one unit: split it tighter, or accept it and
    // count it as overBudget.
    const finalGroups: Atom[][] = [];
    const finalCounts: number[] = [];
    let overBudget = 0;
    // Count EXACTLY what will be embedded: the count picks the part's seq bucket. All groups go in
    // one call; only a group that has to be split again is counted on its own.
    const composed = (grp: Atom[]): string => embedInput({ ...chunk, content: joinAtoms(grp) });
    const groupCounts = await countTokens(groups.map(composed));
    for (let gi = 0; gi < groups.length; gi++) {
        const g = groups[gi];
        const work: Atom[][] = [g];
        while (work.length) {
            const grp = work.shift()!;
            const c = grp === g ? groupCounts[gi] : (await countTokens([composed(grp)]))[0];
            if (c <= budget) {
                finalGroups.push(grp);
                finalCounts.push(c);
                continue;
            }
            if (grp.length > 1) {
                work.unshift(grp.slice(0, -1), grp.slice(-1));
            } else {
                const pieces = await splitAtom(
                    grp[0], countTokens, Math.max(MIN_CONTENT_BUDGET, contentBudget - 8));
                if (pieces.length === 1) {
                    finalGroups.push(grp);
                    finalCounts.push(c);
                    overBudget++;
                } else {
                    work.unshift(...pieces.map(p => [p]));
                }
            }
        }
    }

    // Materialize parts. The title stays the same because it is embedded and hashed; part numbers go
    // in displayTitle only. Line spans stay the parent's.
    const displayBase = chunk.displayTitle ?? chunk.title;
    const parts = finalGroups.map((g, gi): Chunk => {
        const content = joinAtoms(g);
        const part: Chunk = {
            ...chunk,
            content,
            // The id hashes the note-level denseSuffix (see chunkIdFor), so pass it on.
            chunk_id: chunkIdFor(chunk.note_path, chunk.title, content, chunk.denseSuffix),
        };
        if (finalGroups.length > 1) part.displayTitle = `${displayBase} (part ${gi + 1})`;
        return part;
    });
    return { parts, counts: finalCounts, overBudget };
}

function joinAtoms(atoms: Atom[]): string {
    return atoms.map(a => a.text).join('\n\n');
}

// Trailing PARAGRAPH atoms of a just-closed group, up to `limit` tokens, in document order. Stops at the
// first non-paragraph atom (a table header, reopened fence or callout marker must never be duplicated)
// and at the first atom that would exceed `limit`, which also keeps hard-split pieces out.
export function overlapSeed(
    group: Atom[],
    counts: number[],
    limit: number,
): { atoms: Atom[]; counts: number[]; sum: number } {
    const atoms: Atom[] = [];
    const outCounts: number[] = [];
    let sum = 0;
    for (let k = group.length - 1; k >= 0; k--) {
        if (group[k].type !== 'paragraph') break;
        if (sum + counts[k] > limit) break;
        atoms.unshift(group[k]);
        outCounts.unshift(counts[k]);
        sum += counts[k];
    }
    return { atoms, counts: outCounts, sum };
}

// Structure-aware split of an oversize atom. Returning the input unchanged (length 1) means "cannot
// shrink", and the caller accepts it as overBudget. Pieces must strictly shrink, or callers loop.
async function splitAtom(
    atom: Atom,
    countTokens: CountTokens,
    maxTokens: number,
): Promise<Atom[]> {
    switch (atom.type) {
        case 'fence': return splitFenceAtom(atom, countTokens, maxTokens);
        case 'table': return splitTableAtom(atom, countTokens, maxTokens);
        case 'callout': return splitLinesAtom(atom, countTokens, maxTokens);
        default: {
            const pieces = await hardSplitByTokens(atom.text, countTokens, maxTokens);
            return pieces.map((text): Atom => ({ type: 'paragraph', text }));
        }
    }
}

// Splits at LINE boundaries and re-wraps every piece in the original opening line (marker and info
// string) and a close marker, so each is a valid fence. An unterminated fence gets closed too.
async function splitFenceAtom(
    atom: Atom,
    countTokens: CountTokens,
    maxTokens: number,
): Promise<Atom[]> {
    const lines = atom.text.split('\n');
    const opening = lines[0];
    const marker = /^ {0,3}(`{3,}|~{3,})/.exec(opening)![1];
    const closeRe = /^ {0,3}(`{3,}|~{3,})[ \t]*$/;
    const lastM = lines.length > 1 ? closeRe.exec(lines[lines.length - 1]) : null;
    const hasClose = lastM !== null && lastM[1][0] === marker[0] && lastM[1].length >= marker.length;
    const body = lines.slice(1, hasClose ? -1 : undefined);
    if (body.length <= 1) return [atom]; // nothing to split at line granularity

    const [wrapperCount] = await countTokens([`${opening}\n${marker}`]);
    const lineBudget = maxTokens - wrapperCount;
    if (lineBudget < 8) return [atom]; // pathological wrapper; accept as-is

    const groups = await packLines(body, countTokens, lineBudget);
    if (groups.length <= 1) return [atom];
    return groups.map((g): Atom => ({
        type: 'fence',
        text: `${opening}\n${g.join('\n')}\n${marker}`,
    }));
}

// Table split: pieces at ROW boundaries, header + delimiter rows repeated on
// every piece so each stays a valid, self-describing GFM table.
async function splitTableAtom(
    atom: Atom,
    countTokens: CountTokens,
    maxTokens: number,
): Promise<Atom[]> {
    const lines = atom.text.split('\n');
    if (lines.length <= 3) return [atom]; // header + delim + ≤1 row
    const header = lines.slice(0, 2);
    const rows = lines.slice(2);

    const [headerCount] = await countTokens([header.join('\n')]);
    const rowBudget = maxTokens - headerCount;
    if (rowBudget < 8) return [atom];

    const groups = await packLines(rows, countTokens, rowBudget);
    if (groups.length <= 1) return [atom];
    return groups.map((g): Atom => ({
        type: 'table',
        text: [...header, ...g].join('\n'),
    }));
}

// Callout/blockquote split at line boundaries. Each piece is still a valid blockquote; only the first
// keeps the [!type] marker.
async function splitLinesAtom(
    atom: Atom,
    countTokens: CountTokens,
    maxTokens: number,
): Promise<Atom[]> {
    const lines = atom.text.split('\n');
    if (lines.length <= 1) return [atom];
    const groups = await packLines(lines, countTokens, maxTokens);
    if (groups.length <= 1) return [atom];
    return groups.map((g): Atom => ({ type: atom.type, text: g.join('\n') }));
}

// Greedy line packer for the structural splitters. A single line over the budget is hard-split and its
// pieces ride as pseudo-lines.
async function packLines(
    lines: string[],
    countTokens: CountTokens,
    budget: number,
): Promise<string[][]> {
    let work = lines;
    {
        const counts = await countTokens(work);
        const expanded: string[] = [];
        for (let i = 0; i < work.length; i++) {
            if (counts[i] <= budget) expanded.push(work[i]);
            else expanded.push(...await hardSplitByTokens(work[i], countTokens, budget));
        }
        work = expanded;
    }
    const counts = await countTokens(work);
    const groups: string[][] = [];
    let cur: string[] = [];
    let curSum = 0;
    for (let i = 0; i < work.length; i++) {
        if (cur.length && curSum + counts[i] > budget) {
            groups.push(cur);
            cur = [];
            curSum = 0;
        }
        cur.push(work[i]);
        curSum += counts[i];
    }
    if (cur.length) groups.push(cur);
    return groups;
}

// Token-proportional split, recounted. Cuts at the last space before the proportional point, or
// mid-text when there is none (JWT-like blobs). Every split strictly shrinks the piece, so it terminates.
async function hardSplitByTokens(
    text: string,
    countTokens: CountTokens,
    maxTokens: number,
): Promise<string[]> {
    const out: string[] = [];
    const work: string[] = [text];
    let guard = text.length + 1;
    while (work.length) {
        if (guard-- <= 0) {
            out.push(...work);
            break;
        }
        const t = work.shift()!;
        const [c] = await countTokens([t]);
        if (c <= maxTokens || t.length <= 1) {
            out.push(t);
            continue;
        }
        let at = Math.max(1, Math.floor((t.length * maxTokens / c) * 0.9));
        const sp = t.lastIndexOf(' ', at);
        if (sp > 0) at = sp;
        at = Math.min(at, t.length - 1);
        const head = t.slice(0, at).trim();
        const tail = t.slice(at).trim();
        if (!head || !tail) {
            out.push(t); // degenerate (whitespace-only side): accept as-is
            continue;
        }
        work.unshift(head, tail);
    }
    return out;
}
