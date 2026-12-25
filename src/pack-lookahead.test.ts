// The index loop's lookahead must be invisible in everything but the number of token-count
// round trips: same chunks, counts, vectors, records, dispatches, errors and pause point as
// one file at a time (lookaheadFiles = 1, the path that existed before it).
import { describe, it, expect, vi, afterEach } from 'vitest';
import type { TFile } from 'obsidian';
import { Scenario } from './test-harness/scenario';
import { packTogether, LOOKAHEAD_BYTES } from './pack-lookahead';
import { packChunks } from './small-note';
import { INDEX_EXP } from './dense-exp';
import { MarkdownChunker } from './chunker';
import type { IndexCompleteEntry } from './types';

// Word pieces of ≤4 characters plus two specials: long words cost more, joins cost nothing.
const count = (t: string): number => 2 + (t.match(/\w{1,4}|[^\s\w]/g)?.length ?? 0);
const counter = async (texts: string[]): Promise<number[]> => texts.map(count);

const words = (tag: string, n: number): string => Array.from({ length: n }, (_, i) => `${tag}${i}`).join(' ');
// Every packing path: empty, tiny, small-note collapse, plain, over-budget prose with
// overlap, a table and a fence that must split, one unbroken line, a window-filling title.
function corpus(n: number): Record<string, string> {
    const kinds: Array<(k: string) => string> = [
        () => '',
        k => `tiny ${k}`,
        k => `# A\n\n${words(k, 12)}\n\n# B\n\n${words(k + 'b', 12)}`,
        k => `---\ntags: [x]\naliases: [al ${k}]\nstatus: open\n---\n\n${words(k, 90)}\n\n${words(k + 'c', 80)}`,
        k => `# Long\n\n${Array.from({ length: 12 }, (_, i) => words(`${k}p${i}x`, 60)).join('\n\n')}`,
        k => `# Table\n\n| a | b |\n|---|---|\n${Array.from({ length: 120 }, (_, i) => `| ${k}${i} | ${words('v', 4)} |`).join('\n')}`,
        k => `# Code\n\n\`\`\`js\n${Array.from({ length: 150 }, (_, i) => `const ${k}${i} = call(${i});`).join('\n')}\n\`\`\``,
        k => `# Line\n\n${(k + 'z').repeat(1500)}`,
        k => `# ${words(k + 'title', 200)}\n\n${words(k, 300)}`,
    ];
    return Object.fromEntries(Array.from({ length: n }, (_, i) => [`N${String(i).padStart(3, '0')}.md`, kinds[i % kinds.length](`w${i}q`)]));
}

interface Opts { paragraphs?: boolean; notes?: Record<string, string>; setup?: (s: Scenario, files: Map<string, TFile>) => void; isPaused?: () => boolean; }
async function index(lookahead: number, o: Opts = {}) {
    const s = new Scenario();
    INDEX_EXP.paraChunks = o.paragraphs ? null : false;   // null = the shipped passages
    let t = 1000;
    for (const [p, body] of Object.entries(o.notes ?? corpus(80))) s.vault.write(p, body, t++);
    await s.boot();
    // One TFile object per note, as Obsidian has, so a test can change its stat mid-pass.
    const files = new Map(s.vault.getMarkdownFiles().map(f => [f.path, f]));
    s.vault.getMarkdownFiles = () => [...files.values()];
    const calls = { n: 0 };
    s.embedder.tokenCounts = async texts => { calls.n++; return counter(texts); };
    const dispatches: string[][] = [];
    const embed = s.embedder.embedBatch.bind(s.embedder);
    s.embedder.embedBatch = async (texts, bucket) => { dispatches.push(texts); return embed(texts, bucket); };
    const errors: string[] = [];
    const inner = s.orch as unknown as { lookaheadFiles: number; logger: { appendError: (c: string, e: Error) => Promise<void> } };
    inner.lookaheadFiles = lookahead;
    inner.logger.appendError = async (c, e) => { errors.push(`${c} ${e.message}`); };
    o.setup?.(s, files);
    const entry: IndexCompleteEntry = await s.orch.reindexAll(undefined, { isPaused: o.isPaused });
    const metas = (await s.store.listAllMeta()).sort((a, b) => a.chunk_id < b.chunk_id ? -1 : 1);
    const ids = metas.map(m => m.chunk_id);
    const out = {
        metas,
        bodies: await s.store.getBodiesByIds(ids),
        vectors: (await s.store.getQuantByIds(ids)).map(q => JSON.stringify(q)),
        records: (await s.store.listFileRecords()).sort((a, b) => a.note_path < b.note_path ? -1 : 1),
        dispatches, errors,
        counters: [entry.filesIndexed, entry.chunksIndexed, entry.filesSkippedError, entry.tokenBudgetSplits,
            entry.tokenBudgetOverBudget, entry.committedFilePaths, entry.chunksPerFile, entry.paused, entry.filesDeferred],
    };
    await s.teardown();
    return { out, entry, calls: calls.n };
}

afterEach(() => { INDEX_EXP.paraChunks = null; vi.unstubAllGlobals(); });

describe('packTogether', () => {
    for (const paragraphs of [false, true]) {
        it(`gives each file exactly what packChunks gives it alone (paragraphs ${paragraphs})`, async () => {
            INDEX_EXP.paraChunks = paragraphs ? null : false;
            const chunked = Object.entries(corpus(80)).map(([p, body]) => new MarkdownChunker().chunkContent(body, p));
            let alone = 0, together = 0;
            const want = [];
            for (const c of chunked) want.push(await packChunks(c, async t => { alone++; return counter(t); }));
            const got = await packTogether(chunked, async t => { together++; return counter(t); });
            expect(JSON.stringify(got)).toBe(JSON.stringify(want));
            expect(want.some(w => w.splits > 0)).toBe(true);
            expect(together).toBeLessThan(alone / 3);
        });
    }

    it('a failed request nulls the files that were waiting on it, and never rejects', async () => {
        const chunked = Object.entries(corpus(9)).map(([p, body]) => new MarkdownChunker().chunkContent(body, p));
        const got = await packTogether(chunked, async () => { throw new Error('gone'); });
        expect(got.map((r, i) => r === null || chunked[i].length === 0)).toEqual(chunked.map(() => true));
        expect(await packTogether([], counter)).toEqual([]);
    });
});

describe('index pass with lookahead', () => {
    for (const paragraphs of [false, true]) {
        it(`writes the same index in the same dispatches, in far fewer round trips (paragraphs ${paragraphs})`, async () => {
            const one = await index(1, { paragraphs });
            const many = await index(32, { paragraphs });
            expect(JSON.stringify(many.out)).toBe(JSON.stringify(one.out));
            expect(one.out.metas.length).toBeGreaterThan(80);
            expect(many.calls).toBeLessThan(one.calls / 3);
            expect([one.entry.tokenCountCalls, many.entry.tokenCountCalls]).toEqual([one.calls, many.calls]);
        });
    }

    it('reports a read failure and a tokenizer failure against the same files', async () => {
        const setup = (s: Scenario): void => {
            s.vault.failReads.add('N040.md');
            const real = s.embedder.tokenCounts;
            s.embedder.tokenCounts = async texts => {
                if (texts.some(t => t.includes('w30q'))) throw new Error('bad text');
                return real(texts);
            };
        };
        const one = await index(1, { setup });
        const many = await index(32, { setup });
        expect(one.out.errors).toEqual([expect.stringMatching(/^indexFile:N040.md ENOENT/), 'tokenBudget:N030.md bad text']);
        expect(JSON.stringify(many.out)).toBe(JSON.stringify(one.out));
    });

    it('stops at the same file on pause', async () => {
        // Pause during the second dispatch: a fixed point in the pass whatever the lookahead.
        const run = async (lookahead: number) => {
            let paused = false, n = 0;
            const r = await index(lookahead, {
                isPaused: () => paused,
                setup: s => {
                    const embed = s.embedder.embedBatch;
                    s.embedder.embedBatch = async (t, b) => { if (++n === 2) paused = true; return embed(t, b); };
                },
            });
            return r;
        };
        const one = await run(1), many = await run(32);
        // And asks exactly as often: preparing files ahead adds no polls.
        const asks = async (lookahead: number) => { let n = 0; await index(lookahead, { isPaused: () => { n++; return false; } }); return n; };
        expect(await asks(32)).toBe(await asks(1));
        expect(one.entry.paused).toBe(true);
        expect(one.entry.filesDeferred).toBeGreaterThan(0);
        expect(JSON.stringify(many.out)).toBe(JSON.stringify(one.out));
    });

    it('a note edited, renamed or deleted after it was prepared is indexed as it is at its turn', async () => {
        // Newest first, so N079 opens the pass and the rest of the window is prepared with it.
        const setup = (s: Scenario, files: Map<string, TFile>): void => {
            const embed = s.embedder.embedBatch;
            let done = false;
            s.embedder.embedBatch = async (t, b) => {
                if (!done) {
                    done = true;
                    s.vault.write('N050.md', 'rewritten body text', 9000);
                    files.get('N050.md')!.stat = { mtime: 9000, ctime: 0, size: 19 };
                    s.vault.write('Moved.md', corpus(80)['N051.md'], files.get('N051.md')!.stat.mtime);
                    s.vault.remove('N051.md');
                    files.get('N051.md')!.path = 'Moved.md';
                    s.vault.remove('N052.md');
                }
                return embed(t, b);
            };
        };
        const one = await index(1, { setup });
        const many = await index(32, { setup });
        const rec = new Map(one.out.records.map(r => [r.note_path, r]));
        expect(rec.get('N050.md')?.mtimeMs).toBe(9000);
        expect(rec.has('Moved.md') && !rec.has('N051.md') && !rec.has('N052.md')).toBe(true);
        expect(one.out.errors).toEqual([expect.stringMatching(/^indexFile:N052.md/)]);
        expect(JSON.stringify(many.out)).toBe(JSON.stringify(one.out));
    });

    it('closes a window early on bytes', async () => {
        const big = 'x '.repeat(LOOKAHEAD_BYTES / 2);
        const notes = { 'A.md': big, 'B.md': big, 'C.md': 'small note body' };
        const reads: string[] = [];
        await index(32, {
            notes,
            setup: s => {
                const read = s.vault.cachedRead.bind(s.vault);
                s.vault.cachedRead = async f => { reads.push(f.path); return read(f); };
                const real = s.embedder.tokenCounts;
                s.embedder.tokenCounts = async t => { if (reads[reads.length - 1] !== 'count') reads.push('count'); return real(t); };
            },
        });
        // Newest first: C alone (B would not fit), then B, then A.
        expect(reads).toEqual(['C.md', 'count', 'B.md', 'count', 'A.md', 'count']);
    });

    it('logs the wait, and whether the window was hidden at any point', async () => {
        const doc = Object.assign(new EventTarget(), { hidden: false });
        vi.stubGlobal('document', doc);
        vi.stubGlobal('window', Object.assign(Object.create(globalThis) as object, { document: doc }));
        const slow = (hide: boolean) => (s: Scenario): void => {
            const real = s.embedder.tokenCounts;
            let first = true;
            s.embedder.tokenCounts = async t => {
                if (hide && first) {
                    first = false;
                    doc.hidden = true; doc.dispatchEvent(new Event('visibilitychange'));
                    doc.hidden = false; doc.dispatchEvent(new Event('visibilitychange'));
                }
                await new Promise(r => setTimeout(r, 5));
                return real(t);
            };
        };
        const notes = corpus(9);
        const seen = (await index(32, { notes, setup: slow(false) })).entry;
        expect(seen.documentHidden).toBe(false);
        expect(seen.tokenCountWaitMs).toBeGreaterThanOrEqual(4 * seen.tokenCountCalls!);
        expect(seen.tokenCountWaitMs).toBeLessThanOrEqual(seen.chunkDurationMs + 1);
        expect((await index(32, { notes, setup: slow(true) })).entry.documentHidden).toBe(true);
        doc.hidden = true;
        expect((await index(32, { notes, setup: slow(false) })).entry.documentHidden).toBe(true);
    });
});
