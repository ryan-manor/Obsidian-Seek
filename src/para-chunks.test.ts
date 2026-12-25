// Paragraph passages (the paragraphChunks setting). The counter is one token per word,
// so sizes below read as word counts; the title "T" costs 1.
import { afterEach, describe, it, expect } from 'vitest';
import type { Chunk } from './types';
import { DEFAULT_SETTINGS } from './types';
import { parseAtoms } from './atoms';
import { chunkIdFor } from './chunker';
import { INDEX_EXP } from './dense-exp';
import { activePassageSpec, chunkingProfile, PARAGRAPH_PASSAGES, paragraphPass, setParagraphChunks, splitPassages } from './para-chunks';
import { packChunks } from './small-note';
import { embedInput, enforceTokenBudget, type CountTokens } from './token-budget';

const count: CountTokens = async ts => ts.map(t => t.split(/\s+/).filter(Boolean).length);
const words = (n: number, tag: string): string => Array.from({ length: n }, (_, i) => `${tag}${i}`).join(' ');
const paras = (...sizes: number[]): string[] => sizes.map((n, i) => words(n, `p${i}w`));
const chunk = (content: string, over: Partial<Chunk> = {}): Chunk => {
    const c = { title: 'T', content, note_path: 'n.md', heading_path: [], metadata: {}, start_line: 3, end_line: 40, ...over } as unknown as Chunk;
    return { ...c, chunk_id: chunkIdFor(c.note_path, c.title, c.content, c.denseSuffix) };
};
const SPEC = PARAGRAPH_PASSAGES;
const split = async (content: string): Promise<string[]> => {
    const c = chunk(content);
    const [n] = await count([embedInput(c)]);
    return (await splitPassages(c, n, count, SPEC)).map(p => p.content);
};

afterEach(() => { setParagraphChunks(false); INDEX_EXP.paraChunks = null; });

describe('splitPassages: boundaries', () => {
    it('a chunk at `over` tokens stays whole, one more token splits it', async () => {
        expect(await split(paras(95, 96).join('\n\n'))).toEqual([]);          // 1 + 191 = 192
        expect(await split(paras(96, 96).join('\n\n'))).toHaveLength(2);      // 193
    });
    it('groups whole paragraphs in order: closes at `min`, never cuts inside one', async () => {
        const p = paras(40, 40, 40, 100, 50, 60);
        expect(await split(p.join('\n\n'))).toEqual([p.slice(0, 3).join('\n\n'), p[3], p.slice(4).join('\n\n')]);
    });
    it('closes early when the next paragraph would pass `max`', async () => {
        const p = paras(90, 200, 100);
        expect(await split(p.join('\n\n'))).toEqual(p);                        // 90 + 200 > 255
    });
    it('a tiny tail joins the passage before it; a tail of half `min` stands alone', async () => {
        const tiny = paras(100, 100, 47), half = paras(100, 100, 48);
        expect(await split(tiny.join('\n\n'))).toEqual([tiny[0], tiny.slice(1).join('\n\n')]);
        expect(await split(half.join('\n\n'))).toEqual(half);
    });
    it('one paragraph that fits `max` is never split, one over it is', async () => {
        expect(await split(words(240, 'w'))).toEqual([]);
        const parts = await split(words(400, 'w'));
        expect(parts.length).toBeGreaterThan(1);
        expect(parts.join(' ')).toBe(words(400, 'w'));
    });
    it('passages do not overlap: together they are the content, once', async () => {
        const text = paras(50, 70, 120, 30, 90, 110, 20).join('\n\n');
        expect((await split(text)).join('\n\n')).toBe(text);
    });
    it('.base chunks are left alone', async () => {
        const c = chunk(paras(150, 150).join('\n\n'), { note_path: 'x.base' });
        expect(await splitPassages(c, 301, count, SPEC)).toEqual([]);
    });
});

describe('splitPassages: blocks', () => {
    const fence = (n: number): string => '```js\n' + Array.from({ length: n }, (_, i) => `line${i} a b c${i % 7 === 3 ? '\n' : ''}`).join('\n') + '\n```';
    const table = (rows: number): string => '| h1 | h2 |\n|---|---|\n' + Array.from({ length: rows }, (_, i) => `| r${i} | v |`).join('\n');

    it('a fence (blank lines inside) and a table that fit `max` stay in one passage', async () => {
        for (const block of [fence(40), table(30)]) {
            const parts = await split([words(80, 'a'), block, words(120, 'b')].join('\n\n'));
            expect(parts.length).toBeGreaterThan(1);
            expect(parts.filter(p => p.includes(block))).toHaveLength(1);
        }
    });
    it('over `max`, a fence is reopened and a table keeps its header on every piece', async () => {
        const f = await split(fence(120));
        expect(f.length).toBeGreaterThan(1);
        for (const p of f) expect(parseAtoms(p).map(a => a.type)).toEqual(['fence']);
        const t = await split(table(120));
        expect(t.length).toBeGreaterThan(1);
        for (const p of t) expect(p.startsWith('| h1 | h2 |\n|---|---|\n| r')).toBe(true);
    });
});

describe('paragraphPass', () => {
    it('ids are content-addressed, counts exact and within `max`, attribution the parent\'s', async () => {
        const c = chunk(paras(60, 60, 200, 90, 300, 20).join('\n\n'), { denseSuffix: 'kind: test' });
        const r = await paragraphPass(await enforceTokenBudget([c, chunk('short')], count), count, SPEC);
        expect(r.counts).toEqual(await count(r.chunks.map(embedInput)));
        for (const n of r.counts) expect(n).toBeLessThanOrEqual(SPEC.max);
        for (const p of r.chunks) expect(p.chunk_id).toBe(chunkIdFor(p.note_path, p.title, p.content, p.denseSuffix));
        expect(new Set(r.chunks.map(p => p.chunk_id)).size).toBe(r.chunks.length);
        expect(r.chunks[0]).toMatchObject({ title: 'T', displayTitle: 'T (part 1) (passage 1)', start_line: 3, end_line: 40 });
        expect(r.chunks[r.chunks.length - 1].displayTitle).toBeUndefined();     // untouched chunk
    });
    it('the seam overlap of an over-512 section never yields the same passage twice', async () => {
        const filler = Array.from({ length: 12 }, (_, i) => words(i % 3 === 2 ? 70 : 97, `q${i}w`));
        const budgeted = await enforceTokenBudget([chunk(filler.join('\n\n'))], count);
        expect(budgeted.chunks.length).toBeGreaterThan(1);
        const r = await paragraphPass(budgeted, count, SPEC);
        expect(new Set(r.chunks.map(p => p.chunk_id)).size).toBe(r.chunks.length);
        for (const f of filler) expect(r.chunks.some(p => p.content.includes(f))).toBe(true);
    });
    it('padding never reaches the tokenizer (issue #4)', async () => {
        const padded = '| a | b |\n|---|---|\n' + Array.from({ length: 8 }, (_, i) => `| ${i} |${' '.repeat(50_000)}|`).join('\n');
        let longest = 0;
        const spy: CountTokens = ts => { for (const t of ts) longest = Math.max(longest, t.length); return count(ts); };
        const c = chunk([words(150, 'a'), padded, words(100, 'b')].join('\n\n'));
        await paragraphPass({ chunks: [c], counts: await count([embedInput(c)]), splits: 0, overBudget: 0 }, spy, SPEC);
        expect(longest).toBeLessThan(5_000);
    });
});

describe('the setting', () => {
    it('ships on; with it off, packChunks output and the identity tag are the earlier ones', async () => {
        expect(DEFAULT_SETTINGS.paragraphChunks).toBe(true);
        setParagraphChunks(false);
        expect([activePassageSpec(), chunkingProfile()]).toEqual([null, undefined]);
        const chunks = [chunk(paras(100, 100, 100).join('\n\n'))];
        expect(await packChunks(chunks, count)).toEqual(await enforceTokenBudget(chunks, count));
    });
    it('on, packChunks emits passages; the eval knob overrides the sizes', async () => {
        const chunks = [chunk(paras(100, 100, 100).join('\n\n'))];
        setParagraphChunks(true);
        expect((await packChunks(chunks, count)).chunks).toHaveLength(3);
        INDEX_EXP.paraChunks = { min: 150, max: 256, over: 192 };
        expect((await packChunks(chunks, count)).chunks).toHaveLength(2);
    });
    it('the tag names the sizes, so changing them is a rebuild for those who have it on', () => {
        setParagraphChunks(true);
        expect(chunkingProfile()).toBe('para1:96/256/192');
    });
});
