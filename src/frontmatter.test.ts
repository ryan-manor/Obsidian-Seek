import { afterEach, describe, it, expect } from 'vitest';
import { MarkdownChunker, frontmatterOutdated, goForwardDenseParts } from './chunker';
import { extractPropertiesText } from './bm25';
import { recencyDate } from './fusion';
import { shouldIndexPath } from './search';
import { Scenario } from './test-harness/scenario';
import { parseYaml } from 'obsidian';

const BODY = 'Body text long enough to be a chunk of its own, about nothing special at all here.\n';
const note = (fm: string): string => `---\n${fm}\n---\n${BODY}`;
const chunk = (fm: string) => new MarkdownChunker().chunkContent(note(fm), 'a.md')[0];
const props = (fm: string) => chunk(fm).metadata.properties;

describe('frontmatter shapes', () => {
    it('reads names with spaces and non-ASCII letters', () => {
        expect(props('Date created: 2026-05-19\nÉtat: brouillon\n状態: 下書き\n"quoted key": x'))
            .toEqual({ 'Date created': '2026-05-19', 'État': 'brouillon', '状態': '下書き', 'quoted key': 'x' });
    });

    it('reads unindented lists, for tags and aliases too', () => {
        const m = chunk('tags:\n- recipe\n- dinner\naliases:\n- Mum\nauthor:\n- Ana').metadata;
        expect(m.tags).toEqual(['recipe', 'dinner']);
        expect(m.aliases).toEqual(['Mum']);
        expect(m.properties).toEqual({ author: ['Ana'] });
    });

    it('reads multi-line values', () => {
        expect(props('summary: >\n  Long folded\n  text\nplain: one\n  two\nlist: [a,\n  b]'))
            .toEqual({ summary: 'Long folded text', plain: 'one two', list: ['a', 'b'] });
    });

    it('reads quoted commas, comments and CRLF files', () => {
        expect(props('authors: ["Smith, John", "Doe, J"]\nstatus: open # for now')).toEqual({ authors: ['Smith, John', 'Doe, J'], status: 'open' });
        const crlf = new MarkdownChunker().chunkContent(note('status: open\ntags:\n  - a').replace(/\n/g, '\r\n'), 'a.md')[0];
        expect([crlf.metadata.properties, crlf.metadata.tags]).toEqual([{ status: 'open' }, ['a']]);
    });

    it('reads a note that ends at the closing fence', () => {
        const at = (s: string) => new MarkdownChunker().chunkContent(s, 'Person.md');
        const [bare, newline] = ['---\nstatus: open\ntags: [a]\n---', '---\nstatus: open\ntags: [a]\n---\n'].map(at);
        expect(bare).toHaveLength(1);
        expect([bare[0].metadata.properties, bare[0].metadata.tags]).toEqual([{ status: 'open' }, ['a']]);
        expect(bare[0].content).not.toContain('status');
        expect(bare[0].chunk_id).toBe(newline[0].chunk_id);
    });

    it('reads nothing from invalid YAML, as Obsidian does, and still indexes the body', () => {
        const c = chunk('status: open\nname: Foo: bar');
        expect(c.metadata.properties).toEqual({});
        expect(c.content).toContain('Body text');
    });

    it('ignores nested maps, empty values and comments', () => {
        const c = chunk('nested:\n  a: b\nempty:\n# note\nmy key:\nstatus: open');
        expect(c.metadata.properties).toEqual({ status: 'open' });
        expect(c.denseSuffix).toBe('open');
        expect(goForwardDenseParts(c).suffix).toBe('status: open');
    });

    it('reads Created like created', () => {
        expect(chunk('Created: 2026-05-19').metadata.created).toBe('2026-05-19');
        expect(recencyDate({ metadata: { properties: { Published: '2026-05-19' } } }, 'created', 'published')).toBe('2026-05-19');
    });
});

describe('no vault-specific skips', () => {
    it('indexes text in version, completed, protected and dateLink', () => {
        const c = chunk('version: Ventura beta\ncompleted: partially\nprotected: attorney client\ndateLink: Thanksgiving');
        for (const w of ['Ventura', 'partially', 'attorney', 'Thanksgiving']) {
            expect(extractPropertiesText(c)).toContain(w);
            expect(goForwardDenseParts(c).suffix).toContain(w);
        }
    });

    it('still drops their bare numbers, dates and booleans', () => {
        const c = chunk('version: 3\ncompleted: true\ncompletedDate: 2026-05-19\ncoordinates: 37.77, -122.41\ndateLink: "[[2026-05-19]]"');
        expect(extractPropertiesText(c)).toBe('');
        expect(goForwardDenseParts(c).suffix).toBe('');
    });

    it('indexes notes whose names start like old Seek files, but not the report', () => {
        const app = { metadataCache: { isUserIgnored: () => false } } as never;
        const ok = (p: string) => shouldIndexPath(app, { honorIgnoredFolders: true } as never, p);
        expect(['spike-initiative.md', 'spike-report.md', 'seek-initial thoughts.md'].map(ok)).toEqual([true, true, true]);
        expect(ok('seek-report.md')).toBe(false);
    });
});

describe('re-queue after the update', () => {
    let s: Scenario;
    afterEach(async () => { await s.teardown(); });

    // The harness app has no frontmatter cache and no local storage.
    async function boot(notes: Record<string, string>) {
        s = new Scenario();
        await s.boot();
        for (const [p, b] of Object.entries(notes)) s.vault.write(p, b, 1000);
        await s.coldStart();
        const kv = new Map<string, unknown>();
        const app = (s.orch as unknown as { app: Record<string, unknown> }).app;
        app.loadLocalStorage = (k: string) => kv.get(k) ?? null;
        app.saveLocalStorage = (k: string, v: unknown) => { kv.set(k, v); };
        let ready = true;
        app.metadataCache = {
            isUserIgnored: () => false,
            getFileCache: (f: { path: string }) => {
                if (!ready) return null;
                const m = /^---\n([\s\S]*?)\n---/.exec(notes[f.path]);
                return m ? { frontmatter: parseYaml(m[1]) as Record<string, unknown> } : {};
            },
        };
        return { setReady: (r: boolean) => { ready = r; } };
    }

    // Make a stored row look as the old parser left it.
    async function forget(path: string, key: string): Promise<void> {
        const rec = (await s.store.getFileRecord(path))!;
        const metas = [...(await s.store.getChunkMetasByIds(rec.chunk_ids)).values()];
        for (const m of metas) delete m.metadata.properties[key];
        await s.store.putChunkMetas(metas);
    }

    const NOTES = {
        'old.md': note('my key: hello'),
        'fine.md': note('status: open\ntags:\n  - a\ncreated: 2026-05-19\ncompleted: true'),
        'bare.md': BODY,
    };

    it('marks only the affected note, once, and the next pass repairs it', async () => {
        await boot(NOTES);
        await forget('old.md', 'my key');
        expect(await s.orch.requeueOutdatedFrontmatter()).toBe(1);
        expect((await s.orch.computeDelta()).dirty).toEqual(['old.md']);
        expect(await s.orch.requeueOutdatedFrontmatter()).toBe(0);
        await s.reconcile();
        expect((await s.orch.computeDelta()).dirty).toEqual([]);
        const rec = (await s.store.getFileRecord('old.md'))!;
        expect([...(await s.store.getChunkMetasByIds(rec.chunk_ids)).values()][0].metadata.properties).toEqual({ 'my key': 'hello' });
    });

    it('leaves uncached notes alone and checks again on the next load', async () => {
        const { setReady } = await boot(NOTES);
        await forget('old.md', 'my key');
        setReady(false);
        expect(await s.orch.requeueOutdatedFrontmatter()).toBe(0);
        expect((await s.orch.computeDelta()).dirty).toEqual([]);
        setReady(true);
        expect(await s.orch.requeueOutdatedFrontmatter()).toBe(1);
    });
});

describe('frontmatterOutdated', () => {
    const FULL = 'status: open\ntags: [a]\naliases: [Mum]\ncreated: 2026-05-19\nversion: beta\nnested:\n  x: y\nempty:';
    const fm = parseYaml(FULL) as Record<string, unknown>;

    it('is false for a row this build wrote, whatever inline tags it has', () => {
        const c = new MarkdownChunker().chunkContent(note(FULL) + '#inline', 'dir/a.md')[0];
        expect(c.metadata.tags).toEqual(['a', 'inline']);
        expect(frontmatterOutdated({ ...fm, position: { start: 0 } }, c)).toBe(false);
    });

    it('is true when any derived field differs', () => {
        const c = chunk(FULL);
        const row = (m: object) => ({ ...c, metadata: { ...c.metadata, ...m } });
        expect(frontmatterOutdated(fm, row({ tags: [] }))).toBe(true);
        expect(frontmatterOutdated(fm, row({ aliases: [] }))).toBe(true);
        expect(frontmatterOutdated(fm, row({ created: null }))).toBe(true);
        expect(frontmatterOutdated(fm, row({ properties: {} }))).toBe(true);
        // What an older build stored while `version` was skipped.
        expect(frontmatterOutdated(fm, { ...c, denseSuffix: 'open' })).toBe(true);
    });
});
