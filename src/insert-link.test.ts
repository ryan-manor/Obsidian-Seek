import { describe, expect, it } from 'vitest';
import { MarkdownView } from 'obsidian';
import type { App, TFile } from 'obsidian';
import {
    buildNoteLink,
    headingSubpath,
    insertAnchor,
    insertLinkInEditor,
    resolveInsertLinkAlias,
    resolveInsertLinkSubpath,
} from './insert-link';

describe('headingSubpath', () => {
    it('returns undefined for empty paths', () => {
        expect(headingSubpath([])).toBeUndefined();
        expect(headingSubpath(null)).toBeUndefined();
        expect(headingSubpath(undefined)).toBeUndefined();
    });

    it('uses the last heading segment', () => {
        expect(headingSubpath(['Agenda', 'Intern pgm'])).toBe('#Intern pgm');
        expect(headingSubpath(['Only'])).toBe('#Only');
    });
});

describe('resolveInsertLinkSubpath', () => {
    const sectionPath = ['Agenda', 'Intern pgm'];
    const base = 'Weekly Sync';

    it('links the matched section for a normal chunk-jump result', () => {
        expect(resolveInsertLinkSubpath(sectionPath, false, base)).toBe('#Intern pgm');
    });

    it('links the bare note for a title-nav result, even with a section hit', () => {
        expect(resolveInsertLinkSubpath(sectionPath, true, base)).toBe('');
    });

    it('links the bare note when the result has no heading', () => {
        expect(resolveInsertLinkSubpath([], false, base)).toBe('');
        expect(resolveInsertLinkSubpath(null, false, base)).toBe('');
    });

    it('drops a lone heading that duplicates the note title (case-insensitive)', () => {
        expect(resolveInsertLinkSubpath(['Weekly Sync'], false, base)).toBe('');
        expect(resolveInsertLinkSubpath(['weekly sync'], false, base)).toBe('');
        expect(resolveInsertLinkSubpath([' Weekly Sync '], false, base)).toBe('');
    });

    it('keeps a lone heading that differs from the note title', () => {
        expect(resolveInsertLinkSubpath(['Agenda'], false, base)).toBe('#Agenda');
    });

    it('keeps a nested last segment even when it matches the note title', () => {
        expect(resolveInsertLinkSubpath(['Intro', 'Weekly Sync'], false, base)).toBe('#Weekly Sync');
    });
});

describe('resolveInsertLinkAlias', () => {
    it('returns trimmed explicit alias for CLI', () => {
        expect(resolveInsertLinkAlias('  cli alias  ')).toBe('cli alias');
    });

    it('returns undefined when no explicit alias', () => {
        expect(resolveInsertLinkAlias(undefined)).toBeUndefined();
        expect(resolveInsertLinkAlias('')).toBeUndefined();
        expect(resolveInsertLinkAlias('   ')).toBeUndefined();
    });
});

describe('buildNoteLink', () => {
    const file = { path: 'folder/Note Title.md', extension: 'md' } as TFile;

    it('uses generateMarkdownLink when active file exists', () => {
        const app = {
            workspace: { getActiveFile: () => ({ path: 'Daily.md' }) },
            fileManager: {
                generateMarkdownLink: (
                    f: TFile,
                    source: string,
                    subpath: string,
                    alias: string,
                ) => `LINK:${f.path}:${source}:${subpath}:${alias}`,
            },
        } as unknown as App;

        expect(buildNoteLink(app, file, { subpath: '#Sec', alias: 'alias' }))
            .toBe('LINK:folder/Note Title.md:Daily.md:#Sec:alias');
    });

    it('falls back to wikilink syntax without active file', () => {
        const app = {
            workspace: { getActiveFile: () => null },
            fileManager: { generateMarkdownLink: () => 'unused' },
        } as unknown as App;

        expect(buildNoteLink(app, file)).toBe('[[Note Title]]');
        expect(buildNoteLink(app, file, { subpath: '#H', alias: 'test' }))
            .toBe('[[Note Title#H|test]]');
    });
});

describe('insertAnchor', () => {
    const note = Object.create(MarkdownView.prototype) as MarkdownView;
    const app = (active: unknown, recent: unknown): App => ({
        workspace: { getActiveViewOfType: () => active, getMostRecentLeaf: (r: unknown) => (r === undefined && recent ? { view: recent } : null) },
    }) as unknown as App;

    it('is the active note', () => {
        expect(insertAnchor(app(note, null))).toBe(note);
    });
    it('is the last-used note outside the sidebars when a sidebar pane has focus (GH #93)', () => {
        expect(insertAnchor(app(null, note))).toBe(note);
    });
    it('is null when that leaf is not a note, or there is none', () => {
        expect(insertAnchor(app(null, { type: 'graph' }))).toBeNull();
        expect(insertAnchor(app(null, null))).toBeNull();
    });
});

describe('insertLinkInEditor', () => {
    const editor = () => {
        const calls: string[] = [];
        return { calls, getCursor: () => ({ line: 0, ch: 0 }), replaceRange: (t: string) => { calls.push(t); }, posToOffset: () => 0, offsetToPos: () => ({ line: 0, ch: 0 }), setCursor: () => {} };
    };
    it('writes to the given view, not whatever is active now', () => {
        const given = editor(), active = editor();
        const view = { editor: given } as unknown as MarkdownView;
        let leaves = [{ view }];
        const app = { workspace: { getActiveViewOfType: () => ({ editor: active }), getLeavesOfType: () => leaves } } as unknown as App;
        expect(insertLinkInEditor(app, '[[A]]', { view })).toEqual({ ok: true });
        expect([given.calls, active.calls]).toEqual([['[[A]]'], []]);
        leaves = [];   // closed while search was open
        expect(insertLinkInEditor(app, '[[A]]', { view }).ok).toBe(false);
        expect([given.calls.length, active.calls.length]).toEqual([1, 0]);
    });
    it('without a view (the CLI) it needs an active note', () => {
        const app = { workspace: { getActiveViewOfType: () => null } } as unknown as App;
        expect(insertLinkInEditor(app, '[[A]]')).toEqual({ ok: false, reason: 'no active editor' });
    });
});
