// Link insertion for the search modal and the seek:insert-link CLI.

import { MarkdownView } from 'obsidian';
import type { App, EditorPosition, TFile } from 'obsidian';

export interface BuildNoteLinkOpts {
    subpath?: string;
    alias?: string;
    // Note the link goes into; decides the path style. Default: the active file.
    sourcePath?: string;
}

export interface InsertLinkInEditorOpts {
    // Insert here instead of into the active view.
    view?: MarkdownView | null;
    from?: EditorPosition;
    to?: EditorPosition;
}

// The search text is deliberately never used as an alias: that would teach that sentence-shaped
// queries are good queries. Only the CLI's explicit `alias=` param sets one.
export function resolveInsertLinkAlias(explicitAlias?: string | null): string | undefined {
    const a = explicitAlias?.trim();
    return a || undefined;
}

export function headingSubpath(headingPath: string[] | undefined | null): string | undefined {
    if (!headingPath?.length) return undefined;
    const last = headingPath[headingPath.length - 1]?.trim();
    if (!last) return undefined;
    return `#${last}`;
}

// A title-nav result (the query names the note) links the bare note, any other the section its
// row shows. Pass only the title-nav verdict, not the full open decision: the rest of that
// (open-position.ts) is about scrolling.
//
// A lone heading equal to the note's title is its "# Title" line, so [[Note#Note]] becomes
// [[Note]]. In a nested path the last segment stays even when it matches the title.
export function resolveInsertLinkSubpath(
    headingPath: string[] | undefined | null,
    titleNavOpen: boolean,
    noteBasename: string,
): string {
    if (titleNavOpen) return '';
    if (
        headingPath?.length === 1 &&
        headingPath[0].trim().toLowerCase() === noteBasename.trim().toLowerCase()
    ) return '';
    return headingSubpath(headingPath) ?? '';
}

function noteBasename(file: TFile): string {
    const base = file.path.split('/').pop() ?? file.path;
    return base.replace(/\.md$/i, '');
}

export function buildNoteLink(app: App, file: TFile, opts?: BuildNoteLinkOpts): string {
    const sourcePath = opts?.sourcePath ?? app.workspace.getActiveFile()?.path;
    const subpath = opts?.subpath ?? '';
    const alias = opts?.alias;

    if (sourcePath !== undefined) {
        return app.fileManager.generateMarkdownLink(
            file,
            sourcePath,
            subpath,
            alias ?? '',
        );
    }

    const base = noteBasename(file);
    const pathPart = subpath ? `${base}${subpath}` : base;
    if (alias) return `[[${pathPart}|${alias}]]`;
    return `[[${pathPart}]]`;
}

// The note the user was in when they opened search. Focus in a sidebar pane (properties,
// backlinks) makes that pane the active leaf, so fall back to the last-used leaf outside the
// sidebars (main area or a popout window), at its last cursor position. Null when that leaf
// is not a note: a link must not land in some other note behind it.
export function insertAnchor(app: App): MarkdownView | null {
    const active = app.workspace.getActiveViewOfType(MarkdownView);
    if (active) return active;
    const view = app.workspace.getMostRecentLeaf()?.view;
    return view instanceof MarkdownView ? view : null;
}

export function insertLinkInEditor(
    app: App,
    link: string,
    opts?: InsertLinkInEditorOpts,
): { ok: true } | { ok: false; reason: string } {
    const view = opts?.view ?? app.workspace.getActiveViewOfType(MarkdownView);
    // A given view can be closed while search is open. The modal checks for a moved one.
    if (opts?.view && !app.workspace.getLeavesOfType('markdown').some((l) => l.view === opts.view)) {
        return { ok: false, reason: 'the note was closed' };
    }
    if (!view?.editor) return { ok: false, reason: 'no active editor' };

    const editor = view.editor;
    if (opts?.from && opts?.to) {
        editor.replaceRange(link, opts.from, opts.to);
        const end = editor.offsetToPos(editor.posToOffset(opts.from) + link.length);
        editor.setCursor(end);
        return { ok: true };
    }

    const cursor = editor.getCursor();
    editor.replaceRange(link, cursor, cursor);
    const end = editor.offsetToPos(editor.posToOffset(cursor) + link.length);
    editor.setCursor(end);
    return { ok: true };
}

export function isInsertableMarkdownFile(file: TFile | null): file is TFile {
    return file != null && file.extension === 'md';
}
