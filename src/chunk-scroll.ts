// Land a result-open on its chunk's FIRST line, near the top of the viewport. Don't scroll the
// whole chunk span into view: for a chunk taller than the viewport CodeMirror centres its MIDPOINT,
// and the heading lands above the fold.
//
// Obsidian's Editor API offers only "nearest" or "center", so top alignment uses the CodeMirror 6
// EditorView behind `editor.cm` (untyped). Its static scrollIntoView is reached via
// `cm.constructor`, which avoids a CodeMirror dependency. If either is missing we centre the start
// line.

export const CHUNK_SCROLL_MARGIN_PX = 48;

interface Pos { line: number; ch: number }

export interface ScrollableEditor {
    setCursor(pos: Pos): void;
    posToOffset(pos: Pos): number;
    scrollIntoView(range: { from: Pos; to: Pos }, center?: boolean): void;
    cm?: unknown;
}

type ScrollEffectFactory = (pos: number, opts: { y: 'start'; yMargin: number }) => unknown;

function cmTopScroller(cm: unknown): ((pos: number, margin: number) => void) | null {
    if (!cm || typeof cm !== 'object') return null;
    const view = cm as { dispatch?: unknown; constructor?: { scrollIntoView?: unknown } };
    const factory = view.constructor?.scrollIntoView;
    if (typeof view.dispatch !== 'function' || typeof factory !== 'function') return null;
    const dispatch = view.dispatch.bind(cm) as (spec: { effects: unknown }) => void;
    return (pos, margin) => dispatch({ effects: (factory as ScrollEffectFactory)(pos, { y: 'start', yMargin: margin }) });
}

// `startLine` is the chunk's 1-based raw-file line, frontmatter included.
export function scrollEditorToLine(editor: ScrollableEditor, startLine: number, marginPx = CHUNK_SCROLL_MARGIN_PX): void {
    const target: Pos = { line: Math.max(0, startLine - 1), ch: 0 };
    editor.setCursor(target);
    const scrollTop = cmTopScroller(editor.cm);
    if (scrollTop) {
        scrollTop(editor.posToOffset(target), marginPx);
        return;
    }
    editor.scrollIntoView({ from: target, to: target }, true);
}

// Obsidian restores a file's last scroll position on open, so the top must be set explicitly.
export function scrollEditorToTop(editor: ScrollableEditor): void {
    const top: Pos = { line: 0, ch: 0 };
    editor.setCursor(top);
    editor.scrollIntoView({ from: top, to: top }, true);
}

// Land an opened result per its open-position verdict (open-position.ts).
export function landEditorForOpen(editor: ScrollableEditor, openAt: 'top' | 'chunk', startLine: number): void {
    if (openAt === 'top') scrollEditorToTop(editor);
    else if (startLine > 0) scrollEditorToLine(editor, startLine);
}
