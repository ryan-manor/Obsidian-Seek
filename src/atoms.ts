// Atomic-unit parser: scans markdown into ATOMS (paragraph, fence, table, callout). Fences, tables and
// callouts are never cut at a blank line; only token-budget.ts splits them, and only when oversize.
//
// Join contract: atoms.map(a => a.text).join('\n\n') keeps every non-whitespace character in order. Blank
// runs collapse to one, and a structural atom butted against prose gains a blank line.
//
// Scope:
//   - Lists are NOT atoms: loose lists split at blank lines.
//   - Any blockquote run is a callout. Lazy continuation (lines without ">") is not honored.
//   - Setext headings are not recognized; only ATX headings split.

export type AtomType = 'paragraph' | 'fence' | 'table' | 'callout';

export interface Atom {
    type: AtomType;
    // Trimmed block text. Structural atoms keep their internal newlines and
    // blank lines; paragraphs never contain a blank line.
    text: string;
}

// CommonMark fence: up to 3 leading spaces, 3+ backticks or tildes, then an
// info string (which may not contain a backtick when the fence is backticks).
const FENCE_OPEN_RE = /^ {0,3}(`{3,}|~{3,})(.*)$/;
const HEADING_RE = /^(#{1,6})\s+(.+)$/;
// GFM delimiter row. Needs at least one dash; isTableStart also requires a pipe.
const TABLE_DELIM_RE = /^ {0,3}\|?[ \t:|-]*-[ \t:|-]*\|?[ \t]*$/;
const CALLOUT_LINE_RE = /^ {0,3}>/;

interface FenceOpen {
    marker: string; // the full run of ` or ~ characters
    char: '`' | '~';
}

function fenceOpenAt(line: string): FenceOpen | null {
    const m = FENCE_OPEN_RE.exec(line);
    if (!m) return null;
    const marker = m[1];
    const char = marker[0] as '`' | '~';
    // A backtick fence's info string may not contain backticks (CommonMark);
    // such a line is inline code, not a fence open.
    if (char === '`' && m[2].includes('`')) return null;
    return { marker, char };
}

function fenceCloses(line: string, open: FenceOpen): boolean {
    const m = /^ {0,3}(`{3,}|~{3,})[ \t]*$/.exec(line);
    return m !== null && m[1][0] === open.char && m[1].length >= open.marker.length;
}

function isTableStart(line: string, next: string | undefined): boolean {
    if (next === undefined) return false;
    if (!line.includes('|') || line.trim().length === 0) return false;
    return TABLE_DELIM_RE.test(next) && next.includes('|');
}

// Parse section content into atoms. Heading lines are tolerated as prose.
export function parseAtoms(text: string): Atom[] {
    const lines = text.split('\n');
    const atoms: Atom[] = [];
    let para: string[] = [];

    const flushPara = () => {
        const t = para.join('\n').trim();
        if (t) atoms.push({ type: 'paragraph', text: t });
        para = [];
    };

    let i = 0;
    while (i < lines.length) {
        const line = lines[i];

        if (line.trim().length === 0) {
            flushPara();
            i++;
            continue;
        }

        const open = fenceOpenAt(line);
        if (open) {
            flushPara();
            let j = i + 1;
            while (j < lines.length && !fenceCloses(lines[j], open)) j++;
            // An unterminated fence runs to the end of input (CommonMark).
            const end = j < lines.length ? j + 1 : lines.length;
            atoms.push({ type: 'fence', text: lines.slice(i, end).join('\n').trim() });
            i = end;
            continue;
        }

        if (CALLOUT_LINE_RE.test(line)) {
            flushPara();
            let j = i;
            while (j < lines.length && CALLOUT_LINE_RE.test(lines[j])) j++;
            atoms.push({ type: 'callout', text: lines.slice(i, j).join('\n').trim() });
            i = j;
            continue;
        }

        if (isTableStart(line, lines[i + 1])) {
            flushPara();
            let j = i + 2; // header + delimiter consumed
            while (j < lines.length && lines[j].trim().length > 0 && lines[j].includes('|')) j++;
            atoms.push({ type: 'table', text: lines.slice(i, j).join('\n').trim() });
            i = j;
            continue;
        }

        para.push(line);
        i++;
    }
    flushPara();
    return atoms;
}

// Fence-aware ATX heading scan, the chunker's section splitter: a "# comment" line inside fenced code is
// not a heading.
export function scanHeadings(
    lines: string[],
): Array<{ lineNum: number; level: number; text: string }> {
    const headings: Array<{ lineNum: number; level: number; text: string }> = [];
    let fence: FenceOpen | null = null;
    for (let i = 0; i < lines.length; i++) {
        const line = lines[i];
        if (fence) {
            if (fenceCloses(line, fence)) fence = null;
            continue;
        }
        const open = fenceOpenAt(line);
        if (open) {
            fence = open;
            continue;
        }
        const m = HEADING_RE.exec(line);
        if (m) headings.push({ lineNum: i, level: m[1].length, text: m[2].trim() });
    }
    return headings;
}
