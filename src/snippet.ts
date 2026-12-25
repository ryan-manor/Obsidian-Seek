// Pure snippet sanitation. No Obsidian imports, so it can be unit-tested.

// A line of a GFM pipe table. Content rows must have outer pipes, so prose with a stray pipe ("A |
// B") isn't taken for a table.
const TABLE_ROW_RE = /^\s*\|.*\|\s*$/;
const TABLE_DELIM_RE = /^\s*\|?\s*:?-{1,}:?\s*(\|\s*:?-{1,}:?\s*)+\|?\s*$/;

// Strip what markdown rendering would expand into a full-height block: $$display math$$, embeds
// (`![[file]]`, `![alt](url)`), pipe tables and code-fence markers. Links, inline `$math$` and
// inline formatting stay. The CSS row-height ceiling is the backstop.
//
// Only the FENCE LINES of a code block go, not the code. A fenced block renders with Obsidian's
// absolutely positioned "copy" button, which the row's overflow clip does not hide, so the row
// would show a lone copy icon.
//
// A chunk that is ENTIRELY a table or formula would strip to nothing, so it falls back to a
// flattened one-line version of that content.
export function sanitizeSnippet(md: string): string {
    const mathBlocks: string[] = [];
    const noEmbeds = md
        .replace(/\$\$[\s\S]*?\$\$/g, (block) => {
            mathBlocks.push(block.slice(2, -2).trim());
            return '';
        })
        .replace(/!\[\[[^\]]*?\]\]/g, '')
        .replace(/!\[[^\]]*?\]\([^)]*?\)/g, '');

    const tableRows: string[] = [];
    const noTables = noEmbeds
        .split('\n')
        .filter(line => {
            if (TABLE_DELIM_RE.test(line)) return false;
            if (TABLE_ROW_RE.test(line)) {
                tableRows.push(line);
                return false;
            }
            return true;
        })
        .join('\n');

    const noFences = noTables.replace(/^\s*(?:```|~~~).*$/gm, '');

    const result = noFences.replace(/\n{3,}/g, '\n\n').trim();
    if (result) return result;

    const fallbackParts: string[] = [];
    if (tableRows.length) {
        const flatCells = tableRows
            .map(row => row.trim().replace(/^\|/, '').replace(/\|$/, ''))
            .map(row => row.split('|').map(cell => cell.trim()).filter(Boolean).join(' · '))
            .filter(Boolean);
        if (flatCells.length) fallbackParts.push(flatCells.join('  |  '));
    }
    if (mathBlocks.length) {
        const flatMath = mathBlocks
            .map(block => block.replace(/\s+/g, ' ').trim())
            .filter(Boolean)
            .join('  ');
        if (flatMath) fallbackParts.push(flatMath);
    }

    return fallbackParts.join('  —  ');
}
