// Pure computation for the in-note match highlight: finds the query tokens and returns char-offset
// ranges for `eState.match`. No Obsidian imports, so it can be unit-tested.

// Blank out regions that DON'T render as visible body text: frontmatter, embeds, the target half of
// aliased wikilinks, code. Masked chars become spaces so the LENGTH is unchanged and offsets stay
// valid in `content`, which eState.match requires.
//
// Without this a token can match inside a hidden region, such as a link's target path. Obsidian
// can't anchor that to a visible word and slides the highlight onto unrelated text.
//
// Alias text stays matchable: Obsidian drops an alias-interior offset instead of misplacing it.
export function maskNonBodyText(content: string): string {
    const ch = content.split('');
    const blank = (start: number, end: number) => {
        for (let i = start; i < end && i < ch.length; i++) {
            if (ch[i] !== '\n') ch[i] = ' ';
        }
    };
    const fm = /^---\n[\s\S]*?\n---/.exec(content);
    if (fm) blank(0, fm[0].length);
    for (const m of content.matchAll(/!\[\[[^\]]*\]\]/g)) blank(m.index, m.index + m[0].length);
    for (const m of content.matchAll(/\[\[([^\]]*)\]\]/g)) {
        const open = m.index;
        if (open > 0 && content[open - 1] === '!') continue; // already blanked as an embed
        const inner = m[1];
        const pipe = inner.indexOf('|');
        if (pipe === -1) {
            blank(open, open + 2);                              // leading [[
            blank(open + 2 + inner.length, open + m[0].length); // trailing ]]
        } else {
            blank(open, open + 2 + pipe + 1);                   // [[target| → keep alias
            blank(open + 2 + inner.length, open + m[0].length); // trailing ]]
        }
    }
    for (const m of content.matchAll(/`[^`]*`/g)) blank(m.index, m.index + m[0].length);
    return ch.join('');
}

const escapeRegExp = (s: string): string => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

// Per-token cap, only to bound pathological repetition.
const MAX_OCCURRENCES = 32;

// Find EVERY occurrence of each query token in the chunk window, as [from,to] offsets into
// `content`. All of them, because the snippet's passage may hold a later one.
//
// `\b<tok>\w*` anchors to a word START and runs to the word end, so "of" can't match inside
// "professional" but "recommendation" catches "recommendations". Pass BM25's own `stopwords`, so
// the highlight can't drift from the ranker.
//
// The ranges feed a CodeMirror RangeSet, which silently mis-paints ranges that are out of order.
// Tokens are scanned in QUERY order, so the result must be sorted, in bounds and disjoint.
export function buildHighlightRanges(
    content: string,
    tokens: string[],
    lineStart: number,
    windowEnd: number,
    stopwords: ReadonlySet<string>,
): Array<[number, number]> {
    const masked = maskNonBodyText(content).toLowerCase();
    const raw: Array<[number, number]> = [];
    for (const tok of tokens) {
        if (tok.length < 2 || stopwords.has(tok)) continue;
        const re = new RegExp(`\\b${escapeRegExp(tok)}\\w*`, 'g');
        re.lastIndex = lineStart;
        let m: RegExpExecArray | null;
        let count = 0;
        while (count < MAX_OCCURRENCES && (m = re.exec(masked)) !== null && m.index < windowEnd) {
            raw.push([m.index, m.index + m[0].length]);
            count++;
        }
    }

    raw.sort((a, b) => a[0] - b[0]);
    const ordered: Array<[number, number]> = [];
    for (const [from, to] of raw) {
        if (from < 0 || to > content.length || from >= to) continue;
        const prev = ordered[ordered.length - 1];
        if (prev && from < prev[1]) continue;
        ordered.push([from, to]);
    }
    return ordered;
}
