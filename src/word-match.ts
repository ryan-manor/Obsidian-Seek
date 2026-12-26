// Finds query words in note text: from the start of a word to its end, so "of" can't match inside
// "professional" but "recommendation" catches "recommendations". `\b` and `\w` only know ASCII, so
// they never match at the start of "über" or a Cyrillic word.
//
// The start of a word is checked in code. A regex lookbehind would do it, but iOS before 16.4 has
// none, and Obsidian's plugin review rejects any string that contains one.

const WORD = '[\\p{L}\\p{M}\\p{N}_]';
const ENDS_IN_WORD = new RegExp(`${WORD}$`, 'u');
const REST_OF_WORD = new RegExp(`${WORD}*`, 'uy');
// Scripts written without spaces: a word can start and end anywhere.
const UNSPACED_START = /^[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Thai}\p{Script=Lao}\p{Script=Khmer}\p{Script=Myanmar}]/u;

const escapeRegExp = (s: string): string => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

// Matches the alternatives anywhere, even inside a word. Search with `nextWord`, not `exec`.
export function wordPattern(alternatives: string[]): RegExp {
    return new RegExp('(?:' + alternatives.map(escapeRegExp).join('|') + ')', 'gu');
}

// The next whole word from `re.lastIndex`, as [from, to), or null. Moves `lastIndex` past it.
export function nextWord(re: RegExp, text: string): [number, number] | null {
    let m: RegExpExecArray | null;
    while ((m = re.exec(text)) !== null) {
        const from = m.index;
        if (UNSPACED_START.test(m[0])) return [from, re.lastIndex];
        // Two units back, to hold a whole surrogate pair.
        if (!ENDS_IN_WORD.test(text.slice(Math.max(0, from - 2), from))) {
            REST_OF_WORD.lastIndex = re.lastIndex;
            re.lastIndex += REST_OF_WORD.exec(text)?.[0].length ?? 0;
            return [from, re.lastIndex];
        }
        re.lastIndex = from + ((text.codePointAt(from) ?? 0) > 0xffff ? 2 : 1);
    }
    return null;
}
