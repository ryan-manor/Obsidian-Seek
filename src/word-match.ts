// Regex sources for finding query words in note text: from the start of a word to its end, so "of" can't
// match inside "professional" but "recommendation" catches "recommendations". `\b` and `\w` only know
// ASCII, so they never match at the start of "über" or a Cyrillic word. Use with the 'u' flag.

const WORD = '[\\p{L}\\p{M}\\p{N}_]';
// Scripts written without spaces: a word can start and end anywhere.
const UNSPACED_START = /^[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Thai}\p{Script=Lao}\p{Script=Khmer}\p{Script=Myanmar}]/u;

// WebKit before iOS 16.4 has no lookbehind, and a literal one would stop the whole plugin loading.
const LOOKBEHIND = ((): boolean => {
    try { new RegExp('(?<!a)b', 'u'); return true; } catch { return false; }
})();

const escapeRegExp = (s: string): string => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

// `lookbehind` is a parameter for the tests only.
export function wordSource(alternatives: string[], lookbehind = LOOKBEHIND): string {
    return '(?:' + alternatives.map((a) => {
        const lit = escapeRegExp(a);
        if (UNSPACED_START.test(a)) return lit;
        // The fallback is exact for ASCII. For others it can also match after another non-ASCII letter.
        const start = lookbehind ? `(?<!${WORD})` : /^\w/.test(a) ? '\\b' : '\\B';
        return `${start}${lit}${WORD}*`;
    }).join('|') + ')';
}
