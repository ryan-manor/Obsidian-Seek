// What an Obsidian tag looks like, shared by the query side (query-parser INLINE_FILTER_RE) and the
// doc side (extractInlineTags). If the two drift, a suggested tag filter excludes the very notes it
// came from.

import { parseAtoms } from './atoms';

// One character allowed in a tag or property key. Like Obsidian's grammar
// (https://obsidian.md/help/tags) it is defined by exclusion, so every script and emoji binds.
// Excluded: whitespace, the Unicode General and Supplemental Punctuation blocks, the ASCII
// punctuation that ends a tag, and `/`, which is matched BETWEEN segments. `-` and `_` are kept.
// Purely numeric tags (#1984) are not tags in Obsidian. The query side accepts them harmlessly, but
// the DOC side must reject them (extractInlineTags), or it would manufacture the tag.
export const TAG_CH = "[^\\s!-,./:-@\\[-\\^`{-~\\u2000-\\u206F\\u2E00-\\u2E7F]";
export const TAG_RUN = `${TAG_CH}+(?:/${TAG_CH}+)*`; // hierarchical: parent/child/...

// A tag site: `#` after start-of-line or whitespace, so `foo#bar` and URL fragments don't count.
// Alternation, not a lookbehind, which crashes iOS before 16.4.
const INLINE_TAG_RE = new RegExp(`(?:^|\\s)#(${TAG_RUN})`, 'gmu');
// Cheap pre-check, so notes without a candidate site skip parseAtoms. Non-global, so .test carries
// no lastIndex state. May over-match (fences, comments); the strip then discards those.
const INLINE_TAG_PROBE = new RegExp(`(?:^|\\s)#${TAG_CH}`, 'mu');

// Obsidian does not index tags inside comments.
const OBSIDIAN_COMMENT_RE = /%%[\s\S]*?%%/g;
// An UNCLOSED `%%` comments out the rest of the note. Runs after the paired strip.
const UNCLOSED_COMMENT_RE = /%%[\s\S]*$/;
// Inline code is not a tag site (`#include`, `#fff`).
const INLINE_CODE_RE = /`[^`\n]*`/g;
// Replaces stripped spans. Must be neither whitespace, which would manufacture a tag boundary
// (`x\`y\`#z`), nor a TAG_CH, which would extend an adjacent tag.
const STRIP_PLACEHOLDER = '.';

// Inline `#tags` in body text (frontmatter already stripped), as Obsidian's metadataCache finds
// them. Returned without the `#`, in the author's casing, deduped case-insensitively with the first
// winning.
// Heading lines need no special case: `# Title` has whitespace after the hash, and `##x`'s second
// `#` is excluded punctuation.
export function extractInlineTags(body: string): string[] {
    if (!INLINE_TAG_PROBE.test(body)) return [];
    const prose = parseAtoms(body)
        .filter(a => a.type !== 'fence')
        .map(a => a.text)
        .join('\n')
        .replace(OBSIDIAN_COMMENT_RE, STRIP_PLACEHOLDER)
        .replace(UNCLOSED_COMMENT_RE, '')
        .replace(INLINE_CODE_RE, STRIP_PLACEHOLDER);
    const out: string[] = [];
    const seen = new Set<string>();
    for (const m of prose.matchAll(INLINE_TAG_RE)) {
        const tag = m[1];
        // Obsidian forbids tags with no non-numeric character (#1984, #2026/06).
        if (!/[^0-9/]/u.test(tag)) continue;
        const key = tag.toLowerCase();
        if (!seen.has(key)) {
            seen.add(key);
            out.push(tag);
        }
    }
    return out;
}
