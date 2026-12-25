// Text hygiene for the dense channel. A subword embedder spends pooling mass on URL, embed and HTML junk,
// which dilutes a thin note, so markdown links and embeds collapse to the text a reader sees and URL/HTML
// noise is stripped.
//
// The chunker applies this at the source, to section bodies and headings, so chunk_id and both channels
// see the same cleaned text. Don't move it to embedInput: the embedded text could then change under an
// unchanged chunk_id.
//
// Wikilinks follow Obsidian's rendered display ([[t|alias]] -> alias), deliberately NOT toDisplayForm's
// basename rule: body text is prose, while a property value is an entity reference whose canonical key
// is the basename.

import { parseAtoms } from './atoms';

// Extensions whose embeds carry no readable text, so the whole embed drops to ''. The single definition:
// chunker.ts's suffix gate imports it.
export const ASSET_EXT_RE = /\.(?:png|jpe?g|gif|webp|svg|bmp|tiff?|pdf|mp4|mov|webm|mkv|mp3|m4a|wav|zip)$/i;

// Order is load-bearing (see cleanDenseText): each EMBED form is collapsed
// before its non-embed counterpart so the leading `!` can't be orphaned, and
// markdown image before markdown link for the same reason.
const EMBED_WIKI_RE = /!\[\[([^\]]+?)\]\]/g;       // ![[target|disp]] / ![[t#sec]] / ![[img.png]]
const MD_IMAGE_RE   = /!\[([^\]]*?)\]\(([^)]*?)\)/g; // ![alt](url) -> alt
const WIKILINK_RE   = /\[\[([^\]]+?)\]\]/g;        // [[t|alias]] / [[t#sec]] / [[t]]
const MD_LINK_RE    = /\[([^\]]*?)\]\(([^)]*?)\)/g;// [text](url) -> text
const HTML_TAG_RE   = /<\/?[a-z][^>]*>/gi;         // <b> </b> <img …> -> ' '
const THEMATIC_RE   = /^[ \t]*([-*_])(?:[ \t]*\1){2,}[ \t]*$/gm; // --- *** ___ rule
const BARE_URL_RE   = /\bhttps?:\/\/[^\s)<>\]]+/gi;// a standalone URL run
const AUTOLINK_RE   = /<(https?:\/\/[^>\s]+)>/gi;  // <https://…> — HTML_TAG_RE would eat it

// ![[...]] embed to the text a reader sees: the alias, else the target basename without heading/block ref,
// else '' for an image or asset.
function embedDisplay(inner: string): string {
    const bar = inner.indexOf('|');
    if (bar !== -1) return inner.slice(bar + 1).trim();   // ![[note|disp]] -> disp
    const target = inner.split(/[#^]/, 1)[0].trim();
    if (ASSET_EXT_RE.test(target)) return '';             // ![[image.png]] -> ''
    const segs = target.split('/');
    return (segs[segs.length - 1] ?? '').trim();          // ![[Some Note]] -> Some Note
}

// [[...]] link to its display text: the alias, else the target basename. Case is preserved.
function wikiDisplay(inner: string): string {
    const bar = inner.indexOf('|');
    if (bar !== -1) return inner.slice(bar + 1).trim();   // [[t|alias]] -> alias
    const target = inner.split(/[#^]/, 1)[0];             // drop #heading / ^block
    const segs = target.split('/');
    return (segs[segs.length - 1] ?? '').trim();          // basename
}

// A bare URL to its readable words: drops the scheme, www., the final TLD label, query and fragment. Path
// words stay, because place names often appear only there (".../E+5th+St+Garage").
function cleanUrl(url: string): string {
    let s = url.replace(/^https?:\/\//i, '').replace(/^www\./i, '');
    s = s.split(/[?#]/, 1)[0];                            // drop query + fragment
    const slash = s.indexOf('/');
    let host = slash === -1 ? s : s.slice(0, slash);
    const path = slash === -1 ? '' : s.slice(slash + 1);
    host = host.replace(/\.[a-z]{2,24}$/i, '');           // drop the final TLD label
    return `${host} ${path}`.replace(/[^\p{L}\p{N}]+/gu, ' ').trim();
}

// One run of markdown to plain prose. NOT fence-aware: use cleanDenseBody for body text.
export function cleanDenseText(md: string): string {
    if (!md) return md;
    return md
        .replace(EMBED_WIKI_RE, (_m, inner: string) => embedDisplay(inner))
        .replace(MD_IMAGE_RE,   (_m, alt: string) => alt.trim())
        .replace(WIKILINK_RE,   (_m, inner: string) => wikiDisplay(inner))
        .replace(MD_LINK_RE,    (_m, text: string) => text.trim())
        .replace(HTML_TAG_RE,   ' ')
        .replace(BARE_URL_RE,   m => cleanUrl(m))
        .replace(THEMATIC_RE,   '')
        .replace(/[^\S\n]+/g, ' ')   // collapse horizontal whitespace, keep newlines
        .replace(/ ?\n ?/g, '\n')
        .replace(/\n{3,}/g, '\n\n')  // cap blank-line runs (paragraph boundaries survive)
        .trim();
}

// Fence-aware body cleaner. Fenced code passes through VERBATIM, since a URL or <tag> in a code sample is
// content. Uses parseAtoms so "what is code" has one definition. Atoms rejoin on blank lines, which is
// how token-budget.ts reads them back.
export function cleanDenseBody(md: string): string {
    if (!md) return md;
    return parseAtoms(md)
        .map(a => (a.type === 'fence' ? a.text : cleanDenseText(a.text)))
        .filter(t => t.length > 0)
        .join('\n\n')
        .trim();
}

// ---- Lexical reclamation ----
//
// Recovers the substrings cleanDenseText drops (link targets, URLs) so the chunker can store them as
// Chunk.link_terms for BM25: a `theverge.com` query must still match a URL in the body. Not embedded, not
// hashed into chunk_id.
//
// It must run the SAME regexes in the SAME order as cleanDenseText, replacing each construct with its
// display form, so no construct contributes twice (a link's URL is consumed before the bare-URL pass).
// Text is kept verbatim so the analyzer fragments it as it does the query, and duplicates are kept for tf.
export function extractLinkTerms(md: string): string {
    if (!md) return '';
    const dropped: string[] = [];
    const keep = (s: string) => { const t = s.trim(); if (t) dropped.push(t); };
    // What the display form of a wiki construct loses: the target of an aliased link, the whole inner
    // text of an asset embed, else the folder path or #heading.
    const wikiDropped = (inner: string, display: string) => {
        const bar = inner.indexOf('|');
        const target = (bar !== -1 ? inner.slice(0, bar) : inner).trim();
        if (target && target !== display) keep(target);
    };
    md
        .replace(EMBED_WIKI_RE, (_m, inner: string) => {
            const d = embedDisplay(inner);
            wikiDropped(inner, d);
            return d;
        })
        .replace(MD_IMAGE_RE, (_m, alt: string, url: string) => { keep(url); return alt.trim(); })
        .replace(WIKILINK_RE, (_m, inner: string) => {
            const d = wikiDisplay(inner);
            wikiDropped(inner, d);
            return d;
        })
        .replace(MD_LINK_RE, (_m, text: string, url: string) => { keep(url); return text.trim(); })
        .replace(AUTOLINK_RE, (_m, url: string) => { keep(url); return ' '; })
        .replace(HTML_TAG_RE, ' ')
        .replace(BARE_URL_RE, m => { keep(m); return cleanUrl(m); });
    return dropped.join(' ');
}

// Fenced code already reaches BM25 verbatim, so extracting its URLs again would double their tf.
export function extractLinkTermsBody(md: string): string {
    if (!md) return '';
    return parseAtoms(md)
        .map(a => (a.type === 'fence' ? '' : extractLinkTerms(a.text)))
        .filter(t => t.length > 0)
        .join(' ');
}
