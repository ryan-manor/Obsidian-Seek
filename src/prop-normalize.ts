// The two canonical forms of a frontmatter property value. Pick one by name; never hand-roll an unwrap.
//   - bind-form, for [key:value] filters: link target, path and alias all stay matchable.
//   - display-form, for anything indexed or shown: the note name only. Path folders and doubled names
//     would match unrelated queries and inflate term frequency.

// Lowercased, with `[[`, `]]` and `|` as spaces, so `[placeLoc:Places]` and `[placeLoc:Zurich]` both
// bind `[[.../Places/Zurich]]`.
export function toBindForm(s: string): string {
    return s
        .toLowerCase()
        .replace(/\[\[|\]\]/g, ' ')
        .replace(/\|/g, ' ')
        .replace(/\s+/g, ' ')
        .trim();
}

// Each `[[...]]` becomes its target's basename, without alias, path or #heading/^block ref. Other text
// and case are kept.
//   [[Notes/Places/Zurich|ZRH]] -> "Zurich"
//   [[San Francisco|SF]]        -> "San Francisco"
const WIKILINK_RE = /\[\[([^\]]+)\]\]/g;
export function toDisplayForm(s: string): string {
    return s
        .replace(WIKILINK_RE, (_, inner: string) => {
            const target = inner.split('|', 1)[0]; // drop the alias
            const noRef = target.split(/[#^]/, 1)[0]; // drop the heading/block ref
            const segs = noRef.split('/');
            return (segs[segs.length - 1] ?? '').trim();
        })
        .replace(/\s+/g, ' ')
        .trim();
}

// Case-insensitive property lookup, exact case first.
export function lookupProp(
    props: Record<string, string | string[]> | undefined,
    key: string,
): string | string[] | undefined {
    if (!props) return undefined;
    if (Object.prototype.hasOwnProperty.call(props, key)) return props[key];   // not `constructor`
    const lk = key.toLowerCase();
    for (const k of Object.keys(props)) {
        if (k.toLowerCase() === lk) return props[k];
    }
    return undefined;
}
