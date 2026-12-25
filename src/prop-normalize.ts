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
