// Mines piped wikilinks for phrase synonyms (synonyms.ts buildPhraseMap): `[[Query
// Understanding|QU]]` declares that the note is also called "QU".
//
// Mined from `app.metadataCache`, which already parses every link. The chunk pipeline can't supply
// the pairs: it never keeps target and display together.
//
// PIPEDNESS RULE: LinkCache fills `displayText` for EVERY link (a plain `[[Note]]` gets its own
// name), so it can't tell a piped link. A link is piped only if `original`, the raw text, contains
// "|".
//
// Import obsidian TYPES only, and never search.ts, which imports this module. shouldIndexPath is
// injected as `includePath` for that reason.

import type { App } from 'obsidian';

// A (target note, display) pair with its usage count, per file or vault-wide depending on the
// producer. `target` is the note BASENAME; `display` keeps its case, which the name filter in
// synonyms.ts reads.
export interface LinkPairCount {
    target: string;
    display: string;
    count: number;
}

// The LinkCache subset the miner reads.
export interface RawLink {
    link: string;
    displayText?: string;
    original: string;
}

// getFileCache is optional because the test-harness fake app lacks it; missing must read as "no
// links", never throw.
type MetadataCacheReach = {
    getFileCache?: (file: unknown) => { links?: RawLink[] } | null | undefined;
};

// Link target -> note basename, without the #heading/^block anchor. Mirrors dense-clean.ts
// wikiDisplay, so the dictionary and the indexed text agree on what a link names.
export function normalizeLinkTarget(link: string): string {
    const noAnchor = link.split(/[#^]/, 1)[0];
    const segs = noAnchor.split('/');
    return (segs[segs.length - 1] ?? '').trim();
}

// Count the piped (target, display) pairs of one file. A display that only restates the target in
// another case is dropped. Pair identity is case-insensitive on the TARGET, as Obsidian's link
// resolution is, but case-SENSITIVE on the display: "QU" and "qu" differ for the name filter.
export function extractPipedPairs(links: RawLink[]): LinkPairCount[] {
    const acc = new Map<string, LinkPairCount>();
    for (const l of links) {
        if (!l.original.includes('|')) continue;          // the pipedness rule (see header)
        const display = (l.displayText ?? '').trim();
        const target = normalizeLinkTarget(l.link);
        if (!display || !target) continue;                // anchor-only link / empty display
        if (display.toLowerCase() === target.toLowerCase()) continue;
        const key = `${target.toLowerCase()}\u0000${display}`;
        const hit = acc.get(key);
        if (hit) hit.count++;
        else acc.set(key, { target, display, count: 1 });
    }
    return [...acc.values()];
}

// Merge per-file pair lists into vault-wide counts. Inputs are never mutated.
export function aggregateLinkPairs(perFile: Iterable<LinkPairCount[]>): LinkPairCount[] {
    const acc = new Map<string, LinkPairCount>();
    for (const pairs of perFile) {
        for (const p of pairs) {
            const key = `${p.target.toLowerCase()}\u0000${p.display}`;
            const hit = acc.get(key);
            if (hit) hit.count += p.count;
            else acc.set(key, { ...p });
        }
    }
    return [...acc.values()];
}

// Full-vault mine, keyed by note path so applyDelta can re-mine ONLY touched paths. Files with no
// piped links get no entry. Before the metadataCache has resolved, the result is small or empty:
// harmless, and refreshed on the next BM25 cache stamp.
export function mineLinkPairsByPath(
    app: App,
    includePath: (path: string) => boolean,
): Map<string, LinkPairCount[]> {
    const out = new Map<string, LinkPairCount[]>();
    const mc = app.metadataCache as unknown as MetadataCacheReach;
    if (typeof mc.getFileCache !== 'function') return out;
    for (const f of app.vault.getMarkdownFiles()) {
        if (!includePath(f.path)) continue;
        const links = mc.getFileCache(f)?.links;
        if (!links || links.length === 0) continue;
        const pairs = extractPipedPairs(links);
        if (pairs.length > 0) out.set(f.path, pairs);
    }
    return out;
}

// Re-mine only the touched paths. A path that is deleted, excluded or link-free yields NO entry,
// and the caller must treat absence as "drop this path's cached pairs": a stale pair is a WRONG
// mate.
export function mineLinkPairsForPaths(
    app: App,
    includePath: (path: string) => boolean,
    paths: Iterable<string>,
): Map<string, LinkPairCount[]> {
    const out = new Map<string, LinkPairCount[]>();
    const mc = app.metadataCache as unknown as MetadataCacheReach;
    if (typeof mc.getFileCache !== 'function') return out;
    for (const path of paths) {
        if (!path.endsWith('.md') || !includePath(path)) continue;
        // No `instanceof TFile`: the paths only ever name files, and the test fakes return plain
        // objects.
        const f = app.vault.getAbstractFileByPath(path);
        if (!f) continue;
        const links = mc.getFileCache(f)?.links;
        if (!links || links.length === 0) continue;
        const pairs = extractPipedPairs(links);
        if (pairs.length > 0) out.set(path, pairs);
    }
    return out;
}
