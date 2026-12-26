// Search documents for Obsidian `.base` files. A .base is a YAML view definition with no note content, so
// it is modeled as a document whose VIEWS are its sections: one BaseView per named view plus a base-level
// entry, which MarkdownChunker.chunkBase turns into chunks. A query can then route to the right view.
//
// Indexed: view names, and the string LITERALS in filter expressions ("writing", "Clothing"), which name
// the domain a view selects. Not indexed: filter operators and property paths, formulas, summaries and
// layout config.

import { parseYaml } from 'obsidian';
import type { BasesConfigFile } from 'obsidian';
import type { BaseView } from './types';

export type { BaseView };

// View `name:` values that carry no domain signal — every base has a "Table".
const GENERIC_VIEW_NAMES = new Set(['table', 'view', 'list', 'untitled', 'cards', 'board', 'grid']);

const QUOTED_RE = /"([^"]+)"/g;

// A value literal worth indexing: letters, numbers, spaces and & / - ' only. Rejects quoted code such as
// "Quick (<30m)" or "YYYY-[W]WW".
const VALUE_RE = /^[\p{L}\p{N} '&/-]{2,}$/u;

function basename(path: string): string {
    return path.split('/').pop()!.replace(/\.base$/, '');
}

// Collect the quoted, domain-shaped literals from a filter tree (nested and/or/not of expression strings)
// into `out`. parseYaml has already stripped any OUTER quoting.
function collectFilterLiterals(filter: unknown, out: Set<string>): void {
    if (!filter) return;
    if (typeof filter === 'string') {
        let m: RegExpExecArray | null;
        QUOTED_RE.lastIndex = 0;
        while ((m = QUOTED_RE.exec(filter)) !== null) {
            const v = m[1].trim();
            if (VALUE_RE.test(v) && !/^\d+$/.test(v)) out.add(v);
        }
        return;
    }
    // A hand-edited or corrupt .base can hold a bare number or a non-array branch here. Degrade to "no
    // literals": throwing (`'and' in 5`, `for...of 5`) would drop the whole file.
    if (typeof filter !== 'object') return;
    const f = filter as Record<string, unknown>;
    const branch =
        Array.isArray(f.and) ? f.and :
        Array.isArray(f.or) ? f.or :
        Array.isArray(f.not) ? f.not : [];
    for (const sub of branch) collectFilterLiterals(sub, out);
}

// The per-view documents of a .base file: a base-level entry (viewName null), then one entry per named,
// non-generic view. Content always includes the base name, so it is never empty. A malformed or empty
// .base degrades to the base-level entry alone.
export function extractBaseDocs(raw: string, path: string): BaseView[] {
    const base = basename(path);

    let config: BasesConfigFile;
    try {
        const parsed: unknown = parseYaml(raw);
        config = parsed && typeof parsed === 'object' ? (parsed as BasesConfigFile) : {};
    } catch {
        config = {};
    }

    // Inherited by every view and the base-level entry.
    const topLiterals = new Set<string>();
    collectFilterLiterals(config.filters, topLiterals);

    // Generic or unnamed views carry no routing signal, but their literals still describe the base's domain.
    // They go to the BASE-LEVEL entry only; in named views they would over-broaden the content.
    const genericLiterals = new Set<string>();
    const named: Array<{ name: string; literals: Set<string> }> = [];

    const views = Array.isArray(config.views) ? config.views : [];
    for (const view of views) {
        const name = String(view?.name ?? '').trim()   /* YAML reads `name: 2026` as a number */;
        const literals = new Set<string>();
        collectFilterLiterals(view?.filters, literals);
        if (!name || GENERIC_VIEW_NAMES.has(name.toLowerCase())) {
            for (const l of literals) genericLiterals.add(l);
            continue;
        }
        named.push({ name, literals });
    }

    const dedupJoin = (parts: string[]): string => [...new Set(parts.filter(Boolean))].join(' ');

    const docs: BaseView[] = [];
    docs.push({ viewName: null, content: dedupJoin([base, ...topLiterals, ...genericLiterals]) });
    for (const v of named) {
        docs.push({ viewName: v.name, content: dedupJoin([base, ...topLiterals, ...v.literals, v.name]) });
    }
    return docs;
}
