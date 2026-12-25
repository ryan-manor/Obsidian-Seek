// Remembers the BM25 index's fuzzy term lookups between keystrokes: MiniSearch's fuzzyGet walks the
// whole term tree per word, and only the last word changes while typing.
//
// Kept outside bm25.ts on purpose: that file is hashed into ANALYZER_VERSION, so an edit there makes
// every device refit its BM25 index.

type Match = [string, [unknown, number]];
interface TermIndex { fuzzyGet?: (term: string, maxDist: number) => Map<string, [unknown, number]> }

// In words. A match list is small (tens of entries).
export const FUZZY_MEMO_MAX = 64;
const memoOf = new WeakMap<object, { generation: number; memo: Map<string, Match[]> }>();

// Wrap `index.fuzzyGet` (MiniSearch 7.2.0's `_index`). Call before each query with the index
// generation; a new one clears the memo. An unexpected shape is left alone, so a MiniSearch change
// costs the speedup, never a result.
export function memoizeFuzzyGet(index: unknown, generation: number): void {
    const map = index as TermIndex | null | undefined;
    if (!map || typeof map.fuzzyGet !== 'function') return;
    const known = memoOf.get(map);
    if (known) {
        if (known.generation !== generation) { known.memo.clear(); known.generation = generation; }
        return;
    }
    const memo = new Map<string, Match[]>();
    memoOf.set(map, { generation, memo });
    const lookup = map.fuzzyGet.bind(map);
    map.fuzzyGet = (term, maxDist) => {
        const key = `${maxDist}|${term}`;
        let hit = memo.get(key);
        if (hit) memo.delete(key);          // re-insert: most recent last
        else hit = [...lookup(term, maxDist)];
        memo.set(key, hit);
        if (memo.size > FUZZY_MEMO_MAX) memo.delete(memo.keys().next().value as string);
        return new Map(hit);                // a copy, because the caller deletes entries; order is kept
    };
}
