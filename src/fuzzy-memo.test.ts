import { describe, it, expect } from 'vitest';
import MiniSearch from 'minisearch';
import { memoizeFuzzyGet, FUZZY_MEMO_MAX } from './fuzzy-memo';

interface Index { fuzzyGet(t: string, d: number): Map<string, [unknown, number]> }
function build(words: string[]): { mini: MiniSearch; index: Index } {
    const mini = new MiniSearch({ fields: ['t'] });
    mini.addAll(words.map((t, id) => ({ id, t })));
    return { mini, index: (mini as unknown as { _index: Index })._index };
}

describe('memoizeFuzzyGet', () => {
    it('answers like the library, in its order, and is not changed by a caller that deletes from the result', () => {
        const words = ['planning', 'plannign', 'plan', 'planing', 'plain'];
        const want = [...build(words).index.fuzzyGet('planning', 2)].map(([t, [, d]]) => [t, d]);
        const { index } = build(words);
        memoizeFuzzyGet(index, 1);
        for (let i = 0; i < 3; i++) {
            const got = index.fuzzyGet('planning', 2);
            expect([...got].map(([t, [, d]]) => [t, d])).toEqual(want);
            got.clear();
        }
        expect([...index.fuzzyGet('planning', 1).keys()]).not.toEqual(want.map(([t]) => t));   // distance is part of the key
    });

    it('looks a word up once per generation', () => {
        const { index } = build(['alpha']);
        let calls = 0;
        const lookup = index.fuzzyGet.bind(index);
        index.fuzzyGet = (t, d) => { calls++; return lookup(t, d); };
        memoizeFuzzyGet(index, 1);
        memoizeFuzzyGet(index, 1);
        index.fuzzyGet('alphb', 1); index.fuzzyGet('alphb', 1);
        expect(calls).toBe(1);
        memoizeFuzzyGet(index, 2);
        index.fuzzyGet('alphb', 1);
        expect(calls).toBe(2);
    });

    it('a new generation sees terms added and removed since', () => {
        const { mini, index } = build(['planning']);
        memoizeFuzzyGet(index, 1);
        expect([...index.fuzzyGet('plannin', 1).keys()]).toEqual(['planning']);
        mini.add({ id: 7, t: 'plannina' });
        mini.remove({ id: 0, t: 'planning' });
        memoizeFuzzyGet(index, 2);
        expect([...index.fuzzyGet('plannin', 1).keys()]).toEqual(['plannina']);
    });

    it('keeps a bounded number of words', () => {
        const { index } = build(['alpha', 'alphb', 'beta']);
        memoizeFuzzyGet(index, 1);
        const want = [...index.fuzzyGet('alpha', 1)];
        for (let i = 0; i < FUZZY_MEMO_MAX + 5; i++) index.fuzzyGet(`w${i}`, 1);
        expect([...index.fuzzyGet('alpha', 1)]).toEqual(want);
    });

    it('leaves an index of another shape alone', () => {
        const index = { get: () => undefined };
        memoizeFuzzyGet(index, 1);
        expect(Object.keys(index)).toEqual(['get']);
        expect(() => memoizeFuzzyGet(null, 1)).not.toThrow();
    });
});
