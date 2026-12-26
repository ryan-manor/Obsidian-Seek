import { describe, expect, it } from 'vitest';
import { wordSource } from './word-match';

const hits = (text: string, words: string[], lookbehind?: boolean): string[] =>
    [...text.matchAll(new RegExp(wordSource(words, lookbehind), 'gu'))].map(m => m[0]);

describe('wordSource', () => {
    it.each([true, false])('matches whole words from their start, in any alphabet (lookbehind: %s)', (lb) => {
        expect(hits('über den Fluss, überall', ['über'], lb)).toEqual(['über', 'überall']);
        expect(hits('Привет, это заметка о заметках', ['заметк'], lb)).toEqual(['заметка', 'заметках']);
        expect(hits('a professional essay: pro, progress', ['pro'], lb)).toEqual(['professional', 'pro', 'progress']);
        expect(hits('professional', ['essional'], lb)).toEqual([]);
        expect(hits('résumé and resume', ['résumé'], lb)).toEqual(['résumé']);
    });

    it('does not start inside a word after an accented letter', () => {
        expect(hits('élan lan', ['lan'], true)).toEqual(['lan']);
    });

    it('matches anywhere in scripts written without spaces', () => {
        expect(hits('東京都の天気', ['天気'])).toEqual(['天気']);
    });

    it('escapes regex characters', () => {
        expect(hits('c++ and cpp', ['c++'])).toEqual(['c++']);
    });
});
