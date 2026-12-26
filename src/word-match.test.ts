import { describe, expect, it } from 'vitest';
import { nextWord, wordPattern } from './word-match';

const hits = (text: string, words: string[]): string[] => {
    const re = wordPattern(words);
    const out: string[] = [];
    for (let h = nextWord(re, text); h; h = nextWord(re, text)) out.push(text.slice(h[0], h[1]));
    return out;
};

describe('nextWord', () => {
    it('matches whole words from their start, in any alphabet', () => {
        expect(hits('über den Fluss, überall', ['über'])).toEqual(['über', 'überall']);
        expect(hits('Привет, это заметка о заметках', ['заметк'])).toEqual(['заметка', 'заметках']);
        expect(hits('a professional essay: pro, progress', ['pro'])).toEqual(['professional', 'pro', 'progress']);
        expect(hits('professional', ['essional'])).toEqual([]);
        expect(hits('résumé and resume', ['résumé'])).toEqual(['résumé']);
    });

    it('does not start inside a word after an accented letter', () => {
        expect(hits('élan lan', ['lan'])).toEqual(['lan']);
        expect(hits('éнlan', ['lan'])).toEqual([]);
    });

    it('matches anywhere in scripts written without spaces', () => {
        expect(hits('東京都の天気', ['天気'])).toEqual(['天気']);
    });

    it('treats a letter outside the BMP as part of the word before it', () => {
        expect(hits('\u{10400}lan lan', ['lan'])).toEqual(['lan']);
    });

    it('stays fast inside one very long word', () => {
        const start = performance.now();
        expect(hits('x' + 'ab'.repeat(200_000) + ' ab', ['ab'])).toEqual(['ab']);
        expect(performance.now() - start).toBeLessThan(2000);
    });

    it('escapes regex characters', () => {
        expect(hits('c++ and cpp', ['c++'])).toEqual(['c++']);
    });
});
