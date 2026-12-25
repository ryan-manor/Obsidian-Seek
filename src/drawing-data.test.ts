import { describe, it, expect } from 'vitest';
import { MarkdownChunker, stripDrawingData } from './chunker';

const payload = Array.from({ length: 40 }, () => 'N4KAkARALgngDgUwgLgAQQQDwMYEMA2AlgCYBOuA7hADTgQBuCpAzoQPYB2KqATLZMzYBXUtiRoIACyhQ4zZAHoFAc0JRJQgEYA6bGwC2CgF7N6hbEcK4OCtptbErHALRY8RMpWdx8Q1TdIEfARcZgRmBShcZQUebQB2bQBGGjoghH0EDihmbgBtcDBQMBKIEm4').join('\\n').replaceAll('\\n', '\n');
const note = (lang: string) => ['---', 'excalidraw-plugin: parsed', '---', '# Excalidraw Data', '', '## Text Elements',
    'The ranking service calls the local index before the remote one ^abc123', '', '%%', '## Drawing', '```' + lang, payload, '```', '%%'].join('\n');

describe('drawing data', () => {
    for (const lang of ['compressed-json', 'json']) {
        it(`indexes the text and not the ${lang} payload`, () => {
            const text = new MarkdownChunker().chunkContent(note(lang), 'd.excalidraw.md').map(c => c.content).join('\n');
            expect(text).toContain('ranking service');
            expect(text).not.toContain('N4KAkARALg');
            expect(text).not.toContain('Drawing');
        });
    }
    it('keeps line numbers, and text after the payload', () => {
        expect(stripDrawingData('a\n```compressed-json\nxx\n```\nafter', false)).toBe('a\n\n\n\nafter');
    });
    it('leaves ordinary json, and quoted fences, alone', () => {
        const json = '## Drawing\n```json\n{"a":1}\n```';
        expect(stripDrawingData(json, false)).toBe(json);
        const quoted = '````md\n```compressed-json\nxx\n```\n````';
        expect(stripDrawingData(quoted, true)).toBe(quoted);
    });
    it('blanks an unclosed payload to the end', () => {
        expect(stripDrawingData('a\n```compressed-json\nxx', true)).toBe('a\n\n');
    });
});
