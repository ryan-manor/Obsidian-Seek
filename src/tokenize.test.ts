import { describe, it, expect } from 'vitest';
import { readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { seekTokenize, hasCjk, segmentCjkToken, splitCamel, splitAlnum } from './tokenize';

// Node ≥16 ships Intl.Segmenter with full ICU, so these tests exercise the
// REAL segmentation path the Obsidian renderer (Electron/V8) uses. Exact
// segment boundaries are ICU-dictionary-dependent and may shift across ICU
// versions — tests assert structural properties (multiple terms, no giant
// run, key words present), not the full segmentation.

describe('seekTokenize — atoms', () => {
    it('runs parallel to the tokens and names the smallest pieces each one spells', () => {
        const spell = (s: string): Array<[string, string[]]> => {
            const atoms: string[][] = [];
            const toks = seekTokenize(s, { atoms });
            expect(atoms.length).toBe(toks.length);
            expect(toks).toEqual(seekTokenize(s));
            return toks.map((t, i) => [t, atoms[i]]);
        };
        expect(spell('Wi-Fi setup')).toEqual([['Wi', ['Wi']], ['Fi', ['Fi']], ['WiFi', ['Wi', 'Fi']], ['setup', ['setup']]]);
        expect(spell('theVerge')).toEqual([['theVerge', ['the', 'Verge']], ['the', ['the']], ['Verge', ['Verge']]]);
        expect(spell('x/theVerge').at(-1)).toEqual(['xtheVerge', ['x', 'the', 'Verge']]);
        spell('東京-tokyo ramen, v2.0');
    });
});

describe('hasCjk', () => {
    it('detects Han, kana, and Hangul; passes Latin', () => {
        expect(hasCjk('東京')).toBe(true);
        expect(hasCjk('ラーメン')).toBe(true);
        expect(hasCjk('검색')).toBe(true);
        expect(hasCjk('tokyo ramen')).toBe(false);
        expect(hasCjk('café')).toBe(false);    // diacritics are not CJK
    });
});

describe('seekTokenize — Latin path: space/punct + \\p{Sm} delimiters', () => {
    it('splits on whitespace, punctuation, AND math symbols', () => {
        // '+' is now a DELIMITER (2026-06-25 URL cleanup): \p{Sm} joined the
        // delimiter class so URL/query operators (= + ~) split instead of
        // locking into opaque tokens. Was ['Hybrid','search','BM25','+','dense'].
        expect(seekTokenize('Hybrid search, BM25 + dense!', { derived: false })).toEqual(
            ['Hybrid', 'search', 'BM25', 'dense']);
        // Default stream adds the derived letter→digit parts of BM25 (2026-11-11).
        expect(seekTokenize('Hybrid search, BM25 + dense!')).toEqual(
            ['Hybrid', 'search', 'BM25', 'BM', '25', 'dense']);
    });
    it('does not fold case or touch diacritics (processTerm owns that)', () => {
        expect(seekTokenize('Café Zürich')).toEqual(['Café', 'Zürich']);
    });
});

describe('seekTokenize — CJK segmentation', () => {
    it('segments a Chinese sentence into multiple words (was ONE token)', () => {
        const terms = seekTokenize('我喜欢在瑞士的酒店');
        expect(terms.length).toBeGreaterThan(2);
        expect(Math.max(...terms.map(t => t.length))).toBeLessThan(5);
    });
    it('segments Japanese mixed kana/kanji text', () => {
        const terms = seekTokenize('東京のラーメン屋を検索する');
        expect(terms.length).toBeGreaterThan(3);
        expect(terms).toContain('東京');
        expect(terms).toContain('ラーメン');
    });
    it('handles mixed Latin+CJK tokens', () => {
        const terms = seekTokenize('GPU加速で検索');
        expect(terms.join(' ')).toContain('GPU');
        expect(terms.length).toBeGreaterThan(2);
    });
    it('keeps Korean eojeol intact or finer — never a giant merged run', () => {
        const terms = seekTokenize('검색 엔진 최적화');
        expect(terms.length).toBeGreaterThanOrEqual(3);
    });
});

describe('segmentCjkToken', () => {
    it('never returns empty for a non-empty token', () => {
        expect(segmentCjkToken('的').length).toBeGreaterThan(0);
    });
});

// ── Item 6: punctuation-glued compound tokens (additive) ──────────────────
// 2026-06-18 audit §6: query "gpt4" could not reach a doc that wrote "GPT-4".
// seekTokenize now ALSO emits the glue-stripped joined form, on both sides.
describe('seekTokenize — glue-compound joins (audit §6)', () => {
    it('emits the punctuation-stripped joined form additively', () => {
        expect(seekTokenize('GPT-4')).toEqual(['GPT', '4', 'GPT4']);
        expect(seekTokenize('co-pilot')).toEqual(['co', 'pilot', 'copilot']);
        expect(seekTokenize('granite-r2 model')).toEqual(['granite', 'r2', 'graniter2', 'model']);
        expect(seekTokenize('TCP/IP')).toEqual(['TCP', 'IP', 'TCPIP']);
        expect(seekTokenize('v2.0')).toEqual(['v2', '0', 'v20']);
    });
    it('joins a run of 3+ glued fragments ONCE (U.S.A -> USA), never pairwise', () => {
        expect(seekTokenize('U.S.A')).toEqual(['U', 'S', 'A', 'USA']);
    });
    it('a single glue-free fragment yields no redundant join token', () => {
        expect(seekTokenize('hello')).toEqual(['hello']);
    });
    it('whitespace and non-glue punctuation are real boundaries (no join)', () => {
        expect(seekTokenize('gpt 4')).toEqual(['gpt', '4']);   // space
        expect(seekTokenize('a,b')).toEqual(['a', 'b']);       // comma is not glue
    });
    it('a CJK fragment flushes the Latin run — never merged across the segmenter', () => {
        const terms = seekTokenize('東京-tokyo');
        expect(terms).toContain('tokyo');
        expect(terms.some(t => t.includes('東') && t.includes('tokyo'))).toBe(false);
    });
});

// ── camelCase inverse-split (2026-06-23, additive) ────────────────────────
// Query `verge` could not reach a doc whose only signal is the tag `theVerge`
// (collapsed to one token). The split is the EASY "conservative" case (Hill et
// al. 2013, ~93% accurate); same-case glued stems (theverge.com → theverge) are
// the HARD case we deliberately do NOT attempt.
describe('splitCamel — conservative camelCase boundaries', () => {
    it('returns parts (≥2) on a case transition, [] otherwise', () => {
        expect(splitCamel('theVerge')).toEqual(['the', 'Verge']);
        expect(splitCamel('XMLParser')).toEqual(['XML', 'Parser']);   // acronym run keeps trailing word
        expect(splitCamel('blogs')).toEqual([]);                       // no boundary
        expect(splitCamel('GPT4')).toEqual([]);                        // letter→number is NOT a boundary
    });
});

describe('seekTokenize — additive camelCase split', () => {
    it('emits camelCase parts additively, canonical token first', () => {
        expect(seekTokenize('theVerge')).toEqual(['theVerge', 'the', 'Verge']);
        expect(seekTokenize('macEvolution')).toEqual(['macEvolution', 'mac', 'Evolution']);
        expect(seekTokenize('steveJobsLegacy')).toEqual(['steveJobsLegacy', 'steve', 'Jobs', 'Legacy']);
        expect(seekTokenize('PowerShot')).toEqual(['PowerShot', 'Power', 'Shot']);
    });
    it('makes a camelCase sub-tag reachable by sub-word (blogs/theVerge)', () => {
        const terms = seekTokenize('blogs/theVerge');
        expect(terms).toContain('Verge');          // → `verge` after processTerm lowercases: now an EXACT doc hit
        expect(terms).toContain('theVerge');       // canonical preserved
        expect(terms).toContain('blogstheVerge');  // glue-join still fires alongside the split
    });
    it('splits on the case cue; letter→digit parts come only from splitAlnum', () => {
        // The CANONICAL id stays exact (fuzzy ladder + glue-join own it); the
        // camel split itself never cuts letter↔number. The letter→digit parts
        // (2026-11-11) ride after the camel parts — see the splitAlnum block.
        expect(splitCamel('GPT4')).toEqual([]);
        expect(seekTokenize('GPT4')).toEqual(['GPT4', 'GPT']);
        expect(seekTokenize('SD500')).toEqual(['SD500', 'SD', '500']);
        expect(seekTokenize('graniteR2')).toEqual(['graniteR2', 'granite', 'R2']);  // R·2 both < 2 chars: nothing new
    });
    it('does NOT recover `verge` from a same-case glued domain stem (documented limit)', () => {
        // No case cue after the URL is lowercased — the HARD regime we skip. The
        // `.` split still separates `com`, but `theverge` stays opaque.
        const terms = seekTokenize('theverge.com');
        expect(terms).not.toContain('verge');
        expect(terms).toContain('theverge');
    });
});

// ── letter→digit split (2026-11-11, additive) ─────────────────────────────
// `FY27` was one opaque token: query `27`/`fy` could not reach it, and the title
// boost's all-tokens gate failed on `FY27 SDC Planning` for "fy planning".
describe('splitAlnum — letter→digit boundaries', () => {
    it('splits letter→digit and keeps the canonical token first', () => {
        expect(seekTokenize('FY27')).toEqual(['FY27', 'FY', '27']);
        expect(seekTokenize('covid19')).toEqual(['covid19', 'covid', '19']);
        expect(seekTokenize('gpt4o')).toEqual(['gpt4o', 'gpt', '4o']);   // digit→letter NOT split
    });
    it('drops parts under 2 chars, and emits nothing when none survive', () => {
        expect(seekTokenize('ckg4')).toEqual(['ckg4', 'ckg']);
        expect(seekTokenize('W35')).toEqual(['W35', '35']);
        expect(seekTokenize('v2')).toEqual(['v2']);
        expect(seekTokenize('r2')).toEqual(['r2']);
    });
    it('never splits digit→letter or a digit-led fragment (ordinals, decades, 1x1, hex)', () => {
        for (const t of ['5th', '1990s', '3d', '1x1', '4b2c']) expect(seekTokenize(t)).toEqual([t]);
    });
    it('skips id/hash-like runs with more than 2 letter→digit boundaries', () => {
        expect(splitAlnum('a1b2c3d4')).toEqual([]);
        expect(seekTokenize('Q3FY26')).toEqual(['Q3FY26', 'Q3', 'FY26', 'FY', '26']);  // 2 boundaries: splits
    });
    it('splits on the union with camel boundaries and dedupes against camel parts', () => {
        expect(seekTokenize('iPhone15')).toEqual(['iPhone15', 'i', 'Phone15', 'Phone', '15']);
        expect(seekTokenize('fy27Planning')).toEqual(['fy27Planning', 'fy27', 'Planning', 'fy', '27']);
        expect(splitAlnum('graniteR2', ['granite', 'R2'])).toEqual([]);
    });
    it('is derived-only: the canonical stream (chunker, bound, title denominator) is unchanged', () => {
        expect(seekTokenize('FY27 SDC Planning', { derived: false })).toEqual(['FY27', 'SDC', 'Planning']);
        expect(seekTokenize('W35, 2026', { derived: false })).toEqual(['W35', '2026']);
    });
});

describe('letter→digit split — atoms and the alnum switch', () => {
    it('atoms stay parallel with the tokens', () => {
        const atoms: string[][] = [];
        expect(seekTokenize('aup-FY27 iPhone15', { atoms }).length).toBe(atoms.length);
    });
    it('alnum:false drops only the letter→digit parts', () => {
        expect(seekTokenize('theVerge FY27 gpt-4', { alnum: false })).toEqual(
            ['theVerge', 'the', 'Verge', 'FY27', 'gpt', '4', 'gpt4']);
    });
});

// ── TS↔Python byte parity (fixtures/tokenize-parity.json) ─────────────────
// The SeekEval harness port (harness/seek_tokenize.py) must emit the identical
// derived AND canonical streams; its `--parity` mode reads this same fixture. The
// fixture is generated from THIS implementation and pinned here, so a tokenizer
// change fails until it is regenerated (UPDATE_TOKENIZE_PARITY=1 npx vitest run
// src/tokenize.test.ts) and the Python port re-checked against it.
describe('seekTokenize — parity fixture', () => {
    const path = fileURLToPath(new URL('./fixtures/tokenize-parity.json', import.meta.url));
    const fixture = JSON.parse(readFileSync(path, 'utf8')) as {
        cases: { text: string; derived: string[]; canonical: string[] }[];
    };
    it('matches the pinned derived + canonical streams', () => {
        const actual = fixture.cases.map(c => ({
            text: c.text,
            derived: seekTokenize(c.text),
            canonical: seekTokenize(c.text, { derived: false }),
        }));
        if (process.env.UPDATE_TOKENIZE_PARITY) {
            writeFileSync(path, JSON.stringify({ ...fixture, cases: actual }, null, 2) + '\n');
        }
        expect(actual).toEqual(fixture.cases);
    });
});

// ── canonical-only mode (derived:false) — the bound/normalization enumerator ──
// The DEFAULT path is byte-identical to the asserts above; derived:false drops
// ONLY the additive camelCase split + glue-join, leaving the canonical stream.
describe('seekTokenize — derived:false (canonical-only, for getQueryBound)', () => {
    it('default is unchanged (derived recall forms still emitted)', () => {
        expect(seekTokenize('theverge.com')).toEqual(['theverge', 'com', 'thevergecom']);
        expect(seekTokenize('GPT-4')).toEqual(['GPT', '4', 'GPT4']);
        expect(seekTokenize('theVerge')).toEqual(['theVerge', 'the', 'Verge']);
    });
    it('drops the glue-join compound — `thevergecom` no longer inflates the bound', () => {
        expect(seekTokenize('theverge.com', { derived: false })).toEqual(['theverge', 'com']);
        expect(seekTokenize('GPT-4', { derived: false })).toEqual(['GPT', '4']);
        expect(seekTokenize('TCP/IP', { derived: false })).toEqual(['TCP', 'IP']);
    });
    it('drops the additive camelCase parts but keeps the canonical token', () => {
        expect(seekTokenize('theVerge', { derived: false })).toEqual(['theVerge']);
        expect(seekTokenize('blogs/theVerge', { derived: false })).toEqual(['blogs', 'theVerge']);
    });
    it('leaves single tokens and CJK segmentation untouched (no derived forms there)', () => {
        expect(seekTokenize('imogene', { derived: false })).toEqual(['imogene']);
        expect(seekTokenize('我喜欢', { derived: false })).toEqual(seekTokenize('我喜欢'));
    });
});

// ── \p{Sm} delimiter: URL/query-string operators split (2026-06-25) ───────
// `+` (URL-encoded space), `=`/`&` (query params), `~` no longer lock runs into
// opaque tokens. \p{Sm} is non-glue, so it flushes the join (no `keyvalue`).
describe('seekTokenize — \\p{Sm} splits URL/query operators', () => {
    it('splits URL-encoded spaces so place names become searchable words', () => {
        // Was the single opaque token "198+E+5th+St+Garage" (unsearchable).
        const t = seekTokenize('100-198+E+5th+St+Garage');
        expect(t).toContain('5th');
        expect(t).toContain('St');
        expect(t).toContain('Garage');
        expect(t.some(x => x.includes('+'))).toBe(false);
    });
    it('splits query-string key=value into distinct tokens (no join)', () => {
        const t = seekTokenize('id=12345&ref=hn');
        expect(t).toContain('id');
        expect(t).toContain('12345');
        expect(t).toContain('ref');
        expect(t).toContain('hn');
        expect(t).not.toContain('id12345');   // non-glue: never concatenated
    });
    it('drops standalone math operators (not search terms)', () => {
        expect(seekTokenize('a = b')).toEqual(['a', 'b']);
        expect(seekTokenize('C++')).toEqual(['C']);   // consistent with C# -> C
    });
});

// ── Item 7: possessive 's strip ───────────────────────────────────────────
describe('seekTokenize — possessive strip (audit §7)', () => {
    it('drops a true possessive clitic (straight and curly apostrophe)', () => {
        expect(seekTokenize("ryan's")).toEqual(['ryan']);
        expect(seekTokenize("ryan's note")).toEqual(['ryan', 'note']);
        expect(seekTokenize('ryan’s note')).toEqual(['ryan', 'note']);  // U+2019
        expect(seekTokenize("boss's car")).toEqual(['boss', 'car']);
    });
    it("removes the junk bare 's' AND the junk glue-join item 6 would add", () => {
        // Pre-strip, "ryan's" tokenizes to ["ryan","s","ryans"] (bare-s junk +
        // glue-join junk via the apostrophe in GLUE_RUN); the strip kills both.
        expect(seekTokenize("ryan's")).not.toContain('s');
        expect(seekTokenize("ryan's")).not.toContain('ryans');
    });
    it('is letter-anchored — keeps a digit decade and recovers it via the join', () => {
        // "1990's" is a decade, not a possessive: 1990 kept, "1990s" recovered.
        expect(seekTokenize("1990's music")).toEqual(['1990', 's', '1990s', 'music']);
    });
    it("leaves contractions alone ('t is not the possessive 's)", () => {
        expect(seekTokenize("don't")).toContain('don');
    });
});

// ── Byte-identity: canonical tokens == the old SPACE_OR_PUNCT split ────────
// The glue-join is strictly ADDITIVE; on glue/possessive-free input the
// tokenizer must reproduce the exact MiniSearch-default split, because the
// coverage denominator + theoretical bound (bm25.ts) enumerate these tokens.
describe('seekTokenize — additive invariant (byte-identical canonical split)', () => {
    const refSplit = (t: string) => t.split(/[\n\r\p{Z}\p{P}\p{Sm}]+/u).filter(Boolean);
    it('matches the reference split on glue-free, possessive-free input', () => {
        const cases = [
            'Hybrid search, BM25 + dense!',
            'a,b;c:d (e) [f] {g}',
            '  leading and trailing  ',
            'quote "word" end',
            'plain words only',
        ];
        for (const c of cases) {
            expect(seekTokenize(c, { derived: false })).toEqual(refSplit(c));
            // Derived forms only ever ADD: the canonical tokens survive in order.
            const derived = seekTokenize(c);
            let j = 0;
            for (const t of derived) if (t === refSplit(c)[j]) j++;
            expect(j).toBe(refSplit(c).length);
        }
    });
});
