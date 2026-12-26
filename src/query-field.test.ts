// Tests for the pure pill-validation helpers in query-field.ts. The field
// itself (PillQueryField) is a contenteditable DOM component with no jsdom
// environment configured for this suite (see vitest.config.mts) — these tests
// cover only the extracted pure logic, not rendering.

import { describe, it, expect } from 'vitest';
import { acceptInto, FilterHold, normalizeTypedFilters, propPillNumericError, serializeQuery, splitQuery, trailingCommit, trailingToken, withoutPendingFilter } from './query-field';
import { parseQuery } from './query-parser';

describe('propPillNumericError (audit R2 #10)', () => {
    const numericKeys = new Set(['price']);
    const isNumericKey = (k: string): boolean => numericKeys.has(k);

    it('non-comparison values never error (no leading operator)', () => {
        expect(propPillNumericError('context', 'work', isNumericKey)).toBe(false);
    });

    it('a comparison on a non-Number key errors (existing D3 behavior)', () => {
        expect(propPillNumericError('pageType', '>50', isNumericKey)).toBe(true);
    });

    it('a well-formed comparison on a Number key does not error', () => {
        expect(propPillNumericError('price', '>50', isNumericKey)).toBe(false);
        expect(propPillNumericError('price', '<200', isNumericKey)).toBe(false);
        expect(propPillNumericError('price', '=50.00', isNumericKey)).toBe(false);
    });

    it('an unparseable numeric literal on a Number key errors too (the fix)', () => {
        // Previously this rendered as a healthy pill even though parseNum in
        // query-parser.ts fails on the stray comma, hard-zeroing the query.
        expect(propPillNumericError('price', '>49,99', isNumericKey)).toBe(true);
        expect(propPillNumericError('price', '>abc', isNumericKey)).toBe(true);
    });

    it('no key means no error (defensive)', () => {
        expect(propPillNumericError(undefined, '>50', isNumericKey)).toBe(false);
    });
});

describe('acceptInto (plain-text suggestion accept)', () => {
    it('completes an operator keyword in place', () => {
        expect(acceptInto('wrist ta', { type: 'op', label: 'tag:', hint: '', opKey: 'tag' })).toBe('wrist tag:');
    });
    it('replaces the partial token with the finished filter and a space', () => {
        expect(acceptInto('wrist #per', { type: 'value', label: '', op: 'tag', value: 'personal' })).toBe('wrist tag:personal ');
        expect(acceptInto('path:Dai', { type: 'value', label: '', op: 'path', value: 'Daily notes/*' })).toBe('path:"Daily notes/*" ');
    });
    it('cuts a property filter from its bracket, not the last word', () => {
        expect(acceptInto('cafe [place: New Y', { type: 'value', label: '', op: 'prop', key: 'place', value: 'New York' }))
            .toBe('cafe [place:New York] ');
    });
});

describe('normalizeTypedFilters', () => {
    it('globs a finished path, leaves an unfinished one', () => {
        expect(normalizeTypedFilters('path:Work notes')).toBe('path:Work/* notes');
        expect(normalizeTypedFilters('path:Wor')).toBe('path:Wor');
        expect(normalizeTypedFilters('path:Work/ x')).toBe('path:Work/* x');
    });
    it('is idempotent and leaves globs and negations alone', () => {
        const once = normalizeTypedFilters('path:\u201cDaily notes\u201d x');
        expect(once).toBe('path:"Daily notes/*" x');
        expect(normalizeTypedFilters(once)).toBe(once);
        expect(normalizeTypedFilters('path:a*b x -path:Work y')).toBe('path:a*b x -path:Work y');
    });
    it('leaves an exact file path alone', () => {
        expect(normalizeTypedFilters('path:Work/plan.md x')).toBe('path:Work/plan.md x');
        expect(normalizeTypedFilters('path:"Daily notes/a b.md" x')).toBe('path:"Daily notes/a b.md" x');
    });
    it('produces a string the parser binds', () => {
        expect(parseQuery(normalizeTypedFilters('path:Work notes')).filters?.includePaths).toEqual(['Work/*']);
    });
});

describe('trailingCommit (filter leaves the text once finished)', () => {
    it('waits for the trailing space', () => {
        expect(trailingCommit('wrist #ckg', true)).toBeNull();
        expect(trailingCommit('wrist #ckg ', true)).toEqual({ token: { op: 'tag', value: 'ckg' }, rest: 'wrist ' });
    });
    it('takes bracket blocks with spaces and quoted paths whole', () => {
        expect(trailingCommit('cafe [place:New York] ', true))
            .toEqual({ token: { op: 'prop', key: 'place', value: 'New York' }, rest: 'cafe ' });
        expect(trailingCommit('path:"Daily notes/*" ', true))
            .toEqual({ token: { op: 'path', value: 'Daily notes/*' }, rest: '' });
    });
    it('globs a typed path, refuses a bad date and plain words', () => {
        expect(trailingCommit('path:Work ', true)?.token).toEqual({ op: 'path', value: 'Work/*' });
        expect(trailingCommit('after:lastweek ', true)).toBeNull();
        expect(trailingCommit('after:2026 ', false)).toBeNull();
        expect(trailingCommit('hello ', true)).toBeNull();
    });
    it('never commits a negated bracket as its positive', () => {
        expect(trailingCommit('-[status:in progress] ', true)).toBeNull();
        expect(trailingCommit('cafe -[status:in progress] ', true)).toBeNull();
        expect(trailingCommit('-[status:done] ', true)).toBeNull();
    });
    it('round-trips a suggestion accept into a chip', () => {
        const text = acceptInto('notes #ck', { type: 'value', label: '', op: 'tag', value: 'ckg' });
        expect(trailingCommit(text, true)).toEqual({ token: { op: 'tag', value: 'ckg' }, rest: 'notes ' });
    });
});

describe('splitQuery (recents and deep links)', () => {
    it('separates filters from free text, keeping negations as text', () => {
        const s = splitQuery('tag:ckg mint recs [place:New York] -tag:old after:2026-11', true);
        expect(s.tokens).toEqual([
            { op: 'tag', value: 'ckg' },
            { op: 'prop', key: 'place', value: 'New York' },
            { op: 'after', value: '2026-11' },
        ]);
        expect(s.text).toBe('mint recs -tag:old');
    });
    it('keeps the rest of the text as written', () => {
        expect(splitQuery('5" pipe', true)).toEqual({ tokens: [], text: '5" pipe' });
        expect(splitQuery('[[Wiki link]] foo', true)).toEqual({ tokens: [], text: '[[Wiki link]] foo' });
        expect(splitQuery('[a:b]x -[status:in progress]', true)).toEqual({ tokens: [], text: '[a:b]x -[status:in progress]' });
        expect(splitQuery('5" pipe #diy fittings', true)).toEqual({ tokens: [{ op: 'tag', value: 'diy' }], text: '5" pipe fittings' });
    });
    it('keeps an exact file path exact', () => {
        const s = splitQuery('path:Work/plan.md budget', true);
        expect(serializeQuery(s.tokens, s.text)).toBe('path:Work/plan.md budget');
    });
    it('re-serializes to a string the parser reads the same way', () => {
        const raw = 'mint path:"Daily notes/*" #ckg';
        const s = splitQuery(raw, true);
        expect(parseQuery(serializeQuery(s.tokens, s.text)).filters).toEqual(parseQuery(raw).filters);
    });
});

describe('withoutPendingFilter', () => {
    const ctx = { dateFiltersEnabled: true, validateTag: (t: string) => t.replace(/^#/, '') === 'trips' };
    const held = (t: string) => withoutPendingFilter(t, ctx);

    it.each([
        '#', '#tri', 'tag:', 'tag:tri', 'path:', 'path:Wo', 'path:"Daily no', 'after:', 'after:20', 'before:20',
        '[', '[pageType', '[pageType:', '[pageType:pl', '[place:New York', '[price>', '[price:>5', '[pageType:]', '[price:>]',
        '-[place:New York',
    ])('holds %s, alone and after text', t => {
        expect(held(t)).toBe('');
        expect(held(`hong kong ${t}`)).toBe('hong kong ');
    });

    it.each([
        '#trips', 'tag:trips', 'path:Work/*', 'path:a.md', 'after:2026', 'after:"2026"', 'after:"2026-10"', '[pageType:places]', '[price:>5]',
        'ta', 'pa', 'C#', '##', '[[Los Angeles', '[draft plan', 'arr[0', '[foo]', 'hong kong', 'hong kong ', '',
    ])('leaves %s alone', t => {
        expect(held(t)).toBe(t);
        expect(held(`x ${t}`)).toBe(`x ${t}`);
    });

    it('keeps a finished filter that a pending one touches', () => {
        expect(held('[a:b][c')).toBe('[a:b]');
    });

    it('holds a date until it is a whole year, month or day', () => {
        const d = '2026-10-15';
        const run: string[] = [];
        for (let i = 1; i <= d.length; i++) if (held(`before:${d.slice(0, i)}`)) run.push(d.slice(0, i));
        expect(run).toEqual(['2026', '2026-10', '2026-10-15']);
    });

    it('treats date operators as text when Recency is off', () => {
        expect(withoutPendingFilter('after:20', { ...ctx, dateFiltersEnabled: false })).toBe('after:20');
    });

    it('leaves nothing to embed when only a filter is being typed', () => {
        for (const t of ['#', '#t', '#tr', '#tri', '#trip', '#trips']) expect(parseQuery(held(t)).cleanedQuery).toBe('');
        const p = '[pageType:places]';
        for (let i = 1; i <= p.length; i++) expect(parseQuery(held(p.slice(0, i))).cleanedQuery).toBe('');
    });
});

describe('FilterHold', () => {
    const hold = () => new FilterHold({ dateFiltersEnabled: true, validateTag: () => false });

    it('searches released text as written, including when words follow it', () => {
        const h = hold();
        expect(h.searchable('[draft')).toBe('');
        expect(h.release('[draft')).toBe(true);
        expect(h.searchable('[draft')).toBe('[draft');
        expect(h.searchable('[draft notes')).toBe('[draft notes');
        expect(h.release('[draft')).toBe(false);
    });

    it('still holds a new filter typed after released text', () => {
        const h = hold();
        h.release('todo [draft');
        expect(h.searchable('todo [draft #tri')).toBe('todo [draft ');
        expect(h.searchable('todo [draft [pageType:pl')).toBe('todo [draft ');
        h.release('#');
        expect(h.searchable('#tri')).toBe('');
    });

    it('holds again once the released text is edited away', () => {
        const h = hold();
        h.release('[draft');
        expect(h.searchable('[dra')).toBe('');
        expect(h.searchable('[draft')).toBe('');
    });

    it('releasing ordinary text does not stop later filters being held', () => {
        const h = hold();
        expect(h.release('hong kong')).toBe(false);
        expect(h.searchable('hong kong [pag')).toBe('hong kong ');
    });
});

describe('trailingToken', () => {
    it.each([
        ['todo path:Work', 'path:Work'],
        ['todo path:"Daily no', 'path:"Daily no'],
        ['todo path:"Daily notes"', 'path:"Daily notes"'],
        ['path:"Daily notes" foo', 'foo'],
        ['path:"A b" path:"C d"', 'path:"C d"'],
        ['todo ', ''],
    ])('%s', (text, token) => { expect(trailingToken(text)).toBe(token); });
});
