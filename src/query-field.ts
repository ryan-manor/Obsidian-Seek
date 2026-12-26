// PillQueryField: the search modal's query input. A search glyph, a contenteditable for free text
// and a suggestion dropdown, with committed filter pills in their own row beneath.
//
// The field is a VIEW over a query STRING: pills and free text serialize to the inline-filter
// syntax parseQuery reads (`tag:`, `path:…/*`, `[key:value]`, `[price:>50]`, `after:`/`before:`).
//
// The contenteditable is UNCONTROLLED: its text is written only on discrete actions (accept,
// commit, delete, seed, clean-up of an emptied field), each followed by moving the caret to the
// end. Rewriting it on every render would fight the caret.

import { Platform, setIcon } from 'obsidian';
import type { SuggestEngine } from './suggest';
import { parseNum, periodBoundsMs } from './query-parser';
import { TAG_CH } from './tag-grammar';
import { HardwareKeyboardDetector } from './hardware-keyboard';

export type PillOp = 'tag' | 'path' | 'after' | 'before' | 'prop';

export interface PillToken {
    op: PillOp;
    value: string;
    // Frontmatter key for `prop` pills (`[key:value]`); unused by other ops.
    key?: string;
}

// Operators the field auto-completes. The after/before hints are SUFFIXES: opHint() prefixes the
// vault's date-field name. `#tag` and `[key:value]` also become pills (see pendingCommit); `-term`
// negation stays free text.
const OPS: Array<{ key: PillOp; hint: string }> = [
    { key: 'tag', hint: 'filter by #tag' },
    { key: 'path', hint: 'filter by folder' },
    { key: 'after', hint: 'after a date' },
    { key: 'before', hint: 'before a date' },
];
const TOK_RE = /^(tag|path|after|before):(.*)$/i;

export interface PillQueryFieldCallbacks {
    // Fired on every change with the full serialized query string.
    onQueryChange: (query: string) => void;
    // Move the result selection (menu closed). Returns whether there was a row to select.
    onNavigate: (dir: 1 | -1) => boolean;
    // Open the selected result; newTab when ⌘/Ctrl was held.
    onSubmit: (newTab: boolean) => void;
    // Shift+Enter: insert a link to the selected result at the active editor cursor.
    onInsertLink: () => void;
    onDismiss: () => void;
    // Does this tag match a real vault tag, exactly or as a parent? Drives the warn pill.
    validateTag: (tag: string) => boolean;
}

// One dropdown row. 'op' completes the operator keyword, 'value' commits a pill (`key` only for
// `prop`), and 'text' rewrites the whole editable and re-derives, for steps that are not a finished
// filter (`[key:`, `[price:>`).
export type MenuItem =
    | { type: 'op'; label: string; hint: string; opKey: PillOp }
    | { type: 'value'; label: string; hint?: string; op: PillOp; value: string; key?: string }
    | { type: 'text'; label: string; hint?: string; accept: string };

interface SuggestState {
    open: boolean;
    kind: 'op' | 'value';
    items: MenuItem[];
    active: number;
    hintRow?: string;
}

// Values must be strings periodBoundsMs accepts. Both filters EXCLUDE the typed period, so `after:`
// offers past periods: `after:<this month>` would only match the future.
function datePresets(op: 'after' | 'before'): Array<{ value: string; label: string }> {
    const now = new Date();
    const y = now.getFullYear();
    const ym = (d: Date) => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}`;
    if (op === 'before') {
        return [
            { value: ym(now), label: 'this month' },
            { value: `${y}`, label: 'this year' },
            { value: `${y - 1}`, label: 'last year' },
        ];
    }
    return [
        { value: ym(new Date(y, now.getMonth() - 1, 1)), label: 'last month' },
        { value: `${y - 1}`, label: 'last year' },
        { value: `${y - 2}`, label: String(y - 2) },
    ];
}

function caretToEnd(el: HTMLElement): void {
    const r = activeDocument.createRange();
    r.selectNodeContents(el);
    r.collapse(false);
    const s = activeWindow.getSelection();
    if (!s) return;
    s.removeAllRanges();
    s.addRange(r);
}

// Used when → leaves the pills: the caret belongs before the first typed character.
function caretToStart(el: HTMLElement): void {
    const r = activeDocument.createRange();
    r.selectNodeContents(el);
    r.collapse(true);
    const s = activeWindow.getSelection();
    if (!s) return;
    s.removeAllRanges();
    s.addRange(r);
}

// Bare modifier keydowns must NOT clear a pill selection: the user is mid-chord.
function isModifierKey(key: string): boolean {
    return key === 'Shift' || key === 'Control' || key === 'Alt' || key === 'Meta';
}

function caretAtStart(el: HTMLElement): boolean {
    const s = activeWindow.getSelection();
    if (!s || !s.rangeCount) return false;
    const r = s.getRangeAt(0);
    if (!r.collapsed) return false;
    const pre = r.cloneRange();
    pre.selectNodeContents(el);
    pre.setEnd(r.endContainer, r.endOffset);
    return pre.toString().length === 0;
}

// Whether a `prop` pill holds a numeric comparison that can't bind: the key isn't a Number
// property, or the value doesn't parse (`[price>49,99]`). Either one makes the whole query match
// nothing. Uses the matcher's own parseNum so the two can't drift.
export function propPillNumericError(
    key: string | undefined,
    value: string,
    isNumericKey: (k: string) => boolean,
): boolean {
    if (!key || !/^\s*[<>=]/.test(value)) return false;
    if (!isNumericKey(key)) return true;
    return parseNum(value.replace(/^\s*[<>=]\s*/, '')) === null;
}

// What the modal needs from a query input. Implemented by PillQueryField (desktop, tablet, Android)
// and NativeQueryField (iPhone's native search bar).
export interface QueryInput {
    focus(): void;
    blur(): void;
    setModelReady(ready: boolean): void;
    setQuery(raw: string): void;
    // Turn a finished filter at the end of the text into a chip without waiting for the space (the
    // soft keyboard's action key).
    commitPending?(): void;
    destroy?(): void;
}

export interface DeriveContext {
    readonly suggester: SuggestEngine;
    readonly dateFiltersEnabled: boolean;
    readonly dateFieldLabel: string;
}

function serializeToken(t: PillToken): string {
    switch (t.op) {
        case 'tag':
            return `tag:${t.value}`;
        case 'path':
            return /\s/.test(t.value) ? `path:"${t.value}"` : `path:${t.value}`;
        case 'after':
            return `after:${t.value}`;
        case 'before':
            return `before:${t.value}`;
        case 'prop':
            // Round-trips any value parseQuery accepts: a substring, a `"quoted"` exact value, or a
            // numeric comparison (`price:>50`, where the operator is part of `value`).
            return `[${t.key}:${t.value}]`;
    }
}

// ---- suggestion derivation ----

// after:/before: need Recency on, since otherwise there is no date field to compare.
function availableOps(ctx: DeriveContext): typeof OPS {
    return ctx.dateFiltersEnabled ? OPS : OPS.filter(o => o.key !== 'after' && o.key !== 'before');
}

function opHint(o: { key: PillOp; hint: string }, ctx: DeriveContext): string {
    return o.key === 'after' || o.key === 'before' ? `${ctx.dateFieldLabel} ${o.hint}` : o.hint;
}

export function deriveSuggestions(text: string, ctx: DeriveContext): { ghost: string; sugg: SuggestState } {
    const last = (text.match(/(\S*)$/)?.[1]) ?? '';

    // An open `[…` block. Must run FIRST: inside a bracket the trailing word is a property key or
    // value, not an operator ("[pageType: t" does not summon `tag:`).
    const lastOpen = text.lastIndexOf('[');
    if (lastOpen > text.lastIndexOf(']') && !text.slice(lastOpen).startsWith('[[')) {
        // At `[price:` on a Number property, offer comparison operators instead of values.
        const inner = text.slice(lastOpen + 1);
        const ci = inner.indexOf(':');
        const bracketKey = (ci >= 0 ? inner.slice(0, ci) : inner).trim();
        const valuePart = ci >= 0 ? inner.slice(ci + 1) : null;
        if (valuePart !== null && valuePart.trim() === '' && ctx.suggester.isNumericKey(bracketKey)) {
            const head = text.slice(0, lastOpen);
            const ops: Array<{ o: '>' | '<' | '='; lbl: string }> = [
                { o: '>', lbl: 'greater than (incl.)' },
                { o: '<', lbl: 'less than (incl.)' },
                { o: '=', lbl: 'equal to' },
            ];
            const items: MenuItem[] = ops.map(({ o, lbl }) => ({
                type: 'text', accept: `${head}[${bracketKey}:${o}`, label: `[${bracketKey} ${o}`, hint: lbl,
            }));
            return { ghost: '', sugg: { open: true, kind: 'value', items, active: 0, hintRow: 'type a number' } };
        }

        const list = ctx.suggester.listSuggestions(text, 8)
            .filter(s => s.kind === 'field' || s.kind === 'fieldkey');
        const items: MenuItem[] = list.map(s => {
            // `fieldkey` rows are the intermediate `[key:` step.
            if (s.kind === 'fieldkey') {
                return { type: 'text', accept: s.accept, label: `[${s.value}`, hint: `${s.count} notes` };
            }
            // `field` rows are a complete `[key:value]`. Split on the first colon: a value can hold
            // `:`.
            const ci = s.value.indexOf(':');
            return {
                type: 'value', op: 'prop',
                key: s.value.slice(0, ci), value: s.value.slice(ci + 1),
                label: `[${s.value}]`, hint: `${s.count} notes`,
            };
        });
        return {
            ghost: list[0]?.ghost ?? '',
            sugg: { open: items.length > 0, kind: 'value', items, active: 0 },
        };
    }

    // Bare `#tag`: same menu and pill as `tag:`. `##` is not a tag.
    if (last.startsWith('#') && !last.startsWith('##')) {
        const list = ctx.suggester.listSuggestions(text, 8).filter(s => s.kind === 'tag');
        const items: MenuItem[] = list.map(s => ({
            type: 'value', op: 'tag', value: s.value, label: `#${s.value}`, hint: `${s.count} notes`,
        }));
        return {
            ghost: list[0]?.ghost ?? '',
            sugg: { open: items.length > 0, kind: 'value', items, active: 0 },
        };
    }

    // Operator-keyword stage: a trailing alpha run that prefixes an operator.
    if (/^[a-zA-Z]+$/.test(last)) {
        const matches = availableOps(ctx).filter(o => o.key.startsWith(last.toLowerCase()));
        if (matches.length) {
            return {
                ghost: matches[0].key.slice(last.length) + ':',
                sugg: {
                    open: true, kind: 'op', active: 0,
                    items: matches.map(o => ({ type: 'op', label: o.key + ':', hint: opHint(o, ctx), opKey: o.key })),
                },
            };
        }
    }

    // Value stage: a trailing `op:value` token.
    const tm = last.match(TOK_RE);
    if (tm) {
        const op = tm[1].toLowerCase() as PillOp;
        const val = tm[2];

        if (op === 'tag' || op === 'path') {
            const list = ctx.suggester.listSuggestions(text, 8).filter(s => s.kind === op);
            const items: MenuItem[] = list.map(s => ({
                type: 'value', op, value: s.value,
                label: op === 'tag' ? `#${s.value}` : s.value,
                hint: `${s.count} notes`,
            }));
            return {
                ghost: list[0]?.ghost ?? '',
                sugg: { open: items.length > 0, kind: 'value', items, active: 0 },
            };
        }

        // Recency is off: plain text to the parser too.
        if (!ctx.dateFiltersEnabled) {
            return { ghost: '', sugg: { open: false, kind: 'op', items: [], active: 0 } };
        }

        const presets = datePresets(op === 'after' ? 'after' : 'before').filter(p => p.value.startsWith(val));
        const items: MenuItem[] = presets.map(p => ({
            type: 'value', op, value: p.value, label: p.value, hint: p.label,
        }));
        const ghost = (val && presets[0]?.value.startsWith(val)) ? presets[0].value.slice(val.length) : '';
        return {
            ghost,
            sugg: { open: true, kind: 'value', items, active: 0, hintRow: 'type a date · YYYY, YYYY-MM or YYYY-MM-DD' },
        };
    }

    return { ghost: '', sugg: { open: false, kind: 'op', items: [], active: 0 } };
}

// Plain-text twin of PillQueryField.accept(). A finished filter gets a trailing space, so the next
// keystroke starts a new term.
export function acceptInto(text: string, item: MenuItem): string {
    if (item.type === 'text') return item.accept;
    const last = (text.match(/(\S*)$/)?.[1]) ?? '';
    const base = text.slice(0, text.length - last.length);
    if (item.type === 'op') return base + item.opKey + ':';
    // A prop value can hold spaces, so cut from the bracket, not the last word.
    const lb = text.lastIndexOf('[');
    const head = item.op === 'prop' && lb >= 0 ? text.slice(0, lb) : base;
    return head + serializeToken(item) + ' ';
}

// The iOS keyboard types curly quotes; the filter syntax only knows straight ones.
export function straightenQuotes(text: string): string {
    return text.replace(/[\u201c\u201d]/g, '"');
}

// Path globs are anchored, so a hand-typed folder (`path:Work`) must become `Work/*`
// to match anything. A value with a glob char is the user's own pattern, and one
// naming an indexable file is already an exact match.
function globPath(value: string): string {
    return /[*?]|\.(?:md|base)$/i.test(value) ? value : value.replace(/\/$/, '') + '/*';
}

// Plain-text twin of finalizeToken, for a finished path filter still in the text. Unfinished tokens
// (no space after them yet) are left alone.
export function normalizeTypedFilters(text: string): string {
    return straightenQuotes(text)
        .replace(/(^|\s)path:"([^"*?]+)"/gi, (_m, pre: string, v: string) => `${pre}path:"${globPath(v)}"`)
        .replace(/(^|\s)path:([^\s"*?]+)(?=\s)/gi, (_m, pre: string, v: string) => `${pre}path:${globPath(v)}`);
}

// ---- committing filters (shared by both inputs) ----

// The token at the end of the text: the last word, or a whole `path:"Daily notes"`.
export function trailingToken(text: string): string {
    return /(?:^|\s)(path:"[^"]*"?)$/i.exec(text)?.[1] ?? text.match(/\S*$/)![0];
}

// What filter (if any) one query token commits to:
//   tag:/path:/after:/before:value  → that op
//   #tag                            → a tag filter
//   [key:value] / [key>n]           → a prop filter
// An unclosed `[key:value` returns null, because parseQuery needs the `]` to bind.
export function pendingCommit(last: string): { op: PillOp; value: string; key?: string } | null {
    const tm = last.match(TOK_RE);
    if (tm && tm[2]) {
        const op = tm[1].toLowerCase() as PillOp;
        if (op === 'path' && /^"[^"]*$/.test(tm[2])) return null;   // `path:"Daily` still being typed
        const value = op === 'path' ? tm[2].replace(/^"(.*)"$/, '$1') : tm[2];
        return value ? { op, value } : null;
    }
    if (last.startsWith('#') && last.length > 1 && !last.startsWith('##')) {
        return { op: 'tag', value: last.slice(1) };
    }
    // Numeric comparison: operator required, colon optional, as in the parser. The value keeps the
    // operator (`>50`). Tried first, so the colon-less form binds.
    const cm = last.match(/^\[([^\]:[<>=]+?)\s*([<>=])\s*([^\]]*)\]$/);
    if (cm && cm[3].trim()) return { op: 'prop', key: cm[1].trim(), value: `${cm[2]}${cm[3].trim()}` };
    // Split on the FIRST colon: a value may hold `:`.
    const bm = last.match(/^\[([^\]:[]+):([^\]]*)\]$/);
    if (bm && bm[2].trim()) return { op: 'prop', key: bm[1].trim(), value: bm[2].trim() };
    return null;
}

// Gate on a value before it may become a chip. A date filter that doesn't parse, or with Recency
// off, would look active while its clause is dropped.
export function canCommit(op: PillOp, value: string, dateFiltersEnabled: boolean): boolean {
    if (op === 'after' || op === 'before') return dateFiltersEnabled && periodBoundsMs(value) !== null;
    return true;
}

export function finalizeToken(t: PillToken): PillToken {
    return t.op === 'path' ? { ...t, value: globPath(t.value) } : t;
}

// One query token: a bracket block (may hold spaces), or a run of non-space
// characters in which a "quoted span" may hold spaces (path:"Daily notes").
const QUERY_TOKEN = /\[[^\]]*\]|(?:[^\s"]|"[^"]*")+/g;
const TRAILING_TOKEN = /(\[[^\]]*\]|(?:[^\s"]|"[^"]*")+)$/;

// The plain-text field's commit rule: a finished filter followed by whitespace becomes a chip.
// Returns the chip and the text without it, or null when the trailing token isn't committable.
export function trailingCommit(text: string, dateFiltersEnabled: boolean): { token: PillToken; rest: string } | null {
    if (!/\s$/.test(text)) return null;
    const body = text.replace(/\s+$/, '');
    const m = body.match(TRAILING_TOKEN);
    if (!m) return null;
    // The token must start a word. `-[status:in progress]` otherwise matches from its
    // `[` and would commit as the opposite, positive filter; it stays as text.
    if (m.index! > 0 && !/\s/.test(body[m.index! - 1])) return null;
    const pc = pendingCommit(m[1]);
    if (!pc || !canCommit(pc.op, pc.value, dateFiltersEnabled)) return null;
    return { token: finalizeToken(pc), rest: body.slice(0, body.length - m[1].length) };
}

// Split a whole query string (a recent, a deep link) into chips and free text. Negations
// (`-tag:x`), anything uncommittable, and a token glued to other text stay in the text, as written.
export function splitQuery(raw: string, dateFiltersEnabled: boolean): { tokens: PillToken[]; text: string } {
    const tokens: PillToken[] = [];
    const kept: string[] = [];
    let from = 0;
    for (const m of raw.matchAll(QUERY_TOKEN)) {
        const end = m.index + m[0].length;
        if (/\S/.test((raw[m.index - 1] ?? ' ') + (raw[end] ?? ' '))) continue;
        const pc = pendingCommit(m[0]);
        if (!pc || !canCommit(pc.op, pc.value, dateFiltersEnabled)) continue;
        tokens.push(finalizeToken(pc));
        kept.push(raw.slice(from, m.index));
        from = end;
    }
    kept.push(raw.slice(from));
    return { tokens, text: kept.map(s => s.trim()).filter(Boolean).join(' ') };
}

// ---- filters still being typed ----

// `key`, then optionally an operator and a value: what follows the `[` of a filter.
// A key can't hold a space, so `[draft plan` is prose, not a filter.
const OPEN_BRACKET = new RegExp(`(?:^|[\\s\\]])-?\\[${TAG_CH}*\\s*(?:[:<>=][^\\]]*)?$`, 'u');
// `[key:]`, closed with no value yet.
const EMPTY_BRACKET = new RegExp(`(?:^|[\\s\\]])-?\\[${TAG_CH}+\\s*[:<>=]+\\s*\\]$`, 'u');
// A date typed out to a year, month or day. canCommit alone is too loose here: its
// Date.parse fallback accepts fragments (`2`, `202`), and differs by engine.
const WHOLE_DATE = /^"?\d{4}(?:-\d{2}(?:-\d{2}.*)?)?"?$/;
const OPEN_PATH_QUOTE = /(?:^|\s)path:"[^"]*$/i;

export interface HoldContext {
    dateFiltersEnabled: boolean;
    validateTag: (tag: string) => boolean;
}

// The text minus a filter still being typed at its end. An unfinished filter doesn't
// parse, so it would otherwise be searched (and embedded) as prose, or match nothing.
export function withoutPendingFilter(text: string, ctx: HoldContext): string {
    for (const re of [OPEN_BRACKET, EMPTY_BRACKET, OPEN_PATH_QUOTE]) {
        const m = re.exec(text);
        // Keep the boundary character the match may start with.
        if (m) return text.slice(0, m.index + (/^[\s\]]/.test(m[0]) ? 1 : 0));
    }
    const last = text.match(/\S*$/)![0];
    return isPendingToken(last, ctx) ? text.slice(0, text.length - last.length) : text;
}

function isPendingToken(last: string, ctx: HoldContext): boolean {
    if (last === '#') return true;
    const tm = last.match(TOK_RE);
    const op = tm?.[1].toLowerCase();
    // With Recency off after:/before: are plain text.
    if ((op === 'after' || op === 'before') && !ctx.dateFiltersEnabled) return false;
    if (tm && !tm[2]) return true;
    const pc = pendingCommit(last);
    if (!pc) return false;
    switch (pc.op) {
        case 'tag': return !ctx.validateTag(pc.value);
        case 'path': return globPath(pc.value) !== pc.value;
        case 'after':
        case 'before': return !WHOLE_DATE.test(pc.value) || !canCommit(pc.op, pc.value, ctx.dateFiltersEnabled);
        case 'prop': return false;
    }
}

// Which part of a query input's text is searched. Holds back a filter being typed,
// until the user asks for the text as it stands (Enter, a deep link, a recent).
export class FilterHold {
    private literal: string | null = null;

    constructor(private ctx: HoldContext) {}

    searchable(text: string): string {
        if (this.literal !== null) {
            // New words after the released text can hold a new filter. Adding to its last
            // word (`#` then `#tri`) is typing that filter again.
            const rest = text.startsWith(this.literal) ? text.slice(this.literal.length) : null;
            if (rest !== null && /^(?:\s|$)/.test(rest)) return this.literal + withoutPendingFilter(rest, this.ctx);
            this.literal = null;
        }
        return withoutPendingFilter(text, this.ctx);
    }

    // Search `text` as written from here on. False when nothing was being held.
    release(text: string): boolean {
        if (this.searchable(text) === text) return false;
        this.literal = text;
        return true;
    }
}

export function serializeQuery(tokens: PillToken[], text: string): string {
    const parts = tokens.map(t => serializeToken(t));
    if (text.trim()) parts.push(text.trim());
    return parts.join(' ');
}

// ---- the filter chip row (shared by both inputs) ----

export interface FilterChipOpts {
    validateTag: (tag: string) => boolean;
    isNumericKey: (key: string) => boolean;
    onRemove: (i: number) => void;
    // Clicking a chip's body (not its ×). Omit for no action.
    onSelect?: (i: number) => void;
}

// Committed filters, in their own row outside the query input. `selected` is the
// keyboard-highlighted chip, if any.
export function renderFilterChips(el: HTMLElement, tokens: PillToken[], selected: number | null, opts: FilterChipOpts): void {
    el.empty();
    tokens.forEach((t, i) => {
        const pill = el.createSpan({ cls: `seek-pill seek-pill-${t.op}` });
        if (i === selected) pill.addClass('is-selected');
        if (t.op === 'tag' && !opts.validateTag(t.value)) {
            pill.addClass('seek-pill-warn');
            pill.setAttr('aria-label', `No vault tag matches "${t.value}". Tag filtering is exact + hierarchical, so a sibling like "${t.value}s" won't match.`);
        }
        // Serializes fine but matches nothing, so flag it red.
        if (t.op === 'prop' && propPillNumericError(t.key, t.value, opts.isNumericKey)) {
            pill.addClass('seek-pill-error');
            pill.setAttr('aria-label', opts.isNumericKey(t.key ?? '')
                ? `"${t.value.replace(/^\s*[<>=]\s*/, '').trim()}" isn't a valid number — this filter currently matches nothing.`
                : `"${t.key}" isn't a Number property — set its type to Number in Obsidian to filter numerically. This filter currently matches nothing.`);
        }
        pill.createSpan({ cls: 'seek-pill-k', text: t.op === 'prop' ? `${t.key}:` : `${t.op}:` });
        pill.createSpan({ cls: 'seek-pill-v', text: t.value });
        const x = pill.createEl('button', { cls: 'seek-pill-x', text: '×' });
        x.setAttr('aria-label', 'remove filter');
        // Keep focus (and the keyboard) in the query input.
        pill.addEventListener('mousedown', e => e.preventDefault());
        x.addEventListener('click', e => { e.stopPropagation(); opts.onRemove(i); });
        if (opts.onSelect) pill.addEventListener('click', () => opts.onSelect?.(i));
    });
}

export class PillQueryField implements QueryInput {
    private tokens: PillToken[] = [];
    private ghost = '';
    private sugg: SuggestState = { open: false, kind: 'op', items: [], active: 0 };
    // Has the user deliberately engaged the open menu? An 'op' menu opens for ANY trailing word
    // that prefixes an operator ("a", "be"), so until engaged it must not take ↑/↓/Enter: Enter
    // after "what would be" must submit, not produce "what would before:". Value menus follow an
    // explicit `op:` and always take them. Tab always accepts.
    private menuEngaged = false;
    // Has ↑/↓ moved the result selection since the text last changed?
    private navigated = false;

    // Detects an iPad with a hardware keyboard, which gets desktop Enter behavior.
    private keyboard = new HardwareKeyboardDetector(Platform.isMobile);

    // Index of the pill highlighted from the keyboard, or null. The highlight is only a class: the
    // contenteditable KEEPS DOM focus while this is set, so keydowns still arrive here. Kept in
    // range by renderPills().
    private selectedPill: number | null = null;

    private hold: FilterHold;
    private rootEl: HTMLElement;
    private filtersEl: HTMLElement;
    private magEl: HTMLElement;
    private fieldEl: HTMLElement;
    private editEl: HTMLElement;
    private ghostEl: HTMLElement;
    private caretEl: HTMLElement;
    private placeholderEl: HTMLElement;
    private suggEl: HTMLElement;
    private suggLis: HTMLElement[] = [];

    constructor(
        parent: HTMLElement,
        readonly suggester: SuggestEngine,
        private cb: PillQueryFieldCallbacks,
        // Whether Recency is on, so after:/before: have a date field to compare.
        readonly dateFiltersEnabled = true,
        // Name of that date field, shown in the suggestion hints.
        readonly dateFieldLabel = 'created',
    ) {
        this.hold = new FilterHold({ dateFiltersEnabled, validateTag: tag => cb.validateTag(tag) });
        this.rootEl = parent.createDiv({ cls: 'seek-q' });
        this.filtersEl = parent.createDiv({ cls: 'seek-filters' });
        this.keyboard.start();

        this.magEl = this.rootEl.createDiv({ cls: 'seek-mag' });
        setIcon(this.magEl, 'search');

        this.fieldEl = this.rootEl.createDiv({ cls: 'seek-field' });

        const editWrap = this.fieldEl.createSpan({ cls: 'seek-editwrap' });
        this.editEl = editWrap.createSpan({ cls: 'seek-edit' });
        this.editEl.contentEditable = 'true';
        this.editEl.spellcheck = false;
        // Labels the mobile action key "Search". Pressing it only dismisses the keyboard (see
        // Enter).
        this.editEl.setAttribute('enterkeyhint', 'search');
        this.ghostEl = editWrap.createSpan({ cls: 'seek-ghost' });
        // Synthetic caret. An empty inline contenteditable collapses to 0×0, and iOS WKWebView
        // paints no caret into a zero-area box. CSS shows this bar only when the field is focused
        // and empty, and hides the native caret in that state so they never double up.
        this.caretEl = editWrap.createSpan({ cls: 'seek-caret' });
        this.placeholderEl = editWrap.createSpan({ cls: 'seek-ph', text: 'Search your vault…' });

        this.suggEl = this.rootEl.createEl('ul', { cls: 'seek-sugg' });
        this.suggEl.hide();
        // Keep the editable focused when interacting with the dropdown.
        this.suggEl.addEventListener('mousedown', e => e.preventDefault());

        this.editEl.addEventListener('input', () => this.refresh());
        this.editEl.addEventListener('keydown', e => this.onKeyDown(e));
        this.editEl.addEventListener('focus', () => this.rootEl.addClass('is-focused'));
        this.editEl.addEventListener('blur', () => {
            this.rootEl.removeClass('is-focused');
            // Drop the pill highlight with focus, so it can't strand on.
            this.clearPillSelection();
        });

        // A click anywhere in the query row focuses the editable. The listener is on the whole row,
        // because the magnifier and the padding are outside .seek-field and an empty
        // contenteditable is 0×0, so most taps would otherwise hit dead space.
        this.rootEl.addEventListener('mousedown', e => {
            const t = e.target as HTMLElement;
            if (t === this.editEl || this.editEl.contains(t)) return;
            if (t.closest('.seek-sugg')) return;
            // The empty space past the text is .seek-editwrap, which is not editable. Without
            // preventDefault the native mousedown anchors the selection there and clobbers our
            // caret: the field is focused but takes no typing. This also gives up click-drag from
            // here back into the text.
            if (t.closest('.seek-editwrap')) {
                e.preventDefault();
                this.editEl.focus();
                caretToEnd(this.editEl);
                return;
            }
            // The magnifier or padding: preventDefault stops the click from blurring the editable.
            e.preventDefault();
            this.editEl.focus();
            caretToEnd(this.editEl);
        });

        this.renderGhost();
        this.updatePlaceholder();
        // Also clears a stale .seek-sugg-open left on the parent.
        this.renderSugg();
    }

    focus(): void {
        this.editEl.focus();
        caretToEnd(this.editEl);
    }

    // On mobile this dismisses the soft keyboard.
    blur(): void {
        this.editEl.blur();
    }

    // Releases window listeners; the owning modal must call it on close.
    destroy(): void {
        this.keyboard.stop();
    }

    // Brightens the search glyph once the embedder is ready. The field stays editable either way.
    setModelReady(ready: boolean): void {
        this.magEl.toggleClass('is-ready', ready);
    }

    // Seed from a raw query string (a deep link, a recent). refresh() emits onQueryChange, which
    // schedules the search.
    setQuery(raw: string): void {
        const split = splitQuery(raw, this.dateFiltersEnabled);
        this.tokens = split.tokens;
        this.selectedPill = null;
        this.renderPills();
        this.editEl.textContent = split.text;
        this.hold.release(split.text);
        caretToEnd(this.editEl);
        this.refresh();
    }

    // ---- serialization: pills + free text → canonical query string ----

    private getQueryString(): string {
        return serializeQuery(this.tokens, this.hold.searchable(this.readText()));
    }

    private readText(): string {
        return this.editEl.textContent ?? '';
    }

    // Re-derive suggestions and ghost from the DOM, and emit the new query.
    private refresh(): void {
        // After a delete-to-empty, WebKit/iOS leaves residue in the contenteditable (a <br>, a
        // <div>, a "\n") that paints a phantom second line under `white-space: pre-wrap`. Assigning
        // textContent fires no 'input' event, so this can't re-enter. The trim gate leaves IME
        // composition alone, whose buffer is never empty.
        if (this.editEl.firstChild && this.readText().trim() === '') {
            this.editEl.textContent = '';
            if (activeDocument.activeElement === this.editEl) caretToEnd(this.editEl);
        }
        const text = this.readText();
        const d = deriveSuggestions(text, this);
        this.ghost = d.ghost;
        this.sugg = d.sugg;
        this.menuEngaged = false;
        this.navigated = false;
        this.renderGhost();
        this.renderSugg();
        this.updatePlaceholder();
        this.cb.onQueryChange(this.getQueryString());
    }

    // ---- accept / commit / remove ----

    private accept(item: MenuItem): void {
        if (item.type === 'op') {
            const text = this.readText();
            const last = (text.match(/(\S*)$/)?.[1]) ?? '';
            const base = text.slice(0, text.length - last.length);
            this.editEl.textContent = base + item.opKey + ':';
            caretToEnd(this.editEl);
            this.refresh();
        } else if (item.type === 'text') {
            // The accept string is the whole new text: a `[key:` or `[key:>` step that re-derives.
            this.editEl.textContent = item.accept;
            caretToEnd(this.editEl);
            this.refresh();
        } else {
            this.commit(item.op, item.value, item.key);
        }
    }

    private pendingCommit(last: string): { op: PillOp; value: string; key?: string } | null {
        return pendingCommit(last);
    }

    private canCommit(op: PillOp, value: string): boolean {
        return canCommit(op, value, this.dateFiltersEnabled);
    }

    // Commit a finished filter into a pill and strip its text from the editable.
    private commit(op: PillOp, value: string, key?: string): void {
        if (!this.canCommit(op, value)) return;
        // A `prop` value can hold spaces (`[place: New York`), so cut from its `[`, not the last
        // word.
        const text = this.readText();
        let cut: number;
        if (op === 'prop') {
            const lb = text.lastIndexOf('[');
            cut = lb >= 0 ? lb : text.length;
        } else {
            cut = text.length - trailingToken(text).length;
        }
        this.editEl.textContent = text.slice(0, cut);
        caretToEnd(this.editEl);
        this.tokens.push(finalizeToken({ op, value, key }));
        this.renderPills();
        this.refresh();
    }

    private removeToken(i: number): void {
        this.tokens.splice(i, 1);
        // The × can remove a pill while another is selected, which would leave a stale index.
        this.selectedPill = null;
        this.renderPills();
        this.editEl.focus();
        caretToEnd(this.editEl);
        this.refresh();
    }

    // ---- keyboard pill selection ----

    private selectPill(i: number): void {
        this.selectedPill = i;
        this.renderPills();
        // Keystrokes must keep reaching onKeyDown. Only if needed: a redundant focus() could nudge
        // the caret.
        if (activeDocument.activeElement !== this.editEl) this.editEl.focus();
    }

    // The caret is left where it was.
    private clearPillSelection(): void {
        if (this.selectedPill == null) return;
        this.selectedPill = null;
        this.renderPills();
    }

    // Keeps a neighbour selected, so repeated Backspace/Delete walks through the filters.
    private removeSelectedPill(): void {
        const i = this.selectedPill;
        if (i == null) return;
        this.tokens.splice(i, 1);
        this.selectedPill = this.tokens.length === 0 ? null : Math.min(i, this.tokens.length - 1);
        this.renderPills();
        this.editEl.focus();
        if (this.selectedPill == null) caretToEnd(this.editEl);
        this.refresh();
    }

    // ---- keyboard ----

    private onKeyDown(e: KeyboardEvent): void {
        // During IME composition Enter, Space and the arrows belong to the IME; acting on them
        // would submit or commit a half-composed pill. keyCode 229 covers WebKit, where the
        // composition-commit keydown can lack isComposing.
        if (e.isComposing || e.keyCode === 229) return;
        this.keyboard.observe(e);

        const text = this.readText();
        const last = trailingToken(text);
        const openSugg = this.sugg.open && this.sugg.items.length > 0;
        const accel = e.metaKey || e.ctrlKey;

        // With a pill selected, any other editing or navigation key drops the selection and then
        // does its usual job. Escape is excluded so its own handler can deselect without closing.
        const pillNavKey = e.key === 'ArrowLeft' || e.key === 'ArrowRight'
            || e.key === 'Backspace' || e.key === 'Delete' || e.key === 'Escape';
        if (this.selectedPill != null && !pillNavKey && !isModifierKey(e.key)) {
            this.clearPillSelection();
        }

        // An op menu owns the arrows only once engaged (see menuEngaged).
        const menuOwnsArrows = openSugg && (this.sugg.kind === 'value' || this.menuEngaged);
        if (e.key === 'ArrowDown') {
            e.preventDefault();
            if (menuOwnsArrows) { this.menuEngaged = true; this.sugg.active = Math.min(this.sugg.active + 1, this.sugg.items.length - 1); this.updateActive(); }
            else this.navigated = this.cb.onNavigate(1);
            return;
        }
        if (e.key === 'ArrowUp') {
            e.preventDefault();
            if (menuOwnsArrows) { this.menuEngaged = true; this.sugg.active = Math.max(this.sugg.active - 1, 0); this.updateActive(); }
            else this.navigated = this.cb.onNavigate(-1);
            return;
        }
        // ←/→ step across the pills, but only when the arrow has nowhere to go in the text: ←
        // enters pill mode only with the caret at the very start.
        if (e.key === 'ArrowLeft') {
            if (this.selectedPill != null) {
                e.preventDefault();
                this.selectPill(Math.max(0, this.selectedPill - 1));
                return;
            }
            if (this.tokens.length && caretAtStart(this.editEl)) {
                e.preventDefault();
                this.selectPill(this.tokens.length - 1);
                return;
            }
            return;
        }
        if (e.key === 'ArrowRight') {
            if (this.selectedPill != null) {
                e.preventDefault();
                const next = this.selectedPill + 1;
                if (next >= this.tokens.length) {
                    this.clearPillSelection();
                    caretToStart(this.editEl);
                } else {
                    this.selectPill(next);
                }
                return;
            }
            return;
        }
        if (e.key === 'Tab') {
            if (openSugg) { e.preventDefault(); this.accept(this.sugg.items[this.sugg.active]); return; }
            if (this.ghost) {
                e.preventDefault();
                this.editEl.textContent = text + this.ghost;
                caretToEnd(this.editEl);
                this.refresh();
                return;
            }
            return;
        }
        // Decided per event: a ⌘/Ctrl chord is always a hardware keyboard.
        const softKeyboard = e.key === 'Enter' && !this.keyboard.isHardware(e);
        if (e.key === 'Enter' && e.shiftKey && !e.ctrlKey && !e.metaKey && !softKeyboard) {
            e.preventDefault();
            this.cb.onInsertLink();
            return;
        }
        if (e.key === 'Enter') {
            // Soft keyboard: the "Search" key dismisses the keyboard to show the live results and
            // never opens the top hit. Shift+Search must land here too, or it types a line break
            // into the field.
            if (softKeyboard) {
                e.preventDefault();
                this.sugg = { open: false, kind: 'op', items: [], active: 0 };
                this.ghost = '';
                this.menuEngaged = false;
                this.renderGhost();
                this.renderSugg();
                const done = this.pendingCommit(last);
                if (done && this.canCommit(done.op, done.value)) this.commit(done.op, done.value, done.key);
                else if (this.hold.release(text)) this.cb.onQueryChange(this.getQueryString());
                this.blur();
                return;
            }
            // Accept the highlighted suggestion. ⌘/Ctrl+Enter means "open in new tab", so it skips
            // a value row. An op menu must be engaged (see menuEngaged).
            if (openSugg && (this.sugg.kind === 'op' ? this.menuEngaged : !accel)) {
                e.preventDefault();
                this.accept(this.sugg.items[this.sugg.active]);
                return;
            }
            const pc = this.pendingCommit(last);
            if (pc && !accel && this.canCommit(pc.op, pc.value)) {
                e.preventDefault();
                this.commit(pc.op, pc.value, pc.key);
                return;
            }
            e.preventDefault();
            // Text held back as an unfinished filter: search it as written, unless the user has
            // arrowed to a row, which Enter then opens.
            if (!accel && !this.navigated && this.hold.release(text)) {
                this.cb.onQueryChange(this.getQueryString());
                return;
            }
            this.cb.onSubmit(accel);
            return;
        }
        if (e.key === ' ') {
            // An uncommittable token (after:lastweek, an unclosed `[key:value`) lets the space
            // through.
            const pc = this.pendingCommit(last);
            if (pc && this.canCommit(pc.op, pc.value)) {
                e.preventDefault();
                this.commit(pc.op, pc.value, pc.key);
                return;
            }
            return;
        }
        if (e.key === 'Escape') {
            // The first Escape only deselects the pill; it must not also close the modal.
            if (this.selectedPill != null) {
                e.preventDefault();
                this.clearPillSelection();
                return;
            }
            if (this.sugg.open) {
                e.preventDefault();
                this.sugg = { open: false, kind: 'op', items: [], active: 0 };
                this.ghost = '';
                this.menuEngaged = false;
                this.renderGhost();
                this.renderSugg();
                return;
            }
            this.cb.onDismiss();
            return;
        }
        if ((e.key === 'Backspace' || e.key === 'Delete') && this.selectedPill != null) {
            e.preventDefault();
            this.removeSelectedPill();
            return;
        }
        // Highlight the last chip before deleting it, so nothing disappears without warning.
        if (e.key === 'Backspace' && caretAtStart(this.editEl) && this.tokens.length) {
            e.preventDefault();
            this.selectPill(this.tokens.length - 1);
            return;
        }
    }

    // ---- rendering ----

    private renderPills(): void {
        // A delete or seed can shrink the token list under a stale index.
        if (this.selectedPill != null && this.selectedPill >= this.tokens.length) {
            this.selectedPill = this.tokens.length ? this.tokens.length - 1 : null;
        }
        // CSS hides the synthetic caret while a chip owns the keyboard.
        this.rootEl.toggleClass('is-pill-selected', this.selectedPill != null);
        renderFilterChips(this.filtersEl, this.tokens, this.selectedPill, {
            validateTag: tag => this.cb.validateTag(tag),
            isNumericKey: k => this.suggester.isNumericKey(k),
            onRemove: i => this.removeToken(i),
            onSelect: i => this.selectPill(i),
        });
    }

    private renderGhost(): void {
        this.ghostEl.setText(this.ghost);
        this.ghostEl.toggle(this.ghost.length > 0);
        // The synthetic caret shows only with no text and no ghost. Every text or ghost change
        // comes through here.
        this.rootEl.toggleClass('is-empty-edit', !this.readText() && this.ghost.length === 0);
    }

    private updatePlaceholder(): void {
        this.placeholderEl.toggle(!this.readText());
    }

    private renderSugg(): void {
        this.suggLis = [];
        this.suggEl.empty();
        const open = this.sugg.open && this.sugg.items.length > 0;
        // The dropdown is absolutely positioned, so it adds no height and .modal-content's
        // overflow:hidden would clip it over a short result set. The class reserves height while
        // the menu is open.
        this.rootEl.parentElement?.toggleClass('seek-sugg-open', open);
        if (!open) {
            this.suggEl.hide();
            return;
        }
        if (this.sugg.hintRow) {
            this.suggEl.createEl('li', { cls: 'seek-sugg-hint', text: this.sugg.hintRow });
        }
        this.sugg.items.forEach((it, i) => {
            const li = this.suggEl.createEl('li', { cls: 'seek-sugg-item' + (i === this.sugg.active ? ' is-active' : '') });
            li.createSpan({ cls: 'seek-sugg-label', text: it.label });
            if (it.hint) li.createSpan({ cls: 'seek-sugg-meta', text: it.hint });
            // Hovering engages the menu (see menuEngaged).
            li.addEventListener('mouseenter', () => { this.menuEngaged = true; this.sugg.active = i; this.updateActive(); });
            li.addEventListener('click', () => this.accept(it));
            this.suggLis.push(li);
        });
        this.suggEl.show();
    }

    private updateActive(): void {
        this.suggLis.forEach((li, i) => li.toggleClass('is-active', i === this.sugg.active));
        this.suggLis[this.sugg.active]?.scrollIntoView({ block: 'nearest' });
    }
}
