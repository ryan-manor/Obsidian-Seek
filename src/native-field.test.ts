// NativeQueryField against a fake input and just enough element surface to build
// (no jsdom in this suite). Covers the state flow: text in, chips + query out.
import { describe, it, expect } from 'vitest';
import type { App } from 'obsidian';
import { NativeQueryField, type NativeFieldContext } from './native-field';

const el = (): HTMLElement => {
    const e: Record<string, unknown> = {
        empty: () => {}, addClass: () => {}, setAttr: () => {}, addEventListener: () => {},
        createDiv: () => el(), createSpan: () => el(), createEl: () => el(),
    };
    return e as unknown as HTMLElement;
};

class FakeInput {
    value = '';
    placeholder = '';
    private listeners = new Set<() => void>();
    addEventListener(_: string, fn: () => void): void { this.listeners.add(fn); }
    removeEventListener(_: string, fn: () => void): void { this.listeners.delete(fn); }
    dispatchEvent(): boolean { for (const fn of this.listeners) fn(); return true; }
    blur(): void {}
    type(text: string): void { this.value = text; this.dispatchEvent(); }
}

function boot() {
    const input = new FakeInput();
    const queries: string[] = [];
    const ctx = {
        suggester: { isNumericKey: () => false, suggest: () => [], keys: () => [] },
        dateFiltersEnabled: true, dateFieldLabel: 'created', validateTag: () => true,
    } as unknown as NativeFieldContext;
    const field = new NativeQueryField(el(), {} as App, input as unknown as HTMLInputElement, ctx, q => queries.push(q));
    // Suggestions need a real SuggestEngine and are covered by suggest.test.ts.
    (field as unknown as { renderSuggestions: () => void }).renderSuggestions = () => {};
    return { input, field, last: () => queries[queries.length - 1] };
}

describe('NativeQueryField', () => {
    it('moves a finished filter out of the bar and keeps it in the query', () => {
        const { input, last } = boot();
        input.type('notes #ckg ');
        expect(input.value).toBe('notes ');
        expect(last()).toBe('tag:ckg notes');
    });

    it('waits for the closing quote when iOS types curly ones', () => {
        const { input, last } = boot();
        input.type('path:\u201cDaily ');
        expect(input.value).toBe('path:\u201cDaily ');
        input.type('path:\u201cDaily notes\u201d ');
        expect(input.value).toBe('');
        expect(last()).toBe('path:"Daily notes/*"');
    });

    it('commitPending finishes a trailing filter without the space, and leaves plain text alone', () => {
        const { input, field, last } = boot();
        input.type('path:Work');
        field.commitPending();
        expect(input.value).toBe('');
        expect(last()).toBe('path:Work/*');
        input.type('plan');
        field.commitPending();
        expect(input.value).toBe('plan');
    });

    it('setQuery replaces the previous chips', () => {
        const { input, field, last } = boot();
        input.type('#old ');
        field.setQuery('mint #ckg');
        expect(input.value).toBe('mint');
        expect(last()).toBe('tag:ckg mint');
    });

    it('stops listening after destroy', () => {
        const { input, field, last } = boot();
        input.type('a');
        field.destroy();
        input.type('b');
        expect(last()).toBe('a');
    });

    it('does not search a filter that is still being typed', () => {
        const { input, field, last } = boot();
        input.type('hong kong [pageType:pl');
        expect(last()).toBe('hong kong');
        input.type('[pageType:pl');
        expect(last()).toBe('');
        // The keyboard's action key searches it as written.
        field.commitPending();
        expect(last()).toBe('[pageType:pl');
    });

    it('setQuery searches the seeded text even if it looks unfinished', () => {
        const { field, last } = boot();
        field.setQuery('[draft');
        expect(last()).toBe('[draft');
    });
});
