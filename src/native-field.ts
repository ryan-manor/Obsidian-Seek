// The iPhone query input: a thin adapter over SuggestModal's inputEl, which Obsidian 1.16+ mirrors
// into a native (UIKit) search bar. That bar holds plain text only, so a finished filter moves out
// of it into the chip row, and suggestions are tappable chips.
//
// The native bar sends no key events and reports no caret, so Backspace and arrows can't reach the
// chips: each has its own × instead.

import type { App } from 'obsidian';
import {
    acceptInto, deriveSuggestions, FilterHold, normalizeTypedFilters, renderFilterChips,
    serializeQuery, splitQuery, straightenQuotes, trailingCommit,
    type DeriveContext, type PillToken, type QueryInput,
} from './query-field';

export interface NativeFieldContext extends DeriveContext {
    validateTag: (tag: string) => boolean;
}

export class NativeQueryField implements QueryInput {
    private tokens: PillToken[] = [];
    private filtersEl: HTMLElement;
    private chipsEl: HTMLElement;
    private hold: FilterHold;
    private readonly onInput = () => this.refresh();

    constructor(
        parent: HTMLElement,
        private app: App,
        private inputEl: HTMLInputElement,
        private ctx: NativeFieldContext,
        private onQueryChange: (query: string) => void,
    ) {
        this.hold = new FilterHold(ctx);
        this.filtersEl = parent.createDiv({ cls: 'seek-filters' });
        this.chipsEl = parent.createDiv({ cls: 'seek-chips' });
        inputEl.placeholder = 'Search your vault…';
        inputEl.addEventListener('input', this.onInput);
    }

    destroy(): void {
        this.inputEl.removeEventListener('input', this.onInput);
    }

    // SuggestModal focuses the native bar itself on open. This only matters if
    // Obsidian falls back to the web input.
    focus(): void {
        this.inputEl.focus();
    }

    // Drop the keyboard. The native bar isn't a DOM element, so blurring inputEl
    // does nothing to it, and there is no public call for this. `blurSearch` is
    // the message Obsidian posts itself; fully guarded, so if it changes the
    // keyboard simply stays up.
    blur(): void {
        this.inputEl.blur();
        try {
            (this.app as unknown as {
                nativeChrome?: { searchField?: { handler?: { postMessage?(m: unknown): void } } };
            }).nativeChrome?.searchField?.handler?.postMessage?.({ blurSearch: true });
        } catch (e) {
            console.warn('[seek] could not dismiss the native search keyboard', e);
        }
    }

    // The native bar draws its own glyph, so there is nothing to brighten.
    setModelReady(_ready: boolean): void {}

    // A whole query (a recent, a deep link): filters become chips, the rest goes in the bar.
    setQuery(raw: string): void {
        const split = splitQuery(straightenQuotes(raw), this.ctx.dateFiltersEnabled);
        this.tokens = split.tokens;
        this.renderFilters();
        this.hold.release(split.text);
        this.setText(split.text);
    }

    // The input event both re-runs our refresh and makes Obsidian copy the new
    // value into the native bar.
    private setText(text: string): void {
        this.inputEl.value = text;
        this.inputEl.dispatchEvent(new Event('input', { bubbles: true }));
    }

    private refresh(): void {
        const text = straightenQuotes(this.inputEl.value);
        const done = trailingCommit(text, this.ctx.dateFiltersEnabled);
        if (done) {
            // Re-enters refresh through setText's input event with the filter cut.
            this.tokens.push(done.token);
            this.renderFilters();
            this.setText(done.rest);
            return;
        }
        this.renderSuggestions(text);
        this.onQueryChange(serializeQuery(this.tokens, normalizeTypedFilters(this.hold.searchable(text))));
    }

    commitPending(): void {
        const text = straightenQuotes(this.inputEl.value);
        if (trailingCommit(text + ' ', this.ctx.dateFiltersEnabled)) this.setText(text + ' ');
        // Not a filter after all: search it as written.
        else if (this.hold.release(text)) this.refresh();
    }

    private removeToken(i: number): void {
        this.tokens.splice(i, 1);
        this.renderFilters();
        this.refresh();
    }

    private renderFilters(): void {
        renderFilterChips(this.filtersEl, this.tokens, null, {
            validateTag: tag => this.ctx.validateTag(tag),
            isNumericKey: k => this.ctx.suggester.isNumericKey(k),
            onRemove: i => this.removeToken(i),
        });
    }

    private renderSuggestions(text: string): void {
        this.chipsEl.empty();
        const { sugg } = deriveSuggestions(text, this.ctx);
        if (!sugg.open) return;
        for (const item of sugg.items) {
            const chip = this.chipsEl.createDiv({ cls: 'seek-chip', text: item.label });
            chip.setAttr('role', 'button');
            // Keep whatever holds focus (and so the keyboard) where it is.
            chip.addEventListener('mousedown', e => e.preventDefault());
            // A finished filter comes back with a trailing space, which refresh
            // then commits to a chip.
            chip.addEventListener('click', () => this.setText(acceptInto(this.inputEl.value, item)));
        }
    }
}
