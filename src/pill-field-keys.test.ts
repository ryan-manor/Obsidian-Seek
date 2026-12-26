// PillQueryField's Enter / Search-key handling of text held back as an unfinished
// filter, driven through a fake element (no jsdom in this suite).
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { PillQueryField } from './query-field';

type Listener = (e: unknown) => void;
class FakeEl {
    textContent = '';
    contentEditable = '';
    spellcheck = true;
    firstChild = null;
    parentElement = null;
    listeners: Record<string, Listener> = {};
    addEventListener(t: string, fn: Listener) { this.listeners[t] = fn; }
    createDiv() { return new FakeEl(); }
    createSpan(o?: { cls?: string }) { const e = new FakeEl(); if (o?.cls === 'seek-edit') edit = e; return e; }
    createEl() { return new FakeEl(); }
    blurred = false;
    blur() { this.blurred = true; }
    focus() {} empty() {} hide() {} show() {} toggle() {} toggleClass() {} addClass() {} removeClass() {}
    setText() {} setAttr() {} setAttribute() {} scrollIntoView() {}
}
let edit: FakeEl;

function boot(soft = false) {
    const queries: string[] = [];
    const cb = {
        onQueryChange: (q: string) => { queries.push(q); },
        onNavigate: vi.fn(() => true), onSubmit: vi.fn(), onInsertLink: vi.fn(), onDismiss: vi.fn(),
        validateTag: (t: string) => t === 'trips',
    };
    const suggester = { isNumericKey: () => false, listSuggestions: () => [] };
    const field = new PillQueryField(new FakeEl() as never, suggester as never, cb);
    (field as unknown as { keyboard: unknown }).keyboard = { observe() {}, isHardware: () => !soft, stop() {} };
    return {
        field, cb,
        type: (t: string) => { edit.textContent = t; edit.listeners.input({}); },
        key: (key: string, mods = {}) => edit.listeners.keydown({ key, metaKey: false, ctrlKey: false, preventDefault() {}, ...mods }),
        last: () => queries.at(-1),
    };
}

describe('PillQueryField with an unfinished filter', () => {
    beforeEach(() => {
        vi.stubGlobal('activeDocument', { createRange: () => ({ selectNodeContents() {}, collapse() {} }) });
        vi.stubGlobal('activeWindow', { getSelection: () => null });
        vi.stubGlobal('addEventListener', () => {});
    });
    afterEach(() => { vi.unstubAllGlobals(); });

    it('is held while typing; Enter searches it as written, a second Enter opens', () => {
        const h = boot();
        h.type('todo [zzz');
        expect(h.last()).toBe('todo');
        h.key('Enter');
        expect(h.last()).toBe('todo [zzz');
        expect(h.cb.onSubmit).not.toHaveBeenCalled();
        h.key('Enter');
        expect(h.cb.onSubmit).toHaveBeenCalledWith(false);
    });

    it('Enter opens the row the user arrowed to instead', () => {
        const h = boot();
        h.type('todo [zzz');
        h.key('ArrowDown');
        h.key('Enter');
        expect(h.last()).toBe('todo');
        expect(h.cb.onSubmit).toHaveBeenCalledTimes(1);
    });

    it('arrowing with no rows to select does not disable Enter', () => {
        const h = boot();
        h.cb.onNavigate.mockReturnValue(false);
        h.type('[zzz');
        h.key('ArrowDown');
        h.key('Enter');
        expect(h.last()).toBe('[zzz');
    });

    it('the soft Search key commits a folder filter, and searches other text as written', () => {
        const h = boot(true);
        h.type('todo path:Work');
        expect(h.last()).toBe('todo');
        h.key('Enter');
        expect(h.last()).toBe('path:Work/* todo');
        h.type('[zzz');
        h.key('Enter');
        expect(h.last()).toBe('path:Work/* [zzz');
        expect(edit.blurred).toBe(true);
    });

    it('Space commits a quoted folder only once the quote is closed', () => {
        const h = boot();
        h.type('todo path:"Daily');
        h.key(' ');
        h.type('todo path:"Daily notes');
        h.key(' ');
        expect(edit.textContent).toBe('todo path:"Daily notes');
        h.type('todo path:"Daily notes"');
        h.key(' ');
        expect(edit.textContent).toBe('todo ');
        expect(h.last()).toBe('path:"Daily notes/*" todo');
    });

    it('a seeded query is searched as written', () => {
        const h = boot();
        h.field.setQuery('[zzz');
        expect(h.last()).toBe('[zzz');
    });
});
