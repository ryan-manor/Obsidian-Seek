// iPhone host for the search modal. Obsidian 1.16+ gives any SuggestModal a
// native search bar; a plain Modal gets none. This shell exists only to obtain
// that bar: SeekSearchModal still owns search, rows, recents and opening, and
// renders into the body we hand it.
//
// SuggestModal's own list is unused. It captures Enter at window level and acts
// on its selected suggestion, so we feed it one hidden placeholder and take the
// key back in selectSuggestion.

import { Platform, SuggestModal, type App } from 'obsidian';
import type { SeekSearchModal } from './search-modal';

// `has-native-chrome` is Obsidian's body class for the native interface being on.
export function useNativeSearch(): boolean {
    return Platform.isIosApp && Platform.isPhone
        && activeDocument.body.classList.contains('has-native-chrome');
}

export class SeekNativeModal extends SuggestModal<null> {
    constructor(app: App, private inner: SeekSearchModal) {
        super(app);
        this.modalEl.addClass('seek-native');
        this.resultContainerEl.hide();
        inner.attachNativeHost(this, this.modalEl.createDiv({ cls: 'seek-native-body' }));
    }

    onOpen(): void {
        void super.onOpen();
        this.inner.onOpen();
    }

    onClose(): void {
        this.inner.onClose();
        super.onClose();
    }

    getSuggestions(): null[] { return [null]; }
    renderSuggestion(): void {}
    onChooseSuggestion(): void {}

    // The keyboard's action key: commit a finished filter, then drop the keyboard
    // to browse the results, as the pill field does on mobile. Never opens the top hit.
    selectSuggestion(): void {
        this.inner.submitNative();
    }
}
