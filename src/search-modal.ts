// Seek search modal: a plain Modal with a debounced query, manual result rendering and its own
// keyboard model. The query field (PillQueryField) serializes pills and free text to the
// inline-filter string the search pipeline parses.

import { App, Modal, Notice, Platform, TFile, MarkdownView, MarkdownRenderer, Component, setIcon, type SuggestModal } from 'obsidian';
import type { ScoredChunk, SearchEntry, ClickEntry, SeekSettings, OpenMethod } from './types';
import type { RecentSearches } from './recents';
import { nextRecentIndex } from './recents';
import { MATCH_STRENGTH_MIN_NOTES } from './types';
import type { SearchOrchestrator } from './search';
import type { SeekLogger } from './logger';
import { ENGLISH_STOPWORDS } from './bm25';
import { buildHighlightRanges } from './highlight';
import { sanitizeSnippet } from './snippet';
import { buildPassageTerms, markPattern } from './passage';
import { nextWord } from './word-match';
import { matchSignals, matchStrength, scaledMatchStrength } from './dense-stats';
import { activeModelSpec } from './model-registry';
import { titleNavCoverage } from './fusion';
import { SuggestEngine } from './suggest';
import { PillQueryField, type QueryInput } from './query-field';
import { NativeQueryField } from './native-field';
import { landEditorForOpen } from './chunk-scroll';
import { decideOpenAt, type OpenDecision } from './open-position';
import {
    buildNoteLink,
    insertAnchor,
    insertLinkInEditor,
    isInsertableMarkdownFile,
    resolveInsertLinkSubpath,
} from './insert-link';
import { resultDate } from './result-date';

// Mobile waits longer: the query embed runs on the render thread there (an iframe shares the event
// loop), so every search fired while typing is costly.
const DEBOUNCE_MS = Platform.isMobile ? 400 : 150;

// Wake an idle GPU this long before the debounced search fires. The wake-up fades, so warming on
// the keystroke loses part of the gain, and warming too late delays the embed instead.
const GPU_WARM_LEAD_MS = 50;

// Idle time after the last keystroke before the plugin may drain catch-up indexing: the safest
// mobile window, with the app foreground and the user reading. Must exceed DEBOUNCE_MS so the
// search itself has run.
const CATCHUP_SETTLE_MS = 1500;

// After a failed model load, queries report that failure for this long before one
// tries the load again. Without it a device that can't load would retry per keystroke.
const MODEL_RETRY_MS = 10_000;

// The orchestrator scores the full candidate union whatever topK is, so MAX_RESULTS are fetched
// once. Rendering is the slow part (one markdown render per snippet), so rows are revealed a
// PAGE_SIZE window at a time on scroll.
const PAGE_SIZE = 10;
const MAX_RESULTS = 50;
// Reveal the next page this far (px) before the sentinel scrolls fully into
// view, so the rows are already painted by the time the user reaches them.
const REVEAL_MARGIN_PX = 300;

// Title-nav gate: a query whose title coverage reaches this is a known-item lookup, so the open
// lands at the top of the note instead of the matched chunk. Coverage (fusion.ts coverage()) is
// |query ∩ title| / |title|, and 0 unless every query token is in the title.
//
// 0.25 admits a single subject word against a four-word title ("chunking" -> "Seek Chunking
// Improvement Plan") and rejects 2 of 10 words. One word against a title of 5+ words still jumps to
// the passage; telling those apart needs term specificity (IDF), not a lower bar.
export const TITLE_NAV_COVERAGE_MIN = 0.25;

// The full open-position verdict for a result row: title-nav first, then the
// below-the-fold + distinct-section rule (open-position.ts).
export function resultOpenDecision(r: ScoredChunk, navTitleBoost: number): OpenDecision {
    return decideOpenAt(isTitleNav(r, navTitleBoost), r.start_line, r.open_signals);
}

// Title-nav alone. Inserted links (modal and seek:insert-link) use this rather
// than the open decision; see resolveInsertLinkSubpath.
export function isTitleNav(r: ScoredChunk, navTitleBoost: number): boolean {
    return titleNavCoverage(r, navTitleBoost) >= TITLE_NAV_COVERAGE_MIN;
}

// Scroll a just-opened leaf to the decision's landing (chunk-scroll.ts). Works on a background
// (active: false) leaf too.
export function scrollLeafForOpen(leaf: { view: unknown }, r: ScoredChunk, decision: OpenDecision): void {
    const view = leaf.view;
    if (view instanceof MarkdownView) landEditorForOpen(view.editor, decision.openAt, r.start_line);
}

// The file basename without extension. Not chunk.title, which is the "Note > H1 > H2" embed string.
function noteTitle(notePath: string): string {
    const base = notePath.split('/').pop() ?? notePath;
    return base.replace(/\.md$/i, '');
}

// Wrap every query-term hit in the RENDERED snippet in a <mark>. Runs over text nodes after
// MarkdownRenderer resolves: mark syntax in the snippet string would corrupt the markdown it lands
// in. `re` matches lowercased text (markPattern contract).
// Nodes are collected before mutation, because replaceChild during a live TreeWalker walk skips
// siblings. Uses ownerDocument so popout windows work.
function decorateSnippetMarks(root: HTMLElement, re: RegExp): void {
    const doc = root.ownerDocument;
    const walker = doc.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    const textNodes: Text[] = [];
    for (let n = walker.nextNode(); n; n = walker.nextNode()) textNodes.push(n as Text);
    for (const node of textNodes) {
        const s = node.nodeValue ?? '';
        const lower = s.toLowerCase();
        re.lastIndex = 0;
        let hit: [number, number] | null;
        let last = 0;
        let frag: DocumentFragment | null = null;
        while ((hit = nextWord(re, lower)) !== null) {
            const [from, to] = hit;
            frag ??= doc.createDocumentFragment();
            if (from > last) frag.appendChild(doc.createTextNode(s.slice(last, from)));
            const mark = doc.createElement('mark');
            mark.className = 'seek-snippet-mark';
            mark.textContent = s.slice(from, to);
            frag.appendChild(mark);
            last = to;
        }
        if (frag) {
            if (last < s.length) frag.appendChild(doc.createTextNode(s.slice(last)));
            node.parentNode?.replaceChild(frag, node);
        }
    }
}

// Embedder state when the modal opens. If not ready, the caller has started the load without
// awaiting it, so the modal can render and take input during the cold start.
export interface ModelStatus {
    ready: boolean;
    promise: Promise<void>;
    // Resolves once the model is loaded, reloading it if it has been unloaded since.
    ensure: () => Promise<void>;
}

// A reused result row. The click handler reads the live `data`/`rank`, so it never goes stale.
// `lastSnippet` and `lastCrumb` hold the markdown last rendered, to skip the costly async re-render
// when unchanged.
interface SeekResultRow {
    el: HTMLElement;
    titleEl: HTMLElement;
    breadcrumbEl: HTMLElement;
    snippetEl: HTMLElement;
    metaEl: HTMLElement;
    scoreEl: HTMLElement;
    keycapEl: HTMLElement;
    data: ScoredChunk;
    rank: number;
    lastSnippet: string;
    lastCrumb: string;
}

// Index-state banner between the query field and the results. The plugin supplies copy and tone
// (index-notice.ts IndexBannerSpec, which this mirrors so the UI module owns no policy).
export interface IndexBanner {
    message: string;
    tone: 'info' | 'warn';
    showAction: boolean;
    // Text-only search (text-only.ts): the model could not load, results are keyword matches. The
    // search glyph stays dimmed.
    textOnly?: boolean;
    // A button the plugin owns, shown when showAction is false (text-only: Retry). While run() is
    // pending the banner shows busyMessage with no button; once settled it is repainted from the
    // thunk, whatever the outcome.
    action?: { label: string; busyMessage: string; run: () => Promise<unknown> };
}

// Payload for the companion Seek Logger's onResultOpen callback. The companion derives everything
// eval-specific; the modal reports only what was opened, at what rank, and how.
export interface ResultOpenInfo {
    r: ScoredChunk;
    rank: number;
    titleNavOpen: boolean;
    newTab: boolean;
    openTarget: 'same' | 'tab' | 'split' | 'window';
    // Correlation key and dwell from the ClickEntry, so the companion does not re-derive them.
    searchId: string;
    dwellMs: number;
    openMethod: OpenMethod;
    // Open-position verdict (open-position.ts): where the result landed and why.
    decision: OpenDecision;
}

// headingCov / margin rounded for the click log and the seek:result-open relay;
// each field absent when the signal is (filter-only browse, unknown margin).
export function openSignalFields(r: ScoredChunk): { headingCov?: number; margin?: number } {
    const s = r.open_signals;
    if (!s) return {};
    return {
        headingCov: parseFloat(s.headingCov.toFixed(3)),
        ...(s.margin !== undefined && Number.isFinite(s.margin) && { margin: parseFloat(s.margin.toFixed(4)) }),
    };
}

// How a result was opened from the modal:
//   click      plain mouse click (desktop)
//   mod-click  ⌘/Ctrl+click → alt-open target
//   tap        touch tap on a result row (mobile)
//   enter      Enter on the selected row
//   mod-enter  ⌘/Ctrl+Enter → alt-open target
export type { OpenMethod };

export function openMethodFor(source: 'pointer' | 'key', accel: boolean, mobile: boolean): OpenMethod {
    if (source === 'key') return accel ? 'mod-enter' : 'enter';
    if (mobile && !accel) return 'tap';
    return accel ? 'mod-click' : 'click';
}

// A second open of the SAME result within this window is the same gesture (double-click, key
// repeat, click plus Enter), so it is neither re-opened nor re-logged.
export const DUPLICATE_OPEN_MS = 600;

// Admission gate for openResult. A plain open closes the modal, but the close is async, so once one
// has started every later open is a duplicate. Alt-opens keep the modal up for fan-out, so there
// only a repeat of the same chunk within DUPLICATE_OPEN_MS is dropped.
export class OpenGate {
    private plainStarted = false;
    private last: { chunkId: string; at: number } | null = null;

    admit(chunkId: string, newTab: boolean, now: number): boolean {
        if (this.plainStarted) return false;
        if (this.last && this.last.chunkId === chunkId && now - this.last.at < DUPLICATE_OPEN_MS) return false;
        this.last = { chunkId, at: now };
        if (!newTab) this.plainStarted = true;
        return true;
    }

    // A plain open that bailed (result no longer on disk) must re-arm the gate, or the modal locks.
    release(): void {
        this.plainStarted = false;
        this.last = null;
    }
}

export class SeekSearchModal extends Modal {
    private orchestrator: SearchOrchestrator;
    private logger: SeekLogger;
    private field: QueryInput | null = null;
    // Set on iPhone, where a SuggestModal shell owns the window and the native
    // search bar and this class only renders into it (see native-modal.ts).
    private nativeHost: SuggestModal<null> | null = null;
    // Built once on open; backs the field's value suggestions.
    private suggester: SuggestEngine | null = null;
    private resultsEl: HTMLElement | null = null;
    // Holds the index banner. CSS collapses it when empty.
    private bannerSlot: HTMLElement | null = null;
    // Result rows, reconciled in place across searches: no teardown means no flicker or scroll
    // reset. rows[0] is always rank 1.
    private rows: SeekResultRow[] = [];
    // Owns anything MarkdownRenderer spawns while rendering snippets. Loaded in onOpen, unloaded in
    // onClose.
    private markdownComponent: Component = new Component();
    // The vault's tags on open (lowercased, no `#`), to flag a `tag:` pill that binds to nothing.
    private vaultTagSet: Set<string> = new Set();
    private timer: number | null = null;
    private warmTimer: number | null = null;   // GPU warm-up ahead of `timer`
    private currentSearch = 0;
    private currentResults: ScoredChunk[] = [];
    // Driven by ↑/↓ and by mouse hover. Never exceeds shownCount - 1.
    private selectedIndex = 0;
    // Selection for the recent-search rows, which show only when there are no results. -1 = nothing
    // highlighted. Rebuilt by renderRecents, dropped by clearRows.
    private recentEls: { el: HTMLElement; query: string }[] = [];
    private recentIndex = -1;
    // Infinite scroll: only the first `shownCount` of `currentResults` exist as DOM rows. A
    // sentinel at the tail, watched by `revealObserver`, grows the window as it scrolls into view.
    private shownCount = 0;
    private sentinelEl: HTMLElement | null = null;
    private revealObserver: IntersectionObserver | null = null;
    // Set first in onClose. In-flight async work must check it before painting: otherwise it writes
    // into detached DOM or an unloaded markdownComponent, or creates an IntersectionObserver
    // nothing disconnects. Never reset, since every open constructs a new modal.
    private closed = false;
    // Click events reference this entry's searchId to correlate a click with its query.
    private latestSearchEntry: SearchEntry | null = null;
    private latestResultsShown: ScoredChunk[] = [];
    private latestSearchCompletedAt = 0;
    private openGate = new OpenGate();
    // Where an inserted link goes, taken when the modal opens.
    private insertView: MarkdownView | null = null;
    private insertFile: TFile | null = null;

    // Snippet highlight regex for the current query, cached so it isn't rebuilt per row. Every
    // window term gets the same <mark>, so its IDF resolver is a constant.
    private snippetMarkCache: { query: string; re: RegExp | null } | null = null;

    // True once checkIndexState() confirms zero indexed chunks; shows the onboarding screen. Stays
    // false on an unreadable store, so a warming index is never called "not indexed".
    private indexEmpty = false;

    // `modelReady` means the model has loaded once. It drives the glyph and the loading copy; it
    // does not mean the model is still resident (runSearch awaits awaitModel on every embedded
    // query).
    private modelReady: boolean;
    private modelReadyPromise: Promise<void>;
    private ensureModel: () => Promise<void>;
    private modelLoadError: { error: Error; at: number } | null = null;

    // Removes the mobile visualViewport listeners. Null when none were attached.
    private detachViewport: (() => void) | null = null;

    // true on open and each keystroke, false on query-settle and close. The plugin pauses or
    // triggers the catch-up drain on it.
    private onSearchActivity?: (active: boolean) => void;

    // Reports that a query embed is actually running, so indexing waits for the query to COMPLETE
    // and not just for typing to pause. Ref-counted via `inFlight`, so overlapping searches emit
    // one true/false pair.
    private onQueryInFlight?: (inFlight: boolean) => void;
    private inFlight = 0;

    // Debounce for onSearchActivity(false), separate from the search debounce.
    private settleTimer: number | null = null;

    constructor(
        app: App,
        orchestrator: SearchOrchestrator,
        logger: SeekLogger,
        modelStatus: ModelStatus,
        private settings: SeekSettings,
        onSearchActivity?: (active: boolean) => void,
        onQueryInFlight?: (inFlight: boolean) => void,
        // Live thunk for the index banner; null when there is nothing to report.
        private getIndexNotice?: () => IndexBanner | null,
        // Seed from a deep link (obsidian://seek?query=…), applied in onOpen.
        private initialQuery = '',
        // Recent-searches store. Null disables both capture and the resting-state rows.
        private recents: RecentSearches | null = null,
        // Callbacks for the companion Seek Logger plugin, relayed via workspace.trigger.
        // onSearchEvent fires once per settled search with the full shown list.
        private onSearchEvent?: (entry: SearchEntry, shown: ScoredChunk[]) => void,
        private onResultOpen?: (info: ResultOpenInfo) => void,
    ) {
        super(app);
        this.orchestrator = orchestrator;
        this.logger = logger;
        this.modelReady = modelStatus.ready;
        this.modelReadyPromise = modelStatus.promise;
        this.ensureModel = modelStatus.ensure;
        this.onSearchActivity = onSearchActivity;
        this.onQueryInFlight = onQueryInFlight;
    }

    // Render into a SuggestModal shell instead of our own window. The shell
    // forwards onOpen/onClose; this instance is never open()ed itself.
    attachNativeHost(host: SuggestModal<null>, body: HTMLElement): void {
        this.nativeHost = host;
        this.containerEl = host.containerEl;
        this.modalEl = host.modalEl;
        this.contentEl = body;
    }

    close(): void {
        if (this.nativeHost) this.nativeHost.close();
        else super.close();
    }

    // The native bar's action key.
    submitNative(): void {
        this.field?.commitPending?.();
        this.field?.blur();
    }

    private armSettle(): void {
        if (this.settleTimer != null) window.clearTimeout(this.settleTimer);
        this.settleTimer = window.setTimeout(() => {
            this.settleTimer = null;
            this.onSearchActivity?.(false);
        }, CATCHUP_SETTLE_MS);
    }

    onOpen(): void {
        this.insertView = insertAnchor(this.app);
        this.insertFile = this.insertView?.file ?? null;
        this.modalEl.addClass('seek-modal');
        this.containerEl.addClass('seek-modal-container');
        // Full-width shell with keyboard-aware height (see setupMobile and `.seek-mobile` in
        // styles.css).
        if (Platform.isMobile) this.modalEl.addClass('seek-mobile');
        // Tablets are Platform.isMobile too; `.seek-tablet` caps the width to a readable column.
        if (Platform.isTablet) this.modalEl.addClass('seek-tablet');
        // Load first: MarkdownRenderer registers snippet child-renderers against this component.
        this.markdownComponent.load();
        const { contentEl } = this;
        contentEl.empty();

        this.suggester = new SuggestEngine().build(this.app, this.settings);
        this.vaultTagSet = this.collectVaultTags();

        // Label for the date field that after:/before: compare. Date filters need Recency to be on.
        const dateFieldLabel = this.settings.recencyKey === 'modified' ? 'modified' : this.settings.createdProp;
        const dateFilters = this.settings.recencyEpsilon > 0;
        if (this.nativeHost) {
            this.field = new NativeQueryField(contentEl, this.app, this.nativeHost.inputEl,
                { suggester: this.suggester, dateFiltersEnabled: dateFilters, dateFieldLabel, validateTag: tag => this.tagBinds(tag) },
                q => this.scheduleSearch(q));
        } else {
            this.field = new PillQueryField(contentEl, this.suggester, {
                onQueryChange: q => this.scheduleSearch(q),
                onNavigate: dir => {
                    this.moveSelection(dir);
                    return this.currentResults.length > 0 || this.recentIndex >= 0;
                },
                onSubmit: newTab => this.openSelected(newTab),
                onInsertLink: () => this.insertSelectedLink(),
                onDismiss: () => this.close(),
                validateTag: tag => this.tagBinds(tag),
            }, dateFilters, dateFieldLabel);
        }
        if (!this.nativeHost) this.field.focus();

        // setQuery goes through scheduleSearch, the same path a keystroke takes.
        if (this.initialQuery.trim()) this.field.setQuery(this.initialQuery);

        this.bannerSlot = contentEl.createDiv({ cls: 'seek-banner-slot' });
        this.renderIndexBanner();

        this.resultsEl = contentEl.createDiv({ cls: 'seek-results' });
        this.renderEmpty();

        if (Platform.isMobile) this.setupMobile();

        // The native shell has no footer: every hint in it is a physical key.
        if (this.settings.showHotkeyHints && !this.nativeHost) this.buildFooter(contentEl);

        // The search glyph rests dimmed and brightens once the embedder is ready. No search is
        // triggered when the load resolves: a pending runSearch is awaiting the same model.
        this.field.setModelReady(this.modelReady && !this.getIndexNotice?.()?.textOnly);
        if (!this.modelReady) {
            this.modelReadyPromise.then(() => {
                if (this.closed) return;
                this.modelReady = true;
                // Resolved without a model = text-only: say so now, the banner painted at open
                // predates the failed load.
                this.renderIndexBanner();
                this.field?.setModelReady(!this.getIndexNotice?.()?.textOnly);
                if (!this.lastQuery.trim()) this.renderEmpty();
            }).catch(err => {
                if (this.closed) return;
                this.noteLoadError(err);
                // The glyph stays dimmed.
                if (!this.lastQuery.trim()) {
                    this.renderStatus(`Model load failed: ${err instanceof Error ? err.message : String(err)}`);
                }
            });
        }

        this.warmIndex();

        void this.checkIndexState();

        // Pause any catch-up drain. Last in onOpen, so a throw mid-setup can't leave the flag stuck
        // true, which would silently block all later catch-up.
        this.onSearchActivity?.(true);
    }

    // Prime the index caches now, so reading the saved frame and BM25 overlaps the model load and
    // the first keystrokes. On cold mobile warmCaches only loads snapshots (search.ts), so warm
    // again when the model is up, which may also build what had no snapshot. A no-op once the
    // caches are current.
    private warmIndex(): void {
        const warm = () => { void this.orchestrator.warmCaches('modal-open'); };
        warm();
        if (!this.modelReady) this.modelReadyPromise.then(warm).catch(() => { /* model-load failure already surfaced */ });
    }

    onClose(): void {
        // First, so any async completion racing this call already sees it.
        this.closed = true;
        // Closing with results showing counts as commitment: a snippet may have answered the
        // search. openResult's plain open also captures, and the MRU dedup makes the repeat a
        // no-op.
        if (this.currentResults.length > 0) this.captureRecent();
        if (this.timer != null) window.clearTimeout(this.timer);
        if (this.warmTimer != null) window.clearTimeout(this.warmTimer);
        if (this.settleTimer != null) { window.clearTimeout(this.settleTimer); this.settleTimer = null; }
        // Session over: let the plugin drain catch-up indexing.
        this.onSearchActivity?.(false);
        // A modal closed mid-query would leave the plugin's in-flight count above 0 and block
        // indexing forever, so force the false edge. endInFlight is guarded against a double end.
        if (this.inFlight !== 0) { this.inFlight = 0; this.onQueryInFlight?.(false); }
        this.detachViewport?.();
        this.detachViewport = null;
        this.field?.destroy?.();
        this.markdownComponent.unload();
        this.revealObserver?.disconnect();
        this.revealObserver = null;
        this.sentinelEl = null;
        this.shownCount = 0;
        this.rows = [];
        this.bannerSlot = null;
        this.contentEl.empty();
    }

    // Mobile-only wiring.
    //
    //  1. `vh` ignores the soft keyboard, so a vh-sized modal hides its results and footer behind
    //    it. The height is bound to window.visualViewport via --seek-vvh, which the `.seek-mobile`
    //    CSS reads.
    //
    //  2. Dragging the result list dismisses the keyboard, but only on `touchend`. Blurring resizes
    //    the viewport, and iOS cancels an in-flight scroll, or suppresses a click, when the
    //    geometry changes under it. So blurring on touchstart eats the first tap and on touchmove
    //    the first drag. A stationary tap never sets `dragged`, so it opens a result first try.
    private setupMobile(): void {
        let dragged = false;
        this.resultsEl?.addEventListener('touchmove', () => { dragged = true; }, { passive: true });
        this.resultsEl?.addEventListener('touchend', () => {
            if (dragged) this.field?.blur();
            dragged = false;
        }, { passive: true });

        // The native shell is sized in CSS from Obsidian's --keyboard-height.
        const vv = window.visualViewport;
        if (!vv || this.nativeHost) return;
        const apply = () => this.modalEl.style.setProperty('--seek-vvh', `${Math.round(vv.height)}px`);
        apply();
        vv.addEventListener('resize', apply);
        vv.addEventListener('scroll', apply);
        this.detachViewport = () => {
            vv.removeEventListener('resize', apply);
            vv.removeEventListener('scroll', apply);
        };
    }

    // The optional class on grp() marks a hint the container query in styles.css may drop when the
    // modal is narrow.
    private buildFooter(parent: HTMLElement): void {
        const foot = parent.createDiv({ cls: 'seek-foot' });
        const grp = (build: (g: HTMLElement) => void, cls?: string): void => {
            const g = foot.createSpan({ cls: cls ? `seek-foot-grp ${cls}` : 'seek-foot-grp' });
            build(g);
        };
        const kbd = (g: HTMLElement, key: string) => g.createEl('kbd', { text: key });
        grp(g => { kbd(g, '↑'); kbd(g, '↓'); g.createSpan({ text: ' navigate' }); });
        grp(g => { kbd(g, '↵'); g.createSpan({ text: ' open' }); });
        // The hint names the configured alt-open destination.
        const altLabel: Record<'tab' | 'split' | 'window', string> = {
            tab: ' new tab', split: ' new split', window: ' new window',
        };
        grp(g => { kbd(g, '⌘'); kbd(g, '↵'); g.createSpan({ text: altLabel[this.altOpenTarget()] }); }, 'seek-foot-grp-alt');
        grp(g => { kbd(g, 'tab'); g.createSpan({ text: ' fill autosuggest' }); }, 'seek-foot-grp-autosuggest');
        if (Platform.isMacOS) {
            grp(g => { kbd(g, '⇧'); kbd(g, '↵'); g.createSpan({ text: ' insert link' }); }, 'seek-foot-grp-insertlink');
        } else {
            grp(g => { kbd(g, 'Shift'); kbd(g, '↵'); g.createSpan({ text: ' insert link' }); }, 'seek-foot-grp-insertlink');
        }
        // A real action, not a hint: the click is also the user gesture that the clipboard write
        // needs on mobile WKWebView.
        grp(g => {
            const link = g.createEl('a', { cls: 'seek-foot-link', text: '⧉ copy link' });
            link.setAttr('role', 'button');
            link.addEventListener('click', () => void this.copySearchLink());
        });
        foot.createSpan({ cls: 'seek-foot-spacer' });
        grp(g => { kbd(g, 'esc'); g.createSpan({ text: ' close' }); });
    }

    // Copy an obsidian://seek deep link for the current query. The query must be percent-encoded,
    // or a `#tag` filter truncates the link at the URL fragment.
    private async copySearchLink(): Promise<void> {
        const query = this.lastQuery.trim();
        if (!query) { new Notice('Seek: type a search first'); return; }
        const url = `obsidian://seek?vault=${encodeURIComponent(this.app.vault.getName())}&query=${encodeURIComponent(query)}`;
        try {
            await navigator.clipboard.writeText(url);
            new Notice('Seek: search link copied');
        } catch {
            // The clipboard can reject; show the URL so it can be copied by hand.
            new Notice(url, 8000);
        }
    }

    // The last query string emitted by the field.
    private lastQuery = '';

    // The query that is scheduled, running, or on screen; null once it failed or was
    // cleared. Typing a filter leaves the query unchanged until the filter is finished,
    // so those keystrokes must not search again.
    private liveQuery: string | null = null;

    // False from a change of the query until its search lands: the rows on screen are the previous query's.
    private resultsLanded = false;
    // Enter came before the results did: open the top hit when they land. Any change to the query cancels it.
    private openOnLand: { newTab: boolean } | null = null;

    private resultsPending(): boolean {
        return this.liveQuery !== null && !this.resultsLanded;
    }

    private scheduleSearch(query: string, immediate = false): void {
        // A CHANGED query invalidates the selection: a mid-list index carried into a new result set
        // would make Enter open whatever sits at the old rank.
        if (query !== this.lastQuery) this.selectedIndex = 0;
        this.lastQuery = query;
        // Still an active session. Cleared queries count too, so clear-then-walk-away still
        // settles.
        this.onSearchActivity?.(true);
        this.armSettle();
        const trimmed = query.trim();
        // Before the return below: typing on cancels a waiting Enter even if the query is the same so far.
        this.openOnLand = null;
        if (trimmed && trimmed === this.liveQuery && !immediate) return;
        this.resultsLanded = false;
        this.liveQuery = trimmed || null;
        if (this.timer != null) window.clearTimeout(this.timer);
        if (this.warmTimer != null) window.clearTimeout(this.warmTimer);
        if (!trimmed) {
            // Invalidate any in-flight search too, or it would paint over the cleared state. Drop
            // the search context so a click can't reference results that aren't shown.
            this.currentSearch++;
            this.latestSearchEntry = null;
            this.renderEmpty();
            return;
        }
        const run = () => { void this.runSearch(trimmed); };
        if (immediate) run();
        else {
            this.warmTimer = window.setTimeout(() => this.orchestrator.warmEmbedder(), DEBOUNCE_MS - GPU_WARM_LEAD_MS);
            this.timer = window.setTimeout(run, DEBOUNCE_MS);
        }
    }

    private noteLoadError(e: unknown): void {
        this.modelLoadError = { error: e instanceof Error ? e : new Error(String(e)), at: Date.now() };
    }

    private async awaitModel(): Promise<void> {
        const failed = this.modelLoadError;
        if (failed && Date.now() - failed.at < MODEL_RETRY_MS) throw failed.error;
        try {
            await this.ensureModel();
        } catch (e) {
            this.noteLoadError(e);
            throw e;
        }
        this.modelLoadError = null;
        this.modelReady = true;
        if (!this.closed) this.field?.setModelReady(!this.getIndexNotice?.()?.textOnly);
    }

    private async runSearch(query: string): Promise<void> {
        const id = ++this.currentSearch;

        // Mobile unloads the model in the background or when idle, with this modal still open, so
        // ask on every query that will be embedded. A filter on its own needs no model.
        if (this.orchestrator.queryNeedsModel(query)) {
            if (this.modelReady) this.setSearching();
            else this.renderStatus('Loading model… your query will run as soon as it’s ready.');
            try {
                await this.awaitModel();
            } catch (e) {
                if (id !== this.currentSearch || this.closed) return;
                this.liveQuery = null;
                this.renderStatus(`Model load failed: ${e instanceof Error ? e.message : String(e)}`);
                return;
            }
            // Superseded or closed during the load: nothing left to paint.
            if (id !== this.currentSearch || this.closed) return;
        }

        this.beginInFlight();
        try {
            this.setSearching();
            const { results, entry } = await this.orchestrator.search(query, MAX_RESULTS);
            // Stale (a newer query landed) or closed mid-search; see `closed`.
            if (id !== this.currentSearch || this.closed) return;
            this.latestSearchEntry = entry;
            this.latestResultsShown = results;
            this.latestSearchCompletedAt = performance.now();
            // Before renderResults, so a paint throw can't drop the event. `results` is deeper than
            // SearchEntry.fusedTop50 unless verboseTrace is on.
            this.onSearchEvent?.(entry, results);
            this.resultsLanded = true;
            this.renderResults(results);
            const open = this.openOnLand;
            this.openOnLand = null;
            if (open && results.length > 0) this.openSelected(open.newTab);
        } catch (e) {
            this.logger.appendError('seek-search:query', e).catch(() => {});
            if (id !== this.currentSearch || this.closed) return;
            this.liveQuery = null;
            this.renderStatus(`Error: ${e instanceof Error ? e.message : String(e)}`);
        } finally {
            this.endInFlight();
        }
    }

    private beginInFlight(): void {
        if (this.inFlight++ === 0) this.onQueryInFlight?.(true);
    }
    private endInFlight(): void {
        if (this.inFlight > 0 && --this.inFlight === 0) this.onQueryInFlight?.(false);
    }

    private renderEmpty(): void {
        if (this.indexEmpty) { this.renderNoIndex(); return; }
        // Resting state: collapse to just the search bar, recents and any banner. The field
        // placeholder already says what to do, and a tall idle body disturbs the mobile
        // keyboard-aware layout.
        this.renderResting();
    }

    private renderResting(): void {
        if (!this.resultsEl) return;
        this.clearRows();
        this.currentResults = [];
        this.resultsEl.removeClass('is-loading');
        this.renderRecents();
    }

    // Recent searches, shown only in the resting state. A row re-runs its query through
    // field.setQuery, so a serialized `#tag`/`[k:v]` query becomes pills again.
    private renderRecents(): void {
        const items = this.recents?.list() ?? [];
        if (!this.resultsEl || items.length === 0) return;
        const box = this.resultsEl.createDiv({ cls: 'seek-recents' });
        items.forEach((q, i) => {
            const row = box.createDiv({ cls: 'seek-recent' });
            setIcon(row.createSpan({ cls: 'seek-recent-icon' }), 'history');
            row.createSpan({ cls: 'seek-recent-text', text: q });
            const remove = row.createSpan({ cls: 'seek-recent-remove' });
            setIcon(remove, 'x');
            remove.setAttr('aria-label', 'Remove from recent searches');
            remove.addEventListener('click', e => {
                e.stopPropagation(); // don't run the row's search
                this.recents?.remove(q);
                this.renderResting();
                this.field?.focus(); // the span click blurred the editable
            });
            row.addEventListener('click', () => this.applyRecent(q));
            // Hover and keyboard share one highlight (.is-selected), so two rows can't light up at
            // once.
            row.addEventListener('mousemove', () => {
                if (this.recentIndex !== i) { this.recentIndex = i; this.applyRecentSelection(); }
            });
            this.recentEls.push({ el: row, query: q });
        });
    }

    // Replace the results area with a single status line.
    private renderStatus(msg: string): void {
        if (!this.resultsEl) return;
        this.clearRows();
        this.currentResults = [];
        this.resultsEl.removeClass('is-loading');
        this.resultsEl.createDiv({ cls: 'seek-empty', text: msg });
    }

    // Probe whether anything is indexed. Run on open and again whenever the onboarding screen would
    // show, so a background build clears it without a reopen. A null count (store unreadable)
    // leaves the flag alone. Only the resting copy is repainted, never a live query.
    private async checkIndexState(): Promise<void> {
        const chunks = await this.orchestrator.indexedChunkCount();
        if (chunks == null || this.closed) return;
        const wasEmpty = this.indexEmpty;
        this.indexEmpty = chunks === 0;
        if (this.indexEmpty === wasEmpty) return;
        if (!this.lastQuery.trim()) this.renderEmpty();
    }

    // Onboarding state for an empty index, where no query can return anything.
    private renderNoIndex(): void {
        if (!this.resultsEl) return;
        this.clearRows();
        this.currentResults = [];
        this.resultsEl.removeClass('is-loading');
        const box = this.resultsEl.createDiv({ cls: 'seek-empty seek-noindex' });
        box.createDiv({ cls: 'seek-noindex-title', text: 'Your vault isn’t indexed yet' });
        box.createDiv({ cls: 'seek-empty-sub', text: 'Seek needs to build a search index before it can find anything.' });
        box.createEl('button', { cls: 'seek-noindex-btn mod-cta', text: 'Open Seek settings to index' })
            .addEventListener('click', () => this.openSeekSettings());
    }

    // `app.setting` is not in the public typings but is a stable runtime API. Close the modal first
    // so the two overlays don't stack.
    private openSeekSettings(): void {
        this.close();
        const setting = (this.app as unknown as {
            setting?: { open(): void; openTabById(id: string): void };
        }).setting;
        setting?.open();
        setting?.openTabById('seek');
    }

    // Paint or clear the index banner from the live thunk. Idempotent.
    private renderIndexBanner(): void {
        if (!this.bannerSlot) return;
        this.bannerSlot.empty();
        const notice = this.getIndexNotice?.();
        if (!notice) return;
        const banner = this.bannerSlot.createDiv({ cls: 'seek-index-banner' });
        banner.toggleClass('is-info', notice.tone === 'info');
        banner.createSpan({ cls: 'seek-index-banner-msg', text: notice.message });
        if (notice.showAction) {
            banner.createEl('button', { cls: 'seek-index-banner-btn mod-cta', text: 'Open settings' })
                .addEventListener('click', () => this.openSeekSettings());
        } else if (notice.action) {
            const action = notice.action;
            banner.createEl('button', { cls: 'seek-index-banner-btn mod-cta', text: action.label })
                .addEventListener('click', () => {
                    if (!this.bannerSlot) return;
                    this.bannerSlot.empty();
                    this.bannerSlot.createDiv({ cls: 'seek-index-banner is-info' })
                        .createSpan({ cls: 'seek-index-banner-msg', text: action.busyMessage });
                    const done = (): void => {
                        if (this.closed) return;
                        // A load error from before the retry must not answer for it.
                        this.modelLoadError = null;
                        this.renderIndexBanner();
                        this.field?.setModelReady(this.modelReady && !this.getIndexNotice?.()?.textOnly);
                        // Re-run what is on screen: it was ranked on keywords alone.
                        if (this.lastQuery.trim()) void this.runSearch(this.lastQuery);
                    };
                    action.run().then(done, done);
                });
        }
    }

    // Dim existing results in place, so a fast warm search shows no flash. A search with nothing on
    // screen gets the skeleton.
    private setSearching(): void {
        if (!this.resultsEl) return;
        if (this.rows.length > 0) this.resultsEl.addClass('is-loading');
        else this.renderSkeleton();
    }

    // Placeholder rows with a CSS shimmer. The shimmer animates `transform`, so it runs on the
    // compositor and keeps moving while a cold index build blocks the main thread. Rows carry
    // `.seek-result` so results swap in with no height jump.
    private renderSkeleton(): void {
        if (!this.resultsEl) return;
        this.clearRows();
        this.currentResults = [];
        this.resultsEl.removeClass('is-loading');
        const PLACEHOLDER_ROWS = 5;
        for (let i = 0; i < PLACEHOLDER_ROWS; i++) {
            const row = this.resultsEl.createDiv({ cls: 'seek-result seek-skeleton' });
            row.createDiv({ cls: 'seek-skeleton-line seek-skeleton-title' });
            row.createDiv({ cls: 'seek-skeleton-line seek-skeleton-path' });
        }
    }

    private clearRows(): void {
        this.rows = [];
        this.shownCount = 0;
        // Every non-resting render comes through here, so ↑/↓ never act on detached recent rows.
        this.recentEls = [];
        this.recentIndex = -1;
        // Unobserve first, so the observer isn't left holding a detached element.
        if (this.sentinelEl) this.revealObserver?.unobserve(this.sentinelEl);
        this.sentinelEl = null;
        this.resultsEl?.empty();
    }

    // metadataCache.getTags() is not in the public typings but is a stable runtime API.
    private collectVaultTags(): Set<string> {
        const cache = this.app.metadataCache as unknown as { getTags?: () => Record<string, number> };
        const raw = cache.getTags?.() ?? {};
        return new Set(Object.keys(raw).map(t => t.replace(/^#/, '').toLowerCase()));
    }

    // Does a `tag:` filter match any vault tag? Must use the matcher's hierarchical rule: exact or
    // a `parent/` prefix, so `meetings/1x1` does not match `meetings/1x1s`.
    private tagBinds(filterTag: string): boolean {
        const ft = filterTag.replace(/^#/, '').toLowerCase();
        for (const vt of this.vaultTagSet) {
            if (vt === ft || vt.startsWith(ft + '/')) return true;
        }
        return false;
    }

    // Reconcile the row pool against the new result set in place. Results arrive already deduped to
    // one per note.
    private renderResults(results: ScoredChunk[]): void {
        const container = this.resultsEl;
        if (!container) return;
        container.removeClass('is-loading');
        // ensureRow appends to the container, so leftover skeletons would sit above the results.
        container.querySelectorAll(':scope > .seek-skeleton').forEach(el => el.remove());
        this.currentResults = results;

        if (results.length === 0) {
            this.clearRows();
            // An empty index can't match anything, so "No notes match." would mislead. Re-probe in
            // the background, so a since-populated index clears the flag instead of reading "not
            // indexed" all session.
            if (this.indexEmpty) { this.renderNoIndex(); void this.checkIndexState(); return; }
            container.createDiv({ cls: 'seek-empty', text: 'No notes match.' });
            return;
        }
        // Results prove the index is populated.
        this.indexEmpty = false;

        container.querySelectorAll(':scope > .seek-empty').forEach(el => el.remove());

        // Only the first page is painted now; the rest reveal on scroll.
        this.shownCount = Math.min(PAGE_SIZE, results.length);
        for (let i = 0; i < this.shownCount; i++) {
            this.applyRow(this.ensureRow(i), results[i], i + 1);
        }
        while (this.rows.length > this.shownCount) {
            this.rows.pop()?.el.remove();
        }

        this.selectedIndex = Math.min(Math.max(0, this.selectedIndex), this.shownCount - 1);
        this.applySelection();
        this.updateSentinel();
    }

    // Grow the rendered window by at least one page, or up to `target` rows for a keyboard jump.
    private revealMore(target = 0): void {
        if (this.shownCount >= this.currentResults.length) return;
        const next = Math.min(
            Math.max(target, this.shownCount + PAGE_SIZE),
            this.currentResults.length,
        );
        for (let i = this.shownCount; i < next; i++) {
            this.applyRow(this.ensureRow(i), this.currentResults[i], i + 1);
        }
        this.shownCount = next;
        this.updateSentinel();
    }

    // Keep the sentinel last and observed while more rows remain; retire it once all are shown.
    private updateSentinel(): void {
        const container = this.resultsEl;
        if (!container) return;
        if (this.shownCount >= this.currentResults.length) {
            if (this.sentinelEl) {
                this.revealObserver?.unobserve(this.sentinelEl);
                this.sentinelEl.remove();
                this.sentinelEl = null;
            }
            return;
        }
        if (!this.sentinelEl) {
            this.sentinelEl = container.createDiv({ cls: 'seek-load-sentinel' });
        } else {
            container.appendChild(this.sentinelEl);
        }
        this.ensureRevealObserver();
        this.revealObserver?.observe(this.sentinelEl);
    }

    private ensureRevealObserver(): void {
        if (this.revealObserver || !this.resultsEl) return;
        // Observer callbacks fire async, so a cascade of reveals is paced at one page per frame.
        this.revealObserver = new IntersectionObserver(
            entries => { if (entries.some(e => e.isIntersecting)) this.revealMore(); },
            { root: this.resultsEl, rootMargin: `0px 0px ${REVEAL_MARGIN_PX}px 0px` },
        );
    }

    // Return the row at slot `i`, creating its DOM on first use. Clicks on a link inside the
    // snippet fall through to Obsidian's own handler.
    private ensureRow(i: number): SeekResultRow {
        const existing = this.rows[i];
        if (existing) return existing;

        const el = this.resultsEl!.createDiv({ cls: 'seek-result' });
        const top = el.createDiv({ cls: 'seek-result-top' });
        const row: SeekResultRow = {
            el,
            titleEl: top.createDiv({ cls: 'seek-result-title' }),
            // Parented to `el`, not `top`, so it gets its own line below the title.
            breadcrumbEl: el.createDiv({ cls: 'seek-result-path' }),
            snippetEl: el.createDiv({ cls: 'seek-result-snippet' }),
            metaEl: el.createDiv({ cls: 'seek-result-meta' }),
            scoreEl: el.createDiv({ cls: 'seek-result-score' }),
            keycapEl: el.createEl('kbd', { cls: 'seek-result-kbd', text: '↵' }),
            data: null as unknown as ScoredChunk,
            rank: i + 1,
            lastSnippet: '\0', // never equals a real snippet, so the first apply renders
            lastCrumb: '\0',
        };
        el.addEventListener('click', e => {
            if ((e.target as HTMLElement).closest('a')) return;
            // Shift+click links to THIS row. ⌘/Ctrl wins if both are held.
            if (e.shiftKey && !e.metaKey && !e.ctrlKey) {
                this.insertResultLink(row.data);
                return;
            }
            const accel = e.metaKey || e.ctrlKey;
            void this.openResult(row.data, this.rows.indexOf(row) + 1, accel,
                openMethodFor('pointer', accel, Platform.isMobile));
        });
        el.addEventListener('mousemove', () => {
            const idx = this.rows.indexOf(row);
            // Hover must NOT scroll: scrolling moves content under the still cursor, which fires a
            // synthetic mousemove on the next row, and the list creeps on its own.
            if (idx !== this.selectedIndex) { this.selectedIndex = idx; this.applySelection(false); }
        });
        this.rows[i] = row;
        return row;
    }

    private applyRow(row: SeekResultRow, r: ScoredChunk, rank: number): void {
        row.data = r;
        row.rank = rank;

        const title = noteTitle(r.note_path);
        if (row.titleEl.textContent !== title) row.titleEl.setText(title);

        // Heading-path breadcrumb: `› Agenda › Intern pgm`. Rendered as markdown so a heading that
        // is itself a link shows as one. The `› ` prefix also stops a heading that starts with
        // block markdown (`1.`, `#`) from being parsed as a list or heading.
        const crumb = (r.heading_path ?? []).map(s => `› ${s}`).join(' ');
        if (crumb !== row.lastCrumb) {
            row.lastCrumb = crumb;
            row.breadcrumbEl.empty();
            if (crumb) {
                // A fresh wrapper, so a late async append from a superseded render lands on a
                // detached node.
                const wrap = row.breadcrumbEl.createDiv();
                MarkdownRenderer.render(this.app, crumb, wrap, r.note_path, this.markdownComponent)
                    .catch(() => wrap.setText(crumb));
            }
        }
        row.breadcrumbEl.toggle(crumb.length > 0);

        const date = resultDate(r.metadata, this.settings.createdProp);
        const tags = r.metadata?.tags ?? [];
        const metaSig = (date ? `${date.label} ${date.date}` : '') + '|' + tags.join(',');
        if (row.metaEl.dataset.sig !== metaSig) {
            row.metaEl.dataset.sig = metaSig;
            row.metaEl.empty();
            if (date) {
                const c = row.metaEl.createSpan({ cls: 'seek-meta-created' });
                c.createSpan({ cls: 'seek-meta-lbl', text: `${date.label} ` });
                c.appendText(date.date);
            }
            if (date && tags.length) row.metaEl.createSpan({ cls: 'seek-meta-dot', text: '·' });
            for (const t of tags) row.metaEl.createSpan({ cls: 'seek-meta-tag', text: `#${t}` });
            row.metaEl.toggle(date !== null || tags.length > 0);
        }

        // Match % plus recency and title boost. Recency is never in the %; title is, but only for
        // models with a matchScale.
        const conf = r.ranking_signals.confidence;
        // A model with its own scale needs no corpus calibration (dense-stats.ts).
        const matchScale = activeModelSpec(this.settings).matchScale;
        const strength = matchScale
            ? scaledMatchStrength(matchSignals(r, this.settings.navTitleBoost), matchScale)
            : matchStrength(conf, r.ranking_signals.bm25, this.settings.denseWeight, r.lexicalOnly);
        // A filter-only query has nothing to match against.
        const hasTextQuery = (this.latestSearchEntry?.cleanedQuery ?? '').trim().length > 0;
        // Too few notes and the dense background is too sparse to calibrate. strength == null means
        // not calibrated yet, so the line stays hidden.
        const scoresMeaningful = !!matchScale || this.app.vault.getMarkdownFiles().length >= MATCH_STRENGTH_MIN_NOTES;
        if (this.settings.showScores && scoresMeaningful && hasTextQuery && strength != null) {
            // Both bonuses must read 0.00 when Off, by different routes: title_boost is stored
            // WEIGHTED, so titleNavCoverage divides the weight out and guards against 0/0 ("title
            // NaN"); recency is stored RAW for offline epsilon comparisons, so it is gated on
            // epsilon here.
            const titleStrength = titleNavCoverage(r, this.settings.navTitleBoost);
            const recencyStrength = this.settings.recencyEpsilon > 0 ? r.ranking_signals.recency : 0;
            const label = `Matching ${Math.round(strength * 100)}%`
                + ` · recency ${recencyStrength.toFixed(2)}`
                + ` · title ${titleStrength.toFixed(2)}`;
            if (row.scoreEl.textContent !== label) row.scoreEl.setText(label);
            row.scoreEl.show();
        } else {
            row.scoreEl.hide();
        }

        const snippet = sanitizeSnippet(r.snippet ?? '');
        if (snippet === row.lastSnippet) return;
        row.lastSnippet = snippet;
        row.snippetEl.empty();
        row.snippetEl.toggle(snippet.length > 0);
        if (!snippet) return;

        // A fresh wrapper, as for the breadcrumb.
        const wrapper = row.snippetEl.createDiv();
        MarkdownRenderer.render(this.app, snippet, wrapper, r.note_path, this.markdownComponent)
            .then(() => {
                const re = this.snippetMarkRe();
                if (re) decorateSnippetMarks(wrapper, re);
            })
            .catch(() => wrapper.setText(snippet));
    }

    // Same term prep as the window chooser in search.ts, so what gets marked is the vocabulary that
    // chose the window. Marks ignore term weights, hence the constant IDF.
    private snippetMarkRe(): RegExp | null {
        const query = this.latestSearchEntry?.cleanedQuery ?? '';
        if (this.snippetMarkCache?.query !== query) {
            this.snippetMarkCache = {
                query,
                re: query.trim() ? markPattern(buildPassageTerms(query, () => 0)) : null,
            };
        }
        return this.snippetMarkCache.re;
    }

    // ---- keyboard selection model ----

    private moveSelection(dir: 1 | -1): void {
        // The rows on screen belong to the previous query; moving would carry the index into the new ones.
        if (this.resultsPending()) return;
        // No live results: ↑/↓ walk the recent-search rows.
        if (this.currentResults.length === 0) { this.moveRecentSelection(dir); return; }
        const next = Math.min(Math.max(0, this.selectedIndex + dir), this.currentResults.length - 1);
        if (next === this.selectedIndex) return;
        // Reveal the next page before crossing the rendered edge.
        if (next >= this.shownCount) this.revealMore(next + 1);
        this.selectedIndex = next;
        this.applySelection();
    }

    // Paint the selected row and, when `scroll`, keep it in view. Not scrollIntoView, which would
    // also scroll the modal. Hover passes scroll=false (see the row's mousemove handler).
    private applySelection(scroll = true): void {
        this.rows.forEach((row, i) => {
            const sel = i === this.selectedIndex;
            row.el.toggleClass('is-selected', sel);
            row.keycapEl.toggle(sel);
        });
        if (!scroll) return;
        const list = this.resultsEl;
        const row = this.rows[this.selectedIndex];
        if (!list || !row) return;
        const rt = row.el.offsetTop;
        const rb = rt + row.el.offsetHeight;
        if (rt < list.scrollTop) list.scrollTop = rt - 6;
        else if (rb > list.scrollTop + list.clientHeight) list.scrollTop = rb - list.clientHeight + 6;
    }

    private openSelected(newTab: boolean): void {
        if (this.resultsPending()) { this.openOnLand = { newTab }; return; }
        // No live results: Enter re-runs the highlighted recent search, and newTab does not apply.
        if (this.currentResults.length === 0) { this.runSelectedRecent(); return; }
        const r = this.currentResults[this.selectedIndex];
        if (r) void this.openResult(r, this.selectedIndex + 1, newTab, openMethodFor('key', newTab, Platform.isMobile));
    }

    // ---- resting-state recent-search keyboard model ----

    private moveRecentSelection(dir: 1 | -1): void {
        const next = nextRecentIndex(this.recentIndex, dir, this.recentEls.length);
        if (next === this.recentIndex) return;
        this.recentIndex = next;
        this.applyRecentSelection();
    }

    // No scroll-into-view: the list is capped at RECENTS_CAP rows and never scrolls.
    private applyRecentSelection(): void {
        this.recentEls.forEach((r, i) => r.el.toggleClass('is-selected', i === this.recentIndex));
    }

    private runSelectedRecent(): void {
        const item = this.recentIndex >= 0 ? this.recentEls[this.recentIndex] : undefined;
        if (item) this.applyRecent(item.query);
    }

    private applyRecent(query: string): void {
        this.field?.focus();
        this.field?.setQuery(query);
    }

    // Coerced to 'tab' on mobile, which has no splits or popouts: a desktop choice can arrive via
    // synced data.json, and an iPad hardware keyboard can send ⌘↵.
    private altOpenTarget(): 'tab' | 'split' | 'window' {
        return Platform.isMobile ? 'tab' : this.settings.altOpenLocation;
    }

    // Shift+Enter: link to the selected result instead of opening it. Deliberately no alias (see
    // insert-link.ts).
    private insertSelectedLink(): void {
        if (this.resultsPending()) return;
        const r = this.currentResults[this.selectedIndex];
        if (r) this.insertResultLink(r);
    }

    // Shift+click passes its own row, which may differ from the keyboard selection.
    private insertResultLink(r: ScoredChunk): void {
        const file = this.app.vault.getAbstractFileByPath(r.note_path);
        if (!(file instanceof TFile) || !isInsertableMarkdownFile(file)) {
            new Notice('Seek: cannot insert a link to this result');
            return;
        }

        // Query names the note → bare [[Note]]; otherwise the section the row
        // shows → [[Note#Section]].
        const titleNav = isTitleNav(r, this.settings.navTitleBoost);
        const link = buildNoteLink(this.app, file, {
            subpath: resolveInsertLinkSubpath(r.heading_path, titleNav, file.basename),
            sourcePath: this.insertView?.file?.path,
        });

        const moved = (this.insertView?.file ?? null) !== this.insertFile;   // the pane shows another note now
        const result = moved ? { ok: false } : insertLinkInEditor(this.app, link, { view: this.insertView });
        if (!result.ok) {
            new Notice('Seek: open a note to insert the link into');
            return;
        }
        this.close();
    }

    // Called only on commitment (opening a result, or closing with results showing), never on
    // debounced keystroke prefixes. lastQuery is the serialized string, so pills round-trip.
    private captureRecent(): void {
        const q = this.lastQuery.trim();
        if (q) this.recents?.push(q);
    }

    private openDecision(r: ScoredChunk): OpenDecision {
        return resultOpenDecision(r, this.settings.navTitleBoost);
    }

    private async openResult(r: ScoredChunk, rank: number, newTab: boolean, method: OpenMethod): Promise<void> {
        // Drop a duplicate gesture before it opens or logs anything.
        if (!this.openGate.admit(r.chunk_id, newTab, performance.now())) return;
        try {
            await this.openAdmitted(r, rank, newTab, method);
        } catch (e) {
            // A failed open must not leave the gate latched, or every later pick is dropped.
            this.openGate.release();
            console.error('[seek] result open failed', e);
        }
    }

    private async openAdmitted(r: ScoredChunk, rank: number, newTab: boolean, method: OpenMethod): Promise<void> {
        // Before logging: a result whose file is gone is not an open.
        const file = this.app.vault.getAbstractFileByPath(r.note_path);
        if (!(file instanceof TFile)) { this.openGate.release(); return; }

        // Decided before the open, so the click log records the landing the user got.
        const decision = this.openDecision(r);
        const atTop = decision.openAt === 'top';

        // Emit before opening: the file-open switches workspace state and might cancel pending
        // work.
        this.emitClick(r, rank, decision, newTab, newTab ? this.altOpenTarget() : 'same', method);
        this.captureRecent();

        // A .base is a saved view, not editable text, so skip the highlight and scroll path. The
        // matched view name is the last heading_path entry (chunkBase puts it there); a base-level
        // chunk has none and opens the default view.
        if (file.extension === 'base') {
            const viewName = r.heading_path?.[r.heading_path.length - 1];
            const state: Record<string, unknown> = viewName ? { file: file.path, viewName } : { file: file.path };
            if (newTab) {
                const leaf = this.app.workspace.getLeaf(this.altOpenTarget());
                await leaf.setViewState({ type: 'bases', active: false, state });
                this.field?.focus();
                return;
            }
            const leaf = this.app.workspace.getLeaf(false);
            await leaf.setViewState({ type: 'bases', active: true, state });
            this.close();
            return;
        }

        // Native search-style highlight of the matched terms. A top-of-doc open must skip it: the
        // match eState scrolls to its first range, mid-doc, and would race the landing at the top.
        const eState = atTop ? undefined : await this.buildMatchHighlight(file, r);

        if (newTab) {
            // Open in a background leaf and KEEP the modal open and focused, so several results can
            // be opened in one session. `active: false` stops the leaf stealing focus (a popout
            // window may still take OS focus).
            const leaf = this.app.workspace.getLeaf(this.altOpenTarget());
            await leaf.openFile(file, { active: false, eState });
            scrollLeafForOpen(leaf, r, decision);
            this.field?.focus();
            return;
        }

        const leaf = this.app.workspace.getLeaf(false);
        await leaf.openFile(file, { eState });
        scrollLeafForOpen(leaf, r, decision);
        this.close();
    }

    // The ephemeral-state `match` payload core Search uses for its transient highlight. `matches`
    // are [from,to] char offsets into `content`, the full note text. This contract is not in the
    // public API. Returns undefined when there is nothing to highlight.
    // Every query-token occurrence in the chunk window is flashed, because the snippet's passage
    // may hold a later occurrence than the chunk's first.
    private async buildMatchHighlight(file: TFile, r: ScoredChunk): Promise<Record<string, unknown> | undefined> {
        if (r.start_line <= 0) return undefined;
        const tokens = (this.latestSearchEntry?.cleanedQuery ?? '')
            .toLowerCase().split(/\s+/).filter(Boolean);
        if (tokens.length === 0) return undefined;

        const content = await this.app.vault.cachedRead(file);

        // start_line is 1-based.
        let lineStart = 0;
        for (let i = 0; i < r.start_line - 1; i++) {
            const nl = content.indexOf('\n', lineStart);
            if (nl === -1) { lineStart = content.length; break; }
            lineStart = nl + 1;
        }
        // Bound the search to the chunk body, plus slack for the snippet's trailing context.
        const windowEnd = Math.min(content.length, lineStart + r.content.length + 200);

        // Ranges must be ascending and disjoint: the view's CodeMirror RangeSet mis-paints
        // out-of-order ranges.
        const matches = buildHighlightRanges(content, tokens, lineStart, windowEnd, ENGLISH_STOPWORDS);
        if (matches.length === 0) return undefined;
        return { match: { content, matches } };
    }

    private emitClick(r: ScoredChunk, rank: number, decision: OpenDecision, newTab: boolean, openTarget: 'same' | 'tab' | 'split' | 'window', openMethod: OpenMethod): void {
        const entry = this.latestSearchEntry;
        if (!entry) return; // stale render or no search context — drop
        const titleNavOpen = decision.reason === 'title-nav';
        const dwellMs = this.latestSearchCompletedAt > 0
            ? performance.now() - this.latestSearchCompletedAt
            : 0;
        const click: ClickEntry = {
            type: 'click',
            timestamp: new Date().toISOString(),
            searchId: entry.searchId,
            query: entry.query,
            chunk_id: r.rank_chunk_id ?? r.chunk_id,
            ...(r.rank_chunk_id && { displayChunkId: r.chunk_id }),
            note_path: r.note_path,
            rank,
            score: r.score,
            dense: r.ranking_signals.dense,
            bm25: r.ranking_signals.bm25,
            recency: r.ranking_signals.recency,
            title_boost: r.ranking_signals.title_boost,
            titleNavOpen,
            dwellMs: parseFloat(dwellMs.toFixed(0)),
            shownTop10: this.latestResultsShown.slice(0, 10).map(c => c.rank_chunk_id ?? c.chunk_id),
            openMethod,
            openAt: decision.openAt,
            openReason: decision.reason,
            startLine: r.start_line,
            ...openSignalFields(r),
        };
        // Fire-and-forget: click latency matters more than a guaranteed write.
        this.logger.append(click).catch(e => console.error('[seek] click log failed:', e));
        this.onResultOpen?.({ r, rank, titleNavOpen, newTab, openTarget, searchId: click.searchId, dwellMs: click.dwellMs, openMethod, decision });
    }
}
