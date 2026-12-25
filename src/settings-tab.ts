// Seek's Settings tab. Built from Obsidian `Setting` rows plus a few DOM helpers, styled only
// from theme CSS variables (styles.css). Hidden settings with defaults only (types.ts
// DEFAULT_SETTINGS) are deliberately not surfaced here.

import { parseProgress, type IndexProgress } from './reindex-progress';
import { resumeDone } from './reindex-job';
import { App, PluginSettingTab, Setting, Notice, setIcon } from 'obsidian';
import type SeekPlugin from './main';
import type { IndexStats, ModelStatus } from './main';
import { ACTIVE_MODEL_SPEC } from './model-registry';
import type { AltOpenLocation, Device, SidecarIndexLocation } from './types';
import { DEFAULT_SETTINGS, MATCH_STRENGTH_MIN_NOTES } from './types';
import { activeModelSpec, modelSizeMB } from './model-registry';
import {
    getBackendOverride, setBackendOverride, isWebgpuDemoted, clearWebgpuDemoted, androidWebviewTooOld, ANDROID_MIN_WEBVIEW_FOR_WEBGPU,
    type BackendChoice,
} from './platform';
import { computeNowLine, textOnlySettingDesc, TEXT_ONLY_SETTING_NAME, TEXT_ONLY_RETRY_LABEL, TEXT_ONLY_RETRYING_MSG } from './text-only';
import { enumerateDatePropertyNames } from './prop-types';
import { deviceKindLabel, type ReindexJob } from './reindex-job';

// How long a resume may sit in the pre-embed reconcile before the row says "Resuming…". It is
// usually quick, so this avoids a flash of that label.
const RESUME_LABEL_DELAY_MS = 3000;


// Copy for the line under the reindex progress bar, so a slow CPU run doesn't look like a hang.
// `backend` is the device the model actually loaded on (plugin.activeBackend), not the request.
// Why a device is on CPU belongs to the compute control.
function backendLine(backend: Device | null, engine: 'ort' | 'wgsl' | null = null): string {
    if (backend === null) return 'Loading the model…';
    if (engine === 'wgsl') return 'Indexing on GPU (Seek engine)';
    return backend === 'webgpu' ? 'Indexing on GPU (WebGPU)' : 'Indexing on CPU';
}

const GITHUB_URL = 'https://github.com/ryan-manor/Obsidian-Seek';
const X_URL = 'https://x.com/tooape';
const DOCS_URL = 'https://publish.obsidian.md/rmm/Seek+Documentation/About+Seek';

// Inline path because Obsidian's bundled Lucide has no X/Twitter icon (see brandLink).
const X_LOGO_PATH = 'M18.244 2.25h3.308l-7.227 8.26 8.502 11.24H16.17l-5.214-6.817L4.99 21.75H1.68l7.73-8.835L1.254 2.25H8.08l4.713 6.231zm-1.161 17.52h1.833L7.084 4.126H5.117z';

// ISO-8601 stamp (YYYY-MM-DD HH:MM) in local time.
function fmtStamp(iso: string): string {
    const d = new Date(iso);
    const p = (n: number) => String(n).padStart(2, '0');
    return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`;
}


// ---- segmented (pill) stages ------------------------------------------------------
type Stage = 'Off' | 'Default' | 'High';

// Stages for navTitleBoost. Default sits where ranking gains level off at the Default search
// strategy; High still helps the keyword-weighted one. Persisted off-grid values snap to the
// nearest stage.
const TITLE_STAGES: Stage[] = ['Off', 'Default', 'High'];
const TITLE_VALUE: Record<Stage, number> = { Off: 0, Default: 0.15, High: 0.25 };
function titleStageOf(v: number): Stage {
    let best: Stage = 'Default';
    for (const stage of TITLE_STAGES) {
        if (Math.abs(TITLE_VALUE[stage] - v) < Math.abs(TITLE_VALUE[best] - v)) best = stage;
    }
    return best;
}

// {recencyEpsilon, recencyHalfLifeDays} stages (see types.ts). ε <= 0 is Off, otherwise the
// nearer stage by ε wins.
//
// High's half-life is SHORTER than Default's on purpose: ε is the budget, but the half-life
// decides how much of it is spent within the age range a query spans, so a longer one makes High
// inert on a dated series. Don't go much shorter than 90 either: fresh notes then outrank topical
// results on queries nothing matches well. High is an opt-in lean, not a tiebreaker.
const RECENCY_VALUE: Record<Stage, { eps: number; hl: number }> = {
    Off: { eps: 0, hl: 180 },
    Default: { eps: 0.04, hl: 180 },
    High: { eps: 0.1, hl: 90 },
};
function recencyStageOf(eps: number): Stage {
    if (eps <= 0) return 'Off';
    return Math.abs(eps - RECENCY_VALUE.Default.eps) <= Math.abs(eps - RECENCY_VALUE.High.eps) ? 'Default' : 'High';
}

// Search strategy maps denseWeight onto two stages. Default reads DEFAULT_SETTINGS so it can't
// drift from the shipped value. Any other persisted value shows as the nearer stage.
type Strategy = 'Default' | 'Keyword weighted';
const STRATEGIES: Strategy[] = ['Default', 'Keyword weighted'];
const STRATEGY_VALUE: Record<Strategy, number> = { Default: DEFAULT_SETTINGS.denseWeight, 'Keyword weighted': 0.65 };
function strategyOf(denseWeight: number): Strategy {
    const d = (k: Strategy) => Math.abs(STRATEGY_VALUE[k] - denseWeight);
    return d('Keyword weighted') < d('Default') ? 'Keyword weighted' : 'Default';
}

export class SeekSettingTab extends PluginSettingTab {
    // Async snapshots, loaded once per tab open.
    private stats: IndexStats | null = null;
    private modelStatus: ModelStatus | null = null;
    private loading = false;
    // UI state that must survive the display() re-renders.
    private advancedOpen = false;
    private indexAdvancedOpen = false;
    // Reindex state machine:
    //   running  -> Pause, the pass returns paused -> 'paused'
    //   paused   -> Resume -> 'resuming' (drains the remainder via catch-up)
    //   resuming -> drained -> 'idle'
    private reindexPhase: 'idle' | 'confirm' | 'running' | 'paused' | 'resuming' = 'idle';
    private reindexDone = 0;
    private reindexTotal = 0;
    // Live-progress DOM refs, repointed on each display() so onProgress always paints the
    // current nodes.
    private progressFillEl: HTMLElement | null = null;
    private progressLabelEl: HTMLElement | null = null;
    // Defers the "Resuming…" label, see RESUME_LABEL_DELAY_MS.
    private resumeLabelTimer: number | null = null;
    private progressBackendEl: HTMLElement | null = null;     // "Indexing on GPU/CPU" line under the bar
    private notePart: IndexProgress['part'] = null;   // position inside a large note, while one is embedding
    private resumeProgressed = false;     // first embed progress of the resume has arrived
    private resumeSlow = false;                 // RESUME_LABEL_DELAY_MS elapsed with no resume progress yet
    private pausing = false;            // Pause clicked; waiting for the pass to stop (→ button "Pausing…")
    // A rebuild another device started that this one can continue (reindex-job.ts).
    // Fetched with the other per-open snapshots; null = none / not yet loaded.
    private peerJob: { job: ReindexJob; deviceId: string } | null = null;
    // No byte progress is available for the download.
    private modelDownloading = false;
    // Two-step delete, so a ~100 MB cache wipe can't fire on a single click.
    private modelDeleteConfirm = false;
    private modelDeleting = false;

    constructor(app: App, private plugin: SeekPlugin) {
        super(app, plugin);
    }

    display(): void {
        if (!this.stats && !this.loading) void this.loadData();

        // Adopt the plugin's paused latch if idle, e.g. when the tab is reopened after a pause. A
        // live run or resume already owns the phase.
        if (this.reindexPhase === 'idle' && this.plugin.isIndexPaused) {
            this.reindexPhase = 'paused';
            // A pause restored after a reload has no live counts; take them from the job.
            const job = this.plugin.reindexJob;
            if (job && this.reindexTotal === 0) { this.reindexDone = job.done; this.reindexTotal = job.total; }
        }

        // A rebuild job draining without us (restarted on foreground, or the tab was
        // reopened mid-resume): show it, with its Pause.
        const liveJob = this.plugin.reindexJob;
        if (this.reindexPhase === 'idle' && !this.plugin.isIndexing && liveJob?.state === 'running') {
            this.reindexPhase = 'resuming';
            this.resumeProgressed = true;
            this.reindexDone = liveJob.done;
            this.reindexTotal = liveJob.total;
        }
        this.plugin.onReindexJobProgress = (msg) => this.onJobProgress(msg);

        const { containerEl } = this;
        containerEl.empty();
        containerEl.addClass('seek-settings');

        this.renderIndex(containerEl);
        this.renderRelevance(containerEl);
        this.renderDisplay(containerEl);
        this.renderModel(containerEl);
        this.renderReset(containerEl);
        this.renderAbout(containerEl);
    }

    // All interaction-driven re-renders go through here: display() empties the container, which
    // resets the scroll position and yanks the user away from the control they tapped.
    private rerender(): void {
        const scroller = this.findScroller();
        const top = scroller ? scroller.scrollTop : 0;
        this.display();
        if (scroller) scroller.scrollTop = top;
    }

    // Nearest scrollable ancestor. Detected by overflow, because the container differs between
    // desktop and mobile. Null if nothing scrolls.
    private findScroller(): HTMLElement | null {
        let el: HTMLElement | null = this.containerEl;
        while (el) {
            if (el.scrollHeight > el.clientHeight + 1 && getComputedStyle(el).overflowY !== 'visible') return el;
            el = el.parentElement;
        }
        return null;
    }

    // Drop the per-open snapshots so the next open re-fetches.
    hide(): void {
        this.stats = null;
        this.modelStatus = null;
        this.modelDeleteConfirm = false;
        this.resetConfirm = false;
        // Don't let the timer re-render a closed tab. The reindex itself runs on in the plugin.
        this.clearResumeTimer();
        this.plugin.onReindexJobProgress = null;
        if (this.reindexPhase === 'resuming') this.reindexPhase = 'idle';
    }

    private async loadData(): Promise<void> {
        this.loading = true;
        try {
            const [stats, modelStatus, peerJob] = await Promise.all([
                this.plugin.getIndexStats(),
                this.plugin.getModelStatus(),
                this.plugin.findJoinableReindex(),
            ]);
            this.stats = stats;
            this.modelStatus = modelStatus;
            this.peerJob = peerJob;
        } finally {
            this.loading = false;
        }
        this.rerender();
    }

    private get s() { return this.plugin.settings; }
    private save = () => this.plugin.saveSettings();

    // ---- Index ---------------------------------------------------------------------
    private statusState(): 'none' | 'ok' | 'indexing' | 'error' {
        // Paused counts as in progress: coverage is incomplete until the remainder finishes.
        // incrementalWork covers a flush or catch-up drain.
        if (this.plugin.isIndexing || this.plugin.isIndexPaused || this.plugin.incrementalWork
            || this.reindexPhase === 'running' || this.reindexPhase === 'paused' || this.reindexPhase === 'resuming') return 'indexing';
        if (this.plugin.indexHealthState === 'degraded') return 'error';
        if (this.plugin.indexHealthState === 'recovering') return 'indexing';
        if (this.stats && this.stats.files === 0) return 'none';
        return 'ok'; // a 'stale' state is deliberately not derived:
                     // it needs an expensive delta scan, and edits are caught up automatically.
    }

    private renderIndex(containerEl: HTMLElement): void {
        new Setting(containerEl).setName('Index').setHeading();

        this.renderStatusCard(containerEl);

        if (this.plugin.indexHealthState === 'degraded') {
            const warn = containerEl.createDiv({ cls: 'seek-inline-warn' });
            warn.setText('Index degraded — search still works but ranking may be off. A full reindex is recommended.');
        }

        // Primary action, so it stays outside the disclosure.
        this.renderReindexRow(containerEl);

        const disc = containerEl.createDiv({ cls: 'seek-disclosure' });
        disc.createSpan({ cls: 'seek-disclosure-chev', text: this.indexAdvancedOpen ? '▾' : '▸' });
        disc.createSpan({ text: 'Advanced settings' });
        disc.onclick = () => { this.indexAdvancedOpen = !this.indexAdvancedOpen; this.rerender(); };

        if (this.indexAdvancedOpen) this.renderIndexAdvanced(containerEl);
    }

    private renderIndexAdvanced(containerEl: HTMLElement): void {
        const adv = containerEl.createDiv({ cls: 'seek-adv' });

        new Setting(adv)
            .setName('Index Base files')
            .setDesc('Include your Obsidian Bases (.base files) in the search index, so a Base shows up by its name and filters. Takes effect on the next full reindex.')
            .addToggle(t => t.setValue(this.s.indexBases).onChange(async v => { this.s.indexBases = v; await this.save(); }));

        new Setting(adv)
            .setName('Paragraph passages')
            .setDesc('Index long sections as separate paragraph-sized passages, so a search can match one paragraph instead of the whole section. The index grows by about a third. Needs a full reindex, on or off.')
            .addToggle(t => t.setValue(this.s.paragraphChunks).onChange(async v => {
                this.s.paragraphChunks = v;
                await this.plugin.onChunkingSettingChanged();
                this.rerender();
            }));

        new Setting(adv)
            .setName('Honor excluded folders')
            .setDesc("Skip files in Obsidian's Settings → Files & Links → Excluded files (e.g. Archive). Takes effect on the next full reindex.")
            .addToggle(t => t.setValue(this.s.honorIgnoredFolders).onChange(async v => { this.s.honorIgnoredFolders = v; await this.save(); }));

        // Built as DOM because a setDesc() string renders without line breaks.
        const indexLoc = new Setting(adv).setName('Index location');
        indexLoc.descEl.createDiv({ text: 'This is where the synced index folder lives.' });
        const locList = indexLoc.descEl.createEl('ul', { cls: 'seek-desc-list' });
        const locHidden = locList.createEl('li');
        locHidden.createEl('strong', { text: 'Hidden (default): ' });
        // Literal '.obsidian', NOT vault.configDir: the sidecar is pinned to the default config
        // folder (main.ts DEFAULT_CONFIG_DIR), also for users with a renamed one.
        locHidden.createSpan({ text: `inside the hidden .obsidian config folder.` });
        const locRoot = locList.createEl('li');
        locRoot.createEl('strong', { text: 'Vault root: ' });
        locRoot.createSpan({ text: 'a visible "Seek Index" folder will appear in your vault. Choose this only if you use Obsidian Sync with a mobile or tablet override config folder.' });
        indexLoc.descEl.createDiv({ text: 'Takes effect after reloading Seek.' });
        indexLoc.addDropdown(dd => dd
            .addOption('config', `Hidden (.obsidian, recommended)`)
            .addOption('visible', 'Vault root (Seek Index/)')
            .setValue(this.s.sidecarIndexLocation)
            .onChange(async v => {
                this.s.sidecarIndexLocation = v as SidecarIndexLocation;
                await this.save();
                new Notice('Seek: index location changed. Reload Seek (or restart Obsidian) for it to take effect.', 8000);
            }));
    }

    private renderStatusCard(containerEl: HTMLElement): void {
        const card = containerEl.createDiv({ cls: 'seek-status-card' });

        const STATE: Record<string, { tone: string; label: string }> = {
            none: { tone: 'mid', label: 'No index' },
            ok: { tone: 'good', label: 'Up to date' },
            indexing: { tone: 'accent', label: 'Indexing…' },
            error: { tone: 'bad', label: 'Index error' },
        };
        const state = this.statusState();
        const st = STATE[state];
        // Name the work for an incremental pass, so it can't be mistaken for a full rebuild. A
        // user-driven reindex has its own progress row.
        const work = state === 'indexing' && this.reindexPhase === 'idle'
            ? this.plugin.incrementalWork : null;
        const label = work
            ? `Indexing ${work.files.toLocaleString()} changed ${work.files === 1 ? 'note' : 'notes'}…`
            : st.label;

        const health = card.createDiv({ cls: 'seek-status-health' });
        health.createSpan({ cls: `seek-dot seek-dot-${st.tone}` });
        health.createSpan({ cls: 'seek-status-label', text: label });

        card.createDiv({ cls: 'seek-status-sep' });

        const metric = (value: string, label: string) => {
            const m = card.createDiv({ cls: 'seek-status-metric' });
            m.createDiv({ cls: 'seek-status-value', text: value });
            m.createDiv({ cls: 'seek-status-mlabel', text: label });
        };
        const n = (x: number) => x.toLocaleString();
        if (this.stats) {
            metric(n(this.stats.files), 'files');
            metric(n(this.stats.chunks), 'chunks');
            const last = card.createDiv({ cls: 'seek-status-metric seek-status-last' });
            if (this.stats.lastFullAt) {
                const dur = this.stats.lastFullDurationMs != null
                    ? ` · ${(this.stats.lastFullDurationMs / 1000).toFixed(1)}s` : '';
                last.createDiv({ cls: 'seek-status-mlabel', text: 'last full index' });
                last.createDiv({ cls: 'seek-status-value seek-status-stamp', text: `${fmtStamp(this.stats.lastFullAt)}${dur}` });
                // A catch-up ran since the full reindex.
                if (this.stats.lastUpdatedAt && this.stats.lastUpdatedAt > this.stats.lastFullAt) {
                    last.createDiv({ cls: 'seek-status-updated', text: `updated ${fmtStamp(this.stats.lastUpdatedAt)}` });
                }
            } else if (this.stats.lastUpdatedAt) {
                // No full reindex survives in the log. A catch-up's duration isn't meaningful here.
                last.createDiv({ cls: 'seek-status-mlabel', text: 'last updated' });
                last.createDiv({ cls: 'seek-status-value seek-status-stamp', text: fmtStamp(this.stats.lastUpdatedAt) });
            } else {
                last.createDiv({ cls: 'seek-status-mlabel', text: 'last full index' });
                last.createDiv({ cls: 'seek-status-value seek-status-stamp', text: 'never' });
            }
        } else {
            metric('…', 'loading');
        }
    }

    private renderReindexRow(containerEl: HTMLElement): void {
        if (this.reindexPhase === 'running' || this.reindexPhase === 'resuming') {
            const resuming = this.reindexPhase === 'resuming';
            // "Resuming…" only while the pre-embed reconcile is slow.
            const label = resuming
                ? (this.resumeSlow && !this.resumeProgressed ? 'Resuming…' : 'Indexing…')
                : 'Reindexing…';
            // Progress fills the info side and Pause the control side, so the row reads as one card.
            const setting = new Setting(containerEl);
            setting.settingEl.addClass('seek-progress-setting');
            const row = setting.infoEl.createDiv({ cls: 'seek-progress-row' });
            const head = row.createDiv({ cls: 'seek-progress-head' });
            head.createDiv({ cls: 'setting-item-name', text: label });
            this.progressLabelEl = head.createDiv({ cls: 'seek-progress-count' });
            const bar = row.createDiv({ cls: 'seek-progress-track' });
            this.progressFillEl = bar.createDiv({ cls: 'seek-progress-fill' });
            // Repainted by paintProgress: the model usually isn't loaded at first render, and the
            // row only re-renders on phase changes.
            this.progressBackendEl = row.createDiv({ cls: 'seek-progress-backend' });
            this.paintProgress();
            // Offered for a resume too: Pause always means stop now. "Pausing…" covers
            // the dispatch already on the device.
            setting.addButton(b => {
                b.setButtonText(this.pausing ? 'Pausing…' : 'Pause');
                if (this.pausing) b.setDisabled(true);
                else b.onClick(() => this.pauseReindex());
            });
            return;
        }
        this.progressFillEl = null;
        this.progressLabelEl = null;
        this.progressBackendEl = null;

        if (this.reindexPhase === 'paused') {
            new Setting(containerEl)
                .setName('Indexing paused')
                .setDesc(`${this.reindexDone.toLocaleString()} of ${this.reindexTotal.toLocaleString()} notes indexed. The rest stay queued — resume to finish. Notes you add or change while paused are picked up automatically.`)
                .addButton(b => b.setButtonText('Resume').setCta().onClick(() => this.resumeReindex()));
            this.renderReindexNote(containerEl);
            return;
        }

        // Offer to continue another device's rebuild.
        if (this.reindexPhase === 'idle' && this.peerJob) this.renderPeerJob(containerEl, this.peerJob);

        if (this.reindexPhase === 'confirm') {
            new Setting(containerEl)
                .setName('Full reindex')
                .setDesc("This deletes the current index and re-indexes every note. This may take a few minutes, depending on the size of your vault. Until it finishes, search only finds notes that have been re-indexed.")
                .addButton(b => b.setButtonText('Cancel').onClick(() => { this.reindexPhase = 'idle'; this.rerender(); }))
                .addButton(b => b.setButtonText('Delete & reindex').setWarning().onClick(() => this.startReindex()));
            this.renderReindexNote(containerEl);
            return;
        }

        // No index yet, so there is nothing to delete or confirm.
        if (this.statusState() === 'none') {
            new Setting(containerEl)
                .setName('Build index')
                .setDesc('Index every note so Seek can search your vault. This may take a few minutes on a large vault.')
                .addButton(b => b.setButtonText('Build index').setCta().onClick(() => this.startReindex()));
            this.renderReindexNote(containerEl);
            return;
        }

        new Setting(containerEl)
            .setName('Full reindex')
            .setDesc('Rebuild the whole search index from scratch.')
            .addButton(b => b.setButtonText('Reindex…').setWarning().onClick(() => { this.reindexPhase = 'confirm'; this.rerender(); }));
        this.renderReindexNote(containerEl);
    }

    private renderPeerJob(containerEl: HTMLElement, peer: { job: ReindexJob; deviceId: string }): void {
        const { job } = peer;
        const where = deviceKindLabel(peer.deviceId);
        const verb = job.state === 'paused' ? 'paused' : 'in progress';
        const count = job.total > 0 ? ` ${job.done.toLocaleString()} of ${job.total.toLocaleString()} notes done.` : '';
        new Setting(containerEl)
            .setName(`Reindex ${verb} on ${where}`)
            .setDesc(`A full reindex started on ${where} is ${verb}.${count} Resume it here: notes already indexed there are copied over, and this device indexes the rest. Its own index is replaced.`)
            .addButton(b => b.setButtonText('Resume here').setCta().onClick(() => this.joinPeerReindex(peer.job)));
    }

    // Join a peer's rebuild. Runs like a resume; the bar starts from whatever was hydrated.
    private joinPeerReindex(job: ReindexJob): void {
        if (this.reindexPhase !== 'idle') return;
        this.peerJob = null;
        this.reindexTotal = job.total;
        this.reindexDone = 0;
        this.beginResume();
        void this.plugin.joinPeerReindex(job).then(() => this.settleReindex(), () => this.settleReindex());
    }

    // Enter 'resuming'. Progress arrives through plugin.onReindexJobProgress, the same
    // channel a drain restarted in the background uses.
    private beginResume(): void {
        this.resumeProgressed = false;
        this.resumeSlow = false;
        this.pausing = false;
        this.notePart = null;
        this.reindexPhase = 'resuming';
        this.rerender();
        this.clearResumeTimer();
        this.resumeLabelTimer = window.setTimeout(() => {
            this.resumeLabelTimer = null;
            if (this.reindexPhase === 'resuming' && !this.resumeProgressed) {
                this.resumeSlow = true;
                this.rerender();
            }
        }, RESUME_LABEL_DELAY_MS);
    }

    private onJobProgress(msg?: string): void {
        if (this.reindexPhase === 'running' || this.reindexPhase === 'confirm') return;   // startReindex owns those
        if (msg === undefined) {
            // A drain ended. While still resuming with the job live, it was only cut
            // short (search opened, app hidden) and will restart: keep the row.
            const running = this.plugin.reindexJob?.state === 'running' && !this.plugin.isIndexPaused;
            if (this.reindexPhase === 'resuming' && !running) this.settleReindex();
            return;
        }
        const p = parseProgress(msg);
        const job = this.plugin.reindexJob;
        if (!p || !job) return;
        const first = this.reindexPhase !== 'resuming' || !this.resumeProgressed;
        this.reindexPhase = 'resuming';
        this.reindexTotal = job.total;
        this.reindexDone = resumeDone(job, p.files);
        this.notePart = p.part;
        if (first) {
            this.resumeProgressed = true;
            this.resumeSlow = false;
            this.clearResumeTimer();
            this.rerender();
        }
        this.paintProgress();
    }

    // A pass, resume or join returned: show whatever state the plugin is really in.
    private settleReindex(): void {
        this.clearResumeTimer();
        this.pausing = false;
        this.notePart = null;
        const job = this.plugin.reindexJob;
        if (job) { this.reindexDone = job.done; this.reindexTotal = job.total; }
        this.reindexPhase = this.plugin.isIndexPaused ? 'paused'
            : job?.state === 'running' ? 'resuming' : 'idle';
        this.stats = null;
        this.rerender();
        void this.loadData();
    }

    // The OS can kill a phone during this pass, so point phones at syncing an index built on a
    // computer. Shown on every device; tablets handle the build, so the text says "mobile phone".
    private renderReindexNote(containerEl: HTMLElement): void {
        containerEl.createDiv({
            cls: 'seek-hint',
            text: 'Building the index re-embeds every note and isn’t recommended on a mobile phone. Run it on a computer, and your phone will sync the finished index automatically.',
        });
    }

    private startReindex(): void {
        this.reindexTotal = this.plugin.countIndexable();
        this.reindexDone = 0;
        this.notePart = null;
        this.pausing = false;
        this.reindexPhase = 'running';
        this.rerender();

        void this.plugin.runFullReindex({
            skipConfirm: true,
            onProgress: (msg) => {
                const p = parseProgress(msg);
                if (p) { this.reindexDone = p.files; this.notePart = p.part; }
                this.paintProgress();
            },
        }).then(() => this.settleReindex(), () => this.settleReindex());
    }

    // Aborts the running pass or resume, mid-note included. The row turns 'paused' when the pass
    // settles; "Pausing…" covers the moment in between.
    private pauseReindex(): void {
        if ((this.reindexPhase !== 'running' && this.reindexPhase !== 'resuming') || this.pausing) return;
        this.pausing = true;
        this.rerender();
        this.plugin.pauseIndexing();
    }

    // Drains the remainder through the plugin's catch-up. The label stays "Indexing…" unless the
    // reconcile outlasts RESUME_LABEL_DELAY_MS.
    private resumeReindex(): void {
        if (this.reindexPhase !== 'paused') return;
        this.beginResume();
        void this.plugin.resumeIndexing().then(() => this.settleReindex(), () => this.settleReindex());
    }

    private clearResumeTimer(): void {
        if (this.resumeLabelTimer !== null) { window.clearTimeout(this.resumeLabelTimer); this.resumeLabelTimer = null; }
    }

    private paintProgress(): void {
        const pct = this.reindexTotal > 0
            ? Math.min(100, Math.round((this.reindexDone / this.reindexTotal) * 100))
            : 0;
        if (this.progressFillEl) this.progressFillEl.style.width = `${pct}%`;
        if (this.progressLabelEl) {
            this.progressLabelEl.setText(`${this.reindexDone.toLocaleString()} / ${this.reindexTotal.toLocaleString()} notes · ${pct}%`);
        }
        if (this.progressBackendEl) {
            const part = this.notePart ? ` · large note, part ${this.notePart.done.toLocaleString()} of ${this.notePart.total.toLocaleString()}` : '';
            this.progressBackendEl.setText(backendLine(this.plugin.activeBackend, this.plugin.activeEngine) + part);
        }
    }

    // ---- Relevance -----------------------------------------------------------------
    private renderRelevance(containerEl: HTMLElement): void {
        new Setting(containerEl).setName('Relevance').setHeading();

        const intro = containerEl.createDiv({ cls: 'seek-rel-intro' });
        intro.createDiv({ cls: 'seek-rel-title', text: 'How Seek ranks' });
        intro.createDiv({
            cls: 'setting-item-description',
            text: 'Seek blends conceptual meaning with exact keywords, and can optionally apply bonuses for recency and exact title matching. It is strongly recommended to leave the search strategy on Default.',
        });

        this.renderPipeline(containerEl);

        containerEl.createDiv({ cls: 'seek-hint', text: 'Relevance changes apply to your next search.' });

        const disc = containerEl.createDiv({ cls: 'seek-disclosure' });
        disc.createSpan({ cls: 'seek-disclosure-chev', text: this.advancedOpen ? '▾' : '▸' });
        disc.createSpan({ text: 'Advanced relevance settings' });
        disc.onclick = () => { this.advancedOpen = !this.advancedOpen; this.rerender(); };

        if (this.advancedOpen) this.renderAdvanced(containerEl);
    }

    private renderPipeline(containerEl: HTMLElement): void {
        const recStage = recencyStageOf(this.s.recencyEpsilon);
        const titleStage = titleStageOf(this.s.navTitleBoost);

        const pipe = containerEl.createDiv({ cls: 'seek-pipe' });
        const box = (text: string, cls = '') => pipe.createDiv({ cls: `seek-pipe-box ${cls}`.trim(), text });
        const arrow = () => pipe.createSpan({ cls: 'seek-pipe-arrow', text: '→' });

        box('Notes');
        arrow();
        // Both branches are neutral; only Keyword weighted elevates Keyword.
        const branch = pipe.createDiv({ cls: 'seek-pipe-branch' });
        branch.createDiv({ cls: 'seek-pipe-box seek-pipe-dense', text: 'Conceptual meaning' });
        const keywordLed = strategyOf(this.s.denseWeight) === 'Keyword weighted';
        branch.createDiv({ cls: `seek-pipe-box seek-pipe-kw${keywordLed ? ' is-elevated' : ''}`, text: 'Keyword' });
        arrow();
        box('Fusion', 'seek-pipe-fuse');
        arrow();
        // Sub-labels: struck when Off, bold when on, bolder at High.
        const bonus = pipe.createDiv({ cls: 'seek-pipe-box seek-pipe-bonus' });
        bonus.createSpan({ text: 'Bonuses' });
        const subs = bonus.createDiv({ cls: 'seek-pipe-subs' });
        const subLabel = (text: string, stage: Stage) => {
            const cls = stage === 'Off' ? 'is-off' : stage === 'High' ? 'is-high' : 'is-on';
            subs.createSpan({ cls: `seek-pipe-sub ${cls}`, text });
        };
        subLabel('recency', recStage);
        subs.createSpan({ text: ' · ' });
        subLabel('title', titleStage);
        arrow();
        box('Results');
    }

    private renderAdvanced(containerEl: HTMLElement): void {
        const adv = containerEl.createDiv({ cls: 'seek-adv' });

        const strat = new Setting(adv)
            .setName('Search strategy')
            .setDesc('Default suits nearly everyone. Switch to Keyword weighted only if exact terms rank too low.');
        this.addSegmented(strat, STRATEGIES, strategyOf(this.s.denseWeight), (pick) => {
            void (async () => {
                this.s.denseWeight = STRATEGY_VALUE[pick as Strategy];
                await this.save();
                this.rerender(); // re-weight the pipeline diagram
                })();
        });

        new Setting(adv)
            .setName('Fuzzy matching')
            .setDesc('Keywords will still return results even with small spelling mistakes.')
            .addToggle(t => t.setValue(this.s.fuzzyEnabled).onChange(async v => { this.s.fuzzyEnabled = v; await this.save(); }));

        const recStage = recencyStageOf(this.s.recencyEpsilon);
        const rec = new Setting(adv)
            .setName('Recency bonus')
            .setDesc('Gives a score bonus to newer notes based on a selected date type property, or file modified date. This is recommended if you have episodic notes which occur regularly around the same topics, like meetings or classes.');
        this.addSegmented(rec, ['Off', 'Default', 'High'], recStage, (pick) => {
            void (async () => {
                const v = RECENCY_VALUE[pick as Stage];
                this.s.recencyEpsilon = v.eps;
                this.s.recencyHalfLifeDays = v.hl;
                await this.save();
                this.rerender(); // update the diagram and the date picker
            })();
        });
        // Disabled while recency is Off.
        const dateProps = enumerateDatePropertyNames(this.app);
        if (this.s.recencyKey === 'created' && !dateProps.includes(this.s.createdProp)) dateProps.unshift(this.s.createdProp);
        rec.addDropdown(dd => {
            for (const p of dateProps) dd.addOption(`prop:${p}`, `Property: ${p}`);
            dd.addOption('mtime', 'File modified time');
            dd.setValue(this.s.recencyKey === 'modified' ? 'mtime' : `prop:${this.s.createdProp}`);
            dd.onChange(async v => {
                if (v === 'mtime') { this.s.recencyKey = 'modified'; }
                else { this.s.recencyKey = 'created'; this.s.createdProp = v.slice('prop:'.length); }
                await this.save();
            });
            dd.selectEl.disabled = recStage === 'Off';
            if (recStage === 'Off') dd.selectEl.addClass('seek-dimmed');
        });

        const title = new Setting(adv)
            .setName('Title bonus')
            .setDesc("Gives a score bonus to notes which have matching terms in their title. This can help a note that represents an entity or topic outrank pages that merely mention it.");
        this.addSegmented(title, TITLE_STAGES, titleStageOf(this.s.navTitleBoost), (pick) => {
            void (async () => {
                this.s.navTitleBoost = TITLE_VALUE[pick as Stage];
                await this.save();
                this.rerender(); // update the diagram
            })();
        });

    }

    // ---- Display -------------------------------------------------------------------
    private renderDisplay(containerEl: HTMLElement): void {
        new Setting(containerEl).setName('Display').setHeading();

        // Match strength needs a calibrated corpus: enough notes and a completed full pass. The
        // toggle is always shown, for discoverability, but disabled until then.
        const noteCount = this.app.vault.getMarkdownFiles().length;
        const scoringReady = !!activeModelSpec(this.s).matchScale || noteCount >= MATCH_STRENGTH_MIN_NOTES && (this.stats?.calibrated ?? false);   // a model with its own scale needs neither
        const scoresDesc = scoringReady
            ? 'Shows each result’s Matching %, recency, and title boost on the result row.'
            : noteCount < MATCH_STRENGTH_MIN_NOTES
                ? `Shows each result’s Matching %, recency, and title boost. Needs at least ${MATCH_STRENGTH_MIN_NOTES} indexed notes before scores can be calibrated.`
                : 'Shows each result’s Matching %, recency, and title boost. Available once the index finishes its first full calibration pass.';
        new Setting(containerEl)
            .setName('Display scores')
            .setDesc(scoresDesc)
            .addToggle(t => t
                .setValue(this.s.showScores)
                .setDisabled(!scoringReady)
                .onChange(async v => { this.s.showScores = v; await this.save(); }));

        new Setting(containerEl)
            .setName('Keyboard hints bar')
            .setDesc('Displays a keyboard hint bar under results in the results modal.')
            .addToggle(t => t.setValue(this.s.showHotkeyHints).onChange(async v => { this.s.showHotkeyHints = v; await this.save(); }));

        // A plain Enter/click always replaces the current tab; this picks where the Cmd/Ctrl
        // alt-open goes. Mobile coerces to a tab in search-modal.ts altOpenTarget.
        const ALT_OPEN_VALUE: Record<string, AltOpenLocation> = {
            'New tab': 'tab', 'New split': 'split', 'New window': 'window',
        };
        const ALT_OPEN_LABEL: Record<AltOpenLocation, string> = {
            tab: 'New tab', split: 'New split', window: 'New window',
        };
        const altOpen = new Setting(containerEl)
            .setName('Open results with Cmd/Ctrl in')
            .setDesc('Where a result opens when you hold Cmd/Ctrl while clicking or pressing Enter. A plain click or Enter always opens in the current tab.');
        this.addSegmented(altOpen, Object.keys(ALT_OPEN_VALUE), ALT_OPEN_LABEL[this.s.altOpenLocation], (pick) => {
            void (async () => {
                this.s.altOpenLocation = ALT_OPEN_VALUE[pick];
                await this.save();
                this.rerender(); // repaint the active pill
            })();
        });
    }

    // ---- Model & performance -------------------------------------------------------
    private renderModel(containerEl: HTMLElement): void {
        new Setting(containerEl).setName('Model & performance').setHeading();

        // Per device (localStorage), never synced. See platform.ts resolveDevice.
        const computeLabel: Record<BackendChoice, string> = { auto: 'Auto', wasm: 'Force CPU', webgpu: 'Force WebGPU' };
        const labelToChoice: Record<string, BackendChoice> = { Auto: 'auto', 'Force CPU': 'wasm', 'Force WebGPU': 'webgpu' };
        const textOnly = this.plugin.textOnlyState;
        const compute = new Setting(containerEl)
            .setName('Compute')
            .setDesc('How the embedding model runs on this device (this option is not synced to other devices). Auto runs on the GPU with Seek\'s built-in WebGPU engine where supported, and falls back to CPU otherwise. Force WebGPU tries the GPU even where Auto would not. Takes effect the next time the model loads. Changing this setting is not recommended. '
                + computeNowLine(this.plugin.activeBackend, textOnly !== null)
                + (getBackendOverride() === 'auto' && androidWebviewTooOld()
                    ? ` Auto uses the CPU here because the GPU needs Android System WebView ${ANDROID_MIN_WEBVIEW_FOR_WEBGPU} or newer. Updating it in the Play Store makes indexing much faster.`
                    : ''));
        this.addSegmented(compute, ['Auto', 'Force CPU', 'Force WebGPU'], computeLabel[getBackendOverride()], (pick) => {
            setBackendOverride(labelToChoice[pick]);
            // Text-only: the choice is the user asking for another try, so make it now.
            if (this.plugin.textOnlyState || this.plugin.textOnlyRetrying) void this.plugin.retryModelLoad({ again: true }).then(() => this.rerender());
            this.rerender(); // forcing WebGPU clears a sticky demote; reflect it
        });

        if (textOnly) {
            new Setting(containerEl)
                .setName(TEXT_ONLY_SETTING_NAME)
                .setDesc(textOnlySettingDesc(textOnly))
                .addButton(b => b.setButtonText(TEXT_ONLY_RETRY_LABEL).setCta().onClick(async () => {
                    b.setDisabled(true).setButtonText(TEXT_ONLY_RETRYING_MSG);
                    const ok = await this.plugin.retryModelLoad();
                    new Notice(ok ? 'Seek: the search model loaded. Full search is back.' : 'Seek: the search model still could not load. Search stays keyword-only.', 6000);
                    this.rerender();
                }));
        }

        if (isWebgpuDemoted()) {
            new Setting(containerEl)
                .setName('WebGPU disabled after a crash on this device')
                .setDesc('The OS closed Obsidian twice in a row while Seek was indexing on the GPU, so Auto now runs the model on the CPU here (slower, same results). Reset to let Auto try the GPU again (for example after an OS update).')
                .addButton(b => b.setButtonText('Reset & retry WebGPU').setWarning().onClick(() => {
                    clearWebgpuDemoted();
                    new Notice('Seek: WebGPU re-enabled on this device. Takes effect on the next model load.', 6000);
                    if (this.plugin.textOnlyState || this.plugin.textOnlyRetrying) void this.plugin.retryModelLoad({ again: true }).then(() => this.rerender());
                    this.rerender();
                }));
        }

        this.renderModelStatus(containerEl);
    }

    private get modelSizeMB(): number { return modelSizeMB(activeModelSpec(this.s)); }

    private renderModelStatus(containerEl: HTMLElement): void {
        const ms = this.modelStatus;
        const row = new Setting(containerEl).setName('Embedding model');

        if (this.modelDownloading) {
            const desc = row.descEl;
            desc.createSpan({ cls: 'seek-spinner' });
            desc.createSpan({ text: ` Downloading… (≈${this.modelSizeMB} MB, keep Obsidian open)` });
            return;
        }

        if (this.modelDeleting) {
            const desc = row.descEl;
            desc.createSpan({ cls: 'seek-spinner' });
            desc.createSpan({ text: ' Deleting model…' });
            return;
        }

        const downloaded = ms?.downloaded ?? false;
        const desc = row.descEl;
        const dot = desc.createSpan({ cls: `seek-dot seek-dot-${downloaded ? 'good' : 'mid'}` });
        dot.setCssStyles({ marginRight: '6px' });
        if (ms?.bundled) {
            // The model ships in the plugin folder and syncs with the vault: nothing to
            // download or delete from here.
            if (downloaded) {
                const modelMB = this.stats?.modelMB;
                const sizeText = modelMB != null ? ` · ${Math.round(modelMB)} MB` : '';
                desc.createSpan({ text: `In the plugin folder${sizeText} · Synced with the vault.` });
                desc.createDiv({ cls: 'seek-faint seek-model-id', text: `${ms.name} · ${ms.dim}-dim` });
                this.renderModelCredit(desc);
            } else {
                desc.createSpan({ text: 'Model files are not in the plugin folder yet. They may still be syncing.' });
            }
            return;
        }
        if (downloaded) {
            // null where the platform does not report per-cache usage (iOS): omit the size.
            const modelMB = this.stats?.modelMB;
            const sizeText = modelMB != null ? ` · ${Math.round(modelMB)} MB` : '';
            desc.createSpan({ text: `Downloaded${sizeText} · Stored on disk.` });
            if (ms) desc.createDiv({ cls: 'seek-faint seek-model-id', text: `${ms.name} · ${ms.dim}-dim` });
            this.renderModelCredit(desc);
            // Deleting forces a re-download on the next search, so it takes two clicks.
            if (this.modelDeleteConfirm) {
                row.addButton(b => b.setButtonText('Cancel').onClick(() => { this.modelDeleteConfirm = false; this.rerender(); }));
                row.addButton(b => b.setButtonText('Delete model').setWarning().onClick(() => this.deleteModel()));
            } else {
                row.addButton(b => b.setButtonText('Delete').setWarning().onClick(() => { this.modelDeleteConfirm = true; this.rerender(); }));
            }
        } else {
            desc.createSpan({ text: `Not downloaded · the first search fetches ≈${this.modelSizeMB} MB.` });
            row.addButton(b => b.setButtonText('Download now').setCta().onClick(() => this.downloadModel()));
        }
    }

    private renderModelCredit(desc: HTMLElement): void {
        const c = ACTIVE_MODEL_SPEC.credit;
        if (!c) return;
        const line = desc.createDiv({ cls: 'seek-faint' });
        line.appendText('Based on ');
        line.createEl('a', { text: c.model, href: c.url });
        line.appendText(` by ${c.author} (${c.changes}). License: `);
        line.createEl('a', { text: c.license, href: c.licenseUrl });
        line.appendText('.');
    }

    private downloadModel(): void {
        this.modelDownloading = true;
        this.rerender();
        void this.plugin.prewarmModel().catch(() => { /* logged and announced by ensureModelLoaded */ }).finally(() => {
            this.modelDownloading = false;
            this.modelStatus = null;
            this.rerender();
            void this.loadData();
        });
    }

    private deleteModel(): void {
        this.modelDeleteConfirm = false;
        this.modelDeleting = true;
        this.rerender();
        void this.plugin.deleteModel().then(() => {
            new Notice(`Seek: embedding model deleted. The next search re-downloads it (≈${this.modelSizeMB} MB).`, 6000);
        }).catch((e) => {
            new Notice(`Seek: model delete failed: ${e instanceof Error ? e.message : String(e)}`, 8000);
        }).finally(() => {
            this.modelDeleting = false;
            this.modelStatus = null;
            this.rerender();
            void this.loadData();
        });
    }

    // ---- Diagnostics + Reset --------------------------------------------------------
    private renderReset(containerEl: HTMLElement): void {
        // Before the reset-confirm early return below, so the report button is always visible.
        new Setting(containerEl).setName('Diagnostics').setHeading();
        new Setting(containerEl)
            .setName('Logging report')
            .setDesc('Write a diagnostic report (seek-report.md) of indexing, searches, model loads, and any errors — generate and share it when reporting an issue. Never includes note contents.')
            .addButton(b => b.setButtonText('Generate logging report').onClick(() => void this.plugin.openLoggingReport()));

        new Setting(containerEl)
            .setName('Redact report')
            .setDesc('Replace note paths, titles, and query text in the report with anonymous tokens. The same note keeps the same token, so timings and errors still make sense. Turn this off only when reporting a search-relevance problem, where the actual query and results are the evidence.')
            .addToggle(t => t.setValue(this.s.redactReport).onChange(async v => {
                this.s.redactReport = v;
                await this.save();
            }));

        new Setting(containerEl).setName('Reset').setHeading();
        if (this.resetConfirm) {
            new Setting(containerEl)
                .setName('Reset to defaults')
                .setDesc(this.s.paragraphChunks !== DEFAULT_SETTINGS.paragraphChunks
                    ? 'Restores the default configuration for all Seek settings. This turns paragraph passages back on, so the index will need a full reindex.'
                    : 'Restores the default configuration for all Seek settings. Your index will not be rebuilt.')
                .addButton(b => b.setButtonText('Cancel').onClick(() => { this.resetConfirm = false; this.rerender(); }))
                .addButton(b => b.setButtonText('Reset settings').setWarning().onClick(async () => {
                    // Compute is per-device localStorage, not part of data.json, so it is untouched.
                    const chunkingChanged = this.s.paragraphChunks !== DEFAULT_SETTINGS.paragraphChunks;
                    Object.assign(this.s, DEFAULT_SETTINGS);
                    this.resetConfirm = false;
                    if (chunkingChanged) {
                        // Same path as the toggle: it applies the chunking and flags the index.
                        await this.plugin.onChunkingSettingChanged();
                        new Notice('Seek: settings restored to defaults. Paragraph passages changed, so the index needs a full reindex.', 8000);
                    } else {
                        await this.save();
                        new Notice('Seek: settings restored to defaults. Your index was not rebuilt.', 6000);
                    }
                    this.rerender();
                }));
            return;
        }
        new Setting(containerEl)
            .setName('Reset to defaults')
            .setDesc('Restore all Seek settings to their original values.')
            .addButton(b => b.setButtonText('Reset…').onClick(() => { this.resetConfirm = true; this.rerender(); }));
    }
    private resetConfirm = false;

    // ---- About ---------------------------------------------------------------------
    private renderAbout(containerEl: HTMLElement): void {
        const about = containerEl.createDiv({ cls: 'seek-about' });
        const left = about.createDiv({ cls: 'seek-about-left' });
        left.createSpan({ cls: 'seek-about-name', text: 'Seek' });
        left.createSpan({ cls: 'seek-about-ver', text: `v${this.plugin.manifest.version}` });
        left.createSpan({ cls: 'seek-about-by', text: 'by Ryan Manor' });

        const links = about.createDiv({ cls: 'seek-about-links' });
        const link = (href: string, icon: string, label: string) => {
            const a = links.createEl('a', { cls: 'seek-about-ic', href, attr: { 'aria-label': label, title: label } });
            setIcon(a, icon);
        };
        link(DOCS_URL, 'book-open', 'Seek Documentation');
        link(GITHUB_URL, 'github', 'Repository on GitHub');
        this.brandLink(links, X_URL, X_LOGO_PATH, '0 0 24 24', 'On X');
    }

    // An icon link drawn from an inline SVG path. createElementNS makes it a real <svg>, which the
    // `.seek-about-ic svg` rule sizes, and currentColor tints it like the setIcon glyphs.
    private brandLink(parent: HTMLElement, href: string, pathD: string, viewBox: string, label: string): void {
        const a = parent.createEl('a', { cls: 'seek-about-ic', href, attr: { 'aria-label': label, title: label } });
        const ns = 'http://www.w3.org/2000/svg';
        const svg = activeDocument.createElementNS(ns, 'svg');
        svg.setAttribute('viewBox', viewBox);
        svg.setAttribute('fill', 'currentColor');
        const path = activeDocument.createElementNS(ns, 'path');
        path.setAttribute('d', pathD);
        svg.appendChild(path);
        a.appendChild(svg);
    }

    // ---- shared: segmented (pill) control ------------------------------------------
    private addSegmented(setting: Setting, opts: string[], selected: string, onPick: (o: string) => void): void {
        const seg = setting.controlEl.createDiv({ cls: 'seek-seg' });
        for (const o of opts) {
            const b = seg.createEl('button', { cls: 'seek-seg-opt', text: o });
            if (o === selected) b.addClass('is-active');
            b.onclick = () => onPick(o);
        }
    }
}
