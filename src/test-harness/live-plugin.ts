// The real SeekPlugin on top of a Scenario: real orchestrator, store and plugin state,
// driven by the vault events and timers Obsidian would fire. Faked: the vault, the
// embedder, and the event registration calls. onload is not run.
import { TFile } from 'obsidian';
import { vi } from 'vitest';
import SeekPlugin from '../main';
import { MODEL_ID } from '../embedder';
import { Scenario } from './scenario';

type Handler = (...args: unknown[]) => void;
type Internals = {
    catchUpPending: boolean;
    indexPaused: boolean;
    textOnly: { error: string } | null;
    flushQueue: { readonly pending: boolean; readonly flushing: boolean; dispose(): void };
    readonly currentTaskContext: string;
    readonly indexHealthState: string;
    reconcilePoll: { tick(): Promise<void> };
    enforceIndexIdentity(): Promise<boolean>;
    emitStorageSnapshot(): Promise<void>;
    onQueryInFlight(on: boolean): void;
    wireIncrementalIndexing(): void;
    runFullReindex(opts: { skipConfirm: boolean }): Promise<boolean>;
    readonly incrementalWork: { files: number } | null;
    readonly isIndexing: boolean;
};

export const MIN = 60_000;

export class LivePlugin {
    readonly s = new Scenario();
    p!: Internals;
    active: string | null = null;          // the note open in the editor
    embedded: string[] = [];               // every text sent to the embedder since start()
    readonly errors: string[] = [];        // appendError kinds
    readonly load = vi.fn(async () => {
        (this.s.embedder as unknown as { loaded: boolean }).loaded = true;
        return { actualDevice: 'wasm', dtype: 'q4', coldStartMs: 1, pass: true };
    });
    private now = 1_000_000_000_000;
    private handlers = new Map<string, Handler>();

    // Index `notes`, then hand the clock to the test.
    async start(notes: Record<string, string>): Promise<void> {
        const { s } = this;
        await s.boot();
        (s.embedder as unknown as { modelId: string }).modelId = MODEL_ID;   // a stamp the identity check accepts
        for (const [path, body] of Object.entries(notes)) s.vault.write(path, body, this.tick());
        await s.coldStart();
        await new Promise(r => window.setTimeout(r, 30));     // the post-index cache warm

        const embedBatch = s.embedder.embedBatch.bind(s.embedder);
        s.embedder.embedBatch = async (...a: Parameters<typeof embedBatch>) => { this.embedded.push(...(a[0] as string[])); return embedBatch(...a); };
        Object.assign(s.embedder, { load: this.load, teardown: () => this.setLoaded(false) });

        const on = (name: string, fn: Handler): object => { this.handlers.set(name, fn); return {}; };
        const app = (s.orch as unknown as { app: { vault: object } }).app;
        Object.assign(s.vault, { on });
        Object.assign(app, { workspace: { on, onLayoutReady: (fn: () => void) => fn(), getActiveFile: () => this.active && s.vault.getAbstractFileByPath(this.active) } });
        this.p = Object.assign(new (SeekPlugin as unknown as new () => object)(), {
            app, store: s.store, embedder: s.embedder, orchestrator: s.orch, settings: s.settings,
            logger: { deviceId: 'test', append: async () => {}, appendError: async (kind: string) => { this.errors.push(kind); } },
            registerEvent: () => {},
            registerDomEvent: (_t: unknown, name: string, fn: Handler) => { this.handlers.set(name, fn); },
            emitStorageSnapshot: async () => {},
        }) as unknown as Internals;
        vi.stubGlobal('activeDocument', { hidden: false });
        vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'Date'], now: this.now });
        this.p.wireIncrementalIndexing();
    }

    async stop(): Promise<void> {
        await this.settle();
        vi.useRealTimers();
        vi.unstubAllGlobals();
        await this.s.teardown();
    }

    setLoaded(on: boolean): void { (this.s.embedder as unknown as { loaded: boolean }).loaded = on; }

    // ── What Obsidian does ──
    write(path: string, body: string): void {
        const existed = this.s.vault.getAbstractFileByPath(path) !== null;
        this.s.vault.write(path, body, this.tick());
        this.emit(existed ? 'modify' : 'create', this.file(path));
    }
    restamp(path: string): void { this.s.vault.touch(path, this.tick()); this.emit('modify', this.file(path)); }
    remove(path: string): void { const f = this.file(path); this.s.vault.remove(path); this.emit('delete', f); }
    rename(from: string, to: string): void {
        this.s.vault.write(to, this.s.vault.contentOf(from) ?? '', this.file(from).stat.mtime);
        this.s.vault.remove(from);
        this.emit('rename', this.file(to), from);
    }
    focus(path: string | null): void { this.active = path; this.emit('active-leaf-change'); }
    blur(): void { this.emit('blur'); }

    // Advance the clock, then let the IndexedDB work it started finish.
    async wait(ms: number): Promise<void> {
        await this.settle();
        await vi.advanceTimersByTimeAsync(ms);
        await this.settle();
    }
    // fake-indexeddb runs on setImmediate, which stays real. The 1 ms steps serve code
    // that yields with setTimeout(0). Runs on past the minimum while a pass is under way.
    async settle(): Promise<void> {
        for (let i = 0; i < 150 || (i < 3000 && (this.p.isIndexing || this.p.incrementalWork !== null)); i++) {
            await new Promise(r => setImmediate(r));
            if (i % 10 === 0) await vi.advanceTimersByTimeAsync(1);
        }
    }

    // ── What the user sees ──
    // The stored text of a note's chunks; null = not in the index.
    async indexed(path: string): Promise<string | null> {
        const metas = (await this.s.store.listAllMeta()).filter(m => m.note_path === path);
        if (metas.length === 0) return null;
        const bodies = await this.s.store.getBodiesMap(metas.map(m => m.chunk_id));
        return [...bodies.values()].join('\n');
    }

    private emit(name: string, ...args: unknown[]): void { this.handlers.get(name)!(...args); }
    private file(path: string): TFile { return this.s.vault.getAbstractFileByPath(path)!; }
    private tick(): number { return (this.now += 1000); }
}
