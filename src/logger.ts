// NDJSON event log + diagnostic report. A file, not console.log, which is unreachable on mobile.
//
// Under .obsidian/plugins/<pluginId>/logs/:
//   seek-log-<deviceId>.ndjson       append-only LogEntry rows
//   seek-init-<deviceId>.json        last init payload, separate so it survives a torn log
//   seek-captures-<deviceId>.ndjson  legacy, never written; moved here and pruned
//   seek-log.ndjson                  legacy shared log; read into the report, never written
// At the vault root, generated on demand:
//   seek-report.json                 full structured diagnostic, all devices merged
//   seek-report.md                   short human summary
//
// One file per device because iCloud syncs whole files, last writer wins: two devices appending to
// one file would silently erase each other's rows.

import type { App } from 'obsidian';
import type {
    LogEntry, LogMeta, InitEntry, PlatformEntry,
    IndexCompleteEntry, SearchEntry, ErrorEntry,
    CrashDetectedEntry, DeltaApplyEntry, LoadEntry, LongTaskEntry,
} from './types';
import { LOG_SCHEMA_VERSION } from './types';
import { isMobilePlatform } from './platform';
import { redactEntries } from './redact';
import { detectPeriodicStalls, describePeriodicStalls } from './stall-pattern';

// The literal '.obsidian', not vault.configDir (a per-device override), so every device resolves
// the same folder. Scoped by plugin id so co-installed builds don't share logs.
function logDirFor(pluginId: string): string { return `.obsidian/plugins/${pluginId}/logs`; }
// At the vault root so Obsidian can open it: getAbstractFileByPath doesn't resolve files in the
// config folder.
const REPORT_PATH = 'seek-report.md';
const REPORT_JSON_PATH = 'seek-report.json';
// Per-type recency caps for the report, to keep it small enough to email. Types not listed are kept
// in full: rare and critical for diagnosis. The raw log is bounded by rotateIfOversize instead.
const REPORT_CAPS: Record<string, number> = {
    search: 150,
    error: 300,
    'index-progress': 50,
    'index-complete': 100,
    'delta-apply': 100,
    'sidecar-hydrate': 50,
    'memory-pressure': 100,
    'long-task': 100,
    'storage-snapshot': 50,
    'app-local-fetch': 50,
    click: 100,
    load: 50,
};
// Shared log from before per-device files; its entries are attributed to deviceId 'legacy'.
const LEGACY_LOG_BASE = 'seek-log.ndjson';
const LOG_PREFIX = 'seek-log-';
const INIT_PREFIX = 'seek-init-';
const CAPTURE_PREFIX = 'seek-captures-';
// A device log past MAX_LOG_BYTES is cut to its last KEEP_LOG_BYTES, at a line boundary. Approximate:
// stat gives bytes, the cut counts JS characters.
const MAX_LOG_BYTES = 1 * 1024 * 1024;
const KEEP_LOG_BYTES = 512 * 1024;
// append() also checks the size every this many lines, so a session left open for weeks stays
// capped without a timer.
const ROTATE_CHECK_INTERVAL_APPENDS = 200;
// Errors are deduped by message, not context: one fault is often logged from hundreds of call
// sites. The first is written in full, then only at counts 2, 4, 8, ... with the running `repeated`
// total. flushErrorAggregates writes the exact tally at report time. In memory, per session.
const ERROR_KEYS_MAX = 512;              // bound on the dedup map
const ERROR_KEY_MAXLEN = 256;            // messages can embed long paths or ids
// Another device's log whose newest entry is older than this is removed on load. Age comes from the
// content: iCloud re-stamps mtime.
const ORPHAN_LOG_MAX_AGE_MS = 30 * 24 * 60 * 60 * 1000;
// localStorage is device-local and not synced, so two devices on one vault get distinct ids.
const DEVICE_ID_KEY = 'seek-device-id-v1';
// Generation of the init file this install last wrote; see detectCloneCollision.
// Namespaced per plugin and vault (deviceGenKey), unlike DEVICE_ID_KEY, which is shared on purpose.
// The init file is per plugin and vault, and localStorage is not, so a shared counter would read as a
// clone collision and wipe the device id.
const DEVICE_GEN_KEY = 'seek-device-gen-v1';

// crypto.randomUUID with a Math.random fallback.
function randId(): string {
    const c = crypto as { randomUUID?: () => string };
    if (c.randomUUID) return c.randomUUID();
    return 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g, ch => {
        const r = (Math.random() * 16) | 0;
        return (ch === 'x' ? r : (r & 0x3) | 0x8).toString(16);
    });
}

// Stable per-install id, e.g. "mobile-9f3a1c08". The prefix makes file names readable.
function resolveDeviceId(): string {
    // Raw localStorage on purpose. App#saveLocalStorage is vault-scoped, which would give one
    // device a different id per vault and change its sidecar file names.
    try {
        const existing = window.localStorage.getItem(DEVICE_ID_KEY);
        if (existing) return existing;
    } catch { /* unavailable: use an ephemeral id */ }
    const id = `${isMobilePlatform() ? 'mobile' : 'desktop'}-${randId().replace(/-/g, '').slice(0, 8)}`;
    try { window.localStorage.setItem(DEVICE_ID_KEY, id); } catch { /* best-effort */ }
    return id;
}

// Contents of seek-report.json. Entries stay one flat, type-tagged array for jq / pandas.
interface ReportData {
    generated: string;
    schemaVersion: number;
    thisDevice: string;
    thisSession: string;
    entryCount: number;
    includedCount: number;
    firstTimestamp: string | null;
    lastTimestamp: string | null;
    devices: Array<{ id: string; count: number }>;
    caps: Record<string, number>;
    // Whether paths, queries and titles were replaced by salted tokens (redact.ts), so a reader
    // can tell a redaction from an odd file name.
    redacted: boolean;
    entries: LogEntry[];
}

export class SeekLogger {
    private app: App;
    readonly deviceId: string;
    // Fresh per plugin load.
    readonly sessionId: string;
    // Dedup state by message; see ERROR_KEYS_MAX.
    private errAgg = new Map<string, { count: number; lastWritten: number; firstTs: string; lastTs: string; lastContext: string }>();
    private readonly logDir: string;
    private readonly pluginId: string;
    // Serializes writes to this device's log. Otherwise two callers could both see the file absent and
    // both create it, losing a line.
    private appendQueue: Promise<void> = Promise.resolve();
    private appendsSinceRotateCheck = 0;
    constructor(app: App, pluginId: string) {
        this.app = app;
        this.logDir = logDirFor(pluginId);
        this.pluginId = pluginId;
        this.deviceId = resolveDeviceId();
        this.sessionId = randId();
    }

    private logPath(): string { return `${this.logDir}/${LOG_PREFIX}${this.deviceId}.ndjson`; }
    private initPath(): string { return `${this.logDir}/${INIT_PREFIX}${this.deviceId}.json`; }
    private deviceGenKey(): string {
        const appId = (this.app as unknown as { appId?: string }).appId;
        return `${DEVICE_GEN_KEY}:${this.pluginId}${appId ? `:${appId}` : ''}`;
    }

    // Best-effort; creates only the leaf 'logs'.
    private async ensureDir(): Promise<void> {
        const adapter = this.app.vault.adapter;
        if (await adapter.exists(this.logDir).catch(() => false)) return;
        await adapter.mkdir(this.logDir).catch(() => { /* concurrent create; the write surfaces a real failure */ });
    }

    private stamp<T extends { type: string; timestamp: string }>(entry: T): T & LogMeta {
        return { ...entry, deviceId: this.deviceId, sessionId: this.sessionId };
    }

    // appendLine never rejects, so a failure can't poison the queue.
    async append(entry: LogEntry): Promise<void> {
        const stamped = this.stamp(entry);
        const line = JSON.stringify(stamped) + '\n';
        const run = this.appendQueue.then(() => this.appendLine(line));
        this.appendQueue = run;
        return run;
    }

    private async appendLine(line: string): Promise<void> {
        const adapter = this.app.vault.adapter;
        await this.ensureDir();
        const path = this.logPath();
        if (++this.appendsSinceRotateCheck >= ROTATE_CHECK_INTERVAL_APPENDS) {
            this.appendsSinceRotateCheck = 0;
            // Not the public rotateIfOversize(): this call is itself running on appendQueue, so
            // waiting for a new link on it would deadlock.
            await this.rotateIfOversizeLocked();
        }
        const exists = await adapter.exists(path).catch(() => false);
        if (!exists) {
            try { await adapter.write(path, line); }
            catch (e) { console.error('[seek] log create failed:', e); }
            return;
        }
        try {
            await adapter.append(path, line);
        } catch (e) {
            // append can fail on iOS under iCloud contention; rewrite to keep the prior data.
            console.error('[seek] log append failed, falling back to read+rewrite:', e);
            try {
                const existing = await adapter.read(path);
                await adapter.write(path, existing + line);
            } catch (e2) {
                console.error('[seek] log read+rewrite also failed:', e2);
            }
        }
    }

    async writeInit(entry: InitEntry): Promise<void> {
        try {
            await this.ensureDir();
            await this.detectCloneCollision();
            const gen = (this.lastWrittenGeneration() ?? 0) + 1;
            // `_gen` is private to detectCloneCollision, not part of the InitEntry schema.
            const payload = { ...this.stamp(entry), _gen: gen };
            await this.app.vault.adapter.write(this.initPath(), JSON.stringify(payload, null, 2));
            this.rememberWrittenGeneration(gen);
        } catch (e) {
            console.error('[seek] init file write failed:', e);
        }
    }

    // Null if this install has never recorded one.
    private lastWrittenGeneration(): number | null {
        try {
            const raw = window.localStorage.getItem(this.deviceGenKey());
            const n = raw === null ? NaN : Number(raw);
            return Number.isFinite(n) ? n : null;
        } catch { return null; }
    }

    private rememberWrittenGeneration(gen: number): void {
        try { window.localStorage.setItem(this.deviceGenKey(), String(gen)); } catch { /* best-effort */ }
    }

    // A backup/restore clones localStorage, so two live devices can share one deviceId and write the
    // same files. Only this install should write its init file, so a generation there that we didn't
    // write means another install did. With no file or no remembered generation there is no baseline,
    // which is never treated as a collision.
    private async detectCloneCollision(): Promise<void> {
        try {
            const raw = await this.app.vault.adapter.read(this.initPath());
            const parsed = JSON.parse(raw) as { _gen?: unknown };
            const fileGen = typeof parsed._gen === 'number' ? parsed._gen : null;
            const expected = this.lastWrittenGeneration();
            if (fileGen === null || expected === null || fileGen === expected) return;
            const reason = `deviceId "${this.deviceId}" init file is at generation ${fileGen}, this install last wrote ${expected} — a write landed on our per-device file that we didn't make (likely a cloned/restored device sharing this deviceId)`;
            await this.appendError('device-clone-detected', new Error(reason)).catch(() => {});
            this.regenerateDeviceId(reason);
        } catch { /* file absent or malformed: nothing to compare */ }
    }

    // Forget the stored identity so the next load mints a new id. this.deviceId is not swapped now:
    // it is already in this session's paths and captured by other modules.
    private regenerateDeviceId(reason: string): void {
        try {
            window.localStorage.removeItem(DEVICE_ID_KEY);
            window.localStorage.removeItem(this.deviceGenKey());
        } catch { /* best-effort */ }
        console.error(`[seek] cloned-device collision — regenerating deviceId on next load: ${reason}`);
    }

    async appendError(context: string, e: unknown): Promise<void> {
        const message = e instanceof Error ? e.message : String(e);
        const stack = e instanceof Error ? (e.stack ?? null) : null;
        const ts = new Date().toISOString();
        // The console is never throttled; only the file is deduped.
        console.error(`[seek] error in "${context}":`, e);
        if (stack) console.error('[seek] stack:', stack);
        const key = message.slice(0, ERROR_KEY_MAXLEN);
        const agg = this.errAgg.get(key);
        if (!agg) {
            if (this.errAgg.size >= ERROR_KEYS_MAX) {
                const oldest = [...this.errAgg.keys()][0];   // insertion order
                if (oldest !== undefined) this.errAgg.delete(oldest);
            }
            this.errAgg.set(key, { count: 1, lastWritten: 1, firstTs: ts, lastTs: ts, lastContext: context });
            const entry: ErrorEntry = { type: 'error', timestamp: ts, context, message, stack };
            await this.append(entry);
            return;
        }
        agg.count += 1;
        agg.lastTs = ts;
        agg.lastContext = context;
        // Power-of-two milestones only. The first row already has the stack.
        if ((agg.count & (agg.count - 1)) === 0) {
            agg.lastWritten = agg.count;
            const entry: ErrorEntry = { type: 'error', timestamp: ts, context, message, stack: null, repeated: agg.count };
            await this.append(entry);
        }
    }

    // fallbackDeviceId covers entries written before rows carried a deviceId.
    private parseLog(raw: string, fallbackDeviceId: string): LogEntry[] {
        const out: LogEntry[] = [];
        for (const line of raw.split('\n')) {
            if (!line.trim()) continue;
            try {
                const e = JSON.parse(line) as LogEntry;
                if (!e.deviceId) e.deviceId = fallbackDeviceId;
                out.push(e);
            } catch (err) {
                console.warn('[seek] skipping malformed log line:', line.slice(0, 200), err);
            }
        }
        return out;
    }

    // This device's log only.
    async readAll(): Promise<LogEntry[]> {
        try {
            return this.parseLog(await this.app.vault.adapter.read(this.logPath()), this.deviceId);
        } catch {
            return [];
        }
    }

    // Every device's log plus the legacy file, merged by timestamp.
    async readAllDevices(): Promise<LogEntry[]> {
        const adapter = this.app.vault.adapter;
        const all: LogEntry[] = [];

        // Read our own log and the legacy file directly: adapter.list() path semantics differ between
        // desktop and mobile. list() then adds other devices' logs, best-effort. The root is listed
        // too, because a device on an old build may still write there.
        const candidates = new Set<string>([this.logPath(), `${this.logDir}/${LEGACY_LOG_BASE}`]);
        for (const dir of [this.logDir, '']) {
            try {
                const listed = await adapter.list(dir);
                for (const f of listed.files ?? []) {
                    const base = (f.split('/').pop() ?? '').replace(/^\/+/, '');
                    if (base === LEGACY_LOG_BASE || (base.startsWith(LOG_PREFIX) && base.endsWith('.ndjson'))) {
                        candidates.add(f.replace(/^\/+/, ''));
                    }
                }
            } catch { /* list failed: own log + legacy are still covered */ }
        }

        for (const path of candidates) {
            const base = path.split('/').pop() ?? path;
            const fallback = base === LEGACY_LOG_BASE ? 'legacy' : base.slice(LOG_PREFIX.length, -'.ndjson'.length);
            try {
                all.push(...this.parseLog(await adapter.read(path), fallback));
            } catch { /* absent or not yet downloaded from iCloud */ }
        }
        all.sort((a, b) => (a.timestamp < b.timestamp ? -1 : a.timestamp > b.timestamp ? 1 : 0));
        return all;
    }

    async clear(): Promise<void> {
        const adapter = this.app.vault.adapter;
        if (await adapter.exists(this.logPath()).catch(() => false)) {
            await adapter.write(this.logPath(), '');
        }
    }

    // Queued, so its read-then-overwrite can't race an append and drop the appended line. appendLine
    // already runs on the queue and must call rotateIfOversizeLocked directly.
    async rotateIfOversize(): Promise<void> {
        const run = this.appendQueue.then(() => this.rotateIfOversizeLocked());
        this.appendQueue = run;
        return run;
    }

    // See MAX_LOG_BYTES. stat avoids reading a log that is within bounds.
    private async rotateIfOversizeLocked(): Promise<void> {
        const adapter = this.app.vault.adapter;
        const path = this.logPath();
        try {
            let raw: string | null = null;
            let size: number | null = null;
            try { size = (await adapter.stat(path))?.size ?? null; } catch { /* unsupported: measure by reading below */ }
            if (size === null) {
                raw = await adapter.read(path).catch(() => null);
                if (raw === null) return;          // absent or unreadable
                size = raw.length;
            }
            if (size <= MAX_LOG_BYTES) return;
            if (raw === null) raw = await adapter.read(path);
            const cut = raw.length - KEEP_LOG_BYTES;
            const nl = raw.indexOf('\n', cut);
            const tail = nl >= 0 ? raw.slice(nl + 1) : raw.slice(cut);
            await adapter.write(path, tail);
        } catch (e) {
            console.error('[seek] log rotation failed:', e);
        }
    }

    // Move data files that old builds wrote at the vault root into the log folder. Runs on every
    // load. The report stays at the root. Returns the count moved.
    async migrateRootFiles(): Promise<number> {
        const adapter = this.app.vault.adapter;
        const root = await adapter.list('').catch(() => null);
        if (!root) return 0;
        // Per-device names and the older ones without a device segment.
        const isDataFile = (base: string): boolean =>
            base === LEGACY_LOG_BASE || base === 'seek-init.json' || base === 'seek-captures.ndjson' ||
            (base.startsWith(LOG_PREFIX) && base.endsWith('.ndjson')) ||
            (base.startsWith(INIT_PREFIX) && base.endsWith('.json')) ||
            (base.startsWith(CAPTURE_PREFIX) && base.endsWith('.ndjson'));
        const toMove = (root.files ?? [])
            .map(f => f.replace(/^\/+/, ''))
            .filter(f => !f.includes('/') && isDataFile(f)); // root level only
        if (toMove.length === 0) return 0;
        await this.ensureDir();
        let moved = 0;
        for (const src of toMove) {
            const dest = `${this.logDir}/${src}`;
            if (await adapter.exists(dest).catch(() => false)) {
                // Already moved, here or by another device: drop the root duplicate.
                await adapter.remove(src).catch(() => {});
                continue;
            }
            try {
                await adapter.rename(src, dest);
                moved++;
            } catch (e) {
                await this.appendError('logger-migrate-root', e).catch(() => {});
            }
        }
        return moved;
    }

    // Write the exact tally for any message whose count moved past its last milestone.
    async flushErrorAggregates(): Promise<void> {
        for (const [key, agg] of this.errAgg) {
            if (agg.count <= agg.lastWritten) continue;
            agg.lastWritten = agg.count;
            const summary: ErrorEntry = {
                type: 'error', timestamp: agg.lastTs,
                context: agg.lastContext, message: key,
                stack: null, repeated: agg.count,
            };
            await this.append(summary);
        }
    }

    // Remove other devices' logs with no entry within ORPHAN_LOG_MAX_AGE_MS; nothing else caps a
    // retired device's file. A device that returns just recreates its file.
    async pruneOrphanLogs(): Promise<void> {
        const adapter = this.app.vault.adapter;
        const mine = this.logPath();
        const listed = await adapter.list(this.logDir).catch(() => null);
        if (!listed) return;
        const now = Date.now();
        for (const path of listed.files ?? []) {
            const norm = path.replace(/^\/+/, '');
            const base = norm.split('/').pop() ?? '';
            const isLog = base === LEGACY_LOG_BASE || (base.startsWith(LOG_PREFIX) && base.endsWith('.ndjson'));
            // Legacy captures are never read; prune them by the same rule.
            const isCapture = base === 'seek-captures.ndjson' || (base.startsWith(CAPTURE_PREFIX) && base.endsWith('.ndjson'));
            if ((!isLog && !isCapture) || norm === mine) continue;   // never this device's live log
            try {
                const lastTs = this.lastTimestampOf(await adapter.read(norm));
                if (lastTs === null) continue;        // empty or unreadable: leave it
                if (now - Date.parse(lastTs) <= ORPHAN_LOG_MAX_AGE_MS) continue;
                await adapter.remove(norm);
                if (base.startsWith(LOG_PREFIX)) {    // and the paired init file
                    const dev = base.slice(LOG_PREFIX.length, -'.ndjson'.length);
                    await adapter.remove(`${this.logDir}/${INIT_PREFIX}${dev}.json`).catch(() => {});
                }
            } catch { /* retried on next load */ }
        }
    }

    // Timestamp of the last parseable line; tolerates a torn tail.
    private lastTimestampOf(raw: string): string | null {
        const lines = raw.split('\n');
        for (let i = lines.length - 1; i >= 0; i--) {
            const line = lines[i].trim();
            if (!line) continue;
            try {
                const ts = (JSON.parse(line) as { timestamp?: string }).timestamp;
                if (ts) return ts;
            } catch { /* torn line: keep scanning up */ }
        }
        return null;
    }

    async buildReportData(redact = false): Promise<ReportData> {
        await this.flushErrorAggregates();
        const entries = await this.readAllDevices();
        const byDevice = new Map<string, number>();
        for (const e of entries) byDevice.set(e.deviceId ?? 'legacy', (byDevice.get(e.deviceId ?? 'legacy') ?? 0) + 1);
        // Newest first, up to REPORT_CAPS per type; then back to ascending order.
        const kept: LogEntry[] = [];
        const perType = new Map<string, number>();
        for (let i = entries.length - 1; i >= 0; i--) {
            const e = entries[i];
            const cap = REPORT_CAPS[e.type];
            if (cap !== undefined) {
                const n = perType.get(e.type) ?? 0;
                if (n >= cap) continue;
                perType.set(e.type, n + 1);
            }
            kept.push(e);
        }
        kept.reverse();
        // Old rows can carry a 50-row trace; the report uses 10.
        const trimmed = kept.map(e => {
            if (e.type !== 'search') return e;
            const s = e as SearchEntry;
            return s.fusedTop50 && s.fusedTop50.length > 10 ? { ...s, fusedTop50: s.fusedTop50.slice(0, 10) } : e;
        });
        // Redact only the report copy; the local log keeps real paths. The fresh salt means tokens
        // match within one report but not across two.
        const reported = redact ? redactEntries(trimmed, randId()) : trimmed;
        return {
            generated: new Date().toISOString(),
            schemaVersion: LOG_SCHEMA_VERSION,
            thisDevice: this.deviceId,
            thisSession: this.sessionId,
            entryCount: entries.length,
            includedCount: trimmed.length,
            firstTimestamp: entries[0]?.timestamp ?? null,
            lastTimestamp: entries.at(-1)?.timestamp ?? null,
            devices: [...byDevice.entries()].sort((a, b) => b[1] - a[1]).map(([id, count]) => ({ id, count })),
            caps: REPORT_CAPS,
            redacted: redact,
            entries: reported,
        };
    }

    // Short human summary of the already built data.
    private summarize(d: ReportData): string {
        const lines: string[] = [];
        lines.push('# Seek Diagnostic Report');
        lines.push(`\n_Generated ${d.generated} · log schema v${d.schemaVersion}_`);
        if (d.entryCount === 0) {
            lines.push('\nNo data recorded yet. Run a search or reindex to populate the log.');
            return lines.join('\n') + '\n';
        }
        const searches = filterByType<SearchEntry>(d.entries, 'search');
        const indexes = filterByType<IndexCompleteEntry>(d.entries, 'index-complete');
        const errors = filterByType<ErrorEntry>(d.entries, 'error');
        const crashes = filterByType<CrashDetectedEntry & LogMeta>(d.entries, 'crash-detected');
        const lastInit = filterByType<InitEntry>(d.entries, 'init').at(-1);
        const lastPlatform = filterByType<PlatformEntry>(d.entries, 'platform').at(-1);
        const lastLoad = filterByType<LoadEntry>(d.entries, 'load').at(-1);

        // The banner must state which mode produced this file. Redacted mode still says to review:
        // the sweep is thorough, not a guarantee.
        lines.push(d.redacted
            ? '\n> [!info] Redacted report — note paths, titles, and query text were replaced by salted tokens (`note-3f9a21c4.md`). Identical tokens mean the identical note, so the diagnostics still read. Please still skim before sharing.'
            : '\n> [!warning] Review before sharing — this report includes your recent search queries and matching note paths (but **not** note contents). Turn on **Redact report** in Seek settings to replace them with anonymous tokens.');
        lines.push(`\n**Full data:** \`${REPORT_JSON_PATH}\` — parse that for analysis; this \`.md\` is a human summary.`);
        lines.push('\n## At a Glance');
        lines.push(`- This device: \`${d.thisDevice}\` · session \`${d.thisSession}\``);
        lines.push(`- Events: ${d.includedCount} in report${d.includedCount < d.entryCount ? ` of ${d.entryCount} total (older high-volume entries capped — see \`caps\` in the JSON)` : ''} · ${d.firstTimestamp} → ${d.lastTimestamp}`);
        lines.push(`- Devices: ${d.devices.map(x => `\`${x.id}\` (${x.count})`).join(', ')}`);
        if (lastInit) lines.push(`- Last init: v${lastInit.pluginVersion}, iframe ${lastInit.iframeReady ? '✅' : '❌'}${lastInit.error ? ` · ⚠️ \`${lastInit.error}\`` : ''}`);
        if (lastPlatform) {
            // requestAdapter can return a software fallback adapter that then fails ORT's WebGPU
            // init, so show the adapter, not just "yes".
            let gpu = lastPlatform.gpuAvailable ? 'yes' : 'no';
            if (lastPlatform.gpuAvailable && (lastPlatform.gpuAdapterDescription || lastPlatform.gpuIsFallbackAdapter)) {
                const parts = [];
                if (lastPlatform.gpuAdapterDescription) parts.push(lastPlatform.gpuAdapterDescription);
                if (lastPlatform.gpuIsFallbackAdapter) parts.push('⚠️ SOFTWARE FALLBACK');
                gpu += ` (${parts.join(', ')})`;
            }
            lines.push(`- Platform: ${lastPlatform.isMobile ? 'mobile' : 'desktop'} · GPU ${gpu} · storage ${fmtMB(lastPlatform.storageUsedMB)} / ${fmtMB(lastPlatform.storageQuotaMB)}`);
        }
        // Absent when no load ever succeeded, itself a signal.
        if (lastLoad) {
            // Raw ORT/Dawn output can be multiline with backticks, which would break this list item.
            const errText = lastLoad.webgpuError ? lastLoad.webgpuError.replace(/[`\n\r]/g, ' ').slice(0, 300) : null;
            const webgpuNote = errText ? ` · webgpu fell back: \`${errText}\`` : '';
            // Older rows lack the proxy fields, and undefined must read as "not attempted".
            const proxyNote = lastLoad.proxy === true ? ' · proxy worker'
                : (lastLoad.proxyAttempted === true ? ' · ⚠️ proxy fell back to main thread' : '');
            lines.push(`- Last model load: ${lastLoad.actualDevice} (dtype=${lastLoad.dtype})${lastLoad.glue ? ` · glue ${lastLoad.glue}` : ''}${proxyNote}${webgpuNote}`);
        }
        lines.push(`- Searches ${searches.length} · index runs ${indexes.length} · errors ${errors.length} · crashes ${crashes.length}`);
        // Main-thread stalls by Seek phase. 'idle' = outside every Seek phase.
        const longTasks = filterByType<LongTaskEntry>(d.entries, 'long-task');
        if (longTasks.length > 0) {
            const byCtx = new Map<string, { n: number; totalMs: number; maxMs: number }>();
            for (const t of longTasks) {
                const s = byCtx.get(t.context) ?? { n: 0, totalMs: 0, maxMs: 0 };
                s.n++; s.totalMs += t.durationMs; s.maxMs = Math.max(s.maxMs, t.durationMs);
                byCtx.set(t.context, s);
            }
            const parts = [...byCtx.entries()]
                .sort((a, b) => b[1].totalMs - a[1].totalMs)
                .map(([ctx, s]) => `\`${ctx}\` ${s.n}× (${(s.totalMs / 1000).toFixed(1)} s total · max ${(s.maxMs / 1000).toFixed(1)} s)`);
            lines.push('\n## Main-Thread Stalls (long tasks ≥250 ms, capped sample)');
            for (const p of parts) lines.push(`- ${p}`);

            // Which frame ran the 'idle' stalls: this window or an iframe. Older rows have no culprit.
            const idle = longTasks.filter(t => t.context === 'idle' && t.culprit);
            if (idle.length > 0) {
                const byFrame = new Map<string, number>();
                for (const t of idle) {
                    const frame = t.containerSrc || t.containerId || t.containerName || t.culprit || 'unknown';
                    byFrame.set(frame, (byFrame.get(frame) ?? 0) + 1);
                }
                const split = [...byFrame.entries()].sort((a, b) => b[1] - a[1])
                    .map(([f, n]) => `\`${f}\` ${n}×`).join(', ');
                lines.push(`- ↳ unattributed (\`idle\`) stalls by frame: ${split} — \`self\` = this window (Obsidian core, another plugin, or Seek's own main thread), a descendant = an iframe.`);
            }

            const periodic = detectPeriodicStalls(longTasks);
            if (periodic) lines.push(`- ${describePeriodicStalls(periodic)}`);
        }
        // How many deltas were patched in place, why the others fell back to a full cache rebuild,
        // and how long the write mutex was held (a search issued mid-commit waits that long).
        const deltas = filterByType<DeltaApplyEntry>(d.entries, 'delta-apply');
        if (deltas.length > 0) {
            const applied = deltas.filter(x => x.appliedIncrementally).length;
            const byReason = new Map<string, number>();
            for (const x of deltas) {
                const r = x.fallbackReason ?? x.skippedBecause;
                if (!x.appliedIncrementally && r) byReason.set(r, (byReason.get(r) ?? 0) + 1);
            }
            const holds = deltas.map(x => x.mutexHoldMs).sort((a, b) => a - b);
            const maxHold = holds[holds.length - 1];
            const p95Hold = holds[Math.min(holds.length - 1, Math.floor(holds.length * 0.95))];
            lines.push('\n## Incremental Patches (delta-apply)');
            lines.push(`- ${applied}/${deltas.length} applied in place · mutex hold p95 ${p95Hold.toFixed(0)} ms · max ${maxHold.toFixed(0)} ms`);
            if (byReason.size > 0) {
                const parts = [...byReason.entries()].sort((a, b) => b[1] - a[1])
                    .map(([r, n]) => `\`${r}\` ${n}×`).join(', ');
                lines.push(`- fallbacks (full cache rebuild): ${parts}`);
            }
        }
        if (crashes.length > 0) {
            const c = crashes[crashes.length - 1];
            lines.push('\n## ⚠️ Last Crash');
            lines.push(`- ${c.timestamp} · \`${c.deviceId ?? '?'}\` · **${c.verdict}**`);
        }
        if (errors.length > 0) {
            lines.push('\n## Recent Errors');
            for (const e of errors.slice(-5)) lines.push(`- \`${e.context}\` — ${e.message}`);
        }
        return lines.join('\n') + '\n';
    }

    // Write both report files; returns the .md path, which is the one to open.
    async writeReport(redact = false): Promise<string> {
        const adapter = this.app.vault.adapter;
        const data = await this.buildReportData(redact);
        await adapter.write(REPORT_JSON_PATH, JSON.stringify(data, null, 2));
        await adapter.write(REPORT_PATH, this.summarize(data));
        return REPORT_PATH;
    }
}

function filterByType<T extends LogEntry>(entries: LogEntry[], type: T['type']): T[] {
    return entries.filter((e): e is T => e.type === type);
}

function fmtMB(v: number | null): string { return v == null ? 'unknown' : `${v.toFixed(0)} MB`; }
