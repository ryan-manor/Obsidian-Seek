// IndexedDB-backed index store.
//
// Schema (one database, seven stores):
//   chunk_meta  chunk_id -> ChunkMeta (everything but the body)
//   chunk_body  chunk_id -> content string
//   embeddings  chunk_id -> QuantVec {q: Int8Array(d), s}, the exact-rerank tier (quant.ts)
//   binary      chunk_id -> Uint8Array(ceil(d/8)), the sign-bit candidate tier (binary.ts)
//   files       note_path -> FileRecord
//   meta        singletons: config, reindex job, sign source
//   bm25        packed BM25 snapshot + stamp
// Separate stores let each search stage read only its own bytes.
//
// iOS: never allocate one Uint8Array over ~50 MB. The OS kills the WebView with no JS error.

import type { Chunk, ChunkMeta } from './types';
import { signBitsFromInt8 } from './binary';
import { quantizeInt8, type QuantVec } from './quant';
import type { PackedBm25 } from './bm25-codec';
import { sizeOfRow, type SizingRule, type StoreSizeRow } from './index-size';
import { ACTIVE_MODEL_SPEC } from './model-registry';

// IndexedDB is origin-scoped and every Obsidian vault window shares one origin, so an unscoped
// name is one database shared by all open vaults: a reindex in one would delete the others'.
// The full name is `<pluginId>-index:<appId>`: appId (Obsidian's stable vault id) separates
// vaults, the plugin id separates two Seek builds in one vault. This bare name is the legacy one.
const LEGACY_DB_NAME = 'seek-index';

// Per-plugin name prefix; open() appends the vault scope. 'seek' must keep mapping to
// LEGACY_DB_NAME, or released installs would lose their index.
export function indexDbPrefix(pluginId: string): string {
    return `${pluginId}-index`;
}
// Bump on any change to stored shapes, chunk_ids or stored spans that a delta can't migrate, and
// add the matching drop branch in onupgradeneeded: identity.ts leaves dbVersion out of its rebuild
// gate because the upgrade itself drops the data. Purely additive stores need a bump but no drop.
export const DB_VERSION = 11;
// Version of the MetaConfig record shape, not of the IDB layout. Carried into the identity tuple
// but not compared (identity.ts). Bump only when MetaConfig's field semantics change.
export const META_SCHEMA_VERSION = 2;
// Thrown by requireDb after the connection was closed (unload, or a versionchange from another
// window). The indexer matches it to abort the whole pass instead of failing file by file.
export const STORE_NOT_OPENED = 'IndexStore not opened';
export function isStoreClosedError(e: unknown): boolean {
    return e instanceof Error && e.message === STORE_NOT_OPENED;
}
// Storage quota exhausted. Matched by name, not instanceof: the error can come from another realm.
export function isQuotaError(e: unknown): boolean {
    return typeof e === 'object' && e !== null && (e as { name?: unknown }).name === 'QuotaExceededError';
}
// iOS suspending the app aborts every open transaction in WebKit's storage process
// (NetworkStorageManager::suspend -> UniqueIDBDatabase::abortActiveTransactions; WebKit bug 202705,
// open). Requests of ours still on their way then fail with one of these. The connection is fine:
// WebKit's advice is to run the transaction again.
export function isSuspendAbort(e: unknown): boolean {
    const m = String((e as { message?: unknown } | null)?.message ?? '');
    return /without an in-progress transaction|aborted while its process was suspended|commit transaction that is not running/i.test(m);
}
const SUSPEND_RETRY_MS = [50, 300, 1500];   // timers freeze with the app, so these run after it wakes
async function rerunAfterSuspend<T>(op: () => Promise<T>): Promise<T> {
    for (let i = 0; ; i++) {
        try { return await op(); } catch (e) {
            if (i >= SUSPEND_RETRY_MS.length || !isSuspendAbort(e)) throw e;
            await new Promise(ok => window.setTimeout(ok, SUSPEND_RETRY_MS[i]));
        }
    }
}
const STORE_CHUNKS = 'chunks';        // legacy (pre-v8), only deleted on upgrade
const STORE_CHUNK_META = 'chunk_meta'; // Chunk minus `content`
const STORE_CHUNK_BODY = 'chunk_body';
const STORE_EMBEDDINGS = 'embeddings';
const STORE_BINARY = 'binary';
const STORE_FILES = 'files';
const STORE_META = 'meta';
const REINDEX_JOB_KEY = 'reindexJob';
const SIGN_SOURCE_KEY = 'signSource';   // meta store; present = every `binary` row comes from its int8 row
const SIGN_SOURCE = 'int8';
const STORE_BM25 = 'bm25';

const META_KEY = 'config';
const BM25_KEY = 'index';
const BM25_PUBLISHED_KEY = 'published';

// `stamp` is opaque here; search.ts uses it to decide whether the snapshot fits the live corpus
// and analyzer. Records from old builds carry `json` instead of `packed` and fail the stamp check.
export interface Bm25Record {
    packed?: PackedBm25;
    stamp: unknown;
}

// One store's records, captured by compact(). inlineKey: the store takes its key from the value
// (keyPath), so records are put back without an explicit key.
export interface StoreSnapshot {
    store: string;
    inlineKey: boolean;
    records: { key: IDBValidKey; value: unknown }[];
}

// One re-put. `key` is absent for in-line stores, where passing one throws DataError.
export interface RestoreOp { store: string; value: unknown; key?: IDBValidKey }
export function planRestoreOps(snapshot: StoreSnapshot[]): RestoreOp[] {
    const ops: RestoreOp[] = [];
    for (const s of snapshot) {
        for (const r of s.records) {
            ops.push(s.inlineKey
                ? { store: s.store, value: r.value }
                : { store: s.store, value: r.value, key: r.key });
        }
    }
    return ops;
}

// In write-back order.
const COMPACTION_STORES: { store: string; inlineKey: boolean }[] = [
    { store: STORE_CHUNK_META, inlineKey: true },
    { store: STORE_CHUNK_BODY, inlineKey: false },
    { store: STORE_EMBEDDINGS, inlineKey: false },
    { store: STORE_BINARY,     inlineKey: false },
    { store: STORE_FILES,      inlineKey: true },
    { store: STORE_META,       inlineKey: false },
    { store: STORE_BM25,       inlineKey: false },
];

export interface FileRecord {
    note_path: string;
    mtimeMs: number;
    chunk_ids: string[];
    // cyrb53 of the file's raw bytes. Tells a real edit from an mtime-only re-stamp: iCloud
    // re-stamps synced files without changing them. Records without it re-embed on an mtime change.
    contentHash?: string;
    // Embed-failure quarantine: set when some chunks still failed after a batch retry and a solo
    // retry. The record commits the chunks that did embed and keeps the file 'clean'; without it
    // every reconcile would retry the file, reload the model twice and never stamp the identity.
    // Lifted by a content change, a full reindex, a peer sidecar that covers the file, or a new
    // plugin version (classifyFileDelta).
    embedFailedChunks?: number;      // chunks missing from chunk_ids
    embedFailPluginVersion?: string; // build that recorded the failure
}

// Chunk ids no FILES record references: left behind when a record was overwritten or a delete
// event was missed. They can still surface in search until search.ts sweepOrphanChunks runs.
export function findOrphanChunkIds(allChunkIds: string[], referenced: ReadonlySet<string>): string[] {
    return allChunkIds.filter(id => !referenced.has(id));
}

// The one rule for "is this file dirty?". Called first with only the mtime, then again with the
// hash if the answer was 'check-bytes', so clean files are never read.
//   'dirty'       (re)embed: never indexed, no stored hash, or the bytes changed
//   'clean'       up to date
//   'check-bytes' the mtime moved: hash the bytes and call again with liveHash
export type DeltaDecision = 'dirty' | 'clean' | 'check-bytes';
export function classifyFileDelta(
    prev: Pick<FileRecord, 'mtimeMs' | 'contentHash' | 'embedFailPluginVersion'> | undefined,
    liveMtime: number,
    liveHash?: string,
    livePluginVersion?: string,
): DeltaDecision {
    if (prev === undefined) return 'dirty';
    // A file quarantined by a different build gets one retry, since that build may have fixed the
    // embed path. Quarantined by this build: the unchanged mtime or hash below reads 'clean'.
    if (prev.embedFailPluginVersion !== undefined && livePluginVersion !== undefined
        && prev.embedFailPluginVersion !== livePluginVersion) return 'dirty';
    // Not <=: a file restored from backup has different bytes behind an older mtime.
    if (liveMtime === prev.mtimeMs) return 'clean';
    if (prev.contentHash === undefined) return 'dirty'; // legacy record: re-embedding stores the hash
    if (liveHash === undefined) return 'check-bytes';
    return liveHash === prev.contentHash ? 'clean' : 'dirty';
}

export interface MetaConfig {
    embeddingDim: number;
    lastIndexedAt: string | null;
    schemaVersion: number;
    // Model that produced the stored vectors. Absent on old indexes (all english-r2).
    modelId?: string;
    // The build the vectors and chunk_ids were produced under. Absent reads as a mismatch. Only a
    // full reindex or a rebuild from sidecar may stamp new values; a delta carries the old ones
    // forward. See identity.ts for which fields force a rebuild.
    chunkerVersion?: number;
    analyzerVersion?: string;
    revision?: string | null;
    // Non-default chunking the index was built with (para-chunks.ts chunkingProfile); absent = default.
    chunking?: string;
    // Corpus dense-cosine background (dense-stats.ts) for display calibration and the
    // answerability gate: z = (cos - bgMean) / bgStd. Computed at full reindex, carried by deltas.
    // Absent = calibration off. Not a ranking input: fusing it lowers ranking quality.
    bgMean?: number;
    bgStd?: number;
}

function deleteDbWithBlockGuard(dbName: string): Promise<void> {
    return new Promise<void>((resolve, reject) => {
        const req = indexedDB.deleteDatabase(dbName);
        let blockedTimer: number | null = null;
        req.onsuccess = () => {
            if (blockedTimer != null) window.clearTimeout(blockedTimer);
            resolve();
        };
        req.onerror = () => {
            if (blockedTimer != null) window.clearTimeout(blockedTimer);
            reject(req.error ?? new Error(`deleteDatabase(${dbName}) failed`));
        };
        req.onblocked = () => {
            // Another window may close shortly, so wait before failing.
            console.warn('[seek] deleteDatabase blocked — waiting up to 10 s for other connections to close');
            blockedTimer = window.setTimeout(() => {
                reject(new Error(
                    `deleteDatabase blocked: another Obsidian window/tab is holding the ${dbName} ` +
                    'IndexedDB open. Close other Obsidian windows for this vault and retry.',
                ));
            }, 10_000);
        };
    });
}

// allowRecovery: on a VersionError (the database was built by a newer Seek) delete the index and
// reopen empty, instead of failing plugin load. One retry only. Exported for tests.
export function openDb(dbName: string, allowRecovery = true): Promise<IDBDatabase> {
    return new Promise((resolve, reject) => {
        const req = indexedDB.open(dbName, DB_VERSION);
        req.onerror = () => {
            const err = req.error;
            if (allowRecovery && err instanceof DOMException && err.name === 'VersionError') {
                // Match on .name only: the message depends on locale and engine.
                console.warn(`[seek] ${dbName} was built by a newer Seek — rebuilding the index`);
                deleteDbWithBlockGuard(dbName).then(
                    () => resolve(openDb(dbName, /*allowRecovery*/ false)),
                    reject,
                );
                return;
            }
            reject(err ?? new Error(`indexedDB.open(${dbName}) failed`));
        };
        req.onsuccess = () => {
            const db = req.result;
            // Another window is upgrading or deleting the DB; it is blocked until we close.
            db.onversionchange = () => {
                console.warn('[seek] versionchange received — closing connection to allow schema upgrade');
                db.close();
            };
            resolve(db);
        };
        req.onupgradeneeded = (event) => {
            const db = req.result;
            const oldVersion = event.oldVersion;

            // Old vector format and path-based chunk_ids. meta is kept in every branch here.
            if (oldVersion > 0 && oldVersion < 3) {
                if (db.objectStoreNames.contains(STORE_CHUNKS)) db.deleteObjectStore(STORE_CHUNKS);
                if (db.objectStoreNames.contains(STORE_EMBEDDINGS)) db.deleteObjectStore(STORE_EMBEDDINGS);
                if (db.objectStoreNames.contains(STORE_FILES)) db.deleteObjectStore(STORE_FILES);
            }

            // Vectors from another model or in fp32. Any origin from v3 to v5 lands here.
            if (oldVersion >= 3 && oldVersion < 6) {
                if (db.objectStoreNames.contains(STORE_CHUNKS)) db.deleteObjectStore(STORE_CHUNKS);
                if (db.objectStoreNames.contains(STORE_EMBEDDINGS)) db.deleteObjectStore(STORE_EMBEDDINGS);
                if (db.objectStoreNames.contains(STORE_BINARY)) db.deleteObjectStore(STORE_BINARY);
                if (db.objectStoreNames.contains(STORE_FILES)) db.deleteObjectStore(STORE_FILES);
            }

            // Pre-split `chunks` store.
            if (oldVersion >= 6 && oldVersion < 8) {
                if (db.objectStoreNames.contains(STORE_CHUNKS)) db.deleteObjectStore(STORE_CHUNKS);
                if (db.objectStoreNames.contains(STORE_EMBEDDINGS)) db.deleteObjectStore(STORE_EMBEDDINGS);
                if (db.objectStoreNames.contains(STORE_BINARY)) db.deleteObjectStore(STORE_BINARY);
                if (db.objectStoreNames.contains(STORE_FILES)) db.deleteObjectStore(STORE_FILES);
            }

            // Stores keyed by old chunk_ids. bm25 is kept: its stamp gates it.
            if (oldVersion >= 8 && oldVersion < 9) {
                if (db.objectStoreNames.contains(STORE_CHUNK_META)) db.deleteObjectStore(STORE_CHUNK_META);
                if (db.objectStoreNames.contains(STORE_CHUNK_BODY)) db.deleteObjectStore(STORE_CHUNK_BODY);
                if (db.objectStoreNames.contains(STORE_EMBEDDINGS)) db.deleteObjectStore(STORE_EMBEDDINGS);
                if (db.objectStoreNames.contains(STORE_BINARY)) db.deleteObjectStore(STORE_BINARY);
                if (db.objectStoreNames.contains(STORE_FILES)) db.deleteObjectStore(STORE_FILES);
            }

            // v9: chunk_ids changed. v10: start_line / end_line became raw-file lines, and a delta
            // keyed on mtime would leave a mix of both. bm25 is kept: its stamp gates it.
            if (oldVersion >= 9 && oldVersion < 11) {
                if (db.objectStoreNames.contains(STORE_CHUNK_META)) db.deleteObjectStore(STORE_CHUNK_META);
                if (db.objectStoreNames.contains(STORE_CHUNK_BODY)) db.deleteObjectStore(STORE_CHUNK_BODY);
                if (db.objectStoreNames.contains(STORE_EMBEDDINGS)) db.deleteObjectStore(STORE_EMBEDDINGS);
                if (db.objectStoreNames.contains(STORE_BINARY)) db.deleteObjectStore(STORE_BINARY);
                if (db.objectStoreNames.contains(STORE_FILES)) db.deleteObjectStore(STORE_FILES);
            }

            // The legacy `chunks` store is never recreated.
            if (!db.objectStoreNames.contains(STORE_CHUNK_META)) {
                db.createObjectStore(STORE_CHUNK_META, { keyPath: 'chunk_id' });
            }
            if (!db.objectStoreNames.contains(STORE_CHUNK_BODY)) {
                db.createObjectStore(STORE_CHUNK_BODY);
            }
            if (!db.objectStoreNames.contains(STORE_EMBEDDINGS)) {
                db.createObjectStore(STORE_EMBEDDINGS);
            }
            if (!db.objectStoreNames.contains(STORE_BINARY)) {
                db.createObjectStore(STORE_BINARY);
            }
            if (!db.objectStoreNames.contains(STORE_FILES)) {
                db.createObjectStore(STORE_FILES, { keyPath: 'note_path' });
            }
            if (!db.objectStoreNames.contains(STORE_META)) {
                // A new DB only ever gets int8-derived sign bits: no repack to do.
                db.createObjectStore(STORE_META).put(SIGN_SOURCE, SIGN_SOURCE_KEY);
            }
            if (!db.objectStoreNames.contains(STORE_BM25)) {
                db.createObjectStore(STORE_BM25);
            }
        };
    });
}

function awaitTx(tx: IDBTransaction): Promise<void> {
    return new Promise((resolve, reject) => {
        tx.oncomplete = () => resolve();
        // A failing request bubbles up here before tx.error is set, so take the request's own error.
        tx.onerror = ev => reject((ev.target as IDBRequest | null)?.error ?? tx.error ?? new Error('transaction failed'));
        tx.onabort = () => reject(tx.error ?? new Error('transaction aborted'));
    });
}

function awaitRequest<T>(req: IDBRequest<T>): Promise<T> {
    return new Promise((resolve, reject) => {
        req.onsuccess = () => resolve(req.result);
        req.onerror = () => reject(req.error ?? new Error('IndexedDB request failed'));
    });
}

// Walk `store` once, seeking to each wanted key in sorted order. Chunk ids are uniform hashes, so
// a bounded key range would read almost the whole store. For whole-corpus reads (getBodiesMap);
// per-query reads use collectByGets.
function collectByKeyJump<T>(
    store: IDBObjectStore,
    ids: string[],
    decode: (value: unknown) => T,
): Promise<Map<string, T>> {
    const sorted = Array.from(new Set(ids)).sort();
    const found = new Map<string, T>();
    return new Promise<Map<string, T>>((resolve, reject) => {
        if (sorted.length === 0) { resolve(found); return; }
        let i = 0;
        const cursor = store.openCursor(IDBKeyRange.lowerBound(sorted[0]));
        cursor.onsuccess = () => {
            const c = cursor.result;
            if (!c) { resolve(found); return; }
            const key = String(c.key);
            // Skip past targets that precede this row (absent from the store).
            while (i < sorted.length && sorted[i] < key) i++;
            if (i >= sorted.length) { resolve(found); return; }
            if (sorted[i] === key) {
                found.set(key, decode(c.value));
                i++;
                if (i >= sorted.length) { resolve(found); return; }
            }
            c.continue(sorted[i]);
        };
        cursor.onerror = () => reject(cursor.error ?? new Error('cursor read failed'));
    });
}

// Whole-store read in key order. Pages of getAllKeys + getAll, never a cursor: each cursor step is
// a round trip to the storage process, which is slow in WebKit. Pages keep one reply to a few MB.
const READ_PAGE_ROWS = 4096;
const BULK_BODY_MIN = 512;   // getBodiesMap: below this, always seek row by row
function readAllRows(store: IDBObjectStore, fn: (key: string, value: unknown) => void, page = READ_PAGE_ROWS): Promise<void> {
    return new Promise((resolve, reject) => {
        const next = (range: IDBKeyRange | null): void => {
            // Keys first: requests complete in order, so they are there when the values land.
            const keysReq = store.getAllKeys(range, page);
            const valsReq = store.getAll(range, page);
            keysReq.onerror = () => reject(keysReq.error ?? new Error('bulk read failed'));
            valsReq.onerror = () => reject(valsReq.error ?? new Error('bulk read failed'));
            valsReq.onsuccess = () => {
                const keys = keysReq.result, vals = valsReq.result as unknown[];
                try {
                    for (let i = 0; i < keys.length; i++) fn(String(keys[i]), vals[i]);
                    if (keys.length < page) resolve();
                    else next(IDBKeyRange.lowerBound(keys[keys.length - 1], true));
                } catch (e) { reject(e instanceof Error ? e : new Error(String(e))); }
            };
        };
        next(null);
    });
}

// One get() per id, all issued up front, aligned to the input order (missing = null). Faster than a
// cursor for per-query reads because the requests queue up in the storage process. One shared
// countdown, not a promise per row, which is measurably slower in WebKit.
function collectByGets(store: IDBObjectStore, ids: string[]): Promise<Array<unknown>> {
    return new Promise((resolve, reject) => {
        const out = new Array<unknown>(ids.length).fill(null);
        let left = ids.length;
        if (left === 0) { resolve(out); return; }
        ids.forEach((id, i) => {
            const req = store.get(id);
            req.onsuccess = () => {
                out[i] = req.result ?? null;
                if (--left === 0) resolve(out);
            };
            req.onerror = () => reject(req.error ?? new Error('IndexedDB request failed'));
        });
    });
}

export function stripContent(c: Chunk): ChunkMeta {
    const { content, ...meta } = c;
    void content;
    return meta;
}

export class IndexStore {
    private db: IDBDatabase | null = null;
    // Set by the first open(scope); later scope-less open() calls reuse it.
    private _dbName: string = LEGACY_DB_NAME;
    private legacyCleanupDone = false;

    get dbName(): string { return this._dbName; }

    async open(scope?: string, dbPrefix: string = LEGACY_DB_NAME): Promise<void> {
        if (scope) this._dbName = `${dbPrefix}:${scope}`;
        this.db = await openDb(this._dbName);
        // openDb's handler closes the connection but leaves this.db pointing at it. Drop the reference
        // too, so requireDb fails cleanly and a later open() can rebuild.
        const opened = this.db;
        opened.onversionchange = () => {
            console.warn('[seek] versionchange received — closing + dropping connection');
            opened.close();
            if (this.db === opened) this.db = null;
        };
        // Delete this build's own unscoped legacy DB: dbPrefix, never a literal, or it could delete
        // another build's. Not awaited: it stays pending while an old window holds the DB open.
        if (!this.legacyCleanupDone && this._dbName !== dbPrefix) {
            this.legacyCleanupDone = true;
            try { indexedDB.deleteDatabase(dbPrefix); } catch { /* best-effort */ }
        }
    }

    close(): void {
        this.db?.close();
        this.db = null;
    }

    private requireDb(): IDBDatabase {
        if (!this.db) throw new Error(STORE_NOT_OPENED);
        return this.db;
    }

    async getMeta(): Promise<MetaConfig> {
        const db = this.requireDb();
        const tx = db.transaction(STORE_META, 'readonly');
        const store = tx.objectStore(STORE_META);
        const existing = await awaitRequest(store.get(META_KEY)) as MetaConfig | undefined;
        if (existing) return existing;
        // META_SCHEMA_VERSION, not DB_VERSION: record shape and IDB layout are versioned apart.
        return { embeddingDim: ACTIVE_MODEL_SPEC.dim, lastIndexedAt: null, schemaVersion: META_SCHEMA_VERSION };
    }

    async setMeta(meta: MetaConfig): Promise<void> {
        const db = this.requireDb();
        const tx = db.transaction(STORE_META, 'readwrite');
        tx.objectStore(STORE_META).put(meta, META_KEY);
        await awaitTx(tx);
    }

    // Cross-device reindex job (reindex-job.ts). Under its own key, not on MetaConfig: the setMeta
    // callers build fresh objects and would drop it.
    async getReindexJob(): Promise<unknown> {
        const db = this.requireDb();
        const tx = db.transaction(STORE_META, 'readonly');
        return (await awaitRequest(tx.objectStore(STORE_META).get(REINDEX_JOB_KEY))) ?? null;
    }

    async setReindexJob(job: unknown): Promise<void> {
        const db = this.requireDb();
        const tx = db.transaction(STORE_META, 'readwrite');
        const store = tx.objectStore(STORE_META);
        if (job == null) store.delete(REINDEX_JOB_KEY);
        else store.put(job, REINDEX_JOB_KEY);
        await awaitTx(tx);
    }

    async putBm25(packed: PackedBm25, stamp: unknown): Promise<void> {
        const db = this.requireDb();
        const tx = db.transaction(STORE_BM25, 'readwrite');
        tx.objectStore(STORE_BM25).put({ packed, stamp } satisfies Bm25Record, BM25_KEY);
        await awaitTx(tx);
    }

    // The caller must validate the stamp before loading.
    async getBm25(): Promise<Bm25Record | null> {
        const db = this.requireDb();
        const tx = db.transaction(STORE_BM25, 'readonly');
        const rec = await awaitRequest(tx.objectStore(STORE_BM25).get(BM25_KEY)) as Bm25Record | undefined;
        return rec ?? null;
    }

    // Stamp of the BM25 artifact this device last published to the synced sidecar, so a
    // build that changes the analyzer republishes it instead of leaving peers to refit.
    async getBm25Published(): Promise<unknown> {
        const tx = this.requireDb().transaction(STORE_BM25, 'readonly');
        return (await awaitRequest(tx.objectStore(STORE_BM25).get(BM25_PUBLISHED_KEY))) ?? null;
    }
    async putBm25Published(stamp: unknown): Promise<void> {
        const tx = this.requireDb().transaction(STORE_BM25, 'readwrite');
        tx.objectStore(STORE_BM25).put(stamp, BM25_PUBLISHED_KEY);
        await awaitTx(tx);
    }

    // One transaction for all four stores, so a chunk's tiers can't diverge, and because a
    // transaction per put is far slower on WebKit. Sign bits come from the int8 row, not the fp32
    // vector, so they match what a device hydrating that row derives (binary.ts signBitsFromInt8).
    async putBatch(chunks: Chunk[], vectors: Float32Array[]): Promise<void> {
        if (chunks.length === 0) return;
        if (chunks.length !== vectors.length) {
            throw new Error(`chunks/vectors length mismatch: ${chunks.length} vs ${vectors.length}`);
        }
        const db = this.requireDb();
        const tx = db.transaction([STORE_CHUNK_META, STORE_CHUNK_BODY, STORE_EMBEDDINGS, STORE_BINARY], 'readwrite');
        const metaStore = tx.objectStore(STORE_CHUNK_META);
        const bodyStore = tx.objectStore(STORE_CHUNK_BODY);
        const embStore = tx.objectStore(STORE_EMBEDDINGS);
        const binStore = tx.objectStore(STORE_BINARY);
        for (let i = 0; i < chunks.length; i++) {
            metaStore.put(stripContent(chunks[i]));
            bodyStore.put(chunks[i].content ?? '', chunks[i].chunk_id);
            const qv = quantizeInt8(vectors[i]);
            binStore.put(signBitsFromInt8(qv.q), chunks[i].chunk_id);
            embStore.put(qv, chunks[i].chunk_id);
        }
        await awaitTx(tx);
    }

    // putBatch for tiers that already exist (embed commit, hydration, carry-over). Never re-quantizes;
    // callers pass bin = signBitsFromInt8(q.q). File records join the same transaction, so chunks
    // can't land without their record. A record with zero chunks is legal: a fully quarantined file
    // still needs its marker.
    async putBatchQuantized(chunks: Chunk[], tiers: { q: QuantVec; bin: Uint8Array }[], fileRecord: FileRecord | FileRecord[] = []): Promise<void> {
        const files = Array.isArray(fileRecord) ? fileRecord : [fileRecord];
        if (chunks.length === 0 && files.length === 0) return;
        if (chunks.length !== tiers.length) {
            throw new Error(`chunks/tiers length mismatch: ${chunks.length} vs ${tiers.length}`);
        }
        const db = this.requireDb();
        const scope = chunks.length > 0
            ? [STORE_CHUNK_META, STORE_CHUNK_BODY, STORE_EMBEDDINGS, STORE_BINARY, ...(files.length > 0 ? [STORE_FILES] : [])]
            : [STORE_FILES];
        const tx = db.transaction(scope, 'readwrite');
        if (chunks.length > 0) {
            const metaStore = tx.objectStore(STORE_CHUNK_META);
            const bodyStore = tx.objectStore(STORE_CHUNK_BODY);
            const embStore = tx.objectStore(STORE_EMBEDDINGS);
            const binStore = tx.objectStore(STORE_BINARY);
            for (let i = 0; i < chunks.length; i++) {
                metaStore.put(stripContent(chunks[i]));
                bodyStore.put(chunks[i].content ?? '', chunks[i].chunk_id);
                binStore.put(tiers[i].bin, chunks[i].chunk_id);
                embStore.put(tiers[i].q, chunks[i].chunk_id);
            }
        }
        for (const f of files) tx.objectStore(STORE_FILES).put(f);
        await awaitTx(tx);
    }

    async putFileRecord(rec: FileRecord): Promise<void> {
        const db = this.requireDb();
        const tx = db.transaction(STORE_FILES, 'readwrite');
        tx.objectStore(STORE_FILES).put(rec);
        await awaitTx(tx);
    }

    async getFileRecord(notePath: string): Promise<FileRecord | undefined> {
        const db = this.requireDb();
        const tx = db.transaction(STORE_FILES, 'readonly');
        return await awaitRequest(tx.objectStore(STORE_FILES).get(notePath)) as FileRecord | undefined;
    }

    // For the startup sweep that finds what changed while Seek wasn't running.
    async listFileRecords(): Promise<FileRecord[]> {
        const db = this.requireDb();
        const tx = db.transaction(STORE_FILES, 'readonly');
        return await awaitRequest(tx.objectStore(STORE_FILES).getAll()) as FileRecord[];
    }

    // Keys only; input to findOrphanChunkIds.
    async getAllChunkIds(): Promise<string[]> {
        const db = this.requireDb();
        const tx = db.transaction(STORE_CHUNK_META, 'readonly');
        return await awaitRequest(tx.objectStore(STORE_CHUNK_META).getAllKeys()) as string[];
    }

    // All four data tiers in one transaction. FILES is untouched: these are orphans.
    async deleteChunksByIds(ids: string[]): Promise<void> {
        if (ids.length === 0) return;
        const db = this.requireDb();
        const tx = db.transaction(
            [STORE_CHUNK_META, STORE_CHUNK_BODY, STORE_EMBEDDINGS, STORE_BINARY],
            'readwrite',
        );
        const metaStore = tx.objectStore(STORE_CHUNK_META);
        const bodyStore = tx.objectStore(STORE_CHUNK_BODY);
        const embStore = tx.objectStore(STORE_EMBEDDINGS);
        const binStore = tx.objectStore(STORE_BINARY);
        for (const id of ids) {
            metaStore.delete(id);
            bodyStore.delete(id);
            embStore.delete(id);
            binStore.delete(id);
        }
        await awaitTx(tx);
    }

    // Drop one note's chunks and its file record in one transaction, so the tiers can't diverge.
    // Returns the removed chunk_ids for search.ts applyDelta; [] if the path was never indexed.
    async deleteFile(notePath: string): Promise<string[]> {
        const db = this.requireDb();
        const rec = await this.getFileRecord(notePath);
        if (!rec || rec.chunk_ids.length === 0) {
            if (rec) {
                const tx = db.transaction(STORE_FILES, 'readwrite');
                tx.objectStore(STORE_FILES).delete(notePath);
                await awaitTx(tx);
            }
            return [];
        }
        const tx = db.transaction(
            [STORE_CHUNK_META, STORE_CHUNK_BODY, STORE_EMBEDDINGS, STORE_BINARY, STORE_FILES],
            'readwrite',
        );
        const metaStore = tx.objectStore(STORE_CHUNK_META);
        const bodyStore = tx.objectStore(STORE_CHUNK_BODY);
        const embStore = tx.objectStore(STORE_EMBEDDINGS);
        const binStore = tx.objectStore(STORE_BINARY);
        for (const id of rec.chunk_ids) {
            metaStore.delete(id);
            bodyStore.delete(id);
            embStore.delete(id);
            binStore.delete(id);
        }
        tx.objectStore(STORE_FILES).delete(notePath);
        await awaitTx(tx);
        return rec.chunk_ids;
    }

    // Stored metadata for the given chunks. Missing ids are absent from the map.
    async getChunkMetasByIds(ids: string[]): Promise<Map<string, ChunkMeta>> {
        const out = new Map<string, ChunkMeta>();
        if (ids.length === 0) return out;
        const db = this.requireDb();
        const tx = db.transaction(STORE_CHUNK_META, 'readonly');
        const store = tx.objectStore(STORE_CHUNK_META);
        const reads = ids.map(id => awaitRequest(store.get(id)) as Promise<ChunkMeta | undefined>);
        const metas = await Promise.all(reads);
        for (let i = 0; i < ids.length; i++) {
            const m = metas[i];
            if (m) out.set(ids[i], m);
        }
        return out;
    }

    // Refresh metadata rows only, for chunks whose id is unchanged but whose tags, properties or
    // line numbers moved. The id guarantees the other tiers are still exact.
    async putChunkMetas(metas: ChunkMeta[]): Promise<void> {
        if (metas.length === 0) return;
        const db = this.requireDb();
        const tx = db.transaction(STORE_CHUNK_META, 'readwrite');
        const store = tx.objectStore(STORE_CHUNK_META);
        for (const m of metas) store.put(m);
        await awaitTx(tx);
    }

    // All metadata, no body text: the input to a cold frame rebuild.
    async listAllMeta(): Promise<ChunkMeta[]> {
        const db = this.requireDb();
        const tx = db.transaction(STORE_CHUNK_META, 'readonly');
        return await awaitRequest(tx.objectStore(STORE_CHUNK_META).getAll()) as ChunkMeta[];
    }

    // Every packed sign-bit vector, in key order. search.ts caches the result.
    async listAllBinary(): Promise<{ ids: string[]; packed: Uint8Array[] }> {
        const db = this.requireDb();
        const tx = db.transaction(STORE_BINARY, 'readonly');
        const store = tx.objectStore(STORE_BINARY);
        const ids: string[] = [];
        const packed: Uint8Array[] = [];
        await readAllRows(store, (id, v) => { ids.push(id); packed.push(v as Uint8Array); });
        return { ids, packed };
    }

    // The whole int8 tier, not dequantized, for the resident rerank block (search.ts ensureFrame).
    async listAllEmbeddings(): Promise<{ ids: string[]; vecs: QuantVec[] }> {
        const db = this.requireDb();
        const tx = db.transaction(STORE_EMBEDDINGS, 'readonly');
        const store = tx.objectStore(STORE_EMBEDDINGS);
        const ids: string[] = [];
        const vecs: QuantVec[] = [];
        await readAllRows(store, (id, v) => { ids.push(id); vecs.push(v as QuantVec); });
        return { ids, vecs };
    }

    // Diagnostic: sum each store's logical bytes by its value shape (index-size.ts). A cursor per
    // store, so the index is never held in memory.
    async measureSizes(): Promise<{ stores: StoreSizeRow[]; logicalBytes: number }> {
        const db = this.requireDb();
        const plan: { store: string; label: string; rule: SizingRule }[] = [
            { store: STORE_BM25,       label: 'BM25 inverted index', rule: 'bm25' },
            { store: STORE_CHUNK_BODY, label: 'chunk bodies',        rule: 'utf8' },
            { store: STORE_CHUNK_META, label: 'chunk metadata',      rule: 'json' },
            { store: STORE_EMBEDDINGS, label: 'int8 vectors',        rule: 'quantvec' },
            { store: STORE_BINARY,     label: 'binary sign-bits',    rule: 'bytes' },
            { store: STORE_FILES,      label: 'file records',        rule: 'json' },
            { store: STORE_META,       label: 'meta/config',         rule: 'json' },
        ];
        const stores: StoreSizeRow[] = [];
        let logicalBytes = 0;
        for (const p of plan) {
            if (!db.objectStoreNames.contains(p.store)) continue;
            let rows = 0;
            let bytes = 0;
            const tx = db.transaction(p.store, 'readonly');
            const cursor = tx.objectStore(p.store).openCursor();
            await new Promise<void>((resolve, reject) => {
                cursor.onsuccess = () => {
                    const c = cursor.result;
                    if (!c) { resolve(); return; }
                    rows++;
                    bytes += sizeOfRow(p.rule, c.value);
                    c.continue();
                };
                cursor.onerror = () => reject(cursor.error ?? new Error('cursor read failed'));
            });
            stores.push({ store: p.store, label: p.label, rows, bytes });
            logicalBytes += bytes;
        }
        return { stores, logicalBytes };
    }

    // Embed-free compaction: snapshot every store to RAM, delete the database, rewrite the same
    // records. UNWIRED on purpose: on desktop it reclaims nothing, because LevelDB compacts on its own
    // schedule. It might on iOS (SQLite-backed), which is untested.
    // Any caller must hold the orchestrator's write mutex: the DB is closed midway, so a concurrent
    // search or delta would throw. A crash before the rewrite commits loses the index.
    async compact(): Promise<{ records: number; stores: number }> {
        const db = this.requireDb();

        const snapshot: StoreSnapshot[] = [];
        for (const spec of COMPACTION_STORES) {
            if (!db.objectStoreNames.contains(spec.store)) continue;
            const records: { key: IDBValidKey; value: unknown }[] = [];
            const tx = db.transaction(spec.store, 'readonly');
            const cursor = tx.objectStore(spec.store).openCursor();
            await new Promise<void>((resolve, reject) => {
                cursor.onsuccess = () => {
                    const c = cursor.result;
                    if (!c) { resolve(); return; }
                    records.push({ key: c.primaryKey, value: c.value });
                    c.continue();
                };
                cursor.onerror = () => reject(cursor.error ?? new Error('cursor read failed'));
            });
            snapshot.push({ store: spec.store, inlineKey: spec.inlineKey, records });
        }
        const expected = snapshot.reduce((n, s) => n + s.records.length, 0);

        // Close first, or deleteDatabase blocks on our own connection.
        this.close();
        await nukeDatabase(this._dbName);
        await this.open();

        // One transaction over every store, so the rewrite is all or nothing.
        const fresh = this.requireDb();
        const storeNames = snapshot.map(s => s.store);
        if (storeNames.length > 0) {
            const tx = fresh.transaction(storeNames, 'readwrite');
            for (const op of planRestoreOps(snapshot)) {
                const os = tx.objectStore(op.store);
                if (op.key === undefined) os.put(op.value);
                else os.put(op.value, op.key);
            }
            await awaitTx(tx);
        }

        // A mismatch means a snapshot or key bug; fail loudly instead of leaving a thinned index.
        let restored = 0;
        if (storeNames.length > 0) {
            const tx = fresh.transaction(storeNames, 'readonly');
            const counts = await Promise.all(storeNames.map(s => awaitRequest(tx.objectStore(s).count())));
            restored = counts.reduce((a, b) => a + b, 0);
        }
        if (restored !== expected) {
            throw new Error(`compaction count mismatch: snapshot ${expected} vs restored ${restored} — run a full reindex`);
        }
        return { records: expected, stores: snapshot.length };
    }

    // Stage-2 read when the int8 tier is not resident, aligned to the input order. A missing id gives
    // null: degrade that row instead of failing the search. Not dequantized (quant.ts cosineInt8Vecs).
    async getQuantByIds(ids: string[]): Promise<Array<QuantVec | null>> {
        if (ids.length === 0) return [];
        const tx = this.requireDb().transaction(STORE_EMBEDDINGS, 'readonly');
        return await collectByGets(tx.objectStore(STORE_EMBEDDINGS), ids) as Array<QuantVec | null>;
    }

    // One page of the int8 tier in key order, to fill the resident block in the background on mobile
    // (search.ts fillResidentInt8). `after` is the last key of the previous page.
    async getEmbeddingsPage(after: string | null, limit: number): Promise<{ ids: string[]; vecs: QuantVec[] }> {
        const store = this.requireDb().transaction(STORE_EMBEDDINGS, 'readonly').objectStore(STORE_EMBEDDINGS);
        const range = after === null ? null : IDBKeyRange.lowerBound(after, true);
        const [ids, vecs] = await Promise.all([
            awaitRequest(store.getAllKeys(range, limit)), awaitRequest(store.getAll(range, limit)),
        ]);
        return { ids: ids.map(String), vecs: vecs as QuantVec[] };
    }

    // Body text for the results shown, aligned to the input order; missing = null.
    async getBodiesByIds(ids: string[]): Promise<Array<string | null>> {
        if (ids.length === 0) return [];
        const tx = this.requireDb().transaction(STORE_CHUNK_BODY, 'readonly');
        return await collectByGets(tx.objectStore(STORE_CHUNK_BODY), ids) as Array<string | null>;
    }

    // Body text by chunk_id, present ids only. For the BM25 fit and `-term` negation.
    async getBodiesMap(ids: string[]): Promise<Map<string, string>> {
        if (ids.length === 0) return new Map();
        const db = this.requireDb();
        const tx = db.transaction(STORE_CHUNK_BODY, 'readonly');
        const store = tx.objectStore(STORE_CHUNK_BODY);
        // For most of the store, a paged read beats a key-jump per row.
        if (ids.length < BULK_BODY_MIN || ids.length * 4 < await awaitRequest(store.count())) {
            return await collectByKeyJump(store, ids, v => v as string);
        }
        const want = new Set(ids), out = new Map<string, string>();
        await readAllRows(store, (id, v) => { if (want.has(id)) out.set(id, v as string); });
        return out;
    }

    // Carry-over read: the chunk's text plus its raw tiers, so an unchanged chunk can be re-keyed
    // under a new chunk_id without re-embedding. Never dequantize here: re-deriving the tiers from
    // fp32 is not byte-identical. The body is needed because the caller compares embedInput.
    // All gets are issued up front so the transaction can't auto-commit midway. Missing = null.
    async getTiersByIds(ids: string[]): Promise<Array<{ chunk: Chunk; q: QuantVec; sign: Uint8Array } | null>> {
        if (ids.length === 0) return [];
        const db = this.requireDb();
        const tx = db.transaction([STORE_CHUNK_META, STORE_CHUNK_BODY, STORE_EMBEDDINGS, STORE_BINARY], 'readonly');
        const metaStore = tx.objectStore(STORE_CHUNK_META);
        const bodyStore = tx.objectStore(STORE_CHUNK_BODY);
        const embStore = tx.objectStore(STORE_EMBEDDINGS);
        const binStore = tx.objectStore(STORE_BINARY);
        const metaReqs = ids.map(id => awaitRequest(metaStore.get(id)));
        const bodyReqs = ids.map(id => awaitRequest(bodyStore.get(id)));
        const qReqs = ids.map(id => awaitRequest(embStore.get(id)));
        const signReqs = ids.map(id => awaitRequest(binStore.get(id)));
        const [metas, bodies, qs, signs] = await Promise.all([
            Promise.all(metaReqs), Promise.all(bodyReqs), Promise.all(qReqs), Promise.all(signReqs),
        ]);
        return ids.map((_, i) => {
            const meta = metas[i] as ChunkMeta | undefined;
            const body = bodies[i] as string | undefined;
            const q = qs[i] as QuantVec | undefined;
            const sign = signs[i] as Uint8Array | undefined;
            // An empty chunk stores '', which is a valid body.
            if (!meta || body === undefined || !q || !sign) return null;
            return { chunk: { ...meta, content: body }, q, sign };
        });
    }

    // Bring the binary store in line with the int8 store; returns the rows written. Works when rows
    // are missing, or once when the DB predates SIGN_SOURCE: bits packed from fp32 differ from
    // int8-derived ones where a small negative rounded to 0.
    // Read everything first, then write: awaiting a write inside the read transaction deadlocks.
    async backfillBinaryIfMissing(onProgress?: (done: number) => void): Promise<number> {
        const db = this.requireDb();
        const counts = await this.count();
        const stamped = await awaitRequest(db.transaction(STORE_META, 'readonly').objectStore(STORE_META).get(SIGN_SOURCE_KEY)) === SIGN_SOURCE;
        if (stamped && counts.binary >= counts.embeddings) return 0;

        const have = new Map<string, Uint8Array>();
        await readAllRows(db.transaction(STORE_BINARY, 'readonly').objectStore(STORE_BINARY), (id, v) => { have.set(id, v as Uint8Array); });
        const pending: Array<{ id: string; bytes: Uint8Array }> = [];
        const rtx = db.transaction(STORE_EMBEDDINGS, 'readonly');
        const rstore = rtx.objectStore(STORE_EMBEDDINGS);
        await readAllRows(rstore, (id, v) => {
            const bytes = signBitsFromInt8((v as QuantVec).q), old = have.get(id);
            if (!old || old.length !== bytes.length || old.some((b, i) => b !== bytes[i])) pending.push({ id, bytes });
        });

        // A crash midway is safe: the stamp is written last and rows already right are skipped.
        const BACKFILL_BATCH = 200;
        let written = 0;
        for (let i = 0; i < pending.length; i += BACKFILL_BATCH) {
            const slice = pending.slice(i, i + BACKFILL_BATCH);
            const wtx = db.transaction(STORE_BINARY, 'readwrite');
            const wstore = wtx.objectStore(STORE_BINARY);
            for (const { id, bytes } of slice) wstore.put(bytes, id);
            await awaitTx(wtx);
            written += slice.length;
            onProgress?.(written);
        }
        if (!stamped) {
            const mtx = db.transaction(STORE_META, 'readwrite');
            mtx.objectStore(STORE_META).put(SIGN_SOURCE, SIGN_SOURCE_KEY);
            await awaitTx(mtx);
        }
        return written;
    }

    async count(): Promise<{ chunks: number; embeddings: number; binary: number; files: number }> {
        const db = this.requireDb();
        const tx = db.transaction([STORE_CHUNK_META, STORE_EMBEDDINGS, STORE_BINARY, STORE_FILES], 'readonly');
        const [chunks, embeddings, binary, files] = await Promise.all([
            awaitRequest(tx.objectStore(STORE_CHUNK_META).count()),
            awaitRequest(tx.objectStore(STORE_EMBEDDINGS).count()),
            awaitRequest(tx.objectStore(STORE_BINARY).count()),
            awaitRequest(tx.objectStore(STORE_FILES).count()),
        ]);
        return { chunks, embeddings, binary, files };
    }
}

// Drop the whole database (full reindex). Every connection to it must be closed first, or
// deleteDatabase blocks. Returns the pre-deletion counts for the log.
export async function nukeDatabase(dbName: string): Promise<{ chunks: number; embeddings: number; binary: number; files: number }> {
    let preCount = { chunks: 0, embeddings: 0, binary: 0, files: 0 };

    try {
        // allowRecovery=false: this DB is about to be deleted anyway.
        const db = await openDb(dbName, /*allowRecovery*/ false);
        try {
            const tx = db.transaction([STORE_CHUNK_META, STORE_EMBEDDINGS, STORE_BINARY, STORE_FILES], 'readonly');
            const [chunks, embeddings, binary, files] = await Promise.all([
                awaitRequest(tx.objectStore(STORE_CHUNK_META).count()),
                awaitRequest(tx.objectStore(STORE_EMBEDDINGS).count()),
                awaitRequest(tx.objectStore(STORE_BINARY).count()),
                awaitRequest(tx.objectStore(STORE_FILES).count()),
            ]);
            preCount = { chunks, embeddings, binary, files };
        } finally {
            db.close();
        }
    } catch {
        // The DB may not exist yet.
    }

    await deleteDbWithBlockGuard(dbName);
    return preCount;
}

// Each of these opens its own transactions and can safely run twice, so the whole call is repeated.
// open, close and compact are left out on purpose.
const RERUN_AFTER_SUSPEND = [
    'getMeta', 'setMeta', 'getReindexJob', 'setReindexJob', 'putBm25', 'getBm25', 'getBm25Published', 'putBm25Published',
    'putBatch', 'putBatchQuantized', 'putFileRecord', 'getFileRecord', 'listFileRecords', 'getAllChunkIds',
    'deleteChunksByIds', 'deleteFile', 'getChunkMetasByIds', 'putChunkMetas', 'listAllMeta', 'listAllBinary',
    'listAllEmbeddings', 'getQuantByIds', 'getEmbeddingsPage', 'getBodiesByIds', 'getBodiesMap', 'getTiersByIds',
    'backfillBinaryIfMissing', 'count',
] as const satisfies ReadonlyArray<keyof IndexStore>;
for (const name of RERUN_AFTER_SUSPEND) {
    const proto = IndexStore.prototype as unknown as Record<string, (...args: unknown[]) => Promise<unknown>>;
    const op = proto[name];
    proto[name] = function (this: IndexStore, ...args) { return rerunAfterSuspend(() => op.apply(this, args)); };
}
