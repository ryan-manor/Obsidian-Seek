// Sidecar: a vault-file copy of the vector index that sync providers (iCloud / Obsidian Sync)
// carry between devices, and that survives WebKit evicting IndexedDB on iOS.
//   - Fixed record stride [q: int8 x dim | s: f64 | crc], the persisted int8 tier verbatim.
//     The sign-bit tier is not stored: every device derives it from q (binary.ts
//     signBitsFromInt8).
//   - One `index.<deviceId>.jsonl` per device: every file has exactly one writer and readers
//     union them all. Sync providers never merge, so a shared file would lose writes or spawn
//     conflict copies.
//   - Compaction touches only the owning device's files, so the in-process dir lock is enough.
//   - Tombstones suppress only same-device records. Liveness is decided by the consumer's local
//     re-chunk, so device A's delete must never erase device B's copy of the same id.
// This is a file-format library: it knows nothing about IndexStore or chunking. sidecar-sync.ts
// is the orchestration.

import type { DataAdapter } from 'obsidian';
import { ACTIVE_MODEL_SPEC } from './model-registry';

// ---- record layout (matches IndexStore's `embeddings` rows) ----

// Derived from the active model's dimension, so a model swap re-sizes the stride by itself.
export const Q_BYTES = ACTIVE_MODEL_SPEC.dim; // int8 rerank tier, one byte per dim
// Dequant scale, little-endian f64: the same width IndexedDB keeps. Truncating it to f32 would
// make a hydrated peer's scores diverge from the producer's on near-ties.
export const S_BYTES = 8;
export const CRC_BYTES = 4; // CRC-32 over [q|s]; detects bit-rot in a synced shard
export const RECORD_PAYLOAD_BYTES = Q_BYTES + S_BYTES; // exactly what the CRC covers
export const VEC_BYTES = RECORD_PAYLOAD_BYTES + CRC_BYTES; // fixed per-record stride
export const DIM = Q_BYTES; // logical embedding dimension

// Obsidian Sync's default per-file limit is 5 MB. iCloud re-uploads whole files on each change.
export const SHARD_CAP_BYTES = 4 * 1024 * 1024;
export const MAX_VECTORS_PER_SHARD = Math.floor(SHARD_CAP_BYTES / VEC_BYTES);

// Bump when the on-disk record or meta layout changes. metaAccepts then refuses older producers,
// and a device wipes its own older files before its first write (staleSidecarFormat). A shard and
// its meta sync separately, so an old shard may still be read at the new stride: the CRC fails
// and the record is skipped.
export const SIDECAR_FORMAT = 4;

// One chunk's int8 tier: what the sidecar stores and hydration writes back.
export interface TierBytes {
    q: Int8Array; // length Q_BYTES
    s: number; // dequant scale (v ~ q * s)
}

export interface VectorRecord {
    id: string; // chunk_id (path-salted content hash)
    dim: number;
    shard: string; // owning deviceId
    seq: number; // rotation sequence within this device's shards (0, 1, 2, ...)
    off: number; // byte offset of this record within the shard
    mtime: number;
    tombstone?: false;
}

export interface TombstoneRecord {
    id: string;
    shard: string; // owning deviceId
    tombstone: true;
    mtime: number;
}

export type IndexRecord = VectorRecord | TombstoneRecord;

export interface ResolvedEntry {
    id: string;
    shard: string;
    seq: number;
    off: number;
    mtime: number;
    dim: number; // stored dim, checked at decode so a stride mismatch fails loud
    // Other devices' live copies, best first. Same id = same content, so a reader whose
    // winning record is missing or unusable can take one of these. Absent when none.
    alts?: ResolvedEntry[];
}

export interface ScanResult {
    map: Map<string, ResolvedEntry>; // id → winning live record location
    tombstoneIds: Set<string>; // ids whose every device's latest record is a tombstone
    parseMs: number;
    recordCount: number;
    skippedLines: number;
}

export function isTombstone(r: IndexRecord): r is TombstoneRecord {
    return (r as TombstoneRecord).tombstone === true;
}

// Shape guard for a parsed jsonl line: a torn write can leave valid JSON of the wrong shape,
// which would reach the seq/off arithmetic in scanJsonl.
export function isValidRecord(r: unknown): r is IndexRecord {
    if (typeof r !== 'object' || r === null) return false;
    const o = r as Record<string, unknown>;
    if (typeof o.id !== 'string' || typeof o.shard !== 'string' || typeof o.mtime !== 'number') return false;
    if (o.tombstone === true) return true;
    return typeof o.seq === 'number' && typeof o.off === 'number';
}

// ---- record codec ----

// CRC-32 (IEEE 802.3) over a byte range. Without it a flipped bit in a synced shard would
// hydrate a wrong vector unnoticed.
let CRC32_TABLE: Uint32Array | null = null;
function crc32(bytes: Uint8Array, start: number, end: number): number {
    let table = CRC32_TABLE;
    if (!table) {
        table = new Uint32Array(256);
        for (let n = 0; n < 256; n++) {
            let c = n;
            for (let k = 0; k < 8; k++) c = (c & 1) ? (0xEDB88320 ^ (c >>> 1)) : (c >>> 1);
            table[n] = c >>> 0;
        }
        CRC32_TABLE = table;
    }
    let crc = 0xFFFFFFFF;
    for (let i = start; i < end; i++) crc = (crc >>> 8) ^ table[(crc ^ bytes[i]) & 0xFF];
    return (crc ^ 0xFFFFFFFF) >>> 0;
}

// Pack one chunk's tiers into a VEC_BYTES record: [q:dim | s:f64LE:8 | crc:u32LE:4].
export function encodeRecord(t: TierBytes): Uint8Array {
    if (t.q.length !== Q_BYTES) throw new Error(`encodeRecord: q length ${t.q.length} != ${Q_BYTES}`);
    const out = new Uint8Array(VEC_BYTES);
    out.set(new Uint8Array(t.q.buffer, t.q.byteOffset, Q_BYTES), 0); // same bytes, viewed as u8
    new DataView(out.buffer).setFloat64(Q_BYTES, t.s, true);
    new DataView(out.buffer).setUint32(RECORD_PAYLOAD_BYTES, crc32(out, 0, RECORD_PAYLOAD_BYTES), true);
    return out;
}

// Read the record at byte offset `off`. Throws on a short buffer, a CRC mismatch or a dim
// mismatch; hydrate callers catch it and skip the record.
export function decodeRecord(buf: ArrayBuffer, off: number, expectedDim: number = DIM): TierBytes {
    if (expectedDim !== DIM) {
        throw new Error(`decodeRecord: record dim ${expectedDim} != ${DIM} — stride mismatch, refusing to mis-slice`);
    }
    if (!isOffsetInRange(buf.byteLength, off)) {
        throw new Error(`decodeRecord: off ${off} + ${VEC_BYTES} exceeds buffer ${buf.byteLength}`);
    }
    const bytes = new Uint8Array(buf);
    const stored = new DataView(buf).getUint32(off + RECORD_PAYLOAD_BYTES, true);
    const computed = crc32(bytes, off, off + RECORD_PAYLOAD_BYTES);
    if (stored !== computed) {
        throw new Error(`decodeRecord: CRC mismatch at off ${off} (stored ${stored}, computed ${computed}) — corrupt record`);
    }
    const q = new Int8Array(buf.slice(off, off + Q_BYTES));
    const s = new DataView(buf).getFloat64(off + Q_BYTES, true);
    return { q, s };
}

// Partial-arrival guard: a jsonl line can sync before its shard's bytes. Out of range means
// "not available yet": skip, never an error.
export function isOffsetInRange(binSize: number, off: number): boolean {
    return off >= 0 && off + VEC_BYTES <= binSize;
}

// ---- path helpers ----

export function shardPathFor(indexDir: string, deviceId: string, seq: number): string {
    return `${indexDir}/embeddings.${deviceId}.${seq}.bin`;
}

export function jsonlPathFor(indexDir: string, deviceId: string): string {
    return `${indexDir}/index.${deviceId}.jsonl`;
}

export function metaPathFor(indexDir: string, deviceId: string): string {
    return `${indexDir}/meta.${deviceId}.json`;
}

// Cross-device BM25 snapshot that a fresh device loads instead of refitting. One writer per file,
// readers pick the freshest. The name must match neither SHARD_RE nor JSONL_RE, so the vector
// scanners and sidecarDirSignature ignore it.
// The legacy `.json.gz` form is never read; the owner deletes its own when it publishes.
export function bm25PathFor(indexDir: string, deviceId: string): string {
    return `${indexDir}/bm25.${deviceId}.bin.gz`;
}
export function legacyBm25PathFor(indexDir: string, deviceId: string): string {
    return `${indexDir}/bm25.${deviceId}.json.gz`;
}

// deviceIds are alphanumeric plus dash. Sync conflict copies ("index.dev 2.jsonl") always carry
// a space, so these strict patterns exclude them.
const SHARD_RE = /^embeddings\.([A-Za-z0-9-]+)\.(\d+)\.bin$/;
const JSONL_RE = /^index\.([A-Za-z0-9-]+)\.jsonl$/;
const META_RE = /^meta\.([A-Za-z0-9-]+)\.json$/;       // matches neither bm25.* nor *.json.tmp
const BM25_RE = /^bm25\.([A-Za-z0-9-]+)\.(?:bin|json)\.gz$/;   // matches neither meta.*.json nor *.gz.tmp

export interface DeviceShard {
    seq: number;
    path: string;
    size: number;
}

function baseName(path: string): string {
    return path.split('/').pop() ?? '';
}

async function exists(adapter: DataAdapter, path: string): Promise<boolean> {
    return adapter.exists(path).catch(() => false);
}

// Obsidian's adapter.write/writeBinary do not create parent directories.
export async function ensureDir(adapter: DataAdapter, dir: string): Promise<void> {
    try {
        if (!(await exists(adapter, dir))) await adapter.mkdir(dir);
    } catch {
        /* already exists or unsupported — writes below will surface a real failure */
    }
}

// Every device's jsonl, sorted, conflict copies excluded.
export async function listDeviceJsonls(adapter: DataAdapter, indexDir: string): Promise<string[]> {
    if (!(await exists(adapter, indexDir))) return [];
    const ls = await adapter.list(indexDir).catch(() => ({ folders: [] as string[], files: [] as string[] }));
    const out: string[] = [];
    for (const f of ls.files) {
        if (JSONL_RE.test(baseName(f))) out.push(f);
    }
    return out.sort();
}

// Every device's meta file, sorted, conflict copies excluded.
export async function listDeviceMetas(adapter: DataAdapter, indexDir: string): Promise<string[]> {
    if (!(await exists(adapter, indexDir))) return [];
    const ls = await adapter.list(indexDir).catch(() => ({ folders: [] as string[], files: [] as string[] }));
    const out: string[] = [];
    for (const f of ls.files) {
        if (META_RE.test(baseName(f))) out.push(f);
    }
    return out.sort();
}

// Cheap change signature for the index dir: (path, size, mtime) of each device's jsonl and meta.
// Lets the periodic reconcile skip the whole-vault re-chunk when nothing changed. Metas are
// included because a producer's meta rewrite can arrive apart from its jsonl append.
//
// `selfDeviceId` leaves out this device's own files, or its own writes would keep waking its own
// sweep. The live and the persisted signature must use the same selfDeviceId.
export async function sidecarDirSignature(adapter: DataAdapter, indexDir: string, selfDeviceId?: string): Promise<string> {
    const jsonls = await listDeviceJsonls(adapter, indexDir);
    const metas = await listDeviceMetas(adapter, indexDir);
    const parts: string[] = [];
    for (const p of jsonls) {
        if (selfDeviceId && deviceIdFromJsonlPath(p) === selfDeviceId) continue;
        const st = await adapter.stat(p).catch(() => null);
        parts.push(`${p}:${st?.size ?? -1}:${st?.mtime ?? -1}`);
    }
    for (const p of metas) {
        if (selfDeviceId && deviceIdFromArtifactPath(p) === selfDeviceId) continue;
        const st = await adapter.stat(p).catch(() => null);
        parts.push(`${p}:${st?.size ?? -1}:${st?.mtime ?? -1}`);
    }
    return parts.join('|');
}

// Whether the whole-vault hydrate sweep must run; it re-chunks every note on the main thread.
// An empty index always sweeps: an evicted or fresh device can match the persisted signature and
// would otherwise stay without results.
export function shouldReconcileSidecar(
    liveSig: string,
    persistedSig: string | null,
    indexEmpty: boolean,
): boolean {
    if (indexEmpty) return true;        // evicted or fresh device: recover regardless
    return liveSig !== persistedSig;
}

// True when this device's own meta was written in another format, so its shards may use a
// different record stride. Nothing else catches this: identityMatches excludes sidecarFormat.
// Callers must wipe instead of decoding, and before writing a meta that claims the new format.
// A null meta is not stale: there is nothing on disk to misread.
export function staleSidecarFormat(meta: { format: number } | null, currentFormat: number = SIDECAR_FORMAT): boolean {
    return meta !== null && meta.format !== currentFormat;
}

// Owning deviceId of an `index.<deviceId>.jsonl` path, or null (e.g. a conflict copy).
export function deviceIdFromJsonlPath(path: string): string | null {
    const m = JSONL_RE.exec(baseName(path));
    return m ? m[1] : null;
}

// Owning deviceId of any per-device artifact (shard, jsonl, meta, BM25), or null. For a .tmp
// file, strip the suffix first.
function deviceIdFromArtifactPath(path: string): string | null {
    const b = baseName(path);
    const m = SHARD_RE.exec(b) ?? JSONL_RE.exec(b) ?? META_RE.exec(b) ?? BM25_RE.exec(b);
    return m ? m[1] : null;
}

// Every deviceId that owns any artifact here. The reap must use this, never the jsonls alone:
// clearDevice is not atomic and files sync independently, so a dead device's jsonl can vanish
// while its other files linger, and they would then leak forever.
export async function listSidecarDeviceIds(adapter: DataAdapter, indexDir: string): Promise<string[]> {
    if (!(await exists(adapter, indexDir))) return [];
    const ls = await adapter.list(indexDir).catch(() => ({ folders: [] as string[], files: [] as string[] }));
    const ids = new Set<string>();
    for (const f of ls.files) {
        const dev = deviceIdFromArtifactPath(f);
        if (dev) ids.add(dev);
    }
    return [...ids].sort();
}

// Shards belonging to `deviceId`, by ascending seq.
export async function listDeviceShards(adapter: DataAdapter, indexDir: string, deviceId: string): Promise<DeviceShard[]> {
    if (!(await exists(adapter, indexDir))) return [];
    const ls = await adapter.list(indexDir).catch(() => ({ folders: [] as string[], files: [] as string[] }));
    const out: DeviceShard[] = [];
    for (const f of ls.files) {
        const m = SHARD_RE.exec(baseName(f));
        if (!m || m[1] !== deviceId) continue;
        const seq = parseInt(m[2], 10);
        if (!Number.isFinite(seq)) continue;
        const stat = await adapter.stat(f).catch(() => null);
        out.push({ seq, path: f, size: stat?.size ?? 0 });
    }
    out.sort((a, b) => a.seq - b.seq);
    return out;
}

// ---- JSONL reader + resolver ----

// Drops a trailing line without a newline (truncated write).
async function readJsonl(adapter: DataAdapter, path: string): Promise<{ records: IndexRecord[]; skipped: number }> {
    if (!(await exists(adapter, path))) return { records: [], skipped: 0 };
    const raw = await adapter.read(path);
    if (raw.length === 0) return { records: [], skipped: 0 };
    const endsWithNewline = raw.endsWith('\n');
    const lines = raw.split('\n');
    const stop = endsWithNewline ? lines.length : lines.length - 1;
    const records: IndexRecord[] = [];
    let skipped = 0;
    for (let i = 0; i < stop; i++) {
        const line = lines[i];
        if (!line || line.trim().length === 0) continue;
        try {
            const rec: unknown = JSON.parse(line);
            if (!isValidRecord(rec)) { skipped++; continue; }
            records.push(rec);
        } catch {
            skipped++;
        }
    }
    if (!endsWithNewline && lines[lines.length - 1].trim().length > 0) skipped++;
    return { records, skipped };
}

// Latest record within one device: higher mtime; on a tie a tombstone beats a live record, two
// live records compare seq then off, and two tombstones keep the incumbent.
function winsWithinDevice(challenger: IndexRecord, incumbent: IndexRecord): boolean {
    if (challenger.mtime !== incumbent.mtime) return challenger.mtime > incumbent.mtime;
    const cT = isTombstone(challenger);
    const iT = isTombstone(incumbent);
    if (cT && !iT) return true;
    if (!cT && iT) return false;
    if (cT && iT) return false;
    const cV = challenger as VectorRecord;
    const iV = incumbent as VectorRecord;
    if ((cV.seq ?? 0) !== (iV.seq ?? 0)) return (cV.seq ?? 0) > (iV.seq ?? 0);
    return cV.off > iV.off;
}

// Across devices (both live): higher mtime, then the larger deviceId, so every device picks the
// same winner regardless of jsonl order.
function crossDeviceWins(challenger: VectorRecord, incumbent: VectorRecord): boolean {
    if (challenger.mtime !== incumbent.mtime) return challenger.mtime > incumbent.mtime;
    if (challenger.shard !== incumbent.shard) return challenger.shard > incumbent.shard;
    if ((challenger.seq ?? 0) !== (incumbent.seq ?? 0)) return (challenger.seq ?? 0) > (incumbent.seq ?? 0);
    return challenger.off > incumbent.off;
}

// Fold all jsonls into one id -> location map: first the latest record per (id, device), then the
// winner among devices whose latest is live. A tombstone removes only its own device's copy.
export async function scanJsonl(adapter: DataAdapter, paths: string[]): Promise<ScanResult> {
    const t0 = performance.now();
    const perId = new Map<string, Map<string, IndexRecord>>(); // id → (deviceId → latest record)
    let total = 0;
    let skipped = 0;
    for (const path of paths) {
        const { records, skipped: s } = await readJsonl(adapter, path);
        skipped += s;
        total += records.length;
        for (const r of records) {
            let byDev = perId.get(r.id);
            if (!byDev) {
                byDev = new Map();
                perId.set(r.id, byDev);
            }
            const prev = byDev.get(r.shard);
            if (!prev || winsWithinDevice(r, prev)) byDev.set(r.shard, r);
        }
    }
    const map = new Map<string, ResolvedEntry>();
    const tombstoneIds = new Set<string>();
    for (const [id, byDev] of perId) {
        const live = [...byDev.values()].filter((r): r is VectorRecord => !isTombstone(r));
        if (live.length > 0) {
            if (live.length > 1) live.sort((a, b) => crossDeviceWins(a, b) ? -1 : 1);
            const [winner, ...alts] = live.map((v): ResolvedEntry =>
                ({ id, shard: v.shard, seq: v.seq ?? 0, off: v.off, mtime: v.mtime, dim: v.dim }));
            if (alts.length > 0) winner.alts = alts;
            map.set(id, winner);
        } else {
            tombstoneIds.add(id); // no device has a live copy
        }
    }
    return { map, tombstoneIds, parseMs: performance.now() - t0, recordCount: total, skippedLines: skipped };
}

// ---- read paths ----

// Read one record's tiers, or null when the shard is missing, not fully synced, or corrupt.
// The caller skips it and retries on the next pass.
export async function readRecordAt(adapter: DataAdapter, indexDir: string, entry: ResolvedEntry): Promise<TierBytes | null> {
    const path = shardPathFor(indexDir, entry.shard, entry.seq);
    const buf = await adapter.readBinary(path).catch(() => null);
    if (!buf) return null;
    if (!isOffsetInRange(buf.byteLength, entry.off)) return null;
    try { return decodeRecord(buf, entry.off, entry.dim); }
    catch { return null; }
}

// ---- atomic write: temp + rename ----

// Write `${path}.tmp`, then rename. A crash midway leaves the existing file intact;
// sweepOrphanTmpFiles recovers the .tmp on next load.
async function writeBinaryAtomic(adapter: DataAdapter, path: string, buffer: ArrayBuffer): Promise<void> {
    const tmp = path + '.tmp';
    await adapter.writeBinary(tmp, buffer);
    try {
        await adapter.rename(tmp, path);
    } catch {
        // Rename over an existing file fails on some platforms (iOS Capacitor).
        if (await exists(adapter, path)) await adapter.remove(path);
        await adapter.rename(tmp, path);
    }
}

// Text version of writeBinaryAtomic.
export async function writeTextAtomic(adapter: DataAdapter, path: string, text: string): Promise<void> {
    const tmp = path + '.tmp';
    await adapter.write(tmp, text);
    try {
        await adapter.rename(tmp, path);
    } catch {
        // As in writeBinaryAtomic.
        if (await exists(adapter, path)) await adapter.remove(path);
        await adapter.rename(tmp, path);
    }
}

// writeBinaryAtomic for a Uint8Array.
export async function writeBytesAtomic(adapter: DataAdapter, path: string, bytes: Uint8Array): Promise<void> {
    const tmp = path + '.tmp';
    // writeBinary needs an exact ArrayBuffer; a Uint8Array can be a view into a larger one.
    const ab = bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength
        ? bytes.buffer
        : bytes.slice().buffer;
    await adapter.writeBinary(tmp, ab as ArrayBuffer);
    try {
        await adapter.rename(tmp, path);
    } catch {
        if (await exists(adapter, path)) await adapter.remove(path);
        await adapter.rename(tmp, path);
    }
}

// Recover .tmp files left by a crashed atomic write: if the real file exists, delete the .tmp; if
// not, the crash hit between remove and rename, so restore it. Only this device's own files: a
// peer's .tmp may be an in-flight write that is not fully synced. Returns the number handled.
export async function sweepOrphanTmpFiles(adapter: DataAdapter, root: string, deviceId: string): Promise<number> {
    if (!(await exists(adapter, root))) return 0;
    let count = 0;
    const queue: string[] = [root];
    while (queue.length > 0) {
        const dir = queue.pop()!;
        const ls = await adapter.list(dir).catch(() => null);
        if (!ls) continue;
        for (const sub of ls.folders) queue.push(sub);
        for (const f of ls.files) {
            if (!f.endsWith('.bin.tmp') && !f.endsWith('.jsonl.tmp') && !f.endsWith('.json.tmp') && !f.endsWith('.gz.tmp')) continue;
            const realPath = f.slice(0, -'.tmp'.length);
            if (deviceIdFromArtifactPath(realPath) !== deviceId) continue; // never touch a peer's in-flight write
            try {
                if (await exists(adapter, realPath)) await adapter.remove(f);
                else await adapter.rename(f, realPath);
                count++;
            } catch {
                /* best-effort cleanup */
            }
        }
    }
    return count;
}

// ---- locking (in-process only) ----

// Per-directory async lock within one plugin instance. Files have a single writing device, so no
// cross-device lock is needed.
//
// NON-GOAL: two Obsidian processes on one machine sharing a vault. They share a deviceId, can pick
// the same fresh seq, and the last rename wins: some records are lost or misread. Accepted because
// Obsidian is single-instance per vault, and the cost is a re-embed.
const dirLocks = new Map<string, Promise<unknown>>();

// Exported for sidecar-meta's writeDeviceMeta, whose seqFloor read must not interleave with a
// floor raise, and for tests. NOT re-entrant: never call it while holding the lock for `dir`.
export async function withDirLock<T>(dir: string, fn: () => Promise<T>): Promise<T> {
    const prior = dirLocks.get(dir) ?? Promise.resolve();
    let release!: () => void;
    const myCompletion = new Promise<void>(resolve => {
        release = resolve;
    });
    dirLocks.set(dir, prior.then(() => myCompletion));
    try {
        await prior;
        return await fn();
    } finally {
        release();
    }
}

async function appendJsonlLine(adapter: DataAdapter, path: string, line: string): Promise<void> {
    if (!(await exists(adapter, path))) {
        await adapter.write(path, line);
        return;
    }
    try {
        await adapter.append(path, line);
    } catch {
        // append can fail on iOS under iCloud contention. Rewrite through tmp + rename, so a
        // crash can't truncate the log.
        const existing = await adapter.read(path);
        await writeTextAtomic(adapter, path, existing + line);
    }
}

// ---- write paths (each device writes ONLY its own files) ----

// Append a tombstone for this device's own record.
export async function appendTombstone(adapter: DataAdapter, indexDir: string, deviceId: string, id: string, mtime: number): Promise<void> {
    return withDirLock(indexDir, async () => {
        await ensureDir(adapter, indexDir);
        const rec: TombstoneRecord = { id, shard: deviceId, tombstone: true, mtime };
        await appendJsonlLine(adapter, jsonlPathFor(indexDir, deviceId), JSON.stringify(rec) + '\n');
    });
}

// ---- persisted seq floor (never-reuse, across deletion) ----
// INVARIANT: a (deviceId, seq) shard filename, once used, is never written again with other bytes.
// A peer may hold any old shard and iCloud gives no ordering across files, so with a reused name
// new jsonl refs resolve against old bytes. Records carry no id, so the CRC passes and a wrong
// vector hydrates silently.
// The on-disk max seq protects this only while every old shard is still there. Anything that
// deletes shards must first persist `seqFloor` in meta.<deviceId>.json. It is read and written raw
// because it must survive in metas that readDeviceMeta rejects. Callers hold the dir lock.
async function readSeqFloorRaw(adapter: DataAdapter, indexDir: string, deviceId: string): Promise<number> {
    try {
        const v = (JSON.parse(await adapter.read(metaPathFor(indexDir, deviceId))) as { seqFloor?: unknown }).seqFloor;
        return typeof v === 'number' && Number.isFinite(v) && v > 0 ? Math.floor(v) : 0;
    } catch {
        return 0; // no meta yet, or torn json
    }
}

// Raise (never lower) the floor. Errors must propagate: deleters call this before removing
// shards, and if the floor can't be saved the deletion must not happen.
async function raiseSeqFloorRaw(adapter: DataAdapter, indexDir: string, deviceId: string, floor: number): Promise<void> {
    let obj: Record<string, unknown> = {};
    try {
        const parsed: unknown = JSON.parse(await adapter.read(metaPathFor(indexDir, deviceId)));
        if (parsed && typeof parsed === 'object') obj = parsed as Record<string, unknown>;
    } catch { /* absent/torn meta → write a floor-only stub; readDeviceMeta rejects it as a version gate, which is correct — only the floor needs to survive */ }
    const prev = typeof obj.seqFloor === 'number' && Number.isFinite(obj.seqFloor) ? (obj.seqFloor as number) : 0;
    if (floor <= prev) return;
    obj.seqFloor = floor;
    if (typeof obj.deviceId !== 'string') obj.deviceId = deviceId;
    await writeTextAtomic(adapter, metaPathFor(indexDir, deviceId), JSON.stringify(obj, null, 2));
}

// Append-only: every flush writes fresh shard files above every existing seq. Existing shards are
// never rewritten, so a small edit doesn't re-upload a full shard through iCloud. Small shards
// pile up until coalesceSmallShards or compactDevice merges them.
// Crash safety: each shard is written before the jsonl lines that refer to it, so a crash between
// the two leaves an unreferenced shard, which compactDevice reclaims.
export async function bulkAppend(
    adapter: DataAdapter,
    indexDir: string,
    deviceId: string,
    records: Array<{ id: string; tiers: TierBytes; mtime: number }>,
): Promise<Array<{ seq: number; off: number }>> {
    if (records.length === 0) return [];
    return withDirLock(indexDir, async () => {
        await ensureDir(adapter, indexDir);
        // The listing includes crash-orphaned shards, whose seqs must not be reused either. The
        // floor covers seqs whose shards were deleted here but may still exist on a peer.
        const shards = await listDeviceShards(adapter, indexDir, deviceId);
        const floor = await readSeqFloorRaw(adapter, indexDir, deviceId);
        let nextSeq = Math.max(shards.length > 0 ? shards[shards.length - 1].seq + 1 : 0, floor);
        const refs: Array<{ seq: number; off: number }> = [];
        const lines: string[] = [];
        let cursor = 0;
        while (cursor < records.length) {
            const take = Math.min(MAX_VECTORS_PER_SHARD, records.length - cursor);
            const buf = new Uint8Array(take * VEC_BYTES);
            let off = 0;
            for (let i = 0; i < take; i++) {
                const { id, tiers, mtime } = records[cursor + i];
                buf.set(encodeRecord(tiers), off);
                refs.push({ seq: nextSeq, off });
                lines.push(JSON.stringify({ id, dim: DIM, shard: deviceId, seq: nextSeq, off, mtime }));
                off += VEC_BYTES;
            }
            await writeBinaryAtomic(adapter, shardPathFor(indexDir, deviceId, nextSeq), buf.buffer);
            nextSeq++;
            cursor += take;
        }
        if (lines.length > 0) await appendJsonlLine(adapter, jsonlPathFor(indexDir, deviceId), lines.join('\n') + '\n');
        return refs;
    });
}

// Drop `deviceId`'s artifacts.
//   - A device that will write again under this id (full reindex, stale-format wipe) passes
//     preserveSeqFloor: the whole meta file is kept with its floor raised. A bare floor stub
//     would fail metaAccepts on a peer and be reaped, floor included.
//   - The dead-identity reap omits it and removes everything, or the device would turn up in
//     every reap. A retired id never writes again, so its floor doesn't matter.
export async function clearDevice(adapter: DataAdapter, indexDir: string, deviceId: string, opts: { preserveSeqFloor?: boolean } = {}): Promise<void> {
    return withDirLock(indexDir, async () => {
        if (!(await exists(adapter, indexDir))) return;
        const shards = await listDeviceShards(adapter, indexDir, deviceId);
        if (opts.preserveSeqFloor && shards.length > 0) {
            // Before any deletion: if this throws, nothing is removed.
            await raiseSeqFloorRaw(adapter, indexDir, deviceId, shards[shards.length - 1].seq + 1);
        }
        for (const s of shards) {
            await adapter.remove(s.path).catch(() => {});
        }
        const doomed = [jsonlPathFor(indexDir, deviceId), bm25PathFor(indexDir, deviceId), legacyBm25PathFor(indexDir, deviceId)];
        if (!opts.preserveSeqFloor) doomed.push(metaPathFor(indexDir, deviceId));
        for (const p of doomed) {
            if (await exists(adapter, p)) await adapter.remove(p).catch(() => {});
        }
    });
}

// Total shard bytes, by stat only. Don't use it to skip compactDevice (see search.ts compactOwnSidecar).
export async function deviceShardBytes(adapter: DataAdapter, indexDir: string, deviceId: string): Promise<number> {
    let bytes = 0;
    for (const s of await listDeviceShards(adapter, indexDir, deviceId)) bytes += s.size;
    return bytes;
}

export interface CompactResult {
    compacted: boolean;
    // Why nothing happened, or 'done'. 'incomplete-rechunk': the live-id set missed a note, so
    // deleting is unsafe; retry next session. 'format-mismatch': the caller found this device's
    // files in another format and refused to decode them (compactOwnSidecar).
    reason?: 'below-floor' | 'below-ratio' | 'nothing-dead' | 'incomplete-rechunk' | 'format-mismatch' | 'done';
    recordsBefore: number; // jsonl records before
    recordsAfter: number;  // live records kept
    bytesBefore: number;
    bytesAfter: number;
    shed: number;          // records dropped as unreadable or corrupt (expected 0)
    // Shard-file counts, after orphan reclaim and after the rewrite.
    shardsBefore: number;
    shardsAfter: number;
}

// Rewrite `deviceId`'s own jsonl and shards to hold only live records. Superseded records and
// records of deleted or edited notes otherwise stay until the next full reindex; the latter have
// no tombstone, so only the vault re-chunk knows they are dead.
//
// liveIds is a thunk, called inside the dir lock, so no record can be appended between "what is
// live" and "what is on disk". If it reports complete: false, nothing may be deleted.
//
// The rewrite is generational, for sync and crash safety: survivors go to fresh seqs, the jsonl
// is swapped atomically (the only commit point), and only then are old shards deleted. A peer
// with the new jsonl but not the new shard skips the record until it arrives; it can never read a
// new offset from an old shard. A crash before the swap leaves the old files authoritative.
// Peak memory is about two shards.
export async function compactDevice(
    adapter: DataAdapter,
    indexDir: string,
    deviceId: string,
    liveIds: () => Promise<{ ids: Set<string>; complete: boolean }>,
    opts: { minDeadRatio?: number; minShardBytes?: number } = {},
): Promise<CompactResult> {
    const minDeadRatio = opts.minDeadRatio ?? 0.5;
    const minShardBytes = opts.minShardBytes ?? 2 * 1024 * 1024;
    return withDirLock(indexDir, async () => {
        const nil: CompactResult = { compacted: false, recordsBefore: 0, recordsAfter: 0, bytesBefore: 0, bytesAfter: 0, shed: 0, shardsBefore: 0, shardsAfter: 0 };
        if (!(await exists(adapter, indexDir))) return nil;

        let shardsBefore = await listDeviceShards(adapter, indexDir, deviceId);

        // Reclaim shards that no jsonl line references: nothing can resolve into them. They come from a
        // crash between the jsonl swap and the shard delete, a crash between a shard write and its
        // jsonl append, or a coalesce that dropped a shard's last superseded lines. Must run before the
        // gates below: those only compare records the jsonl still mentions, so they would return early
        // and leak these shards for good.
        const { records: rawRecords } = await readJsonl(adapter, jsonlPathFor(indexDir, deviceId));
        const referencedSeqs = new Set<number>();
        for (const r of rawRecords) if (!isTombstone(r)) referencedSeqs.add(r.seq);
        const orphanShards = shardsBefore.filter(s => !referencedSeqs.has(s.seq));
        if (orphanShards.length > 0) {
            // Floor first: a crashed flush's orphan is the highest seq on disk, and deleting it without
            // a floor would let the next flush reuse its filename (see readSeqFloorRaw).
            await raiseSeqFloorRaw(adapter, indexDir, deviceId, orphanShards[orphanShards.length - 1].seq + 1);
            for (const s of orphanShards) await adapter.remove(s.path).catch(() => {});
            shardsBefore = shardsBefore.filter(s => referencedSeqs.has(s.seq));
        }

        const bytesBefore = shardsBefore.reduce((sum, s) => sum + s.size, 0);
        const shardCount = shardsBefore.length;
        // Early returns report bytesAfter = bytesBefore: nothing changed, and 0 would log as a wipe.
        if (bytesBefore < minShardBytes) return { ...nil, reason: 'below-floor', bytesBefore, bytesAfter: bytesBefore, shardsBefore: shardCount, shardsAfter: shardCount };

        // Only past the size gate, so a small sidecar never pays for the re-chunk.
        const { ids: keepIds, complete } = await liveIds();
        if (!complete) return { ...nil, reason: 'incomplete-rechunk', bytesBefore, bytesAfter: bytesBefore, shardsBefore: shardCount, shardsAfter: shardCount };

        const scan = await scanJsonl(adapter, [jsonlPathFor(indexDir, deviceId)]);
        const recordsBefore = scan.recordCount;
        const keep: ResolvedEntry[] = [];
        for (const e of scan.map.values()) if (keepIds.has(e.id)) keep.push(e);
        const base = { ...nil, recordsBefore, recordsAfter: keep.length, bytesBefore, bytesAfter: bytesBefore, shardsBefore: shardCount, shardsAfter: shardCount };
        if (recordsBefore === 0 || keep.length >= recordsBefore) return { ...base, reason: 'nothing-dead' };
        if ((recordsBefore - keep.length) / recordsBefore < minDeadRatio) return { ...base, reason: 'below-ratio' };

        // ---- generational rewrite (fresh seqs > every existing seq) ----
        const maxSeq = shardsBefore.length ? shardsBefore[shardsBefore.length - 1].seq : -1;
        keep.sort((a, b) => (a.seq - b.seq) || (a.off - b.off)); // so each source shard is read once
        const newLines: string[] = [];
        const newShardPaths: string[] = [];
        let shed = 0;
        // After an orphan reclaim the floor can sit above the on-disk max.
        let destSeq = Math.max(maxSeq + 1, await readSeqFloorRaw(adapter, indexDir, deviceId));
        let destBuf = new Uint8Array(SHARD_CAP_BYTES);
        let destLen = 0;
        let srcSeq = -1;
        let srcBuf: ArrayBuffer | null = null;
        const flushDest = async (): Promise<void> => {
            if (destLen === 0) return;
            const path = shardPathFor(indexDir, deviceId, destSeq);
            await writeBinaryAtomic(adapter, path, destBuf.slice(0, destLen).buffer);
            newShardPaths.push(path);
            destSeq++;
            destBuf = new Uint8Array(SHARD_CAP_BYTES);
            destLen = 0;
        };
        try {
            for (const e of keep) {
                if (e.seq !== srcSeq) {
                    srcSeq = e.seq;
                    srcBuf = await adapter.readBinary(shardPathFor(indexDir, deviceId, e.seq)).catch(() => null);
                }
                // Hydrate can't read such a record either, so dropping it costs nothing. A non-zero
                // `shed` points to corruption in our own shards.
                if (!srcBuf || !isOffsetInRange(srcBuf.byteLength, e.off)) { shed++; continue; }
                try { decodeRecord(srcBuf, e.off, e.dim); } catch { shed++; continue; }
                if (destLen + VEC_BYTES > SHARD_CAP_BYTES) await flushDest();
                destBuf.set(new Uint8Array(srcBuf, e.off, VEC_BYTES), destLen);
                newLines.push(JSON.stringify({ id: e.id, dim: e.dim, shard: deviceId, seq: destSeq, off: destLen, mtime: e.mtime }));
                destLen += VEC_BYTES;
            }
            await flushDest();
        } catch (err) {
            // Roll back floor-first: a written shard may already have synced out, so its seq is
            // used. If the floor can't be saved, leave the shards for the orphan reclaim.
            if (newShardPaths.length > 0) {
                try {
                    await raiseSeqFloorRaw(adapter, indexDir, deviceId, destSeq);
                    for (const p of newShardPaths) await adapter.remove(p).catch(() => {});
                } catch { /* left as orphans; reclaimed floor-first later */ }
            }
            throw err;
        }

        // Commit: from here the jsonl points only at fresh shards.
        await writeTextAtomic(adapter, jsonlPathFor(indexDir, deviceId), newLines.length ? newLines.join('\n') + '\n' : '');
        // Before the deletes. Needed when nothing survived: no fresh shard was written, so deleting
        // would reset the on-disk max and the next flush would reuse seq 0.
        await raiseSeqFloorRaw(adapter, indexDir, deviceId, destSeq);
        for (const s of shardsBefore) await adapter.remove(s.path).catch(() => {});

        return { compacted: true, reason: 'done', recordsBefore, recordsAfter: newLines.length, bytesBefore, bytesAfter: newLines.length * VEC_BYTES, shed, shardsBefore: shardCount, shardsAfter: newShardPaths.length };
    });
}

export interface CoalesceResult {
    coalesced: boolean;
    reason?: 'below-count' | 'done';
    smallShards: number;  // small shards found (and, on 'done', deleted)
    shardsBefore: number;
    shardsAfter: number;
    bytesMoved: number;   // live bytes copied into dense shards
    shed: number;         // corrupt/unreadable source records dropped (expected 0)
    // Torn jsonl lines the rewrite dropped (expected 0). The swap removes them for good, so the
    // caller should log this.
    skippedLines: number;
}

// Merge the small shards that bulkAppend leaves (one per flush) into dense ones. Needs no vault
// re-chunk: it drops only superseded and tombstoned lines, which the jsonl alone proves dead, and
// every resolved id survives. Records in dense shards keep their (seq, off), so the cost follows
// the small tail and it can run on every reconcile.
//
// Same generational order as compactDevice: fresh shards, then the jsonl swap (commit), then the
// floor, then the deletes. Dropping a tombstone is safe because it only masks this device's
// records, and the lines it masks go with it.
//
// Side effect: collapsing superseded lines lowers the dead ratio compactDevice gates on, so
// afterwards only orphaned ids count toward it.
export async function coalesceSmallShards(
    adapter: DataAdapter,
    indexDir: string,
    deviceId: string,
    opts: { smallShardBytes?: number; minSmallShards?: number } = {},
): Promise<CoalesceResult> {
    const smallShardBytes = opts.smallShardBytes ?? 256 * 1024;
    const minSmallShards = opts.minSmallShards ?? 16;
    return withDirLock(indexDir, async () => {
        const nil: CoalesceResult = { coalesced: false, smallShards: 0, shardsBefore: 0, shardsAfter: 0, bytesMoved: 0, shed: 0, skippedLines: 0 };
        if (!(await exists(adapter, indexDir))) return nil;
        const shards = await listDeviceShards(adapter, indexDir, deviceId);
        const small = shards.filter(s => s.size < smallShardBytes);
        if (small.length === 0 || small.length < minSmallShards) {
            return { ...nil, reason: 'below-count', smallShards: small.length, shardsBefore: shards.length, shardsAfter: shards.length };
        }

        const smallSeqs = new Set(small.map(s => s.seq));
        const scan = await scanJsonl(adapter, [jsonlPathFor(indexDir, deviceId)]);
        const move: ResolvedEntry[] = [];
        const newLines: string[] = [];
        for (const e of scan.map.values()) {
            if (smallSeqs.has(e.seq)) move.push(e);
            else newLines.push(JSON.stringify({ id: e.id, dim: e.dim, shard: deviceId, seq: e.seq, off: e.off, mtime: e.mtime }));
        }

        const maxSeq = shards[shards.length - 1].seq;
        move.sort((a, b) => (a.seq - b.seq) || (a.off - b.off)); // so each source shard is read once
        const newShardPaths: string[] = [];
        let shed = 0;
        let bytesMoved = 0;
        let destSeq = Math.max(maxSeq + 1, await readSeqFloorRaw(adapter, indexDir, deviceId));
        // Size buffers to what is left to move, not a flat 4 MB: this runs often, and that is real
        // memory pressure in an iOS WebView.
        let copied = 0; // entries consumed (moved or shed)
        const nextBuf = () => new Uint8Array(Math.min((move.length - copied) * VEC_BYTES, SHARD_CAP_BYTES));
        let destBuf = nextBuf();
        let destLen = 0;
        let srcSeq = -1;
        let srcBuf: ArrayBuffer | null = null;
        const flushDest = async (): Promise<void> => {
            if (destLen === 0) return;
            const path = shardPathFor(indexDir, deviceId, destSeq);
            await writeBinaryAtomic(adapter, path, destBuf.slice(0, destLen).buffer);
            newShardPaths.push(path);
            destSeq++;
            destBuf = nextBuf();
            destLen = 0;
        };
        try {
            for (const e of move) {
                if (e.seq !== srcSeq) {
                    srcSeq = e.seq;
                    srcBuf = await adapter.readBinary(shardPathFor(indexDir, deviceId, e.seq)).catch(() => null);
                }
                // Unreadable at hydrate too; see compactDevice.
                if (!srcBuf || !isOffsetInRange(srcBuf.byteLength, e.off)) { shed++; copied++; continue; }
                try { decodeRecord(srcBuf, e.off, e.dim); } catch { shed++; copied++; continue; }
                if (destLen + VEC_BYTES > destBuf.length) await flushDest();
                destBuf.set(new Uint8Array(srcBuf, e.off, VEC_BYTES), destLen);
                newLines.push(JSON.stringify({ id: e.id, dim: e.dim, shard: deviceId, seq: destSeq, off: destLen, mtime: e.mtime }));
                destLen += VEC_BYTES;
                bytesMoved += VEC_BYTES;
                copied++;
            }
            await flushDest();
        } catch (err) {
            // Roll back floor-first, as in compactDevice.
            if (newShardPaths.length > 0) {
                try {
                    await raiseSeqFloorRaw(adapter, indexDir, deviceId, destSeq);
                    for (const p of newShardPaths) await adapter.remove(p).catch(() => {});
                } catch { /* left as orphans; reclaimed floor-first later */ }
            }
            throw err;
        }

        // Commit point.
        await writeTextAtomic(adapter, jsonlPathFor(indexDir, deviceId), newLines.length ? newLines.join('\n') + '\n' : '');
        // Before the deletes. Needed when the small shards held no live records, since then no dense
        // shard was written to keep the on-disk max up.
        await raiseSeqFloorRaw(adapter, indexDir, deviceId, destSeq);
        for (const s of small) await adapter.remove(s.path).catch(() => {});

        return {
            coalesced: true, reason: 'done', smallShards: small.length,
            shardsBefore: shards.length, shardsAfter: shards.length - small.length + newShardPaths.length,
            bytesMoved, shed, skippedLines: scan.skippedLines,
        };
    });
}
