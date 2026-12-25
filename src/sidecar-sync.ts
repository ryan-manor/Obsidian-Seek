// Sidecar hydrate: rebuild the IndexedDB index from the vault-file sidecar without re-embedding.
// This restores search after iOS evicts IndexedDB and lets a fresh device use another's index.
// A function over injectable HydrateDeps, so tests need no IndexedDB or vault. SearchOrchestrator
// supplies the real ones and runs it under its write mutex.
//
// Liveness: chunk_id is a deterministic path-salted content hash, so the consumer re-chunks its own
// vault and keeps only the intersection. Cross-device deletes need no protocol.
//
// All-or-nothing per note: a partially synced note gets no file record, or computeDelta would
// think it is fully indexed.
//
// reChunk must run the full producer pipeline, enforceTokenBudget included, or every note long
// enough to be split misses and gets re-embedded on the phone. That needs only the tokenizer
// (embedder.ensureTokenizer), not the model.

import type { DataAdapter } from 'obsidian';
import type { Chunk } from './types';
import type { QuantVec } from './quant';
import { signBitsFromInt8 } from './binary';
import type { FileRecord } from './index-store';
import {
    decodeRecord,
    deviceIdFromJsonlPath,
    isOffsetInRange,
    listDeviceJsonls,
    scanJsonl,
    shardPathFor,
    type ResolvedEntry,
} from './sidecar';
import { metaAccepts, readDeviceMeta, type MetaExpectation, type SidecarMeta } from './sidecar-meta';
import { isPartialProducer } from './reindex-job';

export interface ReChunkedNote {
    notePath: string;
    mtimeMs: number;
    chunks: Chunk[];
    contentHash?: string; // cyrb53 of the raw bytes, for the file record
}

export interface HydrateDeps {
    adapter: DataAdapter;
    indexDir: string;
    expect: MetaExpectation; // what this consumer can reproduce
    // May leave out a note whose chunks are all in `existing`.
    reChunk: (existing: Set<string>) => Promise<ReChunkedNote[]>;
    existingIds: () => Promise<Set<string>>; // chunk_ids already in IndexedDB
    // One transaction: whole notes, each with its file record. A record written later, on its own,
    // is lost when iOS kills the app in between, and its chunks then read as "already indexed".
    putQuantized: (chunks: Chunk[], tiers: { q: QuantVec; bin: Uint8Array }[], files: FileRecord[]) => Promise<void>;
    // A producer was refused by the version gate. meta is null when missing or unreadable. Called on
    // every pass, so the consumer should throttle its logging.
    onRefusedProducer?: (deviceId: string, meta: SidecarMeta | null, expect: MetaExpectation) => void;
    log?: (msg: string, detail: unknown) => void;
    batchSize?: number; // chunks per putQuantized, rounded up to whole notes (default 500)
    // Extra producer filter after the version gate: during a rebuild only producers newer than the
    // job are eligible (reindex-job.ts). A rejected one is skipped silently: its index is valid, just
    // older than the job.
    acceptProducer?: (meta: SidecarMeta) => boolean;
}

export interface HydrateResult {
    scanned: number; // live records across accepted producers
    needed: number; // chunks live in the vault, in the sidecar and not yet in IndexedDB
    hydrated: number; // chunks written
    skippedPartialNotes: number; // a chunk's bytes were missing, not synced yet or corrupt
    refusedProducers: number; // producers excluded by the version gate
    acceptedProducers: number;
    // A refused producer has a higher chunkerVersion: this build is too old for its index, so the
    // user should update Seek. Drives the peer-ahead banner and stops futile re-embeds on mobile.
    peerAhead: boolean;
    hydratedNotePaths: string[]; // notes fully hydrated; used to dedup the delta
    // Dense-cosine background from the freshest complete producer, so a device that only hydrates
    // gets display calibration. Undefined if no producer has one.
    bgMean?: number;
    bgStd?: number;
}

// Epoch (ms) of a producer's last full reindex. Missing or malformed gives -Infinity, so it
// sorts below every real one.
function fullReindexEpoch(m: SidecarMeta | null): number {
    const t = m?.lastFullReindex ? Date.parse(m.lastFullReindex) : NaN;
    return Number.isNaN(t) ? -Infinity : t;
}

// Compatible producers, freshest full reindex first. The BM25 load tries each in turn, because
// the freshest may have no artifact (only desktops write it) or a torn one. This device's own
// sidecar counts too: after an iOS eviction it is a valid source.
export async function rankAcceptedProducers(
    adapter: DataAdapter,
    indexDir: string,
    expect: MetaExpectation,
    opts: { completeOnly?: boolean; accept?: (meta: SidecarMeta) => boolean } = {},
): Promise<string[]> {
    const jsonls = await listDeviceJsonls(adapter, indexDir);
    const accepted: { dev: string; epoch: number }[] = [];
    for (const jsonl of jsonls) {
        const dev = deviceIdFromJsonlPath(jsonl);
        if (!dev) continue;
        const meta = await readDeviceMeta(adapter, indexDir, dev);
        if (!metaAccepts(meta, expect)) continue;
        // completeOnly: a producer mid-rebuild holds a partial index, so skip it for corpus-global
        // artifacts such as the BM25 snapshot.
        if (opts.completeOnly && isPartialProducer(meta)) continue;
        if (meta && opts.accept && !opts.accept(meta)) continue;
        accepted.push({ dev, epoch: fullReindexEpoch(meta) });
    }
    accepted.sort((a, b) => b.epoch - a.epoch);
    return accepted.map(a => a.dev);
}

// Does a peer hold an index at a newer chunkerVersion than this build can read? Reads metas only.
// Same predicate as in hydrateFromSidecar; keep them in step. Needed because the hydrate is
// skipped when the sidecar is unchanged, while the orchestrator's _peerAhead resets on every boot.
export async function probePeerAhead(
    adapter: DataAdapter,
    indexDir: string,
    expect: MetaExpectation,
): Promise<boolean> {
    const jsonls = await listDeviceJsonls(adapter, indexDir);
    for (const jsonl of jsonls) {
        const dev = deviceIdFromJsonlPath(jsonl);
        if (!dev) continue;
        const meta = await readDeviceMeta(adapter, indexDir, dev);
        if (!metaAccepts(meta, expect) && meta && meta.chunkerVersion > expect.chunkerVersion) return true;
    }
    return false;
}

export async function hydrateFromSidecar(deps: HydrateDeps): Promise<HydrateResult> {
    const { adapter, indexDir, expect } = deps;
    const empty: HydrateResult = { scanned: 0, needed: 0, hydrated: 0, skippedPartialNotes: 0, refusedProducers: 0, acceptedProducers: 0, peerAhead: false, hydratedNotePaths: [] };

    // 1. Version gate.
    const allJsonls = await listDeviceJsonls(adapter, indexDir);
    // Logged before the gate, so "no files synced yet" differs from "files present but refused".
    deps.log?.('sidecar-hydrate-scan', {
        producerFilesFound: allJsonls.length,
        devices: allJsonls.map(j => deviceIdFromJsonlPath(j) ?? '?').join(',') || 'none',
    });
    const accepted: string[] = [];
    let refused = 0;
    let peerAhead = false;
    // Compare by parsed epoch, not as strings: ISO strings with and without millis misorder.
    let bgSource: SidecarMeta | null = null;
    let skippedStale = 0;
    for (const jsonl of allJsonls) {
        const dev = deviceIdFromJsonlPath(jsonl);
        if (!dev) continue;
        const meta = await readDeviceMeta(adapter, indexDir, dev);
        if (metaAccepts(meta, expect)) {
            if (meta && deps.acceptProducer && !deps.acceptProducer(meta)) { skippedStale++; continue; }
            accepted.push(jsonl);
            // A producer mid-rebuild computed its background over part of the vault.
            if (meta && !isPartialProducer(meta) && meta.bgMean != null && meta.bgStd != null &&
                (bgSource == null || fullReindexEpoch(meta) > fullReindexEpoch(bgSource))) {
                bgSource = meta;
            }
        } else {
            refused++;
            if (meta && meta.chunkerVersion > expect.chunkerVersion) peerAhead = true;
            deps.onRefusedProducer?.(dev, meta, expect);
        }
    }
    const bg = { bgMean: bgSource?.bgMean, bgStd: bgSource?.bgStd };
    if (skippedStale > 0) deps.log?.('sidecar-hydrate-job-filter', { skippedStale });
    if (accepted.length === 0) {
        deps.log?.('sidecar-hydrate', { ...empty, refusedProducers: refused, peerAhead });
        return { ...empty, refusedProducers: refused, peerAhead };
    }

    // 2. Resolve id -> location across accepted producers.
    const scan = await scanJsonl(adapter, accepted);

    // 3. Skip the whole-vault re-chunk when the sidecar has no id this device lacks. Same id means
    //    same content, so there would be no candidate in step 5. An evicted (empty) store never
    //    skips, since every id is then missing.
    const existing = await deps.existingIds();
    let hasFreshId = false;
    for (const id of scan.map.keys()) {
        if (!existing.has(id)) { hasFreshId = true; break; }
    }
    if (!hasFreshId) {
        const r: HydrateResult = { ...empty, ...bg, scanned: scan.map.size, refusedProducers: refused, acceptedProducers: accepted.length, peerAhead };
        deps.log?.('sidecar-hydrate-skip-rechunk', { scanned: scan.map.size, reason: 'no-fresh-ids' });
        deps.log?.('sidecar-hydrate', r);
        return r;
    }

    // 4. Re-chunk the live vault.
    const live = await deps.reChunk(existing);

    // 5. Candidates: notes not fully indexed whose every chunk has a sidecar entry.
    interface Candidate {
        note: ReChunkedNote;
        entries: ResolvedEntry[]; // aligned with note.chunks
    }
    const candidates: Candidate[] = [];
    let needed = 0;
    for (const note of live) {
        if (note.chunks.length === 0) continue;
        if (note.chunks.every(c => existing.has(c.chunk_id))) continue;
        const entries: ResolvedEntry[] = [];
        let coverable = true;
        for (const c of note.chunks) {
            const e = scan.map.get(c.chunk_id);
            if (!e) {
                coverable = false; // not in the sidecar: needs a real embed
                break;
            }
            entries.push(e);
        }
        if (!coverable) continue;
        candidates.push({ note, entries });
        needed += entries.length;
    }
    if (candidates.length === 0) {
        const r: HydrateResult = { ...empty, ...bg, scanned: scan.map.size, refusedProducers: refused, acceptedProducers: accepted.length, peerAhead };
        deps.log?.('sidecar-hydrate', r);
        return r;
    }

    // 6-7. Read and decode, grouped by shard so each is read once per round. Round 0 is each id's
    //    winning copy; later rounds try the next device's copy for ids still undecoded: missing or
    //    short shard, CRC or dim failure, or s=0 (a dead vector stored from a failed embed). An id
    //    with no usable copy stays absent and step 8 skips its note.
    const decoded = new Map<string, ReturnType<typeof decodeRecord>>(); // by chunk id
    let round = [...new Map(candidates.flatMap(c => c.entries).map(e => [e.id, e])).values()];
    for (let rank = 0; round.length > 0; rank++) {
        const byShard = new Map<string, ResolvedEntry[]>();
        for (const e of round) {
            const key = `${e.shard}.${e.seq}`;
            const arr = byShard.get(key);
            if (arr) arr.push(e);
            else byShard.set(key, [e]);
        }
        for (const entries of byShard.values()) {
            const buf = await adapter.readBinary(shardPathFor(indexDir, entries[0].shard, entries[0].seq)).catch(() => null);
            if (!buf) continue;
            for (const e of entries) {
                if (!isOffsetInRange(buf.byteLength, e.off)) continue;
                try {
                    const t = decodeRecord(buf, e.off, e.dim);
                    if (t.s > 0) decoded.set(e.id, t);
                } catch { /* corrupt record: try the next copy */ }
            }
        }
        round = round
            .filter(e => !decoded.has(e.id))
            .map(e => scan.map.get(e.id)?.alts?.[rank])
            .filter((e): e is ResolvedEntry => e !== undefined);
    }

    // 8. Write each fully covered note, in batches.
    const batchSize = deps.batchSize ?? 500;
    let pendingChunks: Chunk[] = [];
    let pendingTiers: { q: QuantVec; bin: Uint8Array }[] = [];
    let pendingFiles: FileRecord[] = [];
    const hydratedNotePaths: string[] = [];
    const flush = async (): Promise<void> => {
        if (pendingChunks.length === 0) return;
        await deps.putQuantized(pendingChunks, pendingTiers, pendingFiles);
        for (const f of pendingFiles) hydratedNotePaths.push(f.note_path);
        pendingChunks = [];
        pendingTiers = [];
        pendingFiles = [];
    };
    let hydrated = 0;
    let skippedPartialNotes = 0;
    for (const cand of candidates) {
        const tiers = cand.entries.map(e => decoded.get(e.id) ?? null);
        if (tiers.some(t => t === null)) {
            skippedPartialNotes++; // embedded later; no file record
            continue;
        }
        for (let i = 0; i < cand.note.chunks.length; i++) {
            const t = tiers[i]!;
            pendingChunks.push(cand.note.chunks[i]);
            pendingTiers.push({ q: { q: t.q, s: t.s }, bin: signBitsFromInt8(t.q) });
            hydrated++;
        }
        pendingFiles.push({ note_path: cand.note.notePath, mtimeMs: cand.note.mtimeMs, chunk_ids: cand.note.chunks.map(c => c.chunk_id), contentHash: cand.note.contentHash });
        if (pendingChunks.length >= batchSize) await flush();
    }
    await flush();

    const result: HydrateResult = {
        ...bg,
        scanned: scan.map.size,
        needed,
        hydrated,
        skippedPartialNotes,
        refusedProducers: refused,
        acceptedProducers: accepted.length,
        peerAhead,
        hydratedNotePaths,
    };
    deps.log?.('sidecar-hydrate', result);
    return result;
}
