// Per-device sidecar metadata and the version gate. A consumer refuses any producer whose format,
// model, chunking or dimension differs: its own re-chunk would not reproduce the producer's ids, so
// it would silently load nothing.

import type { DataAdapter } from 'obsidian';
import { metaPathFor, SIDECAR_FORMAT, withDirLock, writeTextAtomic } from './sidecar';
import { pluginIdentity, type IndexIdentity } from './identity';
import { parseReindexJob, type ReindexJob } from './reindex-job';

export interface SidecarMeta {
    format: number;
    modelId: string;
    revision: string | null; // pinned model commit sha; null = track main
    chunkerVersion: number;
    chunking?: string; // opt-in chunking (para-chunks.ts); absent = default
    dim: number;
    deviceId: string;
    lastFullReindex: string | null; // ISO timestamp; ranks producers by freshness
    // Dense-cosine background (dense-stats.ts), so a device that only hydrates gets display
    // calibration. Ignored by metaAccepts.
    bgMean?: number;
    bgStd?: number;
    // Lowest shard seq this device may still allocate; see readSeqFloorRaw in sidecar.ts for why.
    // Ignored by metaAccepts. Most writers don't set it, so writeDeviceMeta keeps the value on disk.
    seqFloor?: number;
    // Present while this device is mid-rebuild (reindex-job.ts), so its sidecar is partial: peers
    // hydrate its chunks but don't take corpus-global data from it. Ignored by metaAccepts.
    reindexJob?: ReindexJob;
}

export interface MetaExpectation {
    modelId: string;
    revision: string | null;
    chunkerVersion: number;
    chunking?: string;
    dim: number;
}

export async function readDeviceMeta(adapter: DataAdapter, indexDir: string, deviceId: string): Promise<SidecarMeta | null> {
    const path = metaPathFor(indexDir, deviceId);
    try {
        if (!(await adapter.exists(path).catch(() => false))) return null;
        const m = JSON.parse(await adapter.read(path)) as SidecarMeta;
        // A torn write must refuse the whole device, not reach metaAccepts half-shaped.
        if (
            typeof m.format !== 'number' ||
            typeof m.chunkerVersion !== 'number' ||
            typeof m.dim !== 'number' ||
            typeof m.modelId !== 'string' ||
            typeof m.deviceId !== 'string'
        )
            return null;
        // Missing means null (track main).
        m.revision = typeof m.revision === 'string' ? m.revision : null;
        if (typeof m.chunking !== 'string') delete m.chunking;
        // A torn or hand-edited floor becomes "none", never NaN.
        m.seqFloor = typeof m.seqFloor === 'number' && Number.isFinite(m.seqFloor) && m.seqFloor > 0 ? Math.floor(m.seqFloor) : undefined;
        // Same for a torn job.
        m.reindexJob = parseReindexJob(m.reindexJob);
        if (!m.reindexJob) delete m.reindexJob;
        return m;
    } catch {
        return null;
    }
}

// Holds the sidecar dir lock: the preserve-read below races with the floor raisers, and an
// interleaved write would erase the floor. Callers must not already hold it (not re-entrant).
export async function writeDeviceMeta(adapter: DataAdapter, indexDir: string, meta: SidecarMeta): Promise<void> {
    return withDirLock(indexDir, async () => {
        let out = meta;
        if (out.seqFloor === undefined) {
            // Keep a floor the caller doesn't know about; search.ts builds a fresh meta on every flush.
            // Raw read, not readDeviceMeta: the floor must survive in a meta the version gate rejects.
            try {
                const prior = JSON.parse(await adapter.read(metaPathFor(indexDir, meta.deviceId))) as { seqFloor?: unknown };
                if (typeof prior.seqFloor === 'number' && Number.isFinite(prior.seqFloor) && prior.seqFloor > 0) {
                    out = { ...meta, seqFloor: Math.floor(prior.seqFloor) };
                }
            } catch { /* no prior meta */ }
        }
        await writeTextAtomic(adapter, metaPathFor(indexDir, out.deviceId), JSON.stringify(out, null, 2));
    });
}

// A missing meta is a refusal: compatibility can't be proven without it.
export function metaAccepts(meta: SidecarMeta | null, expect: MetaExpectation): boolean {
    if (!meta) return false;
    return (
        meta.format === SIDECAR_FORMAT &&
        meta.modelId === expect.modelId &&
        meta.revision === expect.revision &&
        meta.chunkerVersion === expect.chunkerVersion &&
        (meta.chunking ?? '') === (expect.chunking ?? '') &&
        meta.dim === expect.dim
    );
}

// Can a peer's sidecar still heal this device without embedding? Drives the "syncing from another
// device" banner (main.ts enforceIndexIdentity), which offers no reindex button, so a false
// positive leaves the user waiting forever.
// A null meta counts as pending: iCloud delivers files in any order, so it may still arrive. A
// readable meta at another identity never will match this build. Our own sidecar doesn't count.
export function peerHealPending(
    peers: ReadonlyArray<{ deviceId: string; meta: SidecarMeta | null }>,
    selfId: string,
    expect: MetaExpectation,
): boolean {
    return peers.some(p => p.deviceId !== selfId && (p.meta === null || metaAccepts(p.meta, expect)));
}

// The part of the build identity metaAccepts compares. Omits analyzerVersion and dbVersion: devices
// that differ on those still produce the same chunk_ids and comparable vectors (identity.ts).
export function expectationFor(id: IndexIdentity = pluginIdentity()): MetaExpectation {
    return { modelId: id.modelId, revision: id.revision, chunkerVersion: id.chunkerVersion, ...(id.chunking && { chunking: id.chunking }), dim: id.dim };
}
