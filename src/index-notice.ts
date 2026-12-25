// Copy and policy for the index-state warning, shared by the toast (main.ts) and the search
// modal banner. identity.ts decides whether the index is stale; this decides what to say.
//   - 'version', peer index syncing: info, no action. This device heals from the peer.
//   - 'version', no peer: warn, with a button to Settings. Only a reindex recovers it.
//   - 'peer-ahead': a peer's sidecar has a newer chunkerVersion than this build can read. The
//     fix is updating Seek, so there is no reindex button.
//   - 'drift' (has its own settings affordance) and null: silent.

export type DegradedReason = 'version' | 'drift' | 'peer-ahead' | null;
export type IndexHealth = 'healthy' | 'recovering' | 'degraded';

export interface IndexBannerSpec {
    message: string;
    // 'info' = no action needed, 'warn' = action needed. Drives the banner's color.
    tone: 'info' | 'warn';
    showAction: boolean;
}

export const INDEX_STALE_MSG = 'Seek needs to reindex your vault. Until then, search may only match keywords.';
export const INDEX_SYNCING_MSG = 'A newer index is syncing from another device. Until it arrives, search may only match keywords.';
// A phone on the CPU with most of the vault still to index (main.ts withoutHeldNotes).
export const INDEX_SLOW_CPU_MSG = 'Seek: indexing is slow on this device because it cannot use the GPU, so your vault is not indexed yet. Start it in Settings when you have time, or index on a desktop and let it sync.';
export const INDEX_PEER_AHEAD_MSG = 'Another device has a newer index. Update Seek on this device to use it.';
// Shown (rate-limited) when commits fail with QuotaExceededError. The un-committed files stay
// dirty, so catch-up heals them once space frees up; the copy promises only that.
export const INDEX_QUOTA_MSG = 'Seek: device storage is full, so some notes could not be indexed. Free up space and Seek will catch up automatically.';

// peerSyncPending = a peer's current-version sidecar is present but not fully synced. Don't
// infer this from health === 'recovering': local drift recovery sets that too, and would
// falsely claim "syncing from another device" on a single-device vault.
export function indexBannerSpec(health: IndexHealth, reason: DegradedReason, peerSyncPending = false): IndexBannerSpec | null {
    if (reason === 'peer-ahead') return { message: INDEX_PEER_AHEAD_MSG, tone: 'warn', showAction: false };
    if (reason !== 'version') return null;
    if (peerSyncPending) return { message: INDEX_SYNCING_MSG, tone: 'info', showAction: false };
    if (health === 'degraded') return { message: INDEX_STALE_MSG, tone: 'warn', showAction: true };
    // Local drift recovery over a version-stale index: silent. The stale banner returns on the
    // next poll.
    return null;
}
