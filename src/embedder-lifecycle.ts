// Pure decision for the proactive embedder unload (main.ts maybeUnloadEmbedder).
// Tearing the iframe down is the only way to release its WebAssembly.Memory, which only
// grows within a page and would otherwise ratchet a long mobile session to the OOM ceiling.

export interface UnloadGateState {
    // The iframe holds the model or a standalone tokenizer (hydrate-only session).
    loaded: boolean;
    // A search / indexing / reindex is running (currentTaskContext !== 'idle').
    busy: boolean;
    // A live query session (main.ts indexingBlocked).
    queryActive: boolean;
    // An embed or recovery holds the write mutex: flushing || catchUpRunning ||
    // driftRecoveryRunning.
    running: boolean;
    // Work is queued but not running: a deferred catch-up, a dirty/deleted edit, an armed
    // flush timer, or a drift escalation.
    pending: boolean;
}

// Neither reason interrupts in-flight work. They differ on pending work:
//   - 'idle': stand down, since the pending work would just reload the model.
//   - 'background': unload anyway, since iOS may kill the WebView. computeDelta finds the
//     pending embeds again on the next foreground.
export function shouldUnloadEmbedder(reason: 'idle' | 'background', s: UnloadGateState): boolean {
    if (!s.loaded) return false;
    if (s.busy || s.queryActive || s.running) return false;
    if (reason === 'idle' && s.pending) return false;
    return true;
}
