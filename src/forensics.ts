// Crash forensics: localStorage breadcrumbs that survive process death. The NDJSON log is written
// asynchronously, and an iOS memory kill doesn't wait for it. localStorage.setItem is synchronous,
// so a beat written before a GPU dispatch is there even if that dispatch kills the process.
//
// Every session opens a record that only a clean unload closes. An unclosed record at boot means the
// process died; the last beats classify how (classifyCrash).
//
// localStorage is shared by all vaults of the app, so the key includes the vault scope.

import type { ForensicBreadcrumb, CrashDetectedEntry, CrashVerdict } from './types';

// Beats come with every flush during a reindex, so this covers the last few seconds.
const RING_CAP = 40;
const KEY_PREFIX = 'seek-forensics:';

interface ForensicRecord {
    sessionId: string;
    deviceId: string;
    startedAt: string;
    cleanEnd: boolean;
    ring: ForensicBreadcrumb[];
}

// Beats that count as "indexing". A list, not a prefix match, so a new beat forces a decision.
const INDEXING_BEATS = new Set(['index-start', 'index-flush', 'index-progress', 'index-drain']);

export function classifyCrash(ring: ForensicBreadcrumb[]): CrashVerdict {
    const last = ring[ring.length - 1];
    if (!last || last.type === 'session-start') return 'unknown';
    // Find the last real activity. Visibility and webgpu-* beats are observations: a device loss
    // mid-reindex must not turn the verdict away from "indexing".
    let activity: ForensicBreadcrumb | null = null;
    for (let i = ring.length - 1; i >= 0; i--) {
        const b = ring[i];
        if (b.type.startsWith('visibility-') || b.type.startsWith('webgpu-') || b.type === 'pagehide' || b.type === 'session-start') continue;
        activity = b;
        break;
    }
    const indexing = activity != null && INDEXING_BEATS.has(activity.type);
    if (indexing) {
        return last.vis === 'hidden' ? 'crash-while-indexing-hidden' : 'crash-while-indexing-foreground';
    }
    if (last.vis === 'hidden') return 'evicted-while-hidden';
    if (activity?.type === 'engine-load-start') return 'crash-while-loading-foreground';
    return 'crash-foreground';
}

export class Forensics {
    private key: string;
    private record: ForensicRecord;
    // localStorage can be unavailable or full; forensics must never break the plugin.
    private usable = true;

    constructor(scope: string, deviceId: string, sessionId: string) {
        this.key = KEY_PREFIX + scope;
        this.record = {
            sessionId,
            deviceId,
            startedAt: new Date().toISOString(),
            cleanEnd: false,
            ring: [],
        };
    }

    // Take over the slot for this session and classify the previous one. Returns null if it ended
    // cleanly or never existed. Call once at onload, before the first beat.
    bootInspect(): CrashDetectedEntry | null {
        let prior: ForensicRecord | null = null;
        try {
            const raw = window.localStorage.getItem(this.key);
            if (raw) prior = JSON.parse(raw) as ForensicRecord;
        } catch {
            // Clear a corrupt record so the next session recovers.
            try { window.localStorage.removeItem(this.key); } catch { this.usable = false; }
        }
        this.beat('session-start');
        if (!prior || prior.cleanEnd) return null;
        // The stored ring may be malformed.
        const ring = Array.isArray(prior.ring) ? prior.ring : [];
        const last = ring.length ? ring[ring.length - 1] : null;
        const gapSeconds = last
            ? Math.max(0, (Date.parse(this.record.startedAt) - Date.parse(last.t)) / 1000)
            : null;
        return {
            type: 'crash-detected',
            timestamp: new Date().toISOString(),
            deadSessionId: prior.sessionId ?? 'unknown',
            verdict: classifyCrash(ring),
            lastBeat: last,
            gapSeconds: gapSeconds != null && Number.isFinite(gapSeconds) ? gapSeconds : null,
            breadcrumbs: ring.slice(-10),
        };
    }

    // Synchronous by design: it must finish before the work that might kill the process. Never throws.
    beat(type: string, detail?: ForensicBreadcrumb['detail']): void {
        const b: ForensicBreadcrumb = {
            t: new Date().toISOString(),
            type,
            vis: typeof activeDocument !== 'undefined' && activeDocument.visibilityState === 'hidden' ? 'hidden' : 'visible',
            ...(detail ? { detail } : {}),
        };
        this.record.ring.push(b);
        if (this.record.ring.length > RING_CAP) this.record.ring.splice(0, this.record.ring.length - RING_CAP);
        this.persist();
    }

    // Called from onunload, which covers reload, disable and quit.
    markCleanEnd(): void {
        this.record.cleanEnd = true;
        this.persist();
    }

    private persist(): void {
        if (!this.usable) return;
        try {
            window.localStorage.setItem(this.key, JSON.stringify(this.record));
        } catch {
            this.usable = false;
        }
    }
}
