// Recent searches: the last few COMMITTED queries, shown in the resting modal. What counts as
// committed is decided in search-modal.ts captureRecent.
//
// Per-device localStorage, NOT data.json: data.json syncs, and frequent writes there invite iCloud
// clobbers. The caller's scope string must embed the manifest id (a second Seek build keeps its own
// history) and the vault, because on iOS localStorage is per-ORIGIN and shared across vaults.

const KEY_PREFIX = 'seek-recents:';
export const RECENTS_CAP = 3;

// Newest first, capped, with case-insensitive dedup where the newest casing wins.
export function pushRecent(list: readonly string[], query: string, cap = RECENTS_CAP): string[] {
    const q = query.trim();
    if (!q) return list.slice(0, cap);
    const norm = q.toLowerCase();
    return [q, ...list.filter(e => e.toLowerCase() !== norm)].slice(0, cap);
}

// Case-insensitive removal.
export function removeRecent(list: readonly string[], query: string): string[] {
    const norm = query.trim().toLowerCase();
    return list.filter(e => e.toLowerCase() !== norm);
}

// ↑/↓ index math for the recent rows. From -1 (nothing highlighted), ↓ lands on the first row and ↑
// on the last; after that it clamps at both ends, like the result list.
export function nextRecentIndex(current: number, dir: 1 | -1, count: number): number {
    if (count === 0) return -1;
    if (current < 0) return dir === 1 ? 0 : count - 1;
    return Math.min(Math.max(0, current + dir), count - 1);
}

// Best-effort behind `usable` (private mode, quota): this must never break the modal. A corrupt
// record is cleared, so the store recovers on the next write.
export class RecentSearches {
    private key: string;
    private usable = true;

    constructor(scope: string) {
        this.key = KEY_PREFIX + scope;
    }

    list(): string[] {
        if (!this.usable) return [];
        try {
            const raw = window.localStorage.getItem(this.key);
            if (!raw) return [];
            const parsed: unknown = JSON.parse(raw);
            if (!Array.isArray(parsed)) return [];
            return parsed.filter((e): e is string => typeof e === 'string').slice(0, RECENTS_CAP);
        } catch {
            try { window.localStorage.removeItem(this.key); } catch { this.usable = false; }
            return [];
        }
    }

    push(query: string): void {
        this.persist(pushRecent(this.list(), query));
    }

    remove(query: string): void {
        this.persist(removeRecent(this.list(), query));
    }

    private persist(list: string[]): void {
        if (!this.usable) return;
        try {
            window.localStorage.setItem(this.key, JSON.stringify(list));
        } catch {
            this.usable = false;
        }
    }
}
