// Index-size diagnostic: byte accounting for the IndexedDB stores and a text report. No IndexedDB
// handle here, so it is testable with plain values; index-store.ts measureSizes walks the stores and
// main.ts adds navigator.storage.estimate().
// Telemetry only. Most of the physical size on desktop is LevelDB slack, which is harmless and can't
// be reclaimed from web code; rewriting the store only grows it.

// How a store's rows are weighed:
//   bytes     Uint8Array / ArrayBuffer (binary)
//   quantvec  { q: Int8Array, s: number } (embeddings)
//   utf8      string (chunk_body)
//   json      plain object, weighed as its JSON (chunk_meta, files, meta)
//   bm25      { packed, stamp } (bm25-codec.ts), or the older { json, stamp }
export type SizingRule = 'bytes' | 'quantvec' | 'utf8' | 'json' | 'bm25';

export interface StoreSizeRow {
    store: string;  // raw store name
    label: string;  // e.g. 'BM25 inverted index'
    rows: number;
    bytes: number;  // logical bytes
}

export interface IndexSizeReport {
    stores: StoreSizeRow[];
    logicalBytes: number;
    // From navigator.storage.estimate(); null where unavailable (some WebViews give no per-bucket
    // split).
    indexedDbBytes: number | null;   // physical size on disk
    cachesBytes: number | null;      // model files, not the index
    originUsageBytes: number | null; // whole origin
    quotaBytes: number | null;
}

// UTF-8 length, unlike String.length, is right for CJK and emoji.
const enc = new TextEncoder();
function utf8Len(s: string): number {
    return enc.encode(s).length;
}

// A malformed row counts as 0 instead of aborting the walk.
export function sizeOfRow(rule: SizingRule, value: unknown): number {
    if (value == null) return 0;
    switch (rule) {
        case 'bytes':
            if (value instanceof Uint8Array) return value.byteLength;
            if (value instanceof ArrayBuffer) return value.byteLength;
            return 0;
        case 'quantvec': {
            // The int8 buffer plus the f64 scale.
            const q = (value as { q?: ArrayBufferView }).q;
            return (q?.byteLength ?? 0) + 8;
        }
        case 'utf8':
            return typeof value === 'string' ? utf8Len(value) : 0;
        case 'json':
            return utf8Len(JSON.stringify(value));
        case 'bm25': {
            // `packed` is a flat object of typed arrays and strings. `json` is the older form, still
            // present until the next persist replaces it.
            const r = value as { json?: unknown; packed?: Record<string, unknown>; stamp?: unknown };
            const part = (v: unknown): number => typeof v === 'string' ? utf8Len(v) : ArrayBuffer.isView(v) ? v.byteLength : 0;
            const blob = part(r.json) + Object.values(r.packed ?? {}).reduce<number>((n, v) => n + part(v), 0);
            return blob + utf8Len(JSON.stringify(r.stamp ?? null));
        }
    }
}

// Physical minus logical bytes: LevelDB's uncompacted versions and overhead. Null without a physical
// number.
export function slackBytes(r: IndexSizeReport): number | null {
    if (r.indexedDbBytes == null) return null;
    return Math.max(0, r.indexedDbBytes - r.logicalBytes);
}

function fmtBytes(n: number): string {
    if (n < 1024) return `${n} B`;
    if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
    return `${(n / (1024 * 1024)).toFixed(2)} MB`;
}

// Monospace report, largest store first; shared by the CLI handler and the settings button.
export function formatIndexSizeReport(r: IndexSizeReport): string {
    const rows = [...r.stores].sort((a, b) => b.bytes - a.bytes);
    const nameW = Math.max(5, ...rows.map(x => x.label.length));
    const lines: string[] = ['Seek index size', ''];

    lines.push(`${'Store'.padEnd(nameW)}  ${'Rows'.padStart(8)}  ${'Size'.padStart(10)}  ${'%'.padStart(5)}`);
    for (const x of rows) {
        const pct = r.logicalBytes > 0 ? (100 * x.bytes / r.logicalBytes) : 0;
        lines.push(`${x.label.padEnd(nameW)}  ${x.rows.toLocaleString().padStart(8)}  ${fmtBytes(x.bytes).padStart(10)}  ${pct.toFixed(1).padStart(5)}`);
    }
    lines.push(`${'logical total'.padEnd(nameW)}  ${''.padStart(8)}  ${fmtBytes(r.logicalBytes).padStart(10)}`);
    lines.push('');

    const slack = slackBytes(r);
    if (r.indexedDbBytes != null && slack != null) {
        const slackPct = r.indexedDbBytes > 0 ? (100 * slack / r.indexedDbBytes) : 0;
        lines.push(`IndexedDB physical: ${fmtBytes(r.indexedDbBytes)}  =  logical ${fmtBytes(r.logicalBytes)} + slack ${fmtBytes(slack)} (${slackPct.toFixed(0)}% LevelDB slack)`);
    } else {
        // iOS exposes usage and quota but no usageDetails.
        lines.push('IndexedDB physical: unavailable on this platform (no usageDetails.indexedDB — iOS WKWebView).');
        lines.push('  → trend the logical total + origin total across reopens (no per-bucket split here).');
    }
    if (r.cachesBytes != null) lines.push(`Model cache:        ${fmtBytes(r.cachesBytes)}  (not part of the index)`);
    if (r.originUsageBytes != null) {
        lines.push(`Origin total:       ${fmtBytes(r.originUsageBytes)}${r.quotaBytes != null ? ` / quota ${fmtBytes(r.quotaBytes)}` : ''}`);
    }
    lines.push('');

    // The verdict gives context and recommends nothing: slack is harmless (see header).
    const bm25 = rows.find(x => x.store === 'bm25')?.bytes ?? 0;
    if (slack != null) {
        lines.push(`Verdict: ${fmtBytes(slack)} of the ${fmtBytes(r.indexedDbBytes ?? 0)} physical store is LevelDB slack (BM25 blob is ${fmtBytes(bm25)}). Harmless on desktop (large quota) and not web-reclaimable — trend it, don't act on it. A full reindex resets the logical floor but does not shed physical SSTs.`);
    } else {
        lines.push(`Verdict: BM25 blob is ${fmtBytes(bm25)} of ${fmtBytes(r.logicalBytes)} logical. Physical slack isn't measurable on iOS (no usageDetails) — trend the logical + origin totals across reopens.`);
    }
    return lines.join('\n');
}
