// The indexing progress line: written by the embed loop (search.ts), read back by the
// settings tab. One module owns both directions so the format can't drift.

export interface IndexProgress {
    files: number;                              // notes committed so far in THIS pass
    part: { done: number; total: number } | null;   // position inside a large note still embedding
}

// Notes with fewer chunks than this go by too fast to be worth a sub-note counter.
export const LARGE_NOTE_CHUNKS = 64;

export function formatProgress(files: number, chunks: number, part: IndexProgress['part'] = null): string {
    return `Indexed ${files} files · ${chunks} chunks${part ? ` · large note, part ${part.done} of ${part.total}` : ''}`;
}

export function parseProgress(msg: string): IndexProgress | null {
    const m = msg.match(/Indexed\s+([\d,]+)\s+files/i);
    if (!m) return null;
    const p = msg.match(/part (\d+) of (\d+)/);
    return {
        files: parseInt(m[1].replace(/,/g, ''), 10),
        part: p ? { done: parseInt(p[1], 10), total: parseInt(p[2], 10) } : null,
    };
}
