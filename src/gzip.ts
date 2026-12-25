// gzip for the BM25 snapshot in the synced sidecar. Not used for data in IndexedDB.
// CompressionStream needs iOS 16.4+; without it (gzipAvailable) the consumer refits BM25 instead.

export function gzipAvailable(): boolean {
    return typeof CompressionStream !== 'undefined' && typeof DecompressionStream !== 'undefined';
}

export async function gzipString(text: string): Promise<Uint8Array> {
    return gzipBlob(new Blob([text]));
}

export async function gzipBytes(bytes: Uint8Array): Promise<Uint8Array> {
    return gzipBlob(new Blob([bytes as BlobPart]));
}

async function gzipBlob(blob: Blob): Promise<Uint8Array> {
    const stream = blob.stream().pipeThrough(new CompressionStream('gzip'));
    const buf = await new Response(stream).arrayBuffer();
    return new Uint8Array(buf);
}

// Throws on a corrupt or truncated stream. Callers must catch it and refit.
export async function gunzipToString(bytes: ArrayBuffer | Uint8Array): Promise<string> {
    return gunzip(bytes).text();
}

export async function gunzipToBuffer(bytes: ArrayBuffer | Uint8Array): Promise<ArrayBuffer> {
    return gunzip(bytes).arrayBuffer();
}

function gunzip(bytes: ArrayBuffer | Uint8Array): Response {
    const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    // TS types Uint8Array as possibly backed by a SharedArrayBuffer, which Blob rejects.
    const stream = new Blob([u8 as BlobPart]).stream().pipeThrough(new DecompressionStream('gzip'));
    return new Response(stream);
}
