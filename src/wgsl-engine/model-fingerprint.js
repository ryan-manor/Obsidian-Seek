// Content id of a model package (graph file + external weight file).
//
// Two exports of one architecture share file names and sizes, and even the graph file (quantized
// weights live in the data file), so neither url nor size identifies the weights. This is a SHA-256
// over the graph, the data size, and SLICES evenly spaced 4 KB slices of the data; hashing all of it
// would add a full read to every load. An identity check, not an integrity check: damage between
// slices goes unseen.
//
// Also used by research/wgsl-encoder/gen_selftest_jina.mjs, which writes the id into the build.

const SLICES = 128, SLICE = 4096;

// graph: Uint8Array. size: data file bytes. read(offset, length) -> Promise<Uint8Array>.
export async function modelFingerprint(graph, size, read) {
    const n = size <= SLICES * SLICE ? 1 : SLICES, len = n === 1 ? size : SLICE;
    const slices = await Promise.all(Array.from({ length: n }, (_, i) =>
        read(n === 1 ? 0 : Math.floor((i * (size - len)) / (n - 1)), len)));
    const head = new TextEncoder().encode('seek-weights-1:' + graph.length + ':' + size + ':');
    const buf = new Uint8Array(head.length + graph.length + n * len);
    buf.set(head, 0); buf.set(graph, head.length);
    slices.forEach((s, i) => {
        if (s.length !== len) throw new Error('model data file is shorter than its size says');
        buf.set(s, head.length + graph.length + i * len);
    });
    const h = new Uint8Array(await crypto.subtle.digest('SHA-256', buf));
    return 'w1-' + Array.from(h.subarray(0, 16), (b) => b.toString(16).padStart(2, '0')).join('');
}
