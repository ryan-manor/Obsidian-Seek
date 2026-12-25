// Sentence scores for search previews, from the token table alone (no forward pass).
//
//   v(text)      = sum over its words of weight(word) * sum over the word's tokens of (row - mean)
//   score(s | q) = cos(v(q), v(s))
//
// The parent (src/table-preview.ts) splits text into words and sets their weights (BM25
// IDF, 0 for stopwords); this side turns words into token ids and rows. Rows come through
// a TokenTable of our own, so a search never evicts the encoder's cached rows.
import { gatherEmbeddingsEG2 } from './onnx-weights.js';

const MAX_WORD_IDS = 20000;   // word -> ids memo; tokenizing is the main CPU cost

// idsOf(text) -> token ids, no special tokens. mean: Float32Array, one row wide.
export function createPreviewScorer({ table, mean, idsOf }) {
    const memo = new Map();
    const wordIds = (w) => {
        let ids = memo.get(w);
        if (!ids) {
            if (memo.size >= MAX_WORD_IDS) memo.clear();
            // A word inside a sentence carries its leading space; digit runs do not (the
            // tokenizer splits the space off, and a lone space token would add noise).
            ids = idsOf(/^\p{N}/u.test(w) ? w : ' ' + w);
            memo.set(w, ids);
        }
        return ids;
    };
    // words + weights: the distinct words. query: word indices. docs: per result, per
    // sentence, word indices. Returns the same shape as docs with one score per sentence.
    return async function score({ words, weights, query, docs }) {
        const { emb, seqs } = await table.batch(words.map(wordIds));
        const H = emb.hidden, n = emb.q.length / (H / 2);
        const rows = gatherEmbeddingsEG2(emb, Array.from({ length: n }, (_, i) => i));
        const vecs = new Float32Array(words.length * H);
        seqs.forEach((ids, w) => {
            const o = w * H, f = weights[w];
            for (const id of ids) for (let i = 0, r = id * H; i < H; i++) vecs[o + i] += f * (rows[r + i] - mean[i]);
        });
        const textVec = (idx) => {
            const v = new Float32Array(H);
            for (const w of idx) for (let i = 0, o = w * H; i < H; i++) v[i] += vecs[o + i];
            let ss = 0;
            for (let i = 0; i < H; i++) ss += v[i] * v[i];
            const inv = ss > 0 ? 1 / Math.sqrt(ss) : 0;
            for (let i = 0; i < H; i++) v[i] *= inv;
            return v;
        };
        const q = textVec(query);
        return docs.map((sents) => sents.map((idx) => {
            const v = textVec(idx);
            let s = 0;
            for (let i = 0; i < H; i++) s += q[i] * v[i];
            return s;
        }));
    };
}
