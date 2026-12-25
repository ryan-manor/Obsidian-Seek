// Chunk preparation for several files at once, so the index loop makes far fewer
// token-count round trips. packChunks (small-note.ts) asks for counts in short dependent
// steps, each one a postMessage to the iframe and back. One file at a time that is ~3.6
// round trips per file, and a full index of a large vault spends most of its chunk phase
// waiting on them. Here the packers of a window of files run side by side and the counts
// they are all waiting for go out as one request.
//
// Each packer still sees exactly the counts it would see alone (a text's count does not
// depend on what else is in the request), so its chunks are the same by construction.
import type { Chunk } from './types';
import type { CountTokens, TokenBudgetResult } from './token-budget';
import { packChunks } from './small-note';

// Files prepared together, and what closes a window early. Bytes: one request keeps the
// iframe's thread busy until every text in it is counted, and a search has to wait for
// that. Time spent reading and chunking: slow reads (iCloud) must not hold up a pause.
export const LOOKAHEAD_FILES = 32;
export const LOOKAHEAD_BYTES = 512 * 1024;
export const LOOKAHEAD_READ_MS = 500;

// packChunks for each file's chunks, with the count requests merged. A file whose packing
// threw, or whose counts could not be had, is null: the caller packs it alone, which
// repeats the error where it can be reported against the right file. Never rejects.
export async function packTogether(files: Chunk[][], countTokens: CountTokens): Promise<Array<TokenBudgetResult | null>> {
    interface Ask { texts: string[]; resolve: (counts: number[]) => void; reject: (e: unknown) => void; }
    let running = files.length;
    let waiting: Ask[] = [];

    // Send once every packer still running is waiting on a count. Counting is the only
    // thing a packer awaits, so each reply leads to another ask or to a finish, and both
    // end up here.
    const sendIfAllWait = (): void => {
        if (waiting.length === 0 || waiting.length < running) return;
        const asks = waiting;
        waiting = [];
        void (async () => {
            try {
                const counts = await countTokens(asks.flatMap(a => a.texts));
                let at = 0;
                for (const a of asks) a.resolve(counts.slice(at, at += a.texts.length));
            } catch (e) {
                for (const a of asks) a.reject(e);
            }
        })();
    };
    const merged: CountTokens = texts => new Promise((resolve, reject) => {
        waiting.push({ texts, resolve, reject });
        sendIfAllWait();
    });

    return Promise.all(files.map(async chunks => {
        try {
            return await packChunks(chunks, merged);
        } catch {
            return null;
        } finally {
            running--;
            sendIfAllWait();
        }
    }));
}
