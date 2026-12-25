// Query-side synonym expansion from note aliases. A note's aliases declare vault-specific
// equivalences ("Lr" ↔ "Lightroom"), but indexing them only helps the note that owns them.
// Expanding the QUERY also reaches notes that spell out the other form.
//
// The dictionary is per-note but index postings are GLOBAL. Every guard exists because of that
// mismatch:
//   - strict trigger guard: a token in more than one class never expands (four people aliased
//     "rohit").
//   - symmetric mate guard: such a token is never INJECTED either, or "rsharma" → "rohit" would
//     score every Rohit in the vault.
//   - df ceiling: a common-word alias ("index" on one note) is unambiguous inside the dictionary
//     but would hit the whole vault, so refuse any trigger or mate above SYNONYM_DF_CEILING.
//
// Class members go through the query's English-leaning stoplist and depluralizer; this is untested
// on non-English vaults.

import type { ChunkMeta } from './chunker';
import type { LinkPairCount } from './link-dict';
import { extractNoteName, processQueryTerm } from './bm25';
import { seekTokenize, hasCjk } from './tokenize';

// Score discount applied to an injected mate.
export const SYNONYM_WEIGHT = 0.8;

// Drop a trigger or mate matching more than this fraction of chunks. A vault's short names are
// frequent BECAUSE the vault is about them, so a 5% ceiling refuses the entities most worth
// expanding (lr ↔ lightroom). 10% admits them and still refuses very common topic words. It is a
// blunt instrument; versions are caught separately by isVersionPair.
export const SYNONYM_DF_CEILING = 0.10;

export interface SynonymStats {
    classes: number;
    triggers: number;
    droppedAmbiguous: number;   // tokens removed as triggers by the strict guard
    droppedDf: number;          // tokens removed (trigger or mate side) by the df ceiling
    droppedVersionPair: number; // trigger->mate directions refused as versions
}

export interface SynonymMap {
    // trigger token -> mate tokens, all in processQueryTerm space. Every mate is unambiguous, so it
    // maps back to exactly one class.
    mates: Map<string, string[]>;
    stats: SynonymStats;
}

// A member is usable only if it processes to exactly ONE token, of 2+ chars and not purely numeric.
// Uses the same seekTokenize as the index and query, but with derived:false: the additive camelCase
// forms would make "MemGraph" look multi-token.
function singleToken(member: string): string | null {
    const raw = seekTokenize(member, { derived: false });
    if (raw.length !== 1) return null;
    const t = processQueryTerm(raw[0]);
    if (t === null || t.length < 2 || /^\d+$/.test(t)) return null;
    return t;
}

// Could this chunk's note affect the dictionary? Gates the incremental rebuild (search.ts
// applyDelta). A class needs 2+ members and the note name supplies at most one, so a note without
// aliases never forms one. May over-trigger a harmless rebuild, but must never UNDER-trigger, which
// would leave stale mates.
export function chunkDeclaresAlias(c: ChunkMeta): boolean {
    return (c.metadata?.aliases?.length ?? 0) > 0;
}

// One equivalence class per note, from its name and frontmatter aliases. Metadata is file-level, so
// the first chunk per note suffices.
export function buildClasses(chunks: ChunkMeta[]): Set<string>[] {
    const seen = new Set<string>();
    const classes: Set<string>[] = [];
    for (const c of chunks) {
        if (seen.has(c.note_path)) continue;
        seen.add(c.note_path);
        const members = [extractNoteName(c), ...(c.metadata?.aliases ?? [])];
        const singles = new Set<string>();
        for (const m of members) {
            const t = singleToken(String(m));
            if (t !== null) singles.add(t);
        }
        if (singles.size >= 2) classes.push(singles);
    }
    return classes;
}

// A mate that is its trigger plus a numeric suffix is a VERSION, not another name: ckg4 is a
// release of ckg, so injecting it narrows the query. Declared aliases carry both shapes, and
// nothing upstream can tell them apart. Known cost: real aliases of that shape ("mp"/"mp3") are
// refused too.
function isVersionPair(a: string, b: string): boolean {
    const [lo, hi] = a.length <= b.length ? [a, b] : [b, a];
    return hi.length > lo.length && hi.startsWith(lo) && /^\d+$/.test(hi.slice(lo.length));
}

// `dfFraction(term)` is the fraction of chunks containing the term in any field (bm25.ts
// termDocFraction). Without it the df guard is skipped.
export function buildSynonymMap(
    chunks: ChunkMeta[],
    dfFraction?: (term: string) => number,
): SynonymMap {
    const classes = buildClasses(chunks);
    const membership = new Map<string, Set<string>[]>();
    for (const cls of classes) {
        for (const t of cls) {
            let m = membership.get(t);
            if (!m) membership.set(t, m = []);
            m.push(cls);
        }
    }
    const ambiguous = new Set<string>();
    for (const [t, clss] of membership) {
        if (clss.length > 1) ambiguous.add(t);
    }

    const stats: SynonymStats = {
        classes: classes.length, triggers: 0,
        droppedAmbiguous: ambiguous.size, droppedDf: 0, droppedVersionPair: 0,
    };
    // A term can be checked as a trigger and again as a mate, so count unique terms.
    const droppedDfTerms = new Set<string>();
    const overDf = (t: string): boolean => {
        if (!dfFraction) return false;
        const over = dfFraction(t) > SYNONYM_DF_CEILING;
        if (over) droppedDfTerms.add(t);
        return over;
    };

    const mates = new Map<string, string[]>();
    for (const [t, clss] of membership) {
        if (ambiguous.has(t)) continue;             // strict trigger guard
        if (overDf(t)) continue;                    // df guard, trigger side
        const out: string[] = [];
        for (const cls of clss) {
            for (const m of cls) {
                if (m === t || ambiguous.has(m)) continue;   // symmetric mate guard
                if (isVersionPair(t, m)) {
                    stats.droppedVersionPair++;
                    continue;
                }
                if (overDf(m)) continue;                     // df guard, mate side
                if (!out.includes(m)) out.push(m);
            }
        }
        if (out.length > 0) {
            mates.set(t, out);
            stats.triggers++;
        }
    }
    stats.droppedDf = droppedDfTerms.size;
    return { mates, stats };
}

// ── Phrase triggers → single-token mate (settings.synonymsV2) ──────────────
//
// Covers multi-word names ("query understanding" ↔ "QU"), declared by PIPED WIKILINK displays and
// mined by link-dict.ts. MiniSearch's per-term hooks see ONE token, so adjacency is gone there.
// search.ts therefore scans the query with matchPhrases and passes the mates to
// getScoresWithCoverage as synonyms.phraseMates, where bm25.ts injects each mate once and credits
// EVERY phrase token's coverage slot.

// Phrases are 2..4 processed tokens. Longer piped displays are sentences, not names.
export const PHRASE_MAX_TOKENS = 4;

// Vault-wide pair-count floor: one piped link is an accident of phrasing, two are a convention.
// buildPhraseMap waives it for a pair that frontmatter aliases also confirm.
export const T2_MIN_COUNT = 2;

export interface PhraseEntry {
    tokens: string[];   // the phrase, in processQueryTerm space, in order
    mate: string;       // the single-token display mate, same space
}

export interface PhraseStats {
    phrases: number;                  // one per phrase→mate rule
    droppedBelowCount: number;        // pairs under T2_MIN_COUNT (and not T1-confirmed)
    droppedNotName: number;           // mate or phrase has the wrong shape
    droppedGeneric: number;           // phrases where EVERY token is above the df ceiling
    droppedDf: number;                // mate tokens above the df ceiling (unique terms, like v1)
    droppedTargetCollision: number;   // display tokens naming >1 distinct target note (unique tokens)
    droppedPhraseAmbiguous: number;   // phrase keys spanning >1 target note with >1 distinct mate
}

export interface PhraseSynonymMap {
    // First phrase token → entries starting with it, so the scanner does one lookup per position.
    byHead: Map<string, PhraseEntry[]>;
    stats: PhraseStats;
}

// Name filter on the RAW display string, before tokenization lowercases it: case is the signal.
// Accepts an all-caps acronym (QU), a mixed-case acronym (PsW) or a single Title-Cased word
// (Lightroom). Anything else is likely a grammatical rephrase, unsafe to inject vault-wide.
export function isNameShaped(display: string): boolean {
    const d = display.trim();
    if (/^\d+$/.test(d)) return false;
    if (/^[A-Z][A-Z0-9]{1,5}$/.test(d)) return true;                    // all-caps acronym ≤6
    if (d.length <= 6 && /^[A-Za-z0-9]+$/.test(d)
        && (d.match(/\p{Lu}/gu)?.length ?? 0) >= 2) return true;        // mixed-case acronym ≤6 (PsW)
    if (/^[A-Z][a-z0-9]+$/.test(d)) return true;                        // single Title-Cased word
    return false;
}

// Phrase text → its dictionary key in processQueryTerm space, or null when unbuildable. Must
// tokenize exactly as matchPhrases does: derived:false, because the additive forms interleave
// positions and destroy adjacency. A stopword makes the phrase unbuildable, since the scanner
// treats one as a run BREAK and the key could never match. CJK is refused: adjacency of segmented
// pieces does not declare a name.
export function phraseKey(text: string): string[] | null {
    const raw = seekTokenize(text, { derived: false });
    if (raw.length < 2 || raw.length > PHRASE_MAX_TOKENS) return null;
    const tokens: string[] = [];
    for (const r of raw) {
        if (hasCjk(r)) return null;
        const t = processQueryTerm(r);
        if (t === null || t.length === 0) return null;
        tokens.push(t);
    }
    return tokens;
}

// Build the phrase dictionary from vault-wide pair counts. Stats attribute each dropped pair to the
// FIRST guard that refused it. `t1` is the alias dictionary, used to confirm pairs below the count
// floor.
export function buildPhraseMap(
    pairs: LinkPairCount[],
    dfFraction?: (term: string) => number,
    t1?: SynonymMap,
): PhraseSynonymMap {
    const stats: PhraseStats = {
        phrases: 0, droppedBelowCount: 0, droppedNotName: 0, droppedGeneric: 0,
        droppedDf: 0, droppedTargetCollision: 0, droppedPhraseAmbiguous: 0,
    };
    const overDf = (t: string): boolean => dfFraction !== undefined && dfFraction(t) > SYNONYM_DF_CEILING;

    // Pass 1: display collisions, over ALL pairs, so even a below-count pair poisons its token. A
    // display naming more than one target note ("DC" for both Acrobat and DC Home) is refused
    // everywhere. Several displays for ONE note is not ambiguity.
    const mateTargets = new Map<string, Set<string>>();
    for (const p of pairs) {
        const mate = singleToken(p.display);
        if (mate === null) continue;
        let t = mateTargets.get(mate);
        if (!t) mateTargets.set(mate, t = new Set());
        t.add(p.target.toLowerCase());
    }
    const collided = new Set<string>();
    for (const [m, targets] of mateTargets) {
        if (targets.size > 1) collided.add(m);
    }
    stats.droppedTargetCollision = collided.size;

    // Pass 2: per-pair guards.
    const droppedDfTerms = new Set<string>();
    const survivors: Array<{ tokens: string[]; mate: string; target: string }> = [];
    for (const p of pairs) {
        const mate = singleToken(p.display);
        const tokens = phraseKey(p.target);
        // The mate is an alias trigger whose declared mates include a phrase token, so frontmatter
        // independently confirms the pair and the count floor is waived.
        const t1Confirmed = mate !== null && tokens !== null
            && (t1?.mates.get(mate)?.some(m => tokens.includes(m)) ?? false);
        if (p.count < T2_MIN_COUNT && !t1Confirmed) { stats.droppedBelowCount++; continue; }
        if (mate === null || hasCjk(mate) || !isNameShaped(p.display)) { stats.droppedNotName++; continue; }
        if (collided.has(mate)) continue;                      // counted in pass 1
        if (tokens === null) { stats.droppedNotName++; continue; }
        // Two df-common tokens are a topic ("meeting notes"), not a name. Phrases of 3+ tokens are
        // exempt even when every token is common: the FULL phrase must be adjacent in the query,
        // and that can well be a name ("query understanding home").
        if (dfFraction && tokens.length === 2 && tokens.every(t => overDf(t))) { stats.droppedGeneric++; continue; }
        if (overDf(mate)) { droppedDfTerms.add(mate); continue; }
        survivors.push({ tokens, mate, target: p.target.toLowerCase() });
    }
    stats.droppedDf = droppedDfTerms.size;

    // Pass 3: phrase ambiguity. Different notes can normalize to ONE phrase key ("Query
    // Understanding" and "Query-Understanding"). If such a key spans more than one target AND more
    // than one mate, firing it would guess, so refuse the whole key. One target with several mates
    // keeps them all.
    const byPhrase = new Map<string, Array<{ tokens: string[]; mate: string; target: string }>>();
    for (const s of survivors) {
        const key = s.tokens.join(' ');
        let g = byPhrase.get(key);
        if (!g) byPhrase.set(key, g = []);
        g.push(s);
    }
    const byHead = new Map<string, PhraseEntry[]>();
    for (const group of byPhrase.values()) {
        const targets = new Set(group.map(g => g.target));
        const mates = [...new Set(group.map(g => g.mate))];
        if (targets.size > 1 && mates.length > 1) { stats.droppedPhraseAmbiguous++; continue; }
        for (const mate of mates) {
            const head = group[0].tokens[0];
            let list = byHead.get(head);
            if (!list) byHead.set(head, list = []);
            list.push({ tokens: group[0].tokens, mate });
            stats.phrases++;
        }
    }
    return { byHead, stats };
}

// Which dictionary phrases does this query CONTAIN? Longest match wins, left to right,
// non-overlapping. Detection must never key off a single token ("creative knowledge graph" → ckg
// must not fire for "graph database"). `sources` are the phrase tokens, so bm25.ts can credit each
// one's coverage slot.
export function matchPhrases(
    query: string,
    pm: PhraseSynonymMap,
): Array<{ mate: string; sources: string[] }> {
    if (pm.byHead.size === 0) return [];
    // Same enumeration as phraseKey. Nulls (stopwords) are KEPT as run breaks.
    const toks = seekTokenize(query, { derived: false }).map(r => processQueryTerm(r));
    const out: Array<{ mate: string; sources: string[] }> = [];
    const seenMates = new Set<string>();
    let i = 0;
    while (i < toks.length) {
        const head = toks[i];
        if (head === null) { i++; continue; }
        let matchedLen = 0;
        const entries = pm.byHead.get(head);
        if (entries) {
            for (let k = Math.min(PHRASE_MAX_TOKENS, toks.length - i); k >= 2 && matchedLen === 0; k--) {
                const window: string[] = [];
                for (let j = i; j < i + k; j++) {
                    const t = toks[j];
                    if (t === null) break;
                    window.push(t);
                }
                if (window.length !== k) continue;
                for (const e of entries) {
                    if (e.tokens.length !== k) continue;
                    if (!e.tokens.every((t, j) => t === window[j])) continue;
                    // All mates of the matched phrase fire, deduped across repeats of the phrase.
                    if (!seenMates.has(e.mate)) {
                        seenMates.add(e.mate);
                        out.push({ mate: e.mate, sources: [...e.tokens] });
                    }
                    matchedLen = k;
                }
            }
        }
        i += matchedLen > 0 ? matchedLen : 1;
    }
    return out;
}
