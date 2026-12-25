// Redaction for the diagnostic report, which users are asked to paste into public issues.
//
// Identifiers are hashed, not dropped: "the same note is re-embedded every hour" is only visible if
// equal paths stay equal. The salt is fresh per report and not in the file, so tokens can't be
// matched across reports or confirmed by hashing guesses. What helps diagnosis stays: file
// extensions, and a query's length and word count.
//
// Two passes: known keys by policy, then a path-shaped scrub over every other string leaf, so a new
// entry type with a path field is covered too. Only the report copy is redacted, never the log.

import { cyrb53Hex } from './chunker';

// File paths, replaced by `note-<hash>.<ext>`. Device ids are absent on purpose: they are already
// random tokens and multi-device triage needs them.
const PATH_KEYS = new Set([
    'note_path', 'notePath', 'path', 'filePath', 'committedFilePaths',
    'includePaths', 'hydratedNotePaths', 'quarantinedPaths', 'deferredPaths',
]);

// The user's own words: replaced by a length and word count.
const QUERY_KEYS = new Set(['query', 'cleanedQuery']);
// Titles and similar labels: replaced by an opaque token. `notes` is absent on purpose: it is the
// author-written field of a benchmark profile entry.
const LABEL_KEYS = new Set(['title', 'displayTitle', 'snippet', 'viewName', 'link_terms']);

// User vocabulary. Hashed, not dropped, so "the same tag every time" still reads.
const VOCAB_KEYS = new Set(['tags', 'aliases', 'frontmatter', 'heading_path']);

// Subtrees that are user input throughout. Not a list of leaves: QueryFilters keeps gaining fields,
// and each new one would leak until someone remembered this file.
const VOCAB_SUBTREE_KEYS = new Set(['filters']);
// Structural leaves inside such a subtree, with no user content.
const STRUCTURAL_IN_VOCAB = new Set(['op', 'tagsMatchAll']);

// Path-shaped strings in free text.
// Segments must allow spaces ('1.5 Inbox/Private Journal.md'), or folder names leak. The cost is
// that a match can swallow prose before an unquoted path: the right way to fail for a privacy
// control. Quotes and colons end a segment.
// The slash form requires a known extension, so model ids like `onnx-community/granite-...` survive.
// Absolute OS paths match without one: they leak the account name.
const VAULT_EXT = String.raw`md|base|canvas|pdf|png|jpe?g|gif|webp|svg|txt|json|ndjson|csv|ya?ml`;
const SEG = String.raw`[^"'<>|:*?/\\\n]`;                 // one path segment; spaces allowed
const PATH_WITH_SLASH = new RegExp(
    String.raw`[A-Za-z]:\\[^\s"']+` +                      // C:\Users\…
    String.raw`|\/(?:Users|home|var|private|tmp)\/[^\s"']+` + // /Users/… (also inside app://local/…)
    String.raw`|(?:${SEG}+\/)+${SEG}+\.(?:${VAULT_EXT})\b`,   // 1.5 Inbox/Private Journal.md
    'g',
);
// A file name with no folder. No spaces, and applied after the slash form, so it can't absorb prose.
const BARE_FILE = new RegExp(String.raw`[^\s"'<>|:*?/\\]+\.(?:${VAULT_EXT})\b`, 'g');

// Plugin-owned file names, which reveal nothing about the vault. Only consulted for BARE_FILE
// matches: under a folder the path does reveal structure, and PATH_WITH_SLASH has handled it.
const OWN_ARTIFACT = /^seek-[A-Za-z0-9._-]+$/;

export interface Redactor {
    /** `Notes/Trip Plans/Japan.md` → `note-3f9a21c4.md` */
    path(p: string): string;
    /** `where did I park` → `«query:16c/4w»` */
    query(q: string): string;
    /** A title, tag, or frontmatter value → `text-8b1d0e77` */
    label(s: string): string;
    /** Rewrite only the path-shaped substrings inside free text (error messages). */
    scrub(s: string): string;
}

// Same input, same token for one salt. Callers pass a fresh salt per report.
export function makeRedactor(salt: string): Redactor {
    const tok = (s: string) => cyrb53Hex(`${salt}\n${s}`).slice(0, 8);
    const path = (p: string): string => {
        // Every folder name goes; only the extension stays.
        const m = /\.([A-Za-z0-9]{1,8})$/.exec(p);
        return m ? `note-${tok(p)}${m[0]}` : `note-${tok(p)}`;
    };
    const scrub = (s: string): string => s
        // Leading whitespace in a match is prose spacing; keep it.
        .replace(PATH_WITH_SLASH, m => {
            const lead = /^\s*/.exec(m)![0];
            return lead + path(m.slice(lead.length));
        })
        .replace(BARE_FILE, m => (OWN_ARTIFACT.test(m) ? m : path(m)));
    return {
        path,
        scrub,
        label: (s: string) => `text-${tok(s)}`,
        query: (q: string) => `«query:${q.length}c/${q.trim() ? q.trim().split(/\s+/).length : 0}w»`,
    };
}

// Deep copy with the policy applied. `key` is the property that held the value ('' at the root).
// `inVocab` stays set for the whole descent into a user-input subtree.
function redactValue(key: string, value: unknown, r: Redactor, inVocab = false): unknown {
    const vocab = inVocab || VOCAB_SUBTREE_KEYS.has(key);
    if (typeof value === 'string') {
        if (PATH_KEYS.has(key)) return r.path(value);
        if (QUERY_KEYS.has(key)) return r.query(value);
        if (LABEL_KEYS.has(key) || VOCAB_KEYS.has(key)) return r.label(value);
        if (vocab) return STRUCTURAL_IN_VOCAB.has(key) ? value : r.label(value);
        return r.scrub(value);
    }
    if (Array.isArray(value)) return value.map(v => redactValue(key, v, r, vocab));
    if (value && typeof value === 'object') {
        const out: Record<string, unknown> = {};
        for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
            // In a frontmatter map the keys are user vocabulary too, so hash both sides.
            if (VOCAB_KEYS.has(key) && typeof v === 'string') { out[r.label(k)] = r.label(v); continue; }
            out[k] = redactValue(k, v, r, vocab);
        }
        return out;
    }
    return value;
}

// Returns new objects; the input is untouched.
export function redactEntries<T>(entries: T[], salt: string): T[] {
    const r = makeRedactor(salt);
    return entries.map(e => redactValue('', e, r) as T);
}
