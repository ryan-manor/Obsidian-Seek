// Reads Obsidian's property-type registry, which is not in the public obsidian.d.ts, for the recency
// date picker and the typed filters (`[price>50]`). Fails soft to an empty set.
//
// A property is Number only if the user declared it so. No value sniffing: a `version: "3"` text
// field must not become a numeric filter.

import type { App } from 'obsidian';

type PropertyTypeInfo = { name?: string; type?: string; widget?: string };

// Uses the first registry surface that yields data; one that throws or has moved falls through to the
// next. `info.name` is preferred over the record key, which is sometimes lowercased.
function enumeratePropertyNames(app: App, accept: (type: string) => boolean): Set<string> {
    const a = app as unknown as {
        metadataTypeManager?: {
            getAllProperties?: () => Record<string, PropertyTypeInfo>;
            types?: Record<string, PropertyTypeInfo>;
        };
        metadataCache?: { getAllPropertyInfos?: () => Record<string, PropertyTypeInfo> };
    };
    const sources: Array<() => Record<string, PropertyTypeInfo> | undefined> = [
        () => a.metadataTypeManager?.getAllProperties?.(),
        () => a.metadataTypeManager?.types,
        () => a.metadataCache?.getAllPropertyInfos?.(),
    ];
    for (const src of sources) {
        let rec: Record<string, PropertyTypeInfo> | undefined;
        try { rec = src(); } catch { continue; }
        if (!rec || Object.keys(rec).length === 0) continue;
        const out = new Set<string>();
        for (const [key, info] of Object.entries(rec)) {
            const t = (info?.type ?? info?.widget ?? '').toLowerCase();
            if (accept(t)) out.add(info?.name ?? key);
        }
        return out;
    }
    return new Set();
}

// Date and Date & time properties, sorted, for the recency date picker.
export function enumerateDatePropertyNames(app: App): string[] {
    return [...enumeratePropertyNames(app, t => t === 'date' || t === 'datetime')]
        .sort((x, y) => x.localeCompare(y));
}

// Number properties, for the numeric filters and the `[` key menu.
export function enumerateNumberPropertyNames(app: App): Set<string> {
    return enumeratePropertyNames(app, t => t === 'number');
}
